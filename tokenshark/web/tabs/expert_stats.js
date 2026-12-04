// Expert analytics tab · mixture-of-experts models. Treat the experts as a dataset: run sets of prompts, then see
// which experts are used most and least, which never fire, how evenly each block spreads its tokens, which experts
// one prompt set uses far more than another (A/B), what tokens an expert takes, and which experts fire together.
import { $, GET, POST, S, api, btn, el, flow, heat, registerTab, spinner, toast } from '../core.js'
import { esc } from '../flow.js'
import { aliveIn, followTask, labelled, selectOf } from '../ui/labkit.js'
import { renderTab } from '../ui/tabs.js'

S.xs = { profile: null, view: 'overview', a: null, b: null, layer: null, expert: null, sorted: true, cache: {},
         form: { name: 'profile-1', sets: [['A', ''], ['B', '']], chat: false, batch: 8 }, job: null }

const pct = v => (v * 100).toFixed(v >= 0.1 ? 1 : 2) + '%'
const toks = list => (list || []).map(([p, n]) => `<code>${esc(p)}</code><span class="small">×${n}</span>`).join(' ')
const xlink = (l, e) => `<a href="#" class="xs-x" data-l="${l}" data-e="${e}">L${l}·E${e}</a>`

async function cached(key, url) {
  if (!(key in S.xs.cache)) S.xs.cache[key] = await GET(url)
  return S.xs.cache[key]
}
const base = () => `/api/expert_stats/${encodeURIComponent(S.xs.profile)}`

function openExpert(l, e) { S.xs.layer = +l; S.xs.expert = +e; S.xs.view = 'expert'; renderTab() }
function wireLinks(root) {
  root.querySelectorAll('.xs-x').forEach(a => a.onclick = ev => { ev.preventDefault(); openExpert(a.dataset.l, a.dataset.e) })
}

// ---------------------------------------------------------------- new profile: prompt sets
function formView(panel, alive) {
  const f = S.xs.form
  const sec = el('div', { className: 'sec' })
  sec.appendChild(el('h4', { textContent: 'New profile: run prompt sets and record every routing decision' }))
  sec.appendChild(el('div', { className: 'small', textContent: 'One prompt per line. Each prompt gets one forward pass (no generation); the routing of every token in every MoE block is kept. Two or more sets make A/B comparisons possible, e.g. "chemistry" vs "poetry", or the same facts in French vs English.' }))
  const name = el('input', { value: f.name, style: 'width:160px' })
  name.oninput = () => { f.name = name.value }
  const chat = el('input', { type: 'checkbox', checked: f.chat })
  chat.onchange = () => { f.chat = chat.checked }
  const batch = el('input', { type: 'number', value: f.batch, min: 1, max: 64, style: 'width:52px', title: 'Prompts run together, one block at a time (a block’s experts are read once for the whole batch).' })
  batch.onchange = () => { f.batch = +batch.value || 8 }
  const row = el('div', { className: 'row' })
  row.append(labelled('name', name), labelled('chat template', chat), labelled('batch', batch))
  sec.appendChild(row)
  const grid = el('div', { className: 'row', style: 'align-items:flex-start;flex-wrap:wrap;gap:8px' })
  f.sets.forEach((s, i) => {
    const col = el('div', { style: 'flex:1;min-width:220px' })
    const lab = el('input', { value: s[0], style: 'width:120px', title: 'label of this prompt set' })
    lab.oninput = () => { s[0] = lab.value }
    const ta = el('textarea', { value: s[1], rows: 7, style: 'width:100%', placeholder: 'one prompt per line' })
    ta.oninput = () => { s[1] = ta.value }
    const head = el('div', { className: 'row' })
    head.append(lab, el('span', { className: 'small', textContent: `${s[1].split('\n').filter(x => x.trim()).length} prompts` }))
    if (f.sets.length > 1) head.append(btn('✕', () => { f.sets.splice(i, 1); renderTab() }, 'mini ghost'))
    col.append(head, ta)
    grid.appendChild(col)
  })
  sec.appendChild(grid)
  const go = btn('Run profile', async () => {
    const sets = Object.fromEntries(f.sets.map(([k, v]) => [k.trim(), v.split('\n').map(x => x.trim()).filter(Boolean)]))
    if (!Object.values(sets).some(v => v.length)) return toast('Write at least one prompt.', 'error')
    try {
      const start = await POST('/api/expert_stats/profile', { name: f.name, sets, flow: flow.getGraph(), chat: f.chat, batch: f.batch })
      S.xs.job = { message: 'queued', progress: 0 }
      renderTab()
      const res = await followTask(start, (part, t) => { S.xs.job = { message: part.message, progress: t.progress ?? part._progress }; const j = $('#xs-job'); if (j) j.innerHTML = jobLine() }, () => true)
      S.xs.job = null
      if (res) { S.xs.profile = f.name; S.xs.cache = {}; S.xs.view = 'overview'; toast(`Profile ${f.name} saved (${res.profile?.tokens} tokens).`) }
      if (S.tab === 'expert_stats') renderTab()
    } catch (e) { S.xs.job = null; toast(e.message, 'error'); if (S.tab === 'expert_stats') renderTab() }
  }, 'primary')
  const r2 = el('div', { className: 'row' })
  r2.append(btn('+ prompt set', () => { f.sets.push([String.fromCharCode(65 + f.sets.length), '']); renderTab() }, 'mini'), go)
  sec.appendChild(r2)
  sec.appendChild(el('div', { id: 'xs-job', className: 'small' }, jobLine()))
  panel.appendChild(sec)
}
const jobLine = () => S.xs.job ? `${spinner()} ${esc(S.xs.job.message || '')} · ${Math.round((S.xs.job.progress || 0) * 100)}%` : ''

// ---------------------------------------------------------------- overview: usage, balance, heatmap, leaderboards
function heatmap(blocks, sorted) {
  const E = Math.max(...blocks.map(b => b.n_experts)), L = blocks.length
  const cw = Math.max(2, Math.min(6, Math.floor(900 / E))), ch = Math.max(4, Math.min(10, Math.floor(420 / L)))
  const cv = el('canvas', { width: E * cw + 40, height: L * ch + 4, className: 'xs-heat' })
  const g = cv.getContext('2d')
  g.font = '9px sans-serif'; g.fillStyle = '#888'
  blocks.forEach((b, r) => {
    const mx = Math.max(...b.usage, 1e-9)
    const order = sorted ? b.usage.map((u, i) => [u, i]).sort((x, y) => y[0] - x[0]).map(x => x[1]) : b.usage.map((_, i) => i)
    order.forEach((e, c) => { g.fillStyle = b.usage[e] === 0 ? '#401018' : heat(b.usage[e] / mx); g.fillRect(40 + c * cw, r * ch + 2, cw, ch) })
    if (L <= 40 || r % 4 === 0) { g.fillStyle = '#888'; g.fillText(`L${b.layer}`, 2, r * ch + ch + 1) }
  })
  cv.title = 'rows: MoE blocks · columns: experts' + (sorted ? ' (each row sorted, busiest left)' : '') + ' · colour: share of tokens relative to the busiest expert of the block · dark red: never used'
  cv.onclick = ev => {
    const r = cv.getBoundingClientRect(), x = (ev.clientX - r.left) * cv.width / r.width, y = (ev.clientY - r.top) * cv.height / r.height
    const row = Math.floor((y - 2) / ch), col = Math.floor((x - 40) / cw), b = blocks[row]
    if (!b || col < 0 || col >= b.n_experts) return
    const e = sorted ? b.usage.map((u, i) => [u, i]).sort((p, q) => q[0] - p[0])[col][1] : col
    openExpert(b.layer, e)
  }
  return cv
}

function bars(items, valueOf, label, fmt = v => v.toFixed(3), color = 'var(--accent, #5aa9e6)') {
  const mx = Math.max(...items.map(valueOf), 1e-9), w = 640, bh = 10, h = items.length * (bh + 2) + 6
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" style="max-width:${w}px">${items.map((it, i) => {
    const v = valueOf(it), bw = (w - 120) * v / mx
    return `<text x="40" y="${i * (bh + 2) + bh}" text-anchor="end" font-size="9">${esc(label(it))}</text>
      <rect x="46" y="${i * (bh + 2) + 2}" width="${bw.toFixed(1)}" height="${bh}" fill="${color}" opacity="0.85"><title>${esc(label(it))}: ${fmt(v)}</title></rect>
      <text x="${50 + bw}" y="${i * (bh + 2) + bh}" font-size="9">${fmt(v)}</text>`
  }).join('')}</svg>`
}

const leaderTable = (rows, title) => `<h4>${title}</h4><table class="grid"><tr><th>expert</th><th>share of tokens</th><th>× uniform</th><th>mean weight</th><th>tokens it takes</th></tr>${
  rows.map(r => `<tr><td>${xlink(r.layer, r.expert)}</td><td>${pct(r.share)}</td><td>${r.lift.toFixed(2)}</td><td>${r.weight.toFixed(3)}</td><td>${toks(r.tokens)}</td></tr>`).join('')}</table>`

async function overview(box) {
  const s = await cached('summary', `${base()}/summary`)
  const m = s.meta
  box.appendChild(el('div', { className: 'small' }, `<b>${s.tokens}</b> tokens from ${Object.entries(m.sets).map(([k, v]) => `${v} “${esc(k)}”`).join(', ')} prompts · ${m.layers.length} MoE blocks × ${Object.values(m.n_experts)[0]} experts, ${m.k} per token · <b>${s.dead_total}</b> of ${s.experts_total} experts never used`))
  const bal = el('div', { className: 'sec' })
  bal.innerHTML = `<h4>Load balance per block</h4><div class="small">Normalised routing entropy (1 = every expert equally busy, 0 = always the same experts). Low bars are the blocks whose experts are most specialised on this corpus.</div>` +
    bars(s.blocks, b => b.entropy, b => `L${b.layer}`, v => v.toFixed(3)) +
    `<div class="small">Dead experts per block: ${s.blocks.map(b => b.dead ? `L${b.layer}: <b>${b.dead}</b>` : '').filter(Boolean).join(' · ') || 'none'}</div>`
  box.appendChild(bal)
  const hm = el('div', { className: 'sec' })
  const tgl = el('input', { type: 'checkbox', checked: S.xs.sorted })
  tgl.onchange = () => { S.xs.sorted = tgl.checked; renderTab() }
  hm.append(el('h4', { textContent: 'Usage map (click a cell to open that expert)' }), labelled('sort each block by usage', tgl), heatmap(s.blocks, S.xs.sorted))
  box.appendChild(hm)
  const lt = el('div', { className: 'sec' })
  lt.innerHTML = leaderTable(s.most, 'Most used experts') + leaderTable(s.least, 'Least used experts')
  wireLinks(lt)
  box.appendChild(lt)
}

// ---------------------------------------------------------------- A/B contrast
async function contrastView(box, sets) {
  if (sets.length < 2) { box.appendChild(el('div', { className: 'empty', textContent: 'This profile has one prompt set. Make a profile with two or more sets to compare them.' })); return }
  S.xs.a = sets.includes(S.xs.a) ? S.xs.a : sets[0]
  S.xs.b = sets.includes(S.xs.b) && S.xs.b !== S.xs.a ? S.xs.b : sets.find(x => x !== S.xs.a)
  const sa = selectOf(sets, S.xs.a), sb = selectOf(sets, S.xs.b)
  sa.onchange = () => { S.xs.a = sa.value; renderTab() }; sb.onchange = () => { S.xs.b = sb.value; renderTab() }
  const row = el('div', { className: 'row' })
  row.append(labelled('A', sa), labelled('B', sb))
  box.appendChild(row)
  const c = await cached(`c:${S.xs.a}:${S.xs.b}`, `${base()}/contrast?a=${encodeURIComponent(S.xs.a)}&b=${encodeURIComponent(S.xs.b)}`)
  const sec = el('div', { className: 'sec' })
  sec.innerHTML = `<h4>Where “${esc(c.a)}” and “${esc(c.b)}” are routed differently</h4>
    <div class="small">Jensen-Shannon divergence between the two sets’ expert usage, per block (0 = same experts, 1 = disjoint). ${c.tokens_a} vs ${c.tokens_b} tokens.</div>` +
    bars(c.blocks, b => b.js, b => `L${b.layer}`, v => v.toFixed(3), '#e6a35a') +
    `<div class="small">Experts with |z| &gt; 4 per block: ${c.blocks.map(b => `L${b.layer}:${b.significant}`).join(' ')}</div>`
  box.appendChild(sec)
  const tbl = (rows, side) => `<table class="grid"><tr><th>expert</th><th>share in ${esc(c.a)}</th><th>share in ${esc(c.b)}</th><th>log2 ratio</th><th>z</th><th>tokens it takes (in “${esc(side)}”)</th></tr>${rows.map(r =>
    `<tr><td>${xlink(r.layer, r.expert)}</td><td>${pct(r.share_a)}</td><td>${pct(r.share_b)}</td><td>${r.log2_ratio.toFixed(2)}</td><td>${r.z.toFixed(1)}</td><td>${toks(r.tokens)}</td></tr>`).join('')}</table>`
  const t = el('div', { className: 'sec' })
  t.innerHTML = `<h4>Experts “${esc(c.a)}” uses more</h4>${tbl(c.for_a, c.a)}<h4>Experts “${esc(c.b)}” uses more</h4>${tbl(c.for_b, c.b)}` +
    `<div class="small">Only in “${esc(c.a)}”: ${c.exclusive_a.map(r => xlink(r.layer, r.expert)).join(' ') || 'none'} · only in “${esc(c.b)}”: ${c.exclusive_b.map(r => xlink(r.layer, r.expert)).join(' ') || 'none'}</div>`
  wireLinks(t)
  box.appendChild(t)
}

// ---------------------------------------------------------------- one expert
async function expertView(box, meta) {
  const L = el('select'), E = el('input', { type: 'number', min: 0, value: S.xs.expert ?? 0, style: 'width:64px' })
  meta.layers.forEach(l => L.appendChild(el('option', { value: l, textContent: `L${l}` })))
  L.value = S.xs.layer ?? meta.layers[0]
  const go = () => { S.xs.layer = +L.value; S.xs.expert = +E.value; renderTab() }
  L.onchange = go; E.onchange = go
  const row = el('div', { className: 'row' })
  row.append(labelled('block', L), labelled('expert', E))
  box.appendChild(row)
  if (S.xs.layer == null) { S.xs.layer = +L.value; S.xs.expert = +E.value }
  const x = await cached(`x:${S.xs.layer}:${S.xs.expert}`, `${base()}/expert?layer=${S.xs.layer}&index=${S.xs.expert}`)
  const sec = el('div', { className: 'sec' })
  const sets = Object.entries(x.sets)
  sec.innerHTML = `<h4>Block ${x.layer} · expert ${x.expert}</h4>` +
    bars(sets.map(([k, v]) => ({ k, ...v })), d => d.share, d => d.k, pct) +
    `<div class="small">Mean weight when chosen ${x.weight.mean} (max ${x.weight.max}). Fires together with ${x.co.map(([e, n]) => `${xlink(x.layer, e)} <span class="small">×${n}</span>`).join(', ') || 'nobody'}.</div>
    <h4>Tokens it takes</h4><table class="grid"><tr><th>token</th><th>times</th><th>lift</th><th>share of that token’s uses</th></tr>${
      x.tokens.map(t => `<tr><td><code>${esc(t.piece)}</code></td><td>${t.count}</td><td>${t.lift.toFixed(1)}×</td><td>${pct(t.coverage)}</td></tr>`).join('')}</table>
    <div class="small">lift: how much more often the token appears among this expert’s tokens than in the whole corpus.</div>`
  wireLinks(sec)
  box.appendChild(sec)
}

async function coactView(box, meta) {
  const L = el('select')
  meta.layers.forEach(l => L.appendChild(el('option', { value: l, textContent: `L${l}` })))
  L.value = S.xs.layer ?? meta.layers[0]
  L.onchange = () => { S.xs.layer = +L.value; renderTab() }
  box.appendChild(labelled('block', L))
  const c = await cached(`co:${L.value}`, `${base()}/coact?layer=${L.value}`)
  const sec = el('div', { className: 'sec' })
  sec.innerHTML = `<h4>Experts of block ${c.layer} chosen together more than chance</h4>
    <div class="small">PMI = log2 P(both) / (P(a)·P(b)) over ${c.tokens} tokens. High PMI pairs act as a team.</div>
    <table class="grid"><tr><th>pair</th><th>tokens</th><th>PMI</th></tr>${c.pairs.map(p => `<tr><td>${xlink(c.layer, p.a)} + ${xlink(c.layer, p.b)}</td><td>${p.count}</td><td>${p.pmi.toFixed(2)}</td></tr>`).join('')}</table>`
  wireLinks(sec)
  box.appendChild(sec)
}

// ---------------------------------------------------------------- the tab
async function renderXS(panel) {
  const alive = aliveIn('expert_stats')
  panel.innerHTML = spinner('reading expert profiles')
  let profs = []
  try { profs = await GET('/api/expert_stats') } catch (e) { panel.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return }
  if (!alive()) return
  panel.innerHTML = ''
  const head = el('div', { className: 'row' })
  if (profs.length && !profs.find(p => p.name === S.xs.profile)) { S.xs.profile = profs[profs.length - 1].name; S.xs.cache = {} }
  const sel = selectOf([['', '+ new profile'], ...profs.map(p => [p.name, `${p.name} · ${p.tokens} tokens · ${Object.keys(p.sets).join(' / ')}`])], S.xs.profile || '')
  sel.onchange = () => { S.xs.profile = sel.value || null; S.xs.cache = {}; renderTab() }
  head.append(labelled('profile', sel))
  if (S.xs.profile) {
    for (const [v, t] of [['overview', 'Usage'], ['contrast', 'A/B contrast'], ['expert', 'One expert'], ['coact', 'Co-activation']]) {
      const b = btn(t, () => { S.xs.view = v; renderTab() }, 'mini' + (S.xs.view === v ? ' on' : ''))
      head.append(b)
    }
    head.append(btn('Delete', async () => {
      if (!confirm(`Delete expert profile ${S.xs.profile}?`)) return
      await api('DELETE', base()); S.xs.profile = null; S.xs.cache = {}; renderTab()
    }, 'mini ghost'))
  }
  panel.appendChild(head)
  if (!S.xs.profile || S.xs.job) { formView(panel, alive); return }
  const meta = profs.find(p => p.name === S.xs.profile)
  const box = el('div')
  panel.appendChild(box)
  box.innerHTML = spinner('computing')
  try {
    const inner = el('div')
    if (S.xs.view === 'overview') await overview(inner)
    else if (S.xs.view === 'contrast') await contrastView(inner, Object.keys(meta.sets))
    else if (S.xs.view === 'expert') await expertView(inner, meta)
    else await coactView(inner, meta)
    if (!alive()) return
    box.innerHTML = ''
    box.appendChild(inner)
  } catch (e) { box.innerHTML = `<div class="empty">${esc(e.message)}</div>` }
}

registerTab({ id: 'expert_stats', title: 'Expert analytics', when: info => !!info.moe, render: renderXS,
  hint: 'Mixture of experts as a dataset: usage across prompt sets, dead experts, load balance, A/B contrasts, co-activation' })
