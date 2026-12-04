"""Expert analytics: how a mixture-of-experts model uses its experts across many prompts.

The Experts tab reads one run. This module reads a *corpus*: one or more named sets of prompts (say "law" and
"cooking", or "French" and "English") are run through the model (prompt forward pass only) and every routing
decision of every token in every MoE block is kept. From that record:

    summary      usage of every expert in every block: most and least used, dead experts, load balance per block
                 (normalised entropy, Gini, share of the busiest expert), and the tokens each expert handles
    contrast     A/B test between two prompt sets: which experts fire more for A than for B (share of tokens,
                 log2 ratio, two-proportion z-score), and per block how different the two routing distributions
                 are (Jensen-Shannon divergence) - where a topic is routed differently is where to look for it
    expert       one expert: share per set, the tokens it takes (with lift over their overall frequency), its
                 weight when chosen, the experts it fires together with
    coactivation which experts of a block are chosen together more often than chance (pointwise mutual information)

A profile is saved under data/expert_stats/<model>/<name>.pt and can be re-read without the model. The prompts of
a batch run in lockstep, one block at a time, so a block's experts are read once for the whole batch when the
model streams its experts from disk (weights policy 'moe_stream').
"""
from __future__ import annotations

import copy
import math
import re
import time
from collections import Counter
from pathlib import Path

import torch

from .runs import DATA

STATS_DIR = DATA / "expert_stats"


def _safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())[:80]
    if not s or s.startswith("."):
        raise ValueError("Give the profile a name (letters, digits, - _ .).")
    return s


def profile_dir(model_id: str) -> Path:
    return STATS_DIR / _safe(model_id)


def list_profiles(model_id: str) -> list[dict]:
    d = profile_dir(model_id)
    out = []
    for p in sorted(d.glob("*.pt")) if d.exists() else []:
        try:
            meta = torch.load(p, map_location="cpu", weights_only=False)["meta"]
        except Exception:
            continue
        out.append({"name": p.stem, **meta})
    return out


def load_profile(model_id: str, name: str) -> dict:
    p = profile_dir(model_id) / f"{_safe(name)}.pt"
    if not p.exists():
        raise ValueError(f"No expert profile '{name}' for {model_id}.")
    return torch.load(p, map_location="cpu", weights_only=False)


def delete_profile(model_id: str, name: str):
    p = profile_dir(model_id) / f"{_safe(name)}.pt"
    if p.exists():
        p.unlink()


# ======================================================================================
# Collecting: run the prompt sets, keep every routing decision
# ======================================================================================

def iter_profile(adapter, base_flow: dict, info: dict, model_id: str, name: str, sets: dict[str, list[str]],
                 chat: bool = False, batch: int = 8, system: str | None = None):
    """Run every prompt of every set (forward pass over the prompt, no generation) and save the routing.
    Yields progress dicts; the last one carries the saved profile's summary."""
    from .api import FlowBuilder
    from .flow import compile_flow
    from .llm import Stepper

    if not adapter.cfg.moe:
        raise ValueError("The loaded model is not a mixture of experts.")
    sets = {str(k).strip() or f"set{i + 1}": [p for p in (v or []) if str(p).strip()] for i, (k, v) in enumerate(sets.items())}
    sets = {k: v for k, v in sets.items() if v}
    if not sets:
        raise ValueError("Give at least one prompt.")
    _safe(name)
    jobs = [(label, prompt) for label, ps in sets.items() for prompt in ps]
    W = adapter.model.W
    records, t0 = [], time.time()
    res = {"name": name, "done": 0, "total": len(jobs), "_progress": 0.0, "message": "starting"}
    yield dict(res)
    for b0 in range(0, len(jobs), max(1, batch)):
        chunk = jobs[b0:b0 + batch]
        steppers = []
        for label, prompt in chunk:
            fb = FlowBuilder(copy.deepcopy(base_flow))
            fb.prompt(prompt=prompt, chat=chat, **({"system": system} if system else {}))
            fb.sampler(max_new_tokens=0)
            fb.capture(attn_budget_mb=0, neuron_budget_mb=0, parts_budget_mb=0, expert_budget_mb=0, resid_rows="last")
            plan = compile_flow(fb.to_dict(), info)
            plan.interventions = []                       # profile the model as it is, not the flow's edits
            steppers.append(Stepper(adapter, plan))
        S = len(steppers[0].plan.schedule)
        # lockstep: embed every prompt, then each block for every prompt before the next block
        with W.hold_device():
            for st in steppers:
                st.step_block()
        while True:
            active = [st for st in steppers if not st.done and st.x is not None]
            if not active:
                break
            bp = min(st.bp for st in active)
            with W.hold_device():
                adapter.step_lockstep([st for st in active if st.bp == bp])
            res["_progress"] = (b0 + len(chunk) * min(1.0, (bp + 1) / (S + 1))) / len(jobs)
            res["message"] = f"prompts {b0 + 1}-{b0 + len(chunk)} of {len(jobs)} · block {min(bp, S - 1)} of {S}"
            yield dict(res)
        for (label, prompt), st in zip(chunk, steppers):
            store = st.ctx.store
            sched = st.plan.schedule
            rec = {"set": label, "prompt": prompt, "ids": list(st.prompt_ids) + list(st.prefill_ids),
                   "sel": {}, "w": {}}
            for pos, chunks in (store.get("moe_sel") or {}).items():
                l = sched[pos]
                if l in rec["sel"]:                           # a repeated block: keep its first pass
                    continue
                rec["sel"][l] = torch.cat(chunks).to(torch.int16)
                rec["w"][l] = torch.cat(store["moe_w"][pos]).to(torch.float16)
            records.append(rec)
        del steppers
        res["done"] = b0 + len(chunk)
        yield dict(res)
    lays = sorted({l for r in records for l in r["sel"]})
    meta = {"model_id": model_id, "sets": {k: len(v) for k, v in sets.items()}, "layers": lays,
            "n_experts": {l: adapter.model.moe_layers[l]["n"] for l in lays}, "k": adapter.cfg.moe["k"],
            "tokens": sum(len(r["ids"]) for r in records), "chat": chat, "created": time.time(),
            "seconds": round(time.time() - t0, 1)}
    vocab = {i: adapter.tok.piece(i) for r in records for i in r["ids"]}
    d = profile_dir(model_id)
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "records": records, "vocab": vocab}, d / f"{_safe(name)}.pt")
    res.update(_progress=1.0, message="saved", profile=meta)
    yield dict(res)


# ======================================================================================
# Counting
# ======================================================================================

def _counts(prof: dict, sets: list[str] | None = None) -> tuple[dict, dict, int]:
    """{layer: tensor[E] tokens that used the expert}, {layer: tensor[E] summed weight}, tokens counted."""
    cnt, wsum, T = {}, {}, 0
    E = prof["meta"]["n_experts"]
    for r in prof["records"]:
        if sets is not None and r["set"] not in sets:
            continue
        T += len(r["ids"])
        for l, sel in r["sel"].items():
            w = r["w"][l].float()
            live = w != 0
            s = sel.long()[live]
            cnt.setdefault(l, torch.zeros(E[l])).index_add_(0, s, torch.ones(s.numel()))
            wsum.setdefault(l, torch.zeros(E[l])).index_add_(0, s, w[live])
    return cnt, wsum, T


def _gini(x: torch.Tensor) -> float:
    x = x.flatten().sort().values.double()
    n = x.numel()
    if n == 0 or float(x.sum()) == 0:
        return 0.0
    i = torch.arange(1, n + 1, dtype=torch.float64)
    return float((2 * (i * x).sum() / (n * x.sum())) - (n + 1) / n)


def _tokens_of(prof: dict, layer: int, expert: int, sets: list[str] | None = None) -> Counter:
    c = Counter()
    for r in prof["records"]:
        if sets is not None and r["set"] not in sets or layer not in r["sel"]:
            continue
        sel, w = r["sel"][layer].long(), r["w"][layer]
        hit = ((sel == expert) & (w != 0)).any(-1)
        for t in torch.where(hit)[0].tolist():
            c[r["ids"][t]] += 1
    return c


def summary(prof: dict, top: int = 25) -> dict:
    meta = prof["meta"]
    cnt, wsum, T = _counts(prof)
    k = meta["k"]
    blocks, rows = [], []
    for l in meta["layers"]:
        c = cnt.get(l)
        if c is None:
            continue
        E = c.numel()
        share = c / max(1, T)                                 # share of tokens that went through the expert
        p = c / c.sum().clamp(min=1)
        ent = float(-(p[p > 0] * p[p > 0].log2()).sum())
        blocks.append({"layer": l, "n_experts": E, "dead": int((c == 0).sum()),
                       "entropy": round(ent / math.log2(E), 4), "gini": round(_gini(c), 4),
                       "max_share": round(float(share.max()), 4), "max_expert": int(share.argmax()),
                       "usage": [round(float(v), 5) for v in share]})
        for e in range(E):
            rows.append((l, e, float(share[e]), float(wsum[l][e] / c[e]) if c[e] else 0.0, int(c[e])))
    uniform = {b["layer"]: k / b["n_experts"] for b in blocks}
    fmt = lambda r: {"layer": r[0], "expert": r[1], "share": round(r[2], 5), "lift": round(r[2] / uniform[r[0]], 3),  # noqa: E731
                     "weight": round(r[3], 4), "count": r[4]}
    by = sorted(rows, key=lambda r: -r[2])
    most = [fmt(r) for r in by[:top]]
    least = [fmt(r) for r in sorted(rows, key=lambda r: r[2])[:top]]
    vocab = prof.get("vocab") or {}
    for item in most[:12] + least[:12]:
        tk = _tokens_of(prof, item["layer"], item["expert"]).most_common(6)
        item["tokens"] = [[vocab.get(i, str(i)), n] for i, n in tk]
    return {"meta": meta, "tokens": T, "blocks": blocks, "most": most, "least": least,
            "dead_total": sum(b["dead"] for b in blocks), "experts_total": sum(b["n_experts"] for b in blocks)}


def _js(p: torch.Tensor, q: torch.Tensor) -> float:
    p, q = p / p.sum().clamp(min=1e-12), q / q.sum().clamp(min=1e-12)
    m = (p + q) / 2

    def kl(a, b):
        ok = a > 0
        return float((a[ok] * (a[ok] / b[ok]).log2()).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def contrast(prof: dict, a: str, b: str, top: int = 30, min_count: int = 3) -> dict:
    """Experts that fire more for prompt set `a` than for `b` (and the reverse), and per block how differently
    the two sets are routed. z: two-proportion z-score of 'this token used the expert' between the sets."""
    sets = set(prof["meta"]["sets"])
    if a not in sets or b not in sets:
        raise ValueError(f"Prompt sets in this profile: {', '.join(sorted(sets))}.")
    ca, _, Ta = _counts(prof, [a])
    cb, _, Tb = _counts(prof, [b])
    k = prof["meta"]["k"]
    blocks, rows = [], []
    for l in prof["meta"]["layers"]:
        if l not in ca or l not in cb:
            continue
        x, y = ca[l], cb[l]
        pa, pb = x / max(1, Ta), y / max(1, Tb)
        pool = (x + y) / max(1, Ta + Tb)
        se = torch.sqrt(pool * (1 - pool) * (1 / max(1, Ta) + 1 / max(1, Tb))).clamp(min=1e-9)
        z = (pa - pb) / se
        eps = 0.5 / max(Ta, Tb, 1)
        lr = torch.log2((pa + eps) / (pb + eps))
        n_sig = int(((z.abs() > 4) & ((x + y) >= min_count)).sum())
        blocks.append({"layer": l, "js": round(_js(x, y), 4), "significant": n_sig,
                       "top_a": int(z.argmax()), "top_b": int(z.argmin())})
        for e in range(x.numel()):
            if float(x[e] + y[e]) >= min_count:
                rows.append({"layer": l, "expert": e, "share_a": round(float(pa[e]), 5), "share_b": round(float(pb[e]), 5),
                             "log2_ratio": round(float(lr[e]), 3), "z": round(float(z[e]), 2),
                             "count_a": int(x[e]), "count_b": int(y[e])})
    vocab = prof.get("vocab") or {}
    for_a = sorted(rows, key=lambda r: -r["z"])[:top]
    for_b = sorted(rows, key=lambda r: r["z"])[:top]
    for item in for_a[:10]:
        item["tokens"] = [[vocab.get(i, str(i)), n] for i, n in _tokens_of(prof, item["layer"], item["expert"], [a]).most_common(6)]
    for item in for_b[:10]:
        item["tokens"] = [[vocab.get(i, str(i)), n] for i, n in _tokens_of(prof, item["layer"], item["expert"], [b]).most_common(6)]
    return {"a": a, "b": b, "tokens_a": Ta, "tokens_b": Tb, "k": k, "blocks": blocks, "for_a": for_a, "for_b": for_b,
            "exclusive_a": [r for r in for_a if r["count_b"] == 0][:top],
            "exclusive_b": [r for r in for_b if r["count_a"] == 0][:top]}


def expert(prof: dict, layer: int, index: int, top: int = 20) -> dict:
    meta = prof["meta"]
    if layer not in meta["layers"]:
        raise ValueError(f"Block {layer} is not a profiled MoE block.")
    vocab = prof.get("vocab") or {}
    per_set, weights, co = {}, [], Counter()
    for s in meta["sets"]:
        c, _, T = _counts(prof, [s])
        per_set[s] = {"share": round(float(c[layer][index]) / max(1, T), 5), "count": int(c[layer][index]), "tokens": T}
    for r in prof["records"]:
        if layer not in r["sel"]:
            continue
        sel, w = r["sel"][layer].long(), r["w"][layer].float()
        hit = (sel == index) & (w != 0)
        weights += w[hit].tolist()
        for t in torch.where(hit.any(-1))[0].tolist():
            co.update(int(e) for e, ww in zip(sel[t].tolist(), w[t].tolist()) if ww != 0 and e != index)
    mine = _tokens_of(prof, layer, index)
    allc = Counter(i for r in prof["records"] for i in r["ids"])
    n_mine, n_all = max(1, sum(mine.values())), max(1, sum(allc.values()))
    toks = [{"piece": vocab.get(i, str(i)), "count": n, "lift": round((n / n_mine) / (allc[i] / n_all), 2),
             "coverage": round(n / allc[i], 3)} for i, n in mine.most_common(top * 3)]
    toks.sort(key=lambda d: (-d["count"] * min(d["lift"], 20)))
    wt = torch.tensor(weights) if weights else torch.zeros(0)
    return {"layer": layer, "expert": index, "sets": per_set, "tokens": toks[:top],
            "weight": {"mean": round(float(wt.mean()), 4) if wt.numel() else 0.0,
                       "max": round(float(wt.max()), 4) if wt.numel() else 0.0,
                       "hist": torch.histc(wt, 12, 0, float(wt.max()) if wt.numel() else 1).tolist() if wt.numel() else []},
            "co": [[e, n] for e, n in co.most_common(10)]}


def coactivation(prof: dict, layer: int, top: int = 30) -> dict:
    """Pairs of experts of one block chosen for the same token more often than independent choice would predict:
    PMI = log2 P(i, j) / (P(i) P(j)) over tokens."""
    E = prof["meta"]["n_experts"][layer]
    pair = torch.zeros(E, E)
    single = torch.zeros(E)
    T = 0
    for r in prof["records"]:
        if layer not in r["sel"]:
            continue
        sel, w = r["sel"][layer].long(), r["w"][layer]
        oh = torch.zeros(sel.shape[0], E)
        oh.scatter_(1, sel, (w != 0).float())
        pair += oh.T @ oh
        single += oh.sum(0)
        T += sel.shape[0]
    pi = single / max(1, T)
    pij = pair / max(1, T)
    pmi = torch.log2((pij + 1e-12) / (pi[:, None] * pi[None, :] + 1e-12))
    out = []
    iu = torch.triu_indices(E, E, 1)
    for i, j in zip(*iu.tolist()):
        if pair[i, j] >= 3:
            out.append({"a": i, "b": j, "count": int(pair[i, j]), "pmi": round(float(pmi[i, j]), 3)})
    out.sort(key=lambda d: -d["pmi"])
    return {"layer": layer, "tokens": T, "pairs": out[:top]}
