"""Amazon Ergo: a tiny random checkpoint in Ergo's own tensor layout (MXFP4 experts included) runs through the
engine and gives the same logits as an independent float32 reference written from the transformers formulas
(modeling_ergo.py): residual gates, interleaved RoPE in sliding-window layers only, no RoPE in global layers,
squared-ReLU MLPs, sigmoid routing with a selection-only bias, per-expert output norms, shared-expert norm.

Also checks the 'moe_stream' weights policy (tiered placement + expert cache) gives the same answer."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from tokenshark.engine import RunContext                                                 # noqa: E402
from tokenshark.kvcache import KVCache                                                   # noqa: E402
from tokenshark.llm import RawLLM                                                        # noqa: E402
from tokenshark.llm.ops import mxfp4_dequant                                             # noqa: E402
from tokenshark.plugins.ergo import ErgoHooks                                            # noqa: E402

torch.set_grad_enabled(False)

CFG = {"architectures": ["ErgoForCausalLM"], "model_type": "ergo", "hidden_size": 64, "num_hidden_layers": 5,
       "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 32,
       "moe_intermediate_size": 32, "first_dense_intermediate_size": 96, "shared_intermediate_size": 48,
       "num_dense_blocks": 1, "num_experts": 8, "num_experts_per_tok": 2, "moe_routing_method": "sigmoid_topk",
       "moe_routed_scaling_factor": 2 ** 0.5, "moe_expert_output_rms_norm": True, "moe_latent_size": 0,
       "global_attention_every_n_layers": 4, "local_attention_window": 4, "global_attention_scale": None,
       "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "vocab_size": 300, "tie_word_embeddings": False,
       "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0, "max_position_embeddings": 4096,
       "quantization_config": {"quant_method": "mxfp4"}}


def e2m1(nib: torch.Tensor) -> torch.Tensor:
    """FP4 E2M1 decoded from its bits (sign · 2^(exp-1) · (1 + m/2), subnormal at exp 0) - independent of the LUT."""
    s = torch.where(nib & 8 > 0, -1.0, 1.0)
    e, m = ((nib >> 1) & 3).float(), (nib & 1).float()
    return s * torch.where(e == 0, m * 0.5, torch.exp2(e - 1) * (1 + m / 2))


def ref_dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    vals = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2)
    vals[..., 0::2], vals[..., 1::2] = e2m1(packed & 15), e2m1(packed >> 4)
    return vals * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)


def make_ckpt(root: Path, seed=0) -> dict:
    """Random weights in the checkpoint's own names and layouts."""
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(seed)
    c = CFG
    d, H, kv, hd, E = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["num_experts"]
    r = lambda *s, sc=0.15: (torch.randn(*s, generator=g) * sc)                       # noqa: E731
    T = {"tok_embeddings.weight": r(c["vocab_size"], d, sc=1.0), "norm.weight": 1 + r(d, sc=0.1),
         "output.weight": r(c["vocab_size"], d).bfloat16()}
    for l in range(c["num_hidden_layers"]):
        p = f"layers.{l}."
        T.update({p + "attention.wqkv.weight": r((H + 2 * kv) * hd, d).bfloat16(),
                  p + "attention.wo.weight": r(d, H * hd).bfloat16(),
                  p + "attention.q_norm.weight": 1 + r(hd, sc=0.2), p + "attention.k_norm.weight": 1 + r(hd, sc=0.2),
                  p + "attention_norm.weight": 1 + r(d, sc=0.1), p + "post_attention_norm.weight": 1 + r(d, sc=0.1),
                  p + "ffn_norm.weight": 1 + r(d, sc=0.1), p + "post_ffn_norm.weight": 1 + r(d, sc=0.1),
                  p + "post_attention_residual.scale": r(d, sc=1.0), p + "post_ffn_residual.scale": r(d, sc=1.0)})
        if l == 0:
            F_ = c["first_dense_intermediate_size"]
            T.update({p + "feed_forward.up.weight": r(F_, d).bfloat16(), p + "feed_forward.down.weight": r(d, F_).bfloat16()})
            continue
        I, S = c["moe_intermediate_size"], c["shared_intermediate_size"]
        T.update({p + "feed_forward.gate_kernel": r(d, E, sc=0.3).bfloat16(),
                  p + "feed_forward.router_bias": r(E, sc=0.5),
                  p + "feed_forward.up_proj": torch.randint(0, 256, (E, I, d // 2), generator=g, dtype=torch.uint8),
                  p + "feed_forward.up_proj_scale": torch.randint(122, 126, (E, I, d // 32), generator=g, dtype=torch.uint8),
                  p + "feed_forward.down_proj": torch.randint(0, 256, (E, d, I // 2), generator=g, dtype=torch.uint8),
                  p + "feed_forward.down_proj_scale": torch.randint(122, 126, (E, d, I // 32), generator=g, dtype=torch.uint8),
                  p + "feed_forward.expert_output_norm.scale": 1 + r(E, d, sc=0.2),
                  p + "feed_forward.shared_up_proj": r(d, S).bfloat16(),      # [in, out] kernels
                  p + "feed_forward.shared_down_proj": r(S, d).bfloat16(),
                  p + "feed_forward.shared_expert_output_norm.scale": 1 + r(d, sc=0.2)})
    root.mkdir(parents=True, exist_ok=True)
    names = sorted(T)
    half = len(names) // 2                                        # two shards, like a real checkpoint
    for i, part in enumerate((names[:half], names[half:])):
        save_file({k: T[k].contiguous() for k in part}, str(root / f"model-0000{i + 1}-of-00002.safetensors"))
    (root / "config.json").write_text(json.dumps(CFG))
    return T


def rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def gate(branch, resid, w):
    g = torch.sigmoid(w)
    return g * branch + torch.sqrt(1 + g) * torch.exp(-0.5 * F.softplus(w)) * resid


def reference(T: dict, ids: list[int]) -> torch.Tensor:
    """Ergo's forward pass, float32, from the transformers code."""
    c = CFG
    d, H, kv, hd, E, k = (c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"],
                          c["num_experts"], c["num_experts_per_tok"])
    eps, n = c["rms_norm_eps"], len(ids)
    W = {k_: v.float() for k_, v in T.items() if v.dtype != torch.uint8}
    relu2 = lambda t: F.relu(t) ** 2                                                    # noqa: E731
    x = W["tok_embeddings.weight"][ids]
    pos = torch.arange(n, dtype=torch.float64)
    inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    ang = (pos[:, None] * inv[None]).repeat_interleave(2, -1)
    cos, sin = ang.cos().float(), ang.sin().float()

    def rope(t):                                               # interleaved pairs
        rot = torch.stack([-t[..., 1::2], t[..., 0::2]], -1).flatten(-2)
        return t * cos + rot * sin

    for l in range(c["num_hidden_layers"]):
        p = f"layers.{l}."
        glob = (l + 1) % c["global_attention_every_n_layers"] == 0
        h = rms(x, W[p + "attention_norm.weight"], eps)
        qkv = (h @ W[p + "attention.wqkv.weight"].T).view(n, H + 2 * kv, hd)
        q, kk, v = qkv[:, :H], qkv[:, H:H + kv], qkv[:, H + kv:]
        q, kk = rms(q, W[p + "attention.q_norm.weight"], eps), rms(kk, W[p + "attention.k_norm.weight"], eps)
        q, kk, v = q.transpose(0, 1), kk.transpose(0, 1), v.transpose(0, 1)
        if not glob:
            q, kk = rope(q), rope(kk)
        kk, v = kk.repeat_interleave(H // kv, 0), v.repeat_interleave(H // kv, 0)
        s = (q @ kk.transpose(1, 2)) / math.sqrt(hd)
        i_, j_ = torch.arange(n)[:, None], torch.arange(n)[None]
        ok = j_ <= i_
        if not glob:
            ok &= (i_ - j_) < c["local_attention_window"]
        a = torch.softmax(s.masked_fill(~ok, float("-inf")), -1) @ v
        a = a.transpose(0, 1).reshape(n, H * hd) @ W[p + "attention.wo.weight"].T
        x = gate(rms(a, W[p + "post_attention_norm.weight"], eps), x, W[p + "post_attention_residual.scale"])
        h = rms(x, W[p + "ffn_norm.weight"], eps)
        if l == 0:
            out = relu2(h @ W[p + "feed_forward.up.weight"].T) @ W[p + "feed_forward.down.weight"].T
        else:
            logits = h @ W[p + "feed_forward.gate_kernel"]
            sc = torch.sigmoid(logits)
            idx = (sc + W[p + "feed_forward.router_bias"]).topk(k, -1).indices
            wt = sc.gather(1, idx)
            wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * c["moe_routed_scaling_factor"]
            up = ref_dequant(T[p + "feed_forward.up_proj"], T[p + "feed_forward.up_proj_scale"])       # [E, I, d]
            dn = ref_dequant(T[p + "feed_forward.down_proj"], T[p + "feed_forward.down_proj_scale"])   # [E, d, I]
            out = torch.zeros(n, d)
            for t in range(n):
                for j in range(k):
                    e = int(idx[t, j])
                    oe = relu2(h[t] @ up[e].T) @ dn[e].T
                    oe = rms(oe, W[p + "feed_forward.expert_output_norm.scale"][e], eps)
                    out[t] += wt[t, j] * oe
            sh = relu2(h @ W[p + "feed_forward.shared_up_proj"]) @ W[p + "feed_forward.shared_down_proj"]
            out = out + rms(sh, W[p + "feed_forward.shared_expert_output_norm.scale"], eps)
        x = gate(rms(out, W[p + "post_ffn_norm.weight"], eps), x, W[p + "post_ffn_residual.scale"])
    return rms(x, W["norm.weight"], eps) @ W["output.weight"].T


def _forward(m: RawLLM, ids: list[int]) -> tuple[torch.Tensor, RunContext]:
    cache = KVCache(m.cfg.fingerprint(), m.cfg.n_layers, device="cpu")
    ctx = RunContext(interventions=[])
    ctx.capture = True
    out = m.forward(ids, [float(i) for i in range(len(ids))], "prompt", cache, list(range(m.cfg.n_layers)), ctx, 0,
                    lambda iv, o, n: [])
    return out, ctx


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    root = tmp_path_factory.mktemp("ergo") / "tiny-ergo"
    return root, make_ckpt(root)


IDS = [5, 17, 33, 8, 90, 41, 7, 120, 64, 3, 11, 29]


def test_mxfp4_decoding():
    packed = torch.arange(256, dtype=torch.uint8).view(4, 64)
    scales = torch.tensor([[120, 127, 130, 140]], dtype=torch.uint8).T.expand(4, 4).contiguous()
    assert torch.equal(mxfp4_dequant(packed, scales, torch.float32), ref_dequant(packed, scales))


def test_ergo_matches_reference(ckpt):
    root, T = ckpt
    m = RawLLM(root, "cpu", torch.float32, "device", 0, ErgoHooks())
    c = m.cfg
    assert sorted(m.moe_layers) == [1, 2, 3, 4] and c.moe["score"] == "sigmoid" and c.moe["norm_topk"]
    lay = m.moe_layers[1]
    assert lay["names"] == "stacked_up" and lay["mx"] and lay["bias"] and lay["expert_norm"] and lay["shared_norm"]
    assert not lay["shared_gated"] and lay["n"] == 8 and m.fused_qkv and m.res_gate and not m.gated_mlp
    assert [la.window for la in c.layers] == [4, 4, 4, None, 4]
    got, ctx = _forward(m, IDS)
    want = reference(T, IDS)
    assert torch.allclose(got, want, atol=2e-3, rtol=1e-3), float((got - want).abs().max())
    # routing: the bias picks, the unbiased sigmoids weigh (normalised, times the scaling factor)
    w = ctx.store["moe_w"][2][0]
    assert torch.allclose(w.sum(-1), torch.full((len(IDS),), CFG["moe_routed_scaling_factor"]), atol=1e-4)


def test_moe_stream_policy_same_logits(ckpt):
    root, _ = ckpt
    base, _ = _forward(RawLLM(root, "cpu", torch.float32, "device", 0, ErgoHooks()), IDS)
    m = RawLLM(root, "cpu", torch.float32, "moe_stream", 0, ErgoHooks(),
               {"ram_gb": 1.0, "expert_cache_gb": 0.0005})            # tiny cache: experts are evicted and re-read
    W = m.W
    assert W.policy == "moe_stream"
    assert all(t == "disk" for k, t in W.tier.items() if ".experts.up_proj" in k)
    assert W.tier["model.layers.1.mlp.gate.weight"] == "cpu"                       # no GPU: device tiers drop to RAM
    got, _ = _forward(m, IDS)
    assert torch.allclose(got, base, atol=1e-5)
    info = W.describe()
    assert info["cache"]["misses"] > 0 and "disk" in info["tiers"]["experts"]
    # a second run with a roomy cache reads nothing again
    m.W.placement["expert_cache_gb"] = 1.0
    _forward(m, IDS)
    before = dict(W.xstats)
    _forward(m, IDS)
    assert W.xstats["misses"] == before["misses"] and W.xstats["hits"] > before["hits"]


def test_expert_analytics_profile(ckpt, tmp_path, monkeypatch):
    """Prompt sets → routing record → usage summary, A/B contrast, one expert, co-activation."""
    from tests.make_tiny import make_tokenizer
    from tokenshark import expert_stats as xs
    from tokenshark.api import Lab
    root, _ = ckpt
    if not (root / "tokenizer.json").exists():
        make_tokenizer(root, vocab=CFG["vocab_size"])
    monkeypatch.setattr(xs, "STATS_DIR", tmp_path / "xs")
    lab = Lab(str(root), device="cpu", dtype="fp32", policy="moe_stream", placement={"expert_cache_gb": 0.01})
    assert lab.plugin.id == "ergo" and lab.info["moe"]["score"] == "sigmoid"
    sets = {"geo": ["The capital of France is Paris.", "The capital of Japan is Tokyo."],
            "code": ["1 2 3 4 5 6 7 8 9 10", "Hello world! 1 2 3"]}
    parts = list(xs.iter_profile(lab.adapter, lab.flow().to_dict(), lab.info, "tiny", "p1", sets, batch=3))
    assert parts[-1]["_progress"] == 1.0 and parts[-1]["profile"]["layers"] == [1, 2, 3, 4]
    prof = xs.load_profile("tiny", "p1")
    T = prof["meta"]["tokens"]
    s = xs.summary(prof)
    assert s["tokens"] == T and len(s["blocks"]) == 4
    for b in s["blocks"]:                                   # every token used k experts in every block
        assert abs(sum(b["usage"]) - CFG["num_experts_per_tok"]) < 1e-3 and 0 <= b["entropy"] <= 1
    assert s["most"][0]["share"] >= s["least"][0]["share"]
    c = xs.contrast(prof, "geo", "code")
    assert len(c["blocks"]) == 4 and all(0 <= b["js"] <= 1 for b in c["blocks"])
    assert c["tokens_a"] + c["tokens_b"] == T and c["for_a"][0]["z"] >= c["for_b"][0]["z"]
    x = xs.expert(prof, 2, s["most"][0]["expert"] if s["most"][0]["layer"] == 2 else 0)
    assert set(x["sets"]) == {"geo", "code"}
    co = xs.coactivation(prof, 1)
    assert co["tokens"] == T
    # the lockstep batch gives the same routing as running a prompt alone
    r = lab.run(sets["geo"][0], chat=False, max_new_tokens=0)
    for layer in (1, 4):                                   # default flow: block #layer runs layer `layer`
        assert torch.equal(r.routing(layer)[0].long().sort(-1).values,
                           prof["records"][0]["sel"][layer].long().sort(-1).values)
    assert [p["name"] for p in xs.list_profiles("tiny")] == ["p1"]


def test_ergo_ban_and_route(ckpt):
    root, _ = ckpt
    from tokenshark.flow import Intervention
    m = RawLLM(root, "cpu", torch.float32, "device", 0, ErgoHooks())
    _, ctx = _forward(m, IDS)
    sel = ctx.store["moe_sel"][1][0]
    top = int(torch.bincount(sel.reshape(-1).long(), minlength=8).argmax())
    cache = KVCache(m.cfg.fingerprint(), m.cfg.n_layers, device="cpu")
    iv = Intervention(node_id="x", pos=1, hook="router", op="ban", experts=str(top))
    c2 = RunContext(interventions=[iv])
    c2.capture = True
    n = len(IDS)
    m.forward(IDS, [float(i) for i in range(n)], "prompt", cache, list(range(m.cfg.n_layers)), c2, 0,
              lambda iv_, o, n_: list(range(n_)))
    assert top not in c2.store["moe_sel"][1][0].long().unique().tolist()


def test_lockstep_batch_pools_experts(ckpt, monkeypatch):
    """run_batch pools the tokens of all prompts at each MoE block (one expert pass for the whole batch); the logits
    match running each prompt alone, also when one prompt has a per-expert hook and computes its own experts."""
    from tests.make_tiny import make_tokenizer
    from tokenshark.api import Lab
    root, _ = ckpt
    if not (root / "tokenizer.json").exists():
        make_tokenizer(root, vocab=CFG["vocab_size"])
    lab = Lab(str(root), device="cpu", dtype="fp32", policy="moe_stream", placement={"expert_cache_gb": 0.01})
    prompts = ["The capital of France is", "def add(a, b): return", "Water boils at"]
    flows = [lab.flow(p, max_new_tokens=0).capture(expert_budget_mb=0) for p in prompts]   # no per-expert outputs
    flows.append(lab.flow(prompts[0], max_new_tokens=0).capture(expert_budget_mb=0))
    flows[-1].scale_expert(1, "0,1,2", 0.5)               # expert_out hook: this prompt runs its experts alone
    alone = [lab.run(f, keep=False).logits(-1) for f in flows]
    from tokenshark.llm.model import RawLLM
    pooled, orig = [], RawLLM._experts_pooled
    monkeypatch.setattr(RawLLM, "_experts_pooled", lambda self, lay, items, E, xn: (
        pooled.append(sum(i is not None for i in items)), orig(self, lay, items, E, xn))[1])
    together = [r.logits(-1) for r in lab.run_batch(flows)]
    assert max(pooled) == 4 and 3 in pooled               # all four pool, except the hooked prompt at its block
    for a, b in zip(alone, together):
        assert torch.allclose(a, b, atol=1e-4)
    assert not torch.allclose(alone[0], alone[-1], atol=1e-4)   # the hook did change that prompt


def test_resid_rows_last(ckpt):
    """capture(resid_rows="last") keeps one residual row per block and the final logits are unchanged."""
    from tests.make_tiny import make_tokenizer
    from tokenshark.api import Lab
    root, _ = ckpt
    if not (root / "tokenizer.json").exists():
        make_tokenizer(root, vocab=CFG["vocab_size"])
    lab = Lab(str(root), device="cpu", dtype="fp32", policy="moe_stream", placement={"expert_cache_gb": 0.01})
    full = lab.run("The capital of France is", max_new_tokens=0, keep=False)
    last = lab.run(lab.flow("The capital of France is", max_new_tokens=0).capture(resid_rows="last"), keep=False)
    assert full.captures["resid_post"][0].shape[0] == len(full.token_ids) > 1
    assert last.captures["resid_post"][0].shape[0] == 1 and last.captures["resid_pre"][0].shape[0] == 1
    assert torch.allclose(full.logits(-1), last.logits(-1), atol=1e-5)
