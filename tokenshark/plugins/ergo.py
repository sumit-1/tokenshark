"""Plugin: Amazon Ergo (Amazon-FMR/Ergo) - a 1.1-trillion-parameter mixture-of-experts decoder, 55B active.

Everything Ergo-specific lives in this file; the engine in tokenshark/llm/ only offers generic building blocks and
this plugin maps the checkpoint onto them through `ArchHooks` (tokenshark/llm/arch.py).

The architecture (64 blocks, d = 8192, 262k vocabulary):
- Attention: GQA 64 query / 8 KV heads of 128, one fused [q | k | v] projection, per-head QK RMSNorm. Three of every
  four blocks see a 512-token sliding window with RoPE (theta 1e6, interleaved pairs); every fourth block (3, 7, ...,
  63) attends globally with NO positional encoding at all.
- Sandwich norms (before and after attention and MLP), and instead of `x + branch` a learned per-channel residual
  gate: g = sigmoid(w), x = g * branch + sqrt(1 + g) * exp(-softplus(w) / 2) * x.
- Block 0 is dense: a 32768-wide squared-ReLU MLP (not gated).
- Blocks 1-63 are mixture of experts: 256 routed experts (4096-wide squared-ReLU MLPs, not gated), 8 per token,
  picked by a sigmoid router whose bias only shifts the choice (DeepSeek-V3 style load balancing); the 8 weights
  are the unbiased sigmoids normalised to 1 and multiplied by sqrt(8). Each expert's output is RMS-normalised with
  its own gain before it is weighted. One shared expert (8192 wide, own output RMSNorm) runs on every token.
- Expert weights are MXFP4 (4-bit E2M1 in blocks of 32 with a power-of-two scale): 626 GB on disk. Everything else
  is bf16 / fp32.

Weights policy: use 'moe_stream' (routers and norms on the GPU, shared experts on the GPU as far as VRAM allows,
attention in RAM, the routed experts read from disk when a token picks them, through an LRU cache in RAM).
"""
from __future__ import annotations

import re
from pathlib import Path

import torch

from ..llm.arch import ArchHooks
from ..weights import read_json
from . import register_plugin
from .causal_lm import CausalLMPlugin

# checkpoint name (after "layers.N.") -> engine name (after "model.layers.N.")
_LAYER_NAMES = {
    "attention.wqkv.weight": "self_attn.qkv_proj.weight",
    "attention.wo.weight": "self_attn.o_proj.weight",
    "attention.q_norm.weight": "self_attn.q_norm.weight",
    "attention.k_norm.weight": "self_attn.k_norm.weight",
    "attention_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "post_ffn_norm.weight": "post_feedforward_layernorm.weight",
    "post_attention_residual.scale": "attention_residual_gate.weight",
    "post_ffn_residual.scale": "feedforward_residual_gate.weight",
    "feed_forward.up.weight": "mlp.up_proj.weight",
    "feed_forward.down.weight": "mlp.down_proj.weight",
    "feed_forward.gate_kernel": "mlp.gate.weight",
    "feed_forward.router_bias": "mlp.gate.e_score_correction_bias",
    "feed_forward.up_proj": "mlp.experts.up_proj",
    "feed_forward.up_proj_scale": "mlp.experts.up_proj_scale",
    "feed_forward.down_proj": "mlp.experts.down_proj",
    "feed_forward.down_proj_scale": "mlp.experts.down_proj_scale",
    "feed_forward.expert_output_norm.scale": "mlp.experts.post_expert_norm.weight",
    "feed_forward.shared_up_proj": "mlp.shared_experts.up_proj.weight",
    "feed_forward.shared_down_proj": "mlp.shared_experts.down_proj.weight",
    "feed_forward.shared_expert_output_norm.scale": "mlp.shared_experts.norm.weight",
}
_TOP_NAMES = {"tok_embeddings.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
              "output.weight": "lm_head.weight"}
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")


def ergo_weight_names(keys: list[str]) -> dict[str, str]:
    """{engine name: checkpoint name} for every tensor of an Ergo checkpoint."""
    out = {}
    for k in keys:
        if k in _TOP_NAMES:
            out[_TOP_NAMES[k]] = k
            continue
        m = _LAYER_RE.match(k)
        if m and m.group(2) in _LAYER_NAMES:
            out[f"model.layers.{m.group(1)}.{_LAYER_NAMES[m.group(2)]}"] = k
    return out


def interleaved_to_half(head_dim: int) -> torch.Tensor:
    """Ergo rotates adjacent pairs (0,1), (2,3), ...; the engine rotates (j, j + head_dim/2). Reordering each head's
    dimensions as [0, 2, 4, ..., 1, 3, 5, ...] turns one into the other (q·k is unchanged by a shared reordering)."""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


class ErgoHooks(ArchHooks):
    def normalize_config(self, hf: dict, top: dict) -> dict:
        if hf.get("global_attention_scale") not in (None, 1, 1.0):
            raise ValueError("This Ergo checkpoint scales global attention (global_attention_scale), which the "
                             "plugin does not implement yet.")
        if int(hf.get("moe_latent_size") or 0):
            raise ValueError("Ergo checkpoints with a latent MoE projection (moe_latent_size > 0) are not supported.")
        n = int(hf["num_hidden_layers"])
        every = int(hf.get("global_attention_every_n_layers") or 4)
        hf["layer_types"] = ["sliding_attention" if (i + 1) % every else "full_attention" for i in range(n)]
        hf["sliding_window"] = int(hf.get("local_attention_window") or 512)
        theta = float(hf.get("rope_theta") or 1e6)
        hf["rope_parameters"] = {"sliding_attention": {"rope_type": "default", "rope_theta": theta},
                                 "full_attention": {"rope_type": "none"}}
        hf["hidden_act"] = "relu2"
        hf["norm_topk_prob"] = True
        hf["routed_scaling_factor"] = float(hf.get("moe_routed_scaling_factor") or 1.0)
        hf["scoring_func"] = "sigmoid" if str(hf.get("moe_routing_method", "sigmoid")).startswith("sigmoid") \
            else "softmax"
        return hf

    def weight_names(self, keys: list[str], cfg) -> dict[str, str] | None:
        return ergo_weight_names(keys) if "tok_embeddings.weight" in keys else None

    def weight_transform(self, cfg):
        hd, nq, nkv, d = cfg.head_dim, cfg.n_heads, cfg.n_kv, cfg.hidden
        perm = interleaved_to_half(hd)

        def tf(name: str, t: torch.Tensor) -> torch.Tensor:
            if name.endswith("mlp.gate.weight") and t.dim() == 2 and t.shape[0] == d and t.shape[1] != d:
                return t.T.contiguous()                       # stored as a [d, experts] kernel
            if name.endswith("self_attn.qkv_proj.weight"):
                q = t[:nq * hd].view(nq, hd, -1)[:, perm].reshape(nq * hd, -1)
                k = t[nq * hd:(nq + nkv) * hd].view(nkv, hd, -1)[:, perm].reshape(nkv * hd, -1)
                return torch.cat([q, k, t[(nq + nkv) * hd:]], 0)
            if name.endswith(("mlp.shared_experts.up_proj.weight", "mlp.shared_experts.down_proj.weight")):
                return t.T.contiguous()                       # stored as [in, out] kernels (like the router)
            if name.endswith(("self_attn.q_norm.weight", "self_attn.k_norm.weight")) and t.shape[-1] == hd:
                return t[perm]
            return t
        return tf


@register_plugin
class ErgoPlugin(CausalLMPlugin):
    id = "ergo"
    name = "Amazon Ergo (1.1T MoE, MXFP4)"
    summary = ("Amazon Ergo: 64 blocks with 3:1 sliding-window : global (no-RoPE) attention, residual gates, and 63 "
               "mixture-of-experts blocks of 256 squared-ReLU experts (8 per token, sigmoid router) plus a shared "
               "expert. Runs with the 'moe_stream' weights policy: routers on the GPU, experts streamed from disk.")
    priority = 10
    default_models = [
        {
            "id": "ergo",
            "plugin": "ergo",
            "family": "causal_lm",
            "repo": "Amazon-FMR/Ergo",
            "size_gb": 626.0,
            "notes": ("1.1T-parameter MoE (55B active): 64 blocks, 256 experts (8 per token) + 1 shared, MXFP4 "
                      "experts. Use weights 'MoE stream': routers + shared experts on the GPU, experts read from "
                      "disk. Seconds per token; 626 GB download."),
        },
    ]

    @classmethod
    def matches(cls, root: Path, spec: dict | None = None) -> bool:
        if spec and spec.get("plugin") == cls.id:
            return True
        return read_json(root / "config.json").get("model_type") == "ergo"

    @classmethod
    def arch_hooks(cls) -> ArchHooks:
        return ErgoHooks()
