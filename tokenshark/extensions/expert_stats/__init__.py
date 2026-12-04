"""Expert analytics extension (`tokenshark.extensions.expert_stats`): usage statistics of a mixture-of-experts
model over prompt sets, A/B contrasts between sets, per-expert profiles. See tokenshark/expert_stats.py."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ... import expert_stats as xs
from ...registry import LOADED
from ...sdk import FeaturePlugin, register_extension
from ...server.app import _need
from ...tasks import TASKS

router = APIRouter()


def _moe():
    adapter, info = _need("lm_tools", "Expert analytics")
    if not adapter.cfg.moe:
        raise HTTPException(400, "The loaded model is not a mixture of experts.")
    return adapter, info


def _model_id() -> str:
    if not LOADED.info:
        raise HTTPException(400, "Load a model first.")
    return LOADED.info["model_id"]


def _prof(name: str) -> dict:
    try:
        return xs.load_profile(_model_id(), name)
    except ValueError as e:
        raise HTTPException(404, str(e))


def _guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except (ValueError, KeyError, IndexError) as e:
        raise HTTPException(400, str(e).strip("'\""))


class ProfileReq(BaseModel):
    name: str
    sets: dict[str, list[str]]
    flow: dict
    chat: bool = False
    system: str | None = None
    batch: int = 8


@router.get("/api/expert_stats")
def profiles():
    return xs.list_profiles(_model_id())


@router.post("/api/expert_stats/profile")
def start_profile(req: ProfileReq):
    adapter, info = _moe()
    model_id = _model_id()
    n = sum(len([p for p in v if p.strip()]) for v in req.sets.values())
    if not n:
        raise HTTPException(400, "Give at least one prompt.")
    try:
        xs._safe(req.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    t = TASKS.new("analysis", f"expert profile '{req.name}' ({n} prompts)", group="expert_stats")
    TASKS.start(t, lambda: xs.iter_profile(adapter, req.flow, info, model_id, req.name, req.sets, req.chat,
                                           max(1, min(64, req.batch)), req.system), weights=adapter.model.W)
    return {"task": t.summary(), "result": None, "status": t.status}


@router.get("/api/expert_stats/{name}/summary")
def prof_summary(name: str, top: int = 25):
    return _guard(xs.summary, _prof(name), top)


@router.get("/api/expert_stats/{name}/contrast")
def prof_contrast(name: str, a: str, b: str, top: int = 30):
    return _guard(xs.contrast, _prof(name), a, b, top)


@router.get("/api/expert_stats/{name}/expert")
def prof_expert(name: str, layer: int, index: int):
    return _guard(xs.expert, _prof(name), layer, index)


@router.get("/api/expert_stats/{name}/coact")
def prof_coact(name: str, layer: int):
    return _guard(xs.coactivation, _prof(name), layer)


@router.delete("/api/expert_stats/{name}")
def prof_delete(name: str):
    _guard(xs.delete_profile, _model_id(), name)
    return {"ok": True}


@register_extension
class ExpertStatsPlugin(FeaturePlugin):
    id = "expert_stats"
    name = "Expert analytics (MoE usage across prompt sets)"
    version = "0.1.0"
    view_type = "diagnose"
    default_enabled = True
    description = ("Run sets of prompts through a mixture-of-experts model and study its experts like a dataset: "
                   "most and least used, dead experts, load balance per block, A/B contrasts between prompt sets "
                   "(which experts a topic uses), per-expert token profiles and co-activation.")
    families = ("causal_lm",)
    router = router
    ui_tabs = ({"id": "expert_stats", "label": "Expert analytics", "only_moe": True},)
