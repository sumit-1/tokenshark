"""Weight store with offloading.

Every raw module asks the store for a tensor by name: ``W("model.layers.3.mlp.up_proj.weight")``.
Where that tensor lives is a policy, so the same model code runs on a big GPU or a school laptop:

    device   all weights resident on the compute device (fastest)
    cpu      all weights resident in RAM, copied to the device when used
    disk     nothing resident: each layer is read from the memory-mapped files when it runs,
             then freed. A 70B model needs only ~1 layer (~1.7 GB bf16) of memory at a time.
    auto     pick from model size vs free memory

`keep_layers` keeps the first N blocks resident on the device even under cpu/disk (llama.cpp-style
"GPU layers"). Formats: Hugging Face safetensors (single or sharded) and Meta consolidated .pth.
"""
from __future__ import annotations

import contextlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable

import torch

try:
    import psutil
except ImportError:  # optional
    psutil = None


def _available_ram_bytes() -> int:
    if psutil is not None:
        return int(psutil.virtual_memory().available)
    if os.name == "nt":
        try:
            import ctypes

            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 8 << 30

_LAYER_RE = re.compile(r"(?:layers|blocks|transformer_blocks)\.(\d+)\.")


# ------------------------------------------------------------------ load progress (set by the registry while loading)
_REPORTERS: dict = {"phase": None, "bytes": None}


def report_phase(msg: str):
    from .logs import log
    log.info(msg)
    if _REPORTERS["phase"]:
        _REPORTERS["phase"](msg)


def report_bytes(done: int, total: int, speed: float, what: str):
    if _REPORTERS["bytes"]:
        _REPORTERS["bytes"](done, total, speed, what)


_DT_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
            "F8_E4M3": 1, "F8_E5M2": 1}
_DT_TORCH = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
             "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
             "BOOL": torch.bool, "F8_E4M3": getattr(torch, "float8_e4m3fn", torch.uint8),
             "F8_E5M2": getattr(torch, "float8_e5m2", torch.uint8)}


_PIN = None


def _pin_slabs() -> bool:
    """Read expert slabs into page-locked memory (TOKENSHARK_PIN_SLABS=1, needs CUDA). Off by default: PyTorch's
    pinned-memory allocator rounds each block up to a power of two, so a cache of 16.7 MB slabs takes twice its
    budget in RAM that cannot be paged out, for a small gain in copy speed."""
    global _PIN
    if _PIN is None:
        import os
        _PIN = torch.cuda.is_available() and os.environ.get("TOKENSHARK_PIN_SLABS", "0") == "1"
    return _PIN


class _SafetensorsFile:
    """Minimal safetensors reader using ordinary file reads - no memory map.

    With a memory map, every page of a 4 GB shard that a block touches stays in the process's working set
    (Windows counts it as used RAM), so streaming a 55 GB model 'fills' memory and the machine starts paging.
    A plain read copies the tensor into a buffer we own; when the block is done the buffer is freed."""

    def __init__(self, path: Path):
        import struct
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        self.base = 8 + n
        self.meta = header                      # name -> {"dtype", "shape", "data_offsets": [start, end]}
        self.lock = threading.Lock()
        self._local = threading.local()         # one file handle per thread: parallel reads of one shard

    def keys(self):
        return self.meta.keys()

    def close(self):
        """Close this thread's handle (other threads' handles close when they are garbage-collected)."""
        fh = getattr(self._local, "fh", None)
        if fh is not None:
            fh.close()
            self._local.fh = None

    def shape(self, name):
        return tuple(self.meta[name]["shape"])

    def dtype(self, name) -> str:
        return self.meta[name]["dtype"]

    def nbytes(self, name):
        a, b = self.meta[name]["data_offsets"]
        return b - a

    def _read_range(self, start: int, length: int) -> bytearray:
        fh = getattr(self._local, "fh", None)
        if fh is None:
            fh = self._local.fh = open(self.path, "rb", buffering=0)
        buf = bytearray(length)
        fh.seek(self.base + start)
        view, got = memoryview(buf), 0
        while got < length:
            r = fh.readinto(view[got:])
            if not r:
                raise IOError(f"unexpected end of {self.path}")
            got += r
        return buf

    def get_slab(self, name, i: int) -> torch.Tensor:
        """Entry i along the first dimension of a stacked tensor (one expert of [experts, ...]), read alone."""
        m = self.meta[name]
        a, b = m["data_offsets"]
        n0 = m["shape"][0]
        if not 0 <= i < n0:
            raise IndexError(f"{name}: index {i} outside 0..{n0 - 1}")
        size = (b - a) // n0
        dt = _DT_TORCH[m["dtype"]]
        if _pin_slabs():
            # read straight into page-locked memory: the copy to the GPU is then a full-speed DMA (pageable
            # memory goes through a staging copy at a fraction of that), and the buffer is not zero-filled first
            t = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            self._read_into(a + i * size, memoryview(t.numpy()))
            return t.view(dt).reshape(m["shape"][1:])
        return torch.frombuffer(self._read_range(a + i * size, size), dtype=dt).reshape(m["shape"][1:])

    def _read_into(self, start: int, view: memoryview):
        fh = getattr(self._local, "fh", None)
        if fh is None:
            fh = self._local.fh = open(self.path, "rb", buffering=0)
        fh.seek(self.base + start)
        got, length = 0, len(view)
        while got < length:
            r = fh.readinto(view[got:])
            if not r:
                raise IOError(f"unexpected end of {self.path}")
            got += r

    def get(self, name) -> torch.Tensor:
        m = self.meta[name]
        a, b = m["data_offsets"]
        dt = _DT_TORCH[m["dtype"]]
        if b == a:
            return torch.empty(m["shape"], dtype=dt)
        return torch.frombuffer(self._read_range(a, b - a), dtype=dt).reshape(m["shape"])

    def get_rows(self, name, ids) -> torch.Tensor:
        """Selected rows of a 2-D tensor (embedding lookup) without reading the whole matrix."""
        m = self.meta[name]
        a, _ = m["data_offsets"]
        rows, cols = m["shape"]
        dt = _DT_TORCH[m["dtype"]]
        rb = cols * _DT_SIZE[m["dtype"]]
        out = [torch.frombuffer(self._read_range(a + i * rb, rb), dtype=dt) for i in ids]
        return torch.stack(out) if out else torch.empty(0, cols, dtype=dt)


_ROUTER_RE = re.compile(r"\.(mlp|block_sparse_moe)\.gate\.(weight|e_score_correction_bias)$")


def weight_class(name: str) -> str:
    """What a tensor is, from its (canonical) name - used by the tiered 'moe_stream' placement:
    router · norm · shared · experts · attn · mlp · embed · head · other."""
    if _ROUTER_RE.search(name):
        return "router"
    if "post_expert_norm" in name or "residual_gate" in name or name.endswith("layer_scalar"):
        return "norm"
    if ".shared_expert" in name:
        return "shared"
    if ".experts." in name:
        return "experts"
    if re.search(r"norm[^.]*\.weight$", name):
        return "norm"
    if ".self_attn." in name or ".linear_attn." in name:
        return "attn"
    if ".mlp." in name or ".block_sparse_moe." in name or ".adapter." in name:
        return "mlp"
    if "embed_tokens" in name:
        return "embed"
    if name.startswith("lm_head"):
        return "head"
    return "other"


# Defaults of the 'moe_stream' policy: where each class of weight lives. Routers, norms and shared experts are
# small or used by every token, so they go to the GPU first; attention and dense MLPs stay in RAM; the routed
# experts are read from disk when a token picks them, through an LRU cache in RAM.
MOE_STREAM_DEFAULTS = {"router": "device", "norm": "device", "shared": "device", "attn": "cpu", "mlp": "cpu",
                       "head": "cpu", "embed": "disk", "other": "cpu", "experts": "disk"}
_CLASS_ORDER = ("router", "norm", "other", "shared", "head", "attn", "mlp", "embed")


class WeightStore:
    def __init__(self, root: str | Path, device: str, dtype: torch.dtype, policy: str = "auto",
                 keep_layers: int = 0, name_map: dict[str, str] | None = None,
                 transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None, files: list[Path] | None = None,
                 skip_prefixes: tuple[str, ...] = (), rename: Callable[[list[str]], dict[str, str]] | None = None,
                 placement: dict | None = None):
        """rename: builds name_map from the checkpoint's keys (model plugins whose checkpoints use their own names).
        placement: options of the 'moe_stream' policy - {"where": {class: device|cpu|disk}, "device_gb",
        "ram_gb", "expert_cache_gb"} (see weight_class / MOE_STREAM_DEFAULTS)."""
        self.root = Path(root)
        self.device = device
        self.dtype = dtype
        self.name_map = name_map            # canonical name -> name in the checkpoint (None = identity)
        self.transform = transform
        self.placement = dict(placement or {})
        self.tier: dict[str, str] = {}      # moe_stream: where each canonical weight ended up
        self._xcache: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()   # LRU of streamed expert weights
        self._xbytes = 0
        self.xstats = {"hits": 0, "misses": 0, "bytes_read": 0, "seconds": 0.0}
        self.keep_layers = keep_layers
        self.lock = threading.Lock()
        self._handles: dict[Path, object] = {}
        self._index: dict[str, Path] = {}
        self._pth: dict[str, torch.Tensor] = {}
        self._resident: dict[str, torch.Tensor] = {}
        self._held: dict[str, torch.Tensor] | None = None
        self._held_device: dict[str, torch.Tensor] | None = None
        self._held_xbytes, self._held_xbudget = 0, 0
        self._fill_lock = threading.RLock()
        self._lora = None                   # optional LoRAOverlay attached to this store
        self._quant = None                  # optional QuantOverlay (rounds block weights to a few bits)
        self._extra: dict[str, torch.Tensor] = {}   # weights that are not in the files: added blocks, adapter layers
        self.bytes_read = 0
        report_phase(f"opening weight files in {self.root}")
        self._discover(files)
        if rename is not None:
            self.name_map = rename(list(self._index))
        # Multimodal checkpoints keep the language model under model.language_model.* (vision under model.visual.*,
        # multi-token-prediction heads under mtp.*). Model code always asks for model.layers.… names.
        self.alias = None
        if "model.embed_tokens.weight" not in self._index and "model.language_model.embed_tokens.weight" in self._index:
            self.alias = ("model.", "model.language_model.")
        # Keys the language path never reads (not preloaded, not aliased); model plugins add their own.
        self.skip_prefixes = ("mtp.", "model.visual.", "visual.", "model.mtp.", *skip_prefixes)
        self.total_bytes = self._estimate_bytes()
        self.policy = self._choose(policy)
        report_phase(f"weights: {self.total_bytes / 2**30:.1f} GB in {len(set(self._index.values()))} files · policy "
                     f"'{self.policy}'" + (" (nothing preloaded: each block is read from disk when it runs)"
                                           if self.policy == "disk" and not keep_layers else ""))
        if self.policy == "moe_stream":
            self._place_tiered()
        elif self.policy in ("device", "cpu") or keep_layers:
            self._preload()

    # ---------------------------------------------------------------- moe_stream: tiered placement + expert cache
    def _place_tiered(self):
        """Every weight gets a tier from its class (placement["where"], defaults MOE_STREAM_DEFAULTS). GPU and RAM
        have byte budgets; a weight that does not fit its tier drops to the next one (device → cpu → disk).
        Classes are placed in _CLASS_ORDER, layers in order, so the first blocks win when a budget runs out."""
        where = {**MOE_STREAM_DEFAULTS, **(self.placement.get("where") or {})}
        if self.device != "cuda":
            where = {k: ("cpu" if v == "device" else v) for k, v in where.items()}
        gb = 2 ** 30
        if self.device == "cuda":
            free, _ = torch.cuda.mem_get_info()
            dev_budget = float(self.placement.get("device_gb") or max(0.0, free / gb - 2.5)) * gb
        else:
            dev_budget = 0.0
        ram_budget = float(self.placement.get("ram_gb") or _available_ram_bytes() * 0.55 / gb) * gb
        self.placement.setdefault("expert_cache_gb", max(1.0, min(16.0, ram_budget / gb * 0.3)))
        names = [k for k in self._all_names()]
        cls = {k: weight_class(k) for k in names}
        rank = {c: i for i, c in enumerate(_CLASS_ORDER)}
        order = sorted((k for k in names if cls[k] != "experts"),
                       key=lambda k: (rank.get(cls[k], 99), self._layer_of(k) or 0, k))
        # the expert cache comes out of the RAM budget first
        left = {"device": dev_budget, "cpu": ram_budget - float(self.placement["expert_cache_gb"]) * gb}
        plan = []
        for k in order:
            size = self._nbytes(self._src(k))
            tier = where.get(cls[k], "cpu")
            if size >= 64 * 2 ** 20 and tier in ("device", "cpu"):      # small tensors always fit
                if tier == "device" and left["device"] < size:
                    tier = "cpu"
                if tier == "cpu" and left["cpu"] < size:
                    tier = "disk"
            if tier in left:
                left[tier] -= size
            self.tier[k] = tier
            if tier != "disk":
                plan.append((k, tier))
        for k in names:
            if cls[k] == "experts":
                self.tier[k] = "disk"
        total = sum(self._nbytes(self._src(k)) for k, _ in plan)
        report_phase(f"moe_stream: {total / gb:.1f} GB resident (GPU {sum(self._nbytes(self._src(k)) for k, t in plan if t == 'device') / gb:.1f} GB), "
                     f"experts streamed from disk through a {self.placement['expert_cache_gb']:.1f} GB RAM cache")
        done, t0, last = 0, time.time(), 0.0
        for k, tier in plan:
            target = self.device if tier == "device" else "cpu"
            raw = self._read(self._src(k))
            if raw.is_floating_point() and raw.numel() * raw.element_size() < 4 * 2 ** 20:
                # small tensors (norms, routers' biases, residual gates) keep their stored precision
                self._resident[k] = (self.transform(k, raw) if self.transform else raw).to(target)
            else:
                self._resident[k] = self._prepare(k, raw, target, True)
            done += self._nbytes(self._src(k))
            now = time.time()
            if now - last > 0.3 or done == total:
                report_bytes(done, total, done / max(now - t0, 1e-6), "weights → GPU / RAM")
                last = now

    def _cache_put(self, key, t: torch.Tensor):
        nb = t.numel() * t.element_size()
        limit = float(self.placement.get("expert_cache_gb") or 0) * 2 ** 30
        with self.lock:
            if key in self._xcache:
                return
            self._xcache[key] = t
            self._xbytes += nb
            while self._xbytes > limit and self._xcache:
                _, old = self._xcache.popitem(last=False)
                self._xbytes -= old.numel() * old.element_size()

    def _cache_get(self, key):
        with self.lock:
            t = self._xcache.get(key)
            if t is not None:
                self._xcache.move_to_end(key)
            return t

    def slab(self, name: str, i: int) -> torch.Tensor:
        """Entry i of a stacked tensor [n, ...] in its stored dtype on the CPU (one expert of a stacked expert
        weight), without reading the rest. Streamed weights go through the expert cache."""
        t = self._resident.get(name)
        if t is not None:
            return t[i]
        key = (name, i)
        hit = self._cache_get(key)
        if hit is not None:
            self.xstats["hits"] += 1
            return hit
        t0 = time.time()
        src = self._src(name)
        if self._pth:
            t = self._pth[src][i]
        else:
            t = self._handles[self._index[src]].get_slab(src, i)
        nb = t.numel() * t.element_size()
        self.bytes_read += nb
        self.xstats["misses"] += 1
        self.xstats["bytes_read"] += nb
        self.xstats["seconds"] += time.time() - t0
        if self.policy == "moe_stream" or self._held is not None:
            self._cache_put(key, t)
        return t

    def slab_named(self, name: str) -> torch.Tensor:
        """A whole (per-expert) weight in its stored dtype on the CPU, through the expert cache."""
        t = self._cache_get((name, None))
        if t is not None:
            self.xstats["hits"] += 1
            return t
        src = self._src(name)
        if src not in self._index:
            raise KeyError(f"weight '{src}' not found")
        t0 = time.time()
        t = self._prepare(name, self._read(src), "cpu", compact=True)
        self.xstats["misses"] += 1
        self.xstats["bytes_read"] += t.numel() * t.element_size()
        self.xstats["seconds"] += time.time() - t0
        self._cache_put((name, None), t)
        return t

    def prefetch(self, items: list[tuple[str, int]], workers: int = 8):
        """Read many expert slabs at once (NVMe drives are fastest with many reads in flight)."""
        todo = [(n, i) for n, i in items if self._cache_get((n, i)) is None and n not in self._resident]
        if len(todo) < 2 or self.policy != "moe_stream":
            return
        with ThreadPoolExecutor(min(workers, len(todo))) as ex:
            list(ex.map(lambda a: self.slab(*a), todo))

    def dtype_of(self, name: str) -> str | None:
        src = self._src(name)
        if src not in self._index:
            return None
        if self._pth:
            return str(self._pth[src].dtype).replace("torch.", "")
        return self._handles[self._index[src]].dtype(src)

    def exact(self, name: str) -> torch.Tensor:
        """The weight on the compute device in its stored precision (e.g. a float32 router bias stays float32)."""
        t = self._resident.get(name)
        if t is None:
            t = self._read(self._src(name))
            if self.transform is not None:
                t = self.transform(name, t)
        return t.to(self.device)

    def cache_info(self) -> dict:
        return {"expert_cache_gb": round(self._xbytes / 2 ** 30, 2),
                "expert_cache_limit_gb": round(float(self.placement.get("expert_cache_gb") or 0), 2),
                "cached": len(self._xcache), **{k: (round(v, 2) if isinstance(v, float) else v)
                                                 for k, v in self.xstats.items()}}

    # ---------------------------------------------------------------- discovery
    def _discover(self, files):
        files = files or sorted(self.root.glob("*.safetensors"))
        half = [f for f in files if ".fp16." in f.name]
        full = [f for f in files if ".fp16." not in f.name]
        if half and full:      # both variants downloaded: use the one matching the compute dtype
            files = half if self.dtype in (torch.float16, torch.bfloat16) else full
        if files:
            for f in files:
                h = _SafetensorsFile(f)
                self._handles[f] = h
                for k in h.keys():
                    self._index[k] = f
            return
        bins = sorted(self.root.glob("*.bin"))
        if bins:
            for b in bins:
                sd = torch.load(str(b), map_location="cpu", mmap=True, weights_only=True)
                self._pth.update(sd)
                for k in sd:
                    self._index[k] = b
            return
        pths = sorted(self.root.glob("consolidated.*.pth"))
        if pths:
            if len(pths) > 1:
                raise ValueError("Multi-shard Meta checkpoints (tensor-parallel) are not supported; use the "
                                 "Hugging Face safetensors version of this model.")
            sd = torch.load(str(pths[0]), map_location="cpu", mmap=True, weights_only=True)
            self._pth = sd
            for k in sd:
                self._index[k] = pths[0]
            return
        raise FileNotFoundError(f"No .safetensors or consolidated.*.pth weights in {self.root}")

    def _estimate_bytes(self) -> int:
        total = 0
        for f in set(self._index.values()):
            total += f.stat().st_size
        return total

    def _choose(self, policy: str) -> str:
        if policy != "auto":
            return policy
        need = self.total_bytes * 1.15          # resident weights stay in their stored (usually bf16) size
        if self.device == "cuda":
            free, _ = torch.cuda.mem_get_info()
            if need < free:
                return "device"
        ram = _available_ram_bytes()
        if self.device == "cpu":
            return "device" if need < ram * 0.7 else "disk"
        return "cpu" if need < ram * 0.7 else "disk"

    # ---------------------------------------------------------------- access
    def keys(self) -> list[str]:
        return list(self._index.keys())

    def has(self, name: str) -> bool:
        return name in self._extra or self._src(name) in self._index

    def _src(self, name: str) -> str:
        if self.name_map:
            return self.name_map.get(name, name)
        if self.alias and name not in self._index and name.startswith(self.alias[0]):
            aliased = self.alias[1] + name[len(self.alias[0]):]
            if aliased in self._index or not name.startswith(self.skip_prefixes):
                return aliased
        return name

    def shape(self, name: str):
        if name in self._extra:
            return tuple(self._extra[name].shape)
        src = self._src(name)
        if src not in self._index:
            return None
        if self._pth:
            return tuple(self._pth[src].shape)
        return self._handles[self._index[src]].shape(src)

    def _read(self, src: str) -> torch.Tensor:
        f = self._index[src]
        if self._pth:
            t = self._pth[src]
        else:
            t = self._handles[f].get(src)
        self.bytes_read += t.numel() * t.element_size()
        return t

    def _layer_of(self, name: str) -> int | None:
        m = _LAYER_RE.search(name)
        return int(m.group(1)) if m else None

    def _prepare(self, name: str, t: torch.Tensor, device: str, compact: bool = False) -> torch.Tensor:
        """compact=True (resident copies): keep a smaller stored dtype (bf16 checkpoint, fp32 compute on CPU) and
        convert when the weight is used - halves the RAM a resident 27B model needs."""
        if self.transform is not None:
            t = self.transform(name, t)
        if t.is_floating_point():
            if not (compact and t.element_size() < torch.empty(0, dtype=self.dtype).element_size()):
                t = t.to(dtype=self.dtype)
        return t.to(device)

    def _nbytes(self, src: str) -> int:
        if self._pth:
            t = self._pth[src]
            return t.numel() * t.element_size()
        return self._handles[self._index[src]].nbytes(src)

    def _preload(self):
        names = [k for k in self._all_names()
                 if self.policy in ("device", "cpu") or ((self._layer_of(k) is not None) and self._layer_of(k) < self.keep_layers)]
        total = sum(self._nbytes(self._src(k)) for k in names)
        where = "GPU" if self.device == "cuda" and self.policy == "device" else "RAM"
        report_phase(f"reading {total / 2**30:.1f} GB of weights into {where}")
        done, t0, last = 0, time.time(), 0.0
        for k in names:
            self._preload_one(k)
            done += self._nbytes(self._src(k))
            now = time.time()
            if now - last > 0.3 or done == total:
                report_bytes(done, total, done / max(now - t0, 1e-6), f"weights → {where}")
                last = now

    def _preload_one(self, k):
        layer = self._layer_of(k)
        if self.policy == "device":
            target = self.device
        elif self.policy == "cpu":
            target = self.device if (layer is not None and layer < self.keep_layers) else "cpu"
        else:                                                    # disk + keep_layers
            target = self.device
        t = self._prepare(k, self._read(self._src(k)), target, True)
        self._resident[k] = t

    def _all_names(self):
        if self.name_map:
            yield from (k for k, v in self.name_map.items() if v in self._index)
            return
        for k in self._index:
            if k.startswith(self.skip_prefixes):        # vision tower / MTP heads: not used by the text path
                continue
            if self.alias and k.startswith(self.alias[1]):
                yield self.alias[0] + k[len(self.alias[1]):]
            else:
                yield k

    @contextlib.contextmanager
    def hold(self, keep: dict | None = None):
        """Inside this block, weights read from disk are kept (in their stored dtype) until the block ends.
        Analyses that run the same few blocks many times (decode-through-k for every layer) then read each
        block once per request instead of once per layer. `keep` lets a task carry its kept weights across
        several blocks of work (with other tasks running in between)."""
        outer = self._held
        self._held = keep if keep is not None else ({} if outer is None else outer)
        try:
            yield
        finally:
            self._held = outer

    @contextlib.contextmanager
    def hold_device(self, keep: dict | None = None):
        """Inside this block, weights already moved to `self.device` in `self.dtype` are cached until exit.
        Used by lockstep batch execution (`run_batch`) so a block's weights are streamed to the GPU once
        across an entire batch of prompts or intervention flows, then freed before the next block."""
        outer = self._held_device
        self._held_device = keep if keep is not None else ({} if outer is None else outer)
        if outer is None:                                  # room for expert slabs kept on the device (slab_device)
            self._held_xbytes, self._held_xbudget = 0, self._device_spare()
        try:
            yield
        finally:
            self._held_device = outer

    def _device_spare(self) -> int:
        """Bytes of device memory expert slabs may take inside one hold_device() scope: placement["held_expert_gb"],
        default 0. Lockstep batches pool their tokens at each MoE block (model.MoEBatch), so every expert is used
        once per block anyway; keeping slabs on the GPU would only crowd it (on Windows the driver then spills GPU
        memory into system RAM, which is far slower)."""
        gb = self.placement.get("held_expert_gb") if isinstance(self.placement, dict) else None
        return int(float(gb) * 2 ** 30) if gb else 0

    def slab_device(self, name: str, i: int) -> torch.Tensor:
        """slab() moved to the compute device. Inside hold_device() (lockstep batches) the device copy is kept
        for the rest of the block while there is room, so a batch moves each expert to the GPU once instead of
        once per prompt."""
        held = self._held_device
        key = f"{name}#{i}"
        if held is not None:
            t = held.get(key)
            if t is not None:
                return t
        t = self.slab(name, i).to(self.device, non_blocking=True)
        if held is not None:
            nb = t.numel() * t.element_size()
            if self._held_xbytes + nb <= self._held_xbudget:
                held[key] = t
                self._held_xbytes += nb
        return t

    def compact(self, name: str) -> torch.Tensor:
        """The weight in its stored dtype (e.g. bf16), CPU unless it is already resident on the device."""
        t = self._resident.get(name)
        if t is not None:
            return t
        return self._prepare(name, self._read(self._src(name)), "cpu", compact=True)

    def set_lora_hook(self, lora_overlay):
        """Attach or remove a LoRA / fine-tune overlay on this WeightStore."""
        self._lora = lora_overlay

    def __call__(self, name: str) -> torch.Tensor:
        held = self._held_device
        if held is None:
            return self._load(name)
        t = held.get(name)
        if t is not None:
            return t
        with self._fill_lock:              # prompts of a lockstep batch run in threads: read each weight once
            t = held.get(name)
            return t if t is not None else self._load(name)

    def _load(self, name: str) -> torch.Tensor:
        t = self._extra.get(name) if self._extra else None
        if t is None:
            t = self._resident.get(name)
        if t is None and self._held is not None:
            t = self._held.get(name)
            if t is None:
                src = self._src(name)
                if src not in self._index:
                    raise KeyError(f"weight '{src}' not found")
                t = self._held[name] = self._prepare(name, self._read(src), "cpu", compact=True)
        if t is None and self.policy == "moe_stream" and weight_class(name) == "experts":
            t = self.slab_named(name)                     # a per-expert weight streamed through the expert cache
        if t is not None:
            if t.is_floating_point() and t.dtype != self.dtype:
                out = t.to(self.device, self.dtype)
            else:
                out = t if t.device.type == torch.device(self.device).type else t.to(self.device, non_blocking=True)
        else:
            src = self._src(name)
            if src not in self._index:
                raise KeyError(f"weight '{src}' not found")
            out = self._prepare(name, self._read(src), self.device)
        if self._lora is not None:
            out = self._lora.apply(name, out)
        if self._quant is not None:
            out = self._quant.apply(name, out)
        if self._held_device is not None:
            self._held_device[name] = out
        return out

    def rows(self, name: str, ids: list[int]) -> torch.Tensor:
        """Embedding lookup without materialising the whole matrix (matters for 128k-vocab 70B models)."""
        t = self._resident.get(name)
        if t is not None:
            return t[torch.tensor(ids, device=t.device)].to(self.device, self.dtype)
        src = self._src(name)
        if self._pth:
            full = self._pth[src]
            out = full[torch.tensor(ids)]
        else:
            out = self._handles[self._index[src]].get_rows(src, list(ids))
        if self.transform is not None:
            out = self.transform(name, out)
        return out.to(self.device, self.dtype)

    def describe(self) -> dict:
        out = {"policy": self.policy, "keep_layers": self.keep_layers, "total_gb": round(self.total_bytes / 2**30, 2),
               "resident_gb": round(sum(t.numel() * t.element_size() for t in self._resident.values()) / 2**30, 2),
               "files": len(set(self._index.values()))}
        if self.policy == "moe_stream":
            by = {}
            for k, tier in self.tier.items():
                c = weight_class(k)
                d = by.setdefault(c, {"device": 0.0, "cpu": 0.0, "disk": 0.0})
                d[tier] += self._nbytes(self._src(k)) / 2 ** 30
            out["tiers"] = {c: {t: round(v, 2) for t, v in d.items() if v} for c, d in by.items()}
            out["gpu_gb"] = round(sum(t.numel() * t.element_size() for t in self._resident.values()
                                      if t.device.type != "cpu") / 2 ** 30, 2)
            out["cache"] = self.cache_info()
        return out


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def _pick_files(repo_files: list[str], family: str) -> list[str]:
    """Choose which files to download: configs + tokenizer + one weight format per component."""
    keep = [f for f in repo_files if f.endswith((".json", ".txt", ".model", ".jinja"))
            and not f.startswith((".", "onnx", "openvino", "flax"))]
    folders = [""] if family == "causal_lm" else ["text_encoder/", "unet/", "transformer/", "vae/"]
    for folder in folders:
        here = [f for f in repo_files if f.startswith(folder) and "/" not in f[len(folder):]]
        st = [f for f in here if f.endswith(".safetensors")]
        bins = [f for f in here if f.endswith(".bin") and "training" not in f and "optimizer" not in f]
        fp16 = [f for f in st if ".fp16." in f]
        full = [f for f in st if ".fp16." not in f]
        if family == "t2i" and fp16:
            keep += fp16
        elif full or fp16:
            keep += full or fp16
        else:
            fb16 = [f for f in bins if ".fp16." in f]
            keep += (fb16 if family == "t2i" and fb16 else [f for f in bins if ".fp16." not in f] or bins)
        if family == "causal_lm":
            keep += [f for f in here if f.endswith("tokenizer.model")]
    if family == "causal_lm" and not any(f.endswith((".safetensors", ".bin")) for f in keep):
        keep += [f for f in repo_files if f.startswith("original/") and (f.endswith(".pth") or f.endswith("params.json")
                                                                         or f.endswith("tokenizer.model"))]
    return sorted(set(keep))


def models_dir() -> Path:
    """Where downloaded models live: ./models next to the app, or $TOKENSHARK_MODELS / --models-dir."""
    d = Path(os.environ.get("TOKENSHARK_MODELS") or Path(__file__).parent.parent / "models").expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_folder(spec: dict) -> Path:
    if spec.get("path"):
        return Path(os.path.expanduser(spec["path"]))
    return models_dir() / spec["id"]


def is_downloaded(spec: dict) -> bool:
    f = model_folder(spec)
    return f.exists() and ((f / ".complete").exists() or bool(spec.get("path")))


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


class _Watcher:
    """Reports download progress by watching the target folder grow (works with any huggingface_hub version:
    files land as .incomplete under target/.cache while downloading)."""

    def __init__(self, target: Path, total: int, base: int, report):
        self.target, self.total, self.base, self.report = target, total, base, report
        self.stop = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)

    def run(self):
        last_b, last_t, speed = None, None, 0.0
        while not self.stop.wait(0.5):
            done = max(0, folder_size(self.target) - self.base)
            now = time.time()
            if last_b is not None and now > last_t:
                inst = (done - last_b) / (now - last_t)
                speed = inst if speed == 0 else 0.7 * speed + 0.3 * inst
            last_b, last_t = done, now
            self.report(min(done, self.total), self.total, max(speed, 0.0))

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join(timeout=2)
        self.report(self.total, self.total, 0.0)


def _repo_sizes(repo: str) -> dict[str, int]:
    from huggingface_hub import HfApi
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        return {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    except Exception:
        return {}


def resolve_model_dir(spec: dict, allow_download: bool = True, status=None, progress=None) -> Path:
    """A local folder (spec.path), or models/<id>/: downloaded from Hugging Face on first use with only the
    files the engine needs (configs, tokenizer, one copy of the weights). Plain files, no hidden cache:
    move, copy or delete the folder like any other."""
    if spec.get("path"):
        p = Path(os.path.expanduser(spec["path"]))
        if not p.exists():
            raise FileNotFoundError(f"Model path does not exist: {p}")
        return p
    target = models_dir() / spec["id"]
    if (target / ".complete").exists():
        return _inner(target, spec)
    from huggingface_hub import list_repo_files, snapshot_download
    if _adopt_hf_cache(spec, target, status, progress):
        return _inner(target, spec)
    try:
        if not allow_download:
            raise OSError("offline")
        files = _pick_files(list_repo_files(spec["repo"]), spec.get("family", "causal_lm"))
        if status:
            status(f"downloading {spec['repo']} → {target}")
        sizes = _repo_sizes(spec["repo"])
        total = sum(sizes.get(f, 0) for f in files)
        target.mkdir(parents=True, exist_ok=True)
        # files already fully present will be skipped by the download: count them as done
        have = sum((target / f).stat().st_size for f in files if (target / f).exists() and (target / f).stat().st_size == sizes.get(f, -1))
        report = (lambda d, t, sp: progress(have + d, total, sp, spec["repo"])) if progress else (lambda *a: None)
        with _Watcher(target, max(0, total - have), folder_size(target), report):
            snapshot_download(spec["repo"], allow_patterns=files, local_dir=str(target))
    except Exception as e:
        if not any(target.glob("*")):
            raise RuntimeError(f"Could not download {spec['repo']} ({e}). Check the internet connection, or for gated "
                               f"models accept the licence on huggingface.co and run `hf auth login`.") from e
    (target / ".complete").write_text(spec.get("repo", ""))
    return _inner(target, spec)


def _adopt_hf_cache(spec: dict, target: Path, status=None, progress=None) -> bool:
    """If an earlier version downloaded this repo into the Hugging Face cache, copy it into models/<id>/
    instead of downloading again."""
    import shutil
    from huggingface_hub import snapshot_download
    try:
        cached = Path(snapshot_download(spec["repo"], local_files_only=True))
    except Exception:
        return False
    rel = [f.relative_to(cached) for f in cached.rglob("*") if f.is_file() or f.is_symlink()]
    names = [str(r).replace("\\", "/") for r in rel]
    wanted = set(_pick_files(names, spec.get("family", "causal_lm")))
    if not any(n.endswith((".safetensors", ".bin", ".pth")) for n in wanted):
        return False
    if status:
        status(f"copying {spec['repo']} from the Hugging Face cache → {target}")
    todo = [(r, n) for r, n in zip(rel, names) if n in wanted]
    total = sum((cached / r).resolve().stat().st_size for r, _ in todo)
    done = 0
    for r, n in todo:
        dst = target / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile((cached / r).resolve(), dst)
        done += dst.stat().st_size
        if progress:
            progress(done, total, 0.0, spec["repo"])
    (target / ".complete").write_text(spec.get("repo", ""))
    return True


def _inner(root: Path, spec: dict) -> Path:
    if spec.get("family") == "causal_lm" and not (root / "config.json").exists() and (root / "original").exists():
        return root / "original"
    return root


def discover_folders(known_ids: set[str]) -> list[dict]:
    """Model folders a user dropped into models/ by hand become selectable models."""
    out = []
    for d in sorted(models_dir().iterdir()):
        if not d.is_dir() or d.name in known_ids or d.name.startswith("."):
            continue
        if (d / "model_index.json").exists():
            fam = "t2i"
        elif (d / "config.json").exists() or (d / "params.json").exists() or (d / "original" / "params.json").exists():
            fam = "causal_lm"
        else:
            continue
        out.append({"id": d.name, "family": fam, "path": str(d), "size_gb": round(folder_size(d) / 2**30, 2),
                    "notes": "found in the models folder", "discovered": True})
    return out
