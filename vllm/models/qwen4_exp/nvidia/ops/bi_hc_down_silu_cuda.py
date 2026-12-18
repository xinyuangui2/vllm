"""Batch-invariant fixed-SPLITK SM100 tcgen05 hc_down_silu (v1).

Pins ONE fixed SPLITK config across ALL M=1..16384 so vLLM decode, vLLM prefill,
and mLite training produce 100% 0-bit identical (lowrank, inj_out) while avoiding
the slow cublasLt + _hc_silu fallback (~3-6us vs ~17-20us in decode).
"""

from __future__ import annotations

import fcntl
import glob
import importlib.util
import os
from functools import lru_cache
from pathlib import Path

import torch

_EXT_NAME = "bi_hc_down_silu_ext_v2"
_DEFAULT_MODE = 104  # Updated to fastest verified mode after benchmark


def _load_so(so_path: str):
    spec = importlib.util.spec_from_file_location(_EXT_NAME, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _load_ext():
    pkg_dir = Path(__file__).resolve().parent
    hits = sorted(glob.glob(str(pkg_dir / f"{_EXT_NAME}*.so")))
    if hits:
        return _load_so(hits[0])

    cache_root = os.environ.get("VLLM_CACHE_ROOT", "/tmp/vllm_cache")
    build_dir = os.path.join(cache_root, _EXT_NAME)
    os.makedirs(build_dir, exist_ok=True)
    lock_path = os.path.join(build_dir, ".build.lock")
    cu_path = str(pkg_dir / "_bi_hc_down_silu_kernel.cu")
    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            hits = sorted(glob.glob(os.path.join(build_dir, f"{_EXT_NAME}*.so")))
            if hits:
                return _load_so(hits[0])
            from torch.utils.cpp_extension import load

            return load(
                name=_EXT_NAME,
                sources=[cu_path],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a"],
                extra_ldflags=["-lcuda"],
                build_directory=build_dir,
                verbose=False,
            )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def bi_hc_down_silu_sm100(
    xn: torch.Tensor, w_down: torch.Tensor, mode: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    M = xn.shape[0]
    rank = 320 if xn.shape[1] == 4 * 2560 else 256
    lowrank = xn.new_empty(M, rank)
    inj_out = xn.new_empty(M, 4)
    if M == 0:
        return lowrank, inj_out
    ext = _load_ext()
    ext.bi_hc_down_silu(lowrank, inj_out, xn, w_down, _DEFAULT_MODE if mode is None else int(mode))
    return lowrank, inj_out
