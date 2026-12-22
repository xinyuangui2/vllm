"""Batch-invariant fixed-SPLITK SM100 tcgen05 hc_down_silu (v3)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from vllm.model_executor.determinism._bi_ext_loader import load_bi_extension

_EXT_NAME = "bi_hc_down_silu_ext_v4"


@lru_cache(maxsize=1)
def _load_ext():
    cu_path = str(Path(__file__).resolve().parent / "_bi_hc_down_silu_kernel.cu")
    return load_bi_extension(
        _EXT_NAME,
        __file__,
        sources=[cu_path],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a"],
        extra_ldflags=["-lcuda"],
    )


def bi_hc_down_silu_sm100(
    xn: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    M = xn.shape[0]
    rank = 320 if xn.shape[1] == 4 * 2560 else 256
    lowrank = xn.new_empty(M, rank)
    inj_out = xn.new_empty(M, 4)
    if M == 0:
        return lowrank, inj_out
    _load_ext().bi_hc_down_silu(lowrank, inj_out, xn, w_down)
    return lowrank, inj_out
