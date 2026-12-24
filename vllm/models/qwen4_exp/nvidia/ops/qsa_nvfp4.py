# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 KV cache store and FlashInfer PrimTS attention for Qwen4Exp QSA."""

import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import _sigmoid_gate_mul_kernel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)


@triton.jit
def _store_qat_row(dst, x, HEAD_DIM: tl.constexpr, NATIVE_E4M3: tl.constexpr):
    groups = tl.reshape(x, (HEAD_DIM // 16, 16))
    abs_x = tl.abs(groups)
    amax = tl.max(tl.where(abs_x == abs_x, abs_x, float("inf")), axis=1)
    scale = tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0)
    if NATIVE_E4M3:
        fp8 = scale.to(tl.float8e4nv)
        bits = fp8.to(tl.uint8, bitcast=True)
        s = fp8.to(tl.float32)
    else:
        # No fp8e4nv cvt below SM89: round to E4M3 (RNE) with integer ops.
        a = scale.to(tl.uint32, bitcast=True)
        q = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20  # normal: exponent, 3 mantissa bits
        # Subnormal: adding 2^14 rounds to the 2^-9 step.
        sub = (scale + 16384.0).to(tl.uint32, bitcast=True) - 0x46800000
        is_sub = scale < 2.0**-6
        bits = tl.where(is_sub, sub, q - (120 << 3))
        s = tl.where(
            is_sub,
            sub.to(tl.float32) * (1.0 / 512.0),
            (q << 20).to(tl.float32, bitcast=True),
        )
    scale_bytes = tl.where(amax < float("inf"), bits, 0x7F).to(tl.uint8)
    # Scaled midpoints and alternating comparisons give round-to-nearest-even
    # without division rounding a value to the wrong side of a tie.
    s = s[:, None]
    code = (
        (abs_x > 0.25 * s).to(tl.int32)
        + (abs_x >= 0.75 * s).to(tl.int32)
        + (abs_x > 1.25 * s).to(tl.int32)
        + (abs_x >= 1.75 * s).to(tl.int32)
        + (abs_x > 2.5 * s).to(tl.int32)
        + (abs_x >= 3.5 * s).to(tl.int32)
        + (abs_x > 5.0 * s).to(tl.int32)
    )
    sign = (groups.to(tl.int32, bitcast=True) >> 31) & 1
    lo, hi = tl.split(tl.reshape(code | (sign << 3), (HEAD_DIM // 2, 2)))
    tl.store(dst + tl.arange(0, HEAD_DIM // 2), (lo | (hi << 4)).to(tl.uint8))
    tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale_bytes)


@triton.jit(do_not_specialize=["num_blocks"])
def _store_nvfp4_kernel(
    cache,
    slots,
    rows,
    stride_block,
    stride_token,
    stride_head,
    stride_row,
    stride_row_head,
    stride_row_dim,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NATIVE_E4M3: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // PAGE_SIZE
    if slot < 0 or page >= num_blocks:
        return

    dims = tl.arange(0, HEAD_DIM)
    x = tl.load(
        rows
        + row.to(tl.int64) * stride_row
        + head * stride_row_head
        + dims * stride_row_dim
    ).to(tl.float32)
    dst = (
        cache
        + page * stride_block
        + (slot % PAGE_SIZE) * stride_token
        + head * stride_head
    )
    _store_qat_row(dst, x, HEAD_DIM, NATIVE_E4M3)


def qsa_store_nvfp4_cache(
    cache: torch.Tensor, slot_mapping: torch.Tensor, rows: torch.Tensor
) -> None:
    """Write post-RoPE K or V as packed E2M1 plus one E4M3 scale per 16 values."""
    if not slot_mapping.numel():
        return
    _store_nvfp4_kernel[(slot_mapping.numel(), rows.shape[1])](
        cache,
        slot_mapping,
        rows,
        *cache.stride()[:3],
        *rows.stride(),
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        HEAD_DIM=rows.shape[2],
        NATIVE_E4M3=current_platform.supports_fp8(),
        num_warps=4,
    )


@dataclass
class QSAPrimTSMetadata:
    group: int
    routes: int
    offsets: tuple[int, ...]
    query_layout: tuple[int, ...]
    eager_plan_limit: int
    prefill_plan_limit: int
    max_seq_len: int
    device: torch.device
    workspace_buffer: torch.Tensor
    cache_group: tuple[str, ...] = ()
    bi_exact_group: bool = False
    bi_superblock128: bool = False
    bi_split_decode_tokens: int = 0
    bi_dense_rows: tuple[int, ...] = ()
    bi_sparse_rows: tuple[int, ...] = ()
    bi_dense_contiguous: tuple[int, int] | None = None
    bi_sparse_contiguous: tuple[int, int] | None = None
    _qo_indptr: torch.Tensor | None = None
    _bi_dense_idx_t: torch.Tensor | None = None
    _bi_sparse_idx_t: torch.Tensor | None = None

    @property
    def qo_indptr(self) -> torch.Tensor | None:
        if self.offsets and self._qo_indptr is None:
            self._qo_indptr = torch.tensor(
                self.offsets, dtype=torch.int32, pin_memory=True
            ).to(self.device, non_blocking=True)
        return self._qo_indptr


@lru_cache
def qsa_nvfp4_workspace_size(
    rows: int,
    routes: int,
    group: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    compress_ratio: int,
    device: torch.device,
    split_kv: bool,
) -> int:
    """Size scratch from geometry without allocating full Q or KV tensors."""
    from flashinfer.attention.prims_ts import (
        get_q_token_kv_block_sparse_workspace_size,
    )

    q = torch.empty(1, dtype=torch.bfloat16, device=device)
    q = q.expand(
        (rows, num_heads, head_dim) if group > 1 else (rows, 1, 1, num_heads, head_dim)
    )
    k = torch.empty(1, dtype=torch.uint8, device=device).expand(
        1, num_kv_heads, page_size, head_dim // 2 + head_dim // 16
    )
    table = torch.empty(1, dtype=torch.int32, device=device).expand(
        1, cdiv(max_seq_len, page_size)
    )
    indptr = (
        torch.empty(routes + 1, dtype=torch.int32, device=device) if group > 1 else None
    )
    return get_q_token_kv_block_sparse_workspace_size(
        q,
        k,
        table,
        block_topk=block_topk,
        max_seq_len_kv=max_seq_len,
        qo_indptr=indptr,
        group_size=group,
        kv_block_size=compress_ratio,
        split_kv=split_kv,
    )


def qsa_nvfp4_max_workspace_size(
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_decode_query_len: int,
    capture_sizes: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    compress_ratio: int,
    device: torch.device,
) -> int:
    """Upper-bound PrimTS workspace size across decode and prefill shapes."""
    from flashinfer.attention.prims_ts import (
        q_token_kv_block_sparse_metadata as primts_metadata,
    )

    def _ws(rows: int, routes: int, group: int, split_kv: bool) -> int:
        return qsa_nvfp4_workspace_size(
            rows,
            routes,
            group,
            num_heads,
            num_kv_heads,
            head_dim,
            page_size,
            max_seq_len,
            block_topk,
            compress_ratio,
            device,
            split_kv,
        )

    max_group = 128 // (num_heads // num_kv_heads)
    max_smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    supported_groups = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32)

    def _group_supported(g: int, limit: int) -> bool:
        if g > min(max_group, limit):
            return False
        if g <= 8:
            return True
        return (
            compress_ratio <= 16
            and 0
            <= primts_metadata._wide_metadata_smem_bytes(g, max_seq_len, compress_ratio)
            <= max_smem
        )

    max_decode_tokens = min(
        max_num_batched_tokens,
        max(max(capture_sizes, default=1), max_num_seqs * max_decode_query_len),
    )
    # Decode split-KV scratch is non-monotonic in routes while splits_kv > 1
    # (routes <= ~2 * num_sms); past that it is monotonic up to max_decode_tokens.
    num_sms = num_compute_units(device.index)
    decode_routes = [
        *range(1, min(max_decode_tokens, 2 * num_sms) + 1),
        max_decode_tokens,
    ]
    sizes = [
        _ws(min(max_decode_tokens, routes * g), routes, g, True)
        for g in supported_groups
        if _group_supported(g, min(max_decode_query_len, max_decode_tokens))
        for routes in decode_routes
    ]
    for g in supported_groups:
        if not _group_supported(g, max_num_batched_tokens):
            continue
        routes = min(
            max_num_batched_tokens, cdiv(max_num_batched_tokens, g) + max_num_seqs
        )
        sizes.append(_ws(max_num_batched_tokens, routes, g, False))
    if envs.VLLM_BATCH_INVARIANT and compress_ratio == 4 and max_seq_len <= 16384:
        _sb_g = 8 if os.environ.get("VLLM_BI_QSA_SB128_GROUP", "8") == "8" else 16
        if _sb_g * (block_topk + 1) >= cdiv(max_seq_len, 4):
            sizes.append(
                qsa_nvfp4_workspace_size(
                    max_decode_tokens,
                    max_decode_tokens,
                    _sb_g,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    page_size,
                    max_seq_len,
                    block_topk,
                    compress_ratio,
                    device,
                    False,
                )
            )
            _sb_pf_routes = min(
                max_num_batched_tokens,
                cdiv(max_num_batched_tokens, _sb_g) + max_num_seqs,
            )
            sizes.append(
                qsa_nvfp4_workspace_size(
                    max_num_batched_tokens,
                    _sb_pf_routes,
                    _sb_g,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    page_size,
                    max_seq_len,
                    block_topk,
                    compress_ratio,
                    device,
                    False,
                )
            )
    return cdiv(max(sizes, default=0), 256) * 256


def build_qsa_nvfp4_primts_metadata(
    query_offsets: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_seq_len: int,
    block_topk: int,
    compress_ratio: int,
    device: torch.device,
    is_prefill: bool,
    eager_plan_limit: int,
    prefill_plan_limit: int,
    *,
    workspace_buffer: torch.Tensor,
    num_tokens: int | None = None,
    cache_group: tuple[str, ...] = (),
    seq_lens_cpu: list[int] | None = None,
    num_decode_tokens: int = 0,
) -> QSAPrimTSMetadata:
    from flashinfer.attention.prims_ts import (
        decode as primts_decode,
    )
    from flashinfer.attention.prims_ts import (
        q_token_kv_block_sparse_metadata as primts_metadata,
    )

    rows = query_offsets[-1] if num_tokens is None else num_tokens
    lengths = [b - a for a, b in zip(query_offsets, query_offsets[1:])]
    group_args = (
        max(1, len(lengths)),
        max(lengths, default=1) or 1,
        block_topk * compress_ratio + compress_ratio - 1,
        num_heads,
        num_kv_heads,
        num_compute_units(device.index),
    )
    group = primts_decode.suggest_q_token_kv_block_sparse_group_size(
        *group_args,
        head_dim=head_dim,
        q_dtype=torch.bfloat16,
        split_kv=(not is_prefill) and (not envs.VLLM_BATCH_INVARIANT),
        kv_block_size=compress_ratio,
        nvfp4_kv=True,
        seq_len_kv=max_seq_len,
        packed_query=True,
    )
    if group > 8:
        needed = primts_metadata._wide_metadata_smem_bytes(
            group, max_seq_len, compress_ratio
        )
        max_smem = torch.cuda.get_device_properties(
            device
        ).shared_memory_per_block_optin
        if not 0 <= needed <= max_smem:
            group = primts_decode.suggest_q_token_kv_block_sparse_group_size(
                *group_args,
                head_dim=head_dim,
                q_dtype=torch.bfloat16,
                split_kv=(not is_prefill) and (not envs.VLLM_BATCH_INVARIANT),
                kv_block_size=compress_ratio,
            )
    bi_exact_group = False
    bi_superblock128 = False
    bi_split_decode_tokens = 0
    bi_dense_rows: tuple[int, ...] = ()
    bi_sparse_rows: tuple[int, ...] = ()
    bi_dense_contiguous: tuple[int, int] | None = None
    bi_sparse_contiguous: tuple[int, int] | None = None
    if envs.VLLM_BATCH_INVARIANT:
        _sb_g = 8 if os.environ.get("VLLM_BI_QSA_SB128_GROUP", "8") == "8" else 16
        # Gate superblock128 on static max_seq_len (not per-batch active len) for CUDA graph & BI safety.
        can_sb128 = (
            compress_ratio == 4
            and (page_size % 4 == 0)
            and max_seq_len <= 16384
            and (_sb_g * (block_topk + 1) >= cdiv(max_seq_len, 4))
            and rows == query_offsets[-1]
            and bool(lengths)
            and min(lengths) > 0
        )
        if can_sb128:
            group = _sb_g
            bi_exact_group = True
            bi_superblock128 = True
            offsets = tuple(
                row
                for a, b in zip(query_offsets, query_offsets[1:])
                for row in range(a, b, _sb_g)
            ) + (rows,)
            routes = len(offsets) - 1
            query_layout = (
                (lengths[0],)
                if lengths and min(lengths) == max(lengths) and lengths[0] > 0
                else offsets
            )
        else:
            dense_limit = block_topk * compress_ratio
            pf_reqs = (
                [
                    (a, b, s_len)
                    for (a, b), s_len in zip(
                        zip(query_offsets, query_offsets[1:]), seq_lens_cpu
                    )
                    if a >= num_decode_tokens
                ]
                if (
                    is_prefill
                    and rows == query_offsets[-1]
                    and lengths
                    and min(lengths) > 0
                    and seq_lens_cpu is not None
                    and len(seq_lens_cpu) == len(lengths)
                    and rows - num_decode_tokens >= 16
                )
                else []
            )
            if pf_reqs and pf_reqs[0][0] == num_decode_tokens:
                dense_spans: list[tuple[int, int, int]] = []
                sparse_spans: list[tuple[int, int]] = []
                total_dense = 0
                for a, b, s_len in pf_reqs:
                    pos0 = s_len - (b - a)
                    rel_a, rel_b = a - num_decode_tokens, b - num_decode_tokens
                    if pos0 >= dense_limit:
                        sparse_spans.append((rel_a, rel_b))
                    elif s_len <= dense_limit:
                        dense_spans.append((rel_a, rel_b, pos0))
                        total_dense += rel_b - rel_a
                    else:
                        n_d = dense_limit - pos0
                        dense_spans.append((rel_a, rel_a + n_d, pos0))
                        sparse_spans.append((rel_a + n_d, rel_b))
                        total_dense += n_d

                if total_dense >= 16:
                    group = 8
                    bi_exact_group = True
                    bi_split_decode_tokens = num_decode_tokens
                    bi_off: list[int] = []
                    compact_cur = 0
                    for rel_a, rel_b, pos0 in dense_spans:
                        pos = pos0
                        rem = rel_b - rel_a
                        while rem > 0:
                            bi_off.append(compact_cur)
                            step = min(8, compress_ratio - (pos % compress_ratio), rem)
                            compact_cur += step
                            pos += step
                            rem -= step
                    bi_off.append(total_dense)
                    offsets = tuple(bi_off)
                    routes = len(offsets) - 1
                    query_layout = offsets

                    if sparse_spans:
                        if len(dense_spans) == 1:
                            bi_dense_contiguous = (dense_spans[0][0], dense_spans[0][1])
                        else:
                            d_list: list[int] = []
                            for s0, s1, _ in dense_spans:
                                d_list.extend(range(s0, s1))
                            bi_dense_rows = tuple(d_list)
                        if len(sparse_spans) == 1:
                            bi_sparse_contiguous = sparse_spans[0]
                        else:
                            sp_list: list[int] = []
                            for s0, s1 in sparse_spans:
                                sp_list.extend(range(s0, s1))
                            bi_sparse_rows = tuple(sp_list)
                else:
                    group, offsets, routes = 1, (), rows
                    query_layout = (
                        (lengths[0],)
                        if lengths and min(lengths) == max(lengths) and lengths[0] > 0
                        else offsets
                    )
            else:
                group, offsets, routes = 1, (), rows
                query_layout = (
                    (lengths[0],)
                    if lengths and min(lengths) == max(lengths) and lengths[0] > 0
                    else offsets
                )
    else:
        if rows != query_offsets[-1] or not lengths or min(lengths) == 0:
            group = 1
        offsets = (
            tuple(
                row
                for a, b in zip(query_offsets, query_offsets[1:])
                for row in range(a, b, group)
            )
            + (rows,)
            if group > 1
            else ()
        )
        routes = len(offsets) - 1 if offsets else rows
        query_layout = (
            (lengths[0],)
            if lengths and min(lengths) == max(lengths) and lengths[0] > 0
            else offsets
        )
    return QSAPrimTSMetadata(
        group,
        routes,
        offsets,
        query_layout,
        eager_plan_limit,
        prefill_plan_limit,
        max_seq_len,
        device,
        workspace_buffer,
        cache_group,
        bi_exact_group,
        bi_superblock128,
        bi_split_decode_tokens,
        bi_dense_rows,
        bi_sparse_rows,
        bi_dense_contiguous,
        bi_sparse_contiguous,
    )


@dataclass
class _QSAPrimTSPlan:
    wrapper: Any
    offsets: torch.Tensor | None
    captured: bool = False


# Captured plans retain their offsets in the persistent workspace until shutdown.
_primts_plans: OrderedDict[tuple, _QSAPrimTSPlan] = OrderedDict()
_primts_prefill_plans: OrderedDict[tuple, _QSAPrimTSPlan] = OrderedDict()


def qsa_nvfp4_paged_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    is_prefill: bool,
    out: torch.Tensor,
    gate: torch.Tensor,
) -> None:
    """NVFP4 QSA paged attention via FlashInfer's default backend (SM80-90)."""
    from flashinfer.sparse import qsa_sparse_paged_attention

    from ..qsa_hisparse import expand_qsa_block_indices
    from .qsa_indexer import qsa_selection_width

    output_width = qsa_selection_width(block_ids.shape[1], compress_ratio)
    logical_indices = torch.empty(
        (q.shape[0], output_width + 1), dtype=torch.int32, device=q.device
    )
    expand_qsa_block_indices(
        block_ids,
        positions,
        compress_ratio,
        logical_indices[:, :-1],
        valid_counts_out=logical_indices[:, -1],
    )
    data_dim = q.shape[2] // 2
    qsa_sparse_paged_attention(
        q,
        k[..., :data_dim],
        v[..., :data_dim],
        logical_indices,
        table,
        token_to_req,
        is_prefill,
        out,
        1.0,
        1.0,
        output_gate=gate.reshape_as(q).contiguous(),
        k_sf=k[..., data_dim:].view(torch.float8_e4m3fn),
        v_sf=v[..., data_dim:].view(torch.float8_e4m3fn),
        backend="default",
    )


# PrimTS launches one route per slot of CUDA grid z.
_MAX_ROUTES_PER_LAUNCH = 65535


def qsa_nvfp4_primts_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    metadata: QSAPrimTSMetadata,
    compress_ratio: int,
    is_prefill: bool,
    out: torch.Tensor,
    gate: torch.Tensor,
    *,
    force_single_query: bool = False,
) -> None:
    _bi_scatter_out = None
    if envs.VLLM_BATCH_INVARIANT and metadata.bi_exact_group and not force_single_query:
        if metadata.bi_split_decode_tokens > 0:
            d = metadata.bi_split_decode_tokens
            qsa_nvfp4_primts_attention(
                q[:d],
                k,
                v,
                block_ids[:d],
                table,
                token_to_req[:d],
                positions[:d],
                metadata,
                compress_ratio,
                is_prefill,
                out[:d],
                gate[:d],
                force_single_query=True,
            )
            q, block_ids, token_to_req, positions, out, gate = (
                q[d:],
                block_ids[d:],
                token_to_req[d:],
                positions[d:],
                out[d:],
                gate[d:],
            )
        has_mixed_sparse = metadata.bi_sparse_contiguous is not None or bool(
            metadata.bi_sparse_rows
        )
        if has_mixed_sparse:
            # 1) Sparse tokens (pos >= dense_limit) -> exact single-query PrimTS(group=1)
            if metadata.bi_sparse_contiguous is not None:
                s0, s1 = metadata.bi_sparse_contiguous
                qsa_nvfp4_primts_attention(
                    q[s0:s1],
                    k,
                    v,
                    block_ids[s0:s1],
                    table,
                    token_to_req[s0:s1],
                    positions[s0:s1],
                    metadata,
                    compress_ratio,
                    is_prefill,
                    out[s0:s1],
                    gate[s0:s1],
                    force_single_query=True,
                )
            else:
                if metadata._bi_sparse_idx_t is None:
                    metadata._bi_sparse_idx_t = torch.tensor(
                        metadata.bi_sparse_rows, dtype=torch.long, device=q.device
                    )
                s_idx = metadata._bi_sparse_idx_t
                out_sp = torch.empty(
                    (s_idx.numel(), q.shape[1], q.shape[2]),
                    dtype=out.dtype,
                    device=out.device,
                )
                qsa_nvfp4_primts_attention(
                    q.index_select(0, s_idx),
                    k,
                    v,
                    block_ids.index_select(0, s_idx),
                    table,
                    token_to_req.index_select(0, s_idx),
                    positions.index_select(0, s_idx),
                    metadata,
                    compress_ratio,
                    is_prefill,
                    out_sp,
                    gate.index_select(0, s_idx),
                    force_single_query=True,
                )
                out.index_copy_(0, s_idx, out_sp)

            # 2) Dense tokens (pos < dense_limit) -> exact grouped PrimTS(group=8)
            if metadata.bi_dense_contiguous is not None:
                d0, d1 = metadata.bi_dense_contiguous
                q, block_ids, token_to_req, positions, out, gate = (
                    q[d0:d1],
                    block_ids[d0:d1],
                    token_to_req[d0:d1],
                    positions[d0:d1],
                    out[d0:d1],
                    gate[d0:d1],
                )
            else:
                if metadata._bi_dense_idx_t is None:
                    metadata._bi_dense_idx_t = torch.tensor(
                        metadata.bi_dense_rows, dtype=torch.long, device=q.device
                    )
                d_idx = metadata._bi_dense_idx_t
                out_dn = torch.empty(
                    (d_idx.numel(), q.shape[1], q.shape[2]),
                    dtype=out.dtype,
                    device=out.device,
                )
                q = q.index_select(0, d_idx)
                block_ids = block_ids.index_select(0, d_idx)
                token_to_req = token_to_req.index_select(0, d_idx)
                positions = positions.index_select(0, d_idx)
                gate = gate.index_select(0, d_idx)
                _bi_scatter_out = (out, d_idx, out_dn)
                out = out_dn
    rows, q_heads, dim = q.shape
    _, page, kv_heads, _ = k.shape
    max_seq_len = metadata.max_seq_len
    topk = block_ids.shape[1]
    k_hnd, v_hnd = k.transpose(1, 2), v.transpose(1, 2)
    splits = (not is_prefill) and (not envs.VLLM_BATCH_INVARIANT)
    bi_single = force_single_query or (
        envs.VLLM_BATCH_INVARIANT and not metadata.bi_exact_group
    )
    group = 1 if bi_single else metadata.group
    routes = rows if bi_single else metadata.routes
    if group == 1 and rows > _MAX_ROUTES_PER_LAUNCH:
        # Each query is its own route, so the split does not change its bits.
        for start in range(0, rows, _MAX_ROUTES_PER_LAUNCH):
            part = slice(start, start + _MAX_ROUTES_PER_LAUNCH)
            qsa_nvfp4_primts_attention(
                q[part],
                k,
                v,
                block_ids[part],
                table,
                token_to_req[part],
                positions[part],
                metadata,
                compress_ratio,
                is_prefill,
                out[part],
                gate[part],
                force_single_query=True,
            )
        return
    if group == 1:
        q = q.view(rows, 1, 1, q_heads, dim)
    primts_out = out.view_as(q)

    plan_max_seq_len = (
        min(max_seq_len, 16384)
        if (metadata.bi_superblock128 and not force_single_query)
        else max_seq_len
    )
    key = (
        metadata.cache_group,
        q.device,
        k.data_ptr(),
        v.data_ptr(),
        table.shape,
        plan_max_seq_len,
        page,
        q_heads,
        kv_heads,
        dim,
        topk,
        compress_ratio,
        splits,
        group,
        routes,
        rows,
        metadata.query_layout if group > 1 else (),
        q.stride(),
        primts_out.stride(),
        block_ids.stride(),
        token_to_req.stride(),
        positions.dtype,
        positions.stride(),
        metadata.workspace_buffer.data_ptr(),
        metadata.workspace_buffer.numel(),
    )
    plans = _primts_prefill_plans if is_prefill else _primts_plans
    plan = plans.get(key)
    if plan is None:
        indptr = None if group == 1 else metadata.qo_indptr
        size = qsa_nvfp4_workspace_size(
            rows,
            routes,
            group,
            q_heads,
            kv_heads,
            dim,
            page,
            plan_max_seq_len,
            topk,
            compress_ratio,
            q.device,
            splits,
        )
        from flashinfer.attention.prims_ts import (
            QTokenKvBlockSparsePagedTSWrapper,
        )

        buf = metadata.workspace_buffer
        if size > buf.numel():
            if metadata.bi_exact_group and not force_single_query:
                qsa_nvfp4_primts_attention(
                    q,
                    k,
                    v,
                    block_ids,
                    table,
                    token_to_req,
                    positions,
                    metadata,
                    compress_ratio,
                    is_prefill,
                    out,
                    gate,
                    force_single_query=True,
                )
                if _bi_scatter_out is not None:
                    # `out` holds the gathered dense rows: copy them back.
                    _orig_out, _d_idx, _out_dn = _bi_scatter_out
                    _orig_out.index_copy_(0, _d_idx, _out_dn)
                return
            raise RuntimeError(
                f"PrimTS workspace ({buf.numel()} B) smaller than required ({size} B)"
            )
        if size % 256 != 0:
            raise RuntimeError(f"PrimTS workspace size ({size} B) is not 256-aligned")
        # Suffix-slice so FlashInfer's tail-anchored zero-at-rest state lands at
        # the same bytes across plans. The sparse route only uses separate-kernel
        # split-KV (never fused counters), so no private buffer is needed.
        workspace_buffer = buf[buf.numel() - size :]
        wrapper = QTokenKvBlockSparsePagedTSWrapper()
        wrapper.plan(
            routes,
            q_heads,
            kv_heads,
            dim,
            compress_ratio,
            page,
            topk,
            plan_max_seq_len,
            device=q.device,
            workspace_buffer=workspace_buffer,
            group_size=group,
            packed_query=indptr is not None,
            split_kv=splits,
            q_dtype=q.dtype,
            kv_dtype=k.dtype,
            out_dtype=out.dtype,
        )
        plan = _QSAPrimTSPlan(wrapper, indptr)
        plans[key] = plan
        eager_keys = [
            key
            for key, plan in plans.items()
            if key[0] == metadata.cache_group and not plan.captured
        ]
        limit = metadata.prefill_plan_limit if is_prefill else metadata.eager_plan_limit
        if len(eager_keys) > limit:
            del plans[eager_keys[0]]
    else:
        plans.move_to_end(key)

    if metadata.bi_superblock128 and not force_single_query:
        from .bi_qsa_topk_cuda import bi_qsa_superblock128_meta

        if plan.wrapper._prepared_plan is None:
            plan.wrapper.run(
                q,
                (k_hnd, v_hnd),
                table,
                block_ids,
                token_to_req,
                positions,
                qo_indptr=plan.offsets,
                sm_scale=dim**-0.5,
                v_scale=1.0,
                out=primts_out,
            )
        _prep = plan.wrapper._prepared_plan
        _mp = _prep._metadata_plan
        bi_qsa_superblock128_meta(
            block_ids,
            table,
            token_to_req,
            positions,
            plan.offsets,
            _mp.q_token_kv_block_sparse_page_indices,
            _mp.q_token_kv_block_sparse_page_memberships,
            _mp.seq_lens,
            page,
            min(max_seq_len, 16384),
            group,
        )
        _prep._attention_plan._run_unchecked(
            q,
            primts_out,
            dim**-0.5,
            1.0,
            None,
        )
    else:
        plan.wrapper.run(
            q,
            (k_hnd, v_hnd),
            table,
            block_ids,
            token_to_req,
            positions,
            qo_indptr=plan.offsets,
            sm_scale=dim**-0.5,
            v_scale=1.0,
            out=primts_out,
        )
    if torch.cuda.is_current_stream_capturing():
        plan.captured = True
    _sigmoid_gate_mul_kernel[(cdiv(out.numel(), 2048),)](
        out,
        gate,
        out.numel(),
        BLOCK=2048,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
    if _bi_scatter_out is not None:
        _orig_out, _d_idx, _out_dn = _bi_scatter_out
        _orig_out.index_copy_(0, _d_idx, _out_dn)
    logger.info_once("Qwen4Exp QSA is using PrimTS with inline QAT NVFP4 KV.")


__all__ = [
    "QSAPrimTSMetadata",
    "build_qsa_nvfp4_primts_metadata",
    "qsa_nvfp4_max_workspace_size",
    "qsa_nvfp4_paged_attention",
    "qsa_nvfp4_primts_attention",
    "qsa_nvfp4_workspace_size",
    "qsa_store_nvfp4_cache",
]
