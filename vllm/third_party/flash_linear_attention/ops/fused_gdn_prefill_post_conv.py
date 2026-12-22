# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused post-conv1d preparation for GDN prefill.

Replaces the chain:
    split → rearrange → contiguous * 3 → l2norm * 2 → gating
with a **single Triton kernel** that reads the conv'd mixed_qkv output
and writes directly to q/k/v/g/beta in the target contiguous layout.

"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _fused_post_conv_kernel(
    # ---- inputs ----
    mixed_qkv_ptr,  # [L, qkv_dim] conv'd output (contiguous)
    a_ptr,  # [L, HV]
    b_ptr,  # [L, HV]
    # ---- params ----
    A_log_ptr,  # [HV]
    dt_bias_ptr,  # [HV]
    # ---- outputs ----
    q_ptr,  # [L, H, K] contiguous
    k_ptr,  # [L, H, K] contiguous
    v_ptr,  # [L, HV, V] contiguous
    g_ptr,  # [L, HV] float32
    beta_ptr,  # [L, HV] float32
    # ---- strides ----
    stride_x_tok,  # qkv_dim
    stride_a_tok,  # HV
    stride_b_tok,  # HV
    stride_q_tok,  # H * K
    stride_k_tok,  # H * K
    stride_v_tok,  # HV * V
    # ---- dims ----
    L,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    APPLY_L2NORM: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    OUTPUT_G_EXP: tl.constexpr,
    BETA_SCALE: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """Single fused kernel for post-conv1d preparation.

    Grid: (ceil(L, BLOCK_T), H + HV)
      - program_id(1) in [0, H):    Q/K head processing + l2norm
      - program_id(1) in [H, H+HV): V head processing + gating
    """
    i_tb = tl.program_id(0)
    i_head = tl.program_id(1)

    HK: tl.constexpr = H * K

    # Move every pointer to the block's first token in int64, so that
    # token * stride does not overflow int32 for large batches.
    t_start = i_tb.to(tl.int64) * BLOCK_T
    mixed_qkv_ptr += t_start * stride_x_tok
    a_ptr += t_start * stride_a_tok
    b_ptr += t_start * stride_b_tok
    q_ptr += t_start * stride_q_tok
    k_ptr += t_start * stride_k_tok
    v_ptr += t_start * stride_v_tok
    g_ptr += t_start * HV
    beta_ptr += t_start * HV

    offs_t = tl.arange(0, BLOCK_T)  # [BLOCK_T], relative to t_start
    mask_t = t_start + offs_t < L

    if i_head < H:
        # ============ Q/K head processing ============
        i_h = i_head
        offs_k = tl.arange(0, BK)  # [BK]
        mask_k = offs_k < K
        mask_qk_2d = mask_t[:, None] & mask_k[None, :]  # [BLOCK_T, BK]

        # Load Q features: mixed_qkv[t, i_h*K + k]
        q_offsets = offs_t[:, None] * stride_x_tok + i_h * K + offs_k[None, :]
        q_f32 = tl.load(mixed_qkv_ptr + q_offsets, mask=mask_qk_2d, other=0).to(tl.float32)

        # Load K features: mixed_qkv[t, HK + i_h*K + k]
        k_offsets = offs_t[:, None] * stride_x_tok + HK + i_h * K + offs_k[None, :]
        k_f32 = tl.load(mixed_qkv_ptr + k_offsets, mask=mask_qk_2d, other=0).to(tl.float32)

        if APPLY_L2NORM:
            q_sq_sum = tl.sum(q_f32 * q_f32, axis=1)  # [BLOCK_T]
            q_inv = 1.0 / tl.sqrt(q_sq_sum + L2NORM_EPS)
            q_f32 = q_f32 * q_inv[:, None]

            k_sq_sum = tl.sum(k_f32 * k_f32, axis=1)
            k_inv = 1.0 / tl.sqrt(k_sq_sum + L2NORM_EPS)
            k_f32 = k_f32 * k_inv[:, None]

        # Store Q
        q_out = offs_t[:, None] * stride_q_tok + i_h * K + offs_k[None, :]
        tl.store(
            q_ptr + q_out,
            q_f32.to(q_ptr.dtype.element_ty),
            mask=mask_qk_2d,
        )

        # Store K
        k_out = offs_t[:, None] * stride_k_tok + i_h * K + offs_k[None, :]
        tl.store(
            k_ptr + k_out,
            k_f32.to(k_ptr.dtype.element_ty),
            mask=mask_qk_2d,
        )
    else:
        # ============ V head + gating processing ============
        i_hv = i_head - H
        offs_v = tl.arange(0, BV)  # [BV]
        mask_v = offs_v < V
        mask_v_2d = mask_t[:, None] & mask_v[None, :]  # [BLOCK_T, BV]

        V_OFFSET: tl.constexpr = 2 * H * K

        # Load V features: mixed_qkv[t, 2*H*K + i_hv*V + v]
        v_offsets = (
            offs_t[:, None] * stride_x_tok + V_OFFSET + i_hv * V + offs_v[None, :]
        )
        v_vals = tl.load(mixed_qkv_ptr + v_offsets, mask=mask_v_2d, other=0)

        # Store V
        v_out = offs_t[:, None] * stride_v_tok + i_hv * V + offs_v[None, :]
        tl.store(v_ptr + v_out, v_vals, mask=mask_v_2d)

        # Gating: one scalar per (token, v-head)
        A_log_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)

        a_offsets = offs_t * stride_a_tok + i_hv
        b_offsets = offs_t * stride_b_tok + i_hv
        a_vals = tl.load(a_ptr + a_offsets, mask=mask_t, other=0).to(tl.float32)
        b_vals = tl.load(b_ptr + b_offsets, mask=mask_t, other=0).to(tl.float32)

        # g = -exp(A_log) * softplus(a + dt_bias)
        x = a_vals + dt_bias_val
        sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
        sp = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
        g_vals = -tl.exp(A_log_val) * sp

        if OUTPUT_G_EXP:
            g_vals = tl.exp(g_vals)

        beta_vals = tl.sigmoid(b_vals)
        if BETA_SCALE != 1.0:
            beta_vals *= BETA_SCALE

        gb_offsets = offs_t * HV + i_hv
        tl.store(g_ptr + gb_offsets, g_vals, mask=mask_t)
        tl.store(beta_ptr + gb_offsets, beta_vals, mask=mask_t)


def fused_post_conv_prep(
    conv_output: torch.Tensor,  # [L, qkv_dim] conv'd mixed_qkv
    a: torch.Tensor,  # [L, HV]
    b: torch.Tensor,  # [L, HV]
    A_log: torch.Tensor,  # [HV]
    dt_bias: torch.Tensor,  # [HV]
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    apply_l2norm: bool = True,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-conv1d prep: split + l2norm + gating in one kernel.

    Args:
        conv_output: [L, qkv_dim] contiguous conv'd mixed_qkv
        a: [L, HV] gating input
        b: [L, HV] gating input
        A_log: [HV] log decay parameter
        dt_bias: [HV] dt bias parameter
        num_k_heads: number of K heads (H)
        head_k_dim: dimension per K head (K)
        head_v_dim: dimension per V head (V)
        apply_l2norm: whether to L2-normalize q and k
        output_g_exp: if True, output exp(g) instead of g (for FlashInfer)
        beta_scale: multiplier applied to sigmoid(b).

    Returns:
        q: [L, H, K] contiguous, optionally l2-normalized
        k: [L, H, K] contiguous, optionally l2-normalized
        v: [L, HV, V] contiguous
        g: [L, HV] float32
        beta: [L, HV] float32
    """
    L = conv_output.shape[0]
    qkv_dim = conv_output.shape[1]
    H = num_k_heads
    K = head_k_dim
    V = head_v_dim
    HV = A_log.shape[0]
    dtype = conv_output.dtype
    device = conv_output.device

    assert qkv_dim == 2 * H * K + HV * V, (
        f"qkv_dim={qkv_dim} != 2*H*K + HV*V = {2 * H * K + HV * V}"
    )

    # Allocate outputs in target contiguous layout
    q = torch.empty(L, H, K, dtype=dtype, device=device)
    k = torch.empty(L, H, K, dtype=dtype, device=device)
    v = torch.empty(L, HV, V, dtype=dtype, device=device)
    g = torch.empty(L, HV, dtype=torch.float32, device=device)
    beta = torch.empty(L, HV, dtype=torch.float32, device=device)

    if L == 0:
        return q, k, v, g, beta

    # ---- Kernel config ----
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    BLOCK_T = 16  # tokens per block

    # Single kernel: blocks [0,H) do Q/K, blocks [H, H+HV) do V+gating
    grid = (triton.cdiv(L, BLOCK_T), H + HV)
    _fused_post_conv_kernel[grid](
        mixed_qkv_ptr=conv_output,
        a_ptr=a,
        b_ptr=b,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        q_ptr=q,
        k_ptr=k,
        v_ptr=v,
        g_ptr=g,
        beta_ptr=beta,
        stride_x_tok=conv_output.stride(0),
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        stride_q_tok=q.stride(0),
        stride_k_tok=k.stride(0),
        stride_v_tok=v.stride(0),
        L=L,
        H=H,
        HV=HV,
        K=K,
        V=V,
        APPLY_L2NORM=apply_l2norm,
        L2NORM_EPS=1e-6,
        OUTPUT_G_EXP=output_g_exp,
        BETA_SCALE=beta_scale,
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_T=BLOCK_T,
        BK=BK,
        BV=BV,
        num_warps=4,
        num_stages=2,
    )

    return q, k, v, g, beta


@triton.jit
def _post_conv_gating_kernel(
    a_ptr,  # [L, HV]
    b_ptr,  # [L, HV]
    A_log_ptr,  # [HV]
    dt_bias_ptr,  # [HV]
    g_ptr,  # [L, HV] float32
    beta_ptr,  # [L, HV] float32
    stride_a_tok,
    stride_b_tok,
    L,
    HV: tl.constexpr,
    OUTPUT_G_EXP: tl.constexpr,
    BETA_SCALE: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BHV: tl.constexpr,
):
    """g and beta of `_fused_post_conv_kernel`, with the same arithmetic."""
    t_start = tl.program_id(0).to(tl.int64) * BLOCK_T
    offs_t = t_start + tl.arange(0, BLOCK_T)
    offs_h = tl.arange(0, BHV)
    mask_h = offs_h < HV
    mask = (offs_t < L)[:, None] & mask_h[None, :]

    A_log_val = tl.load(A_log_ptr + offs_h, mask=mask_h, other=0).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0).to(tl.float32)
    a_vals = tl.load(
        a_ptr + offs_t[:, None] * stride_a_tok + offs_h[None, :], mask=mask, other=0
    ).to(tl.float32)
    b_vals = tl.load(
        b_ptr + offs_t[:, None] * stride_b_tok + offs_h[None, :], mask=mask, other=0
    ).to(tl.float32)

    x = a_vals + dt_bias_val[None, :]
    sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
    sp = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
    g_vals = -tl.exp(A_log_val)[None, :] * sp
    if OUTPUT_G_EXP:
        g_vals = tl.exp(g_vals)

    beta_vals = tl.sigmoid(b_vals)
    if BETA_SCALE != 1.0:
        beta_vals *= BETA_SCALE

    gb_offsets = offs_t[:, None] * HV + offs_h[None, :]
    tl.store(g_ptr + gb_offsets, g_vals, mask=mask)
    tl.store(beta_ptr + gb_offsets, beta_vals, mask=mask)


def fused_post_conv_gating(
    a: torch.Tensor,  # [L, HV]
    b: torch.Tensor,  # [L, HV]
    A_log: torch.Tensor,  # [HV]
    dt_bias: torch.Tensor,  # [HV]
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Only the g and beta outputs of `fused_post_conv_prep`.

    For prefill kernels that read q/k/v straight from the conv output and
    normalize q/k themselves.

    Returns:
        g: [L, HV] float32 log decay
        beta: [L, HV] float32
    """
    L, HV = a.shape
    g = torch.empty(L, HV, dtype=torch.float32, device=a.device)
    beta = torch.empty(L, HV, dtype=torch.float32, device=a.device)
    if L == 0:
        return g, beta
    assert a.stride(1) == 1 and b.stride(1) == 1
    BLOCK_T = 64
    _post_conv_gating_kernel[(triton.cdiv(L, BLOCK_T),)](
        a_ptr=a,
        b_ptr=b,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        g_ptr=g,
        beta_ptr=beta,
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        L=L,
        HV=HV,
        OUTPUT_G_EXP=output_g_exp,
        BETA_SCALE=beta_scale,
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_T=BLOCK_T,
        BHV=triton.next_power_of_2(HV),
        num_warps=4,
    )
    return g, beta


@triton.jit
def _bi_gdn_prefill_conv_prep_kernel(
    x_ptr,          # [T, dim] bf16 contiguous
    w_ptr,          # [dim, 4] bf16
    conv_state_ptr, # [num_cache, dim, state_len] bf16
    qsl_ptr,        # [num_seqs + 1] int32
    cache_idx_ptr,  # [num_seqs] int32
    has_init_ptr,   # [num_seqs] bool
    q_ptr,          # [T, H, D] bf16
    k_ptr,          # [T, H, D] bf16
    v_ptr,          # [T, HV, D] bf16
    stride_x_tok,
    stride_w_dim,
    stride_w_k,
    stride_s_seq,
    stride_s_dim,
    stride_s_tok,
    stride_cidx,
    stride_hinit,
    H: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CHUNK_T: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Fused 0-bit BI GDN prefill conv1d (width=4, SiLU) + L2norm(Q,K) + split Q/K/V.

    Uses exact 2D [BLOCK_T=16, D=128] tile with num_warps=4 so tl.sum(..., axis=1)
    matches _fused_post_conv_kernel's reduction tree bit-for-bit, and matches
    causal_conv1d_fn's bf16-tap-mul + fp32-accumulate order bit-for-bit.
    """
    seq = tl.program_id(0)
    chunk = tl.program_id(1)
    head = tl.program_id(2)

    seq_start = tl.load(qsl_ptr + seq).to(tl.int64)
    seq_end = tl.load(qsl_ptr + seq + 1).to(tl.int64)
    seqlen = (seq_end - seq_start).to(tl.int32)
    row0 = chunk * CHUNK_T
    if row0 >= seqlen:
        return

    slot = tl.load(cache_idx_ptr + seq * stride_cidx).to(tl.int64)
    if slot < 0 or (NULL_BLOCK_ID >= 0 and slot == NULL_BLOCK_ID):
        return
    load_init = tl.load(has_init_ptr + seq * stride_hinit).to(tl.int1)

    offs_d = tl.arange(0, D)
    feats = head * D + offs_d

    w0 = tl.load(w_ptr + feats * stride_w_dim + 0 * stride_w_k)
    w1 = tl.load(w_ptr + feats * stride_w_dim + 1 * stride_w_k)
    w2 = tl.load(w_ptr + feats * stride_w_dim + 2 * stride_w_k)
    w3 = tl.load(w_ptr + feats * stride_w_dim + 3 * stride_w_k)

    s_base = conv_state_ptr + slot * stride_s_seq + feats * stride_s_dim
    x_seq_base = x_ptr + seq_start * stride_x_tok + feats

    if row0 == 0:
        if load_init:
            st0 = tl.load(s_base + 0 * stride_s_tok)
            st1 = tl.load(s_base + 1 * stride_s_tok)
            st2 = tl.load(s_base + 2 * stride_s_tok)
        else:
            st0 = tl.zeros((D,), dtype=x_ptr.dtype.element_ty)
            st1 = tl.zeros((D,), dtype=x_ptr.dtype.element_ty)
            st2 = tl.zeros((D,), dtype=x_ptr.dtype.element_ty)
        # Only chunk == 0 reads conv_state, so updating it here is 100% race-free.
        if seqlen >= 3:
            ns0 = tl.load(x_seq_base + (seqlen - 3) * stride_x_tok)
            ns1 = tl.load(x_seq_base + (seqlen - 2) * stride_x_tok)
            ns2 = tl.load(x_seq_base + (seqlen - 1) * stride_x_tok)
        elif seqlen == 2:
            ns0 = st2
            ns1 = tl.load(x_seq_base + 0 * stride_x_tok)
            ns2 = tl.load(x_seq_base + 1 * stride_x_tok)
        else:
            ns0 = st1
            ns1 = st2
            ns2 = tl.load(x_seq_base + 0 * stride_x_tok)
        tl.store(s_base + 0 * stride_s_tok, ns0)
        tl.store(s_base + 1 * stride_s_tok, ns1)
        tl.store(s_base + 2 * stride_s_tok, ns2)
    else:
        st0 = tl.zeros((D,), dtype=x_ptr.dtype.element_ty)
        st1 = tl.zeros((D,), dtype=x_ptr.dtype.element_ty)
        st2 = tl.zeros((D,), dtype=x_ptr.dtype.element_ty)

    is_qk = head < 2 * H
    if head < H:
        out_base = q_ptr + seq_start * (H * D) + head * D + offs_d
        out_stride = H * D
    elif head < 2 * H:
        out_base = k_ptr + seq_start * (H * D) + (head - H) * D + offs_d
        out_stride = H * D
    else:
        out_base = v_ptr + seq_start * (HV * D) + (head - 2 * H) * D + offs_d
        out_stride = HV * D

    offs_t = tl.arange(0, BLOCK_T)
    end = tl.minimum(seqlen, row0 + CHUNK_T)
    for t0 in range(row0, end, BLOCK_T):
        t = t0 + offs_t
        mask_t = t < end
        t_m1 = t - 1
        t_m2 = t - 2
        t_m3 = t - 3

        cur = tl.load(
            x_seq_base[None, :] + t[:, None] * stride_x_tok,
            mask=mask_t[:, None],
            other=0.0,
        )
        c2 = tl.load(
            x_seq_base[None, :] + t_m1[:, None] * stride_x_tok,
            mask=(mask_t & (t_m1 >= 0))[:, None],
            other=0.0,
        )
        c1 = tl.load(
            x_seq_base[None, :] + t_m2[:, None] * stride_x_tok,
            mask=(mask_t & (t_m2 >= 0))[:, None],
            other=0.0,
        )
        c0 = tl.load(
            x_seq_base[None, :] + t_m3[:, None] * stride_x_tok,
            mask=(mask_t & (t_m3 >= 0))[:, None],
            other=0.0,
        )

        if t0 == 0:
            c2 = tl.where((t_m1 == -1)[:, None], st2[None, :], c2)
            c1 = tl.where(
                (t_m2 == -2)[:, None],
                st1[None, :],
                tl.where((t_m2 == -1)[:, None], st2[None, :], c1),
            )
            c0 = tl.where(
                (t_m3 == -3)[:, None],
                st0[None, :],
                tl.where(
                    (t_m3 == -2)[:, None],
                    st1[None, :],
                    tl.where((t_m3 == -1)[:, None], st2[None, :], c0),
                ),
            )

        acc = tl.zeros((BLOCK_T, D), dtype=tl.float32)
        acc += c0 * w0[None, :]
        acc += c1 * w1[None, :]
        acc += c2 * w2[None, :]
        acc += cur * w3[None, :]

        acc = acc / (1.0 + tl.exp(-acc))
        val_bf16 = acc.to(x_ptr.dtype.element_ty)

        if is_qk:
            xf = val_bf16.to(tl.float32)
            sq = tl.sum(xf * xf, axis=1)
            inv = 1.0 / tl.sqrt(sq + L2NORM_EPS)
            out_val = (xf * inv[:, None]).to(x_ptr.dtype.element_ty)
        else:
            out_val = val_bf16
        tl.store(
            out_base[None, :] + t[:, None] * out_stride,
            out_val,
            mask=mask_t[:, None],
        )


def bi_gdn_prefill_conv_and_prep(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    head_dim: int,
    output_g_exp: bool = True,
    beta_scale: float = 1.0,
    max_seqlen: int | None = None,
    null_block_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 0-bit BI GDN prefill conv1d + SiLU + L2norm + gating."""
    T, dim = x.shape
    HV = a.shape[1]
    H = num_k_heads
    D = head_dim
    assert dim == (2 * H + HV) * D
    assert weight.shape == (dim, 4)
    q = torch.empty((T, H, D), dtype=x.dtype, device=x.device)
    k = torch.empty((T, H, D), dtype=x.dtype, device=x.device)
    v = torch.empty((T, HV, D), dtype=x.dtype, device=x.device)
    num_seqs = query_start_loc.shape[0] - 1
    if T == 0 or num_seqs == 0:
        g = torch.empty((T, HV), dtype=torch.float32, device=x.device)
        beta = torch.empty((T, HV), dtype=torch.float32, device=x.device)
        return q, k, v, g, beta
    import os as _os
    if (
        _os.environ.get("VLLM_BI_GDN_PREFILL_CONV_CUDA", "1") != "0"
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and conv_states.dtype == torch.bfloat16
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and A_log.dtype == torch.float32
        and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and D == 128
        and x.stride(1) == 1
        and (x.data_ptr() % 8 == 0)
        and ((x.stride(0) * 2) % 8 == 0)
        and query_start_loc.dtype == torch.int32
        and cache_indices.dtype == torch.int32
        and has_initial_state.dtype == torch.bool
    ):
        from .gdn_bi_chunk_cuda import _load_ext as _load_gdn_bi_ext
        g = torch.empty((T, HV), dtype=torch.float32, device=x.device)
        beta = torch.empty((T, HV), dtype=torch.float32, device=x.device)
        _load_gdn_bi_ext().bi_gdn_prefill_conv_prep_v11(
            x,
            weight,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            a,
            b,
            A_log,
            dt_bias,
            q,
            k,
            v,
            g,
            beta,
            int(H),
            int(T if max_seqlen is None else max_seqlen),
            bool(output_g_exp),
            float(beta_scale),
            int(null_block_id),
        )
        return q, k, v, g, beta
    g, beta = fused_post_conv_gating(
        a, b, A_log, dt_bias, output_g_exp=output_g_exp, beta_scale=beta_scale
    )
    CHUNK_T = 128
    if max_seqlen is None:
        max_seqlen = T
    max_chunks = triton.cdiv(max_seqlen, CHUNK_T)
    _bi_gdn_prefill_conv_prep_kernel[(num_seqs, max_chunks, 2 * H + HV)](
        x,
        weight,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        q,
        k,
        v,
        x.stride(0),
        weight.stride(0),
        weight.stride(1),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        cache_indices.stride(0),
        has_initial_state.stride(0),
        H=H,
        HV=HV,
        D=D,
        L2NORM_EPS=1e-6,
        BLOCK_T=16,
        CHUNK_T=CHUNK_T,
        NULL_BLOCK_ID=null_block_id,
        num_warps=4,
        num_stages=2,
    )
    return q, k, v, g, beta
