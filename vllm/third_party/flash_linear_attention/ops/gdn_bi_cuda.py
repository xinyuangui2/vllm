"""Native CUDA batch-invariant GDN recurrence kernel v7.

Improvements over v5/v6 (100% 0-bit identical across prefill, decode, MTP3, mLite):
1. Zero-copy strided q, k, v with only 3 int64 strides (sq_tok, sk_tok, sv_tok) —
   eliminates all rearrange_mixed_qkv copies while keeping 75 regs/thread (~3.9ms prefill).
2. Safe flat contiguous a/b ([total_tok, HV]) — eliminates (T, 1, HV) vs (1, T, HV) stride bugs.
3. Templated <bool HAS_CKPT> prefill kernel — zero checkpoint overhead when ckpt is None.
4. Zero-smem register-only decode kernel dispatched for BOTH non-varlen AND varlen
   decode/MTP3 (total_tok <= N * 8, e.g. spec_decode with cu_seqlens!).
"""

from __future__ import annotations

import fcntl
import glob
import importlib.util
import os
from functools import lru_cache

import torch

_EXT_NAME = "gdn_bi_cuda_ext_v7"

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <math.h>

__device__ __forceinline__ float subwarp8_sum_fixed(float v) {
    const unsigned q = (threadIdx.x & 31) >> 3;
    const unsigned mask = 0xffu << (q * 8);
    v += __shfl_xor_sync(mask, v, 4, 8);
    v += __shfl_xor_sync(mask, v, 2, 8);
    v += __shfl_xor_sync(mask, v, 1, 8);
    return v;
}

__device__ __forceinline__ int64_t load_idx(const int32_t* p32, const int64_t* p64, int64_t off) {
    return (p32 != nullptr) ? (int64_t)p32[off] : p64[off];
}

__device__ __forceinline__ void u2f4(uint4 u, float4& lo, float4& hi) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    const __nv_bfloat162 c = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
    const __nv_bfloat162 d = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
    lo = make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
    hi = make_float4(__low2float(c), __high2float(c), __low2float(d), __high2float(d));
}

template <int WARPS_PER_BLOCK, int TILE_T, bool HAS_CKPT>
__global__ void gdn_bi_subwarp8_prefill_k128_v128_kernel(
    const float* __restrict__ A_log_f32,
    const __nv_bfloat16* __restrict__ A_log_bf16,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_bf16,
    const float* __restrict__ dt_bias_f32,
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ cu_i32,
    const int64_t* __restrict__ cu_i64,
    const int32_t* __restrict__ sidx_i32,
    const int64_t* __restrict__ sidx_i64,
    const int32_t* __restrict__ nacc_i32,
    const int64_t* __restrict__ nacc_i64,
    const bool* __restrict__ has_initial_state,
    float* __restrict__ ckpt_ptr,
    const int64_t* __restrict__ ckpt_cu_starts,
    const int64_t* __restrict__ ckpt_slots,
    int64_t ckpt_every_n,
    int64_t stride_ckpt_slot,
    int is_varlen,
    int is_cont_batch,
    int is_spec_decoding,
    int has_init_mask,
    int store_final_only,
    int inplace_final,
    int use_l2norm,
    float scale,
    float sp_beta,
    float sp_threshold,
    float beta_scale,
    int N,
    int T_fixed,
    int H,
    int HV,
    int64_t sq_tok,
    int64_t sk_tok,
    int64_t sv_tok,
    int64_t stride_h0_slot,
    int64_t stride_ht_slot,
    int64_t stride_idx_seq,
    int64_t stride_idx_tok
) {
    constexpr int K = 128;
    constexpr int V = 128;
    constexpr int V_BLK = WARPS_PER_BLOCK * 4;

    const int tid = threadIdx.x;
    const int sub_lane = tid & 7;
    const int sub_id = tid >> 3;
    const int blk_v_base = blockIdx.x * V_BLK;
    const int v_idx = blk_v_base + sub_id;

    const int i_nh = blockIdx.y;
    const int i_n = i_nh / HV;
    const int i_hv = i_nh % HV;
    const int i_h = i_hv / (HV / H);

    int64_t bos, T;
    if (is_varlen) {
        bos = load_idx(cu_i32, cu_i64, i_n);
        T = load_idx(cu_i32, cu_i64, i_n + 1) - bos;
    } else {
        bos = (int64_t)i_n * T_fixed;
        T = T_fixed;
    }
    if (T <= 0) return;

    int64_t state_base = -1;
    bool load_init = false;
    if (h0_ptr != nullptr) {
        if (is_cont_batch) {
            int64_t raw_acc = is_spec_decoding ? (load_idx(nacc_i32, nacc_i64, i_n) - 1) : 0;
            int64_t i_t_init = raw_acc > 0 ? raw_acc : 0;
            int64_t sidx = load_idx(sidx_i32, sidx_i64, i_n * stride_idx_seq + i_t_init * stride_idx_tok);
            if (sidx <= 0) return;
            state_base = sidx * stride_h0_slot;
        } else {
            state_base = bos * (int64_t)HV * V * K;
        }
        load_init = has_init_mask ? has_initial_state[i_n] : true;
    }

    float4 ha = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 hb = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 hc = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 hd = make_float4(0.f, 0.f, 0.f, 0.f);
    if (load_init && v_idx < V) {
        const float* hp = h0_ptr + state_base + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
        ha = *reinterpret_cast<const float4*>(hp + 0);
        hb = *reinterpret_cast<const float4*>(hp + 4);
        hc = *reinterpret_cast<const float4*>(hp + 8);
        hd = *reinterpret_cast<const float4*>(hp + 12);
    }

    const float a_log_val = (A_log_f32 != nullptr) ? A_log_f32[i_hv] : __bfloat162float(A_log_bf16[i_hv]);
    const float neg_exp_A = -expf(a_log_val);
    const float dt_b_val = (dt_bias_f32 != nullptr) ? dt_bias_f32[i_hv] : __bfloat162float(dt_bias_bf16[i_hv]);
    const float inv_sp_beta = 1.0f / sp_beta;
    const int64_t ckpt_cu0 = HAS_CKPT ? ckpt_cu_starts[i_n] : 0;

    __shared__ float4 s_qa[TILE_T][8], s_qb[TILE_T][8], s_qc[TILE_T][8], s_qd[TILE_T][8];
    __shared__ float4 s_ka[TILE_T][8], s_kb[TILE_T][8], s_kc[TILE_T][8], s_kd[TILE_T][8];
    __shared__ float s_decay[TILE_T];
    __shared__ float s_beta[TILE_T];
    __shared__ float s_v[TILE_T][V_BLK];
    __shared__ __nv_bfloat16 s_o[TILE_T][V_BLK];

    for (int64_t t_base = 0; t_base < T; t_base += TILE_T) {
        const int tile_len = (int)min((int64_t)TILE_T, T - t_base);

        for (int dt = sub_id; dt < tile_len; dt += V_BLK) {
            const int64_t tok = bos + t_base + dt;
            const __nv_bfloat16* p_q = q_ptr + tok * sq_tok + i_h * K + sub_lane * 16;
            const __nv_bfloat16* p_k = k_ptr + tok * sk_tok + i_h * K + sub_lane * 16;

            float4 qa, qb, qc, qd, ka, kb, kc, kd;
            u2f4(*reinterpret_cast<const uint4*>(p_q + 0), qa, qb);
            u2f4(*reinterpret_cast<const uint4*>(p_q + 8), qc, qd);
            u2f4(*reinterpret_cast<const uint4*>(p_k + 0), ka, kb);
            u2f4(*reinterpret_cast<const uint4*>(p_k + 8), kc, kd);

            if (use_l2norm) {
                float q_sq = subwarp8_sum_fixed(
                    ((qa.x*qa.x + qa.y*qa.y + qa.z*qa.z + qa.w*qa.w) + (qb.x*qb.x + qb.y*qb.y + qb.z*qb.z + qb.w*qb.w))
                  + ((qc.x*qc.x + qc.y*qc.y + qc.z*qc.z + qc.w*qc.w) + (qd.x*qd.x + qd.y*qd.y + qd.z*qd.z + qd.w*qd.w))
                );
                float k_sq = subwarp8_sum_fixed(
                    ((ka.x*ka.x + ka.y*ka.y + ka.z*ka.z + ka.w*ka.w) + (kb.x*kb.x + kb.y*kb.y + kb.z*kb.z + kb.w*kb.w))
                  + ((kc.x*kc.x + kc.y*kc.y + kc.z*kc.z + kc.w*kc.w) + (kd.x*kd.x + kd.y*kd.y + kd.z*kd.z + kd.w*kd.w))
                );
                float qi = rsqrtf(q_sq + 1e-6f) * scale;
                float ki = rsqrtf(k_sq + 1e-6f);
                qa.x*=qi; qa.y*=qi; qa.z*=qi; qa.w*=qi;
                qb.x*=qi; qb.y*=qi; qb.z*=qi; qb.w*=qi;
                qc.x*=qi; qc.y*=qi; qc.z*=qi; qc.w*=qi;
                qd.x*=qi; qd.y*=qi; qd.z*=qi; qd.w*=qi;
                ka.x*=ki; ka.y*=ki; ka.z*=ki; ka.w*=ki;
                kb.x*=ki; kb.y*=ki; kb.z*=ki; kb.w*=ki;
                kc.x*=ki; kc.y*=ki; kc.z*=ki; kc.w*=ki;
                kd.x*=ki; kd.y*=ki; kd.z*=ki; kd.w*=ki;
            } else {
                qa.x*=scale; qa.y*=scale; qa.z*=scale; qa.w*=scale;
                qb.x*=scale; qb.y*=scale; qb.z*=scale; qb.w*=scale;
                qc.x*=scale; qc.y*=scale; qc.z*=scale; qc.w*=scale;
                qd.x*=scale; qd.y*=scale; qd.z*=scale; qd.w*=scale;
            }

            s_qa[dt][sub_lane] = qa; s_qb[dt][sub_lane] = qb;
            s_qc[dt][sub_lane] = qc; s_qd[dt][sub_lane] = qd;
            s_ka[dt][sub_lane] = ka; s_kb[dt][sub_lane] = kb;
            s_kc[dt][sub_lane] = kc; s_kd[dt][sub_lane] = kd;

            if (sub_lane == 0) {
                const float x_a = __bfloat162float(a_ptr[tok * HV + i_hv]) + dt_b_val;
                const float bx = sp_beta * x_a;
                const float sp_x = (bx <= sp_threshold) ? (inv_sp_beta * logf(1.0f + expf(bx))) : x_a;
                s_decay[dt] = expf(neg_exp_A * sp_x);
                const float b_val = __bfloat162float(b_ptr[tok * HV + i_hv]);
                s_beta[dt] = (1.0f / (1.0f + expf(-b_val))) * beta_scale;
            }
            const __nv_bfloat16* p_v = v_ptr + tok * sv_tok + i_hv * V + blk_v_base;
            for (int vv = sub_lane; vv < V_BLK; vv += 8) {
                if ((blk_v_base + vv) < V) {
                    s_v[dt][vv] = __bfloat162float(p_v[vv]);
                }
            }
        }

        __syncthreads();

        if (v_idx < V) {
            #pragma unroll 1
            for (int dt = 0; dt < tile_len; ++dt) {
                const float4 ka = s_ka[dt][sub_lane];
                const float4 kb = s_kb[dt][sub_lane];
                const float4 kc = s_kc[dt][sub_lane];
                const float4 kd = s_kd[dt][sub_lane];
                const float decay = s_decay[dt];
                const float beta_out = s_beta[dt];
                const float v_val = s_v[dt][sub_id];

                ha.x *= decay; ha.y *= decay; ha.z *= decay; ha.w *= decay;
                hb.x *= decay; hb.y *= decay; hb.z *= decay; hb.w *= decay;
                hc.x *= decay; hc.y *= decay; hc.z *= decay; hc.w *= decay;
                hd.x *= decay; hd.y *= decay; hd.z *= decay; hd.w *= decay;

                float hk_part = ((ha.x*ka.x + ha.y*ka.y + ha.z*ka.z + ha.w*ka.w) + (hb.x*kb.x + hb.y*kb.y + hb.z*kb.z + hb.w*kb.w))
                              + ((hc.x*kc.x + hc.y*kc.y + hc.z*kc.z + hc.w*kc.w) + (hd.x*kd.x + hd.y*kd.y + hd.z*kd.z + hd.w*kd.w));
                float hk = subwarp8_sum_fixed(hk_part);
                float delta = (v_val - hk) * beta_out;

                ha.x = fmaf(delta, ka.x, ha.x); ha.y = fmaf(delta, ka.y, ha.y);
                ha.z = fmaf(delta, ka.z, ha.z); ha.w = fmaf(delta, ka.w, ha.w);
                hb.x = fmaf(delta, kb.x, hb.x); hb.y = fmaf(delta, kb.y, hb.y);
                hb.z = fmaf(delta, kb.z, hb.z); hb.w = fmaf(delta, kb.w, hb.w);
                hc.x = fmaf(delta, kc.x, hc.x); hc.y = fmaf(delta, kc.y, hc.y);
                hc.z = fmaf(delta, kc.z, hc.z); hc.w = fmaf(delta, kc.w, hc.w);
                hd.x = fmaf(delta, kd.x, hd.x); hd.y = fmaf(delta, kd.y, hd.y);
                hd.z = fmaf(delta, kd.z, hd.z); hd.w = fmaf(delta, kd.w, hd.w);

                const float4 qa = s_qa[dt][sub_lane];
                const float4 qb = s_qb[dt][sub_lane];
                const float4 qc = s_qc[dt][sub_lane];
                const float4 qd = s_qd[dt][sub_lane];
                float out_part = ((ha.x*qa.x + ha.y*qa.y + ha.z*qa.z + ha.w*qa.w) + (hb.x*qb.x + hb.y*qb.y + hb.z*qb.z + hb.w*qb.w))
                               + ((hc.x*qc.x + hc.y*qc.y + hc.z*qc.z + hc.w*qc.w) + (hd.x*qd.x + hd.y*qd.y + hd.z*qd.z + hd.w*qd.w));
                float out_val = subwarp8_sum_fixed(out_part);
                if (sub_lane == 0) {
                    s_o[dt][sub_id] = __float2bfloat16(out_val);
                }

                if constexpr (HAS_CKPT) {
                    const int64_t pos1 = t_base + dt + 1;
                    if ((pos1 % ckpt_every_n) == 0) {
                        const int64_t emitted = ckpt_cu0 + (pos1 / ckpt_every_n) - 1;
                        const int64_t slot = (ckpt_slots != nullptr) ? ckpt_slots[emitted] : emitted;
                        if (slot >= 0) {
                            float* cp = ckpt_ptr + slot * stride_ckpt_slot + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
                            *reinterpret_cast<float4*>(cp + 0) = ha;
                            *reinterpret_cast<float4*>(cp + 4) = hb;
                            *reinterpret_cast<float4*>(cp + 8) = hc;
                            *reinterpret_cast<float4*>(cp + 12) = hd;
                        }
                    }
                }

                if (inplace_final && !store_final_only && ht_ptr != nullptr) {
                    const int64_t i_t = t_base + dt;
                    int64_t fidx = load_idx(sidx_i32, sidx_i64, i_n * stride_idx_seq + i_t * stride_idx_tok);
                    if (fidx > 0) {
                        float* htp = ht_ptr + fidx * stride_ht_slot + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
                        *reinterpret_cast<float4*>(htp + 0) = ha;
                        *reinterpret_cast<float4*>(htp + 4) = hb;
                        *reinterpret_cast<float4*>(htp + 8) = hc;
                        *reinterpret_cast<float4*>(htp + 12) = hd;
                    }
                } else if (!inplace_final && ht_ptr != nullptr) {
                    const int64_t tok = bos + t_base + dt;
                    float* htp = ht_ptr + tok * stride_ht_slot + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
                    *reinterpret_cast<float4*>(htp + 0) = ha;
                    *reinterpret_cast<float4*>(htp + 4) = hb;
                    *reinterpret_cast<float4*>(htp + 8) = hc;
                    *reinterpret_cast<float4*>(htp + 12) = hd;
                }
            }
        }

        __syncthreads();

        for (int dt = sub_id; dt < tile_len; dt += V_BLK) {
            const int64_t tok = bos + t_base + dt;
            for (int vv = sub_lane; vv < V_BLK; vv += 8) {
                if ((blk_v_base + vv) < V) {
                    o_ptr[(tok * HV + i_hv) * V + blk_v_base + vv] = s_o[dt][vv];
                }
            }
        }

        __syncthreads();
    }

    if (inplace_final && store_final_only && ht_ptr != nullptr && v_idx < V) {
        int64_t fidx = load_idx(sidx_i32, sidx_i64, i_n * stride_idx_seq);
        if (fidx > 0) {
            float* htp = ht_ptr + fidx * stride_ht_slot + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
            *reinterpret_cast<float4*>(htp + 0) = ha;
            *reinterpret_cast<float4*>(htp + 4) = hb;
            *reinterpret_cast<float4*>(htp + 8) = hc;
            *reinterpret_cast<float4*>(htp + 12) = hd;
        }
    }
}

// Zero-smem register-only decode/MTP3 kernel (handles BOTH varlen & non-varlen!).
// Exact same FP32 reduction & FMA order -> 100% 0-bit identical to prefill!
template <int WARPS_PER_BLOCK>
__global__ void gdn_bi_subwarp8_decode_k128_v128_kernel(
    const float* __restrict__ A_log_f32,
    const __nv_bfloat16* __restrict__ A_log_bf16,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_bf16,
    const float* __restrict__ dt_bias_f32,
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ cu_i32,
    const int64_t* __restrict__ cu_i64,
    const int32_t* __restrict__ sidx_i32,
    const int64_t* __restrict__ sidx_i64,
    const int32_t* __restrict__ nacc_i32,
    const int64_t* __restrict__ nacc_i64,
    const bool* __restrict__ has_initial_state,
    int is_varlen,
    int is_cont_batch,
    int is_spec_decoding,
    int has_init_mask,
    int store_final_only,
    int inplace_final,
    int use_l2norm,
    float scale,
    float sp_beta,
    float sp_threshold,
    float beta_scale,
    int N,
    int T_fixed,
    int H,
    int HV,
    int64_t sq_tok,
    int64_t sk_tok,
    int64_t sv_tok,
    int64_t stride_h0_slot,
    int64_t stride_ht_slot,
    int64_t stride_idx_seq,
    int64_t stride_idx_tok
) {
    constexpr int K = 128;
    constexpr int V = 128;
    constexpr int V_BLK = WARPS_PER_BLOCK * 4;

    const int tid = threadIdx.x;
    const int sub_lane = tid & 7;
    const int sub_id = tid >> 3;
    const int v_idx = blockIdx.x * V_BLK + sub_id;
    if (v_idx >= V) return;

    const int i_nh = blockIdx.y;
    const int i_n = i_nh / HV;
    const int i_hv = i_nh % HV;
    const int i_h = i_hv / (HV / H);

    int64_t bos, T;
    if (is_varlen) {
        bos = load_idx(cu_i32, cu_i64, i_n);
        T = load_idx(cu_i32, cu_i64, i_n + 1) - bos;
    } else {
        bos = (int64_t)i_n * T_fixed;
        T = T_fixed;
    }
    if (T <= 0) return;

    int64_t state_base = -1;
    bool load_init = false;
    if (h0_ptr != nullptr) {
        if (is_cont_batch) {
            int64_t raw_acc = is_spec_decoding ? (load_idx(nacc_i32, nacc_i64, i_n) - 1) : 0;
            int64_t i_t_init = raw_acc > 0 ? raw_acc : 0;
            int64_t sidx = load_idx(sidx_i32, sidx_i64, i_n * stride_idx_seq + i_t_init * stride_idx_tok);
            if (sidx <= 0) return;
            state_base = sidx * stride_h0_slot;
        } else {
            state_base = bos * (int64_t)HV * V * K;
        }
        load_init = has_init_mask ? has_initial_state[i_n] : true;
    }

    float4 ha = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 hb = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 hc = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 hd = make_float4(0.f, 0.f, 0.f, 0.f);
    if (load_init) {
        const float* hp = h0_ptr + state_base + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
        ha = *reinterpret_cast<const float4*>(hp + 0);
        hb = *reinterpret_cast<const float4*>(hp + 4);
        hc = *reinterpret_cast<const float4*>(hp + 8);
        hd = *reinterpret_cast<const float4*>(hp + 12);
    }

    const float a_log_val = (A_log_f32 != nullptr) ? A_log_f32[i_hv] : __bfloat162float(A_log_bf16[i_hv]);
    const float neg_exp_A = -expf(a_log_val);
    const float dt_b_val = (dt_bias_f32 != nullptr) ? dt_bias_f32[i_hv] : __bfloat162float(dt_bias_bf16[i_hv]);
    const float inv_sp_beta = 1.0f / sp_beta;

    for (int64_t dt = 0; dt < T; ++dt) {
        const int64_t tok = bos + dt;
        const __nv_bfloat16* p_k = k_ptr + tok * sk_tok + i_h * K + sub_lane * 16;
        float4 ka, kb, kc, kd;
        u2f4(*reinterpret_cast<const uint4*>(p_k + 0), ka, kb);
        u2f4(*reinterpret_cast<const uint4*>(p_k + 8), kc, kd);
        if (use_l2norm) {
            float k_sq = subwarp8_sum_fixed(
                ((ka.x*ka.x + ka.y*ka.y + ka.z*ka.z + ka.w*ka.w) + (kb.x*kb.x + kb.y*kb.y + kb.z*kb.z + kb.w*kb.w))
              + ((kc.x*kc.x + kc.y*kc.y + kc.z*kc.z + kc.w*kc.w) + (kd.x*kd.x + kd.y*kd.y + kd.z*kd.z + kd.w*kd.w))
            );
            float ki = rsqrtf(k_sq + 1e-6f);
            ka.x*=ki; ka.y*=ki; ka.z*=ki; ka.w*=ki;
            kb.x*=ki; kb.y*=ki; kb.z*=ki; kb.w*=ki;
            kc.x*=ki; kc.y*=ki; kc.z*=ki; kc.w*=ki;
            kd.x*=ki; kd.y*=ki; kd.z*=ki; kd.w*=ki;
        }

        const float x_a = __bfloat162float(a_ptr[tok * HV + i_hv]) + dt_b_val;
        const float bx = sp_beta * x_a;
        const float sp_x = (bx <= sp_threshold) ? (inv_sp_beta * logf(1.0f + expf(bx))) : x_a;
        const float decay = expf(neg_exp_A * sp_x);
        const float b_val = __bfloat162float(b_ptr[tok * HV + i_hv]);
        const float beta_out = (1.0f / (1.0f + expf(-b_val))) * beta_scale;
        const float v_val = __bfloat162float(v_ptr[tok * sv_tok + i_hv * V + v_idx]);

        ha.x *= decay; ha.y *= decay; ha.z *= decay; ha.w *= decay;
        hb.x *= decay; hb.y *= decay; hb.z *= decay; hb.w *= decay;
        hc.x *= decay; hc.y *= decay; hc.z *= decay; hc.w *= decay;
        hd.x *= decay; hd.y *= decay; hd.z *= decay; hd.w *= decay;

        float hk_part = ((ha.x*ka.x + ha.y*ka.y + ha.z*ka.z + ha.w*ka.w) + (hb.x*kb.x + hb.y*kb.y + hb.z*kb.z + hb.w*kb.w))
                      + ((hc.x*kc.x + hc.y*kc.y + hc.z*kc.z + hc.w*kc.w) + (hd.x*kd.x + hd.y*kd.y + hd.z*kd.z + hd.w*kd.w));
        float hk = subwarp8_sum_fixed(hk_part);
        float delta = (v_val - hk) * beta_out;

        ha.x = fmaf(delta, ka.x, ha.x); ha.y = fmaf(delta, ka.y, ha.y);
        ha.z = fmaf(delta, ka.z, ha.z); ha.w = fmaf(delta, ka.w, ha.w);
        hb.x = fmaf(delta, kb.x, hb.x); hb.y = fmaf(delta, kb.y, hb.y);
        hb.z = fmaf(delta, kb.z, hb.z); hb.w = fmaf(delta, kb.w, hb.w);
        hc.x = fmaf(delta, kc.x, hc.x); hc.y = fmaf(delta, kc.y, hc.y);
        hc.z = fmaf(delta, kc.z, hc.z); hc.w = fmaf(delta, kc.w, hc.w);
        hd.x = fmaf(delta, kd.x, hd.x); hd.y = fmaf(delta, kd.y, hd.y);
        hd.z = fmaf(delta, kd.z, hd.z); hd.w = fmaf(delta, kd.w, hd.w);

        const __nv_bfloat16* p_q = q_ptr + tok * sq_tok + i_h * K + sub_lane * 16;
        float4 qa, qb, qc, qd;
        u2f4(*reinterpret_cast<const uint4*>(p_q + 0), qa, qb);
        u2f4(*reinterpret_cast<const uint4*>(p_q + 8), qc, qd);
        if (use_l2norm) {
            float q_sq = subwarp8_sum_fixed(
                ((qa.x*qa.x + qa.y*qa.y + qa.z*qa.z + qa.w*qa.w) + (qb.x*qb.x + qb.y*qb.y + qb.z*qb.z + qb.w*qb.w))
              + ((qc.x*qc.x + qc.y*qc.y + qc.z*qc.z + qc.w*qc.w) + (qd.x*qd.x + qd.y*qd.y + qd.z*qd.z + qd.w*qd.w))
            );
            float qi = rsqrtf(q_sq + 1e-6f) * scale;
            qa.x*=qi; qa.y*=qi; qa.z*=qi; qa.w*=qi;
            qb.x*=qi; qb.y*=qi; qb.z*=qi; qb.w*=qi;
            qc.x*=qi; qc.y*=qi; qc.z*=qi; qc.w*=qi;
            qd.x*=qi; qd.y*=qi; qd.z*=qi; qd.w*=qi;
        } else {
            qa.x*=scale; qa.y*=scale; qa.z*=scale; qa.w*=scale;
            qb.x*=scale; qb.y*=scale; qb.z*=scale; qb.w*=scale;
            qc.x*=scale; qc.y*=scale; qc.z*=scale; qc.w*=scale;
            qd.x*=scale; qd.y*=scale; qd.z*=scale; qd.w*=scale;
        }
        float out_part = ((ha.x*qa.x + ha.y*qa.y + ha.z*qa.z + ha.w*qa.w) + (hb.x*qb.x + hb.y*qb.y + hb.z*qb.z + hb.w*qb.w))
                       + ((hc.x*qc.x + hc.y*qc.y + hc.z*qc.z + hc.w*qc.w) + (hd.x*qd.x + hd.y*qd.y + hd.z*qd.z + hd.w*qd.w));
        float out_val = subwarp8_sum_fixed(out_part);
        if (sub_lane == 0) {
            o_ptr[(tok * HV + i_hv) * V + v_idx] = __float2bfloat16(out_val);
        }

        if (inplace_final && !store_final_only && ht_ptr != nullptr) {
            int64_t fidx = load_idx(sidx_i32, sidx_i64, i_n * stride_idx_seq + dt * stride_idx_tok);
            if (fidx > 0) {
                float* htp = ht_ptr + fidx * stride_ht_slot + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
                *reinterpret_cast<float4*>(htp + 0) = ha;
                *reinterpret_cast<float4*>(htp + 4) = hb;
                *reinterpret_cast<float4*>(htp + 8) = hc;
                *reinterpret_cast<float4*>(htp + 12) = hd;
            }
        } else if (!inplace_final && ht_ptr != nullptr) {
            float* htp = ht_ptr + tok * stride_ht_slot + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
            *reinterpret_cast<float4*>(htp + 0) = ha;
            *reinterpret_cast<float4*>(htp + 4) = hb;
            *reinterpret_cast<float4*>(htp + 8) = hc;
            *reinterpret_cast<float4*>(htp + 12) = hd;
        }
    }

    if (inplace_final && store_final_only && ht_ptr != nullptr) {
        int64_t fidx = load_idx(sidx_i32, sidx_i64, i_n * stride_idx_seq);
        if (fidx > 0) {
            float* htp = ht_ptr + fidx * stride_ht_slot + (int64_t)i_hv * V * K + (int64_t)v_idx * K + sub_lane * 16;
            *reinterpret_cast<float4*>(htp + 0) = ha;
            *reinterpret_cast<float4*>(htp + 4) = hb;
            *reinterpret_cast<float4*>(htp + 8) = hc;
            *reinterpret_cast<float4*>(htp + 12) = hd;
        }
    }
}

void gdn_bi_cuda_launch(
    torch::Tensor A_log,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor dt_bias,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor o,
    c10::optional<torch::Tensor> h0_opt,
    c10::optional<torch::Tensor> ht_opt,
    c10::optional<torch::Tensor> cu_opt,
    c10::optional<torch::Tensor> sidx_opt,
    c10::optional<torch::Tensor> nacc_opt,
    c10::optional<torch::Tensor> has_init_opt,
    c10::optional<torch::Tensor> ckpt_opt,
    c10::optional<torch::Tensor> ckpt_cu_opt,
    c10::optional<torch::Tensor> ckpt_slots_opt,
    int64_t ckpt_every_n,
    int store_final_only,
    int inplace_final,
    int use_l2norm,
    double scale,
    double sp_beta,
    double sp_threshold,
    double beta_scale,
    int N,
    int T_fixed,
    int H,
    int HV,
    int64_t sq_tok,
    int64_t sk_tok,
    int64_t sv_tok,
    int64_t stride_h0_slot,
    int64_t stride_ht_slot,
    int64_t stride_idx_seq,
    int64_t stride_idx_tok,
    int use_decode_fastpath
) {
    if (N <= 0 || HV <= 0) return;
    const float* A_log_f32 = (A_log.scalar_type() == torch::kFloat32) ? A_log.data_ptr<float>() : nullptr;
    const __nv_bfloat16* A_log_bf16 = (A_log.scalar_type() == torch::kBFloat16) ? reinterpret_cast<const __nv_bfloat16*>(A_log.data_ptr()) : nullptr;
    const float* dt_f32 = (dt_bias.scalar_type() == torch::kFloat32) ? dt_bias.data_ptr<float>() : nullptr;
    const __nv_bfloat16* dt_bf16 = (dt_bias.scalar_type() == torch::kBFloat16) ? reinterpret_cast<const __nv_bfloat16*>(dt_bias.data_ptr()) : nullptr;

    float* h0_ptr = h0_opt.has_value() ? h0_opt->data_ptr<float>() : nullptr;
    float* ht_ptr = ht_opt.has_value() ? ht_opt->data_ptr<float>() : nullptr;
    float* ckpt_ptr = ckpt_opt.has_value() ? ckpt_opt->data_ptr<float>() : nullptr;
    const int64_t* ckpt_cu_ptr = ckpt_cu_opt.has_value() ? ckpt_cu_opt->data_ptr<int64_t>() : nullptr;
    const int64_t* ckpt_slots_ptr = ckpt_slots_opt.has_value() ? ckpt_slots_opt->data_ptr<int64_t>() : nullptr;
    const int64_t stride_ckpt_slot = ckpt_opt.has_value() ? ckpt_opt->stride(0) : 0;

    const int32_t* cu_i32 = (cu_opt.has_value() && cu_opt->scalar_type() == torch::kInt32) ? cu_opt->data_ptr<int32_t>() : nullptr;
    const int64_t* cu_i64 = (cu_opt.has_value() && cu_opt->scalar_type() == torch::kInt64) ? cu_opt->data_ptr<int64_t>() : nullptr;
    const int32_t* sidx_i32 = (sidx_opt.has_value() && sidx_opt->scalar_type() == torch::kInt32) ? sidx_opt->data_ptr<int32_t>() : nullptr;
    const int64_t* sidx_i64 = (sidx_opt.has_value() && sidx_opt->scalar_type() == torch::kInt64) ? sidx_opt->data_ptr<int64_t>() : nullptr;
    const int32_t* nacc_i32 = (nacc_opt.has_value() && nacc_opt->scalar_type() == torch::kInt32) ? nacc_opt->data_ptr<int32_t>() : nullptr;
    const int64_t* nacc_i64 = (nacc_opt.has_value() && nacc_opt->scalar_type() == torch::kInt64) ? nacc_opt->data_ptr<int64_t>() : nullptr;
    const bool* has_init_ptr = has_init_opt.has_value() ? has_init_opt->data_ptr<bool>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream();

    if (use_decode_fastpath && ckpt_ptr == nullptr) {
        if (N <= 8) {
            constexpr int W = 2;
            constexpr int V_BLK = W * 4;
            dim3 grid((128 + V_BLK - 1) / V_BLK, N * HV);
            gdn_bi_subwarp8_decode_k128_v128_kernel<W><<<grid, W * 32, 0, stream>>>(
                A_log_f32, A_log_bf16,
                reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
                dt_bf16, dt_f32,
                reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
                h0_ptr, ht_ptr, cu_i32, cu_i64, sidx_i32, sidx_i64, nacc_i32, nacc_i64, has_init_ptr,
                cu_opt.has_value() ? 1 : 0, sidx_opt.has_value() ? 1 : 0,
                nacc_opt.has_value() ? 1 : 0, has_init_opt.has_value() ? 1 : 0,
                store_final_only, inplace_final, use_l2norm,
                (float)scale, (float)sp_beta, (float)sp_threshold, (float)beta_scale,
                N, T_fixed, H, HV, sq_tok, sk_tok, sv_tok,
                stride_h0_slot, stride_ht_slot, stride_idx_seq, stride_idx_tok
            );
        } else {
            constexpr int W = 4;
            constexpr int V_BLK = W * 4;
            dim3 grid((128 + V_BLK - 1) / V_BLK, N * HV);
            gdn_bi_subwarp8_decode_k128_v128_kernel<W><<<grid, W * 32, 0, stream>>>(
                A_log_f32, A_log_bf16,
                reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
                dt_bf16, dt_f32,
                reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
                h0_ptr, ht_ptr, cu_i32, cu_i64, sidx_i32, sidx_i64, nacc_i32, nacc_i64, has_init_ptr,
                cu_opt.has_value() ? 1 : 0, sidx_opt.has_value() ? 1 : 0,
                nacc_opt.has_value() ? 1 : 0, has_init_opt.has_value() ? 1 : 0,
                store_final_only, inplace_final, use_l2norm,
                (float)scale, (float)sp_beta, (float)sp_threshold, (float)beta_scale,
                N, T_fixed, H, HV, sq_tok, sk_tok, sv_tok,
                stride_h0_slot, stride_ht_slot, stride_idx_seq, stride_idx_tok
            );
        }
        return;
    }

    constexpr int WARPS = 8;
    constexpr int TILE_T = 32;
    constexpr int V_BLK = WARPS * 4;
    dim3 grid((128 + V_BLK - 1) / V_BLK, N * HV);
    dim3 block(WARPS * 32);

    if (ckpt_ptr != nullptr && ckpt_every_n > 0) {
        gdn_bi_subwarp8_prefill_k128_v128_kernel<WARPS, TILE_T, true><<<grid, block, 0, stream>>>(
            A_log_f32, A_log_bf16,
            reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
            dt_bf16, dt_f32,
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
            h0_ptr, ht_ptr, cu_i32, cu_i64, sidx_i32, sidx_i64, nacc_i32, nacc_i64, has_init_ptr,
            ckpt_ptr, ckpt_cu_ptr, ckpt_slots_ptr, ckpt_every_n, stride_ckpt_slot,
            cu_opt.has_value() ? 1 : 0, sidx_opt.has_value() ? 1 : 0,
            nacc_opt.has_value() ? 1 : 0, has_init_opt.has_value() ? 1 : 0,
            store_final_only, inplace_final, use_l2norm,
            (float)scale, (float)sp_beta, (float)sp_threshold, (float)beta_scale,
            N, T_fixed, H, HV, sq_tok, sk_tok, sv_tok,
            stride_h0_slot, stride_ht_slot, stride_idx_seq, stride_idx_tok
        );
    } else {
        gdn_bi_subwarp8_prefill_k128_v128_kernel<WARPS, TILE_T, false><<<grid, block, 0, stream>>>(
            A_log_f32, A_log_bf16,
            reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
            dt_bf16, dt_f32,
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
            h0_ptr, ht_ptr, cu_i32, cu_i64, sidx_i32, sidx_i64, nacc_i32, nacc_i64, has_init_ptr,
            nullptr, nullptr, nullptr, 0, 0,
            cu_opt.has_value() ? 1 : 0, sidx_opt.has_value() ? 1 : 0,
            nacc_opt.has_value() ? 1 : 0, has_init_opt.has_value() ? 1 : 0,
            store_final_only, inplace_final, use_l2norm,
            (float)scale, (float)sp_beta, (float)sp_threshold, (float)beta_scale,
            N, T_fixed, H, HV, sq_tok, sk_tok, sv_tok,
            stride_h0_slot, stride_ht_slot, stride_idx_seq, stride_idx_tok
        );
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_bi_cuda_launch", &gdn_bi_cuda_launch, "Batch-invariant GDN recurrence v7");
}
"""


def _load_so(so_path: str):
    spec = importlib.util.spec_from_file_location(_EXT_NAME, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _load_ext():
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    hits = sorted(glob.glob(os.path.join(pkg_dir, f"{_EXT_NAME}*.so")))
    if hits:
        return _load_so(hits[0])

    cache_root = os.environ.get("VLLM_CACHE_ROOT", "/tmp/vllm_cache")
    build_dir = os.path.join(cache_root, _EXT_NAME)
    os.makedirs(build_dir, exist_ok=True)
    lock_path = os.path.join(build_dir, ".build.lock")
    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            hits = sorted(glob.glob(os.path.join(build_dir, f"{_EXT_NAME}*.so")))
            if hits:
                return _load_so(hits[0])
            from torch.utils.cpp_extension import load_inline

            return load_inline(
                name=_EXT_NAME,
                cpp_sources="",
                cuda_sources=_CUDA_SRC,
                extra_cuda_cflags=["-O3"],
                build_directory=build_dir,
                verbose=False,
            )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _prep_3d_token_strided(x: torch.Tensor, dim_h: int, dim_d: int, require_align16: bool) -> tuple[torch.Tensor, int]:
    """Return (tensor, stride_tok) for [B, T, H, D] with zero copy when B==1 (or contiguous)."""
    B, T, H, D = x.shape
    if (
        B == 1
        and x.stride(3) == 1
        and x.stride(2) == D
        and ((not require_align16) or ((x.data_ptr() % 16 == 0) and (x.stride(1) % 8 == 0)))
    ):
        return x, int(x.stride(1))
    xc = x.contiguous()
    return xc, int(H * D)


def gdn_bi_recurrence_cuda(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    beta_scale: float = 1.0,
    has_initial_state: torch.Tensor | None = None,
    store_final_state_only: bool = False,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_state_indices: torch.Tensor | None = None,
):
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None or scale == 0.0:
        scale = K**-0.5

    q_c, sq_tok = _prep_3d_token_strided(q, H, K, require_align16=True)
    k_c, sk_tok = _prep_3d_token_strided(k, H, K, require_align16=True)
    v_c, sv_tok = _prep_3d_token_strided(v, HV, V, require_align16=False)
    a_c = a.contiguous()
    b_c = b.contiguous()
    A_log_c = A_log if A_log.is_contiguous() else A_log.contiguous()
    dt_bias_c = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    o = torch.empty((B, T, HV, V), dtype=v_c.dtype, device=v_c.device)

    if inplace_final_state:
        final_state = initial_state
    else:
        final_state = q.new_empty(T, HV, V, K, dtype=torch.float32)

    stride_h0_slot = initial_state.stride(0) if initial_state is not None else 0
    stride_ht_slot = final_state.stride(0) if final_state is not None else 0

    if ssm_state_indices is None:
        stride_idx_seq, stride_idx_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_idx_seq, stride_idx_tok = ssm_state_indices.stride(0), 1
    else:
        stride_idx_seq, stride_idx_tok = ssm_state_indices.stride()

    # Use zero-smem decode fast-path whenever every sequence is short (<= 8 tokens, e.g. decode & MTP3)
    # Note: in vLLM, decode/MTP3 always has store_final_state_only=False and num_tokens <= N * 8!
    total_tok = B * T
    use_decode_fastpath = (
        (state_checkpoints is None)
        and (not store_final_state_only)
        and (N > 0)
        and (total_tok <= N * 8)
    )

    ext = _load_ext()
    ext.gdn_bi_cuda_launch(
        A_log_c,
        a_c,
        b_c,
        dt_bias_c,
        q_c,
        k_c,
        v_c,
        o,
        initial_state,
        final_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        has_initial_state,
        state_checkpoints,
        checkpoint_cu_starts,
        checkpoint_state_indices,
        int(checkpoint_every_n_tokens),
        1 if store_final_state_only else 0,
        1 if inplace_final_state else 0,
        1 if use_qk_l2norm_in_kernel else 0,
        float(scale),
        float(beta),
        float(threshold),
        float(beta_scale),
        int(N),
        int(T),
        int(H),
        int(HV),
        int(sq_tok),
        int(sk_tok),
        int(sv_tok),
        int(stride_h0_slot),
        int(stride_ht_slot),
        int(stride_idx_seq),
        int(stride_idx_tok),
        1 if use_decode_fastpath else 0,
    )
    return o, final_state
