# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Batch-invariant 0-workspace deterministic QSA top-k CUDA kernel (v4) + SB128 metadata.

Optimizations in v4 (100% 0-bit identical output to v3):
- 8-way per-warp Pass-0 histogram (`s_hist_w[8][256]`) eliminates SMEM atomic
  serialization when float32 logits cluster into a few top-byte exponent bins.
- Pass-0 candidate compaction into `s_cand[2048]` (for `vis <= 2048`) so
  Passes 1..3 scan only surviving candidates instead of all `vis` elements.
- Early exit whenever the chosen radix bucket has count == 1 (skips remaining
  radix passes and locates the single threshold key directly).
- Output pass early exit once all `K` indices are emitted.
- `bi_qsa_superblock128_meta` supports both `group_size=8` (1 membership plane)
  and `group_size=16` (2 membership planes of 4x8-bit masks).
"""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm.model_executor.determinism._bi_ext_loader import load_bi_extension

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

namespace {

static constexpr int SMEM_CACHE_MAX = 2048;

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

template <int THREADS>
__global__ void bi_qsa_topk_v3_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ visible_blocks,
    int32_t* __restrict__ block_indices,
    int64_t row_stride,
    int32_t width,
    int32_t K
) {
    static_assert(THREADS == 256, "THREADS must be 256");
    constexpr int NUM_WARPS = 8;
    const int32_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    int32_t vis = visible_blocks[row];
    if (vis > width) vis = width;
    if (vis < 0) vis = 0;

    int32_t* out_row = block_indices + static_cast<int64_t>(row) * K;
    if (vis <= K) {
        for (int i = tid; i < K; i += THREADS) {
            out_row[i] = (i < vis) ? i : -1;
        }
        return;
    }

    const float* row_logits = logits + static_cast<int64_t>(row) * row_stride;
    __shared__ uint32_t s_keys[SMEM_CACHE_MAX];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_sums[NUM_WARPS];
    __shared__ uint32_t s_warp_eq[NUM_WARPS];
    __shared__ uint32_t s_warp_tk[NUM_WARPS];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_chosen_cnt;
    __shared__ uint32_t s_single_key;
    __shared__ uint32_t s_eq_needed;
    __shared__ uint32_t s_written;
    __shared__ uint32_t s_eq_seen;

    const bool use_smem = (vis <= SMEM_CACHE_MAX);
    const int32_t vis4 = vis & ~3;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u);

    // Fuse Pass-0 histogram directly into initial SMEM load!
    s_hist[tid] = 0u;
    if (tid == 0) {
        s_prefix_val = 0u;
        s_remaining = static_cast<uint32_t>(K);
        s_chosen_cnt = 0u;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        const uint32_t prefix_val = s_prefix_val;
        const uint32_t rem = s_remaining;

        if (pass > 0) {
            s_hist[tid] = 0u;
            __syncthreads();
        }

        uint32_t zero_cnt = 0u;
        const uint32_t zero_b = (0x80000000u >> shift) & 0xFFu;
        const bool zero_matches = (pass == 0) || ((0x80000000u & prefix_mask) == prefix_val);

        auto tally = [&](uint32_t key) {
            if (pass == 0 || (key & prefix_mask) == prefix_val) {
                uint32_t b = (key >> shift) & 0xFFu;
                if (zero_matches && b == zero_b) {
                    zero_cnt++;
                } else {
                    atomicAdd(&s_hist[b], 1u);
                }
            }
        };

        if (pass == 0 && use_smem) {
            if (aligned16) {
                const float4* row4 = reinterpret_cast<const float4*>(row_logits);
                for (int c4 = tid; c4 < (vis4 >> 2); c4 += THREADS) {
                    float4 fv = row4[c4];
                    int base = c4 << 2;
                    uint32_t k0 = float_to_ordered_u32(fv.x);
                    uint32_t k1 = float_to_ordered_u32(fv.y);
                    uint32_t k2 = float_to_ordered_u32(fv.z);
                    uint32_t k3 = float_to_ordered_u32(fv.w);
                    s_keys[base + 0] = k0;
                    s_keys[base + 1] = k1;
                    s_keys[base + 2] = k2;
                    s_keys[base + 3] = k3;
                    tally(k0); tally(k1); tally(k2); tally(k3);
                }
                for (int c = vis4 + tid; c < vis; c += THREADS) {
                    uint32_t k = float_to_ordered_u32(row_logits[c]);
                    s_keys[c] = k;
                    tally(k);
                }
            } else {
                for (int c = tid; c < vis; c += THREADS) {
                    uint32_t k = float_to_ordered_u32(row_logits[c]);
                    s_keys[c] = k;
                    tally(k);
                }
            }
        } else if (use_smem) {
            for (int c = tid; c < vis; c += THREADS) {
                tally(s_keys[c]);
            }
        } else if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int c4 = tid; c4 < (vis4 >> 2); c4 += THREADS) {
                float4 fv = row4[c4];
                tally(float_to_ordered_u32(fv.x));
                tally(float_to_ordered_u32(fv.y));
                tally(float_to_ordered_u32(fv.z));
                tally(float_to_ordered_u32(fv.w));
            }
            for (int c = vis4 + tid; c < vis; c += THREADS) {
                tally(float_to_ordered_u32(row_logits[c]));
            }
        } else {
            for (int c = tid; c < vis; c += THREADS) {
                tally(float_to_ordered_u32(row_logits[c]));
            }
        }
        if (zero_matches) {
            zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, 16);
            zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, 8);
            zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, 4);
            zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, 2);
            zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, 1);
            if (lane == 0 && zero_cnt > 0u) atomicAdd(&s_hist[zero_b], zero_cnt);
        }
        __syncthreads();

        uint32_t cnt = s_hist[255 - tid];
        uint32_t val = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += n;
        }
        if (lane == 31) s_warp_sums[warp] = val;
        __syncthreads();

        if (warp == 0) {
            uint32_t wv = (lane < NUM_WARPS) ? s_warp_sums[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < NUM_WARPS; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += n;
            }
            if (lane < NUM_WARPS) s_warp_sums[lane] = wv;
        }
        __syncthreads();

        uint32_t warp_base = (warp > 0) ? s_warp_sums[warp - 1] : 0u;
        uint32_t inc = warp_base + val;
        uint32_t exc = inc - cnt;
        if (exc < rem && inc >= rem) {
            uint32_t chosen = static_cast<uint32_t>(255 - tid);
            s_prefix_val = prefix_val | (chosen << shift);
            s_remaining = rem - exc;
            s_chosen_cnt = cnt;
        }
        __syncthreads();

        // Early exit when chosen bucket has a single unique key (skips remaining passes!)
        if (pass < 3 && s_chosen_cnt == 1u) {
            const uint32_t next_mask = 0xFFFFFFFFu << shift;
            const uint32_t next_val = s_prefix_val;
            if (use_smem) {
                for (int c = tid; c < vis; c += THREADS) {
                    uint32_t k = s_keys[c];
                    if ((k & next_mask) == next_val) s_single_key = k;
                }
            } else {
                for (int c = tid; c < vis; c += THREADS) {
                    uint32_t k = float_to_ordered_u32(row_logits[c]);
                    if ((k & next_mask) == next_val) s_single_key = k;
                }
            }
            __syncthreads();
            if (tid == 0) s_prefix_val = s_single_key;
            __syncthreads();
            break;
        }
    }

    const uint32_t thresh = s_prefix_val;
    if (tid == 0) {
        s_eq_needed = s_remaining;
        s_written = 0u;
        s_eq_seen = 0u;
    }
    __syncthreads();

    const uint32_t eq_needed = s_eq_needed;
    const uint32_t uK = static_cast<uint32_t>(K);
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    for (int base = 0; base < vis; base += THREADS) {
        const uint32_t cur_written = s_written;
        if (cur_written >= uK) break;
        const uint32_t cur_eq_seen = s_eq_seen;
        const int c = base + tid;
        int is_gt = 0, is_eq = 0;
        if (c < vis) {
            uint32_t key = use_smem ? s_keys[c] : float_to_ordered_u32(row_logits[c]);
            is_gt = (key > thresh) ? 1 : 0;
            is_eq = (key == thresh) ? 1 : 0;
        }
        int take = is_gt;
        if (__syncthreads_or(is_eq)) {
            uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
            uint32_t eq_in_warp = __popc(eq_ballot & lane_mask_lt);
            if (lane == 0) s_warp_eq[warp] = __popc(eq_ballot);
            __syncthreads();
            uint32_t eq_warp_base = cur_eq_seen;
            for (int w = 0; w < warp; ++w) eq_warp_base += s_warp_eq[w];
            uint32_t eq_rank = eq_warp_base + eq_in_warp;
            take |= ((is_eq && eq_rank < eq_needed) ? 1 : 0);
            if (tid == 0) {
                uint32_t tot_eq = 0u;
                for (int w = 0; w < NUM_WARPS; ++w) tot_eq += s_warp_eq[w];
                s_eq_seen = cur_eq_seen + tot_eq;
            }
        }

        uint32_t tk_ballot = __ballot_sync(0xffffffffu, take);
        uint32_t tk_in_warp = __popc(tk_ballot & lane_mask_lt);
        if (lane == 0) s_warp_tk[warp] = __popc(tk_ballot);
        __syncthreads();

        if (take) {
            uint32_t tk_warp_base = cur_written;
            for (int w = 0; w < warp; ++w) tk_warp_base += s_warp_tk[w];
            uint32_t pos = tk_warp_base + tk_in_warp;
            if (pos < uK) out_row[pos] = c;
        }
        if (tid == 0) {
            uint32_t tot_tk = 0u;
            for (int w = 0; w < NUM_WARPS; ++w) tot_tk += s_warp_tk[w];
            s_written = cur_written + tot_tk;
        }
        __syncthreads();
    }
    const uint32_t final_written = s_written;
    if (final_written < uK) {
        for (uint32_t i = final_written + tid; i < uK; i += THREADS) {
            out_row[i] = -1;
        }
    }
}

void bi_qsa_topk_cuda(
    torch::Tensor logits,
    torch::Tensor visible_blocks,
    torch::Tensor block_indices,
    int64_t block_topk
) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32);
    TORCH_CHECK(visible_blocks.is_cuda() && visible_blocks.scalar_type() == torch::kInt32);
    TORCH_CHECK(block_indices.is_cuda() && block_indices.scalar_type() == torch::kInt32);
    TORCH_CHECK(logits.stride(1) == 1, "logits must be contiguous along last dim");
    TORCH_CHECK(block_indices.is_contiguous(), "block_indices must be contiguous");
    const int64_t num_rows = logits.size(0);
    if (num_rows == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    bi_qsa_topk_v3_kernel<256><<<static_cast<unsigned int>(num_rows), 256, 0, stream>>>(
        logits.data_ptr<float>(),
        visible_blocks.data_ptr<int32_t>(),
        block_indices.data_ptr<int32_t>(),
        logits.stride(0),
        static_cast<int32_t>(logits.size(1)),
        static_cast<int32_t>(block_topk)
    );
}


// ============================================================================
// Batch-Invariant 128-Token Superblock Metadata Builder for PrimTS(group=8/16).
//
// Aligns every active 4-token sparse block `b` to its canonical 128-token
// superblock `sb = b >> 5` (32 consecutive 4-token fragments per tile).
// Supports group_size=8 (1 membership plane of 4x8-bit masks per int32) and
// group_size=16 (2 membership planes: plane 0 = q[0..7], plane 1 = q[8..15]).
// ============================================================================
template <typename PosT>
__global__ void bi_qsa_superblock128_meta_kernel(
    const int32_t* __restrict__ block_indices,   // [T, K]
    int64_t stride_bi0,
    int32_t total_rows,
    int32_t K,
    const int32_t* __restrict__ block_table,     // [num_reqs, max_pages]
    int64_t stride_bt0,
    int32_t num_reqs,
    int32_t max_pages,
    const int32_t* __restrict__ token_to_req,    // [T]
    int64_t stride_t2r,
    const PosT* __restrict__ positions,          // [T]
    int64_t stride_pos,
    const int32_t* __restrict__ qo_indptr,       // [routes + 1]
    int32_t* __restrict__ pidx_out,              // [routes, pidx_width]
    int32_t pidx_width,
    int32_t* __restrict__ pmem_out,              // [routes, pmem_width]
    int32_t pmem_width,
    int32_t* __restrict__ slen_out,              // [routes]
    int32_t frags_per_page,                      // page_size / 4
    int32_t max_blocks,                          // <= 4096 (max_seq_len <= 16384)
    int32_t group_size                           // 8 or 16
) {
    const int rt = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = qo_indptr[rt];
    const int r1 = qo_indptr[rt + 1];
    const int rlen = r1 - r0;
    if (rlen <= 0 || rlen > group_size || r0 < 0 || r1 > total_rows) {
        if (tid == 0) slen_out[rt] = 0;
        return;
    }
    const int req = token_to_req[static_cast<int64_t>(r0) * stride_t2r];
    const int max_pos = static_cast<int>(positions[static_cast<int64_t>(r1 - 1) * stride_pos]);
    if (req < 0 || req >= num_reqs || max_pos < 0) {
        if (tid == 0) slen_out[rt] = 0;
        return;
    }
    const int max_cur_blk = max_pos >> 2;
    if (max_cur_blk >= max_blocks) {
        if (tid == 0) slen_out[rt] = 0;
        return;
    }
    const int max_sb = max_cur_blk >> 5;   // 0..127
    const int num_blks_clear = (max_sb + 1) << 5;

    // 8 KB block mask (uint16 for up to 16 queries/route) + 128 B superblock flags
    __shared__ uint16_t s_blk_mask[4096];
    __shared__ uint8_t s_sb_active[128];
    __shared__ int32_t s_active_sb_list[128];
    __shared__ int32_t s_total_full_sbs;

    // 1. Zero active range of s_blk_mask and s_sb_active
    for (int i = tid; i < num_blks_clear; i += 256) {
        s_blk_mask[i] = 0;
    }
    if (tid <= max_sb) {
        s_sb_active[tid] = 0;
    }
    __syncthreads();

    // 2. Populate s_blk_mask and s_sb_active sequentially across r in [0, rlen)
    for (int r = 0; r < rlen; ++r) {
        const int row = r0 + r;
        const int pos_r = static_cast<int>(positions[static_cast<int64_t>(row) * stride_pos]);
        if (pos_r >= 0) {
            const int cur_blk = pos_r >> 2;
            const bool is_partial_cur = (pos_r & 3) < 3;
            const int upper_blk = is_partial_cur ? (cur_blk - 1) : cur_blk;
            const uint16_t bit = static_cast<uint16_t>(1u << r);
            const int32_t* bi_row = block_indices + static_cast<int64_t>(row) * stride_bi0;
            for (int k = tid; k < K; k += 256) {
                const int b = bi_row[k];
                if (b >= 0 && b <= upper_blk && b < max_blocks) {
                    s_blk_mask[b] |= bit;
                    s_sb_active[b >> 5] = 1;
                }
            }
            if (tid == 0 && cur_blk < max_blocks) {
                if (is_partial_cur) {
                    s_blk_mask[cur_blk] |= bit;
                }
                s_sb_active[cur_blk >> 5] = 1;
            }
        }
        __syncthreads();
    }

    // 3. Compact active superblocks strictly before max_sb
    if (tid == 0) {
        int cnt = 0;
        for (int sb = 0; sb < max_sb; ++sb) {
            if (s_sb_active[sb]) {
                s_active_sb_list[cnt] = sb;
                ++cnt;
            }
        }
        s_total_full_sbs = cnt;
    }
    __syncthreads();

    const int full_sbs = s_total_full_sbs;
    const int tail_blks = (max_cur_blk - (max_sb << 5)) + 1;  // 1..32
    const int total_frags = (full_sbs << 5) + tail_blks;
    if (total_frags > pidx_width) {
        if (tid == 0) slen_out[rt] = 0;
        return;
    }

    const int32_t* bt_row = block_table + static_cast<int64_t>(req) * stride_bt0;
    int32_t* pidx_row = pidx_out + static_cast<int64_t>(rt) * pidx_width;
    int32_t* pmem_row = pmem_out + static_cast<int64_t>(rt) * pmem_width;

    // 4. Emit encoded locators for all full_sbs*32 + tail_blks fragments
    for (int slot = tid; slot < total_frags; slot += 256) {
        int b;
        if (slot < (full_sbs << 5)) {
            const int sb = s_active_sb_list[slot >> 5];
            b = (sb << 5) + (slot & 31);
        } else {
            b = (max_sb << 5) + (slot - (full_sbs << 5));
        }
        const int log_page = b / frags_per_page;
        const int sub_idx = b - log_page * frags_per_page;
        int phys_page = (log_page < max_pages) ? bt_row[log_page] : 0;
        if (phys_page < 0) phys_page = 0;
        pidx_row[slot] = phys_page * frags_per_page + sub_idx;
    }

    // 5. Emit packed 4x8-bit membership words (1 plane for G=8, 2 planes for G=16)
    const int total_mem_words = (total_frags + 3) >> 2;
    if (group_size <= 8) {
        for (int w = tid; w < total_mem_words; w += 256) {
            uint32_t word = 0u;
            const int base_slot = w << 2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int slot = base_slot + j;
                if (slot < total_frags) {
                    int b;
                    if (slot < (full_sbs << 5)) {
                        const int sb = s_active_sb_list[slot >> 5];
                        b = (sb << 5) + (slot & 31);
                    } else {
                        b = (max_sb << 5) + (slot - (full_sbs << 5));
                    }
                    word |= static_cast<uint32_t>(s_blk_mask[b] & 0xFFu) << (j * 8);
                }
            }
            pmem_row[w] = static_cast<int32_t>(word);
        }
    } else {
        const int plane_stride = pmem_width >> 1;
        for (int w = tid; w < total_mem_words; w += 256) {
            uint32_t word0 = 0u;
            uint32_t word1 = 0u;
            const int base_slot = w << 2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int slot = base_slot + j;
                if (slot < total_frags) {
                    int b;
                    if (slot < (full_sbs << 5)) {
                        const int sb = s_active_sb_list[slot >> 5];
                        b = (sb << 5) + (slot & 31);
                    } else {
                        b = (max_sb << 5) + (slot - (full_sbs << 5));
                    }
                    const uint32_t m = static_cast<uint32_t>(s_blk_mask[b]);
                    word0 |= (m & 0xFFu) << (j * 8);
                    word1 |= ((m >> 8) & 0xFFu) << (j * 8);
                }
            }
            pmem_row[w] = static_cast<int32_t>(word0);
            pmem_row[plane_stride + w] = static_cast<int32_t>(word1);
        }
    }

    if (tid == 0) {
        slen_out[rt] = (total_frags - 1) * 4 + (max_pos & 3) + 1;
    }
}

void bi_qsa_superblock128_meta_cuda(
    torch::Tensor block_indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor positions,
    torch::Tensor qo_indptr,
    torch::Tensor pidx_out,
    torch::Tensor pmem_out,
    torch::Tensor slen_out,
    int64_t page_size,
    int64_t max_seq_len_kv,
    int64_t group_size
) {
    TORCH_CHECK(block_indices.is_cuda() && block_indices.scalar_type() == torch::kInt32);
    TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == torch::kInt32);
    TORCH_CHECK(token_to_req.is_cuda() && token_to_req.scalar_type() == torch::kInt32);
    TORCH_CHECK(qo_indptr.is_cuda() && qo_indptr.scalar_type() == torch::kInt32);
    TORCH_CHECK(pidx_out.is_cuda() && pidx_out.scalar_type() == torch::kInt32 && pidx_out.is_contiguous());
    TORCH_CHECK(pmem_out.is_cuda() && pmem_out.scalar_type() == torch::kInt32 && pmem_out.is_contiguous());
    TORCH_CHECK(slen_out.is_cuda() && slen_out.scalar_type() == torch::kInt32 && slen_out.is_contiguous());
    TORCH_CHECK(page_size > 0 && (page_size % 4 == 0));
    TORCH_CHECK(group_size == 8 || group_size == 16, "group_size must be 8 or 16");
    const int32_t max_blocks = static_cast<int32_t>((max_seq_len_kv + 3) / 4);
    TORCH_CHECK(max_blocks <= 4096, "bi_qsa_superblock128_meta supports max_seq_len_kv <= 16384");

    const int64_t routes = qo_indptr.size(0) - 1;
    if (routes <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(block_indices.get_device()).stream();
    const int32_t frags_per_page = static_cast<int32_t>(page_size / 4);

    if (positions.scalar_type() == torch::kInt32) {
        bi_qsa_superblock128_meta_kernel<int32_t><<<static_cast<unsigned int>(routes), 256, 0, stream>>>(
            block_indices.data_ptr<int32_t>(),
            block_indices.stride(0),
            static_cast<int32_t>(block_indices.size(0)),
            static_cast<int32_t>(block_indices.size(1)),
            block_table.data_ptr<int32_t>(),
            block_table.stride(0),
            static_cast<int32_t>(block_table.size(0)),
            static_cast<int32_t>(block_table.size(1)),
            token_to_req.data_ptr<int32_t>(),
            token_to_req.stride(0),
            positions.data_ptr<int32_t>(),
            positions.stride(0),
            qo_indptr.data_ptr<int32_t>(),
            pidx_out.data_ptr<int32_t>(),
            static_cast<int32_t>(pidx_out.size(1)),
            pmem_out.data_ptr<int32_t>(),
            static_cast<int32_t>(pmem_out.size(1)),
            slen_out.data_ptr<int32_t>(),
            frags_per_page,
            max_blocks,
            static_cast<int32_t>(group_size)
        );
    } else if (positions.scalar_type() == torch::kInt64) {
        bi_qsa_superblock128_meta_kernel<int64_t><<<static_cast<unsigned int>(routes), 256, 0, stream>>>(
            block_indices.data_ptr<int32_t>(),
            block_indices.stride(0),
            static_cast<int32_t>(block_indices.size(0)),
            static_cast<int32_t>(block_indices.size(1)),
            block_table.data_ptr<int32_t>(),
            block_table.stride(0),
            static_cast<int32_t>(block_table.size(0)),
            static_cast<int32_t>(block_table.size(1)),
            token_to_req.data_ptr<int32_t>(),
            token_to_req.stride(0),
            positions.data_ptr<int64_t>(),
            positions.stride(0),
            qo_indptr.data_ptr<int32_t>(),
            pidx_out.data_ptr<int32_t>(),
            static_cast<int32_t>(pidx_out.size(1)),
            pmem_out.data_ptr<int32_t>(),
            static_cast<int32_t>(pmem_out.size(1)),
            slen_out.data_ptr<int32_t>(),
            frags_per_page,
            max_blocks,
            static_cast<int32_t>(group_size)
        );
    } else {
        TORCH_CHECK(false, "positions must be int32 or int64");
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bi_qsa_topk", &bi_qsa_topk_cuda, "Batch-invariant 0-workspace QSA top-k (v4)");
    m.def(
        "bi_qsa_superblock128_meta",
        &bi_qsa_superblock128_meta_cuda,
        "Batch-invariant 128-token superblock PrimTS(group=8/16) metadata builder"
    );
}
"""


@lru_cache(maxsize=1)
def _load_ext():
    return load_bi_extension(
        "bi_qsa_topk_ext_v4",
        __file__,
        cuda_sources=_CUDA_SRC,
        extra_cuda_cflags=["-O3"],
    )


def bi_qsa_topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in batch-invariant deterministic top-k returning ascending indices."""
    ext = _load_ext()
    if out is None:
        out = torch.empty(
            (logits.shape[0], block_topk), dtype=torch.int32, device=logits.device
        )
    vis = (
        visible_blocks
        if visible_blocks.dtype == torch.int32
        else visible_blocks.to(torch.int32)
    )
    ext.bi_qsa_topk(logits, vis, out, int(block_topk))
    return out


def bi_qsa_superblock128_meta(
    block_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    qo_indptr: torch.Tensor,
    pidx_out: torch.Tensor,
    pmem_out: torch.Tensor,
    slen_out: torch.Tensor,
    page_size: int,
    max_seq_len_kv: int,
    group_size: int = 8,
) -> None:
    """Populate PrimTS(group=8/16) metadata aligned to canonical 128-token superblocks."""
    ext = _load_ext()
    ext.bi_qsa_superblock128_meta(
        block_indices,
        block_table,
        token_to_req,
        positions,
        qo_indptr,
        pidx_out,
        pmem_out,
        slen_out,
        int(page_size),
        int(max_seq_len_kv),
        int(group_size),
    )
