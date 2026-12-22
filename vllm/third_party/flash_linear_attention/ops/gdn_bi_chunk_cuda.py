"""Wave-2.6 Chunk-Aligned C=64 TensorCore Batch-Invariant GDN for SM100 Blackwell (v6).

Guarantees 100% 0-bit parity across:
  vLLM decode (non-spec & MTP3 spec, full CUDA graphs)
  == vLLM prefill (full, chunked, prefix-cached)
  == mLite training forward (fi_chunk_gated_delta_rule, use_cp=False).

v6 optimizations over v5:
  1. Single-read fused `pack_lazy_gather_v7`: fuses `ssm_state[sin_slot] -> ssm_state[s0_slot]`
     directly into the `h_in_buf[bid]` gather pass (zero duplicate 2MB reads; halves `unpack`
     commit frequency to `crossed`-only steps).
  2. Single-read multi-slot broadcast in `unpack_lazy_commit_v7`: loads 2MB `ckpt_tmp[bid]`
     ONCE into registers and scatters to all crossed spec slots (up to 4x less HBM read)
     and directly pre-fills `h_in_buf[bid]` when `(!is_spec || r + 1 >= 64)` to skip the
     next step's 2MB gather completely.
  3. Eliminates useless `q_pack[0..r-1]` zero writes (-33% pack HBM write BW every step)
     and doubles tokens/CTA (`PACK_BLOCKS = 17` instead of `34`) to halve empty CTA launch
     overhead across all 30 GDN layers.
"""

from __future__ import annotations

import os
from functools import lru_cache

from types import SimpleNamespace

import torch

from vllm.model_executor.determinism._bi_ext_loader import load_bi_extension

_EXT_NAME = "gdn_bi_chunk_ext_v9"
CHUNK_SIZE = 64
BUF_SLOTS = 68  # 64 chunk tokens + up to 4 MTP3 lookahead tokens

_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

void launch_bi_gdn_plan_decode_v7(
    int N, int max_n, int pool_size, int stride_s, int is_spec,
    const int32_t* req_idx,
    const int32_t* start_pos,
    const int32_t* q_start_loc,
    const int32_t* state_indices,
    int32_t* rid_to_buf,
    int32_t* buf_owner_rid,
    int32_t* buf_chunk_id,
    int32_t* buf_h_in_chunk,
    int32_t* free_cursor,
    int32_t* out_bid,
    int64_t* out_bid_i64,
    int32_t* out_r,
    int32_t* out_qlen,
    int32_t* out_shift,
    int32_t* out_gather_flags,
    int32_t* out_may_commit,
    int64_t* out_pack_cu,
    int64_t* out_ckpt_cu,
    int64_t* out_ckpt_slot,
    cudaStream_t stream
);

void launch_bi_gdn_pack_lazy_gather_v7(
    int N, int HK, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    const int32_t* plan_bid,
    const int32_t* plan_r,
    const int32_t* plan_qlen,
    const int32_t* plan_shift,
    const int32_t* plan_gather_flags,
    const int32_t* q_start_loc,
    const int64_t* pack_cu,
    const int32_t* state_indices,
    const int32_t* num_accepted,
    const void* q_new, const void* k_new, const void* v_new,
    const float* g_new, const float* b_new,
    void* k_buf, void* v_buf, float* g_buf, float* b_buf,
    void* q_pack, void* k_pack, void* v_pack, float* g_pack, float* b_pack,
    float* ssm_state, int64_t state_elem_stride,
    float* h_in_buf,
    void* kv_tail, int64_t kv_tail_stride,
    float* gb_tail, int64_t gb_tail_stride,
    cudaStream_t stream
);

void launch_bi_gdn_unpack_lazy_commit_v7(
    int N, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    int max_qlen,
    const int32_t* plan_bid,
    const int32_t* plan_r,
    const int32_t* plan_qlen,
    const int32_t* plan_may_commit,
    const int32_t* q_start_loc,
    const int64_t* pack_cu,
    const int32_t* state_indices,
    const void* out_pack,
    void* out_dst,
    const float* ckpt_tmp,
    float* ssm_state,
    int64_t state_elem_stride,
    float* h_in_buf,
    cudaStream_t stream
);

void bi_gdn_plan_decode_v7(
    torch::Tensor req_idx,
    torch::Tensor start_pos,
    torch::Tensor q_start_loc,
    torch::Tensor state_indices,
    torch::Tensor rid_to_buf,
    torch::Tensor buf_owner_rid,
    torch::Tensor buf_chunk_id,
    torch::Tensor buf_h_in_chunk,
    torch::Tensor free_cursor,
    torch::Tensor out_bid,
    torch::Tensor out_bid_i64,
    torch::Tensor out_r,
    torch::Tensor out_qlen,
    torch::Tensor out_shift,
    torch::Tensor out_gather_flags,
    torch::Tensor out_may_commit,
    torch::Tensor out_pack_cu,
    torch::Tensor out_ckpt_cu,
    torch::Tensor out_ckpt_slot,
    bool is_spec
) {
    int N = (int)req_idx.size(0);
    int max_n = (int)rid_to_buf.size(0);
    int pool_size = (int)buf_chunk_id.size(0);
    int stride_s = (int)state_indices.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream(req_idx.get_device()).stream();
    launch_bi_gdn_plan_decode_v7(
        N, max_n, pool_size, stride_s, is_spec ? 1 : 0,
        req_idx.data_ptr<int32_t>(),
        start_pos.data_ptr<int32_t>(),
        q_start_loc.data_ptr<int32_t>(),
        state_indices.data_ptr<int32_t>(),
        rid_to_buf.data_ptr<int32_t>(),
        buf_owner_rid.data_ptr<int32_t>(),
        buf_chunk_id.data_ptr<int32_t>(),
        buf_h_in_chunk.data_ptr<int32_t>(),
        free_cursor.data_ptr<int32_t>(),
        out_bid.data_ptr<int32_t>(),
        out_bid_i64.data_ptr<int64_t>(),
        out_r.data_ptr<int32_t>(),
        out_qlen.data_ptr<int32_t>(),
        out_shift.data_ptr<int32_t>(),
        out_gather_flags.data_ptr<int32_t>(),
        out_may_commit.data_ptr<int32_t>(),
        out_pack_cu.data_ptr<int64_t>(),
        out_ckpt_cu.data_ptr<int64_t>(),
        out_ckpt_slot.data_ptr<int64_t>(),
        stream
    );
}

void bi_gdn_pack_lazy_gather_v7(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_shift,
    torch::Tensor plan_gather_flags,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    c10::optional<torch::Tensor> num_accepted_opt,
    torch::Tensor q_new,
    torch::Tensor k_new,
    torch::Tensor v_new,
    torch::Tensor g_new,
    torch::Tensor b_new,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor g_buf,
    torch::Tensor b_buf,
    torch::Tensor q_pack,
    torch::Tensor k_pack,
    torch::Tensor v_pack,
    torch::Tensor g_pack,
    torch::Tensor b_pack,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    c10::optional<torch::Tensor> kv_tail_opt,
    c10::optional<torch::Tensor> gb_tail_opt,
    bool is_spec
) {
    int N = (int)plan_bid.size(0);
    int HK = (int)k_new.size(1);
    int HV = (int)v_new.size(1);
    int D = (int)v_new.size(2);
    int num_spec_slots = (state_indices.dim() == 2) ? (int)state_indices.size(1) : 1;
    int stride_s = (int)state_indices.stride(0);
    int64_t state_elem_stride = ssm_state.stride(0);
    const int32_t* num_acc_ptr = (num_accepted_opt.has_value() && num_accepted_opt->defined())
        ? num_accepted_opt->data_ptr<int32_t>() : nullptr;
    void* kv_tail_ptr = (kv_tail_opt.has_value() && kv_tail_opt->defined())
        ? kv_tail_opt->data_ptr() : nullptr;
    int64_t kv_tail_stride = (kv_tail_ptr != nullptr) ? kv_tail_opt->stride(0) : 0;
    float* gb_tail_ptr = (gb_tail_opt.has_value() && gb_tail_opt->defined())
        ? gb_tail_opt->data_ptr<float>() : nullptr;
    int64_t gb_tail_stride = (gb_tail_ptr != nullptr) ? gb_tail_opt->stride(0) : 0;
    auto stream = at::cuda::getCurrentCUDAStream(q_new.get_device()).stream();
    launch_bi_gdn_pack_lazy_gather_v7(
        N, HK, HV, D, num_spec_slots, stride_s, is_spec ? 1 : 0,
        plan_bid.data_ptr<int32_t>(),
        plan_r.data_ptr<int32_t>(),
        plan_qlen.data_ptr<int32_t>(),
        plan_shift.data_ptr<int32_t>(),
        plan_gather_flags.data_ptr<int32_t>(),
        q_start_loc.data_ptr<int32_t>(),
        pack_cu.data_ptr<int64_t>(),
        state_indices.data_ptr<int32_t>(),
        num_acc_ptr,
        q_new.data_ptr(), k_new.data_ptr(), v_new.data_ptr(),
        g_new.data_ptr<float>(), b_new.data_ptr<float>(),
        k_buf.data_ptr(), v_buf.data_ptr(), g_buf.data_ptr<float>(), b_buf.data_ptr<float>(),
        q_pack.data_ptr(), k_pack.data_ptr(), v_pack.data_ptr(),
        g_pack.data_ptr<float>(), b_pack.data_ptr<float>(),
        ssm_state.data_ptr<float>(), state_elem_stride,
        h_in_buf.data_ptr<float>(),
        kv_tail_ptr,
        kv_tail_stride,
        gb_tail_ptr,
        gb_tail_stride,
        stream
    );
}

void bi_gdn_unpack_lazy_commit_v7(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_may_commit,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    torch::Tensor out_pack,
    torch::Tensor out_dst,
    torch::Tensor ckpt_tmp,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    bool is_spec,
    int max_qlen,
    bool gate_sigmoid
) {
    int N = (int)plan_bid.size(0);
    int HV = (int)out_dst.size(1);
    int D = (int)out_dst.size(2);
    int num_spec_slots = (state_indices.dim() == 2) ? (int)state_indices.size(1) : 1;
    int stride_s = (int)state_indices.stride(0);
    int64_t state_elem_stride = ssm_state.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream(out_dst.get_device()).stream();
    launch_bi_gdn_unpack_lazy_commit_v7(
        N, HV, D, num_spec_slots, stride_s, is_spec ? 1 : 0, max_qlen,
        plan_bid.data_ptr<int32_t>(),
        plan_r.data_ptr<int32_t>(),
        plan_qlen.data_ptr<int32_t>(),
        plan_may_commit.data_ptr<int32_t>(),
        q_start_loc.data_ptr<int32_t>(),
        pack_cu.data_ptr<int64_t>(),
        state_indices.data_ptr<int32_t>(),
        out_pack.data_ptr(),
        out_dst.data_ptr(),
        ckpt_tmp.data_ptr<float>(),
        ssm_state.data_ptr<float>(),
        state_elem_stride,
        h_in_buf.data_ptr<float>(),
        stream
    );
}


void bi_gdn_pack_fused_v8(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_shift,
    torch::Tensor plan_gather_flags,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    c10::optional<torch::Tensor> num_accepted,
    torch::Tensor conv_out,
    torch::Tensor a_in,
    torch::Tensor b_in,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    double beta_scale,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor g_buf,
    torch::Tensor b_buf,
    torch::Tensor q_pack,
    torch::Tensor k_pack,
    torch::Tensor v_pack,
    torch::Tensor g_pack,
    torch::Tensor b_pack,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    c10::optional<torch::Tensor> kv_tail,
    c10::optional<torch::Tensor> gb_tail,
    bool is_spec
);

void bi_gdn_unpack_lazy_commit_v8(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_may_commit,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    torch::Tensor out_pack,
    torch::Tensor out_dst,
    torch::Tensor ckpt_tmp,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    bool is_spec,
    int max_qlen
);

void bi_gdn_unpack_norm_v9(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_may_commit,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    torch::Tensor out_pack,
    torch::Tensor z_gate,
    torch::Tensor norm_weight,
    double norm_eps,
    torch::Tensor out_dst,
    torch::Tensor ckpt_tmp,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    bool is_spec,
    int max_qlen,
    bool gate_sigmoid
);

void bi_gdn_prefill_conv_prep_v11(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor conv_states,
    torch::Tensor query_start_loc,
    torch::Tensor cache_indices,
    torch::Tensor has_initial_state,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    torch::Tensor g_out,
    torch::Tensor beta_out,
    int64_t num_k_heads,
    int64_t max_seqlen,
    bool output_g_exp,
    double beta_scale,
    int64_t null_block_id
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bi_gdn_plan_decode_v7", &bi_gdn_plan_decode_v7);
    m.def("bi_gdn_pack_lazy_gather_v7", &bi_gdn_pack_lazy_gather_v7);
    m.def("bi_gdn_unpack_lazy_commit_v7", &bi_gdn_unpack_lazy_commit_v7);
    m.def("bi_gdn_pack_fused_v8", &bi_gdn_pack_fused_v8);
    m.def("bi_gdn_unpack_lazy_commit_v8", &bi_gdn_unpack_lazy_commit_v8);
    m.def("bi_gdn_unpack_norm_v9", &bi_gdn_unpack_norm_v9);
    m.def("bi_gdn_prefill_conv_prep_v11", &bi_gdn_prefill_conv_prep_v11);
}
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

static constexpr int CHUNK_SZ = 64;
static constexpr int BUF_SLOTS_C = 68;
static constexpr int PLAN_TILE = 128;
static constexpr int COMMIT_BLOCKS = 8;
static constexpr int GATHER_BLOCKS = 8;
static constexpr int PACK_TOKS_PER_BLK = 4;
static constexpr int PACK_BLOCKS = (BUF_SLOTS_C + PACK_TOKS_PER_BLK - 1) / PACK_TOKS_PER_BLK;

__device__ __forceinline__ int32_t alloc_or_get_buf_v7(
    int32_t rid, int pool_size,
    int32_t* rid_to_buf, int32_t* buf_owner_rid, int32_t* buf_chunk_id,
    int32_t* buf_h_in_chunk, int32_t* free_cursor, bool& is_new
) {
    int32_t bid = rid_to_buf[rid];
    if (bid >= 0 && bid < pool_size && buf_owner_rid[bid] == rid) {
        is_new = false;
        return bid;
    }
    is_new = true;
    int32_t cur = free_cursor[0];
    bid = cur % pool_size;
    free_cursor[0] = cur + 1;
    int32_t old_owner = buf_owner_rid[bid];
    if (old_owner >= 0) {
        rid_to_buf[old_owner] = -1;
    }
    rid_to_buf[rid] = bid;
    buf_owner_rid[bid] = rid;
    buf_chunk_id[bid] = -1;
    buf_h_in_chunk[bid] = -1;
    return bid;
}

__global__ void bi_gdn_plan_decode_v7_kernel(
    int N, int max_n, int pool_size, int stride_s, int is_spec,
    const int32_t* __restrict__ req_idx,
    const int32_t* __restrict__ start_pos,
    const int32_t* __restrict__ q_start_loc,
    const int32_t* __restrict__ state_indices,
    int32_t* __restrict__ rid_to_buf,
    int32_t* __restrict__ buf_owner_rid,
    int32_t* __restrict__ buf_chunk_id,
    int32_t* __restrict__ buf_h_in_chunk,
    int32_t* __restrict__ free_cursor,
    int32_t* __restrict__ out_bid,
    int64_t* __restrict__ out_bid_i64,
    int32_t* __restrict__ out_r,
    int32_t* __restrict__ out_qlen,
    int32_t* __restrict__ out_shift,
    int32_t* __restrict__ out_gather_flags,
    int32_t* __restrict__ out_may_commit,
    int64_t* __restrict__ out_pack_cu,
    int64_t* __restrict__ out_ckpt_cu,
    int64_t* __restrict__ out_ckpt_slot
) {
    __shared__ int32_t s_rid[PLAN_TILE];
    __shared__ int32_t s_qlen[PLAN_TILE];
    __shared__ int32_t s_sp[PLAN_TILE];
    __shared__ int32_t s_s0[PLAN_TILE];

    __shared__ int32_t o_bid[PLAN_TILE];
    __shared__ int32_t o_r[PLAN_TILE];
    __shared__ int32_t o_qlen[PLAN_TILE];
    __shared__ int32_t o_shift[PLAN_TILE];
    __shared__ int32_t o_gflags[PLAN_TILE];
    __shared__ int32_t o_commit[PLAN_TILE];
    __shared__ int64_t o_pcu[PLAN_TILE];
    __shared__ int64_t o_ccu[PLAN_TILE];

    int tid = threadIdx.x;
    if (tid == 0) {
        out_pack_cu[0] = 0;
        out_ckpt_cu[0] = 0;
    }
    int64_t pack_acc = 0;
    int64_t ckpt_acc = 0;
    int32_t active_cnt = 0;

    for (int base = 0; base < N; base += PLAN_TILE) {
        int count = (N - base < PLAN_TILE) ? (N - base) : PLAN_TILE;
        if (tid < count) {
            int i = base + tid;
            int32_t rid = req_idx[i];
            int32_t qlen = q_start_loc[i + 1] - q_start_loc[i];
            int32_t s0_val = (rid >= 0) ? state_indices[i * stride_s] : -1;
            int32_t sp = start_pos[i];
            if (sp < 0) sp = 0;
            s_rid[tid] = rid;
            s_qlen[tid] = qlen;
            s_sp[tid] = sp;
            s_s0[tid] = s0_val;
        }
        __syncthreads();

        if (tid == 0) {
            for (int t = 0; t < count; ++t) {
                int32_t rid = s_rid[t];
                int32_t qlen = s_qlen[t];
                int32_t s0_val = s_s0[t];
                bool active = (rid >= 0 && rid < max_n && qlen > 0 && s0_val >= 0 && active_cnt < pool_size);
                if (!active) {
                    o_bid[t] = -1;
                    o_r[t] = 0;
                    o_qlen[t] = 0;
                    o_shift[t] = 0;
                    o_gflags[t] = 0;
                    o_commit[t] = 0;
                    o_pcu[t] = pack_acc;
                    o_ccu[t] = ckpt_acc;
                    continue;
                }
                active_cnt += 1;
                bool is_new = false;
                int32_t bid = alloc_or_get_buf_v7(
                    rid, pool_size, rid_to_buf, buf_owner_rid, buf_chunk_id,
                    buf_h_in_chunk, free_cursor, is_new
                );
                int32_t sp = s_sp[t];
                int32_t cur_c = sp / CHUNK_SZ;
                int32_t r = sp % CHUNK_SZ;
                int32_t prev_c = buf_chunk_id[bid];
                int32_t prev_hc = buf_h_in_chunk[bid];

                int32_t shift = (r > 0 && cur_c == prev_c + 1) ? r : 0;
                int32_t plen = r + qlen;
                bool crossed = (plen >= CHUNK_SZ);
                bool s0_gets_ckpt = crossed && ((!is_spec) || (r + 1 >= CHUNK_SZ));

                // bit 0: need to gather ssm_state[sin_slot] -> h_in_buf[bid]
                // bit 1: need to align ssm_state[sin_slot] -> ssm_state[s0_slot] (if sin != s0)
                // bit 2: need to restore open-chunk tail [0..r-1] from kv_tail/gb_tail[s0_slot]
                int32_t need_h = (is_new || cur_c != prev_hc || (r == 0 && prev_hc != cur_c)) ? 1 : 0;
                int32_t need_s0 = (is_spec && (r == 0 || shift > 0) && !s0_gets_ckpt) ? 2 : 0;
                int32_t need_tail = (r > 0 && (is_new || (cur_c != prev_c && shift == 0))) ? 4 : 0;

                buf_chunk_id[bid] = cur_c;
                // If unpack will pre-populate h_in_buf[bid] with H_{cur_c+1}, mark next chunk ready!
                buf_h_in_chunk[bid] = s0_gets_ckpt ? (cur_c + 1) : cur_c;

                pack_acc += plen;
                if (crossed) {
                    out_ckpt_slot[ckpt_acc] = (int64_t)bid;
                    ckpt_acc += 1;
                }

                o_bid[t] = bid;
                o_r[t] = r;
                o_qlen[t] = qlen;
                o_shift[t] = shift;
                o_gflags[t] = need_h | need_s0 | need_tail;
                o_commit[t] = crossed ? 1 : 0;
                o_pcu[t] = pack_acc;
                o_ccu[t] = ckpt_acc;
            }
        }
        __syncthreads();

        if (tid < count) {
            int i = base + tid;
            int32_t b = o_bid[tid];
            out_bid[i] = b;
            out_bid_i64[i] = (b >= 0) ? (int64_t)b : 0;
            out_r[i] = o_r[tid];
            out_qlen[i] = o_qlen[tid];
            out_shift[i] = o_shift[tid];
            out_gather_flags[i] = o_gflags[tid];
            out_may_commit[i] = o_commit[tid];
            out_pack_cu[i + 1] = o_pcu[tid];
            out_ckpt_cu[i + 1] = o_ccu[tid];
        }
        __syncthreads();
    }

    int64_t final_ckpt = out_ckpt_cu[N];
    for (int64_t k = final_ckpt + tid; k < (int64_t)N; k += blockDim.x) {
        out_ckpt_slot[k] = -1;
    }
}

__global__ void bi_gdn_pack_lazy_gather_v7_kernel(
    int N, int HK, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    const int32_t* __restrict__ plan_bid,
    const int32_t* __restrict__ plan_r,
    const int32_t* __restrict__ plan_qlen,
    const int32_t* __restrict__ plan_shift,
    const int32_t* __restrict__ plan_gather_flags,
    const int32_t* __restrict__ q_start_loc,
    const int64_t* __restrict__ pack_cu,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ num_accepted,
    const __nv_bfloat16* __restrict__ q_new,
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    const float* __restrict__ g_new,
    const float* __restrict__ b_new,
    __nv_bfloat16* __restrict__ k_buf,
    __nv_bfloat16* __restrict__ v_buf,
    float* __restrict__ g_buf,
    float* __restrict__ b_buf,
    __nv_bfloat16* __restrict__ q_pack,
    __nv_bfloat16* __restrict__ k_pack,
    __nv_bfloat16* __restrict__ v_pack,
    float* __restrict__ g_pack,
    float* __restrict__ b_pack,
    float* __restrict__ ssm_state,
    int64_t state_elem_stride,
    float* __restrict__ h_in_buf,
    __nv_bfloat16* __restrict__ kv_tail,
    int64_t kv_tail_stride,
    float* __restrict__ gb_tail,
    int64_t gb_tail_stride
) {
    int bx = blockIdx.x;
    int i = blockIdx.y;

    if (bx >= PACK_BLOCKS) {
        // Fused lazy state gather + s0 alignment (single HBM read of ssm_state[sin_slot]!)
        int32_t flags = plan_gather_flags[i];
        if (flags == 0) return;
        int32_t bid = plan_bid[i];
        if (bid < 0) return;
        int32_t r = plan_r[i];
        int32_t shift = plan_shift[i];
        int32_t s0_slot = state_indices[i * stride_s];
        if (s0_slot < 0) return;
        int32_t sin_slot = s0_slot;
        if (is_spec && (r == 0 || shift > 0)) {
            int32_t acc = (num_accepted != nullptr) ? num_accepted[i] : 1;
            if (acc < 1) acc = 1;
            if (acc > num_spec_slots) acc = num_spec_slots;
            int32_t sv = state_indices[i * stride_s + (acc - 1)];
            if (sv >= 0) sin_slot = sv;
        }
        bool do_h = (flags & 1) != 0;
        bool do_s0 = ((flags & 2) != 0) && (sin_slot != s0_slot);
        if (!do_h && !do_s0) return;

        int64_t head_elems = (int64_t)D * D;
        int64_t head_vec4 = head_elems / 4;
        int64_t dst_stride = (int64_t)HV * head_elems;
        int h_base = bx - PACK_BLOCKS;
        for (int h = h_base; h < HV; h += GATHER_BLOCKS) {
            int64_t head_off = (int64_t)h * head_elems;
            const float4* src = reinterpret_cast<const float4*>(
                ssm_state + (int64_t)sin_slot * state_elem_stride + head_off
            );
            float4* dst_h = do_h
                ? reinterpret_cast<float4*>(h_in_buf + (int64_t)bid * dst_stride + head_off)
                : nullptr;
            float4* dst_s0 = do_s0
                ? reinterpret_cast<float4*>(ssm_state + (int64_t)s0_slot * state_elem_stride + head_off)
                : nullptr;
            if (do_h && do_s0) {
                for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
                    float4 v = src[k];
                    dst_h[k] = v;
                    dst_s0[k] = v;
                }
            } else if (do_h) {
                for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
                    dst_h[k] = src[k];
                }
            } else {
                for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
                    dst_s0[k] = src[k];
                }
            }
        }
        return;
    }

    int32_t qlen = plan_qlen[i];
    if (qlen <= 0) return;
    int32_t r = plan_r[i];
    int32_t plen = r + qlen;
    int t_start = bx * PACK_TOKS_PER_BLK;
    if (t_start >= plen) return;
    int t_end = t_start + PACK_TOKS_PER_BLK;
    if (t_end > plen) t_end = plen;

    int32_t bid = plan_bid[i];
    int32_t shift = plan_shift[i];
    int32_t flags = plan_gather_flags[i];
    int32_t s0_slot = state_indices[i * stride_s];
    bool has_tail_cache = (kv_tail != nullptr && gb_tail != nullptr && s0_slot >= 0);
    bool do_tail_restore = has_tail_cache && ((flags & 4) != 0);
    int k_elems = HK * D;
    int v_elems = HV * D;
    int kv_tok_elems = k_elems + v_elems;
    int k_vec = k_elems / 8;
    int v_vec = v_elems / 8;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int64_t pack_base = pack_cu[i];
    int64_t buf_base = (int64_t)bid * BUF_SLOTS_C;
    int64_t kv_slot_base = has_tail_cache ? ((int64_t)s0_slot * kv_tail_stride) : 0;
    int64_t gb_slot_base = has_tail_cache ? ((int64_t)s0_slot * gb_tail_stride) : 0;

    for (int t = t_start; t < t_end; ++t) {
        int64_t dst_tok = pack_base + t;
        int64_t buf_tok = buf_base + t;

        if (t < r) {
            bool do_shift = (!do_tail_restore) && (shift > 0 && t < shift);
            bool write_buf = do_tail_restore || do_shift;
            bool write_tail = has_tail_cache && do_shift && (t < CHUNK_SZ);
            int64_t src_buf_tok = do_shift ? (buf_base + (CHUNK_SZ + t)) : buf_tok;

            const int4* kb_src = do_tail_restore
                ? reinterpret_cast<const int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems)
                : reinterpret_cast<const int4*>(k_buf + src_buf_tok * k_elems);
            int4* kb_dst = reinterpret_cast<int4*>(k_buf + buf_tok * k_elems);
            int4* kp_dst = reinterpret_cast<int4*>(k_pack + dst_tok * k_elems);
            int4* kt_dst = write_tail
                ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems)
                : nullptr;
            for (int j = tid; j < k_vec; j += bdim) {
                int4 kv = kb_src[j];
                if (write_buf) kb_dst[j] = kv;
                if (kt_dst) kt_dst[j] = kv;
                kp_dst[j] = kv;
            }

            const int4* vb_src = do_tail_restore
                ? reinterpret_cast<const int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems + k_elems)
                : reinterpret_cast<const int4*>(v_buf + src_buf_tok * v_elems);
            int4* vb_dst = reinterpret_cast<int4*>(v_buf + buf_tok * v_elems);
            int4* vp_dst = reinterpret_cast<int4*>(v_pack + dst_tok * v_elems);
            int4* vt_dst = write_tail
                ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems + k_elems)
                : nullptr;
            for (int j = tid; j < v_vec; j += bdim) {
                int4 vv = vb_src[j];
                if (write_buf) vb_dst[j] = vv;
                if (vt_dst) vt_dst[j] = vv;
                vp_dst[j] = vv;
            }

            if (tid < HV) {
                float gv = do_tail_restore
                    ? gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + tid]
                    : g_buf[src_buf_tok * HV + tid];
                float bv = do_tail_restore
                    ? gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + HV + tid]
                    : b_buf[src_buf_tok * HV + tid];
                if (write_buf) {
                    g_buf[buf_tok * HV + tid] = gv;
                    b_buf[buf_tok * HV + tid] = bv;
                }
                if (write_tail) {
                    gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + tid] = gv;
                    gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + HV + tid] = bv;
                }
                g_pack[dst_tok * HV + tid] = gv;
                b_pack[dst_tok * HV + tid] = bv;
            }
        } else {
            bool write_tail = has_tail_cache && (t < CHUNK_SZ);
            int64_t src_tok = (int64_t)q_start_loc[i] + (t - r);
            const int4* qn_src = reinterpret_cast<const int4*>(q_new + src_tok * k_elems);
            const int4* kn_src = reinterpret_cast<const int4*>(k_new + src_tok * k_elems);
            int4* kb_dst = reinterpret_cast<int4*>(k_buf + buf_tok * k_elems);
            int4* qp_dst = reinterpret_cast<int4*>(q_pack + dst_tok * k_elems);
            int4* kp_dst = reinterpret_cast<int4*>(k_pack + dst_tok * k_elems);
            int4* kt_dst = write_tail
                ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems)
                : nullptr;
            for (int j = tid; j < k_vec; j += bdim) {
                qp_dst[j] = qn_src[j];
                int4 kv = kn_src[j];
                kb_dst[j] = kv;
                if (kt_dst) kt_dst[j] = kv;
                kp_dst[j] = kv;
            }

            const int4* vn_src = reinterpret_cast<const int4*>(v_new + src_tok * v_elems);
            int4* vb_dst = reinterpret_cast<int4*>(v_buf + buf_tok * v_elems);
            int4* vp_dst = reinterpret_cast<int4*>(v_pack + dst_tok * v_elems);
            int4* vt_dst = write_tail
                ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems + k_elems)
                : nullptr;
            for (int j = tid; j < v_vec; j += bdim) {
                int4 vv = vn_src[j];
                vb_dst[j] = vv;
                if (vt_dst) vt_dst[j] = vv;
                vp_dst[j] = vv;
            }

            if (tid < HV) {
                float gv = g_new[src_tok * HV + tid];
                float bv = b_new[src_tok * HV + tid];
                g_buf[buf_tok * HV + tid] = gv;
                b_buf[buf_tok * HV + tid] = bv;
                if (write_tail) {
                    gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + tid] = gv;
                    gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + HV + tid] = bv;
                }
                g_pack[dst_tok * HV + tid] = gv;
                b_pack[dst_tok * HV + tid] = bv;
            }
        }
    }
}

__global__ void bi_gdn_unpack_lazy_commit_v7_kernel(
    int N, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    int max_qlen,
    const int32_t* __restrict__ plan_bid,
    const int32_t* __restrict__ plan_r,
    const int32_t* __restrict__ plan_qlen,
    const int32_t* __restrict__ plan_may_commit,
    const int32_t* __restrict__ q_start_loc,
    const int64_t* __restrict__ pack_cu,
    const int32_t* __restrict__ state_indices,
    const __nv_bfloat16* __restrict__ out_pack,
    __nv_bfloat16* __restrict__ out_dst,
    const float* __restrict__ ckpt_tmp,
    float* __restrict__ ssm_state,
    int64_t state_elem_stride,
    float* __restrict__ h_in_buf
) {
    int bx = blockIdx.x;
    int i = blockIdx.y;

    if (bx < max_qlen) {
        int j = bx;
        int32_t qlen = plan_qlen[i];
        if (j >= qlen) return;
        int32_t r = plan_r[i];
        int64_t src_tok = pack_cu[i] + r + j;
        int64_t dst_tok = (int64_t)q_start_loc[i] + j;
        int v_elems = HV * D;
        int v_vec = v_elems / 8;
        const int4* src = reinterpret_cast<const int4*>(out_pack + src_tok * v_elems);
        int4* dst = reinterpret_cast<int4*>(out_dst + dst_tok * v_elems);
        for (int k = threadIdx.x; k < v_vec; k += blockDim.x) {
            dst[k] = src[k];
        }
        return;
    }

    // Only executes on crossed steps (r + qlen >= 64)!
    if (!plan_may_commit[i]) return;
    int32_t qlen = plan_qlen[i];
    if (qlen <= 0) return;

    int32_t r = plan_r[i];
    int32_t bid = plan_bid[i];
    if (bid < 0) return;

    // Collect up to 4 unique ssm_state destination slots + optional direct h_in_buf write
    int32_t dst_slots[4];
    int n_dst = 0;
    if (!is_spec) {
        int32_t s0 = state_indices[i * stride_s];
        if (s0 >= 0) dst_slots[n_dst++] = s0;
    } else {
        int lim = (qlen < num_spec_slots) ? qlen : num_spec_slots;
        if (lim > 4) lim = 4;
        for (int j = 0; j < lim; ++j) {
            if (r + j + 1 >= CHUNK_SZ) {
                int32_t sj = state_indices[i * stride_s + j];
                if (sj >= 0) {
                    bool dup = false;
                    for (int u = 0; u < n_dst; ++u) {
                        if (dst_slots[u] == sj) { dup = true; break; }
                    }
                    if (!dup) dst_slots[n_dst++] = sj;
                }
            }
        }
    }
    bool write_h_in = (!is_spec) || (r + 1 >= CHUNK_SZ);
    if (n_dst == 0 && !write_h_in) return;

    int64_t head_elems = (int64_t)D * D;
    int64_t head_vec4 = head_elems / 4;
    int64_t ckpt_stride = (int64_t)HV * head_elems;

    int h_base = bx - max_qlen;
    for (int h = h_base; h < HV; h += COMMIT_BLOCKS) {
        int64_t head_off = (int64_t)h * head_elems;
        const float4* src = reinterpret_cast<const float4*>(ckpt_tmp + (int64_t)bid * ckpt_stride + head_off);
        float4* d0 = (n_dst > 0) ? reinterpret_cast<float4*>(ssm_state + (int64_t)dst_slots[0] * state_elem_stride + head_off) : nullptr;
        float4* d1 = (n_dst > 1) ? reinterpret_cast<float4*>(ssm_state + (int64_t)dst_slots[1] * state_elem_stride + head_off) : nullptr;
        float4* d2 = (n_dst > 2) ? reinterpret_cast<float4*>(ssm_state + (int64_t)dst_slots[2] * state_elem_stride + head_off) : nullptr;
        float4* d3 = (n_dst > 3) ? reinterpret_cast<float4*>(ssm_state + (int64_t)dst_slots[3] * state_elem_stride + head_off) : nullptr;
        float4* dh = write_h_in ? reinterpret_cast<float4*>(h_in_buf + (int64_t)bid * ckpt_stride + head_off) : nullptr;

        for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
            float4 val = src[k];
            if (d0) d0[k] = val;
            if (d1) d1[k] = val;
            if (d2) d2[k] = val;
            if (d3) d3[k] = val;
            if (dh) dh[k] = val;
        }
    }
}

void launch_bi_gdn_plan_decode_v7(
    int N, int max_n, int pool_size, int stride_s, int is_spec,
    const int32_t* req_idx, const int32_t* start_pos, const int32_t* q_start_loc,
    const int32_t* state_indices,
    int32_t* rid_to_buf, int32_t* buf_owner_rid, int32_t* buf_chunk_id,
    int32_t* buf_h_in_chunk, int32_t* free_cursor,
    int32_t* out_bid, int64_t* out_bid_i64, int32_t* out_r, int32_t* out_qlen,
    int32_t* out_shift, int32_t* out_gather_flags, int32_t* out_may_commit,
    int64_t* out_pack_cu, int64_t* out_ckpt_cu, int64_t* out_ckpt_slot,
    cudaStream_t stream
) {
    bi_gdn_plan_decode_v7_kernel<<<1, PLAN_TILE, 0, stream>>>(
        N, max_n, pool_size, stride_s, is_spec,
        req_idx, start_pos, q_start_loc, state_indices,
        rid_to_buf, buf_owner_rid, buf_chunk_id, buf_h_in_chunk, free_cursor,
        out_bid, out_bid_i64, out_r, out_qlen, out_shift,
        out_gather_flags, out_may_commit,
        out_pack_cu, out_ckpt_cu, out_ckpt_slot
    );
}

void launch_bi_gdn_pack_lazy_gather_v7(
    int N, int HK, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    const int32_t* plan_bid, const int32_t* plan_r, const int32_t* plan_qlen,
    const int32_t* plan_shift, const int32_t* plan_gather_flags,
    const int32_t* q_start_loc, const int64_t* pack_cu,
    const int32_t* state_indices, const int32_t* num_accepted,
    const void* q_new, const void* k_new, const void* v_new,
    const float* g_new, const float* b_new,
    void* k_buf, void* v_buf, float* g_buf, float* b_buf,
    void* q_pack, void* k_pack, void* v_pack, float* g_pack, float* b_pack,
    float* ssm_state, int64_t state_elem_stride,
    float* h_in_buf,
    void* kv_tail, int64_t kv_tail_stride,
    float* gb_tail, int64_t gb_tail_stride,
    cudaStream_t stream
) {
    if (N <= 0) return;
    dim3 grid(PACK_BLOCKS + GATHER_BLOCKS, N);
    bi_gdn_pack_lazy_gather_v7_kernel<<<grid, 256, 0, stream>>>(
        N, HK, HV, D, num_spec_slots, stride_s, is_spec,
        plan_bid, plan_r, plan_qlen, plan_shift, plan_gather_flags,
        q_start_loc, pack_cu, state_indices, num_accepted,
        reinterpret_cast<const __nv_bfloat16*>(q_new),
        reinterpret_cast<const __nv_bfloat16*>(k_new),
        reinterpret_cast<const __nv_bfloat16*>(v_new),
        g_new, b_new,
        reinterpret_cast<__nv_bfloat16*>(k_buf),
        reinterpret_cast<__nv_bfloat16*>(v_buf),
        g_buf, b_buf,
        reinterpret_cast<__nv_bfloat16*>(q_pack),
        reinterpret_cast<__nv_bfloat16*>(k_pack),
        reinterpret_cast<__nv_bfloat16*>(v_pack),
        g_pack, b_pack,
        ssm_state, state_elem_stride, h_in_buf,
        reinterpret_cast<__nv_bfloat16*>(kv_tail), kv_tail_stride,
        gb_tail, gb_tail_stride
    );
}

void launch_bi_gdn_unpack_lazy_commit_v7(
    int N, int HV, int D, int num_spec_slots, int stride_s, int is_spec, int max_qlen,
    const int32_t* plan_bid, const int32_t* plan_r, const int32_t* plan_qlen,
    const int32_t* plan_may_commit,
    const int32_t* q_start_loc, const int64_t* pack_cu,
    const int32_t* state_indices,
    const void* out_pack, void* out_dst,
    const float* ckpt_tmp, float* ssm_state, int64_t state_elem_stride,
    float* h_in_buf,
    cudaStream_t stream
) {
    if (N <= 0) return;
    dim3 grid(max_qlen + COMMIT_BLOCKS, N);
    bi_gdn_unpack_lazy_commit_v7_kernel<<<grid, 256, 0, stream>>>(
        N, HV, D, num_spec_slots, stride_s, is_spec, max_qlen,
        plan_bid, plan_r, plan_qlen, plan_may_commit,
        q_start_loc, pack_cu, state_indices,
        reinterpret_cast<const __nv_bfloat16*>(out_pack),
        reinterpret_cast<__nv_bfloat16*>(out_dst),
        ckpt_tmp, ssm_state, state_elem_stride, h_in_buf
    );
}

static constexpr int PACK_BLOCKS_V8 = 68;
static constexpr int GATHER_BLOCKS_V8 = 32;
static constexpr int COMMIT_BLOCKS_V8 = 32;

__device__ __forceinline__ float _triton_ex2_approx(float x) {
    // Matches Triton tl.exp(x) -> ex2.approx.f32(x * 0f3FB8AA3B) bit-for-bit.
    const float kLog2E = __uint_as_float(0x3FB8AA3Bu);
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * kLog2E));
    return y;
}

__device__ __forceinline__ float _triton_ex2_neg_approx(float x) {
    // Matches Triton tl.exp(-x) -> ex2.approx.f32(x * 0fBFB8AA3B) bit-for-bit.
    const float kNegLog2E = __uint_as_float(0xBFB8AA3Bu);
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * kNegLog2E));
    return y;
}

__device__ __forceinline__ float _triton_div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float _triton_sqrt_approx(float x) {
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ int4 _l2norm_bf16_vec8_exact(int4 raw) {
    // Exact bit-for-bit match to Triton _fused_post_conv_kernel (BLOCK_T=16, BK=128, num_warps=4):
    // 16 threads per 128-dim head, each owning 8 contiguous bf16 elements.
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float x0 = __bfloat162float(b[0]);
    float x1 = __bfloat162float(b[1]);
    float x2 = __bfloat162float(b[2]);
    float x3 = __bfloat162float(b[3]);
    float x4 = __bfloat162float(b[4]);
    float x5 = __bfloat162float(b[5]);
    float x6 = __bfloat162float(b[6]);
    float x7 = __bfloat162float(b[7]);

    float s0 = __fmul_rn(x0, x0), s1 = __fmul_rn(x1, x1);
    float s2 = __fmul_rn(x2, x2), s3 = __fmul_rn(x3, x3);
    float s4 = __fmul_rn(x4, x4), s5 = __fmul_rn(x5, x5);
    float s6 = __fmul_rn(x6, x6), s7 = __fmul_rn(x7, x7);

    // Exact add.f32x2 tree: ((s0+s2)+(s4+s6)) + ((s1+s3)+(s5+s7))
    float p0 = __fadd_rn(s0, s2), p1 = __fadd_rn(s1, s3);
    float p2 = __fadd_rn(s4, s6), p3 = __fadd_rn(s5, s7);
    float t0 = __fadd_rn(p0, p2), t1 = __fadd_rn(p1, p3);
    float acc = __fadd_rn(t0, t1);

    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));

    float rt = _triton_sqrt_approx(__fadd_rn(acc, 1e-6f));
    float inv = _triton_div_full(1.0f, rt);

    int4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
    ob[0] = __float2bfloat16_rn(__fmul_rn(x0, inv));
    ob[1] = __float2bfloat16_rn(__fmul_rn(x1, inv));
    ob[2] = __float2bfloat16_rn(__fmul_rn(x2, inv));
    ob[3] = __float2bfloat16_rn(__fmul_rn(x3, inv));
    ob[4] = __float2bfloat16_rn(__fmul_rn(x4, inv));
    ob[5] = __float2bfloat16_rn(__fmul_rn(x5, inv));
    ob[6] = __float2bfloat16_rn(__fmul_rn(x6, inv));
    ob[7] = __float2bfloat16_rn(__fmul_rn(x7, inv));
    return out;
}

__global__ void bi_gdn_pack_fused_v8_kernel(
    int N, int HK, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    float beta_scale,
    int64_t stride_conv_tok, int64_t stride_a_tok, int64_t stride_b_tok,
    const int32_t* __restrict__ plan_bid,
    const int32_t* __restrict__ plan_r,
    const int32_t* __restrict__ plan_qlen,
    const int32_t* __restrict__ plan_shift,
    const int32_t* __restrict__ plan_gather_flags,
    const int32_t* __restrict__ q_start_loc,
    const int64_t* __restrict__ pack_cu,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ num_accepted,
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ k_buf,
    __nv_bfloat16* __restrict__ v_buf,
    float* __restrict__ g_buf,
    float* __restrict__ b_buf,
    __nv_bfloat16* __restrict__ q_pack,
    __nv_bfloat16* __restrict__ k_pack,
    __nv_bfloat16* __restrict__ v_pack,
    float* __restrict__ g_pack,
    float* __restrict__ b_pack,
    float* __restrict__ ssm_state,
    int64_t state_elem_stride,
    float* __restrict__ h_in_buf,
    __nv_bfloat16* __restrict__ kv_tail,
    int64_t kv_tail_stride,
    float* __restrict__ gb_tail,
    int64_t gb_tail_stride
) {
    int bx = blockIdx.x;
    int i = blockIdx.y;

    if (bx >= PACK_BLOCKS_V8) {
        // 1 block per V-head (32 blocks!) for lazy state gather + s0 alignment
        int32_t flags = plan_gather_flags[i];
        if (flags == 0) return;
        int32_t bid = plan_bid[i];
        if (bid < 0) return;
        int32_t r = plan_r[i];
        int32_t shift = plan_shift[i];
        int32_t s0_slot = state_indices[i * stride_s];
        if (s0_slot < 0) return;
        int32_t sin_slot = s0_slot;
        if (is_spec && (r == 0 || shift > 0)) {
            int32_t acc = (num_accepted != nullptr) ? num_accepted[i] : 1;
            if (acc < 1) acc = 1;
            if (acc > num_spec_slots) acc = num_spec_slots;
            int32_t sv = state_indices[i * stride_s + (acc - 1)];
            if (sv >= 0) sin_slot = sv;
        }
        bool do_h = (flags & 1) != 0;
        bool do_s0 = ((flags & 2) != 0) && (sin_slot != s0_slot);
        if (!do_h && !do_s0) return;

        int64_t head_elems = (int64_t)D * D;
        int64_t head_vec4 = head_elems / 4;
        int64_t dst_stride = (int64_t)HV * head_elems;
        int h_base = bx - PACK_BLOCKS_V8;
        for (int h = h_base; h < HV; h += GATHER_BLOCKS_V8) {
            int64_t head_off = (int64_t)h * head_elems;
            const float4* src = reinterpret_cast<const float4*>(
                ssm_state + (int64_t)sin_slot * state_elem_stride + head_off
            );
            float4* dst_h = do_h
                ? reinterpret_cast<float4*>(h_in_buf + (int64_t)bid * dst_stride + head_off)
                : nullptr;
            float4* dst_s0 = do_s0
                ? reinterpret_cast<float4*>(ssm_state + (int64_t)s0_slot * state_elem_stride + head_off)
                : nullptr;
            if (do_h && do_s0) {
                for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
                    float4 v = __ldg(src + k);
                    dst_h[k] = v;
                    dst_s0[k] = v;
                }
            } else if (do_h) {
                for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
                    dst_h[k] = __ldg(src + k);
                }
            } else {
                for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
                    dst_s0[k] = __ldg(src + k);
                }
            }
        }
        return;
    }

    // 1 block per token t in [0, r + qlen)!
    int32_t qlen = plan_qlen[i];
    if (qlen <= 0) return;
    int32_t r = plan_r[i];
    int t = bx;
    if (t >= r + qlen) return;

    int32_t bid = plan_bid[i];
    int32_t shift = plan_shift[i];
    int32_t flags = plan_gather_flags[i];
    int32_t s0_slot = state_indices[i * stride_s];
    bool has_tail_cache = (kv_tail != nullptr && gb_tail != nullptr && s0_slot >= 0);
    bool do_tail_restore = has_tail_cache && ((flags & 4) != 0);

    int k_elems = HK * D;
    int v_elems = HV * D;
    int kv_tok_elems = k_elems + v_elems;
    int k_vec = k_elems / 8;  // 256 for HK=16, D=128
    int v_vec = v_elems / 8;  // 512 for HV=32, D=128
    int tid = threadIdx.x;    // 256 threads
    int bdim = blockDim.x;
    int64_t dst_tok = pack_cu[i] + t;
    int64_t buf_base = (int64_t)bid * BUF_SLOTS_C;
    int64_t buf_tok = buf_base + t;
    int64_t kv_slot_base = has_tail_cache ? ((int64_t)s0_slot * kv_tail_stride) : 0;
    int64_t gb_slot_base = has_tail_cache ? ((int64_t)s0_slot * gb_tail_stride) : 0;

    if (t < r) {
        bool do_shift = (!do_tail_restore) && (shift > 0 && t < shift);
        bool write_buf = do_tail_restore || do_shift;
        bool write_tail = has_tail_cache && do_shift && (t < CHUNK_SZ);
        int64_t src_buf_tok = do_shift ? (buf_base + (CHUNK_SZ + t)) : buf_tok;

        const int4* kb_src = do_tail_restore
            ? reinterpret_cast<const int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems)
            : reinterpret_cast<const int4*>(k_buf + src_buf_tok * k_elems);
        int4* kb_dst = reinterpret_cast<int4*>(k_buf + buf_tok * k_elems);
        int4* kp_dst = reinterpret_cast<int4*>(k_pack + dst_tok * k_elems);
        int4* kt_dst = write_tail
            ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems)
            : nullptr;
        for (int j = tid; j < k_vec; j += bdim) {
            int4 kv = __ldg(kb_src + j);
            if (write_buf) kb_dst[j] = kv;
            if (kt_dst) kt_dst[j] = kv;
            kp_dst[j] = kv;
        }

        const int4* vb_src = do_tail_restore
            ? reinterpret_cast<const int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems + k_elems)
            : reinterpret_cast<const int4*>(v_buf + src_buf_tok * v_elems);
        int4* vb_dst = reinterpret_cast<int4*>(v_buf + buf_tok * v_elems);
        int4* vp_dst = reinterpret_cast<int4*>(v_pack + dst_tok * v_elems);
        int4* vt_dst = write_tail
            ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems + k_elems)
            : nullptr;
        for (int j = tid; j < v_vec; j += bdim) {
            int4 vv = __ldg(vb_src + j);
            if (write_buf) vb_dst[j] = vv;
            if (vt_dst) vt_dst[j] = vv;
            vp_dst[j] = vv;
        }

        if (tid < HV) {
            float gv = do_tail_restore
                ? __ldg(gb_tail + gb_slot_base + (int64_t)t * (2 * HV) + tid)
                : __ldg(g_buf + src_buf_tok * HV + tid);
            float bv = do_tail_restore
                ? __ldg(gb_tail + gb_slot_base + (int64_t)t * (2 * HV) + HV + tid)
                : __ldg(b_buf + src_buf_tok * HV + tid);
            if (write_buf) {
                g_buf[buf_tok * HV + tid] = gv;
                b_buf[buf_tok * HV + tid] = bv;
            }
            if (write_tail) {
                gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + tid] = gv;
                gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + HV + tid] = bv;
            }
            g_pack[dst_tok * HV + tid] = gv;
            b_pack[dst_tok * HV + tid] = bv;
        }
    } else {
        // Fused post-conv prep (L2norm Q/K + split V + gating g_exp/beta) + pack directly!
        bool write_tail = has_tail_cache && (t < CHUNK_SZ);
        int64_t src_tok = (int64_t)q_start_loc[i] + (t - r);
        const __nv_bfloat16* c_row = conv_out + src_tok * stride_conv_tok;

        // Q and K: HK=16 heads, D=128 -> k_vec=256 int4s, 16 threads per head!
        const int4* q_src = reinterpret_cast<const int4*>(c_row);
        const int4* k_src = reinterpret_cast<const int4*>(c_row + k_elems);
        int4* qp_dst = reinterpret_cast<int4*>(q_pack + dst_tok * k_elems);
        int4* kb_dst = reinterpret_cast<int4*>(k_buf + buf_tok * k_elems);
        int4* kp_dst = reinterpret_cast<int4*>(k_pack + dst_tok * k_elems);
        int4* kt_dst = write_tail
            ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems)
            : nullptr;

        for (int j = tid; j < k_vec; j += bdim) {
            int4 qn = _l2norm_bf16_vec8_exact(__ldg(q_src + j));
            qp_dst[j] = qn;
            int4 kn = _l2norm_bf16_vec8_exact(__ldg(k_src + j));
            kb_dst[j] = kn;
            if (kt_dst) kt_dst[j] = kn;
            kp_dst[j] = kn;
        }

        // V: direct copy from conv_out + 2*k_elems
        const int4* v_src = reinterpret_cast<const int4*>(c_row + 2 * k_elems);
        int4* vb_dst = reinterpret_cast<int4*>(v_buf + buf_tok * v_elems);
        int4* vp_dst = reinterpret_cast<int4*>(v_pack + dst_tok * v_elems);
        int4* vt_dst = write_tail
            ? reinterpret_cast<int4*>(kv_tail + kv_slot_base + (int64_t)t * kv_tok_elems + k_elems)
            : nullptr;
        for (int j = tid; j < v_vec; j += bdim) {
            int4 vv = __ldg(v_src + j);
            vb_dst[j] = vv;
            if (vt_dst) vt_dst[j] = vv;
            vp_dst[j] = vv;
        }

        // Gating (exact match to Triton _fused_post_conv_kernel!)
        if (tid < HV) {
            float av = __bfloat162float(__ldg(a_in + src_tok * stride_a_tok + tid));
            float bv_in = __bfloat162float(__ldg(b_in + src_tok * stride_b_tok + tid));
            float alog = __ldg(A_log + tid);
            float dtb = __bfloat162float(__ldg(dt_bias + tid));

            float x = __fadd_rn(av, dtb);
            float sp_pos = __fadd_rn(x, logf(__fadd_rn(1.0f, _triton_ex2_neg_approx(x))));
            float sp_neg = logf(__fadd_rn(1.0f, _triton_ex2_approx(x)));
            float sp = (x > 0.0f) ? sp_pos : sp_neg;
            sp = (x <= 20.0f) ? sp : x;
            float g_val = __fmul_rn(sp, _triton_ex2_approx(alog));
            float gv = _triton_ex2_neg_approx(g_val);
            float bv = _triton_div_full(1.0f, __fadd_rn(1.0f, _triton_ex2_neg_approx(bv_in)));
            if (beta_scale != 1.0f) {
                bv = __fmul_rn(bv, beta_scale);
            }

            g_buf[buf_tok * HV + tid] = gv;
            b_buf[buf_tok * HV + tid] = bv;
            if (write_tail) {
                gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + tid] = gv;
                gb_tail[gb_slot_base + (int64_t)t * (2 * HV) + HV + tid] = bv;
            }
            g_pack[dst_tok * HV + tid] = gv;
            b_pack[dst_tok * HV + tid] = bv;
        }
    }
}

__global__ void bi_gdn_unpack_lazy_commit_v8_kernel(
    int N, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    int max_qlen,
    const int32_t* __restrict__ plan_bid,
    const int32_t* __restrict__ plan_r,
    const int32_t* __restrict__ plan_qlen,
    const int32_t* __restrict__ plan_may_commit,
    const int32_t* __restrict__ q_start_loc,
    const int64_t* __restrict__ pack_cu,
    const int32_t* __restrict__ state_indices,
    const __nv_bfloat16* __restrict__ out_pack,
    __nv_bfloat16* __restrict__ out_dst,
    const float* __restrict__ ckpt_tmp,
    float* __restrict__ ssm_state,
    int64_t state_elem_stride,
    float* __restrict__ h_in_buf
) {
    int bx = blockIdx.x;
    int i = blockIdx.y;

    if (bx < max_qlen) {
        int j = bx;
        int32_t qlen = plan_qlen[i];
        if (j >= qlen) return;
        int32_t r = plan_r[i];
        int64_t src_tok = pack_cu[i] + r + j;
        int64_t dst_tok = (int64_t)q_start_loc[i] + j;
        int v_elems = HV * D;
        int v_vec = v_elems / 8;
        const int4* src = reinterpret_cast<const int4*>(out_pack + src_tok * v_elems);
        int4* dst = reinterpret_cast<int4*>(out_dst + dst_tok * v_elems);
        for (int k = threadIdx.x; k < v_vec; k += blockDim.x) {
            dst[k] = __ldg(src + k);
        }
        return;
    }

    if (!plan_may_commit[i]) return;
    int32_t qlen = plan_qlen[i];
    if (qlen <= 0) return;

    int32_t r = plan_r[i];
    int32_t bid = plan_bid[i];
    if (bid < 0) return;

    int32_t dst_slots[4];
    int n_dst = 0;
    if (!is_spec) {
        int32_t s0 = state_indices[i * stride_s];
        if (s0 >= 0) dst_slots[n_dst++] = s0;
    } else {
        int lim = (qlen < num_spec_slots) ? qlen : num_spec_slots;
        if (lim > 4) lim = 4;
        for (int j = 0; j < lim; ++j) {
            if (r + j + 1 >= CHUNK_SZ) {
                int32_t sj = state_indices[i * stride_s + j];
                if (sj >= 0) {
                    bool dup = false;
                    for (int u = 0; u < n_dst; ++u) {
                        if (dst_slots[u] == sj) { dup = true; break; }
                    }
                    if (!dup) dst_slots[n_dst++] = sj;
                }
            }
        }
    }
    bool write_h_in = (!is_spec) || (r + 1 >= CHUNK_SZ);
    if (n_dst == 0 && !write_h_in) return;

    int64_t head_elems = (int64_t)D * D;
    int64_t head_vec4 = head_elems / 4;
    int64_t ckpt_stride = (int64_t)HV * head_elems;

    int h_base = bx - max_qlen;
    for (int h = h_base; h < HV; h += COMMIT_BLOCKS_V8) {
        int64_t head_off = (int64_t)h * head_elems;
        const float4* src = reinterpret_cast<const float4*>(
            ckpt_tmp + (int64_t)bid * ckpt_stride + head_off
        );
        float4* dst_h = write_h_in
            ? reinterpret_cast<float4*>(h_in_buf + (int64_t)bid * ckpt_stride + head_off)
            : nullptr;
        for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
            float4 v = __ldg(src + k);
            if (dst_h) dst_h[k] = v;
            for (int u = 0; u < n_dst; ++u) {
                float4* dst_s = reinterpret_cast<float4*>(
                    ssm_state + (int64_t)dst_slots[u] * state_elem_stride + head_off
                );
                dst_s[k] = v;
            }
        }
    }
}

void bi_gdn_pack_fused_v8(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_shift,
    torch::Tensor plan_gather_flags,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    c10::optional<torch::Tensor> num_accepted,
    torch::Tensor conv_out,
    torch::Tensor a_in,
    torch::Tensor b_in,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    double beta_scale,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor g_buf,
    torch::Tensor b_buf,
    torch::Tensor q_pack,
    torch::Tensor k_pack,
    torch::Tensor v_pack,
    torch::Tensor g_pack,
    torch::Tensor b_pack,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    c10::optional<torch::Tensor> kv_tail,
    c10::optional<torch::Tensor> gb_tail,
    bool is_spec
) {
    int N = (int)plan_bid.size(0);
    if (N == 0) return;
    int HK = (int)k_buf.size(2);
    int HV = (int)v_buf.size(2);
    int D = (int)k_buf.size(3);
    int stride_s = (state_indices.dim() == 2) ? (int)state_indices.stride(0) : 1;
    int num_spec_slots = (state_indices.dim() == 2) ? (int)state_indices.size(1) : 1;
    const int32_t* acc_ptr = (num_accepted.has_value() && num_accepted->numel() > 0)
        ? num_accepted->data_ptr<int32_t>() : nullptr;
    __nv_bfloat16* kv_tail_ptr = (kv_tail.has_value() && kv_tail->numel() > 0)
        ? reinterpret_cast<__nv_bfloat16*>(kv_tail->data_ptr<at::BFloat16>()) : nullptr;
    int64_t kv_tail_stride = (kv_tail.has_value() && kv_tail->numel() > 0) ? kv_tail->stride(0) : 0;
    float* gb_tail_ptr = (gb_tail.has_value() && gb_tail->numel() > 0)
        ? gb_tail->data_ptr<float>() : nullptr;
    int64_t gb_tail_stride = (gb_tail.has_value() && gb_tail->numel() > 0) ? gb_tail->stride(0) : 0;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(plan_bid.get_device()).stream();
    dim3 grid(PACK_BLOCKS_V8 + GATHER_BLOCKS_V8, N);
    bi_gdn_pack_fused_v8_kernel<<<grid, 256, 0, stream>>>(
        N, HK, HV, D, num_spec_slots, stride_s, is_spec ? 1 : 0,
        (float)beta_scale,
        conv_out.stride(0), a_in.stride(0), b_in.stride(0),
        plan_bid.data_ptr<int32_t>(),
        plan_r.data_ptr<int32_t>(),
        plan_qlen.data_ptr<int32_t>(),
        plan_shift.data_ptr<int32_t>(),
        plan_gather_flags.data_ptr<int32_t>(),
        q_start_loc.data_ptr<int32_t>(),
        pack_cu.data_ptr<int64_t>(),
        state_indices.data_ptr<int32_t>(),
        acc_ptr,
        reinterpret_cast<const __nv_bfloat16*>(conv_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(a_in.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(b_in.data_ptr<at::BFloat16>()),
        A_log.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(dt_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_buf.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_buf.data_ptr<at::BFloat16>()),
        g_buf.data_ptr<float>(),
        b_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(q_pack.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_pack.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_pack.data_ptr<at::BFloat16>()),
        g_pack.data_ptr<float>(),
        b_pack.data_ptr<float>(),
        ssm_state.data_ptr<float>(),
        ssm_state.stride(0),
        h_in_buf.data_ptr<float>(),
        kv_tail_ptr,
        kv_tail_stride,
        gb_tail_ptr,
        gb_tail_stride
    );
}

void bi_gdn_unpack_lazy_commit_v8(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_may_commit,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    torch::Tensor out_pack,
    torch::Tensor out_dst,
    torch::Tensor ckpt_tmp,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    bool is_spec,
    int max_qlen
) {
    int N = (int)plan_bid.size(0);
    if (N == 0) return;
    int HV = (int)out_pack.size(1);
    int D = (int)out_pack.size(2);
    int stride_s = (state_indices.dim() == 2) ? (int)state_indices.stride(0) : 1;
    int num_spec_slots = (state_indices.dim() == 2) ? (int)state_indices.size(1) : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(plan_bid.get_device()).stream();
    dim3 grid(max_qlen + COMMIT_BLOCKS_V8, N);
    bi_gdn_unpack_lazy_commit_v8_kernel<<<grid, 256, 0, stream>>>(
        N, HV, D, num_spec_slots, stride_s, is_spec ? 1 : 0, max_qlen,
        plan_bid.data_ptr<int32_t>(),
        plan_r.data_ptr<int32_t>(),
        plan_qlen.data_ptr<int32_t>(),
        plan_may_commit.data_ptr<int32_t>(),
        q_start_loc.data_ptr<int32_t>(),
        pack_cu.data_ptr<int64_t>(),
        state_indices.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(out_pack.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out_dst.data_ptr<at::BFloat16>()),
        ckpt_tmp.data_ptr<float>(),
        ssm_state.data_ptr<float>(),
        ssm_state.stride(0),
        h_in_buf.data_ptr<float>()
    );
}

__device__ __forceinline__ float _triton_rsqrt_approx_ftz(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool W_FP32, bool GATE_SIGMOID>
__global__ void bi_gdn_unpack_norm_v9_kernel(
    int N, int HV, int D, int num_spec_slots, int stride_s, int is_spec,
    int max_qlen,
    int64_t stride_z_tok,
    float norm_eps,
    const int32_t* __restrict__ plan_bid,
    const int32_t* __restrict__ plan_r,
    const int32_t* __restrict__ plan_qlen,
    const int32_t* __restrict__ plan_may_commit,
    const int32_t* __restrict__ q_start_loc,
    const int64_t* __restrict__ pack_cu,
    const int32_t* __restrict__ state_indices,
    const __nv_bfloat16* __restrict__ out_pack,
    const __nv_bfloat16* __restrict__ z_gate,
    const void* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out_dst,
    const float* __restrict__ ckpt_tmp,
    float* __restrict__ ssm_state,
    int64_t state_elem_stride,
    float* __restrict__ h_in_buf
) {
    int bx = blockIdx.x;
    int i = blockIdx.y;

    if (bx < max_qlen) {
        int j = bx;
        int32_t qlen = plan_qlen[i];
        if (j >= qlen) return;
        int32_t r = plan_r[i];
        int64_t src_tok = pack_cu[i] + r + j;
        int64_t dst_tok = (int64_t)q_start_loc[i] + j;
        int tid = threadIdx.x; // 256 threads = 16 heads * 16 threads/head
        int lane16 = tid & 15;
        int h_local = tid >> 4; // 0..15

        // Load shared norm_weight[lane16 * 8 .. +7] ONCE (supports both fp32 and bf16)
        float wf[8];
        if constexpr (W_FP32) {
            const float4* wf4 = reinterpret_cast<const float4*>(norm_weight);
            float4 w0 = __ldg(wf4 + lane16 * 2);
            float4 w1 = __ldg(wf4 + lane16 * 2 + 1);
            wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
            wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
        } else {
            int4 w_vec = __ldg(reinterpret_cast<const int4*>(norm_weight) + lane16);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w_vec);
            #pragma unroll
            for (int k = 0; k < 8; ++k) wf[k] = __bfloat162float(wb[k]);
        }

        const int4* src_row = reinterpret_cast<const int4*>(out_pack + src_tok * (HV * D));
        const int4* z_row = reinterpret_cast<const int4*>(z_gate + dst_tok * stride_z_tok);
        int4* dst_row = reinterpret_cast<int4*>(out_dst + dst_tok * (HV * D));

        // 2 passes cover all 32 V-heads (16 heads per pass)
        for (int pass = 0; pass < HV; pass += 16) {
            int h = pass + h_local;
            if (h >= HV) break;
            int idx_vec = h * 16 + lane16;
            int4 xv = __ldg(src_row + idx_vec);
            int4 zv = __ldg(z_row + idx_vec);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const __nv_bfloat16* zb = reinterpret_cast<const __nv_bfloat16*>(&zv);

            float x0 = __bfloat162float(xb[0]), x1 = __bfloat162float(xb[1]);
            float x2 = __bfloat162float(xb[2]), x3 = __bfloat162float(xb[3]);
            float x4 = __bfloat162float(xb[4]), x5 = __bfloat162float(xb[5]);
            float x6 = __bfloat162float(xb[6]), x7 = __bfloat162float(xb[7]);

            // Exact Triton layer_norm_fwd_kernel add.f32x2 + shfl.bfly(8,4,2,1) tree!
            float s0 = __fmul_rn(x0, x0), s1 = __fmul_rn(x1, x1);
            float s2 = __fmul_rn(x2, x2), s3 = __fmul_rn(x3, x3);
            float s4 = __fmul_rn(x4, x4), s5 = __fmul_rn(x5, x5);
            float s6 = __fmul_rn(x6, x6), s7 = __fmul_rn(x7, x7);
            float se = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s4, s6));
            float so = __fadd_rn(__fadd_rn(s1, s3), __fadd_rn(s5, s7));
            float sum = __fadd_rn(se, so);
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 8, 16));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 4, 16));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 2, 16));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 1, 16));

            float var = _triton_div_full(sum, 128.0f);
            float rstd = _triton_rsqrt_approx_ftz(__fadd_rn(var, norm_eps));

            float xs[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
            int4 yv;
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float zf = __bfloat162float(zb[k]);
                float sig = _triton_div_full(1.0f, __fadd_rn(1.0f, _triton_ex2_neg_approx(zf)));
                float gate = GATE_SIGMOID ? sig : __fmul_rn(zf, sig);
                float y = __fmul_rn(__fmul_rn(__fmul_rn(xs[k], rstd), wf[k]), gate);
                yb[k] = __float2bfloat16_rn(y);
            }
            dst_row[idx_vec] = yv;
        }
        return;
    }

    if (!plan_may_commit[i]) return;
    int32_t qlen = plan_qlen[i];
    if (qlen <= 0) return;

    int32_t r = plan_r[i];
    int32_t bid = plan_bid[i];
    if (bid < 0) return;

    int32_t dst_slots[4];
    int n_dst = 0;
    if (!is_spec) {
        int32_t s0 = state_indices[i * stride_s];
        if (s0 >= 0) dst_slots[n_dst++] = s0;
    } else {
        int lim = (qlen < num_spec_slots) ? qlen : num_spec_slots;
        if (lim > 4) lim = 4;
        for (int j = 0; j < lim; ++j) {
            if (r + j + 1 >= CHUNK_SZ) {
                int32_t sj = state_indices[i * stride_s + j];
                if (sj >= 0) {
                    bool dup = false;
                    for (int u = 0; u < n_dst; ++u) {
                        if (dst_slots[u] == sj) { dup = true; break; }
                    }
                    if (!dup) dst_slots[n_dst++] = sj;
                }
            }
        }
    }
    bool write_h_in = (!is_spec) || (r + 1 >= CHUNK_SZ);
    if (n_dst == 0 && !write_h_in) return;

    int64_t head_elems = (int64_t)D * D;
    int64_t head_vec4 = head_elems / 4;
    int64_t ckpt_stride = (int64_t)HV * head_elems;

    int h_base = bx - max_qlen;
    for (int h = h_base; h < HV; h += COMMIT_BLOCKS_V8) {
        int64_t head_off = (int64_t)h * head_elems;
        const float4* src = reinterpret_cast<const float4*>(
            ckpt_tmp + (int64_t)bid * ckpt_stride + head_off
        );
        float4* dst_h = write_h_in
            ? reinterpret_cast<float4*>(h_in_buf + (int64_t)bid * ckpt_stride + head_off)
            : nullptr;
        for (int64_t k = threadIdx.x; k < head_vec4; k += blockDim.x) {
            float4 v = __ldg(src + k);
            if (dst_h) dst_h[k] = v;
            for (int u = 0; u < n_dst; ++u) {
                float4* dst_s = reinterpret_cast<float4*>(
                    ssm_state + (int64_t)dst_slots[u] * state_elem_stride + head_off
                );
                dst_s[k] = v;
            }
        }
    }
}

void bi_gdn_unpack_norm_v9(
    torch::Tensor plan_bid,
    torch::Tensor plan_r,
    torch::Tensor plan_qlen,
    torch::Tensor plan_may_commit,
    torch::Tensor q_start_loc,
    torch::Tensor pack_cu,
    torch::Tensor state_indices,
    torch::Tensor out_pack,
    torch::Tensor z_gate,
    torch::Tensor norm_weight,
    double norm_eps,
    torch::Tensor out_dst,
    torch::Tensor ckpt_tmp,
    torch::Tensor ssm_state,
    torch::Tensor h_in_buf,
    bool is_spec,
    int max_qlen,
    bool gate_sigmoid
) {
    int N = (int)plan_bid.size(0);
    if (N == 0) return;
    int HV = (int)out_pack.size(1);
    int D = (int)out_pack.size(2);
    int stride_s = (state_indices.dim() == 2) ? (int)state_indices.stride(0) : 1;
    int num_spec_slots = (state_indices.dim() == 2) ? (int)state_indices.size(1) : 1;
    int64_t stride_z_tok = z_gate.stride(0);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(plan_bid.get_device()).stream();
    dim3 grid(max_qlen + COMMIT_BLOCKS_V8, N);
    const bool w_fp32 = (norm_weight.scalar_type() == torch::kFloat32);
    auto launch = [&](auto w_tag, auto g_tag) {
        constexpr bool WF = decltype(w_tag)::value;
        constexpr bool GS = decltype(g_tag)::value;
        bi_gdn_unpack_norm_v9_kernel<WF, GS><<<grid, 256, 0, stream>>>(
            N, HV, D, num_spec_slots, stride_s, is_spec ? 1 : 0, max_qlen,
            stride_z_tok, (float)norm_eps,
            plan_bid.data_ptr<int32_t>(),
            plan_r.data_ptr<int32_t>(),
            plan_qlen.data_ptr<int32_t>(),
            plan_may_commit.data_ptr<int32_t>(),
            q_start_loc.data_ptr<int32_t>(),
            pack_cu.data_ptr<int64_t>(),
            state_indices.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(out_pack.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(z_gate.data_ptr<at::BFloat16>()),
            norm_weight.data_ptr(),
            reinterpret_cast<__nv_bfloat16*>(out_dst.data_ptr<at::BFloat16>()),
            ckpt_tmp.data_ptr<float>(),
            ssm_state.data_ptr<float>(),
            ssm_state.stride(0),
            h_in_buf.data_ptr<float>()
        );
    };
    if (w_fp32) {
        if (gate_sigmoid) launch(std::true_type{}, std::true_type{});
        else              launch(std::true_type{}, std::false_type{});
    } else {
        if (gate_sigmoid) launch(std::false_type{}, std::true_type{});
        else              launch(std::false_type{}, std::false_type{});
    }
}

// ============================================================================
// v11 Ultra-Fast 0-Bit BI GDN Prefill Conv1d + SiLU + L2norm + Gating
//
// Clones csrc/mamba/gdn_prefill_conv.cu's Blackwell-optimal structure:
// - 1 warp (32 threads) per (chunk, head), 4 contiguous bf16 channels/lane (uint2).
// - __launch_bounds__(32, 25) caps register usage at <=80 regs for max occupancy.
// - 1D grid with head fastest + radix-32 sequence lookup + PF=8 register prefetch.
// - __noinline__ gbeta_epilogue and state_epilogue keep main loop register pressure low.
// - 100% BIT-EXACT 0-bit match to Triton _bi_gdn_prefill_conv_prep_kernel +
//   _post_conv_gating_kernel via bf16-tap-mul, exact 2-shuffle 16-lane L2norm tree,
//   and exact Triton div/ex2/sqrt helpers.
// ============================================================================
struct BiPrefillConvPtrs {
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* state;
    const int32_t* cache_idx;
    int64_t stride_cidx;
    const bool* has_init;
    int64_t stride_hinit;
    const int32_t* qsl;
    const __nv_bfloat16* a;
    const __nv_bfloat16* b;
    const float* A_log;
    const void* dt_bias;
    bool dt_bias_bf16;
    __nv_bfloat16* q;
    __nv_bfloat16* k;
    __nv_bfloat16* v;
    float* g;
    float* beta;
    int num_seqs;
    int search_steps;
    int search_stride;
    int64_t stride_x_tok;
    int64_t stride_w_dim;
    int64_t stride_w_k;
    int64_t stride_s_seq;
    int64_t stride_s_dim;
    int64_t stride_s_tok;
    int64_t stride_a_tok;
    int64_t stride_b_tok;
    int null_block_id;
    int H, HV;
    bool output_g_exp;
    float beta_scale;
};

__device__ __forceinline__ uint2 _l2norm_bf16_vec4_exact(uint2 raw) {
    // 32 lanes/head x 4 bf16/lane; combines pairs of lanes (2j, 2j+1) so the
    // reduction tree is BIT-IDENTICAL to 16-lane _l2norm_bf16_vec8_exact & Triton!
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float x0 = __bfloat162float(b[0]);
    float x1 = __bfloat162float(b[1]);
    float x2 = __bfloat162float(b[2]);
    float x3 = __bfloat162float(b[3]);

    float s0 = __fmul_rn(x0, x0), s1 = __fmul_rn(x1, x1);
    float s2 = __fmul_rn(x2, x2), s3 = __fmul_rn(x3, x3);

    float p_even = __fadd_rn(s0, s2);
    float p_odd  = __fadd_rn(s1, s3);
    float t0 = __fadd_rn(p_even, __shfl_xor_sync(0xffffffffu, p_even, 1));
    float t1 = __fadd_rn(p_odd,  __shfl_xor_sync(0xffffffffu, p_odd,  1));
    float acc = __fadd_rn(t0, t1);

    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));

    float rt = _triton_sqrt_approx(__fadd_rn(acc, 1e-6f));
    float inv = _triton_div_full(1.0f, rt);

    uint2 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
    ob[0] = __float2bfloat16_rn(__fmul_rn(x0, inv));
    ob[1] = __float2bfloat16_rn(__fmul_rn(x1, inv));
    ob[2] = __float2bfloat16_rn(__fmul_rn(x2, inv));
    ob[3] = __float2bfloat16_rn(__fmul_rn(x3, inv));
    return out;
}

__device__ __noinline__ void bi_gbeta_epilogue_v11(
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log_p,
    const void* __restrict__ dt_bias_p,
    bool dt_bias_bf16,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int64_t stride_a,
    int64_t stride_b,
    int HV,
    bool output_g_exp,
    float beta_scale,
    int hv,
    int row0,
    int end,
    int64_t seq_start,
    int lane
) {
    const float alog = __ldg(A_log_p + hv);
    const float dtb = dt_bias_bf16
        ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(dt_bias_p) + hv))
        : __ldg(reinterpret_cast<const float*>(dt_bias_p) + hv);
    const float exp_a = _triton_ex2_approx(alog);
    const float neg_exp_a = -exp_a;
    for (int r = row0 + lane; r < end; r += 32) {
        const int64_t tok = seq_start + r;
        const float av = __bfloat162float(__ldg(a_in + tok * stride_a + hv));
        const float bv_in = __bfloat162float(__ldg(b_in + tok * stride_b + hv));
        const float x = __fadd_rn(av, dtb);
        const float sp_pos = __fadd_rn(x, logf(__fadd_rn(1.0f, _triton_ex2_neg_approx(x))));
        const float sp_neg = logf(__fadd_rn(1.0f, _triton_ex2_approx(x)));
        float sp = (x > 0.0f) ? sp_pos : sp_neg;
        sp = (x <= 20.0f) ? sp : x;
        float gv = output_g_exp
            ? _triton_ex2_neg_approx(__fmul_rn(sp, exp_a))
            : __fmul_rn(neg_exp_a, sp);
        float bv = _triton_div_full(1.0f, __fadd_rn(1.0f, _triton_ex2_neg_approx(bv_in)));
        if (beta_scale != 1.0f) bv = __fmul_rn(bv, beta_scale);
        g_out[tok * HV + hv] = gv;
        beta_out[tok * HV + hv] = bv;
    }
}

__device__ __noinline__ void bi_state_epilogue_v11(
    int64_t stride_s_dim,
    int64_t stride_s_tok,
    __nv_bfloat16* __restrict__ state_seq,
    int c0,
    int seqlen,
    bool load_init,
    const char* __restrict__ x_base,
    int64_t xstep
) {
    auto hist_u2 = [&](int pos) -> uint2 {
        if (pos >= 0) {
            return __ldg(reinterpret_cast<const uint2*>(x_base + static_cast<int64_t>(pos) * xstep));
        }
        uint2 r = {0u, 0u};
        if (load_init) {
            if (stride_s_dim == 1) {
                r = *reinterpret_cast<const uint2*>(state_seq + c0 + static_cast<int64_t>(3 + pos) * stride_s_tok);
            } else {
                __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&r);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    rb[i] = state_seq[static_cast<int64_t>(c0 + i) * stride_s_dim + static_cast<int64_t>(3 + pos) * stride_s_tok];
                }
            }
        }
        return r;
    };
    uint2 n0 = hist_u2(seqlen - 3);
    uint2 n1 = hist_u2(seqlen - 2);
    uint2 n2 = hist_u2(seqlen - 1);
    if (stride_s_dim == 1) {
        *reinterpret_cast<uint2*>(state_seq + c0 + 0 * stride_s_tok) = n0;
        *reinterpret_cast<uint2*>(state_seq + c0 + 1 * stride_s_tok) = n1;
        *reinterpret_cast<uint2*>(state_seq + c0 + 2 * stride_s_tok) = n2;
    } else {
        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&n0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&n1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&n2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat16* dst = state_seq + static_cast<int64_t>(c0 + i) * stride_s_dim;
            dst[0] = b0[i];
            dst[stride_s_tok] = b1[i];
            dst[2 * stride_s_tok] = b2[i];
        }
    }
}

template <int CHUNK>
__global__ void __launch_bounds__(32, 25) bi_gdn_prefill_conv_prep_v11_kernel(BiPrefillConvPtrs p) {
    constexpr int D = 128;
    constexpr int PF = 8;
    const int lane = threadIdx.x & 31;
    const int num_heads = 2 * p.H + p.HV;
    const int head = static_cast<int>(blockIdx.x) % num_heads;
    const int pid = static_cast<int>(blockIdx.x) / num_heads;

    const int qsl0 = p.qsl[0];
    int lo = 0;
    int stride = p.search_stride;
    for (int s = 0; s < p.search_steps; ++s) {
        int idx = lo + lane * stride;
        bool in = idx < p.num_seqs;
        int g = in ? (p.qsl[idx] - qsl0) / CHUNK + idx : 0;
        unsigned ball = __ballot_sync(0xffffffffu, in && (g <= pid));
        lo += (__popc(ball) - 1) * stride;
        stride /= 32;
    }
    const int seq = lo;
    const int seq_start = p.qsl[seq];
    const int chunk = pid - ((seq_start - qsl0) / CHUNK + seq);
    const int seqlen = p.qsl[seq + 1] - seq_start;
    const int row0 = chunk * CHUNK;
    if (row0 >= seqlen) return;

    const int slot = p.cache_idx[static_cast<int64_t>(seq) * p.stride_cidx];
    if (slot < 0 || (p.null_block_id >= 0 && slot == p.null_block_id)) return;
    const bool load_init = p.has_init[static_cast<int64_t>(seq) * p.stride_hinit];
    const int end = (seqlen < row0 + CHUNK) ? seqlen : (row0 + CHUNK);

    const int c0 = head * D + lane * 4;
    const __nv_bfloat16* x_head = p.x + static_cast<int64_t>(seq_start) * p.stride_x_tok + c0;
    __nv_bfloat16* out_head;
    int out_stride;
    if (head < p.H) {
        out_head = p.q + static_cast<int64_t>(seq_start) * (p.H * D) + c0;
        out_stride = p.H * D;
    } else if (head < 2 * p.H) {
        out_head = p.k + static_cast<int64_t>(seq_start) * (p.H * D) + c0 - p.H * D;
        out_stride = p.H * D;
    } else {
        out_head = p.v + static_cast<int64_t>(seq_start) * (p.HV * D) + c0 - 2 * p.H * D;
        out_stride = p.HV * D;
    }
    const int64_t xstep = p.stride_x_tok * 2;
    const int64_t ostep = static_cast<int64_t>(out_stride) * 2;
    const char* x_base = reinterpret_cast<const char*>(x_head);
    const char* x_pf = x_base + static_cast<int64_t>(row0 + PF) * xstep;
    const char* x_pf_end = x_base + static_cast<int64_t>(end) * xstep;
    char* o_cur = reinterpret_cast<char*>(out_head) + static_cast<int64_t>(row0) * ostep;

    // 4 channels x 4 taps as bf16 (packed in uint2 -> only 8 regs for all 16 weights!)
    __nv_bfloat16 w0[4], w1[4], w2[4], w3[4];
    if (p.stride_w_dim == 4 && p.stride_w_k == 1) {
        const int4* wp = reinterpret_cast<const int4*>(p.w + static_cast<int64_t>(c0) * 4);
        int4 raw0 = __ldg(wp + 0);
        int4 raw1 = __ldg(wp + 1);
        const __nv_bfloat16* r0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
        const __nv_bfloat16* r1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
        w0[0] = r0[0]; w1[0] = r0[1]; w2[0] = r0[2]; w3[0] = r0[3];
        w0[1] = r0[4]; w1[1] = r0[5]; w2[1] = r0[6]; w3[1] = r0[7];
        w0[2] = r1[0]; w1[2] = r1[1]; w2[2] = r1[2]; w3[2] = r1[3];
        w0[3] = r1[4]; w1[3] = r1[5]; w2[3] = r1[6]; w3[3] = r1[7];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat16* wr = p.w + static_cast<int64_t>(c0 + i) * p.stride_w_dim;
            w0[i] = __ldg(wr + 0 * p.stride_w_k);
            w1[i] = __ldg(wr + 1 * p.stride_w_k);
            w2[i] = __ldg(wr + 2 * p.stride_w_k);
            w3[i] = __ldg(wr + 3 * p.stride_w_k);
        }
    }

    __nv_bfloat16* state_seq = p.state + static_cast<int64_t>(slot) * p.stride_s_seq;
    auto hist_u2 = [&](int pos) -> uint2 {
        if (pos >= 0) {
            return __ldg(reinterpret_cast<const uint2*>(x_base + static_cast<int64_t>(pos) * xstep));
        }
        uint2 r = {0u, 0u};
        if (load_init) {
            if (p.stride_s_dim == 1) {
                r = *reinterpret_cast<const uint2*>(state_seq + c0 + static_cast<int64_t>(3 + pos) * p.stride_s_tok);
            } else {
                __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&r);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    rb[i] = state_seq[static_cast<int64_t>(c0 + i) * p.stride_s_dim + static_cast<int64_t>(3 + pos) * p.stride_s_tok];
                }
            }
        }
        return r;
    };

    uint2 h0 = hist_u2(row0 - 3);
    uint2 h1 = hist_u2(row0 - 2);
    uint2 h2 = hist_u2(row0 - 1);

    uint2 pf[PF];
    #pragma unroll
    for (int j = 0; j < PF; ++j) {
        const char* addr = x_base + static_cast<int64_t>(row0 + j) * xstep;
        pf[j] = (addr < x_pf_end) ? __ldg(reinterpret_cast<const uint2*>(addr)) : uint2{0u, 0u};
    }

    const bool is_qk = (head < 2 * p.H);
    #pragma unroll 4
    for (int r = row0; r < end; ++r) {
        uint2 raw = pf[0];
        #pragma unroll
        for (int j = 0; j < PF - 1; ++j) pf[j] = pf[j + 1];
        pf[PF - 1] = (x_pf < x_pf_end) ? __ldg(reinterpret_cast<const uint2*>(x_pf)) : uint2{0u, 0u};
        x_pf += xstep;

        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&h0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&h1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&h2);
        const __nv_bfloat16* bc = reinterpret_cast<const __nv_bfloat16*>(&raw);

        uint2 out_u2;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_u2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = __bfloat162float(__hmul(b0[i], w0[i]));
            acc = __fadd_rn(acc, __bfloat162float(__hmul(b1[i], w1[i])));
            acc = __fadd_rn(acc, __bfloat162float(__hmul(b2[i], w2[i])));
            acc = __fadd_rn(acc, __bfloat162float(__hmul(bc[i], w3[i])));
            float silu = _triton_div_full(acc, __fadd_rn(1.0f, _triton_ex2_neg_approx(acc)));
            ob[i] = __float2bfloat16_rn(silu);
        }
        if (is_qk) {
            out_u2 = _l2norm_bf16_vec4_exact(out_u2);
        }
        *reinterpret_cast<uint2*>(o_cur) = out_u2;
        o_cur += ostep;
        h0 = h1;
        h1 = h2;
        h2 = raw;
    }

    if (head >= 2 * p.H) {
        bi_gbeta_epilogue_v11(
            p.a, p.b, p.A_log, p.dt_bias, p.dt_bias_bf16, p.g, p.beta,
            p.stride_a_tok, p.stride_b_tok, p.HV, p.output_g_exp, p.beta_scale,
            head - 2 * p.H, row0, end, static_cast<int64_t>(seq_start), lane
        );
    }
    if (chunk == 0) {
        bi_state_epilogue_v11(
            p.stride_s_dim, p.stride_s_tok, state_seq, c0,
            seqlen, load_init, x_base, xstep
        );
    }
}

template <int CHUNK>
static void launch_bi_prefill_v11(const BiPrefillConvPtrs& p, int num_tokens, cudaStream_t stream) {
    const int num_heads = 2 * p.H + p.HV;
    const int chunks = (num_tokens + CHUNK - 1) / CHUNK + p.num_seqs;
    dim3 grid(static_cast<unsigned int>(num_heads * chunks));
    bi_gdn_prefill_conv_prep_v11_kernel<CHUNK><<<grid, 32, 0, stream>>>(p);
}

void bi_gdn_prefill_conv_prep_v11(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor conv_states,
    torch::Tensor query_start_loc,
    torch::Tensor cache_indices,
    torch::Tensor has_initial_state,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    torch::Tensor g_out,
    torch::Tensor beta_out,
    int64_t num_k_heads,
    int64_t max_seqlen,
    bool output_g_exp,
    double beta_scale,
    int64_t null_block_id
) {
    const int num_seqs = static_cast<int>(query_start_loc.size(0) - 1);
    const int num_tokens = static_cast<int>(x.size(0));
    if (num_seqs <= 0 || num_tokens == 0) return;

    int search_steps = 1;
    int search_stride = 1;
    while (search_stride * 32 < num_seqs) {
        search_stride *= 32;
        ++search_steps;
    }

    BiPrefillConvPtrs p{};
    p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    p.w = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
    p.state = reinterpret_cast<__nv_bfloat16*>(conv_states.data_ptr<at::BFloat16>());
    p.cache_idx = cache_indices.data_ptr<int32_t>();
    p.stride_cidx = cache_indices.stride(0);
    p.has_init = has_initial_state.data_ptr<bool>();
    p.stride_hinit = has_initial_state.stride(0);
    p.qsl = query_start_loc.data_ptr<int32_t>();
    p.a = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>());
    p.b = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>());
    p.A_log = A_log.data_ptr<float>();
    p.dt_bias = dt_bias.data_ptr();
    p.dt_bias_bf16 = (dt_bias.scalar_type() == torch::kBFloat16);
    p.q = reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>());
    p.k = reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<at::BFloat16>());
    p.v = reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<at::BFloat16>());
    p.g = g_out.data_ptr<float>();
    p.beta = beta_out.data_ptr<float>();
    p.num_seqs = num_seqs;
    p.search_steps = search_steps;
    p.search_stride = search_stride;
    p.stride_x_tok = x.stride(0);
    p.stride_w_dim = weight.stride(0);
    p.stride_w_k = weight.stride(1);
    p.stride_s_seq = conv_states.stride(0);
    p.stride_s_dim = conv_states.stride(1);
    p.stride_s_tok = conv_states.stride(2);
    p.stride_a_tok = a.stride(0);
    p.stride_b_tok = b.stride(0);
    p.null_block_id = static_cast<int>(null_block_id);
    p.H = static_cast<int>(num_k_heads);
    p.HV = static_cast<int>(a.size(1));
    p.output_g_exp = output_g_exp;
    p.beta_scale = static_cast<float>(beta_scale);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    if (num_tokens <= 512) {
        launch_bi_prefill_v11<16>(p, num_tokens, stream);
    } else if (num_tokens <= 2048) {
        launch_bi_prefill_v11<32>(p, num_tokens, stream);
    } else {
        launch_bi_prefill_v11<64>(p, num_tokens, stream);
    }
}

"""


@lru_cache(maxsize=1)
def _load_ext():
    return load_bi_extension(
        _EXT_NAME,
        __file__,
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        extra_cuda_cflags=["-O3"],
    )


class GDNBIChunkSharedWorkspace:
    """Device-shared packed scratch buffers + Layer-0 plan buffers for Wave-2.6 GDN."""

    def __init__(self, pool_size: int, hk: int, hv: int, d: int, device: torch.device):
        self.pool_size = pool_size
        self.max_n = max(pool_size, 2048)
        self.hk = hk
        self.hv = hv
        self.d = d
        self.device = device
        max_pack = pool_size * BUF_SLOTS
        # Shared rid -> buf_id & chunk_id tracker (updated once per step on Layer 0!)
        self.rid_to_buf = torch.full((self.max_n,), -1, dtype=torch.int32, device=device)
        self.buf_owner_rid = torch.full((pool_size,), -1, dtype=torch.int32, device=device)
        self.buf_chunk_id = torch.full((pool_size,), -1, dtype=torch.int32, device=device)
        self.buf_h_in_chunk = torch.full((pool_size,), -1, dtype=torch.int32, device=device)
        self.free_cursor = torch.zeros((1,), dtype=torch.int32, device=device)
        # Plan tensors, filled once per step by the first GDN layer and read by the
        # other layers. A step can hold ordinary decode rows and speculative decode
        # rows, which are planned by two calls, so each kind has its own set.
        self.non_spec_plan = self._new_plan(device)
        self.spec_plan = self._new_plan(device)
        # Shared packed scratch tensors (ONE copy for all 30 layers!)
        self.q_pack = torch.zeros((max_pack, hk, d), dtype=torch.bfloat16, device=device)
        self.k_pack = torch.zeros((max_pack, hk, d), dtype=torch.bfloat16, device=device)
        self.v_pack = torch.zeros((max_pack, hv, d), dtype=torch.bfloat16, device=device)
        self.g_pack = torch.ones((max_pack, hv), dtype=torch.float32, device=device)
        self.b_pack = torch.zeros((max_pack, hv), dtype=torch.float32, device=device)
        self.out_pack = torch.empty((max_pack, hv, d), dtype=torch.bfloat16, device=device)
        self.ckpt_tmp = torch.zeros((pool_size, hv, d, d), dtype=torch.float32, device=device)
        # Preallocated workspace for 1-chunk CuTe-DSL Blackwell GDN decode (CUDA-graph safe).
        self.cute_decode_ws = torch.empty(8 * 1024 * 1024, dtype=torch.int8, device=device)
        # Layer-0 cached host metadata for prefill (avoids 30x redundant D2H syncs/step)
        self._prefill_meta_cache = None

    def _new_plan(self, device: torch.device) -> SimpleNamespace:
        plan = SimpleNamespace()
        plan.plan_bid = torch.full((self.max_n,), -1, dtype=torch.int32, device=device)
        plan.plan_bid_i64 = torch.zeros(self.max_n, dtype=torch.int64, device=device)
        plan.plan_r = torch.zeros(self.max_n, dtype=torch.int32, device=device)
        plan.plan_qlen = torch.zeros(self.max_n, dtype=torch.int32, device=device)
        plan.plan_shift = torch.zeros(self.max_n, dtype=torch.int32, device=device)
        plan.plan_gather_flags = torch.zeros(self.max_n, dtype=torch.int32, device=device)
        plan.plan_may_commit = torch.zeros(self.max_n, dtype=torch.int32, device=device)
        plan.plan_pack_cu = torch.zeros(self.max_n + 1, dtype=torch.int64, device=device)
        plan.plan_ckpt_cu = torch.zeros(self.max_n + 1, dtype=torch.int64, device=device)
        plan.plan_ckpt_slot = torch.full((self.max_n,), -1, dtype=torch.int64, device=device)
        return plan

    def reset_tracking(self) -> None:
        self.rid_to_buf.fill_(-1)
        self.buf_owner_rid.fill_(-1)
        self.buf_chunk_id.fill_(-1)
        self.buf_h_in_chunk.fill_(-1)
        self.free_cursor.zero_()

    def host_alloc_or_get_buf(self, rid: int) -> int:
        if rid < 0 or rid >= self.max_n:
            return -1
        bid = int(self.rid_to_buf[rid].item())
        if 0 <= bid < self.pool_size and int(self.buf_owner_rid[bid].item()) == rid:
            return bid
        cur = int(self.free_cursor[0].item())
        bid = cur % self.pool_size
        self.free_cursor[0] = cur + 1
        old_owner = int(self.buf_owner_rid[bid].item())
        if old_owner >= 0:
            self.rid_to_buf[old_owner] = -1
        self.rid_to_buf[rid] = bid
        self.buf_owner_rid[bid] = rid
        self.buf_chunk_id[bid] = -1
        self.buf_h_in_chunk[bid] = -1
        return bid


_SHARED_WS: dict[tuple[int, int, int, int, int], GDNBIChunkSharedWorkspace] = {}


def get_shared_ws(pool_size: int, hk: int, hv: int, d: int, device: torch.device) -> GDNBIChunkSharedWorkspace:
    key = (device.index if device.index is not None else 0, pool_size, hk, hv, d)
    ws = _SHARED_WS.get(key)
    if ws is None:
        ws = GDNBIChunkSharedWorkspace(pool_size, hk, hv, d, device)
        _SHARED_WS[key] = ws
    return ws


class GDNBIChunkLayerState:
    """Per-GDN-layer within-chunk token buffer + cached contiguous h_in_buf."""

    def __init__(self, pool_size: int, hk: int, hv: int, d: int, device: torch.device):
        self.pool_size = pool_size
        self.hk = hk
        self.hv = hv
        self.d = d
        self.k_buf = torch.zeros((pool_size, BUF_SLOTS, hk, d), dtype=torch.bfloat16, device=device)
        self.v_buf = torch.zeros((pool_size, BUF_SLOTS, hv, d), dtype=torch.bfloat16, device=device)
        self.g_buf = torch.ones((pool_size, BUF_SLOTS, hv), dtype=torch.float32, device=device)
        self.b_buf = torch.zeros((pool_size, BUF_SLOTS, hv), dtype=torch.float32, device=device)
        self.h_in_buf = torch.zeros((pool_size, hv, d, d), dtype=torch.float32, device=device)



def _run_bi_decode_chunk_core(
    *,
    q_pack: torch.Tensor,
    k_pack: torch.Tensor,
    v_pack: torch.Tensor,
    g_pack: torch.Tensor,
    b_pack: torch.Tensor,
    h_in_buf: torch.Tensor,
    plan_bid_i64: torch.Tensor,
    plan_pack_cu: torch.Tensor,
    out_pack: torch.Tensor,
    ckpt_tmp: torch.Tensor,
    plan_ckpt_cu: torch.Tensor,
    plan_ckpt_slot: torch.Tensor,
    shared_ws: GDNBIChunkSharedWorkspace,
) -> None:
    if (
        os.environ.get("VLLM_BI_GDN_DECODE_1CHUNK", "1") != "0"
        and torch.cuda.get_device_capability(q_pack.device)[0] == 10
        and q_pack.dtype in (torch.bfloat16, torch.float16)
    ):
        from .gdn_bi_cute_decode import bi_gdn_cute_decode_chunk

        bi_gdn_cute_decode_chunk(
            q=q_pack,
            k=k_pack,
            v=v_pack,
            g=g_pack,
            beta=b_pack,
            initial_state=h_in_buf,
            state_indices=plan_bid_i64,
            cu_seqlens=plan_pack_cu,
            output=out_pack,
            state_checkpoints=ckpt_tmp,
            checkpoint_cu_starts=plan_ckpt_cu,
            checkpoint_state_indices=plan_ckpt_slot,
            checkpoint_every_n_tokens=CHUNK_SIZE,
            workspace=shared_ws.cute_decode_ws,
        )
        return
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk_gdn

    fi_chunk_gdn(
        q=q_pack,
        k=k_pack,
        v=v_pack,
        g=g_pack,
        beta=b_pack,
        initial_state=h_in_buf,
        state_indices=plan_bid_i64,
        output_final_state=False,
        cu_seqlens=plan_pack_cu,
        output=out_pack,
        state_checkpoints=ckpt_tmp,
        checkpoint_cu_starts=plan_ckpt_cu,
        checkpoint_every_n_tokens=CHUNK_SIZE,
        checkpoint_state_indices=plan_ckpt_slot,
        use_cp=False,
        backend="flashinfer",
    )


def bi_gdn_chunk_decode(
    *,
    q_new: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    g_new: torch.Tensor,
    b_new: torch.Tensor,
    ssm_state: torch.Tensor,
    out_dst: torch.Tensor,
    req_idx: torch.Tensor,
    start_pos: torch.Tensor,
    q_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor | None,
    layer_state: GDNBIChunkLayerState,
    shared_ws: GDNBIChunkSharedWorkspace,
    is_first_gdn_layer: bool,
    is_spec: bool,
    max_qlen: int,
    kv_tail: torch.Tensor | None = None,
    gb_tail: torch.Tensor | None = None,
) -> None:
    """Run one Wave-2.6 Chunk-Aligned C=64 TensorCore GDN decode step (CUDA-graph safe!)."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk_gdn

    ext = _load_ext()
    N = req_idx.shape[0]
    if N == 0:
        return
    assert N <= shared_ws.max_n, f"Decode batch N={N} > max_n={shared_ws.max_n}"

    plan = shared_ws.spec_plan if is_spec else shared_ws.non_spec_plan
    plan_bid = plan.plan_bid[:N]
    plan_bid_i64 = plan.plan_bid_i64[:N]
    plan_r = plan.plan_r[:N]
    plan_qlen = plan.plan_qlen[:N]
    plan_shift = plan.plan_shift[:N]
    plan_gather_flags = plan.plan_gather_flags[:N]
    plan_may_commit = plan.plan_may_commit[:N]
    plan_pack_cu = plan.plan_pack_cu[: N + 1]
    plan_ckpt_cu = plan.plan_ckpt_cu[: N + 1]
    plan_ckpt_slot = plan.plan_ckpt_slot[:N]

    if is_first_gdn_layer:
        ext.bi_gdn_plan_decode_v7(
            req_idx,
            start_pos,
            q_start_loc,
            state_indices,
            shared_ws.rid_to_buf,
            shared_ws.buf_owner_rid,
            shared_ws.buf_chunk_id,
            shared_ws.buf_h_in_chunk,
            shared_ws.free_cursor,
            plan_bid,
            plan_bid_i64,
            plan_r,
            plan_qlen,
            plan_shift,
            plan_gather_flags,
            plan_may_commit,
            plan_pack_cu,
            plan_ckpt_cu,
            plan_ckpt_slot,
            is_spec,
        )

    max_pack = min(N, shared_ws.pool_size) * BUF_SLOTS
    q_pack = shared_ws.q_pack[:max_pack]
    k_pack = shared_ws.k_pack[:max_pack]
    v_pack = shared_ws.v_pack[:max_pack]
    g_pack = shared_ws.g_pack[:max_pack]
    b_pack = shared_ws.b_pack[:max_pack]
    out_pack = shared_ws.out_pack[:max_pack]
    ckpt_tmp = shared_ws.ckpt_tmp

    ext.bi_gdn_pack_lazy_gather_v7(
        plan_bid,
        plan_r,
        plan_qlen,
        plan_shift,
        plan_gather_flags,
        q_start_loc,
        plan_pack_cu,
        state_indices,
        num_accepted,
        q_new,
        k_new,
        v_new,
        g_new,
        b_new,
        layer_state.k_buf,
        layer_state.v_buf,
        layer_state.g_buf,
        layer_state.b_buf,
        q_pack,
        k_pack,
        v_pack,
        g_pack,
        b_pack,
        ssm_state,
        layer_state.h_in_buf,
        kv_tail,
        gb_tail,
        is_spec,
    )

    _run_bi_decode_chunk_core(
        q_pack=q_pack,
        k_pack=k_pack,
        v_pack=v_pack,
        g_pack=g_pack,
        b_pack=b_pack,
        h_in_buf=layer_state.h_in_buf,
        plan_bid_i64=plan_bid_i64,
        plan_pack_cu=plan_pack_cu,
        out_pack=out_pack,
        ckpt_tmp=ckpt_tmp,
        plan_ckpt_cu=plan_ckpt_cu,
        plan_ckpt_slot=plan_ckpt_slot,
        shared_ws=shared_ws,
    )

    ext.bi_gdn_unpack_lazy_commit_v8(
        plan_bid,
        plan_r,
        plan_qlen,
        plan_may_commit,
        q_start_loc,
        plan_pack_cu,
        state_indices,
        out_pack,
        out_dst,
        ckpt_tmp,
        ssm_state,
        layer_state.h_in_buf,
        is_spec,
        max_qlen,
    )



def bi_gdn_chunk_decode_fused(
    *,
    conv_output: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    beta_scale: float,
    ssm_state: torch.Tensor,
    out_dst: torch.Tensor,
    req_idx: torch.Tensor,
    start_pos: torch.Tensor,
    q_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor | None,
    layer_state: GDNBIChunkLayerState,
    shared_ws: GDNBIChunkSharedWorkspace,
    is_first_gdn_layer: bool,
    is_spec: bool,
    max_qlen: int,
    kv_tail: torch.Tensor | None = None,
    gb_tail: torch.Tensor | None = None,
) -> None:
    """Fused v8 Chunk-Aligned C=64 TensorCore GDN decode (eliminates fused_post_conv_prep)."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk_gdn

    ext = _load_ext()
    N = req_idx.shape[0]
    if N == 0:
        return
    assert N <= shared_ws.max_n, f"Decode batch N={N} > max_n={shared_ws.max_n}"

    plan = shared_ws.spec_plan if is_spec else shared_ws.non_spec_plan
    plan_bid = plan.plan_bid[:N]
    plan_bid_i64 = plan.plan_bid_i64[:N]
    plan_r = plan.plan_r[:N]
    plan_qlen = plan.plan_qlen[:N]
    plan_shift = plan.plan_shift[:N]
    plan_gather_flags = plan.plan_gather_flags[:N]
    plan_may_commit = plan.plan_may_commit[:N]
    plan_pack_cu = plan.plan_pack_cu[: N + 1]
    plan_ckpt_cu = plan.plan_ckpt_cu[: N + 1]
    plan_ckpt_slot = plan.plan_ckpt_slot[:N]

    if is_first_gdn_layer:
        ext.bi_gdn_plan_decode_v7(
            req_idx,
            start_pos,
            q_start_loc,
            state_indices,
            shared_ws.rid_to_buf,
            shared_ws.buf_owner_rid,
            shared_ws.buf_chunk_id,
            shared_ws.buf_h_in_chunk,
            shared_ws.free_cursor,
            plan_bid,
            plan_bid_i64,
            plan_r,
            plan_qlen,
            plan_shift,
            plan_gather_flags,
            plan_may_commit,
            plan_pack_cu,
            plan_ckpt_cu,
            plan_ckpt_slot,
            is_spec,
        )

    max_pack = min(N, shared_ws.pool_size) * BUF_SLOTS
    q_pack = shared_ws.q_pack[:max_pack]
    k_pack = shared_ws.k_pack[:max_pack]
    v_pack = shared_ws.v_pack[:max_pack]
    g_pack = shared_ws.g_pack[:max_pack]
    b_pack = shared_ws.b_pack[:max_pack]
    out_pack = shared_ws.out_pack[:max_pack]
    ckpt_tmp = shared_ws.ckpt_tmp

    ext.bi_gdn_pack_fused_v8(
        plan_bid,
        plan_r,
        plan_qlen,
        plan_shift,
        plan_gather_flags,
        q_start_loc,
        plan_pack_cu,
        state_indices,
        num_accepted,
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        float(beta_scale),
        layer_state.k_buf,
        layer_state.v_buf,
        layer_state.g_buf,
        layer_state.b_buf,
        q_pack,
        k_pack,
        v_pack,
        g_pack,
        b_pack,
        ssm_state,
        layer_state.h_in_buf,
        kv_tail,
        gb_tail,
        is_spec,
    )

    _run_bi_decode_chunk_core(
        q_pack=q_pack,
        k_pack=k_pack,
        v_pack=v_pack,
        g_pack=g_pack,
        b_pack=b_pack,
        h_in_buf=layer_state.h_in_buf,
        plan_bid_i64=plan_bid_i64,
        plan_pack_cu=plan_pack_cu,
        out_pack=out_pack,
        ckpt_tmp=ckpt_tmp,
        plan_ckpt_cu=plan_ckpt_cu,
        plan_ckpt_slot=plan_ckpt_slot,
        shared_ws=shared_ws,
    )

    ext.bi_gdn_unpack_lazy_commit_v8(
        plan_bid,
        plan_r,
        plan_qlen,
        plan_may_commit,
        q_start_loc,
        plan_pack_cu,
        state_indices,
        out_pack,
        out_dst,
        ckpt_tmp,
        ssm_state,
        layer_state.h_in_buf,
        is_spec,
        max_qlen,
    )

def bi_gdn_chunk_decode_v9(
    *,
    conv_output: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    beta_scale: float,
    z_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    ssm_state: torch.Tensor,
    out_dst: torch.Tensor,
    req_idx: torch.Tensor,
    start_pos: torch.Tensor,
    q_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor | None,
    layer_state: GDNBIChunkLayerState,
    shared_ws: GDNBIChunkSharedWorkspace,
    is_first_gdn_layer: bool,
    is_spec: bool,
    max_qlen: int,
    kv_tail: torch.Tensor | None = None,
    gb_tail: torch.Tensor | None = None,
    gate_sigmoid: bool = False,
) -> None:
    """Full-fused v9 BI GDN decode: conv1d_update + prep + pack -> fi_chunk_gdn -> unpack + RMSNormGated + commit."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk_gdn

    ext = _load_ext()
    N = req_idx.shape[0]
    if N == 0:
        return
    assert N <= shared_ws.max_n, f"Decode batch N={N} > max_n={shared_ws.max_n}"

    plan = shared_ws.spec_plan if is_spec else shared_ws.non_spec_plan
    plan_bid = plan.plan_bid[:N]
    plan_bid_i64 = plan.plan_bid_i64[:N]
    plan_r = plan.plan_r[:N]
    plan_qlen = plan.plan_qlen[:N]
    plan_shift = plan.plan_shift[:N]
    plan_gather_flags = plan.plan_gather_flags[:N]
    plan_may_commit = plan.plan_may_commit[:N]
    plan_pack_cu = plan.plan_pack_cu[: N + 1]
    plan_ckpt_cu = plan.plan_ckpt_cu[: N + 1]
    plan_ckpt_slot = plan.plan_ckpt_slot[:N]

    if is_first_gdn_layer:
        ext.bi_gdn_plan_decode_v7(
            req_idx,
            start_pos,
            q_start_loc,
            state_indices,
            shared_ws.rid_to_buf,
            shared_ws.buf_owner_rid,
            shared_ws.buf_chunk_id,
            shared_ws.buf_h_in_chunk,
            shared_ws.free_cursor,
            plan_bid,
            plan_bid_i64,
            plan_r,
            plan_qlen,
            plan_shift,
            plan_gather_flags,
            plan_may_commit,
            plan_pack_cu,
            plan_ckpt_cu,
            plan_ckpt_slot,
            is_spec,
        )

    max_pack = min(N, shared_ws.pool_size) * BUF_SLOTS
    q_pack = shared_ws.q_pack[:max_pack]
    k_pack = shared_ws.k_pack[:max_pack]
    v_pack = shared_ws.v_pack[:max_pack]
    g_pack = shared_ws.g_pack[:max_pack]
    b_pack = shared_ws.b_pack[:max_pack]
    out_pack = shared_ws.out_pack[:max_pack]
    ckpt_tmp = shared_ws.ckpt_tmp

    ext.bi_gdn_pack_fused_v8(
        plan_bid,
        plan_r,
        plan_qlen,
        plan_shift,
        plan_gather_flags,
        q_start_loc,
        plan_pack_cu,
        state_indices,
        num_accepted,
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        float(beta_scale),
        layer_state.k_buf,
        layer_state.v_buf,
        layer_state.g_buf,
        layer_state.b_buf,
        q_pack,
        k_pack,
        v_pack,
        g_pack,
        b_pack,
        ssm_state,
        layer_state.h_in_buf,
        kv_tail,
        gb_tail,
        is_spec,
    )

    _run_bi_decode_chunk_core(
        q_pack=q_pack,
        k_pack=k_pack,
        v_pack=v_pack,
        g_pack=g_pack,
        b_pack=b_pack,
        h_in_buf=layer_state.h_in_buf,
        plan_bid_i64=plan_bid_i64,
        plan_pack_cu=plan_pack_cu,
        out_pack=out_pack,
        ckpt_tmp=ckpt_tmp,
        plan_ckpt_cu=plan_ckpt_cu,
        plan_ckpt_slot=plan_ckpt_slot,
        shared_ws=shared_ws,
    )

    ext.bi_gdn_unpack_norm_v9(
        plan_bid,
        plan_r,
        plan_qlen,
        plan_may_commit,
        q_start_loc,
        plan_pack_cu,
        state_indices,
        out_pack,
        z_gate,
        norm_weight,
        float(norm_eps),
        out_dst,
        ckpt_tmp,
        ssm_state,
        layer_state.h_in_buf,
        is_spec,
        max_qlen,
        gate_sigmoid,
    )


def bi_gdn_chunk_prefill(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    out_dst: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    req_idx: torch.Tensor,
    start_pos: torch.Tensor,
    layer_state: GDNBIChunkLayerState,
    shared_ws: GDNBIChunkSharedWorkspace,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_state_indices: torch.Tensor | None = None,
    is_first_gdn_layer: bool = False,
    kv_tail: torch.Tensor | None = None,
    gb_tail: torch.Tensor | None = None,
) -> None:
    """Chunk-aligned C=64 TensorCore GDN prefill (eager, supports full/partial/chunked)."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk_gdn

    dev = q.device
    N = int(cu_seqlens.shape[0]) - 1
    if N == 0:
        return
    _meta_key = (
        N,
        cu_seqlens.data_ptr(),
        start_pos.data_ptr(),
        req_idx.data_ptr(),
        state_indices.data_ptr(),
        0 if has_initial_state is None else has_initial_state.data_ptr(),
        0 if checkpoint_cu_starts is None else checkpoint_cu_starts.data_ptr(),
    )
    _cached = shared_ws._prefill_meta_cache
    if (not is_first_gdn_layer) and _cached is not None and _cached[0] == _meta_key:
        _, _cu_c, _sp_c, _rid_c, _sidx_c, _hi_c, _ql_c, _r0_c, _bid_c, _seq0_no_ckpt = _cached
        cu_cpu = list(_cu_c)
        sp_cpu = list(_sp_c)
        rid_cpu = list(_rid_c)
        sidx_cpu = list(_sidx_c)
        has_init_cpu = list(_hi_c)
        q_lens = list(_ql_c)
        r0_list = list(_r0_c)
        bid_list = list(_bid_c)
        seq0_no_ckpt = _seq0_no_ckpt
    else:
        cu_cpu = cu_seqlens.cpu().tolist()
        sp_cpu = start_pos[:N].cpu().tolist()
        rid_cpu = req_idx[:N].cpu().tolist()
        sidx_cpu = state_indices[:N].cpu().tolist()
        has_init_cpu = (
            has_initial_state[:N].cpu().tolist()
            if has_initial_state is not None
            else [False] * N
        )
        q_lens = [cu_cpu[i + 1] - cu_cpu[i] for i in range(N)]
        r0_list = [sp % CHUNK_SIZE for sp in sp_cpu]
        bid_list = [shared_ws.host_alloc_or_get_buf(int(rid)) for rid in rid_cpu]
        seq0_no_ckpt = (
            state_checkpoints is None
            or (
                r0_list[0] > 0
                and all(r0 == 0 for r0 in r0_list[1:])
                and checkpoint_cu_starts is not None
                and checkpoint_cu_starts.numel() >= 2
                and int(checkpoint_cu_starts[1].item()) == int(checkpoint_cu_starts[0].item())
            )
        )
        shared_ws._prefill_meta_cache = (
            _meta_key,
            tuple(cu_cpu),
            tuple(sp_cpu),
            tuple(rid_cpu),
            tuple(sidx_cpu),
            tuple(has_init_cpu),
            tuple(q_lens),
            tuple(r0_list),
            tuple(bid_list),
            seq0_no_ckpt,
        )

    _init_overrides: dict[int, torch.Tensor] = {}

    def _gather_init(indices_cpu: list[int], flags_cpu: list[bool]) -> torch.Tensor:
        out = torch.zeros(
            (len(indices_cpu), layer_state.hv, layer_state.d, layer_state.d),
            dtype=torch.float32,
            device=dev,
        )
        for i, (sidx, flg) in enumerate(zip(indices_cpu, flags_cpu)):
            if i in _init_overrides:
                out[i].copy_(_init_overrides[i])
            elif flg and sidx >= 0:
                out[i].copy_(ssm_state[sidx].float())
        return out

    # Zero-Copy First-Chunk Peel for chunked prefill when only seq 0 starts mid-chunk (r0 > 0).
    # Instead of copying the entire 8K batch via 10-15 torch.cat calls, process ONLY seq 0's
    # first <=64-token chunk, then slice q/k/v/g/beta/out_dst with zero-copy views so all
    # remaining tokens hit Fast Path 1 / 2 / 2.5 directly!
    if (
        r0_list[0] > 0
        and all(r0 == 0 for r0 in r0_list[1:])
        and seq0_no_ckpt
    ):
        r0 = r0_list[0]
        ql0 = q_lens[0]
        bid0 = bid_list[0]
        sidx0 = sidx_cpu[0]
        hk = layer_state.hk
        h0_init = _gather_init([sidx0], [has_init_cpu[0]])
        cut = min(CHUNK_SIZE - r0, ql0)
        if kv_tail is not None and gb_tail is not None and has_init_cpu[0] and sidx0 >= 0:
            k_hist = kv_tail[sidx0, :r0, :hk]
            v_hist = kv_tail[sidx0, :r0, hk:]
            g_hist = gb_tail[sidx0, :r0, 0]
            b_hist = gb_tail[sidx0, :r0, 1]
        else:
            assert 0 <= bid0 < layer_state.pool_size
            k_hist = layer_state.k_buf[bid0, :r0]
            v_hist = layer_state.v_buf[bid0, :r0]
            g_hist = layer_state.g_buf[bid0, :r0]
            b_hist = layer_state.b_buf[bid0, :r0]
        q_c0 = torch.cat(
            [torch.zeros((r0, hk, layer_state.d), dtype=q.dtype, device=dev), q[:cut]],
            dim=0,
        )
        k_c0 = torch.cat([k_hist, k[:cut]], dim=0)
        v_c0 = torch.cat([v_hist, v[:cut]], dim=0)
        g_c0 = torch.cat([g_hist, g[:cut]], dim=0)
        b_c0 = torch.cat([b_hist, beta[:cut]], dim=0)
        cu_c0 = torch.tensor([0, r0 + cut], dtype=torch.int64, device=dev)
        if r0 + cut == CHUNK_SIZE:
            out_c0, h_c0 = fi_chunk_gdn(
                q=q_c0,
                k=k_c0,
                v=v_c0,
                g=g_c0,
                beta=b_c0,
                initial_state=h0_init,
                output_final_state=True,
                cu_seqlens=cu_c0,
                use_cp=False,
                backend="flashinfer",
            )
            out_dst[:cut].copy_(out_c0[r0:CHUNK_SIZE])
            if cut == ql0:
                if sidx0 >= 0:
                    ssm_state[sidx0].copy_(h_c0[0].to(ssm_state.dtype))
                if is_first_gdn_layer and 0 <= bid0 < shared_ws.pool_size:
                    shared_ws.buf_chunk_id[bid0] = (sp_cpu[0] + ql0) // CHUNK_SIZE
                    shared_ws.buf_h_in_chunk[bid0] = -1
                if N == 1:
                    return
                q, k, v, g, beta, out_dst = (
                    q[cut:], k[cut:], v[cut:], g[cut:], beta[cut:], out_dst[cut:]
                )
                state_indices = state_indices[1:]
                if checkpoint_cu_starts is not None:
                    checkpoint_cu_starts = checkpoint_cu_starts[1:]
                N -= 1
                cu_cpu = [c - cut for c in cu_cpu[1:]]
                cu_seqlens = torch.tensor(cu_cpu, dtype=cu_seqlens.dtype, device=dev)
                sp_cpu = sp_cpu[1:]
                rid_cpu = rid_cpu[1:]
                sidx_cpu = sidx_cpu[1:]
                has_init_cpu = has_init_cpu[1:]
                q_lens = q_lens[1:]
                r0_list = r0_list[1:]
                bid_list = bid_list[1:]
            else:
                _init_overrides[0] = h_c0[0]
                q, k, v, g, beta, out_dst = (
                    q[cut:], k[cut:], v[cut:], g[cut:], beta[cut:], out_dst[cut:]
                )
                cu_cpu = [0] + [c - cut for c in cu_cpu[1:]]
                cu_seqlens = torch.tensor(cu_cpu, dtype=cu_seqlens.dtype, device=dev)
                sp_cpu[0] += cut
                q_lens[0] -= cut
                r0_list[0] = 0
                has_init_cpu[0] = True
        else:
            # r0 + ql0 < CHUNK_SIZE: seq 0 stays within the same open chunk
            out_c0 = fi_chunk_gdn(
                q=q_c0,
                k=k_c0,
                v=v_c0,
                g=g_c0,
                beta=b_c0,
                initial_state=h0_init,
                output_final_state=False,
                cu_seqlens=cu_c0,
                use_cp=False,
                backend="flashinfer",
            )
            out_dst[:cut].copy_(out_c0[r0 : r0 + cut])
            if sidx0 >= 0:
                ssm_state[sidx0].copy_(h0_init[0].to(ssm_state.dtype))
            if 0 <= bid0 < layer_state.pool_size:
                layer_state.k_buf[bid0, : r0 + cut].copy_(k_c0)
                layer_state.v_buf[bid0, : r0 + cut].copy_(v_c0)
                layer_state.g_buf[bid0, : r0 + cut].copy_(g_c0)
                layer_state.b_buf[bid0, : r0 + cut].copy_(b_c0)
                layer_state.h_in_buf[bid0].copy_(h0_init[0])
            if kv_tail is not None and gb_tail is not None and sidx0 >= 0:
                kv_tail[sidx0, : r0 + cut, :hk].copy_(k_c0)
                kv_tail[sidx0, : r0 + cut, hk:].copy_(v_c0)
                gb_tail[sidx0, : r0 + cut, 0].copy_(g_c0)
                gb_tail[sidx0, : r0 + cut, 1].copy_(b_c0)
            if is_first_gdn_layer and 0 <= bid0 < shared_ws.pool_size:
                shared_ws.buf_chunk_id[bid0] = sp_cpu[0] // CHUNK_SIZE
                shared_ws.buf_h_in_chunk[bid0] = sp_cpu[0] // CHUNK_SIZE
            if N == 1:
                return
            q, k, v, g, beta, out_dst = (
                q[cut:], k[cut:], v[cut:], g[cut:], beta[cut:], out_dst[cut:]
            )
            state_indices = state_indices[1:]
            if checkpoint_cu_starts is not None:
                checkpoint_cu_starts = checkpoint_cu_starts[1:]
            N -= 1
            cu_cpu = [c - cut for c in cu_cpu[1:]]
            cu_seqlens = torch.tensor(cu_cpu, dtype=cu_seqlens.dtype, device=dev)
            sp_cpu = sp_cpu[1:]
            rid_cpu = rid_cpu[1:]
            sidx_cpu = sidx_cpu[1:]
            has_init_cpu = has_init_cpu[1:]
            q_lens = q_lens[1:]
            r0_list = r0_list[1:]
            bid_list = bid_list[1:]

    # Fast Path 1: All sequences aligned to chunk boundary (r0 == 0) and exact multiples of 64!
    if all(r0 == 0 and (ql % CHUNK_SIZE == 0) for r0, ql in zip(r0_list, q_lens)):
        init_st = _gather_init(sidx_cpu, has_init_cpu)
        _, final_st = fi_chunk_gdn(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=init_st,
            output_final_state=True,
            cu_seqlens=cu_seqlens.to(torch.int64),
            output=out_dst,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            checkpoint_state_indices=checkpoint_state_indices,
            use_cp=False,
            backend="flashinfer",
        )
        idx_t = state_indices[:N].to(torch.long)
        ssm_state.index_copy_(0, idx_t, final_st.to(ssm_state.dtype))
        if is_first_gdn_layer:
            for i in range(N):
                bid = bid_list[i]
                if 0 <= bid < shared_ws.pool_size:
                    shared_ws.buf_chunk_id[bid] = (sp_cpu[i] + q_lens[i]) // CHUNK_SIZE
                    shared_ws.buf_h_in_chunk[bid] = -1
        return

    # Fast Path 2: All sequences aligned (r0 == 0), all len < 64 (short prompts)
    if (
        state_checkpoints is None
        and all(r0 == 0 and ql < CHUNK_SIZE for r0, ql in zip(r0_list, q_lens))
    ):
        init_st = _gather_init(sidx_cpu, has_init_cpu)
        fi_chunk_gdn(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=init_st,
            output_final_state=False,
            cu_seqlens=cu_seqlens.to(torch.int64),
            output=out_dst,
            use_cp=False,
            backend="flashinfer",
        )
        idx_t = state_indices[:N].to(torch.long)
        ssm_state.index_copy_(0, idx_t, init_st.to(ssm_state.dtype))
        for i in range(N):
            bid = bid_list[i]
            ql = q_lens[i]
            st = cu_cpu[i]
            sidx = sidx_cpu[i]
            if 0 <= bid < layer_state.pool_size:
                if ql > 0:
                    layer_state.k_buf[bid, :ql].copy_(k[st : st + ql])
                    layer_state.v_buf[bid, :ql].copy_(v[st : st + ql])
                    layer_state.g_buf[bid, :ql].copy_(g[st : st + ql])
                    layer_state.b_buf[bid, :ql].copy_(beta[st : st + ql])
                layer_state.h_in_buf[bid].copy_(init_st[i])
            if kv_tail is not None and gb_tail is not None and sidx >= 0 and ql > 0:
                hk = layer_state.hk
                kv_tail[sidx, :ql, :hk].copy_(k[st : st + ql])
                kv_tail[sidx, :ql, hk:].copy_(v[st : st + ql])
                gb_tail[sidx, :ql, 0].copy_(g[st : st + ql])
                gb_tail[sidx, :ql, 1].copy_(beta[st : st + ql])
        if is_first_gdn_layer:
            for i in range(N):
                bid = bid_list[i]
                if 0 <= bid < shared_ws.pool_size:
                    shared_ws.buf_chunk_id[bid] = sp_cpu[i] // CHUNK_SIZE
                    shared_ws.buf_h_in_chunk[bid] = sp_cpu[i] // CHUNK_SIZE
        return

    # Fast Path 2.5: All sequences aligned (r0 == 0), mixed full + tail (<64) in ONE single fi_chunk_gdn pass!
    # Eliminates all 10 torch.cat copies and the second fi_chunk_gdn kernel launch.
    _can_single_pass = False
    _ck_cu_cpu = None
    _ck_idx_cpu = None
    if all(r0 == 0 for r0 in r0_list):
        if state_checkpoints is None:
            _can_single_pass = True
        elif (
            checkpoint_every_n_tokens == CHUNK_SIZE
            and checkpoint_cu_starts is not None
            and checkpoint_state_indices is not None
        ):
            _ck_cu_cpu = checkpoint_cu_starts[: N + 1].cpu().tolist()
            _ck_idx_cpu = checkpoint_state_indices.cpu().tolist()
            _can_single_pass = all(
                (_ck_cu_cpu[i + 1] - _ck_cu_cpu[i] >= q_lens[i] // CHUNK_SIZE)
                and (
                    q_lens[i] < CHUNK_SIZE
                    or _ck_idx_cpu[_ck_cu_cpu[i] + (q_lens[i] // CHUNK_SIZE) - 1] >= 0
                )
                for i in range(N)
            )
    if _can_single_pass:
        init_st = _gather_init(sidx_cpu, has_init_cpu)
        full_lens = [(ql // CHUNK_SIZE) * CHUNK_SIZE for ql in q_lens]
        tail_lens = [ql % CHUNK_SIZE for ql in q_lens]
        if state_checkpoints is None:
            # Capture the LAST full-chunk state of each sequence into h_buf[:N].
            # Earlier full chunks write to per-sequence sink slot (N + i) because
            # FlashInfer CuTe-DSL does NOT skip negative checkpoint indices!
            need_sink = any((fl // CHUNK_SIZE) > 1 for fl in full_lens)
            h_buf = torch.empty(
                (2 * N if need_sink else N, layer_state.hv, layer_state.d, layer_state.d),
                dtype=torch.float32,
                device=dev,
            )
            h_buf[:N].copy_(init_st)
            ck_cu = [0]
            ck_idx: list[int] = []
            for i in range(N):
                n_fc = full_lens[i] // CHUNK_SIZE
                ck_cu.append(ck_cu[-1] + n_fc)
                if n_fc > 0:
                    if n_fc > 1:
                        ck_idx.extend([N + i] * (n_fc - 1))
                    ck_idx.append(i)
            fi_chunk_gdn(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=init_st,
                output_final_state=False,
                cu_seqlens=cu_seqlens.to(torch.int64),
                output=out_dst,
                state_checkpoints=h_buf,
                checkpoint_cu_starts=torch.tensor(ck_cu, dtype=torch.int32, device=dev),
                checkpoint_every_n_tokens=CHUNK_SIZE,
                checkpoint_state_indices=torch.tensor(ck_idx, dtype=torch.int32, device=dev),
                use_cp=False,
                backend="flashinfer",
            )
            h_after_full = h_buf[:N]
        else:
            fi_chunk_gdn(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=init_st,
                output_final_state=False,
                cu_seqlens=cu_seqlens.to(torch.int64),
                output=out_dst,
                state_checkpoints=state_checkpoints,
                checkpoint_cu_starts=checkpoint_cu_starts,
                checkpoint_every_n_tokens=checkpoint_every_n_tokens,
                checkpoint_state_indices=checkpoint_state_indices,
                use_cp=False,
                backend="flashinfer",
            )
            h_after_full = init_st.clone()
            ck_cu_cpu = _ck_cu_cpu
            ck_idx_cpu = _ck_idx_cpu
            for i in range(N):
                n_fc = full_lens[i] // CHUNK_SIZE
                if n_fc > 0:
                    pos_ck = ck_cu_cpu[i] + n_fc - 1
                    slot_ck = ck_idx_cpu[pos_ck]
                    if slot_ck >= 0:
                        h_after_full[i].copy_(state_checkpoints[slot_ck].float())

        idx_t = state_indices[:N].to(torch.long)
        ssm_state.index_copy_(0, idx_t, h_after_full.to(ssm_state.dtype))
        hk = layer_state.hk
        for i in range(N):
            bid = bid_list[i]
            tl = tail_lens[i]
            sidx = sidx_cpu[i]
            if tl > 0:
                st = cu_cpu[i] + full_lens[i]
                if 0 <= bid < layer_state.pool_size:
                    layer_state.k_buf[bid, :tl].copy_(k[st : st + tl])
                    layer_state.v_buf[bid, :tl].copy_(v[st : st + tl])
                    layer_state.g_buf[bid, :tl].copy_(g[st : st + tl])
                    layer_state.b_buf[bid, :tl].copy_(beta[st : st + tl])
                if kv_tail is not None and gb_tail is not None and sidx >= 0:
                    kv_tail[sidx, :tl, :hk].copy_(k[st : st + tl])
                    kv_tail[sidx, :tl, hk:].copy_(v[st : st + tl])
                    gb_tail[sidx, :tl, 0].copy_(g[st : st + tl])
                    gb_tail[sidx, :tl, 1].copy_(beta[st : st + tl])
            if 0 <= bid < layer_state.pool_size:
                layer_state.h_in_buf[bid].copy_(h_after_full[i])
        if is_first_gdn_layer:
            for i in range(N):
                bid = bid_list[i]
                if 0 <= bid < shared_ws.pool_size:
                    shared_ws.buf_chunk_id[bid] = (sp_cpu[i] + q_lens[i]) // CHUNK_SIZE
                    shared_ws.buf_h_in_chunk[bid] = (sp_cpu[i] + q_lens[i]) // CHUNK_SIZE
        return

    # General Path 3: Mixed full chunks + tail (<64) + optional unaligned chunked prefill (r0 > 0)
    if any(r0 > 0 for r0 in r0_list):
        q_parts, k_parts, v_parts, g_parts, b_parts = [], [], [], [], []
        comb_lens = []
        for i in range(N):
            r0 = r0_list[i]
            st, en = cu_cpu[i], cu_cpu[i + 1]
            bid = bid_list[i]
            if r0 > 0:
                q_parts.append(torch.zeros((r0, layer_state.hk, layer_state.d), dtype=q.dtype, device=dev))
                sidx = sidx_cpu[i]
                if kv_tail is not None and gb_tail is not None and has_init_cpu[i] and sidx >= 0:
                    hk = layer_state.hk
                    k_parts.append(kv_tail[sidx, :r0, :hk])
                    v_parts.append(kv_tail[sidx, :r0, hk:])
                    g_parts.append(gb_tail[sidx, :r0, 0])
                    b_parts.append(gb_tail[sidx, :r0, 1])
                else:
                    assert 0 <= bid < layer_state.pool_size
                    k_parts.append(layer_state.k_buf[bid, :r0])
                    v_parts.append(layer_state.v_buf[bid, :r0])
                    g_parts.append(layer_state.g_buf[bid, :r0])
                    b_parts.append(layer_state.b_buf[bid, :r0])
            q_parts.append(q[st:en])
            k_parts.append(k[st:en])
            v_parts.append(v[st:en])
            g_parts.append(g[st:en])
            b_parts.append(beta[st:en])
            comb_lens.append(r0 + q_lens[i])
        q_all = torch.cat(q_parts, dim=0)
        k_all = torch.cat(k_parts, dim=0)
        v_all = torch.cat(v_parts, dim=0)
        g_all = torch.cat(g_parts, dim=0)
        b_all = torch.cat(b_parts, dim=0)
        comb_cu = [0]
        for L in comb_lens:
            comb_cu.append(comb_cu[-1] + L)
    else:
        q_all, k_all, v_all, g_all, b_all = q, k, v, g, beta
        comb_lens = q_lens
        comb_cu = cu_cpu

    full_lens = [(L // CHUNK_SIZE) * CHUNK_SIZE for L in comb_lens]
    tail_lens = [L % CHUNK_SIZE for L in comb_lens]
    init_st = _gather_init(sidx_cpu, has_init_cpu)

    if any(fl > 0 for fl in full_lens):
        if all(tl == 0 for tl in tail_lens):
            fq, fk, fv, fg, fb = q_all, k_all, v_all, g_all, b_all
            f_cu_list = comb_cu
        else:
            fq_l, fk_l, fv_l, fg_l, fb_l = [], [], [], [], []
            f_cu_list = [0]
            for i in range(N):
                fl = full_lens[i]
                if fl > 0:
                    st = comb_cu[i]
                    fq_l.append(q_all[st : st + fl])
                    fk_l.append(k_all[st : st + fl])
                    fv_l.append(v_all[st : st + fl])
                    fg_l.append(g_all[st : st + fl])
                    fb_l.append(b_all[st : st + fl])
                f_cu_list.append(f_cu_list[-1] + fl)
            fq = torch.cat(fq_l, dim=0)
            fk = torch.cat(fk_l, dim=0)
            fv = torch.cat(fv_l, dim=0)
            fg = torch.cat(fg_l, dim=0)
            fb = torch.cat(fb_l, dim=0)

        f_cu = torch.tensor(f_cu_list, dtype=torch.int64, device=dev)
        f_out, h_after_full = fi_chunk_gdn(
            q=fq,
            k=fk,
            v=fv,
            g=fg,
            beta=fb,
            initial_state=init_st,
            output_final_state=True,
            cu_seqlens=f_cu,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            checkpoint_state_indices=checkpoint_state_indices,
            use_cp=False,
            backend="flashinfer",
        )
        for i in range(N):
            fl = full_lens[i]
            r0 = r0_list[i]
            if fl > r0:
                valid = fl - r0
                out_dst[cu_cpu[i] : cu_cpu[i] + valid].copy_(
                    f_out[f_cu_list[i] + r0 : f_cu_list[i] + fl]
                )
        for i in range(N):
            if full_lens[i] == 0:
                h_after_full[i].copy_(init_st[i])
        idx_t = state_indices[:N].to(torch.long)
        ssm_state.index_copy_(0, idx_t, h_after_full.to(ssm_state.dtype))
    else:
        h_after_full = init_st
        idx_t = state_indices[:N].to(torch.long)
        ssm_state.index_copy_(0, idx_t, h_after_full.to(ssm_state.dtype))

    tail_reqs = [i for i in range(N) if tail_lens[i] > 0]
    if tail_reqs:
        tq_l, tk_l, tv_l, tg_l, tb_l = [], [], [], [], []
        t_cu_list = [0]
        t_h_list = []
        for i in tail_reqs:
            tl = tail_lens[i]
            st = comb_cu[i] + full_lens[i]
            tq_l.append(q_all[st : st + tl])
            tk_l.append(k_all[st : st + tl])
            tv_l.append(v_all[st : st + tl])
            tg_l.append(g_all[st : st + tl])
            tb_l.append(b_all[st : st + tl])
            t_cu_list.append(t_cu_list[-1] + tl)
            t_h_list.append(h_after_full[i])
            bid = bid_list[i]
            sidx = sidx_cpu[i]
            if 0 <= bid < layer_state.pool_size:
                layer_state.k_buf[bid, :tl].copy_(k_all[st : st + tl])
                layer_state.v_buf[bid, :tl].copy_(v_all[st : st + tl])
                layer_state.g_buf[bid, :tl].copy_(g_all[st : st + tl])
                layer_state.b_buf[bid, :tl].copy_(b_all[st : st + tl])
            if kv_tail is not None and gb_tail is not None and sidx >= 0:
                hk = layer_state.hk
                kv_tail[sidx, :tl, :hk].copy_(k_all[st : st + tl])
                kv_tail[sidx, :tl, hk:].copy_(v_all[st : st + tl])
                gb_tail[sidx, :tl, 0].copy_(g_all[st : st + tl])
                gb_tail[sidx, :tl, 1].copy_(b_all[st : st + tl])

        t_cu = torch.tensor(t_cu_list, dtype=torch.int64, device=dev)
        t_h = torch.stack(t_h_list, dim=0).contiguous()
        t_out = fi_chunk_gdn(
            q=torch.cat(tq_l, dim=0),
            k=torch.cat(tk_l, dim=0),
            v=torch.cat(tv_l, dim=0),
            g=torch.cat(tg_l, dim=0),
            beta=torch.cat(tb_l, dim=0),
            initial_state=t_h,
            output_final_state=False,
            cu_seqlens=t_cu,
            use_cp=False,
            backend="flashinfer",
        )
        for idx_tr, i in enumerate(tail_reqs):
            r0 = r0_list[i]
            fl = full_lens[i]
            tl = tail_lens[i]
            skip = max(0, r0 - fl)
            dst_off = cu_cpu[i] + max(0, fl - r0)
            valid = tl - skip
            if valid > 0:
                out_dst[dst_off : dst_off + valid].copy_(
                    t_out[t_cu_list[idx_tr] + skip : t_cu_list[idx_tr] + tl]
                )

    for i in range(N):
        bid = bid_list[i]
        if 0 <= bid < layer_state.pool_size:
            layer_state.h_in_buf[bid].copy_(h_after_full[i])
    if is_first_gdn_layer:
        for i in range(N):
            bid = bid_list[i]
            if 0 <= bid < shared_ws.pool_size:
                shared_ws.buf_chunk_id[bid] = (sp_cpu[i] + q_lens[i]) // CHUNK_SIZE
