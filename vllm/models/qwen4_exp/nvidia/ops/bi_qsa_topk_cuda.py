"""Batch-invariant 0-workspace deterministic QSA top-k CUDA kernel (v3).

Optimizations over v2 (100% 0-bit identical output):
- Parallel 256-thread reverse inclusive prefix sum over the 256-bin radix
  histogram (eliminates the serial 256-iteration thread-0 loop x4 passes!).
- SMEM key cache (`s_keys[2048]`, 8 KB) for `vis <= 2048` (up to 32K context):
  loads logits from global memory ONCE instead of 5x!
- Retains single-pass warp-ballot ascending collection + zero workspace.
"""

from __future__ import annotations

import fcntl
import importlib.util
import os
import tempfile
from pathlib import Path

import torch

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
    __shared__ uint32_t s_eq_needed;
    __shared__ uint32_t s_written;
    __shared__ uint32_t s_eq_seen;

    const bool use_smem = (vis <= SMEM_CACHE_MAX);
    const int32_t vis4 = vis & ~3;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u);

    if (use_smem) {
        if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row_logits);
            for (int c4 = tid; c4 < (vis4 >> 2); c4 += THREADS) {
                float4 fv = row4[c4];
                int base = c4 << 2;
                s_keys[base + 0] = float_to_ordered_u32(fv.x);
                s_keys[base + 1] = float_to_ordered_u32(fv.y);
                s_keys[base + 2] = float_to_ordered_u32(fv.z);
                s_keys[base + 3] = float_to_ordered_u32(fv.w);
            }
            for (int c = vis4 + tid; c < vis; c += THREADS) {
                s_keys[c] = float_to_ordered_u32(row_logits[c]);
            }
        } else {
            for (int c = tid; c < vis; c += THREADS) {
                s_keys[c] = float_to_ordered_u32(row_logits[c]);
            }
        }
    }

    if (tid == 0) {
        s_prefix_val = 0u;
        s_remaining = static_cast<uint32_t>(K);
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        const uint32_t prefix_val = s_prefix_val;
        const uint32_t rem = s_remaining;

        s_hist[tid] = 0u;
        __syncthreads();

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

        if (use_smem) {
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

        // Parallel 256-thread reverse inclusive prefix sum over s_hist[255..0]!
        // Thread `tid` owns bucket `b = 255 - tid`.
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
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix_val;
    if (tid == 0) {
        s_eq_needed = s_remaining;
        s_written = 0u;
        s_eq_seen = 0u;
    }
    __syncthreads();

    const uint32_t eq_needed = s_eq_needed;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    for (int base = 0; base < vis; base += THREADS) {
        const uint32_t cur_eq_seen = s_eq_seen;
        const uint32_t cur_written = s_written;
        const int c = base + tid;
        int is_gt = 0, is_eq = 0;
        if (c < vis) {
            uint32_t key = use_smem ? s_keys[c] : float_to_ordered_u32(row_logits[c]);
            is_gt = (key > thresh) ? 1 : 0;
            is_eq = (key == thresh) ? 1 : 0;
        }
        uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        uint32_t eq_in_warp = __popc(eq_ballot & lane_mask_lt);
        if (lane == 0) s_warp_eq[warp] = __popc(eq_ballot);
        __syncthreads();

        uint32_t eq_warp_base = cur_eq_seen;
        for (int w = 0; w < warp; ++w) eq_warp_base += s_warp_eq[w];
        uint32_t eq_rank = eq_warp_base + eq_in_warp;
        int take = is_gt | ((is_eq && eq_rank < eq_needed) ? 1 : 0);

        uint32_t tk_ballot = __ballot_sync(0xffffffffu, take);
        uint32_t tk_in_warp = __popc(tk_ballot & lane_mask_lt);
        if (lane == 0) s_warp_tk[warp] = __popc(tk_ballot);
        __syncthreads();

        if (take) {
            uint32_t tk_warp_base = cur_written;
            for (int w = 0; w < warp; ++w) tk_warp_base += s_warp_tk[w];
            uint32_t pos = tk_warp_base + tk_in_warp;
            if (pos < static_cast<uint32_t>(K)) out_row[pos] = c;
        }
        if (tid == 0) {
            uint32_t tot_tk = 0u, tot_eq = 0u;
            for (int w = 0; w < NUM_WARPS; ++w) {
                tot_tk += s_warp_tk[w];
                tot_eq += s_warp_eq[w];
            }
            s_written += tot_tk;
            s_eq_seen += tot_eq;
        }
        __syncthreads();
        if (s_written >= static_cast<uint32_t>(K)) break;
    }
    const uint32_t final_written = s_written;
    if (final_written < static_cast<uint32_t>(K)) {
        for (uint32_t i = final_written + tid; i < static_cast<uint32_t>(K); i += THREADS) {
            out_row[i] = -1;
        }
    }
}

void bi_qsa_topk_cuda(
    torch::Tensor logits,
    torch::Tensor visible_blocks,
    int64_t block_topk,
    torch::Tensor block_indices
) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32, "logits must be cuda fp32");
    TORCH_CHECK(visible_blocks.is_cuda() && visible_blocks.scalar_type() == torch::kInt32, "visible_blocks must be cuda int32");
    TORCH_CHECK(block_indices.is_cuda() && block_indices.scalar_type() == torch::kInt32, "block_indices must be cuda int32");
    TORCH_CHECK(block_indices.is_contiguous(), "block_indices must be contiguous");
    TORCH_CHECK(logits.dim() == 2 && logits.stride(1) == 1, "logits must be 2D row-contiguous");
    TORCH_CHECK(block_topk > 0 && block_topk <= 4096, "block_topk must be in (0, 4096]");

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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bi_qsa_topk", &bi_qsa_topk_cuda, "Batch-invariant 0-workspace deterministic QSA top-k v3");
}
"""

_EXT = None
_EXT_NAME = "bi_qsa_topk_ext_v4"


def _get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT

    pkg_so = Path(__file__).resolve().parent / f"{_EXT_NAME}.so"
    if pkg_so.is_file():
        spec = importlib.util.spec_from_file_location(_EXT_NAME, str(pkg_so))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT

    from torch.utils.cpp_extension import load_inline

    build_dir = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR", tempfile.gettempdir()),
        _EXT_NAME,
    )
    os.makedirs(build_dir, exist_ok=True)
    lock_path = os.path.join(build_dir, ".build.lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        _EXT = load_inline(
            name=_EXT_NAME,
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            build_directory=build_dir,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


def bi_qsa_topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_topk: int,
    block_indices: torch.Tensor,
) -> None:
    ext = _get_ext()
    ext.bi_qsa_topk(logits, visible_blocks, int(block_topk), block_indices)
