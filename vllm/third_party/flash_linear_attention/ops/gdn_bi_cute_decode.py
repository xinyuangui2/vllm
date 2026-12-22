"""Batch-invariant 1-chunk CuTe-DSL Blackwell GDN decode kernel.

Subclasses FlashInfer's ``GatedDeltaNetChunkedKernel`` to eliminate the two
largest decode wastes on Blackwell (SM100/SM103) while keeping the exact same
UMMA / TMEM / triangular-inverse arithmetic for strict 0-bit parity:
  1. Removes pair-padding (``num_chunks_padded = ceil(seqlen/128)*2`` ->
     ``num_chunks = ceil(seqlen/64)``), eliminating the wasted 2nd dummy chunk
     for all ``seqlen_b <= 64`` (~95.3% of MTP3 decode rows).
  2. Skips the ``128x128x64`` ``H_new = g_last * H_old + K^T @ V_new`` state
     update MMA, state decay write-back, and final-state store on any trailing
     partial chunk (``seqlen_b % 64 != 0`` -> ~93.75% of decode rows), while
     still computing and writing checkpoints at every exact 64-token boundary
     (``seqlen_b == 64`` or chunk 0 of ``seqlen_b in 65..67``).
"""

from __future__ import annotations

import functools
import math
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import TensorMapManager, TensorMapUpdateMode
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from flashinfer.cute_dsl.utils import get_num_sm
from flashinfer.gdn_kernels.blackwell.gated_delta_net_chunked import (
    GatedDeltaNetChunkedKernel,
    TmaInfo,
)
from flashinfer.gdn_kernels.blackwell.gated_delta_net_tile_scheduler import (
    GDNTileScheduler,
    GDNTileSchedulerParams,
)
from flashinfer.gdn_kernels.blackwell.gdn_prefill import (
    _CUTE_DSL_MODULE,
    _mark_state_layout,
    _state_align,
    _state_stride_divisibility,
)
from flashinfer.gdn_kernels.device_target import gdn_compile_options, gdn_device_target
from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

_DECODE_CACHE: dict[tuple, dict] = {}


class GatedDeltaNetDecodeChunkKernel(GatedDeltaNetChunkedKernel):
    """Exact 0-bit single-chunk-capable Blackwell GDN decode specialization."""

    @cute.jit
    def mma_cg0_single(
        self,
        tmem_ptr: cutlass.Int64,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
    ):
        """Issue one chunk's KK0 + QK0 sequence (half the work of mma_cg0_pair)."""
        tiled_mma_qk, tiled_mma_qkv = mma_args
        sQ, sK = smem_args
        cg0_acc_producer, load_k_consumer, load_q_consumer = pipeline_args

        acc_shape = tiled_mma_qkv.partition_shape_C(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        tCtAcc_fake = tiled_mma_qkv.make_fragment_C(
            cute.append(acc_shape, self.tmem_cg0_shared_acc_stages)
        )
        tCtAcc = cute.make_tensor(
            tmem_ptr + self.tmem_cg0_shared_acc_offset, tCtAcc_fake.layout
        )
        tCrK_A = tiled_mma_qk.make_fragment_A(sK)
        tCrK_B = tiled_mma_qk.make_fragment_B(sK)
        tCrQ_A = tiled_mma_qk.make_fragment_A(sQ)
        num_kphases = cute.size(tCrK_A, mode=[2])

        kk0_handle = cg0_acc_producer.acquire_and_advance()
        k0_handle = load_k_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qk,
                tCtAcc[None, None, None, kk0_handle.index],
                tCrK_A[None, None, kphase_idx, k0_handle.index],
                tCrK_B[None, None, kphase_idx, k0_handle.index],
                tCtAcc[None, None, None, kk0_handle.index],
            )
        kk0_handle.commit()

        q0_handle = load_q_consumer.wait_and_advance()
        qk0_handle = cg0_acc_producer.acquire_and_advance()
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qk,
                tCtAcc[None, None, None, qk0_handle.index],
                tCrQ_A[None, None, kphase_idx, q0_handle.index],
                tCrK_B[None, None, kphase_idx, k0_handle.index],
                tCtAcc[None, None, None, qk0_handle.index],
            )
        qk0_handle.commit()

        q0_handle.release()
        k0_handle.release()
        return cg0_acc_producer, load_k_consumer, load_q_consumer

    @cute.jit
    def compute_group_0_single(
        self,
        tidx: cutlass.Int32,
        tmem_ptr: cutlass.Int64,
        scale: cutlass.Float32,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
    ):
        """Warps 0-3: single-chunk KK -> 64x64 inverse -> QK (exact chunk-0 math)."""
        (tiled_mma_qk,) = mma_args
        sCumsumlog, sBeta, sAinv, sAinvCal, sQk = smem_args
        (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        ) = pipeline_args

        num_threads_cg0 = self.threads_per_warp * len(self.compute_group_0_warp_ids)
        cg0_tidx = tidx % num_threads_cg0
        warp_id = cg0_tidx // 32
        lane_id = cg0_tidx % 32
        inverse_group = warp_id // 2
        inverse_local_warp = warp_id % 2

        tAcc_shape = tiled_mma_qk.partition_shape_C(
            (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
        )
        tAcc_wo_stages = tiled_mma_qk.make_fragment_C(tAcc_shape)
        tAcc = cute.make_tensor(
            tAcc_wo_stages.iterator,
            cute.flat_product(
                tAcc_wo_stages.layout,
                cute.make_layout((self.tmem_cg0_shared_acc_stages,), stride=(1,)),
            ),
        )
        tStS_staged = cute.make_tensor(
            tmem_ptr + self.tmem_cg0_shared_acc_offset, tAcc.layout
        )
        tStS_staged_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tStS_staged
        )
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tStS_for_t2r = tStS_staged[(None, None), 0, 0, 0]
        atom_shared_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(16)), self.acc_dtype
        )
        tiled_shared_t2r = tcgen05.make_tmem_copy(atom_shared_t2r, tStS_for_t2r)
        thr_shared_t2r = tiled_shared_t2r.get_slice(cg0_tidx)

        tTR_tStS = thr_shared_t2r.partition_S(tStS_staged_mn_view)
        tTR_tScS = thr_shared_t2r.partition_D(cS)

        atom_ainv_r2s = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
        )
        tiled_ainv_r2s = cute.make_tiled_copy_D(atom_ainv_r2s, tiled_shared_t2r)
        sAinvCal_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            sAinvCal
        )
        if cutlass.const_expr(self.inverse_dtype == self.io_dtype):
            tiled_ainv_cal_r2s = tiled_ainv_r2s
        else:
            atom_ainv_cal_r2s = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.inverse_dtype, num_bits_per_copy=128
            )
            tiled_ainv_cal_r2s = cute.make_tiled_copy_D(
                atom_ainv_cal_r2s, tiled_shared_t2r
            )
        tCsAICal = tiled_ainv_cal_r2s.get_slice(cg0_tidx).partition_D(sAinvCal_mn_view)

        atom_qk_r2s = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
        )
        tiled_qk_r2s = cute.make_tiled_copy_D(atom_qk_r2s, tiled_shared_t2r)
        sQk_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sQk)
        tCsQK = tiled_qk_r2s.get_slice(cg0_tidx).partition_D(sQk_mn_view)

        # Gate & beta for chunk 0
        gate0_handle = load_gate_consumer.wait_and_advance()
        sCumsumlog0 = sCumsumlog[None, 0, gate0_handle.index]
        row_coord = tTR_tScS[0][0]
        row_cumsumlog0 = sCumsumlog0[row_coord]
        tGrCumsumlog_0 = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        for k in cutlass.range_constexpr(cute.size(tTR_tScS)):
            coord = tTR_tScS[k]
            is_lower = row_coord >= coord[1]
            tGrCumsumlog_0[k] = (
                cute.math.exp2(row_cumsumlog0 - sCumsumlog0[coord[1]], fastmath=True)
                if is_lower
                else 0.0
            )
        gate0_handle.release()

        beta0_handle = load_beta_consumer.wait_and_advance()
        tGrBeta_0 = sBeta[tTR_tScS[0][0], 0, beta0_handle.index]

        # KK0 -> scale -> SMEM
        ainv0_handle = a_inv_ready_producer.acquire_and_advance()
        tKKrKK = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        tKKrKK_out_cal = cute.make_rmem_tensor_like(tKKrKK, self.inverse_dtype)
        tCrAICal = tiled_ainv_cal_r2s.retile(tKKrKK_out_cal)
        kk0_handle = cg0_shared_acc_consumer.wait_and_advance()
        for sub in cutlass.range(tKKrKK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, kk0_handle.index],
                tKKrKK[None, 0, sub],
            )
        cute.arch.fence_view_async_tmem_load()
        kk0_handle.release()
        for sub in cutlass.range(tKKrKK.shape[2]):
            self._scale_convert_shared_acc_fragment(
                tKKrKK,
                tGrCumsumlog_0,
                tGrBeta_0,
                tKKrKK_out_cal,
                self.inverse_dtype,
                sub,
            )
            cute.copy(
                tiled_ainv_cal_r2s,
                tCrAICal[None, 0, sub],
                tCsAICal[None, 0, sub, ainv0_handle.index],
            )

        # Single-chunk 64x64 inverse (exact same stages as pair chunk 0!)
        sA0Work = sAinvCal_mn_view[None, None, ainv0_handle.index]
        sM_8x8 = cute.flat_divide(sA0Work, (8, 8))
        self.inverse_barrier.arrive_and_wait()
        if inverse_group == 0:
            idx_8x8 = (inverse_local_warp * self.threads_per_warp + lane_id) // 8
            self._invert_diagonal_NxN(sM_8x8[None, None, idx_8x8, idx_8x8], cg0_tidx, 8)
        self.inverse_barrier.arrive_and_wait()

        sM0_16x16 = cute.flat_divide(sA0Work, (16, 16))
        self._blockwise_diagonal_8x8_to_16x16(
            sM0_16x16[None, None, warp_id, warp_id], lane_id
        )
        self.inverse_barrier.arrive_and_wait()

        if inverse_group == 0:
            sM_32x32 = cute.flat_divide(sA0Work, (32, 32))
            self._blockwise_diagonal_16x16_to_32x32(
                sM_32x32[None, None, inverse_local_warp, inverse_local_warp], lane_id
            )
        self.inverse_barrier.arrive_and_wait()

        if inverse_group == 0:
            sM_64x64 = cute.flat_divide(sA0Work, (64, 64))
            self._blockwise_diagonal_32x32_to_64x64(
                sM_64x64[None, None, 0, 0], inverse_local_warp, lane_id
            )
        else:
            if cutlass.const_expr(self.inverse_dtype == cutlass.Float32):
                self.inverse_barrier.arrive_and_wait()
            self.inverse_barrier.arrive_and_wait()
        self.inverse_barrier.arrive_and_wait()

        # Apply beta column scaling and publish ainv0
        sAinv_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sAinv)
        thr_ainv_s2r = tiled_ainv_r2s.get_slice(cg0_tidx)
        thr_ainv_cal_s2r = tiled_ainv_cal_r2s.get_slice(cg0_tidx)
        tKKrBeta = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        tCsAI0 = thr_ainv_s2r.partition_S(sAinv_mn_view)[
            None, None, None, ainv0_handle.index
        ]
        tCsAI0Cal = thr_ainv_cal_s2r.partition_S(sAinvCal_mn_view)[
            None, None, None, ainv0_handle.index
        ]
        tCrAI0 = cute.make_rmem_tensor_like(tCsAI0, self.io_dtype)
        tCrAI0Acc = cute.make_rmem_tensor_like(tCrAI0, self.acc_dtype)
        tCrAI0Cal = cute.make_rmem_tensor_like(tCsAI0Cal, self.inverse_dtype)
        for k in cutlass.range(cute.size(tTR_tScS)):
            coord = tTR_tScS[k]
            tKKrBeta[k] = sBeta[coord[1], 0, beta0_handle.index]
        cute.copy(tiled_ainv_cal_r2s, tCsAI0Cal, tCrAI0Cal)
        self._apply_beta_upconvert_ainv(tCrAI0Cal, tKKrBeta, tCrAI0Acc)
        tCrAI0.store(tCrAI0Acc.load().to(self.io_dtype))
        cute.copy(tiled_ainv_r2s, tCrAI0, tCsAI0)
        cute.arch.fence_view_async_shared()
        ainv0_handle.commit()
        beta0_handle.release()

        # QK0
        qk0_ready_handle = qk_ready_producer.acquire_and_advance()
        qk0_handle = cg0_shared_acc_consumer.wait_and_advance()
        tQKrQK = cute.make_rmem_tensor_like(tTR_tScS, self.acc_dtype)
        tQKrQK_out = cute.make_rmem_tensor_like(tQKrQK, self.io_dtype)
        tCrQK = tiled_qk_r2s.retile(tQKrQK_out)
        for sub in cutlass.range(tQKrQK.shape[2]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tStS[None, 0, sub, qk0_handle.index],
                tQKrQK[None, 0, sub],
            )
            self._scale_convert_shared_acc_fragment(
                tQKrQK, tGrCumsumlog_0, scale, tQKrQK_out, self.io_dtype, sub
            )
            cute.copy(
                tiled_qk_r2s,
                tCrQK[None, 0, sub],
                tCsQK[None, 0, sub, qk0_ready_handle.index],
            )
        cute.arch.fence_view_async_shared()
        cute.arch.fence_view_async_tmem_load()
        qk0_handle.release()
        qk0_ready_handle.commit()

        return (
            load_gate_consumer,
            load_beta_consumer,
            cg0_shared_acc_consumer,
            a_inv_ready_producer,
            qk_ready_producer,
        )

    @cute.jit
    def mma_cg1_chunk_dec(
        self,
        tmem_ptr: cutlass.Int64,
        mma_args: tuple,
        smem_args: tuple,
        pipeline_args: tuple,
        is_first_chunk: cutlass.Boolean,
        need_kv_mma: cutlass.Boolean,
    ) -> tuple:
        """Issue KS/QS/NV/QKV, and conditionally KV state update when need_kv_mma."""
        tiled_mma_qs, tiled_mma_qkv, _, tiled_mma_kv = mma_args
        sQ, sK, sK_trans, sV, sAinv, sQk = smem_args
        (
            cg1_acc_producer,
            q_state_acc_producer,
            kv_acc_producer,
            load_k_consumer,
            load_q_consumer,
            a_inv_ready_consumer,
            qk_ready_consumer,
            state_inp_ready_consumer,
            vks_ready_consumer,
            nv_ready_consumer,
            decay_v_ready_consumer,
        ) = pipeline_args

        acc_shape = tiled_mma_qkv.partition_shape_C(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        tCtShared_fake = tiled_mma_qkv.make_fragment_C(
            cute.append(acc_shape, self.tmem_cg1_shared_acc_stages)
        )
        tCtShared = cute.make_tensor(
            tmem_ptr + self.tmem_cg1_shared_acc_offset, tCtShared_fake.layout
        )
        qs_acc_shape = tiled_mma_qs.partition_shape_C(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        tCtQState_fake = tiled_mma_qs.make_fragment_C(
            cute.append(qs_acc_shape, self.tmem_q_state_acc_stages)
        )
        tCtQState = cute.make_tensor(
            tmem_ptr + self.tmem_q_state_offset, tCtQState_fake.layout
        )
        kv_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(kv_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )
        state_inp_shape = tiled_mma_qs.partition_shape_A(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[2])
        )
        tCtStateInp_fake = tiled_mma_qs.make_fragment_A(
            cute.append(state_inp_shape, self.tmem_state_inp_stages)
        )
        tCtStateInp = cute.make_tensor(
            cute.recast_ptr(
                tmem_ptr + self.tmem_state_inp_offset, dtype=self.io_dtype
            ),
            tCtStateInp_fake.layout,
        )
        shared_inp_shape = tiled_mma_qkv.partition_shape_A(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[2])
        )
        tCtSharedInp_fake = tiled_mma_qkv.make_fragment_A(
            cute.append(shared_inp_shape, self.tmem_shared_inp_stages)
        )
        tCtSharedInp = cute.make_tensor(
            cute.recast_ptr(
                tmem_ptr + self.tmem_shared_inp_offset, dtype=self.io_dtype
            ),
            tCtSharedInp_fake.layout,
        )

        tCrK_B_qs = tiled_mma_qs.make_fragment_B(sK)
        tCrQ_B_qs = tiled_mma_qs.make_fragment_B(sQ)
        tCrAinv_B = tiled_mma_qkv.make_fragment_B(sAinv)
        tCrNv_B = tiled_mma_qkv.make_fragment_B(sQk)
        tCrKt_B = tiled_mma_kv.make_fragment_B(sK_trans)
        num_kphases_qs = cute.size(tCtStateInp, mode=[2])
        num_kphases_qkv = cute.size(tCrAinv_B, mode=[2])
        num_kphases_kv = cute.size(tCrKt_B, mode=[2])

        k_handle = load_k_consumer.wait_and_advance()
        q_handle = load_q_consumer.wait_and_advance()
        valid_state = True  # use_initial_state is always True for decode

        ks_handle = cg1_acc_producer.acquire_and_advance()
        state_handle = state_inp_ready_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases_qs, unroll_full=True):
            tiled_mma_qs.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qs,
                tCtShared[None, None, None, ks_handle.index],
                tCtStateInp[None, None, kphase_idx, state_handle.index],
                tCrK_B_qs[None, None, kphase_idx, k_handle.index],
                tCtShared[None, None, None, ks_handle.index],
            )
        ks_handle.commit()

        qs_handle = q_state_acc_producer.acquire_and_advance()
        for kphase_idx in cutlass.range(num_kphases_qs, unroll_full=True):
            tiled_mma_qs.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qs,
                tCtQState[None, None, None, qs_handle.index],
                tCtStateInp[None, None, kphase_idx, state_handle.index],
                tCrQ_B_qs[None, None, kphase_idx, q_handle.index],
                tCtQState[None, None, None, qs_handle.index],
            )
        qs_handle.commit()
        state_handle.release()
        q_handle.release()

        nv_handle = cg1_acc_producer.acquire_and_advance()
        vks_ready_consumer.wait_and_advance()
        ainv_handle = a_inv_ready_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
            tiled_mma_qkv.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
            cute.gemm(
                tiled_mma_qkv,
                tCtShared[None, None, None, nv_handle.index],
                tCtSharedInp[None, None, kphase_idx, 0],
                tCrAinv_B[None, None, kphase_idx, ainv_handle.index],
                tCtShared[None, None, None, nv_handle.index],
            )
        nv_handle.commit()
        ainv_handle.release()

        q_state_handle = q_state_acc_producer.acquire_and_advance()
        qk_handle = qk_ready_consumer.wait_and_advance()
        nv_ready_consumer.wait_and_advance()
        for kphase_idx in cutlass.range(num_kphases_qkv, unroll_full=True):
            tiled_mma_qkv.set(
                tcgen05.Field.ACCUMULATE, valid_state or (kphase_idx != 0)
            )
            cute.gemm(
                tiled_mma_qkv,
                tCtQState[None, None, None, q_state_handle.index],
                tCtSharedInp[None, None, kphase_idx, 0],
                tCrNv_B[None, None, kphase_idx, qk_handle.index],
                tCtQState[None, None, None, q_state_handle.index],
            )
        qk_handle.release()
        q_state_handle.commit()

        if is_first_chunk and need_kv_mma:
            kv_acc_producer.advance()
        if need_kv_mma:
            kv_handle = kv_acc_producer.acquire_and_advance()
            decay_v_ready_consumer.wait_and_advance()
            for kphase_idx in cutlass.range(num_kphases_kv, unroll_full=True):
                tiled_mma_kv.set(
                    tcgen05.Field.ACCUMULATE, valid_state or (kphase_idx != 0)
                )
                cute.gemm(
                    tiled_mma_kv,
                    tCtState[None, None, None, kv_handle.index],
                    tCtSharedInp[None, None, kphase_idx, 1],
                    tCrKt_B[None, None, kphase_idx, k_handle.index],
                    tCtState[None, None, None, kv_handle.index],
                )
            kv_handle.commit()
        k_handle.release()

        return (
            cg1_acc_producer,
            q_state_acc_producer,
            kv_acc_producer,
            load_k_consumer,
            load_q_consumer,
            a_inv_ready_consumer,
            qk_ready_consumer,
            state_inp_ready_consumer,
            vks_ready_consumer,
            nv_ready_consumer,
            decay_v_ready_consumer,
        )

    @cute.jit
    def compute_group_1_chunk_dec(
        self,
        tidx: cutlass.Int32,
        tmem_ptr: cutlass.Int64,
        scale: cutlass.Float32,
        mma_args: tuple,
        smem_args: tuple,
        checkpoint_args: tuple,
        pipeline_args: tuple,
        work_args: tuple,
        direct_state_args: tuple,
    ):
        """CG1 per-chunk worker that skips state decay & decay_v when not need_kv_mma,
        and bypasses fp32 tCtState TMEM completely when direct_init_state is True."""
        tiled_mma_qs, tiled_mma_qkv, tiled_mma_kv = mma_args
        sV, sCumsumlog, sCumprod, sO = smem_args
        (
            mS_checkpoints,
            checkpoint_offset,
            checkpoint_every_n_tokens,
            slot_checkpoint_args,
        ) = checkpoint_args
        checkpoint_cursor, mCheckpoint_indices = slot_checkpoint_args
        (
            load_v_consumer,
            load_gate_consumer,
            cg1_shared_acc_consumer,
            kv_acc_consumer,
            q_state_acc_consumer,
            kv_acc_producer,
            state_inp_ready_producer,
            vks_ready_producer,
            nv_ready_producer,
            decay_v_ready_producer,
            o_store_producer,
        ) = pipeline_args
        chunk_iter, head_idx, seqlen_b, need_kv_mma = work_args
        mS_init, mS_indices, batch_idx, direct_init_state = direct_state_args

        num_threads_cg1 = self.threads_per_warp * len(self.compute_group_1_warp_ids)
        cg1_tidx = tidx % num_threads_cg1


        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )
        tCtState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState
        )
        tCcState = cute.make_identity_tensor(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        atom_state_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        atom_state_r2t = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tCtState_for_t2r = tCtState[(None, None), 0, 0, 0]
        tiled_state_t2r = tcgen05.make_tmem_copy(atom_state_t2r, tCtState_for_t2r)
        tiled_state_r2t = tcgen05.make_tmem_copy(atom_state_r2t, tCtState_for_t2r)
        thr_state_t2r = tiled_state_t2r.get_slice(cg1_tidx)
        thr_state_r2t = tiled_state_r2t.get_slice(cg1_tidx)
        tTR_tCtState = thr_state_t2r.partition_S(tCtState_mn_view)
        tTR_tCcState = thr_state_t2r.partition_D(tCcState)
        tRT_tCtState = thr_state_r2t.partition_D(tCtState_mn_view)
        tTR_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.acc_dtype)
        tRG_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.state_dtype)

        state_inp_shape = tiled_mma_qs.partition_shape_A(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[2])
        )
        tCtState_inp_fake = tiled_mma_qs.make_fragment_A(
            cute.append(state_inp_shape, self.tmem_state_inp_stages)
        )
        tCtState_inp = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.tmem_state_inp_offset, dtype=self.io_dtype),
            tCtState_inp_fake.layout,
        )
        tCtState_inp_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState_inp
        )
        tCcState_inp = cute.make_identity_tensor(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[2])
        )
        atom_state_inp_r2t = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), self.io_dtype
        )
        tCtState_inp_for_r2t = tCtState_inp_mn_view[None, None, 0]
        tiled_state_inp_r2t = tcgen05.make_tmem_copy(
            atom_state_inp_r2t, tCtState_inp_for_r2t
        )
        thr_state_inp_r2t = tiled_state_inp_r2t.get_slice(cg1_tidx)
        tRT_tCcState_inp = thr_state_inp_r2t.partition_S(tCcState_inp)
        tRT_tCtState_inp = thr_state_inp_r2t.partition_D(tCtState_inp_mn_view)
        tRT_rState_inp = cute.make_rmem_tensor_like(tRT_tCcState_inp, self.io_dtype)

        qkv_acc_shape = tiled_mma_qkv.partition_shape_C(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        tCtShared_fake = tiled_mma_qkv.make_fragment_C(qkv_acc_shape)
        tCtShared = cute.make_tensor(
            tmem_ptr + self.tmem_cg1_shared_acc_offset,
            cute.flat_product(
                tCtShared_fake.layout,
                cute.make_layout((self.tmem_cg1_shared_acc_stages,)),
            ),
        )
        tCtShared_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtShared
        )
        tCcShared = cute.make_identity_tensor(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[1])
        )
        atom_shared_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), self.acc_dtype
        )
        tCtShared_for_t2r = tCtShared[(None, None), 0, 0, 0]
        tiled_shared_t2r = tcgen05.make_tmem_copy(atom_shared_t2r, tCtShared_for_t2r)
        thr_shared_t2r = tiled_shared_t2r.get_slice(cg1_tidx)
        tTR_tCtShared = thr_shared_t2r.partition_S(tCtShared_mn_view)
        tTR_tCcShared = thr_shared_t2r.partition_D(tCcShared)

        # Dedicated full-tile KS t2r (separate atom so it can be tuned
        # independently of atom_shared_t2r used by NV/decay_v reads).
        atom_ks_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), self.acc_dtype
        )
        tiled_ks_t2r = tcgen05.make_tmem_copy(atom_ks_t2r, tCtShared_for_t2r)
        thr_ks_t2r = tiled_ks_t2r.get_slice(cg1_tidx)
        tTR_tCtKS = thr_ks_t2r.partition_S(tCtShared_mn_view)
        tTR_tCcKS = thr_ks_t2r.partition_D(tCcShared)

        qkv_inp_shape = tiled_mma_qkv.partition_shape_A(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[2])
        )
        tCtShared_inp_fake = tiled_mma_qkv.make_fragment_A(
            cute.append(qkv_inp_shape, self.tmem_shared_inp_stages)
        )
        tCtShared_inp = cute.make_tensor(
            cute.recast_ptr(
                tmem_ptr + self.tmem_shared_inp_offset, dtype=self.io_dtype
            ),
            tCtShared_inp_fake.layout,
        )
        tCtShared_inp_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtShared_inp
        )
        tCcShared_inp = cute.make_identity_tensor(
            (self.mma_tiler_qkv[0], self.mma_tiler_qkv[2])
        )
        atom_shared_inp_r2t = cute.make_copy_atom(
            tcgen05.copy.St16x128bOp(tcgen05.copy.Repetition(8)), self.io_dtype
        )
        tCtShared_inp_for_r2t = tCtShared_inp_mn_view[None, None, 0]
        tiled_shared_inp_r2t = tcgen05.make_tmem_copy(
            atom_shared_inp_r2t, tCtShared_inp_for_r2t
        )
        thr_shared_inp_r2t = tiled_shared_inp_r2t.get_slice(cg1_tidx)
        tRT_tCtShared_inp = thr_shared_inp_r2t.partition_D(tCtShared_inp_mn_view)

        # Dedicated full-tile VKS r2t (separate atom so it can be tuned
        # independently of atom_shared_inp_r2t used by NV/decay_v writes).
        atom_vks_r2t = cute.make_copy_atom(
            tcgen05.copy.St16x128bOp(tcgen05.copy.Repetition(8)), self.io_dtype
        )
        tiled_vks_r2t = tcgen05.make_tmem_copy(atom_vks_r2t, tCtShared_inp_for_r2t)
        thr_vks_r2t = tiled_vks_r2t.get_slice(cg1_tidx)
        tRT_tCtVKS_inp = thr_vks_r2t.partition_D(tCtShared_inp_mn_view)

        qs_acc_shape = tiled_mma_qs.partition_shape_C(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        tCtQState_fake = tiled_mma_qs.make_fragment_C(
            cute.append(qs_acc_shape, self.tmem_q_state_acc_stages)
        )
        tCtQState = cute.make_tensor(
            tmem_ptr + self.tmem_q_state_offset, tCtQState_fake.layout
        )
        tCtQState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtQState
        )
        tCcQState = cute.make_identity_tensor(
            (self.mma_tiler_qs[0], self.mma_tiler_qs[1])
        )
        atom_qs_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), self.acc_dtype
        )
        atom_qs_r2t = cute.make_copy_atom(
            tcgen05.copy.St16x256bOp(tcgen05.copy.Repetition(8)), self.acc_dtype
        )
        tCtQState_for_t2r = tCtQState[(None, None), 0, 0, 0]
        tiled_qs_t2r = tcgen05.make_tmem_copy(atom_qs_t2r, tCtQState_for_t2r)
        tCtQState_for_r2t = tCtQState[(None, None), 0, 0, 0]
        tiled_qs_r2t = tcgen05.make_tmem_copy(atom_qs_r2t, tCtQState_for_r2t)
        thr_qs_t2r = tiled_qs_t2r.get_slice(cg1_tidx)
        thr_qs_r2t = tiled_qs_r2t.get_slice(cg1_tidx)
        tTR_tCtQS = thr_qs_t2r.partition_S(tCtQState_mn_view)
        tTR_tCcQS = thr_qs_t2r.partition_D(tCcQState)
        tRT_tCtQS = thr_qs_r2t.partition_D(tCtQState_mn_view)
        tTR_rQS = cute.make_rmem_tensor_like(tTR_tCcQS, self.acc_dtype)

        tRT_tCcV = thr_shared_inp_r2t.partition_S(tCcShared_inp)
        atom_v_s2r = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True),
            self.io_dtype,
        )
        tiled_v_s2r = cute.make_tiled_copy_S(
            atom_v_s2r,
            tiled_shared_inp_r2t,
        )
        thr_v_s2r = tiled_v_s2r.get_slice(cg1_tidx)

        atom_o_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)), self.acc_dtype
        )
        tiled_o_t2r = tcgen05.make_tmem_copy(atom_o_t2r, tCtQState_for_t2r)
        thr_o_t2r = tiled_o_t2r.get_slice(cg1_tidx)
        tTR_tOtO = thr_o_t2r.partition_S(tCtQState_mn_view)
        tTR_tOcO = thr_o_t2r.partition_D(tCcQState)
        atom_o_r2s = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(num_matrices=4, transpose=True),
            self.io_dtype,
        )
        tiled_o_r2s = cute.make_tiled_copy_D(atom_o_r2s, tiled_o_t2r)
        thr_o_r2s = tiled_o_r2s.get_slice(cg1_tidx)
        tCsO = thr_o_r2s.partition_D(sO)

        sub_tile_size = 32
        sV_vt_view = utils.gemm.sm100.transform_partitioned_tensor_layout(sV)
        tCsV = thr_v_s2r.partition_S(sV_vt_view)

        rCumprod = cute.make_rmem_tensor((1, cute.size(tTR_tCcShared)), self.acc_dtype)
        tGrCumprod = thr_shared_t2r.partition_D(rCumprod)
        tGrDecayScale = cute.make_rmem_tensor_like(tTR_tCcShared, self.acc_dtype)

        if need_kv_mma:
            kv_acc_producer.advance()

        gate_handle = load_gate_consumer.current_handle()
        if direct_init_state:
            # Direct GMEM -> bf16 tCtState_inp BEFORE waiting on gate/beta so H0 load + KS/QS overlap!
            state_inp_handle = state_inp_ready_producer.current_handle()
            state_inp_ready_producer.advance()
            state_row = cutlass.Int32(mS_indices[batch_idx])
            gS_init = cute.flat_divide(
                mS_init[None, None, head_idx, state_row],
                (self.mma_tiler_kv[0], self.mma_tiler_kv[1]),
            )[None, None, 0, 0]
            tGR_tCgState = thr_state_r2t.partition_S(gS_init)
            for sub in cutlass.range(tRG_rState.shape[2]):
                if state_row < 0:
                    tRG_rState[None, 0, sub].fill(0.0)
                else:
                    cute.autovec_copy(
                        tGR_tCgState[None, 0, sub],
                        tRG_rState[None, 0, sub],
                        l1c_evict_priority=self.state_load_l1c_evict_priority,
                    )
                tRT_rState_inp[None, 0, sub].store(
                    tRG_rState[None, 0, sub].load().to(self.io_dtype)
                )
                cute.copy(
                    tiled_state_inp_r2t,
                    tRT_rState_inp[None, 0, sub],
                    tRT_tCtState_inp[None, 0, sub, state_inp_handle.index],
                )
            cute.arch.fence_view_async_tmem_store()
            state_inp_handle.commit()
            gate_handle = load_gate_consumer.wait_and_advance()
        else:
            gate_handle = load_gate_consumer.wait_and_advance()
            cumprod_total = sCumprod[self.b_t - 1, 0, gate_handle.index]
            kv_prev_handle = kv_acc_consumer.wait_and_advance()
            state_inp_handle = state_inp_ready_producer.current_handle()
            state_inp_ready_producer.advance()
            cute.copy(
                tiled_state_t2r,
                tTR_tCtState[None, 0, None, kv_prev_handle.index],
                tTR_rState[None, 0, None],
            )
            tRT_rState_inp[None, 0, None].store(
                tTR_rState[None, 0, None].load().to(self.io_dtype)
            )
            cute.copy(
                tiled_state_inp_r2t,
                tRT_rState_inp[None, 0, None],
                tRT_tCtState_inp[None, 0, None, state_inp_handle.index],
            )
            cute.arch.fence_view_async_tmem_store()
            state_inp_handle.commit()

            checkpoint_token = self.b_t * chunk_iter
            is_checkpoint = (checkpoint_token == checkpoint_cursor[0]) and (
                checkpoint_token <= seqlen_b
            )
            if is_checkpoint:
                checkpoint_row = checkpoint_cursor[1]
                if checkpoint_row >= 0:
                    if cutlass.const_expr(self.state_dtype != self.acc_dtype):
                        tRG_rState[None, 0, None].store(
                            tTR_rState[None, 0, None].load().to(self.state_dtype)
                        )
                        self._store_state_row(
                            tRG_rState[None, 0, None],
                            thr_state_t2r,
                            mS_checkpoints,
                            head_idx,
                            checkpoint_row,
                            None,
                        )
                    else:
                        self._store_state_row(
                            tTR_rState[None, 0, None],
                            thr_state_t2r,
                            mS_checkpoints,
                            head_idx,
                            checkpoint_row,
                            None,
                        )
                checkpoint_offset += 1
                self._advance_checkpoint_cursor(
                    checkpoint_cursor,
                    mCheckpoint_indices,
                    checkpoint_offset,
                    checkpoint_every_n_tokens,
                    seqlen_b,
                )

            if need_kv_mma:
                for k in cutlass.range(cute.size(tTR_rState), vectorize=True):
                    tTR_rState[k] = tTR_rState[k] * cumprod_total
                cute.copy(
                    tiled_state_r2t,
                    tTR_rState[None, 0, None],
                    tRT_tCtState[None, 0, None, kv_prev_handle.index],
                )
                cute.arch.fence_view_async_tmem_store()
            kv_prev_handle.release()

        for k in cutlass.range_constexpr(cute.size(tTR_tCcShared)):
            coord = tTR_tCcShared[k]
            tGrCumprod[k] = sCumprod[coord[1], 0, gate_handle.index]
        if need_kv_mma:
            last_cumsumlog = sCumsumlog[self.b_t - 1, 0, gate_handle.index]
            for k in cutlass.range_constexpr(0, cute.size(tTR_tCcShared), 2):
                coord0 = tTR_tCcShared[k]
                coord1 = tTR_tCcShared[k + 1]
                decay_diff = cute.arch.add_packed_f32x2(
                    (last_cumsumlog, last_cumsumlog),
                    (
                        -sCumsumlog[coord0[1], 0, gate_handle.index],
                        -sCumsumlog[coord1[1], 0, gate_handle.index],
                    ),
                    ftz=False,
                    rnd="rn",
                )
                tGrDecayScale[k] = cute.math.exp2(decay_diff[0], fastmath=True)
                tGrDecayScale[k + 1] = cute.math.exp2(decay_diff[1], fastmath=True)
        gate_handle.release()

        vks_handle = vks_ready_producer.current_handle()
        vks_ready_producer.advance()
        v_handle = load_v_consumer.wait_and_advance()
        tRT_rV = cute.make_rmem_tensor_like(tRT_tCcV, self.io_dtype)
        tCrV = tiled_v_s2r.retile(tRT_rV)
        cute.copy(tiled_v_s2r, tCsV[None, None, None, v_handle.index], tCrV)

        ks_handle = cg1_shared_acc_consumer.wait_and_advance()
        tTR_rKS = cute.make_rmem_tensor_like(tTR_tCcKS, self.acc_dtype)
        cute.copy(
            tiled_ks_t2r,
            tTR_tCtKS[None, None, None, ks_handle.index],
            tTR_rKS,
        )
        for k in cutlass.range(cute.size(tTR_rKS), vectorize=True):
            tTR_rKS[k] = tTR_rKS[k] * tGrCumprod[k]
        cute.arch.fence_view_async_tmem_load()
        ks_handle.release()
        for k in cutlass.range(cute.size(tTR_rKS), vectorize=True):
            tRT_rV[k] = tRT_rV[k] - tTR_rKS[k].to(self.io_dtype)
        cute.copy(
            tiled_vks_r2t,
            tRT_rV,
            tRT_tCtVKS_inp[None, None, None, 0],
        )
        cute.arch.fence_view_async_tmem_store()
        vks_handle.commit()

        qs_handle = q_state_acc_consumer.wait_and_advance()
        cute.copy(
            tiled_qs_t2r,
            tTR_tCtQS[None, None, 0, qs_handle.index],
            tTR_rQS[None, None, 0],
        )
        for k in cutlass.range(cute.size(tTR_rQS), vectorize=True):
            tTR_rQS[k] = tTR_rQS[k] * tGrCumprod[k] * scale
        cute.copy(
            tiled_qs_r2t,
            tTR_rQS[None, None, 0],
            tRT_tCtQS[None, None, 0, qs_handle.index],
        )
        cute.arch.fence_view_async_tmem_store()
        qs_handle.release()

        nv_handle = cg1_shared_acc_consumer.wait_and_advance()
        v_handle.release()
        tTR_rNv = cute.make_rmem_tensor_like(tTR_tCcShared, self.acc_dtype)
        tTR_rNv_inp = cute.make_rmem_tensor_like(tTR_rNv, self.io_dtype)
        for sub in cutlass.range(tTR_rNv.shape[1]):
            cute.copy(
                tiled_shared_t2r,
                tTR_tCtShared[None, sub, 0, nv_handle.index],
                tTR_rNv[None, sub, 0],
            )
            tTR_rNv_inp[None, sub, 0].store(
                tTR_rNv[None, sub, 0].load().to(self.io_dtype)
            )
        cute.arch.fence_view_async_tmem_load()
        nv_handle.release()

        nv_ready_handle = nv_ready_producer.current_handle()
        nv_ready_producer.advance()
        if need_kv_mma:
            tTR_rDv = tTR_rNv
            for sub in cutlass.range(tTR_rDv.shape[1]):
                for k in cutlass.range(sub_tile_size, vectorize=True):
                    tTR_rDv[k, sub, 0] = tTR_rDv[k, sub, 0] * tGrDecayScale[k, sub, 0]
            decay_v_ready_handle = decay_v_ready_producer.current_handle()
            decay_v_ready_producer.advance()
            for sub in cutlass.range(tTR_rDv.shape[1]):
                cute.copy(
                    tiled_shared_inp_r2t,
                    tTR_rNv_inp[None, sub, 0],
                    tRT_tCtShared_inp[None, sub, 0, 0],
                )
                tTR_rNv_inp[None, sub, 0].store(
                    tTR_rDv[None, sub, 0].load().to(self.io_dtype)
                )
                cute.copy(
                    tiled_shared_inp_r2t,
                    tTR_rNv_inp[None, sub, 0],
                    tRT_tCtShared_inp[None, sub, 0, 1],
                )
            cute.arch.fence_view_async_tmem_store()
            nv_ready_handle.commit()
            decay_v_ready_handle.commit()
        else:
            for sub in cutlass.range(tTR_rNv_inp.shape[1]):
                cute.copy(
                    tiled_shared_inp_r2t,
                    tTR_rNv_inp[None, sub, 0],
                    tRT_tCtShared_inp[None, sub, 0, 0],
                )
            cute.arch.fence_view_async_tmem_store()
            nv_ready_handle.commit()

        o_handle = o_store_producer.acquire_and_advance()
        o_qs_handle = q_state_acc_consumer.wait_and_advance()
        tTR_tOrO = cute.make_rmem_tensor_like(tTR_tOcO, self.acc_dtype)
        tTR_rO_out = cute.make_rmem_tensor_like(tTR_tOrO, self.io_dtype)
        tRS_tOrO = tiled_o_r2s.retile(tTR_rO_out)
        cute.copy(
            tiled_o_t2r,
            tTR_tOtO[None, None, None, o_qs_handle.index],
            tTR_tOrO,
        )
        tTR_rO_out.store(tTR_tOrO.load().to(self.io_dtype))
        cute.copy(
            tiled_o_r2s,
            tRS_tOrO,
            tCsO[None, None, None, o_handle.index],
        )
        cute.arch.fence_view_async_shared()
        o_qs_handle.release()
        o_handle.commit()

        return (
            load_v_consumer,
            load_gate_consumer,
            cg1_shared_acc_consumer,
            kv_acc_consumer,
            q_state_acc_consumer,
            kv_acc_producer,
            state_inp_ready_producer,
            vks_ready_producer,
            nv_ready_producer,
            decay_v_ready_producer,
            o_store_producer,
            checkpoint_offset,
        )

    @cute.jit
    def _store_end_checkpoint_dec(
        self,
        tidx: cutlass.Int32,
        head_idx: cutlass.Int32,
        tmem_ptr: cutlass.Int64,
        tiled_mma_kv: cute.TiledMma,
        kv_acc_consumer: pipeline.PipelineConsumer,
        seqlen_b: cutlass.Int32,
        mS_checkpoints: cute.Tensor,
        slot_final_args: tuple,
    ) -> pipeline.PipelineConsumer:
        """Consume the final kv_acc when seqlen_b is an exact multiple of 64 and write checkpoint."""
        num_threads_cg1 = self.threads_per_warp * len(self.compute_group_1_warp_ids)
        cg1_tidx = tidx % num_threads_cg1
        _, checkpoint_cursor, _ = slot_final_args
        end_checkpoint = checkpoint_cursor[0] == seqlen_b
        end_checkpoint_row = checkpoint_cursor[1]

        state_acc_shape = tiled_mma_kv.partition_shape_C(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        tCtState_fake = tiled_mma_kv.make_fragment_C(
            cute.append(state_acc_shape, self.tmem_kv_acc_stages)
        )
        tCtState = cute.make_tensor(
            tmem_ptr + self.tmem_state_offset, tCtState_fake.layout
        )
        tCtState_mn_view = utils.gemm.sm100.transform_partitioned_tensor_layout(
            tCtState
        )
        tCcState = cute.make_identity_tensor(
            (self.mma_tiler_kv[0], self.mma_tiler_kv[1])
        )
        atom_state_t2r = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tCtState_for_t2r = tCtState[(None, None), 0, 0, 0]
        tiled_state_t2r = tcgen05.make_tmem_copy(atom_state_t2r, tCtState_for_t2r)
        thr_state_t2r = tiled_state_t2r.get_slice(cg1_tidx)
        tTR_tCtState = thr_state_t2r.partition_S(tCtState_mn_view)
        tTR_tCcState = thr_state_t2r.partition_D(tCcState)
        tTR_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.acc_dtype)
        tRG_rState = cute.make_rmem_tensor_like(tTR_tCcState, self.state_dtype)

        kv_acc_handle = kv_acc_consumer.wait_and_advance()
        if end_checkpoint and end_checkpoint_row >= 0:
            for sub in cutlass.range(tTR_rState.shape[2]):
                cute.copy(
                    tiled_state_t2r,
                    tTR_tCtState[None, 0, sub, kv_acc_handle.index],
                    tTR_rState[None, 0, sub],
                )
                if cutlass.const_expr(self.acc_dtype != self.state_dtype):
                    tRG_rState[None, 0, sub].store(
                        tTR_rState[None, 0, sub].load().to(self.state_dtype)
                    )
                    self._store_state_row(
                        tRG_rState[None, 0, sub],
                        thr_state_t2r,
                        mS_checkpoints,
                        head_idx,
                        end_checkpoint_row,
                        sub,
                    )
                else:
                    self._store_state_row(
                        tTR_rState[None, 0, sub],
                        thr_state_t2r,
                        mS_checkpoints,
                        head_idx,
                        end_checkpoint_row,
                        sub,
                    )
        cute.arch.fence_view_async_tmem_load()
        kv_acc_handle.release()
        return kv_acc_consumer

    @cute.kernel
    def kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_qs: cute.TiledMma,
        tiled_mma_qkv: cute.TiledMma,
        tiled_mma_qkv_ss: cute.TiledMma,
        tiled_mma_kv: cute.TiledMma,
        tma_q: TmaInfo,
        tma_k: TmaInfo,
        tma_v: TmaInfo,
        mGate: cute.Tensor,
        mBeta: cute.Tensor,
        tma_o: TmaInfo,
        cu_seqlens: cute.Tensor,
        mS_init: Optional[cute.Tensor],
        mS_out: Optional[cute.Tensor],
        mS_indices: Optional[cute.Tensor],
        mS_checkpoints: Optional[cute.Tensor],
        cu_checkpoints: Optional[cute.Tensor],
        mS_out_indices: Optional[cute.Tensor],
        mCheckpoint_indices: Optional[cute.Tensor],
        mPrefix_lens: Optional[cute.Tensor],
        checkpoint_every_n_tokens: cutlass.Int32,
        scale: cutlass.Float32,
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        k_trans_smem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        cumsumlog_smem_layout_staged: cute.Layout,
        beta_smem_layout_staged: cute.Layout,
        ainv_smem_layout_staged: cute.ComposedLayout,
        ainv_cal_smem_layout_staged: cute.ComposedLayout,
        qk_smem_layout_staged: cute.ComposedLayout,
        o_smem_layout_staged: cute.ComposedLayout,
        scheduler_params: GDNTileSchedulerParams,
        mQ,
        mK,
        mV,
        mO,
        tensormap_workspace: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, bidy, bidz = cute.arch.block_idx()
        grid_dim = cute.arch.grid_dim()

        cta_linear_idx = bidz * grid_dim[1] * grid_dim[0] + bidy * grid_dim[0] + bidx
        tensormap_manager = TensorMapManager(
            TensorMapUpdateMode.GMEM, self.bytes_per_tensormap
        )
        tensormap_workspace = self.initialize_workspace(tensormap_workspace, grid_dim)
        tensormap_q_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 0, None)].iterator
        )
        tensormap_k_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 1, None)].iterator
        )
        tensormap_v_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 2, None)].iterator
        )
        tensormap_o_ptr = tensormap_manager.get_tensormap_ptr(
            tensormap_workspace[(cta_linear_idx, 3, None)].iterator
        )

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        sQ = storage.sQ.get_tensor(
            q_smem_layout_staged.outer, swizzle=q_smem_layout_staged.inner
        )
        sK = storage.sK.get_tensor(
            k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner
        )
        sK_trans = storage.sK.get_tensor(
            k_trans_smem_layout_staged.outer, swizzle=k_trans_smem_layout_staged.inner
        )
        sV = storage.sV.get_tensor(
            v_smem_layout_staged.outer, swizzle=v_smem_layout_staged.inner
        )
        sAinv = storage.sAinv.get_tensor(
            ainv_smem_layout_staged.outer, swizzle=ainv_smem_layout_staged.inner
        )
        if cutlass.const_expr(self.inverse_dtype == self.io_dtype):
            sAinvCal = sAinv
        else:
            sAinvCal = storage.sAinvCal.get_tensor(
                ainv_cal_smem_layout_staged.outer,
                swizzle=ainv_cal_smem_layout_staged.inner,
            )
        sQk = storage.sQk.get_tensor(
            qk_smem_layout_staged.outer, swizzle=qk_smem_layout_staged.inner
        )
        sO = storage.sO.get_tensor(
            o_smem_layout_staged.outer, swizzle=o_smem_layout_staged.inner
        )
        sCumsumlog = storage.cumsumlog.get_tensor(cumsumlog_smem_layout_staged)
        sCumprod = storage.cumprod.get_tensor(cumsumlog_smem_layout_staged)
        sBeta = storage.beta.get_tensor(beta_smem_layout_staged)

        if warp_idx == self.mma_warp_id:
            cpasync.prefetch_descriptor(tma_q.atom)
            cpasync.prefetch_descriptor(tma_k.atom)
            cpasync.prefetch_descriptor(tma_v.atom)
            cpasync.prefetch_descriptor(tma_o.atom)

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.compute_group_1_warp_ids[0],
        )

        def _cg(num_threads):
            return pipeline.CooperativeGroup(pipeline.Agent.Thread, num_threads)

        cg_tma = _cg(len([self.tma_qkv_warp_id]))
        cg_gate = _cg(self.threads_per_warp * len([self.load_gate_beta_warp_id]))
        cg_mma = _cg(1)
        cg_mma_both = _cg(len([self.mma_warp_id, self.mma_cg1_warp_id]))
        cg_cg0 = _cg(self.threads_per_warp * len(self.compute_group_0_warp_ids))
        cg_cg1 = _cg(self.threads_per_warp * len(self.compute_group_1_warp_ids))
        cg_cg1_v = _cg(len(self.compute_group_1_warp_ids))
        cg_both = _cg(
            self.threads_per_warp * len(self.compute_group_0_warp_ids)
            + self.threads_per_warp * len(self.compute_group_1_warp_ids)
        )
        cg_mma_and_cg1 = _cg(
            len([self.mma_cg1_warp_id])
            + self.threads_per_warp * len(self.compute_group_1_warp_ids)
        )
        cg_epi = _cg(self.threads_per_warp * len([self.epilogue_warp_id]))

        load_k_producer, load_k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.smem_k_stages,
            producer_group=cg_tma,
            consumer_group=cg_mma_both,
            tx_count=self.tma_k_bytes,
            barrier_storage=storage.load_k_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.smem_q_stages,
            producer_group=cg_tma,
            consumer_group=cg_mma_both,
            tx_count=self.tma_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_v_producer, load_v_consumer = pipeline.PipelineTmaAsync.create(
            num_stages=self.smem_v_stages,
            producer_group=cg_tma,
            consumer_group=cg_cg1_v,
            tx_count=self.tma_v_bytes,
            barrier_storage=storage.load_v_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_gate_producer, load_gate_consumer = pipeline.PipelineAsync.create(
            num_stages=self.smem_gate_stages,
            producer_group=cg_gate,
            consumer_group=cg_both,
            barrier_storage=storage.load_gate_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_beta_producer, load_beta_consumer = pipeline.PipelineCpAsync.create(
            num_stages=self.smem_beta_stages,
            producer_group=cg_gate,
            consumer_group=cg_cg0,
            barrier_storage=storage.load_beta_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        kv_acc_producer, kv_acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.tmem_kv_acc_stages,
            producer_group=cg_mma,
            consumer_group=cg_cg1,
            barrier_storage=storage.kv_acc_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        q_state_acc_producer, q_state_acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.tmem_q_state_acc_stages,
            producer_group=cg_mma,
            consumer_group=cg_cg1,
            barrier_storage=storage.q_state_acc_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        cg0_shared_acc_producer, cg0_shared_acc_consumer = (
            pipeline.PipelineUmmaAsync.create(
                num_stages=self.tmem_cg0_shared_acc_stages,
                producer_group=cg_mma,
                consumer_group=cg_cg0,
                barrier_storage=storage.cg0_shared_acc_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )
        cg1_shared_acc_producer, cg1_shared_acc_consumer = (
            pipeline.PipelineUmmaAsync.create(
                num_stages=self.tmem_cg1_shared_acc_stages,
                producer_group=cg_mma,
                consumer_group=cg_cg1,
                barrier_storage=storage.cg1_shared_acc_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )
        a_inv_ready_producer, a_inv_ready_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.smem_ainv_stages,
            producer_group=cg_cg0,
            consumer_group=cg_mma,
            barrier_storage=storage.ainv_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        qk_ready_producer, qk_ready_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.smem_qk_stages,
            producer_group=cg_cg0,
            consumer_group=cg_mma,
            barrier_storage=storage.qk_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        state_inp_ready_producer, state_inp_ready_consumer = (
            pipeline.PipelineAsyncUmma.create(
                num_stages=self.tmem_state_inp_stages,
                producer_group=cg_cg1,
                consumer_group=cg_mma,
                barrier_storage=storage.state_inp_ready_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )
        vks_ready_producer, vks_ready_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=cg_cg1,
            consumer_group=cg_mma,
            barrier_storage=storage.vks_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        nv_ready_producer, nv_ready_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=cg_cg1,
            consumer_group=cg_mma,
            barrier_storage=storage.nv_ready_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        decay_v_ready_producer, decay_v_ready_consumer = (
            pipeline.PipelineAsyncUmma.create(
                num_stages=1,
                producer_group=cg_cg1,
                consumer_group=cg_mma,
                barrier_storage=storage.decay_v_ready_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )
        o_store_producer, o_store_consumer = pipeline.PipelineAsync.create(
            num_stages=self.smem_o_stages,
            producer_group=cg_cg1,
            consumer_group=cg_epi,
            barrier_storage=storage.o_store_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()

        pipeline_init_arrive(is_relaxed=True)
        pipeline_init_wait()

        # ==============================================================
        # COMPUTE WARP GROUP 0 (warps 0-3)
        # ==============================================================
        if (
            warp_idx >= self.compute_group_0_warp_ids[0]
            and warp_idx <= self.compute_group_0_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_compute_group_0)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, _, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[batch_idx + 1] - batch_start)
                num_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                sQk_pisl = self._transform_to_position_independent_layout(
                    sQk, qk_smem_layout_staged.inner
                )
                sAinv_pisl = self._transform_to_position_independent_layout(
                    sAinv, ainv_smem_layout_staged.inner
                )
                cg0_smem_args = (sCumsumlog, sBeta, sAinv_pisl, sAinvCal, sQk_pisl)
                for _chunk_idx in cutlass.range(num_chunks_b):
                    (
                        load_gate_consumer,
                        load_beta_consumer,
                        cg0_shared_acc_consumer,
                        a_inv_ready_producer,
                        qk_ready_producer,
                    ) = self.compute_group_0_single(
                        tidx,
                        tmem_ptr,
                        scale,
                        (tiled_mma_qk,),
                        cg0_smem_args,
                        (
                            load_gate_consumer,
                            load_beta_consumer,
                            cg0_shared_acc_consumer,
                            a_inv_ready_producer,
                            qk_ready_producer,
                        ),
                    )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            a_inv_ready_producer.tail()
            qk_ready_producer.tail()

        # ==============================================================
        # COMPUTE WARP GROUP 1 (warps 4-7)
        # ==============================================================
        if (
            warp_idx >= self.compute_group_1_warp_ids[0]
            and warp_idx <= self.compute_group_1_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_compute_group_1)
            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, head_idx, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[batch_idx + 1] - batch_start)
                num_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                if num_chunks_b > 0:
                    checkpoint_offset = cu_checkpoints[batch_idx]
                    checkpoint_cursor = self._init_checkpoint_cursor(
                        mCheckpoint_indices,
                        checkpoint_offset,
                        None,
                        checkpoint_every_n_tokens,
                        seqlen_b,
                    )
                    slot_checkpoint_args = (checkpoint_cursor, mCheckpoint_indices)
                    slot_final_args = (
                        mS_out_indices,
                        checkpoint_cursor,
                        mCheckpoint_indices,
                    )
                    end_is_full = seqlen_b == num_chunks_b * self.b_t
                    use_direct_init = (num_chunks_b == 1) and (not end_is_full)
                    if not use_direct_init:
                        kv_acc_producer = self._load_initial_state(
                            tidx,
                            mS_init,
                            mS_indices,
                            head_idx,
                            batch_idx,
                            tmem_ptr,
                            tiled_mma_kv,
                            kv_acc_producer,
                        )
                    sV_pisl = self._transform_to_position_independent_layout(
                        sV, v_smem_layout_staged.inner
                    )
                    sO_pisl = self._transform_to_position_independent_layout(
                        sO, o_smem_layout_staged.inner
                    )
                    for chunk_iter in cutlass.range(num_chunks_b):
                        need_kv_mma = (chunk_iter < num_chunks_b - 1) or end_is_full
                        (
                            load_v_consumer,
                            load_gate_consumer,
                            cg1_shared_acc_consumer,
                            kv_acc_consumer,
                            q_state_acc_consumer,
                            kv_acc_producer,
                            state_inp_ready_producer,
                            vks_ready_producer,
                            nv_ready_producer,
                            decay_v_ready_producer,
                            o_store_producer,
                            checkpoint_offset,
                        ) = self.compute_group_1_chunk_dec(
                            tidx,
                            tmem_ptr,
                            scale,
                            (tiled_mma_qs, tiled_mma_qkv, tiled_mma_kv),
                            (sV_pisl, sCumsumlog, sCumprod, sO_pisl),
                            (
                                mS_checkpoints,
                                checkpoint_offset,
                                checkpoint_every_n_tokens,
                                slot_checkpoint_args,
                            ),
                            (
                                load_v_consumer,
                                load_gate_consumer,
                                cg1_shared_acc_consumer,
                                kv_acc_consumer,
                                q_state_acc_consumer,
                                kv_acc_producer,
                                state_inp_ready_producer,
                                vks_ready_producer,
                                nv_ready_producer,
                                decay_v_ready_producer,
                                o_store_producer,
                            ),
                            (chunk_iter, head_idx, seqlen_b, need_kv_mma),
                            (mS_init, mS_indices, batch_idx, use_direct_init),
                        )
                    if end_is_full:
                        kv_acc_consumer = self._store_end_checkpoint_dec(
                            tidx,
                            head_idx,
                            tmem_ptr,
                            tiled_mma_kv,
                            kv_acc_consumer,
                            seqlen_b,
                            mS_checkpoints,
                            slot_final_args,
                        )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            cute.arch.fence_view_async_tmem_load()
            self.tmem_dealloc_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
            o_store_producer.tail()
            state_inp_ready_producer.tail()

        # ==============================================================
        # CG0 MMA ISSUER (warp 8: KK/QK)
        # ==============================================================
        elif warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, _, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[batch_idx + 1] - batch_start)
                num_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                for _chunk_idx in cutlass.range(num_chunks_b):
                    (
                        cg0_shared_acc_producer,
                        load_k_consumer,
                        load_q_consumer,
                    ) = self.mma_cg0_single(
                        tmem_ptr,
                        (tiled_mma_qk, tiled_mma_qkv),
                        (sQ, sK),
                        (cg0_shared_acc_producer, load_k_consumer, load_q_consumer),
                    )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            cg0_shared_acc_producer.tail()

        # ==============================================================
        # CG1 MMA ISSUER (warp 10: KS/QS/NV/QKV + conditional KV)
        # ==============================================================
        elif warp_idx == self.mma_cg1_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            while work.is_valid_tile:
                batch_idx, _, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                seqlen_b = cutlass.Int32(cu_seqlens[batch_idx + 1] - batch_start)
                num_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                end_is_full = seqlen_b == num_chunks_b * self.b_t
                for chunk_idx in cutlass.range(num_chunks_b):
                    is_first_chunk = chunk_idx == 0
                    need_kv_mma = (chunk_idx < num_chunks_b - 1) or end_is_full
                    (
                        cg1_shared_acc_producer,
                        q_state_acc_producer,
                        kv_acc_producer,
                        load_k_consumer,
                        load_q_consumer,
                        a_inv_ready_consumer,
                        qk_ready_consumer,
                        state_inp_ready_consumer,
                        vks_ready_consumer,
                        nv_ready_consumer,
                        decay_v_ready_consumer,
                    ) = self.mma_cg1_chunk_dec(
                        tmem_ptr,
                        (tiled_mma_qs, tiled_mma_qkv, tiled_mma_qkv_ss, tiled_mma_kv),
                        (sQ, sK, sK_trans, sV, sAinv, sQk),
                        (
                            cg1_shared_acc_producer,
                            q_state_acc_producer,
                            kv_acc_producer,
                            load_k_consumer,
                            load_q_consumer,
                            a_inv_ready_consumer,
                            qk_ready_consumer,
                            state_inp_ready_consumer,
                            vks_ready_consumer,
                            nv_ready_consumer,
                            decay_v_ready_consumer,
                        ),
                        is_first_chunk,
                        need_kv_mma,
                    )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            cg1_shared_acc_producer.tail()
            q_state_acc_producer.tail()
            kv_acc_producer.tail()

        # ==============================================================
        # TMA LOAD WARP (warp 9)
        # ==============================================================
        elif warp_idx == self.tma_qkv_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            if work.is_valid_tile:
                tensormap_manager.init_tensormap_from_atom(
                    tma_q.atom, tensormap_q_ptr, self.tma_qkv_warp_id
                )
                tensormap_manager.init_tensormap_from_atom(
                    tma_k.atom, tensormap_k_ptr, self.tma_qkv_warp_id
                )
                tensormap_manager.init_tensormap_from_atom(
                    tma_v.atom, tensormap_v_ptr, self.tma_qkv_warp_id
                )
                tensormap_manager.fence_tensormap_initialization()
            while work.is_valid_tile:
                batch_idx, head_idx, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                batch_end = cu_seqlens[batch_idx + 1]
                seqlen_b = cutlass.Int32(batch_end - batch_start)
                num_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                if num_chunks_b > 0:
                    bounded_q = cute.make_tensor(
                        mQ.iterator,
                        cute.make_layout(
                            (batch_end, mQ.shape[1], mQ.shape[2]),
                            stride=(mQ.stride[0], mQ.stride[1], mQ.stride[2]),
                        ),
                    )
                    bounded_k = cute.make_tensor(
                        mK.iterator,
                        cute.make_layout(
                            (batch_end, mK.shape[1], mK.shape[2]),
                            stride=(mK.stride[0], mK.stride[1], mK.stride[2]),
                        ),
                    )
                    bounded_v = cute.make_tensor(
                        mV.iterator,
                        cute.make_layout(
                            (mV.shape[0], batch_end, mV.shape[2]),
                            stride=(mV.stride[0], mV.stride[1], mV.stride[2]),
                        ),
                    )
                    tensormap_manager.update_tensormap(
                        (bounded_q, bounded_k, bounded_v),
                        (tma_q.atom, tma_k.atom, tma_v.atom),
                        (tensormap_q_ptr, tensormap_k_ptr, tensormap_v_ptr),
                        self.tma_qkv_warp_id,
                        (None, None, None),
                    )
                    for chunk_idx in cutlass.range(num_chunks_b):
                        chunk_offset = batch_start + chunk_idx * self.b_t
                        load_q_producer, load_k_producer, load_v_producer = (
                            self.tma_qkv_warp(
                                (tiled_mma_qk, tiled_mma_qkv_ss, tiled_mma_kv),
                                (tma_q, tma_k, tma_v),
                                (sQ, sK, sV),
                                (load_q_producer, load_k_producer, load_v_producer),
                                (chunk_offset, chunk_idx, batch_idx, head_idx),
                                (
                                    tensormap_manager,
                                    tensormap_q_ptr,
                                    tensormap_k_ptr,
                                    tensormap_v_ptr,
                                ),
                            )
                        )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            load_q_producer.tail()
            load_k_producer.tail()
            load_v_producer.tail()

        # ==============================================================
        # EPILOGUE + GATE/BETA WARP (warp 11)
        # ==============================================================
        if warp_idx == self.epilogue_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            scheduler = GDNTileScheduler.create(
                scheduler_params, (bidx, bidy, bidz), grid_dim
            )
            work = scheduler.initial_work_tile_info()
            if work.is_valid_tile:
                tensormap_manager.init_tensormap_from_atom(
                    tma_o.atom, tensormap_o_ptr, self.epilogue_warp_id
                )
                tensormap_manager.fence_tensormap_initialization()
            while work.is_valid_tile:
                batch_idx, head_idx, _ = work.tile_idx
                batch_start = cu_seqlens[batch_idx]
                batch_end = cu_seqlens[batch_idx + 1]
                seqlen_b = cutlass.Int32(batch_end - batch_start)
                num_chunks_b = cute.ceil_div(seqlen_b, self.b_t)
                if num_chunks_b > 0:
                    bounded_o = cute.make_tensor(
                        mO.iterator,
                        cute.make_layout(
                            (mO.shape[0], batch_end, mO.shape[2]),
                            stride=(mO.stride[0], mO.stride[1], mO.stride[2]),
                        ),
                    )
                    prefetch_n = num_chunks_b if num_chunks_b < 4 else cutlass.Int32(4)
                    for prefetch_idx in cutlass.range(prefetch_n):
                        prefetch_offset = batch_start + prefetch_idx * self.b_t
                        is_last_tile = prefetch_idx >= num_chunks_b - 1
                        load_gate_producer, load_beta_producer = (
                            self.load_gate_beta_warp(
                                tidx,
                                (mGate, mBeta),
                                (sCumsumlog, sCumprod, sBeta),
                                (load_gate_producer, load_beta_producer),
                                (prefetch_offset, head_idx, is_last_tile, batch_end),
                            )
                        )
                    tensormap_manager.update_tensormap(
                        (bounded_o,),
                        (tma_o.atom,),
                        (tensormap_o_ptr,),
                        self.epilogue_warp_id,
                        (None,),
                    )
                    tensormap_manager.fence_tensormap_update(tensormap_o_ptr)
                    for chunk_idx in cutlass.range(num_chunks_b):
                        prefetch_idx = chunk_idx + 4
                        if prefetch_idx < num_chunks_b:
                            prefetch_offset = batch_start + prefetch_idx * self.b_t
                            is_last_tile = prefetch_idx >= num_chunks_b - 1
                            load_gate_producer, load_beta_producer = (
                                self.load_gate_beta_warp(
                                    tidx,
                                    (mGate, mBeta),
                                    (sCumsumlog, sCumprod, sBeta),
                                    (load_gate_producer, load_beta_producer),
                                    (prefetch_offset, head_idx, is_last_tile, batch_end),
                                )
                            )
                        chunk_offset = batch_start + chunk_idx * self.b_t
                        o_store_consumer = self.epilogue_warp(
                            (sO,),
                            (tma_o,),
                            (o_store_consumer,),
                            (head_idx, chunk_offset),
                            (tensormap_manager, tensormap_o_ptr),
                        )
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            load_gate_producer.tail()
            load_beta_producer.tail()


def bi_gdn_cute_decode_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    state_checkpoints: torch.Tensor,
    checkpoint_cu_starts: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_every_n_tokens: int = 64,
    scale: Optional[float] = None,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch the 0-bit 1-chunk CuTe-DSL Blackwell GDN decode kernel."""
    _, HQ, DK = q.shape
    _, HV, DV = v.shape
    B = cu_seqlens.shape[0] - 1
    if scale is None:
        scale = 1.0 / math.sqrt(DK)

    target = gdn_device_target(q.device)
    pools = (initial_state, state_checkpoints)
    state_stride_div = _state_stride_divisibility(pools, DK)
    num_sm = get_num_sm(q.device)
    cache_key = (
        "bi_gdn_decode_1chunk_v5",
        target.compile_key,
        num_sm,
        str(q.dtype),
        str(initial_state.dtype),
        HQ,
        HV,
        str(cu_seqlens.dtype),
        str(state_indices.dtype),
        str(checkpoint_cu_starts.dtype),
        str(checkpoint_state_indices.dtype),
        state_stride_div,
    )
    cache = _DECODE_CACHE.get(cache_key)
    if cache is None:
        torch_to_cutlass = {
            torch.bfloat16: cutlass.BFloat16,
            torch.float16: cutlass.Float16,
            torch.float32: cutlass.Float32,
        }
        io_dtype = torch_to_cutlass[q.dtype]
        state_dtype = torch_to_cutlass[initial_state.dtype]
        gdn = GatedDeltaNetDecodeChunkKernel(
            io_dtype=io_dtype,
            inverse_dtype=io_dtype,
            acc_dtype=cutlass.Float32,
            state_dtype=state_dtype,
            mma_tiler_qk=(64, 64, 128),
            mma_tiler_qs=(128, 64, 128),
            mma_tiler_qkv=(128, 64, 64),
            mma_tiler_kv=(128, 128, 64),
            max_active_clusters=num_sm,
            num_sm=num_sm,
            is_GQA=(HQ >= HV),
            use_initial_state=True,
            store_final_state=False,
            enable_checkpoints=True,
            is_persistent=True,
            state_stride_divisibility=state_stride_div,
            use_output_state_indices=False,
            use_checkpoint_state_indices=True,
            use_prefix_lens=False,
        )
        load_align = _state_align(initial_state)
        store_align = _state_align(state_checkpoints)
        q_cute = from_dlpack(q, assumed_align=16)
        q_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2), divisibility=1)
        k_cute = from_dlpack(k, assumed_align=16)
        k_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2), divisibility=1)
        v_cute = from_dlpack(v, assumed_align=16)
        v_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2), divisibility=1)
        g_cute = from_dlpack(g, assumed_align=16)
        g_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        b_cute = from_dlpack(beta, assumed_align=16)
        b_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        o_cute = from_dlpack(output, assumed_align=16)
        o_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2), divisibility=1)
        cu_cute = from_dlpack(cu_seqlens, assumed_align=4).mark_layout_dynamic()
        s_in_cute = from_dlpack(initial_state, assumed_align=load_align)
        _mark_state_layout(s_in_cute, True, DK)
        s_idx_cute = from_dlpack(state_indices, assumed_align=4).mark_layout_dynamic()
        s_ck_cute = from_dlpack(state_checkpoints, assumed_align=store_align)
        _mark_state_layout(s_ck_cute, True, DK)
        cu_ck_cute = from_dlpack(checkpoint_cu_starts, assumed_align=4).mark_layout_dynamic()
        ck_idx_cute = from_dlpack(checkpoint_state_indices, assumed_align=4).mark_layout_dynamic()

        ws_size = GatedDeltaNetChunkedKernel.get_workspace_size(num_sm, B, HQ, HV, True)
        ws_tmp = torch.empty(ws_size, dtype=torch.int8, device=q.device)
        ws_cute = from_dlpack(ws_tmp, assumed_align=16)
        stream = cuda.CUstream(torch.cuda.current_stream(device=q.device).cuda_stream)

        import hashlib
        key_hash = hashlib.sha256(repr(cache_key).encode()).hexdigest()[:24]
        compiled = build_and_load_cute_dsl_kernel(
            "bi_gdn_decode_1chunk",
            f"bi_gdn_decode_1chunk_{target.compile_key}_{key_hash}",
            lambda: cute.compile[
                gdn_compile_options(q.device, cute.EnableTVMFFI(True), cute.OptLevel(3))
            ](
                gdn,
                q_cute,
                k_cute,
                v_cute,
                g_cute,
                b_cute,
                o_cute,
                cu_cute,
                s_in_cute,
                None,
                s_idx_cute,
                s_ck_cute,
                cu_ck_cute,
                None,
                ck_idx_cute,
                None,
                checkpoint_every_n_tokens,
                scale,
                ws_cute,
                stream,
            ),
            extra_key_files=(__file__,),
        )
        cache = {"compiled": compiled, "num_sm": num_sm}
        _DECODE_CACHE[cache_key] = cache

    compiled = cache["compiled"]
    num_sm = cache["num_sm"]
    ws_size = GatedDeltaNetChunkedKernel.get_workspace_size(num_sm, B, HQ, HV, True)
    if workspace is None or workspace.numel() < ws_size:
        workspace = torch.empty(ws_size, dtype=torch.int8, device=q.device)
    stream = cuda.CUstream(torch.cuda.current_stream(device=q.device).cuda_stream)
    compiled(
        q,
        k,
        v,
        g,
        beta,
        output,
        cu_seqlens,
        initial_state,
        None,
        state_indices,
        state_checkpoints,
        checkpoint_cu_starts,
        None,
        checkpoint_state_indices,
        None,
        checkpoint_every_n_tokens,
        scale,
        workspace[:ws_size],
        stream,
    )
    return output
