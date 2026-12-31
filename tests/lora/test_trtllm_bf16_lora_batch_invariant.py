# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch invariance of the FlashInfer BF16 experts with LoRA: the output bits of a token
do not depend on the other tokens of the batch, nor on their adapters.

Run alone: VLLM_BATCH_INVARIANT=1 pytest tests/lora/test_trtllm_bf16_lora_batch_invariant.py
"""

import os

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] != 10
        or os.environ.get("VLLM_BATCH_INVARIANT") != "1",
        reason="needs an SM100 GPU and VLLM_BATCH_INVARIANT=1",
    ),
    pytest.mark.skip_global_cleanup,
]

# Qwen4-35B-A3B: experts, expert width, hidden size, experts per token.
E, N, K, TOPK = 256, 512, 2048, 8
MAX_LORAS = 4


def randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def make_weights():
    """Plain [gate | up] and down weights."""
    return randn(E, 2 * N, K, seed=1, scale=0.02), randn(E, K, N, seed=2, scale=0.02)


def make_context(rank, max_tokens):
    from vllm.config.lora import LoRAConfig
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

    lora_config = LoRAConfig(
        max_lora_rank=32,
        max_expert_lora_rank=rank,
        max_loras=MAX_LORAS,
        lora_dtype=torch.bfloat16,
    )
    wrapper = PunicaWrapperGPU(
        max_tokens, max_tokens, torch.device("cuda"), lora_config=lora_config
    )

    def factors(out_dim, in_dim, seed):
        a = randn(MAX_LORAS, E, rank, in_dim, seed=seed, scale=0.02)
        b = randn(MAX_LORAS, E, out_dim, rank, seed=seed + 1, scale=0.02)
        return a, b

    gate, up, down = factors(N, K, 10), factors(N, K, 20), factors(K, N, 30)
    return MoELoRAContext(
        w13_lora_a_stacked=(gate[0], up[0]),
        w13_lora_b_stacked=(gate[1], up[1]),
        w2_lora_a_stacked=(down[0],),
        w2_lora_b_stacked=(down[1],),
        adapter_enabled=torch.ones(MAX_LORAS + 1, dtype=torch.int, device="cuda"),
        max_loras=MAX_LORAS,
        top_k=TOPK,
        w13_num_slices=2,
        fully_sharded=False,
        tp_rank=0,
        tp_size=1,
        local_num_experts=E,
        punica_wrapper=wrapper,
        use_tuned_config=False,
    )


def map_tokens(context, adapters):
    """`adapters[t]`: adapter of token t, 1..MAX_LORAS, or 0 for the base model."""
    from vllm.lora.layers import LoRAMapping

    mapping = LoRAMapping(tuple(adapters), (0,), is_prefill=True)
    ids = list(range(1, MAX_LORAS + 1))
    context.punica_wrapper.update_metadata(mapping, ids, MAX_LORAS, 1)


def make_experts(rank=4, max_tokens=20000):
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
        TrtLlmBf16LoRAExperts,
    )
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        convert_moe_weights_to_flashinfer_trtllm_block_layout,
    )

    config = make_dummy_moe_config(
        num_experts=E, experts_per_token=TOPK, hidden_dim=K, intermediate_size=N
    )
    config.routing_method = RoutingMethodType.Renormalize
    experts = TrtLlmBf16LoRAExperts(config, FUSED_MOE_UNQUANTIZED_CONFIG)
    context = make_context(rank, max_tokens)
    experts.set_lora_context(context)
    weights = convert_moe_weights_to_flashinfer_trtllm_block_layout({}, *make_weights())
    return experts, context, weights


def make_inputs(num_tokens):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )

    x = randn(num_tokens, K, seed=3)
    # Peaked logits: the busy and the idle experts of a real batch.
    logits = randn(num_tokens, E, seed=4) + randn(1, E, seed=5)
    return x, logits, fused_topk(x, logits.bfloat16(), TOPK, True)[:2]


def apply(experts, weights, x, topk_weights, topk_ids):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    output = torch.empty_like(x)
    empty = torch.empty(0, device="cuda")
    experts.apply(
        output=output,
        hidden_states=x,
        w1=weights[0],
        w2=weights[1],
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=E,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=empty,
        workspace2=empty,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return output


def subsets(num_tokens):
    """Row subsets around the size limits of the LoRA kernels, in order and shuffled."""
    g = torch.Generator().manual_seed(6)
    for size in (1, 2, 4, 5, 16, 17, 33, 128, 255, 256, 257, 1000, 4097, num_tokens):
        rows = torch.randperm(num_tokens, generator=g)[:size]
        yield rows.cuda()
        yield rows.sort().values.cuda()


@pytest.mark.parametrize("rank", [4, 8, 16, 32])
@torch.inference_mode()
def test_rows_do_not_depend_on_the_batch(rank):
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    init_batch_invariance()
    num_tokens = 17000
    experts, context, weights = make_experts(rank)
    x, _, (topk_weights, topk_ids) = make_inputs(num_tokens)
    adapters = torch.arange(num_tokens) % (MAX_LORAS + 1)
    map_tokens(context, adapters.tolist())
    full = apply(experts, weights, x, topk_weights, topk_ids)
    assert full.isfinite().all()

    for rows in subsets(num_tokens):
        map_tokens(context, adapters[rows.cpu()].tolist())
        part = apply(experts, weights, x[rows], topk_weights[rows], topk_ids[rows])
        bad = (part != full[rows]).any(dim=-1)
        assert not bad.any(), f"{len(rows)} tokens: {int(bad.sum())} rows differ"

    # Base-model tokens in a batch without any adapter.
    base = (adapters == 0).nonzero().flatten().cuda()
    for rows in (base[:1], base[:200], base):
        map_tokens(context, [0] * len(rows))
        part = apply(experts, weights, x[rows], topk_weights[rows], topk_ids[rows])
        assert torch.equal(part, full[rows]), f"{len(rows)} base tokens"

    # The adapters matter, or the checks above mean little.
    map_tokens(context, [0] * num_tokens)
    plain = apply(experts, weights, x, topk_weights, topk_ids)
    changed = (plain != full).any(dim=-1).cpu()
    assert changed[adapters != 0].all() and not changed[adapters == 0].any()


@torch.inference_mode()
def test_routing_does_not_depend_on_the_batch():
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )

    x, logits, (topk_weights, topk_ids) = make_inputs(17000)
    for rows in subsets(17000):
        w, i = fused_topk(x[rows], logits[rows], TOPK, True)[:2]
        assert torch.equal(w, topk_weights[rows]) and torch.equal(i, topk_ids[rows])


@torch.inference_mode()
def test_output_matches_fp64_reference():
    rank = 4
    experts, context, weights = make_experts(rank)
    x, _, (topk_weights, topk_ids) = make_inputs(300)
    adapters = torch.arange(300) % (MAX_LORAS + 1)
    map_tokens(context, adapters.tolist())
    out = apply(experts, weights, x, topk_weights, topk_ids).double()

    gate_up, down = (w.double() for w in make_weights())
    ref = torch.zeros_like(out)
    for t in range(300):
        for k in range(TOPK):
            e, slot = int(topk_ids[t, k]), int(adapters[t]) - 1
            h = gate_up[e] @ x[t].double()
            gate, up = h[:N], h[N:]
            pairs = [None] * 3
            if slot >= 0:
                a13, b13 = context.w13_lora_a_stacked, context.w13_lora_b_stacked
                a2, b2 = context.w2_lora_a_stacked, context.w2_lora_b_stacked
                pairs = [
                    (a[slot, e].double(), b[slot, e].double())
                    for a, b in zip((*a13, *a2), (*b13, *b2))
                ]
                gate = gate + pairs[0][1] @ (pairs[0][0] @ x[t].double())
                up = up + pairs[1][1] @ (pairs[1][0] @ x[t].double())
            act = torch.nn.functional.silu(gate) * up
            y = down[e] @ act
            if slot >= 0:
                y = y + pairs[2][1] @ (pairs[2][0] @ act)
            ref[t] += topk_weights[t, k].double() * y
    err = (out - ref).norm(dim=-1) / ref.norm(dim=-1)
    assert err.max() < 0.03, float(err.max())
