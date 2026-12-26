# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused paged indexer selects the dense path's top-k scores."""

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("only SM12x uses this kernel", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.kernels.attention.dsa.mqa_prefill_logits import (  # noqa: E402
    mqa_prefill_logits,
)
from vllm.model_executor.kernels.attention.dsa.paged_mqa_topk import (  # noqa: E402
    paged_mqa_topk,
)
from vllm.v1.attention.backends.mla.indexer import (  # noqa: E402
    DeepseekV32IndexerMetadataBuilder,
)

BLOCK = 64


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("num_rows,num_keys", [(1, 1), (40, 3000), (700, 40000)])
@pytest.mark.parametrize("scores", ["random", "rising", "ties"])
def test_matches_dense(num_rows: int, num_keys: int, topk: int, scores: str):
    gen = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=gen)

    num_heads, blocks = 4, -(-num_keys // BLOCK)
    q = torch.zeros(num_rows, 32, 128, device="cuda")
    q[:, :num_heads] = randn(num_rows, num_heads, 128)
    q = q.to(torch.float8_e4m3fn)
    weights = torch.zeros(num_rows, 32, device="cuda")
    weights[:, :num_heads] = randn(num_rows, num_heads)

    # Shuffled pages in a larger cache, read back through the serving gather.
    cache = torch.zeros(2 * blocks, BLOCK, 132, dtype=torch.uint8, device="cuda")
    pages = torch.randperm(2 * blocks, device="cuda", generator=gen)[:blocks].int()
    keys = randn(blocks, BLOCK * 128)
    if scores == "ties":
        keys = keys[:, :128].repeat(1, BLOCK)
    scales = randn(blocks * BLOCK).abs() + 0.1
    if scores == "ties":
        scales.fill_(1)
    elif scores == "rising":
        scales *= torch.linspace(0.1, 10, blocks * BLOCK, device="cuda")
    flat = cache.view(2 * blocks, -1)
    flat[pages.long(), : BLOCK * 128] = keys.to(torch.float8_e4m3fn).view(torch.uint8)
    flat[pages.long(), BLOCK * 128 :] = scales.view(torch.uint8).view(blocks, -1)
    kv_cache = cache.view(torch.float8_e4m3fn)
    k = torch.empty(num_keys, 128, dtype=torch.float8_e4m3fn, device="cuda")
    k_scale = torch.empty(num_keys, 4, dtype=torch.uint8, device="cuda")
    bounds = torch.tensor([0, num_keys], dtype=torch.int32, device="cuda")
    ops.cp_gather_indexer_k_quant_cache(kv_cache, k, k_scale, pages[None], bounds)

    rows = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    lengths = (num_keys - num_rows + 1 + rows).clamp_min(0)
    out = torch.full((num_rows, topk), -2, dtype=torch.int32, device="cuda")
    paged_mqa_topk(
        q[:, :num_heads], weights[:, :num_heads], kv_cache, pages, lengths, out
    )

    logits = mqa_prefill_logits(
        q,
        k,
        k_scale.view(torch.float32).squeeze(-1),
        weights,
        torch.zeros_like(lengths),
        lengths,
        num_keys,
        num_heads,
    )
    hidden = torch.arange(num_keys, device="cuda")[None] >= lengths[:, None]
    logits.masked_fill_(hidden, -torch.inf)
    n = min(topk, num_keys)
    expected = logits.topk(n).values
    ids = out.sort(descending=True).values
    visible = torch.arange(topk, device="cuda")[None] < lengths[:, None]
    assert torch.equal(ids >= 0, visible)
    assert (ids < lengths[:, None]).all()
    assert ((ids[:, 1:] < ids[:, :-1]) | ~visible[:, 1:]).all()
    selected = logits.gather(1, ids[:, :n].clamp_min(0).long())
    selected = selected.masked_fill(~visible[:, :n], -torch.inf)
    torch.testing.assert_close(
        selected.sort(descending=True).values, expected, rtol=1e-5, atol=1e-4
    )


def test_long_requests_get_their_own_chunk():
    split = DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks
    lens = torch.tensor([1000, 100_000, 2000, 3000, 100_000])
    rows = torch.tensor([1000, 4000, 100, 200, 100])
    chunks = split(lens, rows, 1 << 20, 512 << 20, 3, paged_mqa_topk_eligible=True)
    assert chunks == [
        (slice(3, 4), slice(0, 1000)),
        (slice(4, 5), slice(0, 4000)),
        (slice(5, 8), slice(0, 400)),
    ]
    dense = split(lens, rows, 1 << 20, 512 << 20, 3)
    assert max(q.stop - q.start for r, q in dense if r == slice(4, 5)) < 4000
