# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scoring only the indexer's real heads matches DeepGEMM on the padded query."""

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("only SM12x uses this kernel", allow_module_level=True)

from vllm.model_executor.kernels.attention.dsa.mqa_prefill_logits import (  # noqa: E402
    mqa_prefill_logits,
)
from vllm.utils.deep_gemm import fp8_fp4_mqa_logits  # noqa: E402


@pytest.mark.parametrize("num_rows,num_keys", [(1, 1), (33, 300), (512, 9000)])
@pytest.mark.parametrize("num_heads", [4, 8])
def test_matches_deep_gemm(num_rows: int, num_keys: int, num_heads: int):
    gen = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=gen)

    q = torch.zeros(num_rows, 32, 128, device="cuda")
    q[:, :num_heads] = randn(num_rows, num_heads, 128)
    q = q.to(torch.float8_e4m3fn)
    weights = torch.zeros(num_rows, 32, device="cuda")
    weights[:, :num_heads] = randn(num_rows, num_heads)
    k = randn(num_keys, 128).to(torch.float8_e4m3fn)
    k_scale = randn(num_keys).abs() + 0.1

    # Two packed requests: the later rows start at a nonzero key.
    split = num_keys // 2 if num_rows > 1 else 0
    rows = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    ks = torch.where(rows < num_rows // 2, 0, split).int()
    ke = torch.minimum(
        torch.where(rows < num_rows // 2, split, num_keys), ks + 1 + rows * 16
    ).int()

    out = mqa_prefill_logits(q, k, k_scale, weights, ks, ke, num_keys, num_heads)
    ref = fp8_fp4_mqa_logits((q, None), (k, k_scale), weights, ks, ke, num_keys)
    valid = torch.arange(num_keys, device="cuda")[None] < (ke - ks)[:, None]
    assert valid.any(dim=1).all()
    torch.testing.assert_close(out[valid], ref[valid], rtol=1e-5, atol=1e-4)


def test_shapes_share_one_compiled_variant(monkeypatch: pytest.MonkeyPatch):
    """Prompt lengths must not trigger JIT compilation after warmup."""
    from triton import knobs

    def run(num_rows: int, num_keys: int, start: int):
        bounds = torch.zeros(start + num_rows, dtype=torch.int32, device="cuda")
        mqa_prefill_logits(
            torch.zeros(num_rows, 32, 128, dtype=torch.float8_e4m3fn, device="cuda"),
            torch.zeros(num_keys, 128, dtype=torch.float8_e4m3fn, device="cuda"),
            torch.ones(num_keys, device="cuda"),
            torch.zeros(num_rows, 32, device="cuda"),
            bounds[start:],
            (bounds + num_keys)[start:],
            num_keys,
            4,
        )

    run(512, 8192, 0)
    compiled = []
    monkeypatch.setattr(
        knobs.runtime, "jit_post_compile_hook", lambda **kwargs: compiled.append(1)
    )
    for num_rows, num_keys, start in [(1, 1, 0), (33, 16021, 0), (16, 300, 1)]:
        run(num_rows, num_keys, start)
    assert not compiled
