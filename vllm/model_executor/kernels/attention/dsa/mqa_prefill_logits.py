# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from https://github.com/nkavassalis/spark-tuning
# (nemochonk/patch_indexer_heads.py), MIT License
# Copyright (c) 2026 Nick Kavassalis
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""FP8 MQA prefill logits over the indexer's real heads, without head padding."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(
    do_not_specialize=["num_rows", "num_keys", "out_s0"],
    do_not_specialize_on_alignment=["ks_ptr", "ke_ptr"],
)
def _mqa_prefill_logits_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    weights_ptr,
    ks_ptr,
    ke_ptr,
    out_ptr,
    num_rows,
    num_keys,
    q_s0,
    q_s1,
    k_s0,
    weights_s0,
    out_s0,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    key_start = tl.program_id(1) * BLOCK_N
    keys = key_start + tl.arange(0, BLOCK_N)
    row_mask = rows < num_rows
    ks = tl.load(ks_ptr + rows, mask=row_mask, other=2147483647)
    ke = tl.load(ke_ptr + rows, mask=row_mask, other=0)
    # No row of this tile reads these keys.
    if key_start >= tl.max(ke, axis=0):
        return
    if key_start + BLOCK_N <= tl.min(ks, axis=0):
        return

    dims = tl.arange(0, HEAD_DIM)
    key_mask = keys < num_keys
    k = tl.load(
        k_ptr + keys[:, None] * k_s0 + dims[None, :], mask=key_mask[:, None], other=0.0
    )
    k_scale = tl.load(k_scale_ptr + keys, mask=key_mask, other=0.0)
    logits = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for head in tl.static_range(N_HEADS):
        q = tl.load(
            q_ptr + rows[:, None] * q_s0 + head * q_s1 + dims[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        weight = tl.load(weights_ptr + rows * weights_s0 + head, mask=row_mask, other=0)
        score = tl.dot(q, tl.trans(k)) * k_scale[None, :]
        logits += tl.maximum(score, 0.0) * weight[:, None]

    valid = (keys[None, :] >= ks[:, None]) & (keys[None, :] < ke[:, None])
    tl.store(
        out_ptr + rows[:, None].to(tl.int64) * out_s0 + keys[None, :] - ks[:, None],
        logits,
        mask=valid & row_mask[:, None],
    )


def mqa_prefill_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    num_heads: int,
) -> torch.Tensor:
    """`fp8_fp4_mqa_logits` over the first `num_heads` heads of an FP8 `q`."""
    num_rows, num_keys = q.shape[0], k.shape[0]
    out = torch.empty((num_rows, max_seqlen_k), dtype=torch.float32, device=q.device)
    # Fastest tile on SM120 for 1K to 262K keys.
    block_m, block_n = 32, 256
    grid = (triton.cdiv(num_rows, block_m), triton.cdiv(num_keys, block_n))
    _mqa_prefill_logits_kernel[grid](
        q,
        k,
        k_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out,
        num_rows,
        num_keys,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        weights.stride(0),
        out.stride(0),
        N_HEADS=num_heads,
        HEAD_DIM=q.shape[-1],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return out
