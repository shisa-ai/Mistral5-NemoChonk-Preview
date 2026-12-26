# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MQA scoring + top-k over one request's paged FP8 indexer keys (SM120)"""

import functools

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_PAGE_SIZE = 64
_HEAD_DIM = 128
_ROW_BYTES = _HEAD_DIM + 4  # FP8 key + FP32 scale
_Q_TILE = 16  # query rows one CTA scores together
_MAX_HEADS = 14
_MAX_TOPK = 2048
# Smaller chunks run as fast on the dense path.
_MIN_KEYS = 1 << 15
_MIN_ROWS = 512


def use_paged_mqa_topk(
    *, num_heads: int, head_dim: int, topk: int, block_size: int, fp4_cache: bool
) -> bool:
    """Whether an indexer's long prefills may use `paged_mqa_topk`. Ties at the
    k-th score are taken in atomic order, so batch-invariant mode stays dense."""
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and not envs.VLLM_BATCH_INVARIANT
        and not fp4_cache
        and 0 < num_heads <= _MAX_HEADS
        and head_dim == _HEAD_DIM
        and 0 < topk <= _MAX_TOPK
        and block_size == _PAGE_SIZE
        and _kernel_available()
    )


def paged_mqa_topk_request(num_keys: int, num_rows: int) -> bool:
    """Whether a request is long enough to get its own `paged_mqa_topk` chunk."""
    return num_keys >= _MIN_KEYS and num_rows >= _MIN_ROWS


@functools.cache
def _kernel_available() -> bool:
    try:
        import vllm.third_party.b12x_dsa_indexer.fp8_prefill_fused  # noqa: F401
    except ImportError:
        return False
    return True


@functools.cache
def _build_kernel(num_heads: int, topk: int, carry_cap: int):
    from vllm.third_party.b12x_dsa_indexer.fp8_prefill_fused import (
        MultiQueryFusedFP8Kernel,
    )

    return MultiQueryFusedFP8Kernel(
        num_heads=num_heads,
        topk=topk,
        q_tile=_Q_TILE,
        carry_cap=carry_cap,
        output_physical_slots=False,
        write_scores=False,
        weights_bf16=False,
    )


def paged_mqa_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Select each row's top-k keys without materializing its logits.

    q: [rows, heads, 128] fp8 e4m3; weights: [rows, heads] fp32; kv_cache:
    [blocks, 64, 132] indexer cache; block_table: [blocks] int32 of the one
    request all rows belong to; lengths: [rows] int32, row `r` sees keys
    `[0, lengths[r])`; output: contiguous [rows, k] int32, filled as
    `ops.top_k_per_row_prefill` does: unordered, `-1` past the visible keys.
    """
    import cutlass
    from b12x._lib.compiler import KernelCompileSpec, launch, tensor_compile_fact
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import from_dlpack

    logger.info_once("Using the fused paged MQA+top-k prefill kernel (FP8, SM120).")
    rows, num_heads, _ = q.shape
    topk = output.shape[1]
    carry_cap = -(-max(2 * topk, topk + 1024) // 512) * 512
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    num_ctas = min(-(-rows // _Q_TILE), sms)
    carry = torch.empty(
        num_ctas * _Q_TILE * carry_cap, dtype=torch.int64, device=q.device
    )
    cache = kv_cache.view(torch.uint8)
    output = output.view(-1)
    # The kernel offsets the cache pointer by page * stride itself; a one-page
    # view keeps CuTe's 32-bit tensor shape in range.
    page = cache.as_strided((_PAGE_SIZE * _ROW_BYTES,), (1,))
    tensors = (
        ("q", q.contiguous().view(torch.uint8).view(-1), cutlass.Uint8, 16),
        ("weights", weights.contiguous().view(-1), cutlass.Float32, 4),
        ("cache", page, cutlass.Uint8, 16),
        ("block_table", block_table.contiguous(), cutlass.Int32, 4),
        ("lengths", lengths, cutlass.Int32, 4),
        ("active_width", lengths, cutlass.Int32, 4),
        ("carry", carry, cutlass.Uint64, 8),
        ("indices", output, cutlass.Int32, 4),
        ("scores", output.view(torch.float32), cutlass.Float32, 4),
    )
    args = []
    for _, tensor, dtype, align in tensors:
        arg = from_dlpack(tensor, assumed_align=align)
        arg.element_type = dtype
        args.append(arg.mark_layout_dynamic(leading_dim=0))
    args += [
        cutlass.Int32(rows),
        cutlass.Int32(block_table.shape[0]),
        cutlass.Int32(cache.shape[0]),
        cutlass.Int64(cache.stride(0)),
        cutlass.Int32(0),  # no active_width
        cutlass.Int32(num_ctas),
        CUstream(torch.cuda.current_stream().cuda_stream),
    ]
    facts = tuple(
        tensor_compile_fact(name, tensor, dynamic_dims=(0,))
        for name, tensor, _, _ in tensors
    )
    launch(
        _build_kernel(num_heads, topk, carry_cap),
        compile_spec=KernelCompileSpec.from_key(
            "vllm.dsa.paged_mqa_topk",
            1,
            (*facts, (num_heads, topk, carry_cap)),
            labels=(*(name for name, *_ in tensors), "policy"),
        ),
        compile_args=tuple(args),
        runtime_args=tuple(args),
    )
