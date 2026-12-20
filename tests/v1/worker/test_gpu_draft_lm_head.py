# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
    refresh_quantized_lm_heads,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.platforms import current_platform
from vllm.v1.worker.gpu_worker import Worker

# Not a multiple of the vocab padding, so the head has padded rows.
VOCAB, HIDDEN = 4000, 512
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Marlin needs CUDA"
)
# NVFP4 needs a CUDA W4A16 kernel; ROCm only runs the fp8 cases.
requires_nvfp4 = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="nvfp4 needs a CUDA W4A16 kernel"
)
NVFP4 = pytest.param("nvfp4", marks=requires_nvfp4)


def _target_head(monkeypatch, seed: int = 0) -> ParallelLMHead:
    # Online methods read the model dtype from the current config.
    model_config = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
        lambda: SimpleNamespace(model_config=model_config),
    )
    head = ParallelLMHead(VOCAB, HIDDEN, disable_tp=True)
    gen = torch.Generator().manual_seed(seed)
    head.weight.data.copy_(torch.randn(head.weight.shape, generator=gen) * 0.02)
    return head.to("cuda", torch.bfloat16)


def _tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return dict(module.named_parameters()) | dict(module.named_buffers())


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "max_rel_err", "min_top1"),
    [("fp8", 0.05, 0.9), pytest.param("nvfp4", 0.15, 0.75, marks=requires_nvfp4)],
)
def test_tracks_bf16_head_through_logits_processor(
    default_vllm_config, dist_init, monkeypatch, quantization, max_rel_err, min_top1
):
    head = _target_head(monkeypatch)
    target_weight = head.weight.detach().clone()
    draft_head = quantized_lm_head_copy(head, quantization)

    assert isinstance(draft_head, ParallelLMHead)
    # The source head keeps its bf16 weight, and no bf16 copy is kept around.
    assert torch.equal(head.weight, target_weight)
    assert draft_head.weight.dtype != torch.bfloat16

    logits_processor = LogitsProcessor(VOCAB)
    hidden = torch.randn(2048, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ref = logits_processor(head, hidden).float()
    out = logits_processor(draft_head, hidden).float()
    assert out.shape == ref.shape == (2048, VOCAB)
    rel_err = ((out - ref).norm() / ref.norm()).item()
    top1 = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    assert rel_err < max_rel_err
    assert top1 > min_top1


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8", NVFP4])
def test_refresh_follows_target_update(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    """After the target's weights change, the copy is re-derived in place: it
    equals a fresh quantization of the new target, keeps its storage, and
    frees the temporary copy without waiting for the cycle collector."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    drafter.lm_head = quantized_lm_head_copy(head, quantization)
    ptrs = {k: t.data_ptr() for k, t in _tensors(drafter.lm_head).items()}

    new_weight = _target_head(monkeypatch, seed=1).weight.detach()
    head.weight.data.copy_(new_weight)
    gc.disable()
    try:
        allocated = torch.accelerator.memory_allocated()
        refresh_quantized_lm_heads(drafter)
        assert torch.accelerator.memory_allocated() == allocated
    finally:
        gc.enable()

    expected = _tensors(quantized_lm_head_copy(head, quantization))
    for name, tensor in _tensors(drafter.lm_head).items():
        assert tensor.data_ptr() == ptrs[name]
        if name != "workspace":
            assert torch.equal(tensor, expected[name]), name
    assert torch.equal(head.weight, new_weight)


def _draft_update_worker(vllm_config, drafter: torch.nn.Module, **engine) -> Worker:
    worker = object.__new__(Worker)
    worker.vllm_config = vllm_config
    worker.weight_transfer_engine = SimpleNamespace(
        supports_draft_weight_update=True,
        reset_weight_update_target=lambda: None,
        **engine,
    )
    worker.model_runner = SimpleNamespace(get_draft_model=lambda: drafter)
    worker._weight_update_active = False
    worker._incomplete_weight_updates = set()
    worker._kv_cache_reclaimable = False
    worker._weight_update_kv_cache_loan = ExitStack()
    worker._set_draft_weight_update_target = lambda: None  # type: ignore[method-assign]
    return worker


@requires_cuda
def test_draft_weight_update_refreshes_copy(
    default_vllm_config, dist_init, monkeypatch
):
    """A draft weight update can write a target weight the drafter shares, such
    as an embedding tied to the lm_head; the copy must follow it."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    drafter.lm_head = quantized_lm_head_copy(head, "fp8")
    worker = _draft_update_worker(
        default_vllm_config,
        drafter,
        start_weight_update=lambda: None,
        finish_weight_update=lambda: None,
    )

    worker.start_draft_weight_update()
    head.weight.data.copy_(_target_head(monkeypatch, seed=1).weight)
    worker.finish_weight_update()

    expected = _tensors(quantized_lm_head_copy(head, "fp8"))
    for name, tensor in _tensors(drafter.lm_head).items():
        assert torch.equal(tensor, expected[name]), name


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8", NVFP4])
def test_draft_weight_update_loads_lm_head(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    """A draft update carrying lm_head.weight loads the shared target head, as
    without quantization, and the copy is re-derived from it in place."""
    head = _target_head(monkeypatch)
    record_metadata_for_reloading(head)
    drafter = torch.nn.Module()
    draft_head = quantized_lm_head_copy(head, quantization)
    drafter.lm_head = draft_head
    ptrs = {k: t.data_ptr() for k, t in _tensors(draft_head).items()}
    new_weight = torch.randn(VOCAB, HIDDEN, device="cuda", dtype=torch.bfloat16)

    def load(update_info):
        param = drafter.get_parameter("lm_head.weight")
        getattr(param, "weight_loader", default_weight_loader)(param, new_weight)

    worker = _draft_update_worker(
        default_vllm_config,
        drafter,
        start_weight_update=lambda: initialize_layerwise_reload(drafter),
        update_weights=load,
        finish_weight_update=lambda: finalize_layerwise_reload(drafter, None),
    )
    worker.start_draft_weight_update()
    worker.update_weights({})
    worker.finish_weight_update()

    assert drafter.lm_head is draft_head
    assert torch.equal(head.weight[:VOCAB], new_weight)
    expected = _tensors(quantized_lm_head_copy(head, quantization))
    for name, tensor in _tensors(draft_head).items():
        assert tensor.data_ptr() == ptrs[name]
        if name != "workspace":
            assert torch.equal(tensor, expected[name]), name
    hidden = torch.randn(64, HIDDEN, device="cuda", dtype=torch.bfloat16)
    assert LogitsProcessor(VOCAB)(draft_head, hidden).isfinite().all()


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120), reason="SM12x MXFP8"
)
def test_mxfp8_target_refreshes_only_on_head_load(dist_init, tmp_path):
    from transformers import LlamaConfig

    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.online.lm_head import (
        restore_quantized_lm_heads,
        share_source_lm_heads,
        stash_lm_head_source_weight,
    )
    from vllm.model_executor.layers.quantization.online.mxfp8 import (
        Mxfp8OnlineLinearMethod,
    )
    from vllm.model_executor.model_loader.reload import finalize_layerwise_processing
    from vllm.utils.torch_utils import set_default_torch_dtype

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    config = VllmConfig(model_config=ModelConfig(model=str(tmp_path), dtype="bfloat16"))
    with (
        set_current_vllm_config(config),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        head = ParallelLMHead(
            4096, HIDDEN, quant_method=Mxfp8OnlineLinearMethod(), disable_tp=True
        )
        record_metadata_for_reloading(head)
        weight = torch.randn(
            4096, HIDDEN, generator=torch.Generator(device="cuda").manual_seed(7)
        )
        stash_lm_head_source_weight(head, weight)
        head.weight.weight_loader(head.weight, weight)
        finalize_layerwise_processing(head, config.model_config)
        draft = torch.nn.Module()
        draft.lm_head = quantized_lm_head_copy(head, "nvfp4")
        original = draft.lm_head.weight.clone()
        ptrs = {k: t.data_ptr() for k, t in _tensors(draft.lm_head).items()}
        for update in (False, True):
            share_source_lm_heads(draft)
            initialize_layerwise_reload(draft)
            if update:
                stash_lm_head_source_weight(head, -weight)
                head.weight.weight_loader(head.weight, -weight)
            finalize_layerwise_reload(draft, config.model_config)
            restore_quantized_lm_heads(draft)
            assert torch.equal(original, draft.lm_head.weight) is not update
            assert {k: t.data_ptr() for k, t in _tensors(draft.lm_head).items()} == ptrs
        head.weight.copy_(torch.zeros_like(head.weight))
        with pytest.raises(ValueError, match="source"):
            refresh_quantized_lm_heads(draft)


@requires_cuda
@requires_nvfp4
def test_layerwise_reload_of_drafter_keeps_copy(
    default_vllm_config, dist_init, monkeypatch
):
    """A drafter weight update reloads the drafter layerwise; the derived copy
    must come back unchanged, not be re-quantized."""
    head = _target_head(monkeypatch)
    drafter = torch.nn.Module()
    record_metadata_for_reloading(drafter)
    drafter.lm_head = quantized_lm_head_copy(head, "nvfp4")
    before = {k: t.clone() for k, t in _tensors(drafter.lm_head).items()}

    def fail(*args, **kwargs):
        raise AssertionError("the copy was re-quantized")

    monkeypatch.setattr(
        drafter.lm_head.quant_method, "process_weights_after_loading", fail
    )
    initialize_layerwise_reload(drafter)
    finalize_layerwise_reload(drafter, None)

    after = _tensors(drafter.lm_head)
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor), name


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "min_top1"),
    [("fp8", 0.9), pytest.param("nvfp4", 0.75, marks=requires_nvfp4)],
)
def test_quantized_draft_head_with_fp32_target_head(
    default_vllm_config, dist_init, monkeypatch, quantization, min_top1
):
    """With an fp32 target head (`head_dtype=float32`), the drafter's quantized
    copy runs its own kernel and returns fp32 logits like the target head."""
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import share_target_lm_head

    head = _target_head(monkeypatch)
    logits_processor = LogitsProcessor(VOCAB)
    logits_processor.head_dtype = torch.float32
    drafter = torch.nn.Module()

    draft_head = share_target_lm_head(drafter, head, quantization)
    hidden = torch.randn(2048, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ref = logits_processor(head, hidden)
    out = logits_processor(draft_head, hidden)
    assert ref.dtype == out.dtype == torch.float32
    assert (out.argmax(-1) == ref.argmax(-1)).float().mean().item() > min_top1


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "min_top1"),
    [("fp8", 0.9), pytest.param("nvfp4", 0.75, marks=requires_nvfp4)],
)
def test_quantized_target_head_copy_uses_stashed_source(
    default_vllm_config, dist_init, monkeypatch, quantization, min_top1
):
    """A quantized target lm_head can seed a draft copy from its stashed bf16
    source weight, without retaining that source after the copy is built."""
    from vllm.model_executor.layers.quantization.online.lm_head import (
        _LM_HEAD_BF16_SOURCES,
        quantized_lm_head_copy,
        stash_lm_head_source_weight,
    )

    head = _target_head(monkeypatch)
    hidden = torch.randn(2048, HIDDEN, device="cuda", dtype=torch.bfloat16)
    logits_processor = LogitsProcessor(VOCAB)
    ref = logits_processor(head, hidden)

    stash_lm_head_source_weight(head, head.weight)
    # Simulate the target head after online quantization replaced its weight.
    head.quant_method = object()
    head.weight = torch.nn.Parameter(torch.empty(0, device="cuda"))

    draft_head = quantized_lm_head_copy(head, quantization)
    assert head not in _LM_HEAD_BF16_SOURCES
    out = logits_processor(draft_head, hidden)
    assert (out.argmax(-1) == ref.argmax(-1)).float().mean().item() > min_top1


@requires_cuda
@requires_nvfp4
def test_nvfp4_target_head_stashes_source_for_draft_copy(
    default_vllm_config, dist_init, monkeypatch
):
    """An online NVFP4 target lm_head keeps its bf16 source for a draft copy
    and the draft copy itself does not retain a source."""
    from vllm.model_executor.layers.quantization.online.lm_head import (
        _LM_HEAD_BF16_SOURCES,
        draft_lm_head_copy,
    )
    from vllm.model_executor.layers.quantization.online.nvfp4 import (
        Nvfp4WeightOnlyOnlineLinearMethod,
    )

    model_config = SimpleNamespace(dtype=torch.bfloat16)
    config = SimpleNamespace(
        model_config=model_config,
        speculative_config=SimpleNamespace(draft_lm_head_quantization="nvfp4"),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
        lambda: config,
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: config)
    head = _target_head(monkeypatch)
    method = Nvfp4WeightOnlyOnlineLinearMethod()
    method.kernel = SimpleNamespace(process_weights_after_loading=lambda layer: None)
    head.quant_method = method
    method.process_weights_after_loading(head)

    assert head in _LM_HEAD_BF16_SOURCES
    draft_head = draft_lm_head_copy(head, "nvfp4", list(range(0, VOCAB, 4)))
    assert head not in _LM_HEAD_BF16_SOURCES
    assert draft_head not in _LM_HEAD_BF16_SOURCES


def test_read_draft_vocab_file_validates(tmp_path):
    from vllm.model_executor.layers.quantization.online.lm_head import (
        read_draft_vocab_file,
    )

    path = tmp_path / "vocab.txt"
    path.write_text("# comment\n1 3 2\n4  # trailing\n")
    assert read_draft_vocab_file(str(path), 10) == [1, 3, 2, 4]
    for text, match in (
        ("1 1\n", "duplicate"),
        ("1 10\n", "outside"),
        ("1 x\n", "non-integer"),
        ("# empty\n", "no token"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            read_draft_vocab_file(str(path), 10)


@requires_cuda
@pytest.mark.parametrize(
    ("quantization", "max_rel_err", "min_top1"),
    [
        ("fp8", 0.05, 0.9),
        pytest.param("nvfp4", 0.15, 0.75, marks=requires_nvfp4),
        (None, 0.0, 1.0),
    ],
)
def test_draft_vocab_copy_matches_target_rows(
    default_vllm_config, dist_init, monkeypatch, quantization, max_rel_err, min_top1
):
    from vllm.model_executor.layers.quantization.online.lm_head import (
        draft_lm_head_copy,
    )

    head = _target_head(monkeypatch)
    ids = torch.randperm(VOCAB, generator=torch.Generator().manual_seed(3))[:200].tolist()
    draft_head = draft_lm_head_copy(head, quantization, ids)
    assert draft_head.org_vocab_size == len(ids)
    assert draft_head.draft_vocab_ids == ids
    # 200 rows pad to 256 in the head; the logits processor drops the padding.
    assert draft_head.num_embeddings_padded == 256

    hidden = torch.randn(256, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ref = LogitsProcessor(VOCAB)(head, hidden).float()[:, ids]
    out = LogitsProcessor(len(ids))(draft_head, hidden).float()
    assert out.shape == ref.shape == (256, len(ids))
    if quantization is None:
        assert torch.equal(out, ref)
    else:
        rel_err = ((out - ref).norm() / ref.norm()).item()
        top1 = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
        assert rel_err < max_rel_err
        assert top1 > min_top1


@requires_cuda
@pytest.mark.parametrize("quantization", ["fp8", NVFP4])
def test_draft_vocab_copy_matches_full_quantized_rows(
    default_vllm_config, dist_init, monkeypatch, quantization
):
    from vllm.model_executor.layers.quantization.online.lm_head import (
        draft_lm_head_copy,
        quantized_lm_head_copy,
    )

    head = _target_head(monkeypatch)
    ids = torch.randperm(VOCAB, generator=torch.Generator().manual_seed(5))[:1024].tolist()
    full = quantized_lm_head_copy(head, quantization)
    sub = draft_lm_head_copy(head, quantization, ids)
    hidden = torch.randn(64, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ref = LogitsProcessor(VOCAB)(full, hidden).float()[:, ids]
    out = LogitsProcessor(len(ids))(sub, hidden).float()
    diff = (out - ref).abs().max().item()
    top1 = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    assert top1 > 0.99, (diff, top1)
    assert diff < 0.05


@requires_cuda
@requires_nvfp4
def test_draft_vocab_dynamic_rows_match_full_head(
    default_vllm_config, dist_init, monkeypatch
):
    from vllm.model_executor.layers.quantization.online.lm_head import (
        compute_draft_dynamic_logits,
        draft_lm_head_copy,
        quantized_lm_head_copy,
    )

    head = _target_head(monkeypatch)
    subset = list(range(0, VOCAB, 4))
    draft_head = draft_lm_head_copy(head, "nvfp4", subset)
    full_head = quantized_lm_head_copy(head, "nvfp4")
    hidden = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    token_ids = torch.tensor(
        [[1, 2, 3, 7], [0, VOCAB - 1, 123, 3999]], device="cuda"
    )
    dynamic = compute_draft_dynamic_logits(
        draft_head, hidden[:2], token_ids, LogitsProcessor(VOCAB)
    )
    ref = LogitsProcessor(VOCAB)(full_head, hidden[:2]).float()[
        torch.arange(2, device="cuda").unsqueeze(1), token_ids
    ]
    assert dynamic.shape == ref.shape == (2, 4)
    rel = ((dynamic.float() - ref).norm() / ref.norm()).item()
    assert rel < 0.1, rel


@requires_cuda
@requires_nvfp4
def test_draft_vocab_refresh_copies_dynamic_buffers(
    default_vllm_config, dist_init, monkeypatch
):
    from vllm.model_executor.layers.quantization.online.lm_head import (
        compute_draft_dynamic_logits,
        draft_lm_head_copy,
        refresh_quantized_lm_heads,
    )

    head = _target_head(monkeypatch)
    subset = list(range(0, VOCAB, 4))
    drafter = torch.nn.Module()
    drafter.lm_head = draft_lm_head_copy(head, "nvfp4", subset)
    ptrs = {k: t.data_ptr() for k, t in _tensors(drafter.lm_head).items()}
    head.weight.data.copy_(_target_head(monkeypatch, seed=1).weight)
    refresh_quantized_lm_heads(drafter)
    expected = _tensors(draft_lm_head_copy(head, "nvfp4", subset))
    for name, tensor in _tensors(drafter.lm_head).items():
        assert tensor.data_ptr() == ptrs[name]
        assert torch.equal(tensor, expected[name]), name
    hidden = torch.randn(2, HIDDEN, device="cuda", dtype=torch.bfloat16)
    token_ids = torch.tensor([[0, VOCAB - 1], [1, 2]], device="cuda")
    assert compute_draft_dynamic_logits(
        drafter.lm_head, hidden, token_ids
    ).isfinite().all()
