# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone unit tests for `fused_recurrent_gdp_decode`."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("CUDA required for Triton GDP decode tests", allow_module_level=True)

PAD_SLOT_ID = -1
NULL_BLOCK_ID = 0


def _load_gdp_decode_module():
    try:
        from vllm.models.mistral.mistral_large5.nvidia import (
            gdp_decode_triton as mod,
        )

        return mod
    except ImportError:
        pass

    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice

    repo_root = Path(__file__).resolve().parents[3]
    module_path = (
        repo_root
        / "vllm"
        / "models"
        / "mistral"
        / "mistral_large5"
        / "nvidia"
        / "gdp_decode_triton.py"
    )
    injected: dict[str, types.ModuleType | None] = {}
    if "vllm.triton_utils" not in sys.modules:
        if "vllm" not in sys.modules:
            injected["vllm"] = None
            sys.modules["vllm"] = types.ModuleType("vllm")
        triton_utils = types.ModuleType("vllm.triton_utils")
        triton_utils.__dict__.update(tl=tl, triton=triton, tldevice=tldevice)
        injected["vllm.triton_utils"] = None
        sys.modules["vllm.triton_utils"] = triton_utils

    try:
        spec = importlib.util.spec_from_file_location(
            "_standalone_gdp_decode_triton", module_path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, prev in injected.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


gdp_decode_mod = _load_gdp_decode_module()
fused_recurrent_gdp_decode = gdp_decode_mod.fused_recurrent_gdp_decode


def _fp64_gdp_decode_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 reference matching Mistral GDP decode semantics."""
    num_seqs = state_indices.shape[0]
    total_tokens, h_qk, k_dim = q.shape
    _, hv, nh, v_dim = v.shape
    group_size = hv // h_qk

    qf = q.double()
    kf = k.double()
    vf = v.double()
    decf = decay.double()
    bf = beta_logits.double()
    af = a_log.double()
    dtf = dt_bias.double()
    state_pool = ssm_state.clone().double()
    out = torch.zeros((total_tokens, hv, v_dim), dtype=torch.float64, device=q.device)
    scale = 1.0 / math.sqrt(k_dim)

    si_2d = state_indices[:, None] if state_indices.ndim == 1 else state_indices
    for n in range(num_seqs):
        bos = int(query_start_loc[n].item())
        eos = int(query_start_loc[n + 1].item())
        if eos <= bos:
            continue
        read_col = (
            0 if num_accepted_tokens is None else int(num_accepted_tokens[n].item()) - 1
        )
        if read_col < 0:
            continue
        init_slot = int(si_2d[n, read_col].item())
        if init_slot <= 0:
            continue
        h = state_pool[init_slot].clone()
        for t_idx, tok in enumerate(range(bos, eos)):
            ld = -torch.exp(af) * F.softplus(decf[tok] + dtf)
            if decay_lower_bound is not None:
                ld = torch.clamp(ld, min=float(decay_lower_bound))
            h = h * torch.exp(ld)[:, None, None]
            for u in range(nh):
                ku = kf[tok, :, u, :]
                ku = ku * torch.rsqrt((ku * ku).sum(dim=-1, keepdim=True) + 1e-6)
                ku_exp = ku.repeat_interleave(group_size, dim=0)
                vu = vf[tok, :, u, :]
                bu = torch.sigmoid(bf[tok, :, u])[:, None]
                sk = (h * ku_exp[:, None, :]).sum(dim=-1)
                delta = (vu - sk) * bu
                h = h + delta[:, :, None] * ku_exp[:, None, :]
            qt = qf[tok]
            qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6) * scale
            qt_exp = qt.repeat_interleave(group_size, dim=0)
            out[tok] = (h * qt_exp[:, None, :]).sum(dim=-1)
            dst_slot = int(si_2d[n, t_idx].item())
            if dst_slot > 0:
                state_pool[dst_slot] = h.to(ssm_state.dtype).double()
    return out, state_pool


@pytest.mark.parametrize(
    ("h_qk", "h_v", "in_dtype", "state_dtype"),
    [
        (24, 24, torch.bfloat16, torch.float32),
        (12, 24, torch.bfloat16, torch.float32),
        (24, 24, torch.float16, torch.float32),
        (24, 24, torch.bfloat16, torch.bfloat16),
    ],
)
def test_fused_gate_parity_and_pad_slot_sentinel(
    h_qk: int,
    h_v: int,
    in_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> None:
    torch.manual_seed(42)
    bs = 6
    k_dim, v_dim, n_h = 128, 64, 3
    decay_lower_bound = -20.0

    # Non-contiguous split-QKV views mirroring MistralGDPAttention._decode.
    q_dim = h_qk * k_dim
    k_tot = h_qk * n_h * k_dim
    v_tot = h_v * n_h * v_dim
    o_dim = h_v * v_dim
    qkv_gate = (
        torch.randn((bs, q_dim + k_tot + v_tot + o_dim), dtype=in_dtype, device="cuda")
        * 0.5
    )
    mixed_qkv, _ = qkv_gate.split([q_dim + k_tot + v_tot, o_dim], dim=-1)
    q_raw, k_raw, v_raw = mixed_qkv.split([q_dim, k_tot, v_tot], dim=-1)
    q = q_raw.view(bs, h_qk, k_dim)
    k = k_raw.view(bs, h_qk, n_h, k_dim)
    v = v_raw.view(bs, h_v, n_h, v_dim)

    decay_beta = torch.randn((bs, h_v * (1 + n_h)), dtype=in_dtype, device="cuda")
    decay, beta_flat = decay_beta.split([h_v, h_v * n_h], dim=-1)
    beta_logits = beta_flat.unflatten(-1, (h_v, n_h))
    # Force some tokens below decay_lower_bound to exercise clamping.
    decay[0].fill_(-25.0)
    a_log = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5 + 0.2
    dt_bias = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5

    num_slots = bs + 4
    ssm_state = (
        torch.randn((num_slots, h_v, v_dim, k_dim), dtype=state_dtype, device="cuda")
        * 0.25
    )
    # Sentinel values in NULL_BLOCK_ID and unreferenced slots.
    ssm_state[NULL_BLOCK_ID].fill_(7.5)
    ssm_state[-1].fill_(-3.25)
    ssm_state[-2].fill_(5.5)
    state_init = ssm_state.clone()

    # Include PAD_SLOT_ID (-1) and NULL_BLOCK_ID (0) sequences.
    state_indices = torch.tensor(
        [[1], [2], [PAD_SLOT_ID], [3], [NULL_BLOCK_ID], [4]],
        dtype=torch.int32,
        device="cuda",
    )
    query_start_loc = torch.arange(0, bs + 1, dtype=torch.int32, device="cuda")

    out = torch.zeros((bs, h_v, v_dim), dtype=in_dtype, device="cuda")
    fused_recurrent_gdp_decode(
        q=q,
        k=k,
        v=v,
        ssm_state=ssm_state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        decay=decay,
        beta_logits=beta_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=decay_lower_bound,
        out=out,
    )
    ref_out, ref_state = _fp64_gdp_decode_ref(
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        decay_lower_bound,
        state_init,
        state_indices,
        query_start_loc,
    )

    assert torch.isfinite(out).all()
    assert torch.isfinite(ssm_state).all()

    # Sentinel slots (0 and all unreferenced slots, including tail slots -1/-2)
    # must remain bit-exact untouched despite PAD_SLOT_ID = -1.
    active_slots = {1, 2, 3, 4}
    for slot in range(num_slots):
        if slot not in active_slots:
            assert torch.equal(ssm_state[slot], state_init[slot])

    tol_out = 3e-2 if state_dtype == torch.bfloat16 else 1.5e-2
    tol_st = 2e-2 if state_dtype == torch.bfloat16 else 5e-3
    for seq_idx in (0, 1, 3, 5):
        slot = int(state_indices[seq_idx, 0].item())
        out_err = (out[seq_idx].double() - ref_out[seq_idx]).abs().max().item()
        st_err = (ssm_state[slot].double() - ref_state[slot]).abs().max().item()
        assert out_err < tol_out, f"seq {seq_idx} out max_abs={out_err}"
        assert st_err < tol_st, f"seq {seq_idx} state max_abs={st_err}"


def test_fused_decay_preserves_small_negative_gate() -> None:
    # Nano layer 0: isolate decay by making every Householder update zero.
    with torch.device("cuda"):
        q = torch.ones(4, 1, 128, dtype=torch.bfloat16)
        k = torch.zeros(4, 1, 3, 128, dtype=q.dtype)
        v = torch.zeros(4, 1, 3, 64, dtype=q.dtype)
        state = torch.ones(5, 1, 64, 128)
        slots = torch.arange(1, 5, dtype=torch.int32).view(1, 4)
        decay = torch.full((4, 1), -20.25, dtype=q.dtype)
        a_log = torch.tensor([7.84375])
        bias = torch.tensor([3.515625])
        out = torch.empty(5, 1, 64, dtype=q.dtype)
        out[-1].fill_(-1)
        fused_recurrent_gdp_decode(
            q,
            k,
            v,
            state,
            slots,
            decay=decay,
            beta_logits=torch.zeros(4, 1, 3, dtype=q.dtype),
            a_log=a_log,
            dt_bias=bias,
            out=out[:4],
        )
    expected = (-4 * a_log.exp() * F.softplus(decay[0].float() + bias)).exp()
    torch.testing.assert_close(
        state[-1], expected.expand_as(state[-1]), rtol=1e-6, atol=0
    )
    assert torch.equal(out[-1], torch.full_like(out[-1], -1))


def test_mtp_speculative_rollback() -> None:
    torch.manual_seed(17)
    h_qk, h_v, k_dim, v_dim, n_h = 24, 24, 128, 64, 3
    width = 4
    seq_lens = [4, 3, 2, 0, 4]
    bs = len(seq_lens)
    total_tokens = sum(seq_lens)

    query_start_loc = torch.tensor(
        [0, 4, 7, 9, 9, 13], dtype=torch.int32, device="cuda"
    )
    # Partial accept counts from the previous speculative step (1-based).
    num_accepted_tokens = torch.tensor(
        [2, 3, 1, 1, 2], dtype=torch.int32, device="cuda"
    )

    num_slots = bs * width + 6
    ssm_state = (
        torch.randn((num_slots, h_v, v_dim, k_dim), dtype=torch.float32, device="cuda")
        * 0.3
    )
    ssm_state[NULL_BLOCK_ID].fill_(11.0)
    ssm_state[-1].fill_(-9.0)

    # Distinct permuted slots; last sequence is padded with PAD_SLOT_ID.
    perm = torch.randperm(num_slots - 2, device="cuda", dtype=torch.int32) + 1
    state_indices = perm[: bs * width].reshape(bs, width).contiguous()
    state_indices[1, 3] = PAD_SLOT_ID
    state_indices[4, :] = PAD_SLOT_ID

    q = torch.randn((total_tokens, h_qk, k_dim), dtype=torch.bfloat16, device="cuda")
    k = torch.randn(
        (total_tokens, h_qk, n_h, k_dim), dtype=torch.bfloat16, device="cuda"
    )
    v = torch.randn(
        (total_tokens, h_v, n_h, v_dim), dtype=torch.bfloat16, device="cuda"
    )
    decay = torch.randn((total_tokens, h_v), dtype=torch.bfloat16, device="cuda")
    beta_logits = torch.randn(
        (total_tokens, h_v, n_h), dtype=torch.bfloat16, device="cuda"
    )
    a_log = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5
    dt_bias = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5

    state_init = ssm_state.clone()
    out = fused_recurrent_gdp_decode(
        q=q,
        k=k,
        v=v,
        ssm_state=ssm_state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        decay=decay,
        beta_logits=beta_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=-20.0,
    )
    ref_out, ref_state = _fp64_gdp_decode_ref(
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        -20.0,
        state_init,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
    )

    assert torch.equal(ssm_state[NULL_BLOCK_ID], state_init[NULL_BLOCK_ID])
    assert torch.equal(ssm_state[-1], state_init[-1])

    # Verify each active sequence resumed from its accepted slot and wrote exact
    # per-token snapshots matching step-by-step single-token execution.
    for seq_idx in (0, 1, 2):
        bos = int(query_start_loc[seq_idx].item())
        eos = int(query_start_loc[seq_idx + 1].item())
        acc = int(num_accepted_tokens[seq_idx].item())
        init_slot = int(state_indices[seq_idx, acc - 1].item())
        assert (out[bos:eos].double() - ref_out[bos:eos]).abs().max().item() < 1.5e-2

        step_state = state_init.clone()
        cur_slot = init_slot
        for t_i, tok in enumerate(range(bos, eos)):
            tmp_si = torch.tensor([[cur_slot]], dtype=torch.int32, device="cuda")
            step_out = fused_recurrent_gdp_decode(
                q=q[tok : tok + 1],
                k=k[tok : tok + 1],
                v=v[tok : tok + 1],
                ssm_state=step_state,
                state_indices=tmp_si,
                decay=decay[tok : tok + 1],
                beta_logits=beta_logits[tok : tok + 1],
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=-20.0,
            )
            dst_slot = int(state_indices[seq_idx, t_i].item())
            assert dst_slot > 0
            assert (out[tok : tok + 1] - step_out).float().abs().max().item() < 1e-4
            assert (
                ssm_state[dst_slot] - step_state[cur_slot]
            ).float().abs().max().item() < 1e-4
            assert (
                ssm_state[dst_slot].double() - ref_state[dst_slot]
            ).abs().max().item() < 5e-3

    # Second-round rollback: accept only 2 tokens for seq 0 and 1 token for seq 1
    # from the snapshots just written, and verify the next step resumes from
    # those exact accepted slots rather than the rejected trailing draft slots.
    next_acc = torch.tensor([2, 1, 2, 1, 1], dtype=torch.int32, device="cuda")
    next_q = torch.randn(
        (total_tokens, h_qk, k_dim), dtype=torch.bfloat16, device="cuda"
    )
    next_k = torch.randn(
        (total_tokens, h_qk, n_h, k_dim), dtype=torch.bfloat16, device="cuda"
    )
    next_v = torch.randn(
        (total_tokens, h_v, n_h, v_dim), dtype=torch.bfloat16, device="cuda"
    )
    next_decay = torch.randn((total_tokens, h_v), dtype=torch.bfloat16, device="cuda")
    next_beta = torch.randn(
        (total_tokens, h_v, n_h), dtype=torch.bfloat16, device="cuda"
    )
    round1_state = ssm_state.clone()
    out2 = fused_recurrent_gdp_decode(
        q=next_q,
        k=next_k,
        v=next_v,
        ssm_state=ssm_state,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=next_acc,
        decay=next_decay,
        beta_logits=next_beta,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=-20.0,
    )
    ref_out2, ref_state2 = _fp64_gdp_decode_ref(
        next_q,
        next_k,
        next_v,
        next_decay,
        next_beta,
        a_log,
        dt_bias,
        -20.0,
        round1_state,
        state_indices,
        query_start_loc,
        next_acc,
    )
    for seq_idx in (0, 1, 2):
        bos = int(query_start_loc[seq_idx].item())
        eos = int(query_start_loc[seq_idx + 1].item())
        assert (out2[bos:eos].double() - ref_out2[bos:eos]).abs().max().item() < 1.5e-2
        for t_i in range(eos - bos):
            dst_slot = int(state_indices[seq_idx, t_i].item())
            assert (
                ssm_state[dst_slot].double() - ref_state2[dst_slot]
            ).abs().max().item() < 5e-3


def test_cudagraph_capture_and_replay_bit_exact() -> None:
    torch.manual_seed(123)
    bs, spec_len = 8, 4
    total_tokens = bs * spec_len
    h_qk, h_v, k_dim, v_dim, n_h = 24, 24, 128, 64, 3

    q = torch.randn((total_tokens, h_qk, k_dim), dtype=torch.bfloat16, device="cuda")
    k = torch.randn(
        (total_tokens, h_qk, n_h, k_dim), dtype=torch.bfloat16, device="cuda"
    )
    v = torch.randn(
        (total_tokens, h_v, n_h, v_dim), dtype=torch.bfloat16, device="cuda"
    )
    decay = torch.randn((total_tokens, h_v), dtype=torch.bfloat16, device="cuda")
    beta_logits = torch.randn(
        (total_tokens, h_v, n_h), dtype=torch.bfloat16, device="cuda"
    )
    a_log = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5 - 1.0
    dt_bias = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5

    slots = total_tokens + 4
    state_template = (
        torch.randn((slots, h_v, v_dim, k_dim), dtype=torch.float32, device="cuda")
        * 0.2
    )
    state_indices = torch.arange(
        1, 1 + total_tokens, dtype=torch.int32, device="cuda"
    ).reshape(bs, spec_len)
    query_start_loc = torch.arange(
        0, total_tokens + 1, spec_len, dtype=torch.int32, device="cuda"
    )
    num_accepted_tokens = torch.tensor(
        [1, 2, 3, 4, 2, 1, 4, 3], dtype=torch.int32, device="cuda"
    )

    out_eager = torch.empty((total_tokens, h_v, v_dim), dtype=q.dtype, device="cuda")
    state_eager = state_template.clone()
    out_graph = torch.empty_like(out_eager)
    state_graph = state_template.clone()

    # Warm up Triton compilation outside graph capture.
    for _ in range(2):
        state_warm = state_template.clone()
        fused_recurrent_gdp_decode(
            q=q,
            k=k,
            v=v,
            ssm_state=state_warm,
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            decay=decay,
            beta_logits=beta_logits,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-20.0,
            out=out_eager,
        )
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_recurrent_gdp_decode(
            q=q,
            k=k,
            v=v,
            ssm_state=state_graph,
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            decay=decay,
            beta_logits=beta_logits,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-20.0,
            out=out_graph,
        )

    for step in range(5):
        torch.manual_seed(1000 + step)
        q.normal_(std=0.5)
        k.normal_(std=0.5)
        v.normal_(std=0.5)
        decay.normal_()
        beta_logits.normal_()
        fresh_state = (
            torch.randn((slots, h_v, v_dim, k_dim), dtype=torch.float32, device="cuda")
            * 0.2
        )
        state_graph.copy_(fresh_state)
        state_eager.copy_(fresh_state)

        graph.replay()
        fused_recurrent_gdp_decode(
            q=q,
            k=k,
            v=v,
            ssm_state=state_eager,
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            decay=decay,
            beta_logits=beta_logits,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-20.0,
            out=out_eager,
        )
        torch.accelerator.synchronize()
        assert torch.equal(out_graph, out_eager)
        assert torch.equal(state_graph, state_eager)


def test_high_sm_bv8_tile_selection_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    select = gdp_decode_mod._select_gdp_decode_config
    # Wide SM120 GPUs (e.g. 188 SMs) use BV=8 across batch sizes up to 32;
    # 192+ total decode tokens switch to BV=32 with one warp.
    for batch in (1, 2, 32):
        assert select(64, batch, 24, sm_count=188, is_sm120=True) == (8, 1, 2)
    assert select(64, 64, 24, 188, 192, is_sm120=True) == (32, 1, 2)
    assert select(64, 64, 24, 188, 128, is_sm120=True) == (8, 1, 2)
    assert select(64, 64, 24, 188, 128, is_sm120=False) == (32, 2, 2)
    # Narrower GPUs (24 or 58 SMs) stay on BV=16 at BS=1.
    assert select(64, 1, 24, sm_count=24) == (16, 1, 2)
    assert select(64, 1, 24, sm_count=58) == (16, 1, 2)

    torch.manual_seed(77)
    bs, spec_len = 1, 4
    h_qk, h_v, k_dim, v_dim, n_h = 24, 24, 128, 64, 3
    q = torch.randn((bs * spec_len, h_qk, k_dim), dtype=torch.bfloat16, device="cuda")
    k = torch.randn(
        (bs * spec_len, h_qk, n_h, k_dim), dtype=torch.bfloat16, device="cuda"
    )
    v = torch.randn(
        (bs * spec_len, h_v, n_h, v_dim), dtype=torch.bfloat16, device="cuda"
    )
    decay = torch.randn((bs * spec_len, h_v), dtype=torch.bfloat16, device="cuda")
    beta_logits = torch.randn(
        (bs * spec_len, h_v, n_h), dtype=torch.bfloat16, device="cuda"
    )
    a_log = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5
    dt_bias = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5
    state_init = (
        torch.randn((6, h_v, v_dim, k_dim), dtype=torch.float32, device="cuda") * 0.25
    )
    state_indices = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device="cuda")
    query_start_loc = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
    num_accepted = torch.tensor([1], dtype=torch.int32, device="cuda")

    st_bv8 = state_init.clone()
    monkeypatch.setattr(gdp_decode_mod, "_device_info", lambda _idx: (188, True))
    out_bv8 = fused_recurrent_gdp_decode(
        q=q,
        k=k,
        v=v,
        ssm_state=st_bv8,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted,
        decay=decay,
        beta_logits=beta_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=-20.0,
    )

    st_bv16 = state_init.clone()
    monkeypatch.setattr(gdp_decode_mod, "_device_info", lambda _idx: (24, False))
    out_bv16 = fused_recurrent_gdp_decode(
        q=q,
        k=k,
        v=v,
        ssm_state=st_bv16,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted,
        decay=decay,
        beta_logits=beta_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=-20.0,
    )

    assert torch.equal(out_bv8, out_bv16)
    assert torch.equal(st_bv8, st_bv16)


def test_precomputed_gates_transposed_kv_1d_indices_and_empty_batch() -> None:
    torch.manual_seed(314)
    bs, h_qk, h_v, k_dim, v_dim, n_h = 4, 24, 24, 128, 64, 3
    q = torch.randn((bs, h_qk, k_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    # Transposed [tok, nh, H, D] layout matching kv_out.transpose(1, 2) in gdp.py.
    k_src = (
        torch.randn((bs, n_h, h_qk, k_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    )
    v_src = (
        torch.randn((bs, n_h, h_v, v_dim), dtype=torch.bfloat16, device="cuda") * 0.5
    )
    k = k_src.transpose(1, 2)
    v = v_src.transpose(1, 2)
    decay = torch.randn((bs, h_v), dtype=torch.bfloat16, device="cuda")
    beta_logits = torch.randn((bs, h_v, n_h), dtype=torch.bfloat16, device="cuda")
    a_log = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5
    dt_bias = torch.randn((h_v,), dtype=torch.float32, device="cuda") * 0.5

    g = -a_log.float().exp() * F.softplus(decay.float() + dt_bias)
    beta = beta_logits.float().sigmoid()

    state_init = (
        torch.randn((bs + 2, h_v, v_dim, k_dim), dtype=torch.float32, device="cuda")
        * 0.2
    )
    # 1D state_indices with query_start_loc=None (uniform 1 token/seq).
    state_indices_1d = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
    query_start_loc = torch.arange(0, bs + 1, dtype=torch.int32, device="cuda")

    st_pre = state_init.clone()
    out_pre = fused_recurrent_gdp_decode(
        q=q,
        k=k,
        v=v,
        ssm_state=st_pre,
        state_indices=state_indices_1d,
        g=g,
        beta=beta,
    )
    ref_out, ref_state = _fp64_gdp_decode_ref(
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        None,
        state_init,
        state_indices_1d,
        query_start_loc,
    )
    assert (out_pre.double() - ref_out).abs().max().item() < 1.5e-2
    assert (
        st_pre[1 : bs + 1].double() - ref_state[1 : bs + 1]
    ).abs().max().item() < 5e-3

    # Empty batch (total_tokens == 0) must return empty output without launching.
    empty_out = fused_recurrent_gdp_decode(
        q=q[:0],
        k=k[:0],
        v=v[:0],
        ssm_state=st_pre,
        state_indices=state_indices_1d[:0],
        g=g[:0],
        beta=beta[:0],
    )
    assert empty_out.shape == (0, h_v, v_dim)
