# NemoChonk PRO 6000 (SM120) Tuning: Motto Gamba Edition

> [!NOTE]
> This section is a shisa-ai fork addition for serving **Mistral 5 Nano (95B-A7B)** on a single **NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GiB)**. The upstream Mistral README follows below.

## Results

This is an initial effort to juice up performance and get a little more "brrrr" out of the reference code.

Each server uses one SM120 GPU (RTX PRO 6000 Blackwell 96 GiB) at `--max-model-len 32768`, with `temperature=0` and `reasoning_effort=low`. TTFT (time to first token) and ITL (inter-token latency) are measured client-side from the streaming OpenAI-compatible API. For the current configuration, see [SM120 regression checks](#sm120-regression-checks-2026-12-20) and [How to run](#how-to-run).

**Before** is the early SM120 bring-up: Humming linear backend, MTP depth 3, and SM120 Humming MXFP4 routed experts, but no online MXFP8 targets and before the SM120 skinny-GEMM, low-latency BF16 gate/decay, FLA decode-tiling, and parser-cache tuning.

**After** is this fork's initial 2026-12-18 tuned configuration; see [Matched validation](#matched-validation-2026-12-19) for the later PR #15 fused GDP decode, compact graphs, draft NVFP4 copy, and MXFP4 target switch.

### Decode (single stream, 25-token prompt, 128 output tokens)

| Metric | Before | After | Change |
| --- | --- | --- | --- |
| Output throughput | 124.5 tok/s (121.0–132.3) | **219.4 tok/s** (219.3–225.5) | **1.76×** |
| ITL | 6.16 ms (5.69–6.28) | **4.29 ms** (4.16–4.29) | **30% lower** |
| TTFT | 245.4 ms (244.6–260.5) | **38.5 ms** (38.3–38.8) | **6.4× lower** |

### Prefill (single request, TTFT)

| Prompt tokens | Before TTFT | After TTFT | Before prompt tok/s | After prompt tok/s | Change |
| --- | --- | --- | --- | --- | --- |
| 1,624 (warm) | 251.0 ms (250.7–327.4) | **45.4 ms** (44.9–45.8; cold first run 115.5 ms) | 6.5k | **35.8k** | **5.5×** |
| 1,621 | not measured | **44.0 ms** | — | **36.8k** | — |
| 3,221 | not measured | **121.6 ms** | — | **26.5k** | — |
| 6,421 | not measured | **212.4 ms** | — | **30.2k** | — |

TTFT is prefill-only; the 1,624-token row comes from the long prompt in the decode benchmark, while the final 1,621/3,221/6,421 rows use the dedicated prefill benchmark.

### Concurrency (~1.6K-token prompts, 128 output tokens per request)

| Concurrency | Metric | Before | After | Change |
| --- | --- | --- | --- | --- |
| 8 | Output throughput | 396.7 tok/s | **1,036.9 tok/s** | **2.61×** |
| 8 | TTFT p50 / max | 1,367.8 / 1,577.4 ms | **138.8 / 139.3 ms** | **9.9× / 11.3× lower** |
| 16 | Output throughput | not measured | **1,644.2 tok/s** | — |
| 16 | TTFT p50 / max | not measured | **206.9 / 207.9 ms** | — |

### Historical FLA decode microbenchmark

The GDP decode kernel runs 24 heads with `K=128`, `V=64`, and an FP32 recurrent state. On SM120, changing the value tile from `BV=32` to `BV=8` spreads the same state work over 4× more blocks: **24.57 µs → 12.29 µs per layer** for the 4-token speculative window (12 Householder steps) under CUDA graph replay.

### Matched validation (2026-12-19)

The fork now carries PR #15's fused Triton GDP Householder decode plus an SM120 tile selector (`BV=8`, 1 warp for batches up to 32 and MTP widths 1..4; `BV=32`, 1 warp at 192+ decode tokens), compact CUDA graph grids, an NVFP4 MTP draft lm_head copy, and online targets MXFP8 `lm_head` + MXFP4 `wqkv_gate` and routed expert `down_proj`/`up_proj`. Against the previous fork main (MXFP8 targets) on GPU2 at 32K: decode step ms first 8.53 -> 7.84 (-8.1%), short 8.48 -> 7.89 (-7.0%), 2K 8.59 -> 8.04 (-6.4%), 6K 8.65 -> 7.98 (-7.7%), conc16 17.34 -> 16.32 (-5.9%), mixed 14.26 -> 14.11; 25K prefill TTFT 1340 -> 1241 ms (-7.4%); startup ~41 s with 0.64 GiB graph memory. Quality gates: smoke 10/10, GSM8K 97-98/100, broader 14/14 (code, Japanese/bilingual, reasoning, tool calling, 25-row translation chrF-lite 40.68 against prior Chotto references). 262K serving was validated with a 240,021-token prompt (TTFT 15.82 s, smoke 10/10).

### SM120 regression checks (2026-12-20)

**`20ab0f7` → `65cd9d3`**, same [Nano serving flags](#serve-nano) and [benchmark client](benchmarks/benchmark_nemochonk.py). Two RTX PRO 6000 cards each ran both builds, in opposite orders, ten rounds per build on each card. The table shows medians over 20 rounds per build, excluding the first request. We used Nano revision `734979ee6f2e`, Python 3.13.18, PyTorch 2.14.0, Triton 3.8.0 and `humming-kernels` 0.1.20. Each request used a different cache salt, so even the concurrent prompts had **no prefix cache hits**. Compare within this table, not against the earlier workloads.

| Prompt tokens × requests | TTFT (ms) | ITL (ms) | Decode ms/step | Draft acceptance | Accepted/step | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 26 × 1 | 26.6 → 24.0 | 4.58 → 4.47 | 7.989 → 7.934 | 25.3% → 26.3% | 0.759 → 0.789 | 210.2 → 216.0 |
| 2,026 × 1 | 133.1 → 130.2 | 4.37 → 4.45 | 8.079 → 8.037 | 28.5% → 27.2% | 0.854 → 0.816 | 185.3 → 183.2 |
| 6,026 × 1 | 280.3 → 277.1 | 4.48 → 4.22 | 8.146 → 8.105 | 27.1% → 31.1% | 0.814 → 0.932 | 150.4 → 157.2 |
| 1,626 × 8 | 593.7 → 596.7 | 7.24 → 7.20 | 13.374 → 13.233 | 28.1% → 28.3% | 0.844 → 0.850 | 657.8 → 659.9 |
| 1,626 × 16 | 1182.3 → 1190.7 | 9.14 → 9.17 | 17.680 → 17.533 | 28.5% → 28.2% | 0.854 → 0.845 | 860.1 → 858.9 |
| 26 then 6,026 during decode | 169.1 → 167.4 | 6.55 → 6.49 | 11.692 → 11.657 | 26.2% → 26.9% | 0.787 → 0.806 | 249.7 → 249.9 |
| 25,026 × 1, prefill only | 1204.3 → 1210.5 | — | — | — | — | — |

Median decode steps were slightly faster, but output throughput varied with draft acceptance. The 2K case accepted fewer draft tokens and generated fewer tokens per second. Even the short-prompt gain was not consistent: an earlier 15-round comparison before the prefill warmup change measured 214.4 → 210.1 tok/s as acceptance fell from 26.3% to 24.7%. At 8 and 16 concurrent requests the throughput change in the table was under 0.4% either way. Requests generated 128 tokens except for the one-token prefill probe.

- **Startup:** With primed caches both builds were ready in 42.0–42.4 s, with 2.26 GiB for graphs and 33.4 GiB available for KV. First-request TTFT was 54.0 → 30.3 ms on one card and 44.9 → 38.6 ms on the other. In a separate test with empty compiler caches, adding short-prefill warmup (`40cebb7` → `65cd9d3`) moved compilation of four BF16 split variants before readiness. First-request TTFT was **386.7 → 37.8 ms**, while launch-to-ready was 139.0 → 139.8 s (one launch each; JIT monitor in `warn` → `error` mode). Both cold and warm launches of the updated build passed `--jit-monitor-mode error`; `20ab0f7` failed on the first prompt.
- **Quality:** Both builds passed 6/6 [smoke checks](#reproduce-the-serving-checks). On the same first 100 GSM8K test rows, the baseline scored 98 and 98; the updated build scored 99 and 98, and 97 in a separate strict-monitor run. In a separate comparison, changing only `wqkv_gate` gave 98 with MXFP4 vs 97 with MXFP8 and left 33.4 vs 32.59 GiB available for KV. This sample does not establish a quality difference.
- **Correctness:** In an isolated 256-token decay test using a Nano layer-zero gate, state retention changed from 0.791802 to 0.816422, matching the reference. CUDA graph replay preserved the addresses of all packed weights and scales across a 512-expert reload. With `VLLM_BATCH_INVARIANT=1`, expert outputs matched a fresh load exactly. The 262,144-row target and draft heads also matched a fresh load after a weight change.
- **Profiling:** A four-token verification step at batch one took **10.08 → 9.39 µs per GDP layer** under graph replay, including gate projection and convolution. We profiled 12 steady-state decode steps before the prefill warmup change. At batch one, routed expert matrix multiplies accounted for 19.9% of summed GPU kernel time vs 2.2% for the fused GDP recurrence. At batch eight the shares were 37.3% and 3.2%, respectively. These are not fractions of wall-clock time.

## How to run

### Install this fork on SM120

Use Linux, a CUDA 13.x toolkit (`nvcc` on `PATH`), a compatible NVIDIA driver, Git and `uv`. The upstream instructions below target a different repository and different Blackwell GPUs. For a source build on the RTX PRO 6000:

```bash
git clone https://github.com/shisa-ai/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview
uv venv --python 3.13.18
source .venv/bin/activate
uv pip install -r requirements/build/cuda.txt
export TORCH_CUDA_ARCH_LIST="12.0"
uv pip install -e . --no-build-isolation
.venv/bin/python -c 'import torch, vllm; print(vllm.__file__, torch.cuda.get_device_capability())'
```

Expect this checkout's `vllm/__init__.py` and `(12, 0)`. Select the intended GPU with `CUDA_VISIBLE_DEVICES` on multi-GPU machines. Reduce `MAX_JOBS` if the build runs out of host memory.

### Serve Nano

Launch the server from the activated environment:

```bash
vllm serve mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 --port 8010 --served-model-name nemochonk \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "draft_lm_head_quantization": "nvfp4"}' \
  --max-model-len 32768 --reasoning-parser mistral \
  --enable-auto-tool-choice --tool-call-parser mistral \
  --linear-backend humming \
  --quantization-config '{"targets":{"re:.*lm_head$":"mxfp8","re:.*self_attn\\.wqkv_gate$":"mxfp4","re:.*routed_expert_down_proj$":"mxfp4","re:.*routed_expert_up_proj$":"mxfp4"}}' \
  --compilation-config '{"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,64],"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,64,128,256,512]}'
```

For an offline checkpoint, pass its local directory instead of the Hugging Face model ID and set `HF_HUB_OFFLINE=1`. `--max-model-len 32768` is the tested serving length; raise it as needed.

Smoke check:

```bash
curl http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 17 * 23?"}],"max_tokens":32}'
```

### Reproduce the serving checks

Use an idle `nemochonk` server with metrics enabled. From the repository root in a second terminal:

```bash
.venv/bin/python benchmarks/benchmark_nemochonk.py --repeats 5 --quality > run.jsonl
```

For startup measurements, run `date +%s.%N > launch.time` immediately before launching the server, redirect the server's output with `> server.log 2>&1`, and start the client while the server loads. Do not send the smoke request first. Run twice to distinguish initial launch from a restart with populated caches:

```bash
.venv/bin/python benchmarks/benchmark_nemochonk.py \
  --started-at "$(<launch.time)" --server-log server.log --repeats 10 \
  --gsm8k /path/to/gsm8k-test.jsonl --count 100 > run.jsonl
```

To test cold compilation without clearing existing caches, set `c=$(mktemp -d)` in the server shell and export `VLLM_CACHE_ROOT="$c/vllm" TRITON_CACHE_DIR="$c/triton" TORCHINDUCTOR_CACHE_DIR="$c/inductor" CUDA_CACHE_PATH="$c/cuda"` before launching. Reuse those directories for the warm restart. Add `--jit-monitor-mode error` to the server command to fail if a monitored kernel compiles during inference.

The client polls `/health`, then records launch-to-ready time, graph and KV memory, the first request and repeated short, 2K, 6K, concurrent (8/16), mixed decode/prefill and 25K prefill cases. Each request has a unique cache salt. Streaming timings include reasoning tokens; throughput includes prefill. `decode_ms_per_step` is summed server request decode time divided by per-request draft steps, **not** a GPU kernel timer. `acceptance` is accepted/proposed draft tokens; `accepted_per_step` excludes the target's own token. Compare medians by `case` on the same hardware, excluding `first`.

`--quality` checks arithmetic, reasoning, Japanese, Python, a tool call and a strict JSON schema. `--gsm8k` includes these checks and scores the last number in the answer against the first `--count` rows of [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) (`main`, test split in dataset order, one `question`/`answer` object per line, batches of eight). Use `--repeats 0` for quality only. To isolate attention quantization, change only `self_attn\\.wqkv_gate$` from `mxfp4` to `mxfp8` and rerun on the same rows.

## Optimal configuration

- **Hardware:** single RTX PRO 6000 Blackwell 96 GiB (SM120), `TP=1`.
- **Backend:** `--linear-backend humming`; default indexed Humming MoE (grouped MoE was tested and dropped).
- **Speculative decoding:** checkpoint MTP drafter with `num_speculative_tokens: 3` and an NVFP4 copy of the draft lm_head (stashed from the bf16 source).
- **Online targets:** MXFP8 `lm_head`; MXFP4 GDN `self_attn.wqkv_gate` and routed expert `down_proj`/`up_proj`. Keep GDN `o_proj` in BF16 (MXFP8 `o_proj` was tested and dropped); checkpoint-native MXFP8 layers (shared experts, DSA `qkv_proj`/`o_proj`, indexer `wq_b`) remain unchanged.
- **CUDA graphs:** compact grids `decode=[1,2,4,8,16,32,64]` and `prefill=[1,2,4,8,16,32,64,128,256,512]` cut startup and graph memory with latency neutral.
- **Context:** tested at `--max-model-len 32768`; `262144` serving was validated with a 240,021-token prompt on SM120.

## Code customizations in this fork

- **SM120 Humming MXFP4 routed experts:** added `MistralSm120HummingMxfp4MoEMethod` to run the checkpoint's MXFP4 routed experts through Humming W4A8 kernels on SM120, with indexed/grouped dispatch.
- **SM120 sparse-MQA attention:** with an FP8 cache and no decode context parallelism, startup precompiles the BF16 split kernels for short prefills. Decode capture warms only the FP8 path and the shared merge kernel.
- **SM120 low-latency BF16 paths:** enabled the cuteDSL low-latency BF16 GEMM for SM120 MoE gates and GDN decay/beta projections (`GateLinear`, `MistralGDPAttention`).
- **SM120 skinny GEMMs:** added tuned plans for GDN `wqkv_gate`, `o_proj`, `w_decay_beta`, sparse indexer `wk_weights_proj`, and latent MoE up/down shapes.
- **GDP decode:** fused Triton Householder verification uses `log1p` for small decays and writes directly into the output for pure verification batches. For `V=64` on SM120 GPUs with at least 160 SMs, it uses one warp and `BV=8` below 192 decode tokens, `BV=32` otherwise. Generic FLA tiling is unchanged from upstream.
- **Quantized heads:** FP32 `head_dtype` widens the quantized projection's **output**; it does not perform an FP32 projection. The NVFP4 draft copy is derived from the BF16 source, not the packed target. Supply fresh BF16 weights to change the shared head; draft-only updates can omit an unchanged head.
- **Sparse-MQA draft metadata:** graph replay reads the final query boundary on device and maps padding to request zero.
- **Streaming parser cache / startup warmup:** `StreamingParserEngine` caches the drop-terminal lexer shape. Mistral warms its grammar tokenizer after worker creation; unconstrained text without tools skips grammar generation.
- **Local checkpoint scan:** made local-directory safetensors header scanning use a sorted glob instead of `list_safetensors`.

## Caveats

- The 2026-12-19 quality gates were smoke 10/10, GSM8K 97-98/100, and a broader regression matrix 14/14 (code, Japanese/bilingual, reasoning, tool calling, translation chrF-lite 40.68 over 25 rows against prior Chotto references, not human gold). They are not a full production human-quality evaluation.
- The final 2026-12-19 runs had elevated host load; repeated/matched rows are the basis for retained wins. Earlier 2026-12-18 GPU0 numbers above were taken before the fused GDP decode, compact graphs, draft NVFP4 copy, and MXFP4 target switch.
- Rejected with evidence: b12x linear backend (+4-5% step), CUTLASS/FlashInfer CUTLASS fallback (~2x slower), `o_proj` MXFP8 (flat/slower), grouped Humming MoE (+2% step), F16 accumulation (unsupported for block-scaled layers), and PR #21 (no reliable MTP decode gain).
- 262K serving was exercised with a 240K-token prompt rather than the full 262K limit; single-GPU results only.

---

<p align="center">
  <a href="https://mistral.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/mistral-logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/mistral-logo-light.svg">
      <img src="assets/mistral-logo-light.svg" alt="Mistral" height="72">
    </picture>
  </a>
</p>

<h1 align="center">Mistral 5 — NemoChonk Preview on vLLM</h1>

<p align="center">
  <strong>Native vLLM serving engine for Mistral 5 Nano (95B-A7B) and Mistral 5 Flash (422B-A24B)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Models-Nano%2095B--A7B%20%7C%20Flash%20422B--A24B-FF8205?style=flat-square" alt="Models">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens-FA500F?style=flat-square" alt="1M Context">
  <img src="https://img.shields.io/badge/GPUs-Blackwell%20%26%20Hopper-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Blackwell and Hopper">
  <img src="https://img.shields.io/badge/Weights-MXFP4%20MoE%20%2B%20MTP-FFAF00?style=flat-square" alt="MXFP4 and MTP">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="Apache 2.0"></a>
</p>

<br>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/mistral-5-nano.gif" alt="Mistral 5 Nano" width="140"><br><br>
      <strong>Mistral 5 Nano</strong><br>
      <sub>95B total · 7B active · 1M context · Multimodal</sub><br>
      <sub>~58 GiB MXFP4 · Runs on <strong>1× GPU</strong></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/mistral-5-flash.gif" alt="Mistral 5 Flash" width="140"><br><br>
      <strong>Mistral 5 Flash</strong><br>
      <sub>422B total · 24B active · 1M context · Multimodal</sub><br>
      <sub>~241 GiB MXFP4 · Runs on <strong>2–4× Blackwell</strong> / <strong>4× H200</strong> / <strong>8× H100</strong></sub>
    </td>
  </tr>
</table>

<br>

This repository is a [vLLM](https://github.com/vllm-project/vllm) fork maintained by **Mistral** with the model implementations, quantization kernels, and sparse attention kernels required to serve **Mistral 5 Nano** and **Mistral 5 Flash** through an OpenAI-compatible API.

> [!WARNING]
> **Disclaimer: this is not max brrrr.** This repository is a *reference implementation*.

### Highlights

- **Hybrid GDP + Sparse MQA architecture:** combines linear-attention throughput with sparse full-attention recall up to **1M tokens** (`1,048,576`).
- **MXFP4 Mixture-of-Experts:** 512 routed experts (10 active + 1 shared) running on FlashInfer CuTe-DSL W4A8 kernels on **Blackwell** and Humming kernels on **Hopper**.
- **Built-in 3-token MTP:** multi-token prediction speculative decoding drafter shipped directly inside the checkpoints.
- **Native multimodal, reasoning & tools:** Pixtral vision encoder (native resolution up to 1540 px), configurable `reasoning_effort` (`low`, `high`, `max`), and native function calling.
- **Zero-config quantization:** quantization schemes are auto-detected from the checkpoint metadata — no manual `--quantization` flag required.

---

## Contents

- [Requirements](#requirements)
- [Weights](#weights)
- [Install](#install)
- [Serve the models](#serve-the-models)
- [Query the server](#query-the-server)
- [Reference results](#reference-results)
- [Known limitations](#known-limitations)
- [License](#license)

---

## Requirements

### Hardware

Both **NVIDIA Blackwell** (`SM100` / `SM103`) and **NVIDIA Hopper** (`SM90`) GPUs are supported.

| Model | Params (Total / Active) | Checkpoint Size | Blackwell (`B200` / `GB200` / `B300` / `GB300`) | Hopper (`H100` / `H200`) |
| --- | --- | --- | --- | --- |
| **Mistral 5 Nano** | 95B / 7B | ~58 GiB | **1× GPU** (`TP=1`) | **1× H100 / H200** (`TP=1`) |
| **Mistral 5 Flash** | 422B / 24B | ~241 GiB | **2× minimum**, **4× recommended** (`TP=4`) | **4× H200** (`TP=4`) or **8× H100** (`TP=8`) |

- **Blackwell (recommended):** unlocks FlashInfer CuTe-DSL W4A8 MoE kernels, compiled FlashMLA SM100 sparse-MQA kernels, and cuDNN Frost GDP prefill for maximum throughput.
- **Hopper:** runs MXFP4 routed experts through Humming kernels, sparse-MQA through Triton kernels, and GDP through FLA.

### Software

- **Python:** `>= 3.11, < 3.15`
- **CUDA:** 13.x toolchain (`nvcc 13.2` tested; CUDA `>= 12.8` required for SM100 FlashMLA)
- **Core stack:** PyTorch `2.14.0`, FlashInfer `0.7.6.post1`, `mistral-common >= 2.0.0rc1` (`tekken.json` v15)
- **Source-build prerequisites (for `--no-build-isolation`):** `git` plus `requirements/build/cuda.txt` (`cmake >= 3.26.1`, `ninja`, `setuptools >= 78.1.1,<81.0.0`, `setuptools-rust >= 1.9.0`, `torch`, ...)

---

## Weights

If you're here, you've probably already found the BitTorrent magnets — nicely done (and remember to seed!).

Once downloaded, each checkpoint directory should contain Mistral's sharded consolidated format:

```text
mistral-5-nano-mxfp4/                           # ~58 GiB (7 files)
├── consolidated-00001-of-00004.safetensors
├── ...
├── consolidated-00004-of-00004.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json

mistral-5-flash-mxfp4/                          # ~241 GiB (16 files)
├── consolidated-00001-of-00013.safetensors
├── ...
├── consolidated-00013-of-00013.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json
```

---

## Install

### Blackwell (build from source — recommended)

This repository pins FlashMLA (`cmake/external_projects/flashmla.cmake`) to a commit with optimized **SM100 sparse-MQA** attention kernels that are only included in a source build.

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview

# Build tools (cmake, ninja, setuptools<81, setuptools-rust, torch, ...).
# --no-build-isolation below builds against this environment, so install them first.
pip install -r requirements/build/cuda.txt

# Compile for Blackwell only (B200/GB200 = 10.0, B300/GB300 = 10.3): much faster
# than the default list of architectures.
export TORCH_CUDA_ARCH_LIST="10.0;10.3"

# Full CUDA build, with the Run:ai model streamer extra for fast multi-GPU loading.
pip install -e '.[runai]' --no-build-isolation
```

- `uv pip install` works for both steps too, as long as the second one remains a source build.
- Set `MAX_JOBS` (e.g. `MAX_JOBS=8`) if parallel CUDA compilation runs low on host RAM. A Rust toolchain is optional.
- Omit `[runai]` (`pip install -e . --no-build-isolation`) if you only serve Mistral 5 Nano on 1 GPU.

Check the server startup logs to confirm the compiled SM100 attention kernels are active:

- **Optimized (source build):** `SPARSE_MQA runs vLLM's FlashMLA kernels on SM100.`
- **Fallback (precompiled wheel):** `This vLLM build's FlashMLA has no sparse-MQA kernels; SPARSE_MQA runs its Triton kernels on SM100.`

### Hopper (or quick start with precompiled binaries)

On **Hopper (H100 / H200)**, sparse-MQA uses Triton kernels rather than SM100 FlashMLA, so you can skip the CUDA compilation step with `VLLM_USE_PRECOMPILED=1` (this also works on Blackwell if you want a fast setup using Triton sparse-MQA):

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview
pip install 'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14'
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
  pip install -e '.[runai]' --no-build-isolation
```

*(Pinning `VLLM_PRECOMPILED_WHEEL_COMMIT` matches the upstream vLLM base commit directly without fetching upstream git history or drifting to a newer nightly ABI. If you need a full source build on Hopper, install `requirements/build/cuda.txt` and build with `TORCH_CUDA_ARCH_LIST="9.0"`.)*

---

## Serve the models

Both checkpoints auto-detect their quantization scheme from `params.json` and safetensors headers — no `--quantization` flag is needed.

### Mistral 5 Nano (1× GPU)

```bash
vllm serve ./mistral-5-nano-mxfp4 \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --max-model-len 1048576
```

### Mistral 5 Flash (4× Blackwell or 4× H200)

Adjust `--tensor-parallel-size` to your setup (`2` on 2× B200/B300, `4` on 4× B200/GB200/B300/GB300/H200, or `8` on 8× H100):

```bash
vllm serve ./mistral-5-flash-mxfp4 \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format runai_streamer \
  --model-loader-extra-config '{"distributed": true}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --tensor-parallel-size 4 \
  --max-model-len 1048576
```

> [!TIP]
> `--load-format runai_streamer` with `'{"distributed": true}'` speeds up multi-GPU checkpoint loading. If you did not install the `[runai]` extra, replace those two flags with `--load-format mistral`.

### Serving notes

- **Auto-detected quantization:** vLLM automatically selects `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts` for Nano (MXFP8 trunk + MXFP4 routed experts) and `mistral_bf16_mxfp4_mxfp8_routed_experts` for Flash (BF16 trunk + MXFP4 routed experts).
- **KV cache:** defaults to `fp8_ds_mla` (`block_size=64`) for both models to halve KV-cache memory and maximize throughput. Pass `--kv-cache-dtype bfloat16` if you prefer full-precision KV cache.
- **1M context window:** at `--max-model-len 1048576`, 1× GB300 holds KV cache for ~27 concurrent full-length Nano requests, and 4× GB300 hold ~19 full-length Flash requests. Lower `--max-model-len` to free memory for higher concurrency (especially on 80 GB H100s). If you serve past a checkpoint's recorded `max_position_embeddings`, prefix the command with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.
- **Multi-token prediction (MTP):** 3 speculative tokens are built into both checkpoints and recommended for lower latency.
- **Reasoning & tool parsing:** `--reasoning-parser mistral` extracts `[THINK]...[/THINK]` traces into `message.reasoning` (omit it to keep reasoning inline inside `message.content`). `--tool-call-parser mistral --enable-auto-tool-choice` enables native OpenAI tool calling.
- **Expected startup logs:** `Error parsing config ... model_type` lines during startup are harmless — vLLM logs them before falling back to `params.json`.

The server listens on `http://localhost:8000` by default.

---

## Query the server

The server exposes an OpenAI-compatible API. The model ID is the path passed to `vllm serve` unless you set `--served-model-name`.

> [!NOTE]
> **Recommended sampling:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`. Lower `top_p` values such as `0.95` increase the chance of endless generations. `temperature` and `top_p` are already the server defaults; `min_p` is not, so pass it with each request, as in the examples below.
> **`reasoning_effort`:** accepts `"low"`, `"high"`, and `"max"` (defaults to `"low"` when omitted).

### Quick `curl` check

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005
  }'
```

<details>
<summary><strong>Python (OpenAI SDK) — Reasoning</strong></summary>

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
model = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "How many primes are there below 100?"}],
    extra_body={"reasoning_effort": "high", "min_p": 0.005},  # effort: "low", "high", or "max"
    temperature=1.0,
    top_p=1.0,
)

print("REASONING:\n", response.choices[0].message.reasoning)
print("CONTENT:\n", response.choices[0].message.content)
```

</details>

<details>
<summary><strong>Vision (Pixtral vision encoder)</strong></summary>

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
      ]
    }],
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005
  }'
```

</details>

<details>
<summary><strong>Tool calling (Python OpenAI SDK)</strong></summary>

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
model = client.models.list().data[0].id

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
    tools=tools,
    tool_choice="auto",
    temperature=1.0,
    top_p=1.0,
    extra_body={"min_p": 0.005},
)

print(response.choices[0].message.tool_calls)
```

</details>

---

## Reference results

Indicative scores measured with this repository on GB300 (tensor parallelism only, `temperature=1.0`, `top_p=0.95` prior to the `top_p=1.0` recommendation, `reasoning_effort="high"`, MTP with 3 speculative tokens). Because this evaluation harness differs from Mistral's official benchmark pipeline, expect small variations.

| Model | GSM8K (`avg@4`) | AIME25 (`avg@8`) | AIME24 (`avg@8`) |
| --- | :---: | :---: | :---: |
| **Mistral 5 Nano** | 97.0 | 94.2 | 96.7 |
| **Mistral 5 Flash** | 97.6 | 93.8 | 99.2 |

---

## Known limitations

- **Tensor parallelism only:** decode-context, data, and expert parallelism have not been validated with these models yet.
- **Ongoing performance tuning:** Blackwell gets peak throughput from source-built FlashMLA SM100 + CuTe-DSL W4A8 kernels; Hopper runs via Humming + Triton kernels and optimization is ongoing.

---

## License

This fork, like upstream [vLLM](https://github.com/vllm-project/vllm), is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
