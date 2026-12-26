# SM120 tuning results and evidence

Detailed results for the shisa-ai Mistral 5 Nano (95B-A7B) SM120 tuning work.
The fork summary is in [README.md](../README.md).

All measurements use one RTX PRO 6000 Blackwell (SM120, 96 GiB), model snapshot
`734979ee6f2e51b194a223139ce58b00f7a6dde2`, `--max-model-len 32768`,
`temperature=0`, 128-token outputs (`reasoning_effort=low`), Humming linear
backend, and 0.90 memory utilization. Batching, prefix-cache, and MTP settings
are stated per section.

## Post-merge replay

GPU0 RTX PRO 6000, Nano snapshot `734979ee6f2e51b194a223139ce58b00f7a6dde2`,
fork `24ccfaf`, Humming 0.1.21.post1. The baseline and final replay used
the same defaults. Differences between runs are not optimization gains.
All 1,524 requests in each sweep passed. Median aggregate output tokens/s
across three bursts, ~1.6K input and 128 output tokens per request:

| Requests | 32K warm | 32K cache off | 262K warm | 262K cache off |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 306.5 | 271.6 | 288.5 | 263.5 |
| 2 | 471.2 | 418.2 | 474.5 | 408.1 |
| 4 | 736.8 | 593.0 | 753.2 | 599.0 |
| 8 | 1269.8 | 803.6 | 1284.8 | 811.0 |
| 16 | 1961.1 | 1043.3 | 1987.5 | 1040.4 |
| 32 | 2813.5 | 1211.3 | 2827.0 | 1221.0 |
| 64 | 3796.2 | 1357.1 | 3808.6 | 1347.6 |

At 32K, uncached first token took 77.7/140.5/277.0 ms at 1,621/3,221/6,421
tokens. Three `benchmark_mtpbench.py` passes gave 313.8 tok/s and 2.91 ms
median inter-token latency with MTP, 222.7 tok/s and 4.41 ms without.
Code with MTP: 361.4 tok/s, 2.67 ms. At 262K, all nine cold retrieval
prompts through 240K and all 12 tool sessions passed. GSM8K: 1,264/1,319;
smoke 10/10, broader 14/14, translation chrF-lite 39.57 on 25 examples.

For short streams sharing a server with 100K prefill, try
`--max-num-batched-tokens 4096 --max-num-seqs 64`. On GPU3 this reduced
short first-token p95 from 872–888 to 409 ms versus 8192/64 but increased
long median first-token latency from 4.87–4.96 to 5.18 seconds.

Strict monitoring is not guaranteed on this revision. First budget use can
compile two kernels, and a 185K prefill at 4096/64 triggered unsplit FP8
attention compilation. Only a separate warmup-patched GPU3 worktree passed
that combined strict replay. See `shisa-ai/sm120-tuning` under
`nemochonk/scripts/final_*.sh` and `nemochonk/evidence/postmerge-final.*`.

## Fused indexer prefill (2026-12-27)

The sparse-attention indexer used to write every query-key score to memory and
then scan the scores for the top 2,048. `207dc38` does both in one kernel for
requests with at least 32,768 tokens of context and 512 new tokens in the batch,
on SM120 with the FP8 cache. Shorter prefills, decode, decode context
parallelism and batch-invariant mode are unchanged. The kernel is
`fp8_prefill_fused` from Local Inference Lab's flashinfer, as shipped in Penny
Royal 3.5.0 (Apache-2.0, `vllm/third_party/b12x_dsa_indexer`).

Median TTFT in seconds over three uncached requests per length:

| Prompt tokens | 1M context | 262K context |
| ---: | ---: | ---: |
| 63,870 | 2.92 -> 2.91 | 2.94 -> 3.00 |
| 100,000 | — | 4.77 -> 4.79 |
| 185,000 | — | 9.52 -> 9.16 |
| 240,000 | 12.82 -> 11.63 | 13.00 -> 12.12 |
| 489,874 | 31.91 -> 25.40 | — |
| 1,000,000 | 92.59 -> 57.98 | — |

The 262K column is GPU0 with the README command at `--max-model-len 262144`.
The 1M column is GPU3 with these changes to that command:

```bash
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1536 vllm serve ... \
  --max-model-len 1048576 --max-num-seqs 8 --max-num-batched-tokens 5888 \
  --gpu-memory-utilization 0.85
# decode_cudagraph_capture_request_sizes: [1,2,4,8]
# num_speculative_tokens_per_batch_size: [[1,4,3],[5,8,2]]
```

An unrelated process held 12.7 GB on GPU3, so 0.85 is not a tuned value. All
retrieval requests found their three keys, including eight simultaneous 240K
prompts and two pairs of 1M prompts. In each pair the second request waited
117-118 s, down from 186-187 s. Eight-stream coding output was unchanged.
Tool sessions 12/12, smoke 10/10, broader 14/14, GSM8K 96/100 (earlier runs
97-98; those prompts are too short to use this kernel).

## Current defaults (2026-12-26)

GPU0 matched comparison, same fork `e390eb6` and server settings, 1-2 repeats.
`checkpoint-off` is `QUANT_CONFIG=off`; `previous default` is MXFP8 `lm_head` +
MXFP4 `wqkv_gate`/routed targets; `NVFP4 default` is the retained config with
NVFP4 `lm_head`, dense MLP `.mlp.w[12]`, and `shared_experts.w2` plus MXFP4
`wqkv_gate`/routed targets, alpha128k draft vocabulary, and `[[1,4,3],[5,64,2]]`
dynamic depth. Step time is acceptance-normalized:
`est_step_ms = itl_p50_ms * (1 + nspec * acceptance)`, with `nspec=2` for batch
>= 5.

| Workload | checkpoint-off step ms | previous default step ms | NVFP4 default step ms | NVFP4 vs previous | NVFP4 vs checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 9.08 | 7.22 | 6.62 | -8.2% | -27.1% |
| short | 9.19 | 7.14 | 6.76 | -5.2% | -26.4% |
| chat2k | 9.22 | 7.16 | 6.76 | -5.7% | -26.7% |
| long6k | 9.20 | 7.25 | 6.78 | -6.6% | -26.4% |
| conc8 | 13.15 | 11.14 | 11.01 | -1.2% | -16.3% |
| conc16 | 16.41 | 14.01 | 13.51 | -3.6% | -17.7% |
| mixed | 13.96 | 11.34 | 11.31 | -0.3% | -19.0% |

Raw E2E p50 ms (checkpoint-off / previous default / NVFP4 default):

| Workload | checkpoint-off | previous default | NVFP4 default |
| --- | ---: | ---: | ---: |
| first | 578.8 | 456.2 | 415.0 |
| short | 528.7 | 454.5 | 377.0 |
| chat2k | 609.0 | 522.8 | 485.4 |
| long6k | 862.9 | 709.9 | 666.9 |
| conc8 | 1428.7 | 1252.3 | 1258.3 |
| conc16 | 2242.0 | 1971.2 | 1963.3 |
| mixed | 1871.3 | 1579.1 | 1547.9 |

E2E deltas vs the previous default are inflated by MTP acceptance variation
(short median 0.381 previous vs 0.489 NVFP4); step time is the cleaner measure.
Startup was 82.8 / 63.8 / 44.0 s (cold-to-warm page cache; not a comparison).

Quality gates (smoke / GSM8K / broader / translation chrF-lite threshold 30):

| Arm | Smoke | GSM8K | Broader | chrF-lite |
| --- | ---: | ---: | ---: | ---: |
| checkpoint-off | 9/10 (`logic1` miss) | 98/100 (12, 93) | 14/14 | 41.74 |
| previous default | 10/10 | 96/100 (12, 37, 58, 93) | 14/14 | 41.72 |
| NVFP4 default | 10/10 | 98/100 (12, 93) | 14/14 | 40.13 |

## Before/After benchmark tables (2026-12-26)

GPU0, 32K, same session and client (`bench_nemochonk.py`), three passes per
server. Before is `235413e` (`humming-kernels` 0.1.20, MTP depth 3, no online
targets); After is the current default. Medians with min–max.

These replace earlier tables that compared an uncached Before (251.0 ms at 1,624
tokens, 1,367.8 ms at 8 concurrent) with a prefix-cached After, which overstated
prefill and concurrent TTFT gains.

### Prefill (single request, TTFT ms)

| Prompt tokens | Prefix cache | Before | After | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,621 | off | 102.8 (102.2–105.4) | 78.4 (78.3–78.4) | 1.31× |
| 3,221 | off | 186.1 (183.1–188.8) | 139.0 (138.6–139.6) | 1.34× |
| 6,421 | off | 351.7 (346.3–356.8) | 273.0 (271.8–276.7) | 1.29× |
| 1,621 | on, warm | 50.0 (49.7–50.4) | 35.2 (34.5–35.2) | 1.42× |
| 3,221 | on, warm | 58.1 (57.8–58.3) | 42.0 (41.8–42.4) | 1.38× |
| 6,421 | on, warm | 80.2 (79.8–83.7) | 62.4 (60.4–63.3) | 1.29× |

### Decode (single stream, `mtpbench`, 256 output tokens)

Ten held-out prompts, three passes; code is the four code prompts. Throughput is
output tokens over summed request time. Parentheses give the range across passes.

| Mode | Metric | Before | After | Change |
| --- | --- | ---: | ---: | ---: |
| No MTP | Output tok/s | 126.8 (126.7–126.9) | 222.5 (222.4–222.6) | 1.75× |
| MTP | Output tok/s | 153.9 (153.3–154.3) | 312.9 (306.5–321.6) | 2.03× |
| MTP (code) | Output tok/s | 178.3 (173.5–181.5) | 358.4 (332.6–377.2) | 2.01× |
| No MTP | ITL ms | 7.80 (7.79–7.80) | 4.41 (4.41–4.41) | 43% lower |
| MTP | ITL ms | 5.99 (5.92–6.12) | 2.88 (2.77–3.08) | 52% lower |
| MTP (code) | ITL ms | 5.29 (5.24–5.61) | 2.65 (2.55–2.93) | 50% lower |

Acceptance over all ten prompts: 0.328 before, 0.397 after.

### Concurrency (~1.6K-token prompts, 128 output tokens per request)

| Concurrency | Prefix cache | Metric | Before | After | Change |
| ---: | --- | --- | ---: | ---: | ---: |
| 8 | on, warm | Output tok/s | 894.8 (873.2–894.9) | 1,329.0 (1,280.7–1,331.7) | 1.49× |
| 8 | on, warm | TTFT p50 ms | 138.8 (134.9–146.2) | 107.7 (106.5–111.4) | 1.29× |
| 16 | on, warm | Output tok/s | 1,346.9 (1,327.7–1,384.0) | 1,975.4 (1,932.7–1,976.4) | 1.47× |
| 16 | on, warm | TTFT p50 ms | 237.8 (228.0–260.1) | 183.9 (181.0–191.8) | 1.29× |
| 8 | off | Output tok/s | 573.2 (566.8–579.3) | 838.7 (810.5–843.5) | 1.46× |
| 8 | off | TTFT p50 ms | 702.6 (695.7–714.5) | 559.5 (554.7–559.8) | 1.26× |
| 16 | off | Output tok/s | 771.8 (761.6–777.6) | 1,029.0 (1,019.9–1,031.7) | 1.33× |
| 16 | off | TTFT p50 ms | 1,401.4 (1,384.9–1,409.2) | 1,106.9 (1,102.5–1,113.5) | 1.27× |

## Upstream backports (2026-12-26)

GPU0, prefix caching off, two server launches per arm in ABBA order. Medians.

**MTP shortcut residual** ([vllm#75718](https://github.com/vllm-project/vllm/issues/75718)):
the fused add + RMSNorm updated `residual` in place before the draft MoE read it.
32K context:

| Workload | Output tok/s | E2E p50 ms | Draft acceptance |
| --- | ---: | ---: | ---: |
| short | 302.2 -> 355.8 | 423.5 -> 359.6 | 0.384 -> 0.520 |
| chat2k | 267.8 -> 279.2 | 478.0 -> 458.4 | 0.406 -> 0.450 |
| long6k | 195.5 -> 193.5 | 654.6 -> 661.4 | 0.412 -> 0.405 |
| conc8 | 799.3 -> 817.9 | 1246 -> 1218 | 0.498 -> 0.535 |
| conc16 | 1026 -> 1039 | 1949 -> 1934 | 0.505 -> 0.537 |
| mixed | 725.4 -> 734.5 | 1556 -> 1527 | 0.514 -> 0.560 |
| mtpbench | 271.6 -> 298.6 | 455.2 -> 417.7 | 0.309 -> 0.378 |

Step time is unchanged, so the gain comes from acceptance; long6k is within noise.

**4-head indexer prefill** ([#35](https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/35)):
DeepGEMM needs 32 query heads, so Nano's 4 were zero-padded. Prefill on SM12x now
scores only the real heads; decode is unchanged. Cold single requests at 262K
context, three prompts per launch:

| Prompt tokens | TTFT s | Change |
| ---: | ---: | ---: |
| 20,078 | 0.874 -> 0.863 | -1.3% |
| 50,078 | 2.352 -> 2.236 | -4.9% |
| 100,079 | 5.251 -> 4.728 | -10.0% |
| 185,079 | 11.666 -> 9.546 | -18.2% |

Both builds retrieved all 72 of 72 codes hidden in the prompts.

**Humming 0.1.21.post1** ([vllm#74834](https://github.com/vllm-project/vllm/pull/74834)):
no regression from 0.1.20. Mixed output rose 733.4 -> 765.6 tok/s; other
differences were within noise or followed draft acceptance.

**Draft depth**, retested with the residual fix; the default stays:

| Schedule | mtpbench tok/s | conc8 tok/s | conc16 tok/s |
| --- | ---: | ---: | ---: |
| `[[1,4,3],[5,64,2]]` (default) | 295.6 | 816.0 | 1035 |
| `[[1,4,4],[5,64,2]]` | 258.0 | 815.3 | 1025 |
| `[[1,4,3],[5,64,3]]` | 297.0 | 798.8 | 1010 |

**Quality**, all backports combined: smoke 10/10, broader 14/14, chrF-lite 38.57.
Full GSM8K (1,319 questions, 8 concurrent): 1,264 before the backports, 1,263
after (12 vs 11 discordant). The benchmark and quality run passed with
`--jit-monitor-mode error`.

## API compatibility (2026-12-26)

| Request | Before | After | Source |
| --- | --- | --- | --- |
| Responses `input_text` / `output_text` / `input_image` parts | 400 | accepted | [#36](https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/36) |
| Responses `tool_choice` `required` or named | not enforced | grammar-constrained | [vllm#77667](https://github.com/vllm-project/vllm/pull/77667) |
| `thinking_token_budget` | never triggered | enforced | [vllm#76178](https://github.com/vllm-project/vllm/pull/76178) |
| Effort `medium` / `xhigh` | 400 | served as `high` / `max` | `--reasoning-effort-map` |

Live check on GPU0 at 32K: text and image parts returned correct answers, a
20-token budget stopped thinking at 20 tokens, and `/v1/messages` accepted all
five effort levels. For a prompt that needs no tool, `required` produced a call
in 6/6 requests and a named tool in 4/6: text before the call is allowed, so a
call is not guaranteed before the token limit.

## NVFP4 online targets (2026-12-21)

The retained launcher changed the online targets from MXFP8 `lm_head` +
MXFP4 `wqkv_gate`/routed `down_proj`/`up_proj` to NVFP4
(`nvfp4_weight_only`) for `lm_head`, dense MLP `.mlp.w[12]`, and
`shared_experts.w2`, keeping MXFP4 for `wqkv_gate` and routed experts. Fork
commits `c8f4698` (restore BF16 MoE router gate GEMM) and `db48619` (stash the
NVFP4 target `lm_head` source for the draft copy) landed with this change;
`e390eb6` backports the upstream Mistral tool-call serialization fix.

Matched GPU2 sweep, 1-2 repeats, alpha128k draft vocabulary and dynamic depth
(`gpu2-router-bf16` baseline -> retained `gpu2-final-quant-combo`):

| Workload | E2E p50 ms baseline -> final | E2E delta | ITL p50 delta | Step ms delta |
| --- | ---: | ---: | ---: | ---: |
| first | 446.8 -> 439.6 | -1.6% | -2.0% | -7.6% |
| short | 445.7 -> 430.6 | -3.4% | -3.4% | -5.9% |
| chat2k | 489.1 -> 493.0 | +0.8% | +1.2% | -4.9% |
| long6k | 676.6 -> 672.1 | -0.7% | -0.9% | -7.7% |
| conc8 | 1238.2 -> 1231.8 | -0.5% | -1.3% | -4.1% |
| conc16 | 1955.7 -> 1941.5 | -0.7% | -2.9% | -1.6% |
| mixed | 1574.4 -> 1567.5 | -0.4% | -0.5% | -2.0% |

Quality gates for the screened arms:

| Arm | Smoke | GSM8K | Broader | chrF-lite |
| --- | ---: | ---: | ---: | ---: |
| Baseline (MXFP8 head, BF16 router) | 10/10 | 98/100 | 13/14 (translation empty=1) | 41.29 |
| Head NVFP4 | 10/10 | 98/100 | 13/14 (translation empty=1) | 38.87 |
| Dense MLP NVFP4 | 10/10 | 98/100 | 14/14 | 38.24 |
| Shared w1/w2 NVFP4 only | - | 96/100 | 14/14 | 42.67 |
| Dense MLP + shared w1/w2 NVFP4 | 10/10 | 96/100 | 14/14 | 40.85 |
| Shared w1 NVFP4 only | - | 98/100 | - | - |
| Shared w2 NVFP4 only | - | 98/100 | - | - |
| o_proj NVFP4 | 10/10 | 97/100 | 13/14 (code markdown) | 40.93 |
| Head + dense MLP + shared w2 (retained) | 10/10 | 97/100 | 14/14 | 37.70 |

`o_proj` NVFP4 and the individual head-only arm were rejected; the retained
default includes shared `w2` only. The shared-experts MXFP4/Hadamard probe
failed at engine startup.

## MTP draft vocabulary and dynamic schedule (2026-12-20)

Fork `fad822b` adds `draft_vocab_file`: a 131,072-row NVFP4 draft `lm_head`
subset plus a packed full-head copy that scores up to 64 prompt and 64 recent
tokens per request. The launcher defaults to
`mistral5-mtp-draft-vocab-alpha128k.txt` and dynamic MTP depth
`[[1,4,3],[5,64,2]]` (depth 3 at batch <= 4, depth 2 at batch 5-64).

Matched GPU2 medians, baseline `728f9b8` full draft head vs alpha128k dynamic:

| Workload | E2E p50 ms baseline -> variant | Delta | Acceptance baseline -> variant |
| --- | ---: | ---: | ---: |
| First | 491.1 -> 474.1 | -3.5% | 0.403 -> 0.411 |
| Short | 522.4 -> 506.5 | -3.0% | 0.390 -> 0.385 |
| Chat 2K | 564.5 -> 559.3 | -0.9% | 0.406 -> 0.410 |
| Long 6K | 757.7 -> 739.3 | -2.4% | 0.404 -> 0.418 |
| Conc 8 | 1329.3 -> 1310.5 | -1.4% | 0.401 -> 0.407 |
| Conc 16 | 2076.3 -> 2043.8 | -1.6% | 0.408 -> 0.409 |
| Mixed | 1635.1 -> 1641.3 | +0.4% | 0.417 -> 0.408 |

Adding the dynamic schedule: conc8 1310.5 -> 1281.6 ms (-2.2%), conc16 2043.8
-> 1980.7 ms (-3.1%), mixed 1641.3 -> 1623.2 ms (-1.1%). Streaming translation
(25 rows): E2E p50 566.2 -> 528.9 ms (-6.6%), mean 556.0 -> 528.5 ms (-5.0%),
ITL 4.19 -> 3.89 ms, output 230.2 -> 242.2 tok/s. Held-out `mtpbench` (10
prompts, 256 tokens): mean E2E 1044.3 -> 998.8 ms (-4.4%), output 245.1 ->
256.3 tok/s (+4.6%).

Quality: smoke 10/10, broader 14/14, translation 25/25 mean chrF-lite 42.18.
262K validation: 27.37 GiB KV cache, startup 41.3 s, 240,021-token prompt TTFT
16.12 s / E2E 16.13 s.

Current-default `mtpbench` (2026-12-26 GPU0, `e390eb6`, 10 prompts, 256 tokens,
32K, MTP on): 10/10 requests, mean E2E 867.6 ms, p50 806.0 ms, ITL p50
3.05 ms, output 295.1 tok/s, acceptance 0.351. Reproduce with the bundled
fixture and client:

```bash
.venv/bin/python benchmarks/benchmark_mtpbench.py --url http://127.0.0.1:8010
```

Fixture: `benchmarks/mtpbench-code-general-ja.jsonl`.

## 2026-12-20 regression checks

**`20ab0f7` -> `65cd9d3`**, same serving flags and
[benchmark client](../benchmarks/benchmark_nemochonk.py). Two RTX PRO 6000 cards
each ran both builds in opposite orders, ten rounds per build on each card;
medians over 20 rounds per build excluding the first request. Nano revision
`734979ee6f2e`, Python 3.13.18, PyTorch 2.14.0, Triton 3.8.0,
`humming-kernels` 0.1.20. Each request used a different cache salt (no prefix
cache hits).

| Prompt tokens x requests | TTFT (ms) | ITL (ms) | Decode ms/step | Draft acceptance | Accepted/step | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 26 x 1 | 26.6 -> 24.0 | 4.58 -> 4.47 | 7.989 -> 7.934 | 25.3% -> 26.3% | 0.759 -> 0.789 | 210.2 -> 216.0 |
| 2,026 x 1 | 133.1 -> 130.2 | 4.37 -> 4.45 | 8.079 -> 8.037 | 28.5% -> 27.2% | 0.854 -> 0.816 | 185.3 -> 183.2 |
| 6,026 x 1 | 280.3 -> 277.1 | 4.48 -> 4.22 | 8.146 -> 8.105 | 27.1% -> 31.1% | 0.814 -> 0.932 | 150.4 -> 157.2 |
| 1,626 x 8 | 593.7 -> 596.7 | 7.24 -> 7.20 | 13.374 -> 13.233 | 28.1% -> 28.3% | 0.844 -> 0.850 | 657.8 -> 659.9 |
| 1,626 x 16 | 1182.3 -> 1190.7 | 9.14 -> 9.17 | 17.680 -> 17.533 | 28.5% -> 28.2% | 0.854 -> 0.845 | 860.1 -> 858.9 |
| 26 then 6,026 during decode | 169.1 -> 167.4 | 6.55 -> 6.49 | 11.692 -> 11.657 | 26.2% -> 26.9% | 0.787 -> 0.806 | 249.7 -> 249.9 |
| 25,026 x 1, prefill only | 1204.3 -> 1210.5 | - | - | - | - | - |

Median decode steps were slightly faster, but output throughput varied with
draft acceptance. The 2K case accepted fewer draft tokens and generated fewer
tokens per second. An earlier 15-round comparison before the prefill warmup
change measured 214.4 -> 210.1 tok/s as acceptance fell from 26.3% to 24.7%. At
8 and 16 concurrent requests the throughput change was under 0.4% either way.
Requests generated 128 tokens except for the one-token prefill probe.

- **Startup:** With primed caches both builds were ready in 42.0-42.4 s, with
  2.26 GiB for graphs and 33.4 GiB available for KV. First-request TTFT was
  54.0 -> 30.3 ms on one card and 44.9 -> 38.6 ms on the other. With empty
  compiler caches, short-prefill warmup (`40cebb7` -> `65cd9d3`) moved
  compilation of four BF16 split variants before readiness: first-request TTFT
  **386.7 -> 37.8 ms**, launch-to-ready 139.0 -> 139.8 s (one launch each; JIT
  monitor in `warn` -> `error` mode). Both cold and warm launches of the
  updated build passed `--jit-monitor-mode error`; `20ab0f7` failed on the
  first prompt.
- **Quality:** Both builds passed 6/6 smoke checks. On the same first 100 GSM8K
  test rows, the baseline scored 98 and 98; the updated build scored 99 and 98,
  and 97 in a separate strict-monitor run. Changing only `wqkv_gate` gave 98
  with MXFP4 vs 97 with MXFP8 and left 33.4 vs 32.59 GiB available for KV. This
  sample does not establish a quality difference.
- **Correctness:** In an isolated 256-token decay test using a Nano layer-zero
  gate, state retention changed from 0.791802 to 0.816422, matching the
  reference. CUDA graph replay preserved the addresses of all packed weights
  and scales across a 512-expert reload. With `VLLM_BATCH_INVARIANT=1`, expert
  outputs matched a fresh load exactly. The 262,144-row target and draft heads
  also matched a fresh load after a weight change.
- **Profiling:** A four-token verification step at batch one took **10.08 ->
  9.39 us per GDP layer** under graph replay, including gate projection and
  convolution. Profiled 12 steady-state decode steps before the prefill warmup
  change. At batch one, routed expert matrix multiplies accounted for 19.9% of
  summed GPU kernel time vs 2.2% for the fused GDP recurrence. At batch eight
  the shares were 37.3% and 3.2%. These are not fractions of wall-clock time.

## 2026-12-19 matched validation

PR #15 fused Triton GDP Householder decode plus an SM120 tile selector (`BV=8`,
1 warp for batches up to 32 and MTP widths 1-4; `BV=32`, 1 warp at 192+ decode
tokens), compact CUDA graph grids, an NVFP4 MTP draft `lm_head` copy, and online
targets MXFP8 `lm_head` + MXFP4 `wqkv_gate` and routed expert
`down_proj`/`up_proj`. Against the previous fork main (MXFP8 targets) on GPU2 at
32K: decode step ms first 8.53 -> 7.84 (-8.1%), short 8.48 -> 7.89 (-7.0%), 2K
8.59 -> 8.04 (-6.4%), 6K 8.65 -> 7.98 (-7.7%), conc16 17.34 -> 16.32 (-5.9%),
mixed 14.26 -> 14.11; 25K prefill TTFT 1340 -> 1241 ms (-7.4%); startup ~41 s
with 0.64 GiB graph memory.

Quality gates: smoke 10/10, GSM8K 97-98/100, broader 14/14 (code,
Japanese/bilingual, reasoning, tool calling, 25-row translation chrF-lite 40.68
against prior Chotto references). 262K serving was validated with a
240,021-token prompt (TTFT 15.82 s, smoke 10/10).

## Rejected experiments

- b12x linear backend: +4-5% decode step.
- CUTLASS / FlashInfer CUTLASS fallback: ~2x slower decode.
- `o_proj` MXFP8: flat/slower.
- NVFP4 `o_proj`: broader 13/14 (code markdown syntax failure).
- Grouped Humming MoE: +2% step.
- F16 accumulation: unsupported for block-scaled layers.
- PR #21 (fused GDP gate): no reliable MTP decode gain.
- NVFP4 head-only and shared-w1 arms: not retained; shared-w2 is in the default.
- Shared-experts MXFP4/Hadamard probe: failed at engine startup.
