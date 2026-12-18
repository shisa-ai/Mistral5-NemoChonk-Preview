# NemoChonk tuned to 2.2× in 55 min, with 26 min spent waiting for server reloads

The agent set up the `nemochonk` env, served NemoChonk on GPU0 and tuned it from 100 to 219 output tok/s single-stream (376 → 1037 tok/s at 8 concurrent) in 55m 29s, unaided after the first minute. Online MXFP8 on `lm_head`, `wqkv_gate` and the routed projections (T334–T366) gave most of the gain; about 26 min of the run was fixed `sleep` waits for 16 server reloads.

- **Harness:** Jouzu 0.3.0-dev.20261218-053132+gb81cc19e · Pi 1.10.0 · core profile (versions at review time)
- **Model:** DeepSeek V4.1 Flash 1214
- **Effort:** xhigh
- **Workspace:** sm120-tuning
- **When:** 2026-12-18 08:12:26 – 09:07:56 (UTC+9)
- **Scope:** Turns 1-461 of 512, leaving out 462-512 · Excluded T462-T512 (later questions about prefill speed, the public fork, README, Reddit post and the /analyze request) because they are follow-ups about the finished tuning run.

## At a glance

| Time | Duration | Share |
| --- | ---: | ---: |
| Total | 55m 29s | 100.0% |
| Waiting for the user | 5ms | 0.0% |
| Model active | 16m 11s | 29.2% |
| Tool execution | 38m 42s | 69.7% |
| Approvals, retries and queueing | 36.0s | 1.1% |

| User requests | Model turns | Failed turns | Median response | 90th percentile | Output tokens/s | Compactions | Child runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 461 | 0 | 1.5s | 3.9s | 284.7 | 3 | 0 |

| Input tokens | Cached | Cache % | Uncached | Output tokens | Reasoning | Largest prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ≥90.9M | 89.9M | 98.9% | 968k | ≥276k | 173k | 377k |

| Tool calls | Calls | Failed | Failed % | Time |
| --- | ---: | ---: | ---: | ---: |
| All tools | 627 | 18 | 2.9% | 39m 8s |
| bash | 571 | 18 | 3.2% | 39m 5s |
| bg_task | 31 | 0 | 0.0% | 2.6s |
| edit | 10 | 0 | 0.0% | 42ms |
| vcc_recall | 5 | 0 | 0.0% | 159ms |
| 5 others | 10 | 0 | 0.0% | 31ms |

## What was delivered

| Requested | Status | Evidence | Turn |
| --- | --- | --- | --- |
| New mamba env with Mistral's vLLM fork | Delivered | `nemochonk` env, fork at `16916ca` | T26 |
| NemoChonk serving on GPU0 | Delivered | `/health` HTTP 200 on `:8010` | T458 |
| Faster inference, kernel tuning allowed | Delivered | 219.4 out tok/s single-stream | T442 |
| Changes committed | Delivered | `5746cb9`, 10 files | T456 |

## Results

| Measure | Before | After | Turn |
| --- | ---: | ---: | --- |
| Single-stream decode (out tok/s) | 100.3 | 219.4 | T97 → T442 |
| Inter-token latency (ms) | 8.06 | 4.29 | T97 → T442 |
| Short-prompt TTFT (ms) | 252.5 | 38.5 | T97 → T442 |
| Prefill 1.6K prompt (prompt tok/s) | 6419 | 36846 | T104 → T442 |
| Prefill 6.4K prompt (prompt tok/s) | 14879 | 30230 | T104 → T442 |
| 8-request throughput (out tok/s) | 375.8 | 1036.9 | T104 → T442 |
| 16-request throughput (out tok/s) | — | 1644.2 | T442 |

The committed WORKLOG calls 130 tok/s single and 393 tok/s at 8 concurrent "before tuning" (T454); that is the best pre-target config (T228), not the first-server baseline. It also calls the no-target eval "~2-3x slower per request", while the recorded latencies (T432 vs T443) differ by 1.2–1.4×.

## What happened

| Turns | Took | Work | Result |
| --- | ---: | --- | --- |
| T1-T60 | 6m 15s | Env setup: fork clone, mamba env, install workarounds | `nemochonk` env ready |
| T61-T106 | 6m 44s | Bring-up: MoE gemm-type patch, cold start | Baseline 100.3 tok/s |
| T107-T175 | 11m 0s | Torch profile and b12x/humming/torch linear sweep | No gain; profile found BF16 `lm_head` |
| T176-T206 | 5m 12s | MTP depth sweep, deepest setting kept | 121 tok/s |
| T207-T278 | 9m 16s | Gate/decay and skinny-GEMM patches, parser cache | 130 tok/s |
| T279-T374 | 9m 57s | Online MXFP8 targets, fp32-head cast fix | 1016.4 tok/s |
| T375-T461 | 7m 5s | Grouped MoE and `o_proj` test, FLA BV=8, eval, commit | 1644.2 tok/s |

The 121 tok/s result is at MTP depth 3; the 1016.4 and 1644.2 tok/s results are 8- and 16-request concurrency.

## What went wrong

| Problem | Turns | Cost |
| --- | --- | ---: |
| Fixed `sleep` waits for server reloads | T75-T441 | ≈26m |
| Restarts that gave no measurable gain | T134-T382 | 6 restarts |
| Failed launches before MXFP8 targets worked | T334-T362 | 4m 38s |

- **The checkpoint is only read at startup, so every experiment paid ~90 s.** Sixteen `bg_task` server launches each reloaded the 59 GB model and captured CUDA graphs; explicit `sleep` calls total about 26 min of the 39m 5s of tool time.
- **Six restarts measured within noise of their predecessor.** b12x, humming and torch linear backends (388.0, 384.7, 373.7 tok/s at 8 vs 375.8 baseline, T137-T147), gate/decay (382.2, T210), skinny GEMM plans (393–394, T228) and grouped MoE + `o_proj` (958.9–1007.1 vs 1016.4, T382); the skinny and grouped changes were later reverted (T333, T436).
- **The online MXFP8 target path crashed three times before it ran.** The first launch failed inside the online MXFP8 method (fixed T338); the next two hit `ValueError: A head_dtype different from the model dtype is only supported for an unquantized lm_head` (T342, T348), fixed by casting in `logits_processor.py` (T362).

## What went well

- **One benchmark script made every config comparable:** `/tmp/bench_nemochonk.py` (T97) ran the same single, long-prefill and concurrency modes against every server, so each restart produced a number in the same units (T137, T228, T366, T442).
- **Profiling found the target before the edits:** the torch profile (T111-T122) showed the BF16 `lm_head` at 987 µs/step, which the online MXFP8 targets and the quantized-head cast then removed (T334-T366).
- **No-gain changes were reverted and quality was checked against a baseline:** the skinny plans were removed (T333), the final server kept indexed MoE (T436), and the 10-prompt eval ran on both the no-target baseline (T432) and the final config (T443).

## Steering

> let's get the new mistral nemochonk (just downloaded) up and running on GPU0 - the model card has the info, requires setting up a new mamba env w/ their custom vllm fork

> while we're at it we should see how fast we can get it inferencing, including doing our own kernel tuning if necessary as the model card says their reference implementation isn't fast/optimized so I'm sure we can improve it

No further user input arrived after 08:13:30; the agent finished unaided and left the server running.

## Next time

- **Profile first, then edit:** the T111-T122 profile already pointed at the BF16 `lm_head`, so running the online MXFP8 targets first would have skipped the 23 minutes of backend, MTP, gate/decay and skinny-GEMM experiments (T107-T232) that moved 100 → 130 tok/s.
- **Script config sweeps instead of one spawn and `sleep` per config:** the MTP sweep script (T167) tried four depths in one background job; the same pattern for backends and targets would remove most of the 26 min of waits.
- **Benchmark the config you document as the baseline:** put the first-server numbers (T97/T104) in the WORKLOG, and make the "2-3x slower" eval claim (T454) match the 1.2–1.4× latencies in T432/T443.
- **Run a real quality eval on the MXFP8 targets:** 4 of 10 baseline prompts returned no content (T443), so the smoke check cannot sign off the quantized `lm_head`, `wqkv_gate` and routed projections.
- **Harness:** a background-task readiness wait that blocks on the port or `/health` would replace the fixed `sleep 60-90` calls that consumed about 26 min.

---

## Measurements

| Request | First turn | Turns | Tool calls | Errors | Model time | Tool time | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | T1 | 14 | 50 | 4 | 33.6s | 40.0s | 11,070 |
| P2 | T15 | 447 | 577 | 14 | 15m 37s | 38m 28s | 265,383 |

| Model · thinking | Turns | Errors | Time | Uncached input | Cache read | Cache write | Output | Reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash 1214 · xhigh | 461 | 0 | 16m 11s | 968,402 | 89,907,776 | 0 | 276,453 | 172,751 |

| Tool | Calls | Errors | Time |
| --- | ---: | ---: | ---: |
| bash | 571 | 18 | 39m 5s |
| bg_task | 31 | 0 | 2.6s |
| vcc_recall | 5 | 0 | 159ms |
| edit | 10 | 0 | 42ms |
| TaskCreateMany | 1 | 0 | 15ms |
| read | 4 | 0 | 12ms |
| bg_status | 3 | 0 | 3ms |
| agent_no_reply | 1 | 0 | 1ms |
| get_goal | 1 | 0 | 0ms |

| Slowest turns | Request | Time | Output tokens | Tools requested |
| --- | ---: | ---: | ---: | ---: |
| T162 | P2 | 14.8s | 5,799 | bash |
| T123 | P2 | 12.2s | 4,776 | bash, bash |
| T230 | P2 | 10.0s | 3,480 | bash |
| T214 | P2 | 8.7s | 934 | bash |
| T113 | P2 | 8.7s | 2,593 | bash |

Elapsed time is divided by what ended each interval. Model and tool times add up individual durations and can overlap. Child runs are counted separately. Reasoning is part of output. A dash means unknown.

Reviewed by DeepSeek V4.1 Flash 1214 · xhigh in 1m 37s, using 2,275,577 input and 30,095 output tokens. These are not included above.
