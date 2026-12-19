# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Matched streaming and quality probes for an otherwise idle Nano server."""

import argparse
import asyncio
import json
import time
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import median
from uuid import uuid4

import httpx
import regex as re
from prometheus_client.parser import text_string_to_metric_families

SHORT = "Write an essay about the history of the printing press."
PASSAGE = "The quick brown fox jumps over the lazy dog. "
LOOKUP = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up weather by city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def request(prompt, limit, **kwargs):
    return dict(
        model="nemochonk",
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort="low",
        temperature=0,
        max_tokens=limit,
        cache_salt=uuid4().hex,
        **kwargs,
    )


async def counters(client):
    response = await client.get("/metrics")
    response.raise_for_status()
    values = Counter()
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.labels.get("model_name") == "nemochonk":
                values[sample.name.removeprefix("vllm:")] += sample.value
    required = {
        "request_decode_time_seconds_sum",
        "request_success_total",
        "prompt_tokens_cached_total",
        "spec_decode_num_drafts_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total",
    }
    if missing := required.difference(values):
        raise RuntimeError(f"Missing nemochonk metrics: {sorted(missing)}")
    return values


async def stream(client, repetitions, limit, first=None):
    prompt = SHORT if not repetitions else PASSAGE * repetitions + SHORT
    body = request(
        prompt,
        limit,
        ignore_eos=True,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
    )
    start = time.perf_counter()
    arrivals = []
    usage = None
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(f"Server error during stream: {data['error']}")
            if data.get("usage"):
                usage = data["usage"]
            for choice in data["choices"]:
                ids = choice.get("token_ids") or []
                if ids:
                    arrivals.extend([time.perf_counter()] * len(ids))
                    if first is not None:
                        first.set()
    if (
        not usage
        or usage["completion_tokens"] != len(arrivals)
        or len(arrivals) != limit
    ):
        raise RuntimeError(f"Incomplete stream: {len(arrivals)} tokens, usage={usage}")
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "ttft_ms": 1000 * (arrivals[0] - start),
        "itl_ms": 1000 * (arrivals[-1] - arrivals[0]) / (limit - 1)
        if limit > 1
        else None,
    }


async def measure(client, case, prompts, limit):
    before = await counters(client)
    start = time.perf_counter()
    async with asyncio.TaskGroup() as group:
        first = asyncio.Event() if case == "mixed" else None
        tasks = []
        for length in prompts:
            tasks.append(group.create_task(stream(client, length, limit, first)))
            if first is not None:
                await first.wait()  # Inject the long prefill during active decode.
                first = None
    elapsed = time.perf_counter() - start
    rows = [task.result() for task in tasks]
    delta = await counters(client)
    delta.subtract(before)
    if delta["request_success_total"] != len(rows):
        raise RuntimeError("Request count mismatch; use an idle server")
    drafts = delta["spec_decode_num_drafts_total"]
    proposed = delta["spec_decode_num_draft_tokens_total"]
    accepted = delta["spec_decode_num_accepted_tokens_total"]
    if delta["prompt_tokens_cached_total"]:
        raise RuntimeError("Unexpected prefix cache hit")
    if limit > 1 and not (drafts > 0 and proposed > 0 and 0 <= accepted <= proposed):
        raise RuntimeError("Missing or inconsistent speculation metrics")
    return dict(
        case=case,
        requests=rows,
        output_tok_s=limit * len(rows) / elapsed,
        ttft_ms=median(r["ttft_ms"] for r in rows),
        itl_ms=median(r["itl_ms"] for r in rows) if limit > 1 else None,
        drafts=drafts,
        proposed=proposed,
        accepted=accepted,
        acceptance=accepted / proposed if proposed else None,
        accepted_per_step=accepted / drafts if drafts else None,
        decode_ms_per_step=1000 * delta["request_decode_time_seconds_sum"] / drafts
        if drafts
        else None,
    )


async def quality(client, gsm8k, count):
    async def answer(prompt, **kwargs):
        response = await client.post(
            "/v1/chat/completions", json=request(prompt, 1024, **kwargs)
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]

    checks = {}
    for name, prompt, expected in [
        ("arithmetic", "What is 17 * 23? Return only the number.", "391"),
        ("japanese", "日本の首都を漢字二文字だけで答えてください。", "東京"),
        (
            "code",
            "What is printed by Python: print(sum(range(8)))? Just the number.",
            "28",
        ),
    ]:
        msg = await answer(prompt)
        checks[name] = (msg.get("content") or "").strip() == expected
        if name == "arithmetic":
            checks["reasoning"] = bool(msg.get("reasoning"))
    msg = await answer("Use get_weather for Paris.", tools=[LOOKUP], tool_choice="auto")
    calls = msg.get("tool_calls") or []
    fn = calls[0]["function"] if calls else {}
    checks["tool"] = (
        len(calls) == 1
        and fn["name"] == "get_weather"
        and json.loads(fn["arguments"]) == {"city": "Paris"}
    )
    msg = await answer(
        "Return a JSON object with the integer sum of 7 and 5 in the field total.",
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "total",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"total": {"type": "integer"}},
                    "required": ["total"],
                    "additionalProperties": False,
                },
            },
        },
    )
    checks["schema"] = json.loads(msg["content"]) == {"total": 12}
    if gsm8k:
        with gsm8k.open() as f:
            questions = [json.loads(line) for line in islice(f, count)]
        if not questions or len(questions) != count:
            raise ValueError("Expected --count rows of GSM8K test JSONL")

        async def solve(row):
            msg = await answer(
                row["question"] + "\nEnd with #### and the numeric answer."
            )
            numbers = re.findall(
                r"-?\d+(?:\.\d+)?", (msg.get("content") or "").replace(",", "")
            )
            gold = row["answer"].split("####")[-1].replace(",", "")
            return bool(numbers) and float(numbers[-1]) == float(gold)

        results = []
        for i in range(0, count, 8):
            results.extend(
                await asyncio.gather(*(solve(q) for q in questions[i : i + 8]))
            )
        checks["gsm8k_count"] = count
        checks["gsm8k_correct"] = sum(results)
        checks["gsm8k_missed"] = [i for i, ok in enumerate(results) if not ok]
    return checks


async def run(args):
    async with httpx.AsyncClient(base_url=args.url, timeout=180) as client:
        deadline = time.monotonic() + 600
        while True:
            try:
                if (await client.get("/health")).is_success:
                    break
            except httpx.ConnectError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("Server not ready")
            await asyncio.sleep(0.25)
        if args.started_at:
            print(json.dumps({"ready_s": time.time() - args.started_at}), flush=True)
        if args.server_log:
            log = args.server_log.read_text()
            for key, pattern in [
                ("graph_gib", r"Graph capturing finished .*?took ([\d.]+) GiB"),
                ("kv_gib", r"Available KV cache memory: ([\d.]+) GiB"),
                ("kv_tokens", r"GPU KV cache size: ([\d,]+) tokens"),
            ]:
                matches = re.findall(pattern, log)
                if not matches:
                    raise ValueError(f"Missing {key} in {args.server_log}")
                value = matches[-1].replace(",", "")
                print(json.dumps({key: float(value)}), flush=True)
        if args.repeats:
            print(json.dumps(await measure(client, "first", [0], 128)), flush=True)
        for _ in range(args.repeats):
            for case, prompts, limit in [
                ("short", [0], 128),
                ("2k", [200], 128),
                ("6k", [600], 128),
                ("conc8", [160] * 8, 128),
                ("conc16", [160] * 16, 128),
                ("mixed", [0, 600], 128),
                ("25k", [2500], 1),
            ]:
                print(
                    json.dumps(await measure(client, case, prompts, limit)), flush=True
                )
        if args.quality or args.gsm8k:
            checks = await quality(client, args.gsm8k, args.count)
            print(json.dumps(checks))
            if any(v is False for v in checks.values()):
                raise SystemExit("Quality smoke check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--started-at", type=float, help="Server launch Unix timestamp")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--gsm8k", type=Path, help="OpenAI GSM8K test JSONL")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.repeats < 0 or args.count <= 0:
        parser.error("--repeats must be nonnegative and --count must be positive")
    asyncio.run(run(args))
