# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Held-out mtpbench: 10 prompts, 256 output tokens, unique cache salt."""

import argparse
import asyncio
import json
import time
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

import httpx

DEFAULT_FIXTURE = Path(__file__).with_name("mtpbench-code-general-ja.jsonl")


def request(messages, limit):
    return dict(
        model="nemochonk",
        messages=messages,
        reasoning_effort="low",
        temperature=0,
        max_tokens=limit,
        ignore_eos=True,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
        cache_salt=uuid4().hex,
    )


async def counters(client):
    response = await client.get("/metrics")
    response.raise_for_status()
    accepted = draft = 0.0
    found = False
    for line in response.text.splitlines():
        if line.startswith("vllm:spec_decode_num_accepted_tokens_total{"):
            accepted += float(line.split()[1])
            found = True
        elif line.startswith("vllm:spec_decode_num_draft_tokens_total{"):
            draft += float(line.split()[1])
            found = True
    return (accepted, draft) if found else None


async def one(client, item, limit):
    start = time.perf_counter()
    arrivals = []
    usage = None
    finish = None
    async with client.stream(
        "POST", "/v1/chat/completions", json=request(item["messages"], limit)
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            data = json.loads(line[6:])
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices", []):
                finish = choice.get("finish_reason") or finish
                ids = choice.get("token_ids") or []
                if ids:
                    arrivals.extend([time.perf_counter()] * len(ids))
    total = time.perf_counter() - start
    count = usage["completion_tokens"] if usage else len(arrivals)
    first = arrivals[0] - start if arrivals else None
    ok = bool(first is not None and usage and count and finish in ("stop", "length"))
    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "ok": ok,
        "ttft_ms": first * 1000 if first is not None else None,
        "e2e_ms": total * 1000,
        "itl_ms": (
            (arrivals[-1] - arrivals[0]) * 1000 / (count - 1)
            if arrivals and count > 1
            else None
        ),
        "prompt_tokens": usage["prompt_tokens"] if usage else None,
        "completion_tokens": count,
        "finish": finish,
    }


async def run(args):
    items = [
        json.loads(line)
        for line in args.fixture.read_text().splitlines()
        if line.strip()
    ]
    async with httpx.AsyncClient(base_url=args.url, timeout=300) as client:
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
        before = await counters(client)
        start = time.perf_counter()
        rows = []
        for _ in range(args.repeats):
            for item in items:
                rows.append(await one(client, item, args.limit))
        wall = time.perf_counter() - start
        after = await counters(client)
    ok = [row for row in rows if row["ok"]]
    e2es = [row["e2e_ms"] for row in ok]
    ttfts = [row["ttft_ms"] for row in ok]
    itls = [row["itl_ms"] for row in ok if row["itl_ms"] is not None]
    acceptance = None
    if before is not None and after is not None:
        accepted = after[0] - before[0]
        draft = after[1] - before[1]
        acceptance = accepted / draft if draft else None
    out = {
        "label": "mtpbench",
        "fixture": str(args.fixture),
        "limit": args.limit,
        "n": len(rows),
        "ok": len(ok),
        "errors": len(rows) - len(ok),
        "wall_s": wall,
        "out_tok_s": (
            sum(row["completion_tokens"] for row in ok) / wall if wall else None
        ),
        "acceptance": acceptance,
        "ttft_p50_ms": median(ttfts) if ttfts else None,
        "e2e_mean_ms": mean(e2es) if e2es else None,
        "e2e_p50_ms": median(e2es) if e2es else None,
        "itl_p50_ms": median(itls) if itls else None,
        "completion_tokens": sum(row["completion_tokens"] for row in ok),
        "requests": rows,
    }
    print(json.dumps(out), flush=True)
    if len(ok) != len(rows):
        raise SystemExit("mtpbench had failed requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.limit <= 0 or args.repeats <= 0:
        parser.error("--limit and --repeats must be positive")
    asyncio.run(run(args))
