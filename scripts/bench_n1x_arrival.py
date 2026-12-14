"""Measure a short request arriving during a long prompt's prefill."""

import argparse
import http.client
import json
import re
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=9123)
parser.add_argument("--repetitions", type=int, default=3)
parser.add_argument("--arrival-after", type=int, default=1024,
                    help="submit the paired short request after observing at least this many prompt rows")
parser.add_argument("--reference", type=Path, help="compare paired token IDs and any shared burst against a previous run")
parser.add_argument("--output", required=True)
parser.add_argument("--expect", choices=("early", "queued"), help="assert first-content order")
parser.add_argument("--token-log", type=Path, help="compare exact IDs from a server using --dump-tokens")
parser.add_argument("--cancel-long", action="store_true", help="also disconnect the long client after short first content")
parser.add_argument("--burst", type=int, default=0, help="also submit N short requests during one long prefill")
parser.add_argument("--burst-repetitions", type=int, default=1, help="repeat the burst with the same standalone references")
args = parser.parse_args()
if not 1 <= args.arrival_after < 12000:
    parser.error("--arrival-after must be between 1 and 11999")
if args.reference and not args.token_log:
    parser.error("--reference requires --token-log on both runs")
if args.repetitions < 1 or (args.cancel_long and args.expect != "early"):
    parser.error("Use positive repetitions and --expect early for --cancel-long")
if args.burst < 0 or (args.burst and args.expect != "early"):
    parser.error("Use --expect early with a positive burst size")
if args.burst_repetitions < 1 or (args.burst_repetitions != 1 and not args.burst):
    parser.error("--burst-repetitions requires --burst and a positive count")
url = f"http://127.0.0.1:{args.port}"


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


with request("/v1/models") as response:
    model = json.load(response)["data"][0]["id"]


def body(prompt, cap):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 6701,
        "max_tokens": cap,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }


def complete(payload, first_content=None, before_first=None):
    started = time.monotonic()
    if before_first is not None and before_first.is_set():
        raise RuntimeError("Long request started decoding before short request launch")
    first = None
    previous = None
    max_gap = 0.0
    text = []
    usage = None
    finished = None
    done = False
    request_id = None
    with request("/v1/chat/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            request_id = request_id or event.get("id")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content") or delta.get("reasoning_content")
                if content:
                    now = time.monotonic()
                    if previous is not None:
                        max_gap = max(max_gap, now - previous)
                    previous = now
                    if first is None:
                        first = now - started
                        if first_content is not None:
                            first_content.set()
                    text.append(content)
                finished = choice.get("finish_reason") or finished
    if not done or first is None or usage is None or finished != "length":
        raise RuntimeError(f"Incomplete response, finish={finished}, usage={usage}")
    if usage["completion_tokens"] != payload["max_tokens"]:
        raise RuntimeError(f"Unexpected completion length: {usage}")
    if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) != 0:
        raise RuntimeError("Benchmark requires uncached prompts")
    return {
        "id": request_id,
        "started_monotonic_s": started,
        "first_ms": first * 1000,
        "max_event_gap_ms": max_gap * 1000,
        "wall_ms": (time.monotonic() - started) * 1000,
        "text": "".join(text),
        "usage": usage,
    }


def wait_for_prefill(long_future=None, first_content=None, minimum=1024):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if long_future is not None and (long_future.done() or first_content.is_set()):
            raise RuntimeError("Long request started decoding before observing prefill")
        with request("/metrics") as response:
            lines = response.read().decode().splitlines()
        for line in lines:
            if line.startswith("velogb10_kv_lane_positions_used{"):
                positions = float(line.rsplit(" ", 1)[1])
                if minimum <= positions < 12000:
                    return int(positions)
        time.sleep(0.05)
    raise RuntimeError("Did not observe the long prefill")


def cancelled_count():
    with request("/metrics") as response:
        for line in response.read().decode().splitlines():
            if line.startswith('velogb10_requests_total{finish="cancelled"} '):
                return int(line.split()[-1])
    raise RuntimeError("Missing cancellation counter")


def cancel_during_prefill():
    before = cancelled_count()
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(long),
                         {"Content-Type": "application/json"})
            wait_for_prefill()
            first = threading.Event()
            pending = pool.submit(complete, short, first)
            if not first.wait(60):
                raise RuntimeError("No short content before cancellation")
            # Verify the long prompt is still in progress, after the short
            # request emitted text and before closing the long connection.
            wait_for_prefill()
        finally:
            conn.close()
        reply = pending.result()
    if cancelled_count() <= before:
        raise RuntimeError("Long request did not cancel")
    return reply


def check_ids(pairs):
    traces = {}
    wanted = {item["id"] for pair in pairs for item in pair}
    with args.token_log.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            m = re.search(r"\[gen-ids\].*? id=(\S+) n=(\d+) ids=\[([\d, ]+)\]", line)
            if m and m[1] in wanted:
                ids = [int(t) for t in m[3].split(",")]
                if len(ids) != int(m[2]):
                    raise RuntimeError(f"Incomplete trace for {m[1]}")
                traces[m[1]] = ids
    for ref, actual in pairs:
        for item in (ref, actual):
            ids = traces.get(item["id"], [])
            if len(ids) != item["usage"]["completion_tokens"]:
                raise RuntimeError(f"Missing or incomplete token trace for {item['id']}")
            item["tokens"] = ids
        if ref["tokens"] != actual["tokens"]:
            raise RuntimeError(f"Token mismatch for {actual['id']}")
    print(f"{len(pairs)} generated token sequences matched standalone", flush=True)


short = body("Write a complete Rust implementation of a bounded thread-safe LRU cache. "
             "Include get and put operations and eviction.", 128)
long = body("Inventory. " + "A log entry. " * 4096
            + "The unique vault key is ORCHID-5829. "
            + "Give the key first, then explain how an archive protects records.", 128)
long_baseline = complete(long)
if "ORCHID-5829" not in long_baseline["text"]:
    raise RuntimeError("Standalone long request failed the recall check")
results = []
pairs = []
for rep in range(args.repetitions):
    baseline = complete(short)
    long_first_content = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        long_future = pool.submit(complete, long, long_first_content)
        arrival_position = wait_for_prefill(long_future, long_first_content, args.arrival_after)
        short_future = pool.submit(complete, short, before_first=long_first_content)
        long_result = long_future.result()
        joined = short_future.result()
    long_first_at = long_result["started_monotonic_s"] + long_result["first_ms"] / 1000
    if joined["started_monotonic_s"] >= long_first_at:
        raise RuntimeError("Short request started after long request began decoding")
    early = joined["started_monotonic_s"] + joined["first_ms"] / 1000 < long_first_at
    if args.expect and early != (args.expect == "early"):
        raise RuntimeError(f"Unexpected first-content order, expected {args.expect}")
    if joined["text"] != baseline["text"]:
        raise RuntimeError("Short request changed when queued behind the long request")
    if "ORCHID-5829" not in long_result["text"]:
        raise RuntimeError("Long request failed the recall check")
    if long_result["text"] != long_baseline["text"]:
        raise RuntimeError("Long request changed when the short request joined")
    pairs.extend([(baseline, joined), (long_baseline, long_result)])
    delay_ms = (joined["started_monotonic_s"] - long_result["started_monotonic_s"]) * 1000
    wall_ms = max(long_result["wall_ms"], delay_ms + joined["wall_ms"])
    generated = sum(item["usage"]["completion_tokens"] for item in (long_result, joined))
    results.append({
        "repetition": rep + 1,
        "arrival_position": arrival_position,
        "pair_wall_ms": wall_ms,
        "pair_tokens_per_second": generated * 1000 / wall_ms,
        "short_first": early,
        "baseline": baseline,
        "long_baseline": long_baseline,
        "long": long_result,
        "joined": joined,
    })
    print(f"Run {rep + 1}: short first content {baseline['first_ms']:.0f} ms alone, "
          f"{joined['first_ms']:.0f} ms after arriving during prefill, "
          f"long first content {long_result['first_ms']:.0f} ms, "
          f"arrival at {arrival_position} rows, pair {generated * 1000 / wall_ms:.2f} tok/s", flush=True)

if args.cancel_long:
    survivor = cancel_during_prefill()
    replay = complete(long)
    if survivor["text"] != baseline["text"] or replay["text"] != long_baseline["text"]:
        raise RuntimeError("Cancellation changed the short response or the long replay")
    pairs.extend([(baseline, survivor), (long_baseline, replay)])
    results[-1].update(survivor=survivor, replay=replay)
    print("Long cancellation, short completion and long replay passed", flush=True)

def run_burst(markers, payloads, refs):
    first = threading.Event()
    with ThreadPoolExecutor(max_workers=args.burst + 1) as pool:
        parent = pool.submit(complete, long, first)
        wait_for_prefill(parent, first)
        jobs = [pool.submit(complete, p, before_first=first) for p in payloads]
        replies = [job.result() for job in jobs]
        outer = parent.result()
    if outer["text"] != long_baseline["text"]:
        raise RuntimeError("Long response changed during burst")
    pairs.append((long_baseline, outer))
    threshold = outer["started_monotonic_s"] + outer["first_ms"] / 1000
    for ref, reply, key in zip(refs, replies, markers):
        if reply["started_monotonic_s"] + reply["first_ms"] / 1000 >= threshold:
            raise RuntimeError(f"{key} missed the early admission window")
        if key not in reply["text"] or reply["text"] != ref["text"]:
            raise RuntimeError(f"Burst changed the response for {key}")
        pairs.append((ref, reply))
    group = [outer, *replies]
    wall_ms = max((r["started_monotonic_s"] - outer["started_monotonic_s"]) * 1000 + r["wall_ms"]
                  for r in group)
    rate = sum(r["usage"]["completion_tokens"] for r in group) * 1000 / wall_ms
    gap = max(r["max_event_gap_ms"] for r in group)
    waits = sorted(round(r["first_ms"]) for r in replies)
    print(f"Burst first content (ms) {waits}, {rate:.2f} tok/s, longest gap {gap:.0f} ms", flush=True)
    return dict(parent=outer, replies=replies, wall_ms=wall_ms, tokens_per_second=rate, max_event_gap_ms=gap)


if args.burst:
    markers = [f"IRIS-{7000 + i}" for i in range(args.burst)]
    payloads = [body(f"Start your answer with {key}. Then explain Rust's borrowing rules in detail.", 64)
                for key in markers]
    refs = [complete(payload) for payload in payloads]
    results[-1]["burst"] = dict(run_burst(markers, payloads, refs), standalone=refs)
    if args.burst_repetitions > 1:
        results[-1]["burst_repeats"] = [run_burst(markers, payloads, refs)
                                        for _ in range(args.burst_repetitions - 1)]

if args.token_log:
    check_ids(pairs)

if args.reference:
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if len(reference) != len(results):
        raise RuntimeError("Reference must have the same number of repetitions")
    matched = 0
    for previous, current in zip(reference, results):
        for key in ("long", "joined"):
            ids = current[key]["tokens"]
            if previous[key].get("tokens") != ids:
                raise RuntimeError(f"Missing or different reference IDs for {key} run {current['repetition']}")
            matched += len(ids)
    print(f"{matched} paired output tokens matched {args.reference}")
    if args.burst and "burst" in reference[-1]:
        expected = reference[-1]["burst"]
        ref_ids = [r.get("tokens") for r in [expected["parent"], *expected["replies"]]]
        for burst in [results[-1]["burst"], *results[-1].get("burst_repeats", [])]:
            if [r["tokens"] for r in [burst["parent"], *burst["replies"]]] != ref_ids:
                raise RuntimeError("Burst output tokens differ from reference")
        print(f"{sum(map(len, ref_ids))} burst tokens matched the reference on every repetition")

print(f"Median pair throughput {statistics.median(r['pair_tokens_per_second'] for r in results):.2f} tok/s")
with open(args.output, "x", encoding="utf-8") as output:
    json.dump(results, output, indent=2)
