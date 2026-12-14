"""Check Rust source comprehension, multi-turn latency and optional decode overlap."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import re
import threading
import time
import urllib.request


ACTIVE_TOKENS = 1024


def cancel_prefill(messages):
    """On a dedicated fresh server, disconnect after a prepared chunk is consumed."""
    def wait_for(pattern):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            line = log.readline()
            if not line:
                time.sleep(0.025)
                continue
            match = re.search(pattern, line)
            if match:
                return match
        raise RuntimeError(f"Timed out waiting for {pattern} in {args.token_log}")

    payload = dict(model=model, messages=messages, stream=True, temperature=0,
                   max_tokens=128, chat_template_kwargs={"enable_thinking": False})
    with args.token_log.open(encoding="utf-8", errors="replace") as log:
        log.seek(0, 2)
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                         {"Content-Type": "application/json"})
            wait_for(r"consumed \d+ prepared SSD embedding rows")
        finally:
            conn.close()
        match = wait_for(r"prefill slot=\d+ cancelled at pos (\d+) of (\d+)")
        if not 0 < int(match[1]) < int(match[2]):
            raise RuntimeError("Expected a mid-prefill cancellation")
        print(f"Cancelled after {match[1]} of {match[2]} rows", flush=True)


def chat(messages, ready=None):
    payload = dict(model=model, temperature=0, seed=42, messages=messages, max_tokens=ACTIVE_TOKENS if ready else 128,
                   stream=True, stream_options={"include_usage": True},
                   chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    first = usage = rid = finish = None
    done = False
    text = []
    events = []
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            rid = rid or event.get("id")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                content = choice.get("delta", {}).get("content")
                if content:
                    events.append(time.monotonic())
                    first = first or events[-1]
                    if ready is not None:
                        ready.set()
                    text.append(content)
    wall = time.monotonic() - start
    if not done or not first or not usage or finish != ("length" if ready else "stop"):
        raise RuntimeError(f"Incomplete coding answer {rid}, {finish}, {usage}")
    with args.token_log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"\[gen-ids\].*? id=(\S+) n=(\d+) ids=\[([\d, ]+)\]", line)
            if m and m[1] == rid:
                ids = [int(t) for t in m[3].split(",")]
                if len(ids) == int(m[2]) == usage["completion_tokens"]:
                    # Client rates include queueing before first content. A
                    # single streamed burst has no measurable decode interval.
                    cached = usage["prompt_tokens_details"]["cached_tokens"]
                    fresh = usage["prompt_tokens"] - cached
                    span = events[-1] - first
                    return dict(text="".join(text), tokens=ids, prompt=usage["prompt_tokens"], events=events,
                                cached=cached, effective_prefill_tps=fresh/(first-start),
                                decode_tps=(len(ids)-1)/span if span > 0 and len(ids) > 1 else None,
                                end_to_end_tps=len(ids)/wall,
                                first_s=first-start, wall_s=wall,
                                messages_sha256=hashlib.sha256(json.dumps(messages).encode()).hexdigest())
    raise RuntimeError(f"Missing or incomplete token trace {rid}")


def overlap(messages):
    ready = threading.Event()
    background = [dict(role="user", content="Print every integer from 1 through 1000 in order, "
                       "one integer per line. Do not skip numbers or include commentary.")]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(chat, background, ready)
        if not ready.wait(90):
            raise RuntimeError("Active decode failed to start")
        start = time.monotonic()
        row = chat(messages)
        active = future.result()
    events = active.pop("events")
    end = row["events"][0]
    if len(active["tokens"]) != ACTIVE_TOKENS or active["cached"] or events[-1] <= end:
        raise RuntimeError(f"Expected a cold {ACTIVE_TOKENS}-token decode spanning the joining prefill")
    active["overlap_events"] = sum(start <= t < end for t in events)
    active["max_gap_s"] = max(b-a for a, b in zip(events, events[1:]) if b >= start and a < end)
    print(f"During prefill, {active['overlap_events']} content events, "
          f"longest overlapping gap {active['max_gap_s']:.3f}s", flush=True)
    row["active"] = active
    return row


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=9123)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--token-log", type=Path, required=True)
parser.add_argument("--reference", type=Path, help="previous uncached run")
parser.add_argument("--cancel-first", action="store_true",
                    help="Cancel a different prompt before grading. Requires a fresh dedicated "
                         "server with --n1x-ple-ahead --log-level debug and a reference.")
parser.add_argument("--expect-reuse", action="store_true",
                    help="Require a cold first turn and reuse through the prior prompt's penultimate token")
parser.add_argument("--during-decode", action="store_true",
                    help=f"Start the coding prompt while another client streams {ACTIVE_TOKENS} tokens")
parser.add_argument("--long-source", action="store_true",
                    help="Include surrounding serving modules between the three source files")
parser.add_argument("--source-dir", type=Path, help="fixed copy of src/exl3_serve for cross-revision runs")
args = parser.parse_args()
if args.output.exists():
    parser.error("Choose a new output path")
if args.cancel_first and not args.reference:
    parser.error("--cancel-first requires --reference for the recovery comparison")
url = f"http://127.0.0.1:{args.port}"
with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
    model = json.load(response)["data"][0]["id"]
src = args.source_dir or Path(__file__).resolve().parents[1] / "src" / "exl3_serve"
files = ["scheduler.rs", "prefill_slice.rs", "admission.rs"]
if args.long_source:
    files = ["scheduler.rs", "pool.rs", "prefill.rs", "prefill_slice.rs",
             "mtp_round.rs", "pack.rs", "admission.rs"]
context = "\n".join(f"{name}\n```rust\n{(src/name).read_text(encoding='utf-8')}\n```" for name in files)
questions = [
    ("Evaluate short_slots(chunk, free) in order for (1024, 7), (2048, 3), (4096, 1) and (4096, 0).",
     [1, 2, 1, 0]),
    ("What is the entire grid after balance_opening runs on [4096,8192,12288,15000] with cap 4096?",
     [2048, 4096, 8192, 12288, 15000]),
    ("Evaluate next_width(width, cap, target_ms, elapsed_ms, decoding) for (256,2048,500,100,true), "
     "(128,2048,500,750,true), (512,2048,500,500,true) and (256,2048,500,900,false), in order.",
     [512, 128, 512, 2048]),
]
baseline = json.loads(args.reference.read_text()) if args.reference else None
messages = [dict(role="system", content="Read the provided Rust source. Answer each question with just a JSON array of integers.")]
results = []
for i, (question, expected) in enumerate(questions):
    messages.append(dict(role="user", content=(context + "\n" if i == 0 else "") + question))
    if i == 0 and baseline is not None:
        digest = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        if digest != baseline[0]["messages_sha256"]:
            raise RuntimeError("Initial prompt differs from reference. Use --source-dir with the "
                               "same source snapshot and check --long-source on both runs.")
        if args.cancel_first:
            cancel_prefill([dict(role="user", content="Review these Rust modules for correctness.\n" + context)])
    row = overlap(messages) if args.during_decode and i == 0 else chat(messages)
    row.pop("events")
    try:
        answer = json.loads(row["text"])
        row["correct"] = answer == expected and all(type(n) is int for n in answer)
    except json.JSONDecodeError:
        row["correct"] = False
    if baseline is not None:
        fields = ("messages_sha256", "tokens", "text", "prompt")
        row["matches"] = all(row[k] == baseline[i][k] for k in fields)
        if "active" in row or "active" in baseline[i]:
            row["matches"] &= ("active" in row and "active" in baseline[i]
                               and all(row["active"][k] == baseline[i]["active"][k] for k in fields))
    results.append(row)
    args.output.write_text(json.dumps(results, indent=2))
    decode = "n/a" if row["decode_tps"] is None else f"{row['decode_tps']:.2f} tok/s"
    print(f"Turn {i+1} cached {row['cached']}/{row['prompt']}, first {row['first_s']:.3f}s, "
          f"wall {row['wall_s']:.3f}s, effective prefill {row['effective_prefill_tps']:.1f} tok/s, "
          f"decode {decode}, end-to-end {row['end_to_end_tps']:.2f} tok/s, answer {row['text']!r}", flush=True)
    if args.expect_reuse and i > 0:
        # The prompt-end snapshot leaves one token for the next forward pass.
        minimum = results[i-1]["prompt"] - 1
        if not minimum <= row["cached"] <= row["prompt"]:
            raise RuntimeError(f"Expected at least {minimum} reused tokens, got {row['cached']}")
    elif row["cached"]:
        raise RuntimeError("Expected a cold prompt")
    messages.append(dict(role="assistant", content=row["text"]))
if not all(r["correct"] and r.get("matches", True) for r in results):
    raise RuntimeError("Incorrect answer or reference mismatch")
