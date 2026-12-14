"""Exercise a dedicated local Coding server with greedy concurrent requests."""
import argparse
import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=9123)
parser.add_argument("--prefix", action="store_true", help="require a prompt-end hit on the follow-up")
reference = parser.add_mutually_exclusive_group()
reference.add_argument("--save-reference", type=Path, help="save the uncached follow-up for a prefix run")
reference.add_argument("--reference", type=Path, help="compare the prefix hit with an uncached follow-up")
args = parser.parse_args()
if args.prefix and args.save_reference:
    parser.error("--save-reference requires a server with prefix caching disabled")
if args.reference and not args.prefix:
    parser.error("--reference requires --prefix")
url = f"http://127.0.0.1:{args.port}"


def fetch(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as reply:
        return reply.read()


def metrics():
    return {k: float(v) for k, v in (line.rsplit(" ", 1)
            for line in fetch("/metrics").decode().splitlines() if line.startswith("velogb10_"))}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


model = json.loads(fetch("/v1/models"))["data"][0]["id"]


def body(prompt, cap):
    return dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, seed=6701, max_tokens=cap,
                chat_template_kwargs=dict(enable_thinking=False))


def complete(request):
    result = json.loads(fetch("/v1/chat/completions", request))
    require(result["usage"]["completion_tokens"] == request["max_tokens"], result)
    return result["choices"][0]["message"]["content"], result["usage"]


def wait_for(predicate):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        snapshot = metrics()
        if predicate(snapshot):
            return snapshot
        time.sleep(0.05)
    raise RuntimeError("Expected scheduler transition did not occur")


def used(m):
    return [v for k, v in m.items() if k.startswith("velogb10_kv_lane_positions_used{") and v]


short = body("Write a complete Rust implementation of a bounded thread-safe LRU cache. "
             "Include get and put operations, eviction, and several tests.", 128)
start = metrics()
expected, _ = complete(short)
# A second connection disconnects while its prompt is still being processed.
with ThreadPoolExecutor(1) as pool:
    pending = pool.submit(complete, short)
    wait_for(lambda m: len(used(m)) == 1)
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
    joining = body("Inventory." + " A log entry." * 4096 + " Explain the records.", 32)
    conn.request("POST", "/v1/chat/completions", json.dumps(joining),
                 {"Content-Type": "application/json"})
    try:
        wait_for(lambda m: len(used(m)) == 2 and 0 < max(used(m)) < 16000 and max(used(m)) >= 512)
    finally:
        conn.close()
    actual, _ = pending.result()
    require(actual == expected, "Joining prefill changed active greedy output")
wait_for(lambda m: not used(m))
after = metrics()
drafts = after["velogb10_spec_draft_tokens_total"] - start["velogb10_spec_draft_tokens_total"]
accepted = after["velogb10_spec_accepted_tokens_total"] - start["velogb10_spec_accepted_tokens_total"]
require(0 < accepted < drafts, "Need both accepted and rejected draft tokens")
require(after["velogb10_prefill_interleave_steps_total"] > start["velogb10_prefill_interleave_steps_total"],
        "Joining prefill did not interleave decode")
require(after['velogb10_requests_total{finish="cancelled"}'] >
        start['velogb10_requests_total{finish="cancelled"}'], "Disconnect did not cancel the joining request")
print(f"Cancellation and greedy replay passed, {accepted}/{drafts} speculative tokens accepted", flush=True)
# Force the same slot to cross the lazy KV floor and then return to a short decode.
complete(joining)
replay, _ = complete(short)
require(replay == expected, "Long-to-short reuse changed output")
if args.prefix or args.save_reference:
    follow = dict(short, messages=short["messages"] + [
        dict(role="assistant", content=replay), dict(role="user", content="Expand the tests in detail.")])
    answer, usage = complete(follow)
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    record = {"request": follow, "answer": answer, "prompt_tokens": usage["prompt_tokens"]}
    if args.save_reference:
        require(cached == 0, "Reference must be uncached")
        with args.save_reference.open("x", encoding="utf-8") as out:
            json.dump(record, out)
    else:
        require(cached > 0, "No prefix reuse")
        if args.reference:
            require(json.loads(args.reference.read_text(encoding="utf-8")) == record,
                    "Cached follow-up prompt or greedy output differs from uncached reference")
            print("Cached follow-up matched the uncached reference")
    print(usage)
print("Long-to-short replay passed")
