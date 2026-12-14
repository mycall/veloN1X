"""Cold, fixed-length N1X workloads based on n1x-ai's SpeedMatrix protocol.

Effective prefill includes queueing and the first output. Decode measures
the remaining 511 tokens between first and last streamed content.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import time
import urllib.request


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=900)


def prepare(rows, identity):
    rng = random.Random(identity)
    verbs = ("validates input", "reads indexed records", "schedules work", "stores responses",
             "checks dependencies", "rebuilds indexes", "routes requests", "tracks latency", "restores state")
    notes = "".join(f"Record {i}: The service {rng.choice(verbs)} for partition {rng.randrange(10000)} "
                    f"with revision {rng.randrange(10000)}.\n" for i in range(rows // 10 + 100))
    lo, hi, best, count = 0, len(notes), None, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        prompt = (f"Reference stream {identity}.\n" + notes[:mid]
                  + "\nContinue with a detailed technical explanation of request handling and data storage.\n")
        body = dict(model=model, reasoning_effort="xhigh", chat_template_kwargs={"enable_thinking": True},
                    messages=[dict(role="system", content="Read the reference notes. Continue writing detailed reference notes when asked."),
                              dict(role="user", content=prompt)])
        with request("/v1/tokenize", body) as r:
            n = json.load(r)["count"]
        if n <= rows:
            best, count, lo = body, n, mid + 1
        else:
            hi = mid - 1
    if best is None or rows - count > 4:
        raise RuntimeError(f"Could not calibrate {identity}, got {count}")
    best.update(temperature=0, seed=42, max_tokens=512, stream=True, stream_options={"include_usage": True})
    if args.sampled:
        best.update(temperature=0.7, top_p=0.95, top_k=20, presence_penalty=0.1)
    return best, count


def stream(item):
    payload, count = item
    start = time.monotonic()
    first = last = usage = finish = rid = None
    digest = hashlib.sha256()
    gap = 0
    done = False
    with request("/v1/chat/completions", payload) as response:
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
            for c in event.get("choices", []):
                finish = c.get("finish_reason") or finish
                delta = c.get("delta", {})
                text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if text:
                    now = time.monotonic()
                    first = first or now
                    gap = max(gap, now - (last or now))
                    last = now
                    digest.update(text.encode())
    end = time.monotonic()
    if not done or not usage or not first or last <= first or finish != "length" or (
            usage["completion_tokens"] != 512 or usage["prompt_tokens"] != count
            or usage["prompt_tokens_details"]["cached_tokens"] != 0):
        raise RuntimeError(f"Invalid fixed-length stream {rid}, {finish}, {usage}")
    return dict(id=rid, prompt_tokens=count, first_s=first-start, max_gap_s=gap, wall_s=end-start,
                effective_prefill_tps=count/(first-start), decode_tps=511/(last-first),
                text_sha256=digest.hexdigest(),
                prompt_sha256=hashlib.sha256(json.dumps(payload["messages"]).encode()).hexdigest())


def token_hashes(log, clients):
    wanted = {c["id"]: c for c in clients}
    if None in wanted or len(wanted) != len(clients):
        raise RuntimeError("Expected one unique request ID per stream")
    with log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"\[gen-ids\].*? id=(\S+) n=512 ids=\[([\d, ]+)\]", line)
            if m and m[1] in wanted:
                tokens = [int(t) for t in m[2].split(",")]
                if len(tokens) != 512:
                    raise RuntimeError("Truncated generated ID trace")
                wanted.pop(m[1])["ids_sha256"] = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    if wanted:
        raise RuntimeError(f"Missing traces for {list(wanted)}")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=9123)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--token-log", type=Path, required=True)
parser.add_argument("--reference", type=Path)
parser.add_argument("--sampled", action="store_true",
                    help="Exercise seeded speculative sampling and penalty rows instead of greedy decoding")
parser.add_argument("--repetitions", type=int, default=1)
parser.add_argument("--cells", nargs="+", default=["1x4096", "1x16384", "1x32768", "8x4096"])
args = parser.parse_args()
if args.repetitions < 1 or args.output.exists():
    parser.error("Use a new output file and a positive repetition count")
url = f"http://127.0.0.1:{args.port}"
with request("/v1/models") as response:
    model = json.load(response)["data"][0]["id"]
ref = json.loads(args.reference.read_text()) if args.reference else {}
results = {}
for rep in range(1, args.repetitions + 1):
    for cell in args.cells:
        width, rows = map(int, cell.split("x"))
        name = f"r{rep}-c{width}-n{rows}"
        if name in results or not 1 <= width <= 8 or not 512 <= rows <= 262144:
            parser.error(f"Invalid or duplicate workload {cell}")
        # Use the November 8 run ID to reproduce the deterministic record corpus.
        jobs = [prepare(rows, f"0492147bca48454691d15d0eb567070a-{name}-{i}") for i in range(width)]
        with ThreadPoolExecutor(max_workers=width) as pool:
            start = time.monotonic()
            clients = list(pool.map(stream, jobs))
            wall = time.monotonic() - start
        token_hashes(args.token_log, clients)
        rate = 512 * width / wall
        results[name] = dict(clients=clients, wall_s=wall, aggregate_tps=rate, sampled=args.sampled)
        if args.reference:
            if ref[name].get("sampled", False) != args.sampled:
                raise RuntimeError(f"Reference sampling mode mismatch for {name}")
            baseline = ref[name]["clients"]
            if len(baseline) != width:
                raise RuntimeError(f"Reference width mismatch for {name}")
            mismatch = [i for i, (a, b) in enumerate(zip(baseline, clients))
                        if any(a[k] != b[k] for k in ("prompt_sha256", "text_sha256", "ids_sha256"))]
            results[name]["mismatches"] = mismatch
        args.output.write_text(json.dumps(results, indent=2))
        print(f"{name} aggregate end-to-end {rate:.2f} tok/s, last first content {max(c['first_s'] for c in clients):.3f}s, "
              f"per-client effective prefill {[round(c['effective_prefill_tps'], 1) for c in clients]} tok/s, "
              f"decode {[round(c['decode_tps'], 2) for c in clients]} tok/s", flush=True)
        if args.reference and mismatch:
            raise RuntimeError(f"{name} prompt or generated token mismatch on lanes {mismatch}")
