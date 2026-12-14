"""Check that a newly arrived short request joins the next admission decision."""

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=9123)
parser.add_argument("--scheduler", choices=("kelly-stall", "fifo"), default="kelly-stall")
args = parser.parse_args()
url = f"http://127.0.0.1:{args.port}"
with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
    model = json.load(response)["data"][0]["id"]
barrier = threading.Barrier(3, timeout=30)
started = time.monotonic()
firsts = {}


def run(name, prompt, cap, together=False):
    body = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 6701, "max_tokens": cap, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if together:
        barrier.wait()
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text = []
    usage = None
    done = False
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            raw = line[6:].strip()
            if raw == b"[DONE]":
                done = True
                break
            event = json.loads(raw)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    firsts.setdefault(name, time.monotonic() - started)
                    text.append(content)
    if not done or not usage or usage["completion_tokens"] != cap:
        raise RuntimeError(f"Incomplete {name}: {usage}")
    if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise RuntimeError("Queue probe requires uncached prompts")
    return "".join(text)


def wait_for_prefill(second=False):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
            metrics = response.read().decode()
        used = [float(line.rsplit(" ", 1)[1]) for line in metrics.splitlines()
                if line.startswith("velogb10_kv_lane_positions_used{")]
        if second and ("long1" in firsts or "long2" in firsts):
            raise RuntimeError("Missed the second prefill")
        if not second and "blocker" in firsts:
            raise RuntimeError("Missed the initial prefill")
        if ("blocker" in firsts) == second and any(1024 <= n < 12000 for n in used):
            return
        time.sleep(0.05)
    raise RuntimeError("No in-flight prefill")


with ThreadPoolExecutor(max_workers=4) as pool:
    blocker = pool.submit(run, "blocker", "A log entry. " * 4096 + " Key is ORCHID-5800. Explain the key.", 128)
    wait_for_prefill()
    long1 = pool.submit(run, "long1", "A log entry. " * 4096 + " Key is ORCHID-5829. Explain the key.", 128, True)
    long2 = pool.submit(run, "long2", "A log entry. " * 4096 + " Key is ORCHID-5830. Explain the key.", 128, True)
    barrier.wait()
    wait_for_prefill(second=True)
    short = pool.submit(run, "short", "Explain a bounded LRU cache in detail.", 128)
    z, a, b, c = blocker.result(), long1.result(), long2.result(), short.result()
    if "ORCHID-5800" not in z or "ORCHID-5829" not in a or "ORCHID-5830" not in b or not c:
        raise RuntimeError("Recall failed")
    print(firsts, flush=True)
    last_long = max(firsts["long1"], firsts["long2"])
    if args.scheduler == "kelly-stall" and firsts["short"] >= last_long:
        raise RuntimeError("Short request was not admitted before the queued long request")
    if args.scheduler == "fifo" and firsts["short"] <= last_long:
        raise RuntimeError("Short request bypassed the earlier queued long request under FIFO")
