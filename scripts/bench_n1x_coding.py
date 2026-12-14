"""Check single-client Rust source comprehension and multi-turn latency."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request


def chat(messages):
    payload = dict(model=model, temperature=0, seed=42, messages=messages, max_tokens=128,
                   stream=True, stream_options={"include_usage": True},
                   chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    first = usage = rid = finish = None
    done = False
    text = []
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
                    first = first or time.monotonic()
                    text.append(content)
    wall = time.monotonic() - start
    if not done or not first or not usage or finish != "stop":
        raise RuntimeError(f"Incomplete coding answer {rid}, {finish}, {usage}")
    with args.token_log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"\[gen-ids\].*? id=(\S+) n=(\d+) ids=\[([\d, ]+)\]", line)
            if m and m[1] == rid:
                ids = [int(t) for t in m[3].split(",")]
                if len(ids) == int(m[2]) == usage["completion_tokens"]:
                    return dict(text="".join(text), tokens=ids, prompt=usage["prompt_tokens"],
                                cached=usage["prompt_tokens_details"]["cached_tokens"],
                                first_s=first-start, wall_s=wall,
                                messages_sha256=hashlib.sha256(json.dumps(messages).encode()).hexdigest())
    raise RuntimeError(f"Missing or incomplete token trace {rid}")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=9123)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--token-log", type=Path, required=True)
parser.add_argument("--reference", type=Path, help="previous uncached run")
parser.add_argument("--expect-reuse", action="store_true",
                    help="Require a cold first turn and reuse through the prior prompt's penultimate token")
parser.add_argument("--long-source", action="store_true",
                    help="Include surrounding serving modules between the three source files")
parser.add_argument("--source-dir", type=Path, help="fixed copy of src/exl3_serve for cross-revision runs")
args = parser.parse_args()
if args.output.exists():
    parser.error("Choose a new output path")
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
    row = chat(messages)
    try:
        answer = json.loads(row["text"])
        row["correct"] = answer == expected and all(type(n) is int for n in answer)
    except json.JSONDecodeError:
        row["correct"] = False
    if baseline is not None:
        row["matches"] = all(row[k] == baseline[i][k] for k in ("messages_sha256", "tokens", "text", "prompt"))
    results.append(row)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"Turn {i+1} cached {row['cached']}/{row['prompt']}, first {row['first_s']:.3f}s, "
          f"wall {row['wall_s']:.3f}s, answer {row['text']!r}", flush=True)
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
