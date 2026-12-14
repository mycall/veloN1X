# Qwen3.8 context limits on native Windows ARM64

## Serving context by client count

The maximum-context trials qualify **C1 for latency-tolerant use**. At 262,144 tokens, one client decoded at 34.32 tok/s with the 96 GB carveout and 28.95 tok/s with 8 GB. The first output took 179 and 170 seconds respectively. That prefill delay matters for interactive use.

| Simultaneous clients | Usable long-context limit | Evidence at the tested maximum (96 GB / 8 GB) |
|---|---|---|
| C1 | 262,144 tokens, when a roughly three-minute wait for first output is acceptable | 34.32 / 28.95 streamed tok/s |
| C2 | Unestablished at either carveout | 1.48 / 1.63 aggregate streamed tok/s |
| C4 | Unestablished at either carveout | 1.98 / 2.29 aggregate streamed tok/s |
| C8 | Unestablished at either carveout | 3.65 / 4.07 aggregate streamed tok/s across eight clients. Median client decode was 0.96 / 1.02 tok/s. |

The C2, C4 and C8 maxima are excluded from usable serving limits. Subsequent long prefills stalled streams that had already started decoding. Aggregate streamed decode counts all generated tokens after the group's first output and divides by elapsed time through the last stream's completion. This includes the stalls that users experienced. [96 GB stream timings](N1X_CONTEXT_RUNS.csv) · [8 GB stream timings](N1X_8GB_CONTEXT_RUNS.csv)

There is performance evidence for shorter concurrent requests. With DotH on AC, four simultaneous 2,048-token prompts generating 128 tokens each finished in a median 11.735 seconds at 96 GB and 12.848 seconds at 8 GB. That benchmark used three server lanes and included queueing. Establishing a usable **maximum** requires measuring intermediate prompt lengths with the intended lane count, time to first output and per-client decode during overlapping prefills. [Fixed-work measurements](N1X_8GB_AC_WALL.csv)

### Fixed-work C1/C2/C4 scaling

On the 8 GB carveout, the four-lane native server used a 65,536-token configured window and disabled prefix caching. Each width processed the same four prompts per round, each with a distinct key and 128 generated tokens. C1 used four waves, C2 used two, and C4 used one. The entries below are medians of three rounds on AC. Each rate pools the tokens and measured wave durations within a round. Setup and warm-ups are excluded. Each group of three numbers is ordered C1 / C2 / C4.

| Input tokens per client | Aggregate streamed decode, precapture off (tok/s) | Aggregate streamed decode, precapture on (tok/s) | End-to-end output, precapture on (tok/s) | Slowest C4 client with precapture on (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 46.8 / 40.4 / 57.5 | 46.6 / 58.7 / 58.8 | 40.0 / 53.2 / 55.8 | 15.6 |
| 2,048 | 43.5 / 34.3 / 42.6 | 42.1 / 43.8 / 43.1 | 28.7 / 35.6 / 38.6 | 10.9 |
| 16,384 | 43.1 / 15.5 / 12.6 | 44.4 / 17.0 / 12.8 | 9.4 / 10.0 / 10.1 | 3.3 |

The capacity profile's `--graph-precapture off` disables packed speculative verification. With precapture on, the engine captured 328 decode graphs at boot, reported 935 MB of additional device memory and executed packed rounds. At 512 input tokens, most of the aggregate decode gain came from C1 to C2. At 16,384 tokens, the median last client in a C4 wave waited 43.5 seconds for its first output. All 216 measured responses recalled their own key and matched the corresponding control text. The control ran first, with the additional C1/C2 prompts collected in a second pass on that server. These measurements establish operating points for this workload. [Wave timings and correctness checks](N1X_QWEN38_SCALING.csv)

### Four-lane DotH and DFlash2 on the 96 GB N1X

On native Windows ARM64, an external Flash-Next DFlash2 draft initially crashed the four-lane server during the second wave of four reasoning requests. After other lanes finished, a solo speculative round tried to refresh an eight-row draft buffer with nine committed rows. Commit `f4cae791` limits solo MTP and copy proposals to the active DFlash2 block width minus the target token. Packed rounds retain their normal depth. When several lanes are active the scheduler uses the pack's MTP path. An eligible lone lane can use the external DFlash2 draft. [Scheduler](../src/exl3_serve/mtp_round.rs)

After boost was enabled, each configuration started in a fresh process with `-Model DotH -Profile Concurrent -DumpTokens`. The external-draft run added `-DFlash2`. Each server passed two repetitions of the eight-question thinking test, four requests at a time. All 998 generated token IDs per repetition matched the archived DotH reference. Four simultaneous requests were observed on both servers. DotH MTP served 157 packed rounds across its two repetitions. With DFlash2 enabled, the scheduler served 163 packed rounds and 40 lone-lane DFlash2 rounds with 132 accepted draft tokens. Both servers answered a subsequent lone request and passed the health check after the streaming workload. [Concurrent answer check](../scripts/test_n1x_expert_quality.ps1)

Each fresh server then served one four-client streaming group with 2,048 input tokens and 128 generated tokens per client. All four clients recalled their own key on each run. The table uses the same streaming calculations as the archived C4 capacity trial. Aggregate decode spans the first output token through the last client's completion.

| C4 configuration | Configured window per lane | Input per client | Aggregate prefill tok/s | Aggregate streamed decode tok/s | Group wall seconds |
|---|---:|---:|---:|---:|---:|
| DotH MTP | 65,536 | 2,048 | 1,135.51 | 31.68 | 17.56 |
| DotH with DFlash2 | 65,536 | 2,048 | 1,207.53 | 32.41 | 17.24 |
| Archived DotH MTP capacity trial | 131,072 | 130,912 | 1,569.62 | 1.98 | 337.71 |

The short trials establish four-lane operation for these requests. The archived trial used much longer prompts and lazy graph capture. Its 131,072-token C4 setting remains outside the usable matrix. A single timed group per draft mode gives insufficient evidence to rank them by speed. [Archived timings](N1X_CONTEXT_RUNS.csv) · [Streaming workload](../scripts/bench_n1x.ps1)

## Concurrent prefill scheduling at 96 GB

With two streams already generating and a third request joining, the Qwen3.8 Concurrent preset's 1,024-token chunks gave the shortest wait for first content and the shortest group wall time. A 512-token chunk reduced the ongoing streams' p95 pause by 32% at a group wall cost of 5%. The 256-token policy reduced pauses further and more than doubled the joiner's wait.

| Prefill tokens per competing chunk | Ongoing stream p95 gap (ms) | Worst gap observed (ms) | Joiner first content (s) | All three finished (s) |
|---:|---:|---:|---:|---:|
| 1,024 | 750 | 1,083 | 3.714 | 11.617 |
| 512 | 511 | 764 | 4.967 | 12.237 |
| 256 | 398 | 585 | 7.812 | 14.081 |

Each arm used one warm-up and three timed repetitions on a fresh DotH + DFlash2 server at four lanes × 65,536 tokens. Runs used boost, the 96 GB carveout, two interleaved decode steps, `--spec-lanes-max 0`, graph precapture on and prefix caching off. Two clients requested 256 generated tokens each. After both had emitted text, a third sent a 4,133-token passphrase request. Every stream matched its baseline generated token IDs, including termination, across all 12 groups. All 12 exercised nested packed decode. The timed arms ran in blocks in the order 1,024, 256, 512 on engine `f4cae791` with kernel build `ed80af55ddc8d46f`.

The p95 column takes consecutive nonempty content events whose gap overlaps the joiner's wait, calculates the nearest-rank p95 for each ongoing stream, and reports the median of the worse stream in each group. The worst-gap column is the maximum over all timed streams. The time columns are medians. Speculation can deliver several tokens in a content event. These results describe three active clients in a four-lane server. [Streaming fixture](../scripts/test_n1x_prefill_pair.ps1)

For the midpoint use `.\scripts\run_n1x.ps1 -EngineArgs @('--chunked-prefill','cap512')`. The policy caps an interleaved chunk at 512 when the scheduler sees a decoding lane and uses the configured chunk on solo prefill. `auto` is the throughput-oriented default. `sarathi` provides the 256-token setting for this workload. The midpoint timing above used a fixed 512-token base on the original executable. Both incumbent prompts fit in one chunk at every setting.

Two follow-up groups on the rebuilt ARM64 cubin release exercised `cap512` through the launcher with a 1,024-token base. Both matched all baseline token IDs and ran 16 nested packed decode steps, double the 1,024-token control's eight interleaved steps. In the warm group the worse stream's p95 gap was 487 ms, the joiner received first content in 4.832 s, and all three finished in 11.757 s.

## Long-context decode on DotH + DFlash2

With a single client, DFlash2 verified **eight rows** per target top-k launch throughout the captured windows. Sparse attention spent most of its time gathering the selected KV rows. At 65,536 input tokens, top-k accounted for 0.32% of summed GPU kernel time. The pooled scorer's cost increased more with context length.

| Uncached input tokens | Launches per stage | Pooled scoring (µs) | Top-k (µs) | KV gather (µs) | Combine (µs) |
|---:|---:|---:|---:|---:|---:|
| 8,200 | 155 | 10.4 | 10.6 | 198.4 | 11.0 |
| 32,768 | 144 | 24.1 | 13.3 | 206.3 | 7.8 |
| 65,536 | 144 | 41.6 | 19.5 | 195.1 | 7.8 |

Values are mean device microseconds per kernel launch from Nsight Systems 2026.5.2, CUDA graph node tracing, one window per context. Each request generated 384 tokens at temperature zero on a one-lane DotH + DFlash2 server with Q8 KV, a 67,584-token window, a 1,024-token prefill chunk and lazy graph capture. The prompt ended with the same Rust LRU-cache task after repeated single-token padding. Collection started after the third visible content event and stopped at the 64th. GPU kernel durations under profiling do not measure user-visible decode throughput. Plain single-row decode and simultaneous long requests have different launch shapes.

The stage names in launch order were `qsa_score_pooled_mr`, `xq_qsa_topk_asc3`, `xq_attn_sel_hg3` and `xq_attn_sel_combine`. At 32K the gather used 3.54% of summed kernel time. DFlash2's own `gqa_attn_band_ring_b` used 10.14%, and the target's FP4 expert gate/up and down kernels together used 30.72%. [Target attention dispatch](../src/exl3_forward/attn.rs) · [Drafter attention dispatch](../src/dflash2/round/draft.rs)

A second 32,768-token trace forced `--exl3-sel-gather hg1`, which assigns one head to each warp. It averaged 266.8 µs over 153 eight-row gathers. The default assigns three heads per warp for this shape and averaged 206.3 µs over 144 gathers. The runs had different warm-up histories and other kernels also varied in duration. This comparison supports keeping the current dispatch for eight-row verification.

### Coding cache footprint and follow-up reuse

The Coding launcher on the N1X feature branch sets eight lanes, a 262,144-token per-request ceiling and an 8 GB decimal lazy KV pool. On the 96 GB carveout with DotH and DFlash2, CUDA reserved 38.44 GB of virtual addresses for those lanes. It allocated 8.00 GB of physical pages and mapped 2.37 GB at boot. A four-lane comparison at the same ceiling mapped 1.17 GB at boot. The remaining physical pages can back whichever lanes grow without requiring contiguous free blocks. Budget for the sum of live rows, including the per-lane floor and page rounding. Eight simultaneous full windows exceed this pool.

The launcher reserves 15% of the pool for decode growth when admitting another prompt that needs pages. Under pressure the scheduler reclaims idle lanes first and queues a new prompt if active requests still need the margin. A lone request can use the reserve. Reclaiming idle KV preserves active context and output. A client returning to an evicted lane supplies its conversation again. Conversation summarization remains a client operation. If all active lanes continue growing until the physical pool is exhausted, the existing per-lane `length` finish still applies.

Each request addresses KV rows through its own lane. CUDA maps free 2 MiB physical pages into those virtual ranges. Reclamation synchronizes GPU work and returns only whole pages inside the released range. A page crossing a lane or plane boundary stays mapped, and the lane floor stays resident. These are the sources of rounding overhead when many short chats share the pool. [Page mapping](../src/kv_vmm.rs) · [Lane geometry and reclamation](../src/exl3_forward/slot_state.rs)

With this eight-lane configuration, simultaneous 712-token coding prompts capped at 96 generated tokens delivered 45.0, 48.4 and 70.5 aggregate output tok/s for two, four and eight clients. Rates include prefill and queueing, measured from submitting the wave to receiving every response. At eight clients individual reported decode rates ranged from 9.6 to 17.0 tok/s. One wave per concurrency measured short interactive turns. In a separate wave, all eight requests returned their own unique marker across prompts of 298 to 20,052 tokens.

An overlapping pressure run on the default launcher submitted prompts of 97, 92,033 and 249,033 tokens. Each returned its requested identifier. They finished in roughly 1, 74 and 286 seconds from arrival. The scheduler recorded one KV wait and zero KV-exhaustion finishes. The highest sampled mapping was 6.76 GB. After four more independent requests, all four markers were correct and mapped memory returned to the 2.37 GB boot level. This wave exercised queueing and ordinary lane reuse. Long uncached prompts can still keep agents waiting for minutes.

With the physical pool deliberately reduced to 3 GB and the same 15% reserve, overlapping 30,033-, 40- and 16,026-token prompts triggered one KV wait and one idle-lane eviction. Both coding requests reached their requested output budgets (128 and 384), the third returned its exact marker, and the pool recorded zero exhaustion finishes. Four subsequent prompts each returned their own marker. The 3 GB pool was used only to exercise pressure handling.

At four lanes × 65,536 positions with Q8 KV, the server reported 3,422,604,288 bytes of target KV, 1,006,645,248 bytes of indexer keys, and 369,104,128 bytes for the DotH head and its index. These three allocation counters total **4.47 GiB**. DFlash2 has separate sliding-window buffers. The local PLE n-gram weights and scales occupy 26.82 GiB on SSD. Windows manages their file-cache residency.

The Coding preset leaves prefix reuse off. To enable bounded prompt-end reuse, run `.\scripts\run_qwen38fn.ps1 -EngineArgs @('--prefix-cache','on')`. This keeps the per-lane prompt-end snapshots and sets both the shared prefix pool and intermediate checkpoint budgets to zero.

On a 2,557-token Rust follow-up, a fresh server reused 2,526 tokens from the prior turn. Total request time for 15 generated tokens was 742 ms, versus 2,638 ms cold. All generated IDs matched. The first generated token's log probability changed from −0.083995 to −0.086370. An exact repeat reused 2,556 tokens and matched all reported log probabilities. These single observations explain the opt-in default for users who require identical model scores.

### Interactive coding profile

Use `.\scripts\run_n1x.ps1 -Profile Interactive` for a primary coding session with occasional concurrent clients. The original Coding profile remains the default. Interactive uses prompt-end snapshots, 4,096-row solo prefill, a 2,048-row cap when other lanes decode, two interleaved steps, and a DFlash2 verification limit of three. The draft still produces seven proposals. Capping verification reduces work on proposals that would have been rejected. A run with four verified proposals was slightly faster at 4K and slower at both 16K and 32K. The limit only applies when DFlash2 is selected.

When several long requests are ready, the scheduler gives active clients a decode turn before starting the next large prefill. This matters even when one entire prompt fits into a single batch. Prefix caching keeps the separate short-prompt admission path off, so a short arrival during a lone long prefill can still wait for that prefill to finish. Use the [early admission configuration](#optional-admission-between-chunks) for that workload.

On 2026-12-13 a three-turn code-reading test used 18,798 to 19,008 input tokens from `scheduler.rs`, `prefill_slice.rs` and `admission.rs` at revision `a8526fb`. It asks for the outputs of three Rust functions with concrete arguments. The uncached control took 18.52, 13.06 and 13.31 seconds to first content. Interactive took 17.78, 0.33 and 0.41 seconds, reusing 18,797 and 18,865 prompt tokens on the follow-ups. All answers were correct and all generated token IDs matched. The measured times include a cold first request. Editing early messages, switching models or evicting a lane's snapshot can prevent reuse.

The fixed-length benchmark adapts the record generator and run ID from the November 8 `n1x-ai` speed matrix. It calibrates with this server's tokenizer, uses greedy chat requests with thinking enabled at xhigh effort and requires exactly 512 generated tokens per stream with zero cached input tokens. The historical run used pre-rendered completions and a different runtime. Its rates do not directly rank these engines. The fixed-length test measures speed and checks for output drift. The Rust questions and the eight thinking-mode answer checks measure correctness separately.

| Workload | Control output tok/s | Interactive output tok/s | Interactive time to first content | Interactive decode tok/s |
|---|---:|---:|---:|---:|
| One client, 4K | 26.48 | 28.49 | 2.78 s | 33.64 |
| One client, 16K | 18.95 | 21.45 | 9.31 s | 35.10 |
| One client, 32K | 13.83 | 15.75 | 18.45 s | 36.37 |
| Eight clients, 4K each | 61.62 | 62.38 | 21.63 s (last client) | 9.89 (mean per client) |

These are individual runs on the 96 GB N1X with DotH, DFlash2, eight lanes and Q8 KV. The control used the earlier 2,048-row configuration with early admission, a 65,536-token ceiling and a 6 GB lazy KV pool. Interactive used a 262,144-token ceiling and an 8 GB pool. The profile comparison changes multiple settings. The eight-client control and Interactive generated the same 4,096 output tokens. With a fixed 4,096-row chunk and no active-lane cap the eight clients reached 65.22 tok/s, but the longest gap was 16.00 s. The active-lane cap and decode turn reduced it to 2.00 s. Interactive source build `95e2a6f006405aa4` passed all eight thinking-mode cases with identical token traces.

Start a dedicated server with `-DumpTokens` and redirect its output to the specified log. Keep the same Rust source files between runs, using `--source-dir` for a saved copy of the three files when comparing revisions. Each command requires a new output file. The following commands use PowerShell 7.

```powershell
# Control in a separate terminal
./scripts/run_n1x.ps1 -Profile Coding -DumpTokens -EngineArgs @('--prefill-chunk','2048','--prefill-short-max','128','--max-seq-len','65536','--kv-pool-gb','6') *> target/control.log

python scripts/bench_n1x_coding.py --port 9000 --token-log target/control.log --output target/code-base.json
python scripts/bench_n1x_fixed.py --port 9000 --token-log target/control.log --output target/fixed-base.json

# Restart in the server terminal
./scripts/run_n1x.ps1 -Profile Interactive -DumpTokens *> target/interactive.log

python scripts/bench_n1x_coding.py --port 9000 --token-log target/interactive.log --output target/code-new.json --reference target/code-base.json --expect-reuse
python scripts/bench_n1x_fixed.py --port 9000 --token-log target/interactive.log --output target/fixed-new.json --reference target/fixed-base.json
```

### Seeded speculative verification

To use DFlash2 with target samples indexed by output position, run

```powershell
./scripts/run_n1x.ps1 -Profile Interactive -EngineArgs @('--spec-sampling','replay')
```

Replay accepts a draft only when it equals the target's sample. At the first rejection the target emits its own token, and the next round starts at the next output position. This keeps unused verification rows from shifting subsequent draws. The existing `match` mode advances past the entire reserved width. The default `ratio` mode uses proposal probabilities and residual sampling, so a given seed can select a different valid sequence. Greedy decoding requires no change.

Using `bench_n1x_fixed.py --sampled --cells 1x4096 1x16384 1x32768` on fresh Interactive servers, compare replay against `-Model DotH -DisableMtp` with the same prompts and seed. With a three-token DFlash2 verification limit, all 1,536 generated IDs and streamed text matched plain decode. The run included 569 DFlash2 rounds and 54 copy rounds. All eight thinking-mode answer checks passed against the greedy reference.

| Single-client prompt | Plain decode tok/s | Replay decode tok/s | Plain including prefill tok/s | Replay including prefill tok/s |
|---|---:|---:|---:|---:|
| 4K | 25.44 | 31.38 | 22.44 | 26.76 |
| 16K | 26.54 | 37.07 | 18.38 | 22.43 |
| 32K | 26.03 | 32.48 | 13.89 | 15.10 |

With `--df2-k 2`, the same 1,536 IDs matched across 612 DFlash2 rounds and 62 copy rounds. The three rates including prefill were 26.66, 22.54 and 15.00 tok/s. Width three remains the Interactive setting.

For eight simultaneous 4K requests with a presence penalty, all 4,096 sampled IDs matched. Plain decode reached 60.37 aggregate output tok/s and replay reached 57.61. The longest streaming gaps were 1.29 and 1.60 seconds respectively. The replay wave used only one DFlash2 round, since that draft model follows a single active lane. The eight-client result includes prefill and queueing.

These single runs measure the same sampled output. They do not establish general accuracy or guarantee identical logits for every batch shape. The replay comparison used a single N1X. The older ratio path produced different token sequences in two runs of the same binary at all three lengths even with `--a-ctrl off --copy-span off`. Differences between seeded ratio runs alone cannot isolate a kernel regression.

For a second comparison, add `--sampled --cells 1x4096 1x16384 1x32768` to both fixed benchmark commands and use separate output and reference filenames. Run each binary on a fresh server after the same coding warm-up. This mode requests seed 42, temperature 0.7, top-p 0.95, top-k 20 and a presence penalty of 0.1. Keep the speculative sampling policy identical across runs. Token hashes measure reproducibility. A changed stochastic sample needs separate evaluation for correctness.

In a December 13 test, skipping the initial sampler and penalty staging before DFlash2 verification preserved the 4K trace but changed the 16K trace at output token 292 on two runs. The two modified runs reached 19.51 and 19.63 output tok/s versus 20.78 on the isolated original run. Both original 16K traces agreed. The experiment stopped at the mismatch and the original staging remains in use. The cause of the divergence is unresolved.

### Batched draft-head updates

When several requests share a plain decode step, the engine keeps the MTP head current so that a lane can resume speculation later. The Windows ARM64 FP4L path passes up to 16 rows of metadata directly to `xq_gather_prime_n1x`. The same kernel gathers the saved hidden states and writes token IDs, positions, slot/position pairs and slot IDs. This removes five separate host-to-device copies per eligible step. Single-lane decode is unchanged.

The release PTX driver test compares the gather against the original GPU kernel and compares every metadata field against the host reference. It checks widths 2 through 16 with reordered slots, shared and separate tap windows, padding and output guards. With the server stopped, set `$ptx` to the release PTX directory and run

```powershell
./tests/n1x/driver_checks.cmd $ptx target/n1x-checks
./target/n1x-checks/dense_keys.exe "$ptx/exl3_bench.ptx" "$ptx/gpu_batch.ptx" --bench-prime
```

On release PTX `cdf85e783d406290`, the median of three eight-lane measurements was 106.7 µs for the gather with five pageable host uploads and 15.1 µs for the fused launch. Each measurement used 31 timed pairs of 64 launches after warm-up, alternating order. CUDA events included submission gaps. This isolates the gather and staging work, which takes a small fraction of each decode step.

In an eight-client 4K sampled replay run, 501 batched updates covered 3,919 lane updates. The first five-lane comparison matched all 5,440 bytes of draft-head cache. All 4,096 output IDs matched plain decoding and all eight thinking-mode answers and traces passed. Aggregate throughput including prefill was 57.98 tok/s versus 57.61 before the change. These single runs cannot resolve such a small difference reliably.

For a burst of penalized sampled requests, adding `--spec-lanes-max 1 --prefill-interleave 1` to replay reduced serial rounds from 47 to 3. The last stream started in 20.90 seconds versus 23.11, and the longest gap was 1.41 seconds versus 1.50. All IDs matched at 59.31 aggregate tok/s. Plain decoding reached 60.37 on the same workload. This experiment changes both scheduling options. The Interactive defaults still allow speculative rounds at intermediate concurrency.

### Native Q8 sparse prefill attention

The Windows ARM64 Q8 prefill path uses `xq_attn_sel_pq8_n1x` for eligible 256-dimensional heads with 12 query heads per KV head. It specializes the existing fused gather for Q8, stages ten selected positions per tile, uses the warp reduction result directly and writes aligned vectors. Each block unpacks keys and values, computes attention scores and updates online softmax and value accumulators. The indexer selects positions upstream. A separate reduction combines the four partial results per head. Other platforms and Q4K retain the generic gather. This change applies to prompt processing. The decode kernels are unchanged.

CUDA event measurements on N1X using release PTX `a6d0bdbc1eb43f59`, 512 query rows, 24 query heads, two KV heads and 2,048 to 2,051 selected positions per row gave the following median times.

| KV positions | Generic gather | N1X gather | Time saved |
|---:|---:|---:|---:|
| 8,192 | 5.818 ms | 5.687 ms | 2.3% |
| 32,768 | 5.817 ms | 5.629 ms | 3.2% |
| 65,536 | 5.868 ms | 5.679 ms | 3.2% |

Each entry is the median of five process medians. Each process alternated the two kernels for 16 pairs of four launches each, discarding the first pair. All 12,681,216 FP32 partial values per shape matched bit for bit. Smaller two- and four-split cases also cover empty selections, masked IDs, tile boundaries and two cache slots. To reproduce, set `$ptx` to the release PTX directory and run the following commands with the server stopped.

```powershell
./tests/n1x/driver_checks.cmd $ptx target/n1x-qsa-checks
1..5 | ForEach-Object {
    ./target/n1x-qsa-checks/dense_keys.exe "$ptx/exl3_bench.ptx" "$ptx/gpu_batch.ptx" --bench-q8
    if ($LASTEXITCODE) { throw 'Q8 check failed' }
}
```

With Interactive and the new kernel, the same 4K, 16K and 32K requests measured 29.68, 22.01 and 15.96 output tok/s including prefill. Time to first content was 2.68, 9.12 and 18.25 seconds. Eight simultaneous 4K clients reached 63.51 aggregate tok/s with a longest observed streaming gap of 1.49 seconds. The server logged thermal pacing at 85 °C during the 32K and eight-client tests. Clocks and decode speeds varied between runs, so only the paired device timings isolate the kernel change.

With the same release and `--df2-k 2`, the single-client rates were 28.25, 22.01 and 15.82 tok/s with identical generated IDs. The three-token limit performed better at 4K and was close at both longer lengths, so Interactive keeps three. These are single observations per workload.

All 5,632 fixed-length generated IDs matched the control. The three Rust answers and eight thinking-mode answers were correct with identical generated IDs. The Rust follow-ups reused 18,797 and 18,865 input tokens and streamed their first content in 0.33 and 0.40 seconds. These checks cover the measured greedy prompts. They do not establish accuracy across arbitrary prompts or sampling settings.

### Native decode kernel changes

For one-row Flash-Next plain decode on Windows ARM64 with MTP explicitly disabled, the single-GPU top-ten path with fused gate/up uses `xf_nv4_down_single`. It compiles the existing down projection with a fixed 640-element input and 2,560-element output. It keeps the same FP16 conversions, FP32 accumulation order and expert indices. Speculative serving, including one-row control steps, still uses the existing kernels.

On the N1X, release PTX `03f4bca0fd373576` matched all 819,200 FP16 outputs across 32 groups of ten experts. In five paired CUDA-event runs, the median of the five per-run medians fell from 37.07 to 36.30 µs per launch. This measures the one-row down projection only. DFlash2 spends much of its time verifying several rows together, so this result cannot predict a session-wide speedup. An alternative that swapped tensor operands gave less than 1% improvement for four-row gate/up and no consistent four-row down improvement. The production kernels retain their operand order.

Use `./scripts/run_qwen38fn.ps1 -Mode Probe -Model DotH` for the model-weight comparison and guard checks. For a separate CUDA benchmark, compile `tests/n1x/down_tiles.cu` with `nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler /Zc:preprocessor` in the ARM64 Visual Studio developer shell and run the executable with `--single`. It alternates which kernel goes first and reports 41 timed pairs after warm-up. Offline code generation and driver-compiled PTX can give different timings.

With `-Profile Interactive -Model DotH -DisableMtp` and the seeded workload on a fresh server, the comparison at 4K, 16K and 32K gave 25.34/26.32/25.86 decode tok/s on the original kernel and 25.44/26.54/26.03 on the final plain-only build. All 1,536 generated IDs matched. These small differences come from one run per binary. For general coding, DFlash2 remains faster.

An experimental build that also changed one-row control steps matched all 5,632 greedy tokens and all 11 answer checks, but seeded speculative output first differed at token 379 of the 16K request. With `--a-ctrl fixed128 --copy-span off`, the seeded 4K and 16K traces matched and the 32K trace first differed at token 150. Only the modified 32K run logged thermal pacing. The cause remains uncertain, so the specialization is restricted to plain decode.

On the 6,144-core N1X the 2,560 × 640 FP4 gate/up projection uses one outstanding 128-column weight block per warp for a single input row. Multi-row verification keeps two. DFlash2 now runs two query heads per block for its 32-query-head, eight-KV-head, 128-dimensional, eight-row, 2,048-window draft on native Windows ARM64. Both heads reuse each KV load and retain their own softmax reductions. Shared memory is sized for the entire window during CUDA graph capture.

In paired CUDA-event measurements, the single-row FP4 gate/up projection took about 20 µs versus 29 µs previously. At position 32K the paired-head ring took about 0.55 ms versus 1.4 ms. The device probes compared output bytes, including causal and noncausal attention on both sides of the ring wrap. These timings cover individual kernels.

The earlier four-lane Coding preset handled one 2,561-token coding prompt at a time with zero cached tokens and generated 128 tokens per request. After one warm-up, old/new wall times were 4.252/4.081 s and 4.312/4.110 s. All three generated ID traces matched. Both servers reported 102 DFlash2 rounds and 252 accepted tokens across the three requests. This short smoke used one greedy prompt, with the old binary run first.

## Capacity and recall at the 8 GB setting

The December 8 post-reboot trials used the same local DotH pack on the same 48-SM laptop, plugged in on the Balanced power scheme. Windows reported 7.99 GiB dedicated and 94.80 GiB shared, or 102.79 GiB combined. The pre-load DXGI local budget was 102.03 GiB and CUDA reported 101.84 GiB free. At the 96 GB setting these readings were 111.24 GiB combined, 110.49 GiB budget and 103.24 GiB free.

| Clients | 96 GB context/client | 8 GB context/client | 8 GB aggregate prefill tok/s | 8 GB client decode tok/s, median (range) | 8 GB group wall s | Dedicated / shared GiB at sampled process-local peak |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 262,144 | 262,144 | 1,538 | 28.95 | 174.7 | 7.22 / 78.63 |
| C2 | 262,144 | 229,376 | 1,518 | 21.50 (0.93–42.07) | 305.0 | 7.37 / 82.00 |
| C4 | 131,072 | 110,592 | 1,537 | 1.29 (0.87–26.34) | 292.3 | 7.40 / 81.88 |
| C8 | 61,440 | 53,248 | 1,542 | 1.02 (0.61–14.46) | 284.1 | 7.44 / 82.04 |

All 15 streams returned their own key and generated 128 tokens with zero cached prompt tokens. C1 reached the model's trained window. The next 4,096-token steps at C2, C4 and C8 were refused. C2 needed 101.86 GiB including reserve with 101.72 GiB available. C4 needed 101.95 GiB and C8 needed 102.45 GiB, each with 101.84 GiB available. The desktop and other allocations can move these boundaries. Each row is one timed group. C2, C4 and C8 processed shorter prompts than at 96 GB, so use the fixed-work AC comparison for wall-time differences. [8 GB per-client timings](N1X_8GB_CONTEXT_RUNS.csv) · [96 GB per-client timings](N1X_CONTEXT_RUNS.csv)

All post-reboot runs used the existing `f6f0b965` native ARM64 executable (SHA-256 `58f12945e1d08030350244f8a167cf70944d86b46f04d1032eb7a9353ba8831b`). The observer sampled Windows GPU Process Memory counters by engine PID roughly every four seconds. The table reports dedicated and shared bytes from the same sample, selected by the highest process-local usage. After the timed runs, the staged executable passed its stored-weight FP4-Local GPU numerical probe with zero failing checks. The native checks also matched 2,591 PTX entry signatures, passed all three BF12 tests and seven admission cases, and matched 320 concurrent positioned reads.

## Capacity and recall at the 96 GB setting

Qwen3.8 Flash-Next FP4-Local with DotH MTP served the following per-client windows on this laptop. Each row represents one simultaneous group on December 8, 2026. Every request finished all 128 output tokens with zero cached prompt tokens and returned its own key.

| Clients | Context per client | Input per client | Aggregate prefill tok/s | Client decode tok/s, median (range) | First content, seconds (range) | Group wall seconds | Sampled process-local GPU peak, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 262,144 | 261,984 | 1,464 | 34.32 | 179.0 | 182.7 | 85.71 |
| C2 | 262,144 | 261,984 | 1,567 | 23.55 (1.01–46.08) | 164.6–334.4 | 337.1 | 90.37 |
| C4 | 131,072 | 130,912 | 1,570 | 1.21 (0.97–31.03) | 79.9–333.6 | 337.7 | 90.53 |
| C8 | 61,440 | 61,280 | 1,578 | 0.96 (0.83–22.56) | 35.9–310.7 | 316.4 | 90.46 |

C1 and C2 reached the model’s trained ceiling. On the 4,096-token search grid, the next C4 and C8 settings were 135,168 and 65,536 tokens per client. The server refused them at 103.55 and 103.73 GiB required including reserve, against 103.24 GiB available for device allocations. Intermediate context lengths were not measured.

Large concurrent prefills delayed decode for clients that received their first token early. At C4 the four requests were dispatched within 14 ms, yet first content arrived between 80 and 334 seconds. That 254-second gap alone limits this run to about 2 aggregate streamed tok/s because only 511 output tokens remained after the group's first token. Faster decode after the last client starts could recover very little of that time. GPU peaks are Windows process-local samples roughly four seconds apart. C1 sampling began during prefill. [Per-client timings and verified keys](N1X_CONTEXT_RUNS.csv)

## Workload

Each client sent a separate, cold chat request to the local Qwen3.8 Flash-Next FP4-Local DotH-MTP pack (revision `7904531c3080aa486c51011d3d4161de1ad94e3f`). At C1, C2, C4 and C8 the server's configured batch width equaled the number of clients. The client prepared all payloads before dispatch, put a different vault key halfway through each prompt, and asked for the key followed by enough prose to measure decode. A short warm-up preceded the measured group. Both firmware settings used this workload.

The search starts at the pack's 262,144-token trained window and steps down by 4,096 tokens per lane on a native memory-admission refusal. Each request uses the selected context minus 160 as input, with 128 output tokens and 32 positions of guard space. The server uses one N1X, Q8 KV, SSD-backed PLE, blocking GPU waits, the bundled MTP sidecar, lazy graph capture and disabled prefix checkpoints. These settings maximize the space available for context while retaining the production admission checks. Available WDDM and host budgets can move between launches.

The timings measure live localhost HTTP streams. Aggregate prefill divides all uncached prompt tokens by elapsed time to the **last** client's first content. This includes queueing, scheduling and any work interleaved between client prefills. Per-client decode divides generated tokens after the first by time from the first content to the end marker. Overall output throughput divides all completions by the entire group makespan, including prefill. These are single capacity trials. The per-client rates are available in the accompanying data.

## Windows ARM64 qualification

### FP4 expert and answer checks on the 96 GB configuration

On December 8, 2026 the tuned native executable (SHA-256 `a73bb291bee5d3fc6c2dc3f4dc8954818508592a5fe991fc2a60f56917c2b4c6`) served the local DotH pack with the Concurrent profile. After graph capture the process reported 27.52 GiB of device headroom, 13.53 GiB of host headroom and a 4.66 GiB reserve. The NVFP4 probe compared gate, up and down projections for ten layer-zero experts to a host calculation from the stored checkpoint. Across widths 1–16 the largest relative L2 error was 0.000212. The tracked first row had zero bit differences across widths. The 48-column MXFP8 projection had relative L2 error at most 0.000217 on decode.

The answer test sent two waves of four distinct greedy requests. One 3,411-token prompt joined shorter requests. With thinking disabled the previous release (`58f12945…`) and the tuned release emitted identical token IDs for all eight answers, including termination. The suite deliberately reports the wrong answer as a failure. The tuned Concurrent profile also matched all 512 archived generated token IDs across the code, prose, long-input and multi-turn fixtures. [Reproducible prompts and expected answers](../scripts/test_n1x_expert_quality.ps1) · [Token comparison](../scripts/compare_n1x_tokens.ps1)

| DotH mode on the tuned build | Correct answers | Packed rounds | Decode steps during joining prefills |
|---|---:|---:|---:|
| Thinking disabled | 7 / 8 | 4 | 6 |
| Thinking enabled | 8 / 8 | 72 | 6 |

Both builds returned `[1, 2]` on the stack-tracing question with thinking disabled, including when the request ran alone. Both returned the correct `[3,1,4,1]` when it ran alone with thinking enabled. The other checks covered arithmetic, retrieval, ordering, revisions and filtering. These cases test the port and exercise a real model error. Estimating how much quality the original FP4 quantization costs would require a matched higher-precision checkpoint.

The Base pack also answered all eight questions correctly with thinking enabled, MTP disabled and the `--wp05-off row` diagnostic active. The isolated thinking-disabled stack question produced the same wrong answer on Base. The plain server recorded six interleaved steps and zero packed rounds.

### CPU embedding lookup and GPU prefill routing

The subsequent Windows ARM64 release build (SHA-256 `cf1367b710ed121589d29f961dc18bb98baf43095c01e38eff7be49df34498c5`) used the 8 KiB per-model embedding lookup and stable grouped CUDA routing. On the same laptop and DotH checkpoint, all eight thinking-enabled answers were correct and all 998 generated token IDs matched the previous build. The run exercised 74 packed rounds and six decode steps during joining prefills. The archived code, prose, long-input and multi-turn fixtures each matched all 128 token IDs, bringing the total compared to 1,510. These are correctness checks. [Implementation and native probes](RTX_SPARK_N1X_PORTING_PLAN.md#instruction-review-on-the-48-sm-n1x)

The Base pack served the same eight thinking-enabled prompts with MTP disabled. All eight answers, completion lengths and finish reasons matched the previous Base report. The server recorded six interleaved decode steps.

### CUDA 13.5 GEMM and expert qualification

The Windows ARM64 release tested on the 48-SM laptop with its 96 GiB carveout had executable SHA-256 `1cff2b2d91848150a5dfc0124377f38596df17ad7fa734bf48e9901847e69bd4` and kernel build ID `eda673c39e6d482e`. The staged executable passed the real-pack GPU probe separately with its offline `sm_121a` cubin and with driver-compiled PTX. The automatic loader also selected PTX and passed the probe when the cubin staging directory was unavailable.

Each image matched all 550,400 FP16 values at the input to the expert down projection across four tile sizes and an additional edge-input case. The GPU also reproduced the previous MXFP8 split-K output for 96 shapes. The 48-column paired GDN kernel matched two single projections at all 16 row counts. Scaled and unit-alpha cuBLASLt calls selected the two intended packed shapes and matched every FP16 output. To reproduce the native tests for both images, run `scripts\test_n1x.ps1 -StageRuntime -Cubin -ModelDir <DotH-pack>`. [Native test runner](../scripts/test_n1x.ps1) · [Kernel and dispatch changes](RTX_SPARK_N1X_PORTING_PLAN.md#instruction-review-on-the-48-sm-n1x)

With the fused gate enabled and the cubin selected, DotH answered all eight thinking-enabled questions correctly and matched all 998 previously recorded token IDs. These requests exercised 76 packed rounds and six interleaved decode steps. Four additional code, prose, long-input and multi-turn requests matched all 512 archived token IDs.

The Base pack used forced PTX with fusion enabled and MTP disabled. All eight thinking-enabled answers, completion lengths and finish reasons matched the earlier Base report. The logs confirmed fused dispatch on both models.

**DotH PP2048/TG128 smoke.** One active request used the Concurrent profile, four configured lanes, a 1,024-token prefill chunk, MTP and the same cubin-enabled executable. Each process first served a short warm-up on a different prompt. Both measured requests had 2,048 uncached input tokens, generated the same 128-token answer and recalled the key. The table gives engine throughput and client wall time from the pair run after compilation finished, with fusion on first. An initial pair in reverse order overlapped a compiler process and also showed lower prefill throughput with fusion.

| Expert gate | Prefill (tok/s) | Decode (tok/s) | Client wall time (s) |
|---|---:|---:|---:|
| Existing path (default) | 1,395.4 | 32.39 | 5.426 |
| Fused gate/up and SiLU, original 16-row implementation | 1,260.4 | 32.93 | 5.519 |

The original 16-row design lowered prefill throughput by 9.7% in the clean pair. Revision `648aa99` therefore kept fusion opt-in. Each mode generated one completion in this comparison. To reproduce it at that revision, launch DotH with `-Profile Concurrent -Fp4lImage cubin`, then run `pwsh -File scripts/bench_n1x.ps1 -Port 9000 -Suite ContextLimit -Clients 1 -ContextTokens 2208 -FirstBook 0 -OutputDirectory target/smoke-off`. Restart with `-FuseExpertGate` and a fresh output directory for the second measurement. [Workload and timing fields](../scripts/bench_n1x.ps1)

### 64-row fused NVFP4 expert prefill

The next native build (`14c3aabc3695a6d9` kernel build ID, executable SHA-256 `3a0b4d500f25bf10eb89507d5f9b6c3be8e4ad4783cc8806fde366b8813c403c`) uses a 64-row shared-memory pipeline for MT4 and MT8 when fusion is enabled. The 1,024-token chunks in the Concurrent profile use MT4. A block computes matching gate and up columns, shares the rounded FP16 up values between warps, applies SiLU and writes the down-projection input.

Both the offline cubin and driver-compiled PTX matched the unfused Tensor Core GEMM followed by the original activation kernel on all 440,320 checked FP16 values per image. Tests included partial tiles, an expert with 130 routed rows, repeated input rows, signed zeros, subnormals and large signed inputs. The guards on both sides of the output were intact. CUDA 13.5 reported 122 registers per thread, 48 KiB of static shared memory, zero spills and a limit of two resident blocks per SM at 256 threads. [Kernel](../kernels/gpu_fp4l_n1x.cu) · [GPU reference comparisons](../src/exl3_forward/fp4l_fwd/probe_gpu.rs)

**DotH PP2048/TG128.** The same native executable served three uncached requests per setting on the 48-SM N1X at the 96 GiB carveout. The unfused server ran first, then the fused server. Both used the cubin, the Concurrent profile, one active client and the same short warm-up before each request. All six requests recalled the key and produced the same 128-token answer. Launch logs confirmed the new MT4 kernel on the fused server. [Reproduction workload](../scripts/bench_n1x.ps1)

| Gate path | Prefill tok/s, in request order | Median prefill tok/s | Median decode tok/s | Median client wall time |
|---|---|---:|---:|---:|
| Unfused | 1,423.9 / 1,472.5 / 1,476.3 | 1,472.5 | 48.91 | 4.014 s |
| Pipelined fusion | 1,426.9 / 1,519.9 / 1,496.6 | 1,496.6 | 48.97 | 3.968 s |

Median prefill throughput rose 1.6%. Paired gains ranged from 0.2% on the first request to 3.2%. First-request decode was 32.37 and 32.38 tok/s respectively and rose on successive requests in both modes. Fusion was opt-in on the measured revision (`699628d`). The subsequent native N1X release enables it by default.

With fusion enabled, both local packs answered all eight thinking-enabled questions correctly and reproduced their archived token IDs. DotH matched 998 IDs in that suite and 512 more in the four archived fixtures. Base matched 998 IDs with MTP disabled. The DotH quality run exercised 73 packed rounds, and both models recorded six interleaved decode steps. [Answer and token checks](../scripts/test_n1x_expert_quality.ps1)

### Default fusion and chipset tuning

Eligible Qwen3.8 FP4-Local expert prefill now uses fusion by default on native Windows ARM64. The launcher accepts `-DisableExpertGateFusion`, and the engine accepts `--n1x-fuse-expert-gate off`. The N1X GPU kernel skips empty 16-row groups in partial 64-row tiles. The CPU reuses complete embeddings when the same three-token history recurs within an SSD-backed prefill gather. These changes can be cherry-picked separately (`f88f31d`, `01cc646`, `45eece1`).

The current gather also reuses the first eight embedding heads for repeated two-token suffixes. On 2026-12-13, a native N1X server with `--ple-ram ssd --ple-xcheck` compared the optimized gather against the independent reference row decoder. Nineteen prefill comparisons covered 36,679,680 FP16 values with zero bit mismatches. The workload included two concurrent 3,936-token inventory prompts and a 4,670-token prompt with varied item identifiers and recurring suffixes. Both inventory responses recalled their own key. The diagnostic comparison runs additional reads and is not a performance measurement.

The native Windows ARM64 router also uses a specialized softmax/top-k kernel for 512 experts, ten selections and more than 16 rows. The [router probe](../tests/n1x/prefill_router.cu) compared every selected ID and weight bit with the general kernel at 17, 32, 64, 128, 256, 512 and 1,024 rows, including ties and non-finite inputs. All tested outputs matched.

On this N1X, the probe captured 100 launches of each kernel into a CUDA graph, warmed both graphs, and measured twelve alternating pairs with CUDA events. The table gives median time per launch for two successive runs. The graph removes host launch pacing from the timed sequence. These isolated results do not establish an end-to-end prefill speedup.

| Rows | General, two runs (µs) | Specialized, two runs (µs) |
|---:|---:|---:|
| 17 | 8.67 / 8.67 | 6.39 / 6.40 |
| 32 | 8.68 / 8.68 | 6.40 / 6.40 |
| 64 | 9.04 / 9.08 | 6.90 / 6.91 |
| 128 | 10.21 / 10.20 | 7.93 / 7.90 |
| 256 | 15.35 / 15.36 | 12.83 / 13.23 |
| 512 | 25.36 / 25.92 | 21.48 / 21.80 |
| 1,024 | 49.09 / 48.68 | 42.07 / 40.95 |

An end-to-end A/B on 2026-12-13 compared two native release builds from the same source with the specialized router dispatch enabled or disabled. Each server used the eight-lane DFlash2 configuration above, with prefix caching off. Each repetition sent four distinct 3,936-token prompts and generated 128 tokens per client. All keys were recalled, and all 12 optimized response texts matched the corresponding control texts.

| Repetition | General-router group wall (s) | Specialized-router group wall (s) |
|---:|---:|---:|
| 1 | 22.34 | 22.24 |
| 2 | 19.41 | 19.13 |
| 3 | 19.05 | 19.06 |

The general-router repetitions ran first and the specialized-router repetitions second, in separate server processes. Median group wall time was 19.41 s versus 19.13 s, or 26.38 versus 26.76 aggregate output tokens/s including prefill. The differences are small relative to run-to-run variation and do not establish an end-to-end gain. The GPU boost setting was enabled, but clocks were not sampled throughout these runs.

Build the probe from a native ARM64 Visual Studio developer shell and pass the row count as its argument.

```powershell
& "$env:CUDA_PATH/bin/nvcc.exe" -O3 -arch=sm_121a -Xcompiler /Zc:preprocessor -std=c++17 tests/n1x/prefill_router.cu -o target/prefill_router.exe
if ($LASTEXITCODE) { throw 'Router probe compilation failed' }
$env:PATH = "$env:CUDA_PATH/bin/arm64;$env:PATH"
& ./target/prefill_router.exe 1024
```

**Partial tiles in the down projection.** On native ARM64 Windows, the fused N1X prefill path now skips empty 16-row groups in the expert down projection at MT4 and MT8. The gate and down projections use the same compact row lists. The live rows keep the original FP32 accumulation order and FP16 conversion. Disabling expert gate fusion also selects the original down projection.

The [down projection probe](../tests/n1x/down_tiles.cu) compares every FP16 result bit with the original kernel. Two fixtures cover every expert count from 0 to 129 with MT4 and MT8. Six MT4 fixtures route ten distinct experts per token. Uniform routing draws all ten from 512 experts. Skewed routing draws the first five from 32 experts and the rest from all 512. All eight comparisons passed on 2026-12-13.

| Prompt rows | Routing | Original (µs) | Partial tiles (µs) | Time saved |
|---:|---|---:|---:|---:|
| 512 | Uniform | 2,326.8 | 1,893.5 | 18.6% |
| 512 | Skewed | 2,585.3 | 2,063.4 | 20.2% |
| 1,024 | Uniform | 2,288.0 | 2,080.1 | 9.1% |
| 1,024 | Skewed | 2,542.3 | 2,152.0 | 15.4% |
| 2,048 | Uniform | 2,441.9 | 2,365.7 | 3.1% |
| 2,048 | Skewed | 3,035.2 | 2,846.9 | 6.2% |

These are medians of eight alternating CUDA-event pairs, ten launches per arm per pair, after warm-up. They measure the down projection alone with synthetic inputs. Run the probe from the same developer shell as the router probe.

```powershell
& "$env:CUDA_PATH/bin/nvcc.exe" -O3 -arch=sm_121a -Xcompiler /Zc:preprocessor -std=c++17 tests/n1x/down_tiles.cu -o target/down_tiles.exe
if ($LASTEXITCODE) { throw 'Down projection probe compilation failed' }
$env:PATH = "$env:CUDA_PATH/bin/arm64;$env:PATH"
& ./target/down_tiles.exe
```

**Down projection in the server.** Three fresh native PTX servers ran in control, optimized, control order on 2026-12-13. The control used kernel build `cfc17ea8a593a85a`, the optimized server used `e46cd0a11b63bd5e`. Both builds included the same scheduler change and the specialized prefill router. Both used the eight-lane DFlash2 settings in the sweep below. The two later servers enabled generated token tracing.

Each server ran four [ContextLimit](../scripts/bench_n1x.ps1) groups of four clients at 4,096 positions, followed by five single-client Rust code reviews. The group workload had 3,936 uncached input and 128 output tokens per client. The code review had 11,405 uncached input and 64 output tokens, using 400 numbered Rust functions calling `saturating_add`. Both used greedy decoding with thinking disabled. The table excludes the first run of each workload on each server and gives medians. Group output rate includes queue and prefill time. Group prompt rate uses time to the last first-content event. Code review rates use the server's per-request timings.

| Metric | Control 1 | Partial tiles | Control 2 |
|---|---:|---:|---:|
| Group wall time (s) | 18.71 | 18.59 | 18.49 |
| Group output tokens/s | 27.37 | 27.55 | 27.70 |
| Group prompt tokens/s | 1,187 | 1,212 | 1,199 |
| Rust prompt tokens/s | 1,219 | 1,284 | 1,215 |
| Rust decode tokens/s | 42.13 | 42.19 | 41.70 |
| Median SM clock, first 65 samples (MHz) | 2,021 | 2,067 | 2,034 |

The Rust prompt rate was 5.3–5.6% higher than the controls. The optimized server also clocked slightly higher with boost enabled, sampled every two seconds, and only one optimized session was measured. The four-client output rate fell between the two controls. These data do not establish a general increase in generated tokens per second.

All 21 benchmark replies per server matched in text, including the first runs. The two traced servers also matched all 2,368 generated benchmark token IDs, comparing each concurrent group's four traces independent of finish order. The [eight-question quality check](../scripts/test_n1x_expert_quality.ps1) matched all 125 generated IDs with thinking disabled and all 998 with thinking enabled. Both servers scored 7/8 without thinking, returning `[1, 2]` on the stack task instead of `[3, 1, 4, 1]`. Both scored 8/8 with thinking. These comparisons cover the tested prompts and decoding settings.

**DotH PP2048/TG128.** The same 48-SM N1X at the 96 GiB carveout ran three requests per build, using offline cubin, one active client, 1,024-token prefill chunks and the same warm-up before each request. Each arm started a fresh server. The GPU-only arm ran first, followed by the previous fused build and then the combined default. All nine requests processed the same 2,048 uncached tokens, recalled the key and returned the same 128-token answer. Each server logged the MT4 fused launch. [Workload](../scripts/bench_n1x.ps1)

| Build | Prefill tok/s in request order | Median prefill tok/s | Median decode tok/s | Median client wall time |
|---|---|---:|---:|---:|
| Previous fused build (`699628d`, explicit on) | 1,431.5 / 1,490.9 / 1,495.3 | 1,490.9 | 48.82 | 4.001 s |
| Skip empty GPU row groups (explicit on) | 1,440.2 / 1,527.3 / 1,503.0 | 1,503.0 | 49.51 | 3.932 s |
| GPU tuning and CPU embedding reuse (default) | 1,490.2 / 1,598.3 / 1,534.8 | 1,534.8 | 48.74 | 3.914 s |

Median prefill rose 0.8% with the GPU change alone and 2.9% with both changes. Median wall time fell 2.2% with both changes. The decode medians for the previous and combined builds differed by 0.08 tok/s. These three-request results describe this repetitive prompt and single active client.

The tokenizer IDs show why prompt content matters for the CPU change. The benchmark's two prefill gathers contained 40 and 41 distinct three-token histories. Including the final token processed separately, the calculated number of positioned code and scale reads fell from 65,536 to 2,624. The first 2,048 tokens of the porting guide gave 932 and 917 distinct histories and 59,200 calculated reads. The guide sample was tokenized only. These counts describe application calls, and Windows can satisfy them from its file cache.

**Native release checks.** The offline cubin and driver-compiled PTX each matched the unfused projection and activation on 1,175,040 FP16 outputs. Cases covered both sides of the 16-, 32-, 48- and 64-row boundaries and a 130-row expert. CUDA 13.5 assembled the specialized kernel with 120 registers per thread, 48 KiB shared per block and zero spills, allowing two resident blocks per SM. The SSD row-reuse test matched an independent builder across 10,485,760 FP16 words, including repeated histories across worker boundaries and a fully unique chunk. [GPU probe](../src/exl3_forward/fp4l_fwd/probe_gpu.rs) · [CPU test](../src/exl3_forward/ple/row_reuse.rs)

With the fusion setting omitted, DotH (cubin, MTP enabled) and Base (PTX, MTP disabled) each answered all eight thinking-enabled cases correctly and reproduced all 998 archived generated token IDs. DotH also reproduced all 512 IDs from the four code, prose, long-prompt and multi-turn fixtures. DotH recorded 73 packed rounds, and both packs recorded six interleaved decode steps. An explicit-off DotH server confirmed the CLI override, used the unfused path and reproduced the archived 128-token long-prompt answer. The independent live SSD embedding check found zero mismatches in 9,704,960 FP16 words over seven prefill gathers including startup. The tested native executable has kernel ID `6f75baca3b0f8eca` and SHA-256 `ec15619ef9acb9f0cded90744b06a2f89bd3bbf0ad890fdffc083e8978811357`. [Token checks](../scripts/test_n1x_expert_quality.ps1) · [Native release runner](../scripts/test_n1x.ps1)

### Sparse-attention key-write launch

The Qwen3.8 sparse-attention indexer writes 128 key elements per row. Its CUDA kernel assigns one element to each thread. Six EXL3 call sites previously launched one 256-thread block per element. Rounding up the element count by the block width reduces a 1,024-row key append from 131,072 blocks to 512, and a single-row append from 128 blocks to one. The release executable has SHA-256 `eaae9088e1837f53ef8b224bbaa23097a99252d2751bd6f37b717b98db58720f`. [Key writer](../kernels/gpu_batch/14_qsa_indexer.cuh) · [Launch geometry](../src/exl3_forward/attn.rs)

On the 48-SM N1X, both grids matched an independent CPU reference on all 273,288 destination words per grid. The five cases covered contiguous prefill positions, mixed slots, positions below zero and beyond the slot, an uneven block tail and untouched guards.

The DotH smoke used a 96 GiB carveout, one active client, the Concurrent profile, cubin, default expert fusion and two uncached PP2048/TG128 requests per build. Each request recalled the key and reproduced the previous release's answer. The previous server ran first. Wall time differed by less than 0.5% between builds on each corresponding request. This sample shows no clear throughput gain from removing the idle blocks. [Workload](../scripts/bench_n1x.ps1)

| Build | Prefill tok/s, first / second | Decode tok/s, first / second | Wall seconds, first / second |
|---|---:|---:|---:|
| Previous default | 1,471.85 / 1,568.42 | 32.07 / 49.06 | 5.389 / 3.919 |
| Corrected key append | 1,461.69 / 1,572.37 | 31.92 / 48.71 | 5.415 / 3.934 |

Base with PTX and DotH with cubin each answered all eight reasoning cases correctly and matched all 998 archived generated token IDs, including the 3,451-token prompt that crosses the sparse-attention threshold. DotH exercised 72 packed verification rounds. Both packs recorded six interleaved decode steps. [Quality and token checks](../scripts/test_n1x_expert_quality.ps1)

### FP4 decode, dense indexer keys and host staging

For expert decode and speculative verification, both the offline cubin and driver-compiled PTX matched the unfused down-projection input on 10,444,800 FP16 values per image. The test used real checkpoint weights, widths 1–16, overlapping and disjoint expert selections, large inputs, signed zeros and subnormals. Inactive expert slots and output guards stayed intact. The fused CUDA kernel used 64 registers per thread, 1 KiB of shared memory, zero spills and up to eight resident 128-thread blocks per SM. [Stored-weight probe](../src/exl3_forward/fp4l_fwd/probe_gpu/decode_gu.rs)

The native qualification used the 48-SM N1X with its 96 GiB carveout. A CUDA driver test compared the new dense key writer with the two original kernels on all 65,536 FP16 bit patterns, including signed zeros, infinities and NaNs. Alternating two slots across positions 2,051–2,052 produced identical raw keys, pooled keys, 2,064 FP32 block scores, 8,194 active selected indices and four selection lengths. Out-of-range positions and unwritten guards also matched. Both tested GPU modules reported build ID `4e3f1af86d2381f1`. [Dense key append](../src/exl3_forward/attn.rs)

An isolated CUDA-event comparison measured the key append with the same buffers and warmed CUDA graphs. At one row the median fell from 1.852 to 0.940 µs. At four mixed-slot rows it fell from 1.884 to 0.971 µs. At 1,024 contiguous rows it fell from 7.920 to 1.900 µs, and at 1,024 mixed-slot rows from 7.921 to 1.903 µs. Across five shapes the new append was faster in 59 of 60 pairs, alternating which implementation ran first. These times cover the append on the GPU. The table below reports complete serving requests. [Key conversion and selection regression](../tests/n1x/dense_keys.cpp)

An independent native CUDA test exercised the legacy copy stream and blocking compute stream used by plain decode. It passed 16 eager runs and 112 graph replays at widths 1–16, including partial batches, zero padding, slot reuse and ordered recovery after a failed enqueue. The host uses the pinned buffer already allocated for each scratch object. [Staging and ordered readback](../src/exl3_forward/forward_step.rs) · [Driver tests](../tests/n1x/driver_checks.cmd)

The short serving comparison used one executable, a fresh server per setting, four configured lanes and one active client. Each server ran the same three uncached PP2048/TG128 requests with the same short warm-up before each request. The controls used `--n1x-fuse-expert-decode off --n1x-dense-key-append off --wp05-off step`. The default runs omitted all three options. Base used PTX with MTP disabled. DotH used cubin with MTP enabled. The served executable's SHA-256 was `7c696820cefea049ddbb83b61a063530fdae5e329c6fa5d3b5f5cec5b38c5267`. [Workload](../scripts/bench_n1x.ps1)

| Pack and enabled changes | Median prefill tok/s | Decode tok/s in request order | Median wall seconds |
|---|---:|---|---:|
| Base, all three off | 1,585.9 | 23.33 / 26.96 / 30.10 | 6.041 |
| Base, pinned staging | 1,588.9 | 23.78 / 30.05 / 30.09 | 5.547 |
| Base, pinned staging and dense keys | 1,518.8 | 23.03 / 29.71 / 29.73 | 5.661 |
| Base, all three on | 1,575.0 | 23.04 / 30.04 / 30.04 | 5.567 |
| DotH, all three off | 1,573.8 | 32.33 / 49.32 / 55.06 | 3.874 |
| DotH, all three on | 1,579.8 | 32.07 / 50.45 / 55.10 | 3.827 |

The final requests differ by 0.06 decode tok/s on Base and 0.04 on DotH. Rates changed more between early and later requests on each server. The three-request medians therefore give little evidence for a sustained decode improvement. All 18 timed requests recalled the key and reproduced their pack's control answer.

With all three defaults enabled, each pack answered all eight thinking cases correctly, matched the 998 archived token IDs and reproduced 512 further IDs across code, prose, multi-turn and long-prompt fixtures. The reasoning suite included a 3,451-token prompt crossing the sparse-attention threshold, with six interleaved decode steps on each pack and 71 packed verification rounds on DotH. Base also reproduced its earlier answer after cancellation and slot reuse. [Token verification](../scripts/test_n1x_expert_quality.ps1) · [Fixture comparison](../scripts/compare_n1x_tokens.ps1)

### Dense projection, expert routing and SSD lookahead on the 96 GB configuration

The native dense-prefix indexer projects the trailing 128 key channels from the stored 640-channel MXFP8 matrix. The narrow GEMM keeps the original split-K count and reduction order. Wide dense chunks use the existing tiled GEMM. A chunk containing a sparse row still projects all four query heads and the key head. The stored-weight probe compares FP16 projections and the BF16 slot cache through the transition at position 2,052. Use `--n1x-dense-key-projection off` to restore the full projection. [Dense dispatch](../src/exl3_forward/fp4l_fwd/chains.rs) · [Transition test](../src/exl3_forward/fp4l_fwd/probe_gpu/index_keys.rs)

The single-GPU shared expert computes its BF16-weight gate once per token and passes one FP32 sigmoid to the combine kernel. The previous path encoded the dot product into six FP16 channels for a second reduction across 2,560 columns. The new path preserves the rounding, saturation and routed-expert accumulation order. Eligible multi-row decode and verification also record which of the ten experts each token selected. The down GEMM skips stores for all other token/expert pairs. With four rows and disjoint picks this reduces output writes per MoE layer from 160 rows to 40, saving 600 KiB. Completely shared picks save zero down bytes. The options are `--n1x-scalar-shared-gate off` and `--n1x-mask-expert-down off`. [CUDA implementation](../kernels/gpu_fp4l_n1x.cu) · [Dispatch](../src/exl3_forward/fp4l_fwd/moe.rs)

SSD lookahead shares the open shard handles with its workers and expands each distinct token triplet once per chunk. A CPU replay used the real FP4 weight and scale offsets and compared the entire sorted list of reads, including lengths and cross-page rows. With 1,024-token chunks, the 2,048-token smoke prompt's second chunk expanded 1,344 descriptors, down from 32,768, and issued the same 1,344 reads. The 10,785-token guide's ten lookahead chunks expanded 279,328 descriptors, down from 312,352, and issued the same 263,697 reads. These workloads avoided duplicating 128 and 1,280 OS handles respectively. The counts describe preparation for SSD reads. [Read-ahead](../src/exl3_forward/ple.rs)

With the stored layer-0 expert weights, the gate comparison matched the original FP32 sigmoid bits and all 522,240 FP16 output elements. The down test exercised widths 1–16 with shared, disjoint and partially overlapping selections. All 10,393,600 selected FP16 values matched. All 55,705,600 unselected values and all padding guards retained their sentinels. The dense-indexer comparison matched 163,840 FP16 words and the BF16 cached keys. [Gate probe](../src/exl3_forward/fp4l_fwd/probe_gpu/scalar_gate.rs) · [Down probe](../src/exl3_forward/fp4l_fwd/probe_gpu/masked_down.rs)

On native CC 12.1 with the DotH sidecar, two compatible incumbent lanes can share verification between a third request's prefill chunks. The default uses pairs of the same attention regime and keeps the joiner's prefill scratch separate. `--n1x-prefill-pair off` restores serial nested rounds. One off/on trial used the same executable, a 4,133-token uncached joiner, 512-row prefill chunks, two interleaved steps per chunk and two incumbents generating 256 tokens each. The new counter records completed packed rounds specifically during prefill. [Scheduler](../src/exl3_serve/pack.rs) · [Three-stream regression and reproduction settings](../scripts/test_n1x_prefill_pair.ps1)

| Observed during the joining request | Pair off | Pair on |
|---|---:|---:|
| Completed nested packed rounds / interleaved steps | 0 / 16 | 16 / 16 |
| Longest gap between visible content chunks, code stream | 592 ms | 551 ms |
| Longest gap between visible content chunks, prose stream | 622 ms | 551 ms |
| Joiner time to first visible content | 6.258 s | 5.313 s |

All 515 generated token IDs matched across the three requests and the joiner recalled its passphrase. This trial covers two incumbent decoders with a third request prefilling. The C2/C4/C8 long-context limits above retain their previous qualification.

The short single-client check used the same uncached PP2048/TG128 request twice per server. Each cell lists the two requests in order. The previous binary was built from `5681484`. The new native executable had SHA-256 `60044f6de6da52645e91347b1b7337741f02aa16424942a28378070687bb601c`. DotH used the embedded cubin and Base used driver-JIT PTX. The first and second requests differed substantially in decode speed on both builds. These two samples support parity and show similar single-client throughput.

| Pack and build | Prefill tok/s | Decode tok/s | Wall seconds |
|---|---:|---:|---:|
| Base, previous | 1,485 / 1,589 | 23.08 / 29.71 | 6.930 / 5.603 |
| Base, new | 1,475 / 1,582 | 23.94 / 29.79 | 6.743 / 5.597 |
| DotH, previous | 1,385 / 1,409 | 31.98 / 48.87 | 5.487 / 4.077 |
| DotH, new | 1,395 / 1,403 | 32.31 / 49.08 | 5.434 / 4.073 |

Each pack answered all eight reasoning questions correctly and matched its pinned reference for all 998 reasoning tokens and all 512 tokens across the code, prose, long-prompt and multi-turn fixtures. The DotH reasoning run recorded 80 packed rounds. Both packs executed six interleaved decode steps in their reasoning runs. Base also passed the cancellation and slot-reuse checks. [Expert answer checks](../scripts/test_n1x_expert_quality.ps1) · [Token comparison](../scripts/compare_n1x_tokens.ps1)

### Stored-BF16 decode router

For the local Qwen3.8 packs, the router GEMM reads the stored BF16 weights and produces 512 FP32 logits per token. On single-GPU Windows ARM64 CC 12.1, `xf_router_topk_route` selects the same ten experts, renormalizes their FP32 weights, and assigns compact expert slots in first-seen order. It also publishes each slot's token mask for the NVFP4 down projection. This removes one CUDA launch per eligible MoE layer, or 48 per trunk decode step. The kernel uses the existing routing counter and scratch. Single-row decode bypasses the counter. [Decode dispatch](../src/exl3_forward/moe.rs) · [CUDA kernel](../kernels/gpu_fp4l_n1x.cu)

Use `--n1x-fuse-decode-router off` for the original selector and route kernels. The stored-weight GPU probe runs both implementations eagerly and through CUDA graphs at every width from 1 to 16. It checks FP32 weight bits, IDs, compact slots, token masks, guards and counter reset. Inputs include ties, nearly equal logits, disjoint picks, nonfinite rows and logits from the actual layer-0 router. [GPU probe](../src/exl3_forward/fp4l_fwd/probe_gpu/decode_router.rs)

Each of the 256 threads keeps its two softmax exponentials in registers across the original denominator reduction. The CUDA 13.5 `sm_121a` cubin uses 29 registers per thread in the fused router, with zero local memory and stack. The generic selector uses 39 registers. All 1,768 disassembled instructions in the generic selector matched the previous qualified cubin, including the selector used for prefill.

The staged release passed all 160 eager and graph parity cases independently on cubin and driver-JIT PTX. The table reports median GPU microseconds per routing operation on layer-0 logits. Each measurement replayed a graph of 32 operations four times. Reference and fused arms alternated order across ten pairs per width per image. The fused arm won all 100 pairs. The timing starts after the BF16 logits GEMM and ends when the slot tables are ready. The fused arm also supplies the token masks that the reference builds later in gate/up.

| Token rows in the decode or verify pass | Cubin reference → fused (µs) | PTX reference → fused (µs) |
|---:|---:|---:|
| 1 | 12.342 → 8.186 | 12.342 → 8.180 |
| 2 | 12.989 → 9.059 | 12.983 → 9.057 |
| 4 | 11.939 → 7.463 | 14.503 → 9.066 |
| 8 | 14.300 → 7.477 | 14.303 → 7.465 |
| 16 | 19.043 → 7.518 | 19.040 → 7.479 |

The serving check used the same release executable (SHA-256 `4ef02b6073eff9abe7008da7822137c34cd769676ab5f64193cc3e5fd02afeed`) with the router off and on. Each fresh server processed two uncached PP2048/TG128 requests with the same prompt and expected answer. Each cell lists those two requests in order. Base used PTX and ran the off arm first. DotH used cubin and ran the on arm first. Full-model decode showed a small gain on this workload.

| Pack and router | Prefill tok/s | Decode tok/s | Wall seconds |
|---|---:|---:|---:|
| Base, off | 1,456 / 1,594 | 23.21 / 29.96 | 6.928 / 5.563 |
| Base, on | 1,511 / 1,610 | 23.98 / 30.00 | 6.699 / 5.544 |
| DotH, off | 1,493 / 1,583 | 32.08 / 48.99 | 5.366 / 3.911 |
| DotH, on | 1,497 / 1,584 | 32.44 / 49.49 | 5.318 / 3.884 |

Both packs answered all eight reasoning cases correctly with fusion enabled. Each matched its pinned reference on 998 reasoning tokens and 512 tokens from four additional fixtures. DotH exercised 80 packed verification rounds. Base also passed its cancellation and slot-reuse check. The release gate matched 2,604 PTX entry signatures across 25 modules. [Answer check](../scripts/test_n1x_expert_quality.ps1) · [Token comparison](../scripts/compare_n1x_tokens.ps1)

### Previous native release trials

The local test adapter was the 48-SM `10DE:2E03` RTX Spark N1X running Windows build 28000 and NVIDIA driver 621.47. Both native release-profile binaries report v0.8.3 and kernel build `3a4cc17a1be80264`.

| Trials | Build checkout | Source build | Executable SHA-256 |
|---|---|---|---|
| C1, C2 | `d9f6166d + uncommitted changes` | `b0d5d1f2b6c3b8a6` | `db7f447ded630566c6edbc0a9b1a5b27728b241c12e3885a2769f47b656464be` |
| C4, C8 | `f6f0b965` | `5e135ecb867042f4` | `58f12945e1d08030350244f8a167cf70944d86b46f04d1032eb7a9353ba8831b` |

The engine change during the sweep flushes the startup error before exiting so the harness can distinguish a memory refusal from a crash. The latter executable also started from a directory containing a space and a Unicode character with only the ARM64 CUDA toolkit and Windows on its search path. The linker emitted `LNK4098` for a conflicting `LIBCMT` default library. Resolving the source of that CRT warning and testing a clean Windows install remain distribution work.

| NVIDIA porting topic | Evidence on this laptop |
|---|---|
| [Windows on Arm](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/windowsarmosn1x.html) | `IsWow64Process2` and the executable PE header both identified native ARM64. The live probe queried CPU features from a native Windows process. |
| [ARM64, ARM64EC and ARM64X](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/arm64ecvsarm64.html) | The engine, loaded cuBLAS/cuBLASLt, NVIDIA driver entry points and VC runtime all exposed PE machine `AA64` to this process. The CUDA toolkit DLLs resolved from the ARM64 directory. |
| [Porting to pure native ARM64](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/portingx86x64toarm64ec.html) | The Windows build uses the MSVC ARM64 ABI. The release checks matched 2,591 CUDA entry signatures across 25 modules, and exercised positioned reads across the 2 and 4 GiB boundaries on a real model shard. |
| [CPU topology](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/cpuspecific.html) | Windows CPU sets reported efficiency class 0 on logical CPUs 0–4 and 10–14, and class 1 on 5–9 and 15–19. Windows scheduled the benchmark threads. Other SKUs should be queried at runtime. |
| [Instruction extensions](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/simd.html) | Windows advertised NEON, RCpc, SVE and SVE2. Three Rust BF12 tests passed as ARM64, including the NEON plane split/merge round-trip and an unaligned vector-boundary test at lengths 0, 1, 15, 16, 17, 31, 32 and 33. Feature availability alone supplies no speedup measurement for SVE. |
| [Memory ordering](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/memorder.html) | The FP4-Local expert loader joins its scoped workers before the synchronous CUDA uploads. Per-lane keys exercise state isolation. Native parity and cancellation/reuse checks cover the served path. CPU/GPU mapped doorbells and multi-node transports would require separate ordering tests. |
| [Build systems](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/build.html) | The build selects the ARM64 host and target in VsDevCmd and passes the Cargo target explicitly. The machine had MSVC tools 14.52.37025, SDK 10.0.26100.0 and ARM64 CUDA 13.5. |
| [Compiler flags](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/compilerflags.html) | Host and CUDA device flags are separate. The build enables the conforming MSVC preprocessor for nvcc and preserves each kernel's SM target. The benchmark used the existing host ISA and memory-order settings. Any global ISA, volatile or affinity change needs a correctness and performance comparison before shipping. |

Hardware coverage is limited to this 6,144-core laptop. The 5,120-core laptop and desktop N1X require physical qualification, particularly launch occupancy and scratch sizes derived from the existing 48-SM assumption. Clean-machine setup, upgrade and rollback are separate distribution tests.

## Comparing an 8 GB firmware carveout

At the 96 GB setting, this laptop reported 95.99 GiB dedicated and 15.25 GiB shared. Windows reported a 110.49 GiB local budget and CUDA reported 103.24 GiB free before model loading. A separate CUDA test previously wrote and verified 97 GiB of simultaneous allocations. [Measured memory evidence](N1X_QWEN38_BENCHMARK.md#above-carveout-memory)

Reducing the dedicated reservation increases the post-carveout pool. On a nominal 128 GB machine with an 8 GB reservation, the guide's 80% upper bound gives about 96 GB shared and 104 GB combined before platform reservations. The post-reboot startup logs measured 102.79 GiB combined on this laptop. Compare the largest served context, prefill and decode per width using the same executable, model and prompt settings. If a width refuses even 4,096 tokens, retain its admission log. [NVIDIA unified memory architecture](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/) · [CUDA allocation and budgeting](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html)

### Fixed-work AC wall time at 96 GB and 8 GB

The 96 GB AC baseline already contains five rounds for each mode using the same local DotH pack. Each round measured one 2,048-token prompt with 128 generated tokens, then four simultaneous requests of the same size. For this historical fixed workload the server had three lanes, so the four-request wall time includes queueing. Total time runs from dispatch through the final stream marker. The raw baseline contains zero cached tokens on every measured request. [96 GB run data](N1X_QWEN38_RUNS.csv)

| Mode | Clients | 96 GB median wall s (range) | 8 GB median wall s (range) | Change in median |
|---|---:|---:|---:|---:|
| Plain | 1 | 5.723 (5.599–5.873) | 6.837 (6.657–7.645) | +19.46% |
| Plain | 4 | 15.198 (15.009–15.991) | 17.986 (17.389–18.671) | +18.35% |
| DotH MTP | 1 | 3.463 (3.212–4.293) | 3.780 (3.492–4.727) | +9.15% |
| DotH MTP | 4 | 11.735 (11.037–12.506) | 12.848 (11.893–13.590) | +9.48% |

All 20 paired wall-time observations took longer at 8 GB. All 50 post-reboot responses matched the corresponding baseline text exactly. Each request used the same chat prompt and generation settings, reported zero cached input tokens and generated 128 tokens. Both timed servers had three lanes, a 65,536-token window and token tracing enabled. The four-client timer includes the fourth request waiting for a lane. [Paired round times](N1X_8GB_AC_WALL.csv)

| Mode | Median process dedicated / shared GiB at 96 GB | Median process dedicated / shared GiB at 8 GB | Median C1 decode tok/s, 96 GB → 8 GB | Median C1 first-content ms, 96 GB → 8 GB |
|---|---:|---:|---:|---:|
| Plain | 85.32 / 0.13 | 7.34 / 76.38 | 28.79 → 24.02 | 1,297 → 1,535 |
| DotH MTP | 86.31 / 0.13 | 7.51 / 79.09 | 58.92 → 50.41 | 1,336 → 1,275 |

The timed windows ran on AC under Windows Balanced. Median observed SM clocks went from 2,184 to 2,327 MHz for plain and from 2,119 to 2,190 MHz for DotH. The trials used one laptop, five rounds per mode and one carveout change. The 96 GB AC runs used engine commit `3f81241c`, the 8 GB runs used `f6f0b965`, and both used CUDA kernel build `3a4cc17a1be80264`. These timings measure the observed configuration difference. A controlled attribution to memory placement alone would require repeating both settings with the same executable. [Timestamped process memory](N1X_CARVEOUT_AC_MEMORY.csv)

To reproduce the AC comparison, use a fresh server for each mode and the same five timed rounds. Confirm the startup log reports `ctx=65536 batch=3` and the expected `spec=plain` or `spec=mtp`. The benchmark checks AC before and after each round. Sample the Windows GPU Process Memory dedicated and shared counters for the engine PID during each timed window.

Start the plain server with `scripts/run_n1x.ps1 -Model DotH -Profile Benchmark -DisableMtp -DumpTokens -Port 9123`. Run the first client command below. Stop that server, start the DotH server with `scripts/run_n1x.ps1 -Model DotH -Profile Benchmark -DumpTokens -Port 9123`, then run the second and third commands.

```powershell
pwsh -NoProfile -File scripts/bench_n1x.ps1 -Port 9123 -Suite Power -ExpectedPower AC -Repetitions 5 -OutputDirectory target/8gb-plain-ac
pwsh -NoProfile -File scripts/bench_n1x.ps1 -Port 9123 -Suite Power -ExpectedPower AC -Repetitions 5 -OutputDirectory target/8gb-mtp-ac
.\scripts\compare_n1x_ac_wall.ps1 -PlainDirectory target/8gb-plain-ac -MtpDirectory target/8gb-mtp-ac
```

## Reproduce

For the fixed-work scaling trial, use PowerShell 7 and one native server on AC. From the repository root, launch the measured configuration with the following command. Use `off` for the control in a fresh server after the first one exits.

```powershell
$env:PATH = "$env:CUDA_PATH\bin\arm64;$env:CUDA_PATH\bin;$env:PATH"
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Force target/n1x-cuda-cache).FullName
$env:CUDA_CACHE_MAXSIZE = '2147483648'
$model = Join-Path $env:USERPROFILE 'models/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP'
& .\target\aarch64-pc-windows-msvc\release\gb10_inference.exe --model-dir $model `
    --server --host 127.0.0.1 --port 9125 --max-batch 4 --max-seq-len 65536 --max-tokens 128 `
    --prefix-cache off --prefix-ckpt-mem-gb 0 --ple-ram ssd --gpu-wait block `
    --fp4l-mtp-sidecar auto --graph-precapture on --no-update-check
```

Run the client in a second window, giving each server configuration a fresh output directory.

```powershell
pwsh -NoProfile -File scripts/bench_n1x_scaling.ps1 -Port 9125 -ExpectedPower AC -OutputDirectory target/scaling-on
```

Build the engine from the repository root and collect the matrix from a fresh output directory with the GPU free. PowerShell 7 runs the streaming client and launches one server at a time. The GPU memory reserve and host memory watchdog stay enabled.

```powershell
.\scripts\build_n1x.cmd
pwsh -NoProfile -File scripts/measure_n1x_context.ps1 -OutputDirectory target/context-matrix
```

For the post-reboot comparison, keep the existing release binary and run the second command with `-OutputDirectory target/context-8gb`. The sweep records its executable digest, admission outcomes, effective server configuration, full request/response data, per-stream usage and timing, and group results. Use `-Clients 4` to repeat one width. Run `scripts/inspect_n1x_runtime.ps1 -EnginePid <pid> -OutFile <path.json>` while a model is loaded to inspect the actual DLL paths, PE machine and CPU sets. Run `scripts/test_n1x.ps1 -SkipBuild -StageRuntime` with the GPU free to test the release binary from a staging directory with a space and a Unicode character, a restricted runtime PATH and the local pack.

### Resuming the concurrent-client matrix

#### Eight-lane DFlash2 sweep

On 2026-12-13, the updated native Windows ARM64 release completed all twelve cells on one eight-lane server with a 65,536-position window, a 6 GiB lazy KV pool, prefix caching off, DFlash2, 1,024-row prefills and two interleaved decode steps. Each client generated 128 tokens and recalled its own key. A subsequent uncached short request completed. These are single-run measurements.

| Context | Clients | Maximum time to first content (s) | Maximum content-event gap (s) | Aggregate output tokens/s |
|---:|---:|---:|---:|---:|
| 4,096 | 2 | 6.77 | 0.90 | 20.21 |
| 4,096 | 4 | 14.08 | 1.69 | 25.15 |
| 4,096 | 8 | 27.72 | 1.56 | 27.00 |
| 16,384 | 2 | 27.33 | 0.89 | 8.23 |
| 16,384 | 4 | 57.47 | 1.63 | 8.34 |
| 16,384 | 8 | 116.60 | 1.65 | 8.48 |
| 32,768 | 2 | 55.05 | 1.29 | 4.30 |
| 32,768 | 4 | 114.19 | 1.12 | 4.33 |
| 32,768 | 8 | 222.30 | 0.97 | 4.51 |
| 65,536 | 2 | 105.90 | 1.25 | 2.34 |
| 65,536 | 4 | 215.83 | 1.05 | 2.34 |
| 65,536 | 8 | 446.95 | 1.30 | 2.26 |

The first-content measurement includes queue time. The event gap excludes the initial wait and is measured between content events on the same stream. Aggregate throughput divides all output tokens by group wall time, including prefills.

The matrix predates the partial down projection. A repeat of the eight-client 16K cell with that optimization and updated queue handling matched all eight earlier response texts and keys. It took 121.79 s, or 8.41 aggregate output tokens/s. The last first-content event came at 118.70 s and the longest event gap was 1.86 s. This repeat showed no throughput improvement over the earlier 8.48 tokens/s.

#### Adaptive prefill comparison

On the same date, a second server used the same eight-lane configuration with `--prefill-slice-ms 250`. The following single-run results compare its timing with the fixed-grid sweep above. Each response recalled its own key, and all 28 response texts matched their fixed-grid counterparts. The comparison checks text, not token IDs. A separate test passed active-client greedy replay during a cancelled joining prefill, speculative acceptance and rejection, and long-to-short replay. Adaptive chunking was confirmed in the server log.

| Context | Clients | Maximum first-content time, fixed / adaptive (s) | Maximum event gap, fixed / adaptive (s) | Aggregate output tokens/s, fixed / adaptive |
|---:|---:|---:|---:|---:|
| 4,096 | 2 | 6.77 / 16.03 | 0.90 / 0.66 | 20.21 / 11.27 |
| 4,096 | 4 | 14.08 / 38.41 | 1.69 / 0.69 | 25.15 / 11.75 |
| 4,096 | 8 | 27.72 / 87.29 | 1.56 / 1.16 | 27.00 / 11.02 |
| 16,384 | 2 | 27.33 / 47.68 | 0.89 / 0.81 | 8.23 / 4.71 |
| 16,384 | 4 | 57.47 / 105.33 | 1.63 / 0.75 | 8.34 / 4.62 |
| 16,384 | 8 | 116.60 / 206.91 | 1.65 / 0.75 | 8.48 / 4.81 |

At this target, shorter pauses for already streaming clients came with substantially longer waits for the last client and lower group throughput. The option remains disabled by default. Other targets and longer adaptive contexts were not measured in this comparison.

A third server repeated those six cells with a 500 ms target and the same configuration. All 28 responses recalled their keys and matched the fixed-grid response texts. These are single runs.

| Context | Clients | Maximum first-content time (s) | Maximum event gap (s) | Aggregate output tokens/s |
|---:|---:|---:|---:|---:|
| 4,096 | 2 | 8.05 | 0.60 | 18.57 |
| 4,096 | 4 | 19.84 | 0.97 | 21.72 |
| 4,096 | 8 | 46.89 | 0.81 | 20.40 |
| 16,384 | 2 | 30.98 | 0.59 | 7.01 |
| 16,384 | 4 | 70.44 | 0.79 | 6.83 |
| 16,384 | 8 | 141.71 | 0.55 | 7.02 |
| 32,768 | 2 | 56.33 | 0.63 | 4.17 |
| 32,768 | 4 | 115.52 | 0.54 | 4.22 |
| 32,768 | 8 | 234.38 | 0.56 | 4.29 |
| 65,536 | 2 | 103.37 | 0.53 | 2.38 |
| 65,536 | 4 | 216.00 | 0.56 | 2.33 |
| 65,536 | 8 | 593.28 | 0.75 | 1.71 |

At 4K and 16K, the 500 ms target retained more group throughput than 250 ms. Across the measured cells it had shorter maximum observed event gaps than the fixed grid, while first-content waits generally increased. The target is elapsed prefill-chunk time, rather than a bound on streaming gaps.

The 32K and 64K cells were collected in a later server session with the GPU boost setting enabled. A single clock sample during that session reported 1,898 MHz in P0. The earlier fixed-grid sweep did not record a matching clock sample, so clock effects cannot be separated from the scheduling comparison. All 28 long-context response texts matched the fixed-grid files and all clients recalled their keys. The 250 ms target was measured only at 4K and 16K.

For the eight-client 16K runs, the individual measurements show the spread behind those aggregate results. Client labels follow request launch order. Decode rate is each client's output tokens after its first content event divided by the remaining stream duration, including pauses while other prompts prefill.

| Client | First content, fixed / 500 ms (s) | Longest event gap, fixed / 500 ms (s) | Decode rate, fixed / 500 ms (tokens/s) |
|---:|---:|---:|---:|
| 0 | 12.81 / 12.66 | 1.56 / 0.55 | 2.59 / 6.10 |
| 1 | 27.05 / 34.25 | 1.60 / 0.54 | 3.75 / 11.05 |
| 2 | 42.22 / 52.64 | 1.59 / 0.55 | 3.83 / 10.56 |
| 3 | 56.94 / 69.74 | 1.64 / 0.55 | 3.55 / 11.49 |
| 4 | 72.35 / 87.85 | 1.65 / 0.55 | 2.82 / 11.96 |
| 5 | 86.98 / 105.73 | 1.56 / 0.55 | 3.96 / 11.90 |
| 6 | 101.65 / 123.58 | 0.99 / 0.55 | 6.94 / 11.44 |
| 7 | 116.60 / 141.71 | 0.18 / 0.11 | 30.82 / 30.12 |

These equal-sized simultaneous requests measure a particular queue and do not establish a general starvation bound. Admission uses the configured scheduler's aging policy. In this DFlash2 configuration, each admitted prompt's prefill runs before another waiting prompt is admitted, while interleaving gives already decoding clients steps between chunks. Packed prefill is unavailable when DFlash2 is active.

#### A short request arriving during a long prefill

The [mixed-arrival benchmark](../scripts/bench_n1x_arrival.py) sends a short request after the server reports at least 1,024 positions of a long prompt in use. Three runs on the same eight-lane DFlash2 configuration used a 16,425-token long prompt, 128 output tokens per request and prefix caching off. The short request's greedy text matched its standalone response in every run, and the long request recalled its key.

| Run | Long prefill position observed | Short first content alone (ms) | Short first content after arrival (ms) | Long first content (ms) |
|---:|---:|---:|---:|---:|
| 1 | 1,024 | 341 | 11,376 | 11,862 |
| 2 | 1,024 | 226 | 11,508 | 11,978 |
| 3 | 1,024 | 216 | 11,540 | 11,978 |

The short request waited for the current long prefill to finish before admission. These three repetitions cover one arrival point and one pair of prompts. The benchmark connects to an already running server and writes responses and timings to a new JSON file.

```powershell
python scripts/bench_n1x_arrival.py --port 9123 --output target/arrival.json
```

When multiple long requests were already waiting, requests arriving during one admission were formerly left in the receiver until the existing admission batch finished. With lane reservation off, the single-box scheduler now drains those arrivals after each admission so its configured policy can include them in the next choice. In a three-long-request probe with a short request arriving during the second prefill, the earlier executable produced first content at 40.50 s for the third long request and 40.81 s for the short request, measured from the first launch. The updated executable produced first content at 26.85 s for the short request and 44.07 s for the third long request. A repeat of the updated run passed as well. Every long request recalled its key. With `--scheduler fifo`, a separate run preserved order, with the third long request at 45.02 s and the short request at 45.28 s. This is a single workload, and the short request still waits for the prefill already running.

The regression probe requires a dedicated server with the default Kelly-Stall policy, at least four lanes, a context window of at least 16,500 positions, and prefix caching off.

```powershell
python scripts/test_n1x_queue.py --port 9123
```

#### Optional admission between chunks

With `--prefill-short-max 128`, the single-GPU scheduler has a budget of 128 additional prompt tokens at each non-final chunk boundary. At configured widths below 2,048 it can admit one queued text request. At widths of 2,048 or more it can admit up to two requests sharing that budget. The scheduler checks the Kelly-Stall ranking before each admission, so an older request that wins the queue decision keeps its place. Each prompt must fit one chunk and have a free lane. The total admitted prompt length must be shorter than the remaining prefill. The setting accepts 0–512 and defaults to 0.

The option requires interleaving, at least two lanes, text prompts, prefix caching off, lane reservation off and packed prefill off. FIFO and tensor-parallel serving keep their normal admission order. The long request keeps its KV pages, recurrent state and DFlash2 ring. The scheduler saves and restores the long request's head-fill carry and runs the short request with the pack MTP head when speculation is available. The short request cannot admit more work recursively.

For a dedicated eight-lane server with `--prefill-interleave 2 --prefill-short-max 128 --dump-tokens`, the following test checks first-content order, cancellation, replay and exact token IDs. Pass the server log containing the generated IDs. Use a new output file each time.

```powershell
python scripts/bench_n1x_arrival.py --port 9123 --expect early --cancel-long --burst 7 --token-log target/server.log --output target/arrival-early.json
```

On 2026-12-13, the 34-token Rust prompt arrived after the server reported 1,024 rows of the 16,425-token inventory prompt. Each request generated 128 tokens. With early admission, the three short waits were 891, 905 and 904 ms. The short client still shared GPU time with the long prompt after it began streaming.

In a separate burst, all seven distinct short requests produced text before the long prompt's first content at 15.35 s. In order of first response, their waits were 0.86, 1.90, 2.95, 4.15, 5.35, 6.35 and 7.41 s. A cancellation test disconnected the long client after the short client had started receiving text. The short client completed and the long prompt was replayed. All 16 generated sequences in the paired runs, cancellation test and burst matched their standalone token IDs. The eight thinking-enabled quality checks also passed and matched the previous release's 998 generated IDs.

After a power-source change, two fresh servers ran the same release (source build `73395d3b1ac32d50`), first with the default and then with `--prefill-short-max 128`. Both used eight lanes, DFlash2, a 6 GiB lazy KV pool, prefix caching off, 1,024-token chunks and two interleaved steps. The table gives medians of three paired-request runs per server. The short client starts after 1,024 positions of the long prompt are in use. Each client's times start at its own submission. The pair's rate divides 256 output tokens by the elapsed time from the first submission until both streams finish.

| Metric | Default | Early admission |
|---|---:|---:|
| Short first content | 10.36 s | 0.85 s |
| Short completion | 13.03 s | 11.89 s |
| Long first content | 10.85 s | 12.52 s |
| Both complete | 13.98 s | 15.94 s |
| Aggregate output tokens/s | 18.32 | 16.06 |
| Median SM clock at ≥90% GPU use | 2,327 MHz | 2,346 MHz |

GPU sampling ran every two seconds, with 24 samples at ≥90% utilization per server. All six paired response traces matched across settings, including all 768 generated token IDs. A separate FIFO check with the option requested preserved order for both a pair and a backlog of three long requests. Early admission reduced short first-content latency by 92% on this pair, with 12% lower aggregate output throughput. Keep the default for throughput-oriented workloads. To reproduce the pair alone, run the command above without `--cancel-long --burst 7`, using `--expect queued` for the default server and `--expect early` for the second server.

#### Wider prefill chunks with early admission

The Coding and Concurrent profiles accept overrides for `--prefill-chunk` and `--prefill-interleave` in `-EngineArgs`. Their defaults remain 1,024 rows and two decode steps. Two local reports motivated testing larger chunks on N1X. They used different workloads, so the rates below come from this engine alone.

- `Infernix-rtx-spark-n1x/bench/n1x/20261123-worker-tuning.md` at `018283f23`
- `n1x-ai/wiki/Historical-profile-comparison.md` at `0dd3ba7`

When early admission is enabled and a fresh text prompt starts with no active decodes, the scheduler splits the first full chunk if the planned grid has at least three chunks and the chunk size is at least 2,048. At 2,048 rows this produces two 1,024-row batches before returning to 2,048. It costs one extra pass and preserves all later boundaries. Requests that arrive later can wait for a full wide batch. Active decodes, prefix checkpoints and tensor-parallel runs retain their existing schedules.

On 2026-12-13 the 96 GB N1X ran the same uncached 16,425-token inventory and 34-token Rust prompts with 128 generated tokens each. Both clients used greedy decoding. The table shows medians of three pairs per configuration with early admission enabled. The fixed 2,048-row comparison used the earlier scheduler, so the short request arrived one batch later in the prompt.

| Schedule | Observed arrival (rows) | Short first content (s) | Long first content (s) | Pair wall time (s) | Aggregate output tok/s |
|---|---:|---:|---:|---:|---:|
| Fixed 1,024 | 1,024 | 0.844 | 12.60 | 16.01 | 15.99 |
| Fixed 2,048 | 2,048 | 1.281 | 10.56 | 13.20 | 19.39 |
| Two opening batches of 1,024, then 2,048 | 1,024 | 0.819 | 10.73 | 13.27 | 19.30 |

The revised schedule improved this pair's throughput by 21% over fixed 1,024. In a separate burst the seventh short client waited 10.12 s versus 7.28 s at fixed 1,024. Use the smaller chunks when prompt arrivals are frequent. All seven requests produced text before the long prompt. The revised release also passed cancellation, replay, queue ordering and all eight thinking-mode quality cases with 998 matching generated tokens.

For arrivals after 8,192 rows the median short wait rose from 0.834 to 1.684 s and throughput rose from 16.39 to 16.99 tok/s. All 1,536 paired token IDs across both arrival points matched between releases. The engine logged thermal pacing during sustained tests. Treat small differences as provisional.

The 4K ContextLimit tests used 3,936 prompt tokens and 128 output tokens per client. They ran in four, eight, then four client groups. These prompts fit in two 2,048-row batches, so this comparison measures chunk width alone. All 16 full replies matched across releases and each client recalled its own key. Longer pauses between content events are the main cost for interactive clients.

| Clients | Fixed 1,024 tok/s | Wider schedule tok/s | Longest gap at 1,024 (s) | Longest gap at 2,048 (s) |
|---|---:|---:|---:|---:|
| 4 (first) | 25.27 | 27.50 | 1.45 | 2.72 |
| 8 | 27.68 | 31.08 | 1.53 | 3.62 |
| 4 (repeat) | 28.30 | 31.30 | 1.32 | 2.60 |

The fixed 1,024 control used source build `73395d3b1ac32d50` and the revised schedule used `59598a3c30c62a96`. Both used kernel build `e46cd0a11b63bd5e`. To reproduce the eight-lane comparison, run the following on a dedicated server, first with `$rows = 1024`, then with `$rows = 2048`. Restart between configurations.

```powershell
$rows = 1024
$extra = @('--max-seq-len','65536','--kv-pool-gb','6','--prefill-chunk',"$rows",'--prefill-short-max','128')
./scripts/run_qwen38fn.ps1 -Model DotH -DFlash2 -Profile Coding -Port 9123 -DumpTokens -EngineArgs $extra *> "target/serve-$rows.log"
```

In another terminal, run each command against its corresponding server. To test later arrivals, add `--arrival-after 8192` and choose a new output path. The benchmark records the observed row count and divides both clients' generated tokens by wall time from the long request's start through the last completion.

```powershell
python scripts/bench_n1x_arrival.py --port 9123 --expect early --token-log target/serve-1024.log --output target/pair-1024.json
python scripts/bench_n1x_arrival.py --port 9123 --expect early --token-log target/serve-2048.log --reference target/pair-1024.json --output target/pair-2048.json
```

#### Streaming between consecutive wide prefills

With early admission enabled, a text prompt longer than the configured chunk size can leave active clients waiting through its last batch and the first batch of the next prompt. Starting with source build `b8d3aed0a03d4af3`, the scheduler runs one normal decode step between these admissions when the configured chunk size is at least 2,048. A queued request within the short prompt limit can still join immediately if the scheduling policy selects it. The existing interleave hooks within each prefill are unchanged.

The comparison uses the eight-lane settings above with `--prefill-chunk 2048 --prefill-interleave 2 --prefill-short-max 128` on both releases. Each server ran the 4K ContextLimit workload with four, eight, four and eight clients in sequence. The longest gap is the largest interval between successive content events on any one stream, excluding its initial wait. Aggregate output throughput includes all initial waits.

On 2026-12-13 the previous build (`59598a3c30c62a96`) and the revised build used the same kernel image (`e46cd0a11b63bd5e`). Neither server reported thermal pacing. These fresh runs use a different warmup sequence from the earlier chunk width comparison.

| Clients | Previous tok/s | Revised tok/s | Previous longest gap (s) | Revised longest gap (s) |
|---|---:|---:|---:|---:|
| 4 | 27.08 | 26.59 | 2.57 | 1.48 |
| 8 | 33.73 | 32.88 | 2.47 | 1.39 |
| 4 (repeat) | 30.93 | 31.64 | 2.83 | 1.39 |
| 8 (repeat) | 34.51 | 34.61 | 2.66 | 1.36 |

Across the four runs, the longest gap fell 48% and the number of gaps above two seconds fell from 48 to zero. Dividing 3,072 output tokens by total group wall time gave 32.17 tok/s before and 31.94 tok/s after the change. All 24 replies matched by lane and each group's generated token sequences matched the reference. Queue ordering, cancellation, replay and all eight thinking-mode quality cases also passed. These runs cover concurrent long prompts. A burst of short arrivals during one long prefill still depends on the chunk width.

To compare individual replies, run the first command on the reference server and the second on the candidate with the same settings. Use fresh directories. The benchmark checks each lane's prompt and full output text and writes `aggregate_e2e_tps`, `max_event_gap_ms` and any mismatched lane numbers to `group.json`.

```powershell
./scripts/bench_n1x.ps1 -Port 9123 -Suite ContextLimit -Clients 8 -ContextTokens 4096 -OutputDirectory target/stream-base
./scripts/bench_n1x.ps1 -Port 9123 -Suite ContextLimit -Clients 8 -ContextTokens 4096 -OutputDirectory target/stream-new -ReferenceDirectory target/stream-base
```

#### Two short admissions per wide chunk

On 2026-12-13, seven 33-token prompts arrived after the first 1,024 rows of the 16,425-token inventory prompt. The server used the eight-lane settings above and a 128-token admission budget. The earlier scheduler (`b8d3aed0a03d4af3`) admitted one short request per boundary. The revised scheduler saved the suspended prompt's carry once, admitted up to two short requests and restored the carry before resuming. Each short client generated 64 tokens and the inventory client generated 128.

| Median over three bursts | One admission | Up to two |
|---|---:|---:|
| First short client to receive content | 0.82 s | 0.82 s |
| Fourth short client to receive content | 5.37 s | 2.64 s |
| Last short client to receive content | 10.03 s | 5.86 s |
| Inventory client first content | 12.35 s | 11.97 s |
| Longest gap between content events | 1.52 s | 1.66 s |
| Group wall time | 17.67 s | 16.24 s |
| Aggregate output tokens/s | 32.60 | 35.47 |

All 576 generated token IDs per burst matched the control on each repetition. Both runs passed cancellation and replay. Neither server reported thermal pacing. The benefit depends on two waiting prompts fitting the shared token budget and having two free lanes. A single short client still uses one admission.

Run the following on each dedicated server with token logging enabled. Change the log and output paths for the second run and add `--reference target/burst-base.json` to compare token IDs.

```powershell
python scripts/bench_n1x_arrival.py --port 9123 --expect early --repetitions 1 --cancel-long --burst 7 --burst-repetitions 3 --token-log target/serve-base.log --output target/burst-base.json
```

#### Cancellation and prefix replay

The [reuse test](../scripts/test_n1x_reuse.py) disconnects a joining client during its long prefill and checks that the active client still generates its standalone greedy answer. It requires the cancellation counter to advance, at least one interleaved step, both accepted and rejected draft tokens, and an unchanged short reply after a completed long request.

Run the first command on a dedicated server with prefix caching off. Restart with the same model and settings and `--prefix-cache on` for the second command. The reference path must be new. The second run requires a prefix hit and compares the full follow-up request, prompt length and greedy response text with the uncached reference.

```powershell
python scripts/test_n1x_reuse.py --port 9123 --save-reference target/reuse-reference.json
# Restart with prefix caching enabled.
python scripts/test_n1x_reuse.py --port 9123 --prefix --reference target/reuse-reference.json
```

Both runs passed on the partial-tile release with eight lanes, lazy KV and DFlash2. With prefix caching off, 176 of 520 speculative tokens were accepted during the cancellation test. With it on, 177 of 513 were accepted. The follow-up reused 37 of 186 prompt tokens and produced the same 128-token response text as the uncached reference.

#### Running the matrix

For an already running server, `scripts/bench_n1x_matrix.ps1` measures 2, 4 and 8 concurrent clients at 4K, 16K, 32K and 64K positions. Use one output directory per server configuration. Rerunning the command reuses completed cells and keeps partial stream records in their original directories. Add `-SummaryOnly` to rebuild the summary from completed cells offline.

```powershell
pwsh -NoProfile -File scripts/bench_n1x_matrix.ps1 -Port 9123 -OutputDirectory target/matrix-base
pwsh -NoProfile -File scripts/bench_n1x_matrix.ps1 -OutputDirectory target/matrix-base -SummaryOnly
```

The baseline stream records recovered from the interrupted sweep give the following results. Each client generated 128 tokens and recalled its own key. The gap measures time between consecutive content events on one stream, and excludes the initial wait. Aggregate throughput includes that initial wait.

| Positions per client | Clients | Longest time to first content (s) | Longest event gap (s) | Aggregate output tokens/s |
|---:|---:|---:|---:|---:|
| 4,096 | 2 | 8.23 | 1.10 | 17.79 |
| 4,096 | 4 | 16.22 | 1.79 | 22.05 |
| 4,096 | 8 | 33.69 | 2.57 | 22.71 |
| 16,384 | 2 | 32.45 | 1.57 | 7.01 |

### Longer single-client prompts on N1X

Release `d973c91`, Interactive profile, one cold request per size per mode,
512 sampled tokens, 64K followed by 128K on each server. Use
`scripts/bench_n1x_fixed.py --sampled --cells 1x65536 1x131072` with
`--port`, `--output` and `--token-log` on fresh servers with `-DumpTokens`.
Run plain decoding (`--mtp off --lane-pack off --fp4l-mtp-sidecar off`,
omit draft options) first and pass that
JSON as `--reference` for DFlash2 k=3 with `--spec-sampling replay`.

| Target | Mode | First content (s) | Decode tok/s | Output tok/s including prompt |
|---|---|---:|---:|---:|
| 64K | Plain | 35.79 | 24.46 | 9.03 |
| 64K | Replay | 38.34 | 30.58 | 9.30 |
| 128K | Plain | 74.17 | 25.87 | 5.45 |
| 128K | Replay | 85.32 | 32.77 | 5.07 |

Both prompt hashes, generated texts and all 1,024 output token IDs matched.
This checks seeded reproducibility. The fixed-length task does not score
answer correctness. Both servers logged thermal pacing during the 128K test.
Replay saved about four seconds of decode per request, which covered the extra
initial wait at 64K only. Repeat with controlled temperatures before choosing
a cold-prompt policy from these timings.

### Long Rust conversation

On the same release, run `scripts/bench_n1x_coding.py --long-source` with
`--port`, `--output` and `--token-log` on a fresh Interactive server with
`-DumpTokens` and `--spec-sampling replay`. Disable prefix caching for the
reference, then restart with caching on and add `--expect-reuse --reference
<uncached.json>` to the benchmark. The questions use greedy decoding. For
comparisons across revisions, pass the same seven-file snapshot of
`src/exl3_serve` via `--source-dir` to both runs.

| Turn | Prompt tokens | Reused | First content without reuse (s) | First content with reuse (s) |
|---|---:|---:|---:|---:|
| 1 | 74,758 | 0 | 62.959 | 63.828 |
| 2 | 74,826 | 74,757 | 49.078 | 0.368 |
| 3 | 74,968 | 74,825 | 51.253 | 0.460 |

All three integer arrays were correct in both runs. The prompts, token IDs
and answer text matched across configurations. The two follow-ups together
took 1.725 seconds through completion with reuse versus 101.241 seconds
without. The uncached run logged thermal pacing. This single conversation
checks prompt-end reuse on an uninterrupted lane. Eviction, edits to the
original source and concurrent clients remain separate workloads.

### DFlash2 sliding-window priming

The local draft model has a 2,048-position ring. One 4,096-row prefill
launch previously gave two writers the same destination for every ring
position. Project only the newest 2,048 captured rows in a wide chunk,
including the corresponding absolute positions for RoPE. For a solo prefill
with no queue, skip whole chunks when at least one full ring of newer rows
will follow. This leaves the target model's context and attention unchanged.

Run the CPU regression with `rustc --edition=2021 --test
src/dflash2/round/prime.rs -o target/test_df2_prime.exe` and then execute
that binary. It compares the final ring against sequential writes for 147
combinations of starting position, width and length.

Single cold `--sampled --cells 1x131072` request per fresh Interactive
server, k=3 replay, using the same plain reference as above.

| Release | Chunk | First content (s) | Decode tok/s | Output tok/s including prompt |
|---|---:|---:|---:|---:|
| Before | 3,072 | 81.334 | 30.76 | 5.23 |
| Before | 4,096 | 78.174 | 31.09 | 5.41 |
| Live suffix | 4,096 | 74.813 | 31.29 | 5.62 |

All three matched the plain prompt, text and 512 output IDs. Both 4,096-row
runs accepted 241 DFlash2 tokens with zero MTP fallbacks. Thermal pacing
messages fell from four to one, so the 3.36 s first-content difference is
an observation from one pair of runs, with temperature as a confounder.

The seven-file Rust test used a snapshot from `1741f33`. All three graded
answers and token traces matched the uncached reference. First content took
62.023 s, 0.366 s and 0.461 s with prefix reuse enabled. Eight simultaneous
4K prompts reached 57.87 aggregate output tok/s including prefill and matched
all 4,096 plain token IDs. This is essentially flat against the previous
57.98 tok/s run.

### Capturing only the live DFlash2 rows

The single-GPU EXL3 scheduler now passes the live row count to the target
forward pass. For a solo prompt with no admission queue, each chunk captures
only the part that overlaps the final draft window. With active decodes or
a queue, every chunk preserves its own newest window. Full target attention
still runs on every prompt row. Tensor-parallel ranks retain full capture
to keep collective calls aligned.

A cold 131,072-token prompt has 131,071 prefill rows before the seam token.
At five taps, 2,560 hidden values and two bytes per value, capturing 2,048
rows instead saves about 3.30 GB of logical writes to the draft buffer.
This is a layout calculation, not a hardware memory counter. The CPU test
also checks the interleaved ring after each chunk and the total number of
rows captured across each solo prompt.

Using the same Interactive k=3 replay setup as the preceding section,
compare with release `a631e3d` on fresh servers. First content on the 128K
request changed from 74.813 to 74.489 s, with 5.617 to 5.630 output tok/s
including prefill. The 512 IDs matched plain decoding. Both runs accepted
241 draft tokens in 199 rounds. On Rust sources pinned to `1741f33`, all
three answers and traces matched with first content at 61.798, 0.351 and
0.450 s. Both coding runs accepted 48 draft tokens in 16 rounds. These are
single observations with thermal pacing, too close to establish a speedup.

At eight simultaneous 4K prompts, all 4,096 IDs matched plain decoding.
Aggregate throughput moved from 57.87 to 57.52 tok/s. Each run recorded
only one DFlash2 round, so this workload mainly checks the shared serving
path. No multi-GPU measurements were taken.

### Sparse attention merge on N1X

The WP18 merge selects the top scoring blocks and emits them in ascending
position order. For each group of at most 1,024 entries it packs the counts
above and equal to the cutoff into two 16-bit halves. Two warp reductions
give the totals and the counts before each warp. Neither half can overflow.
The first tile skips the count of eligible entries because all are eligible.
The scorer, cutoff, tie order and output layout are unchanged.

Use the optimized release with `--probe-exl3-binv --binv-section wp18
--model-dir <model-directory> --no-update-check`. The synthetic section
now runs without opening an EXL3 pack. On N1X, 60 cases matched the
full-matrix implementation across 1,058,302,860 scores and 86,892 sparse
rows, including 901 sampled boundary ties. All 2,609 PTX entry signatures
matched across 25 modules.

A separate CUDA event comparison against the merge from `351de73` used
256 rows, 512 threads and four 8,192-block tiles at position 130,816.
Each path ran 120 times per score pattern. All 18 combinations of six
positions and three score patterns matched. These times cover only merge
and ordered emission, excluding scoring, attention and model inference.

| Scores at 128K | Previous (µs) | Packed counts (µs) |
|---|---:|---:|
| Random | 407.25 | 366.47 |
| Seven distinct values | 248.02 | 223.44 |
| All zero | 248.36 | 212.67 |

In the Interactive k=3 replay run at 128K, first content changed from
74.489 to 74.366 s and output throughput including prefill from 5.630 to
5.641 tok/s. All 512 output IDs matched plain decoding. Both runs logged
thermal pacing and accepted 241 draft tokens (199 versus 200 rounds).
A separate pre-change run with `--wp18-rows 1024` measured 74.628 s, so
the row group remains 256. These small single-run differences provide
insufficient evidence for an end-to-end speedup. The pinned Rust conversation
matched all three reference answers and traces at 61.366, 0.365 and 0.464 s
to first content.

### Eager prefill stage timings

Add `--exl3-prefill-profile` to an EXL3 or FP4-Local server to print a
`[prefill-ms]` line per eager chunk. Exclude startup warmups before
`SERVING`. Each field sums CUDA event intervals on the forward stream
over all layers of that chunk. The profiler reads events after the normal
chunk synchronization. It is off by default and skips graph capture.
Event placement can perturb timing. Stream idle time, host stalls and
waits on other streams can be included. The total excludes time outside
the forward pass, including draft priming and between-chunk scheduling.

- `norm` includes the hyper-connection projections, normalization and mixing.
- `gdn_in`, `gdn_core` and `gdn_out` split the recurrent mixer.
- `qkv` and `attn_out` are projections. For single-segment prefill, sum
  `attn`, `qsa_index`, `qsa_select` and `qsa_gather` for the attention
  body. The gather includes query staging and split combination. Packed
  passes report the whole attention body under `attn`.
- For FP4-Local experts, `route` includes tile construction, `gate_up`
  includes activation and `down` is the routed down projection. The
  remaining shared expert, combine and residual work falls under `moe_tail`.
  Other expert formats report the complete expert pass under `moe_tail`.
- `pacing` covers the in-pass thermal check. The governor can also wait
  outside the measured interval.

Interactive k=3 replay with a cold 128K prompt, 32 chunks and 512 sampled
output tokens. The first profiler build used one aggregate attention field.
The default attention body accounted for 22.89 of 73.71 stream seconds
(31.1%). Hyper-connections and normalization took 17.6%, routed gate/up
10.1%, routed down 6.5% and routing 1.0%. Attention averaged 590 ms per
chunk at starting positions 4,096 through 16,384 and 821 ms at 110,592
through 122,880.

| Attention | First content (s) | Output tok/s including prefill | Seeded result |
|---|---:|---:|---|
| Default Q8 | 74.479 | 5.64 | All 512 IDs matched plain |
| `--exl3-sel-tc on` | 66.224 | 6.24 | First difference at token 90 |

Both requests had the same prompt hash. The Tensor Core gather uses f16
operands and a different summation order. The differing sampled continuation
does not establish a difference in task accuracy. Keep the default gather
when reproducing the reference sequence matters.

For the pinned Rust conversation, the detailed profiler measured 60.92 s
on the first prompt. The PLE embedding stage accounted for 22.07 s (36.2%),
sparse gather 10.04 s (16.5%), and sparse selection 1.10 s (1.8%).
First content took 61.495 s with default attention and 56.722 s with
Tensor Core attention. Both produced all three correct arrays and matched
the uncached greedy traces. These three questions do not establish general
quality equivalence for the alternate arithmetic.

### Prepare SSD embeddings while the current chunk runs

For coding clients on Windows ARM64 with FP4-Local weights and SSD
PLE storage, add `--n1x-ple-ahead`. For example, the tested setup used

```powershell
.\scripts\run_n1x.ps1 -Profile Interactive -EngineArgs @('--spec-sampling','replay','--n1x-ple-ahead')
```

This option is off by default. Instead of warming pages for the next
chunk and subsequently reading those pages again, a CPU worker gathers
and decodes its embeddings once during the current forward pass. A
4,096-row result occupies 20 MiB of host storage. The scheduler compares
the entire predicted sequence of three-token histories with the actual
one before copying into the pinned staging buffer. A mismatch, read
failure or unavailable worker falls back to the synchronous gather.
The live slot history advances only on the serving path. An already
started read can finish after cancellation. Fixed chunks can use preparation
while another lane decodes. Between-chunk admission, adaptive grids and
tensor parallelism keep the page warmup path.

For the pinned 74,758-token Rust request, stream time attributed to PLE
fell from 22.07 to 1.91 seconds. This measures the wait exposed to the
forward pass, excluding work hidden behind GPU execution. With profiling
enabled, first content changed from 61.495 to 42.528 seconds. With the
option enabled and profiling off, the same request took 42.872 seconds
to first content and the follow-ups took 0.416 and 0.430 seconds.

The less diverse 128K fixed prompt improved from 74.479 to 73.569 seconds
to first content. Both that prompt and a separate 16K prompt matched
all 512 plain sampled output IDs each. On the 16K run, `--ple-xcheck
--log-level debug` compared all 41,940,480 prefill f16 values with the
serial reader, including the partial final chunk. Zero differences.

A final control using the same release binary with profiling and preparation
both off measured 61.231 seconds to first content. Preparing rows reduced
that wait by 18.359 seconds (30.0%). All Rust runs used fresh servers and
matched the three graded reference answers and their token traces.
The page cache was not flushed between runs. No concurrent speedup is
inferred from the single-client measurement.

### Cancellation during SSD preparation

Each prefill range owns its planned histories and outstanding gather.
A disconnect detected at a chunk boundary drops the range before the
scheduler queues another read. A changed history also signals the worker.
In both cases, the serving thread continues without waiting for the worker.
Readers check cancellation between embedding rows. Already issued reads
can finish. This does not interrupt a GPU chunk in progress.

Run `scripts/bench_n1x_coding.py` with `--cancel-first --long-source
--expect-reuse` and the same `--source-dir`, `--reference`, `--port`,
`--output` and `--token-log` as the long Rust test. Use a fresh dedicated
Interactive server with `-DumpTokens` and engine arguments
`--n1x-ple-ahead --log-level debug --spec-sampling replay`. The test
waits for the first prepared chunk to be consumed before closing the
stream, then checks the server's cancellation report before grading.

On the N1X release, the server stopped at row 8,192 of 74,695. With
the sources pinned to `1741f33`, the next request reused zero rows and
produced first content in 41.180 s. Follow-ups reused 74,757 and 74,825
rows and started in 0.390 and 0.463 s. All three answers and token
traces matched the uncached reference.

Fresh servers ran `--sampled --cells 2x16384 8x4096` with k=3 replay.
All 5,120 IDs and the text and prompt hashes matched between settings.
The eight-client results also matched the prior plain reference.

| Workload | Preparation | Aggregate output tok/s | Last first content (s) | Longest event gap (s) |
|---|---|---:|---:|---:|
| 2 × 16K | Off | 23.57 | 20.145 | 1.380 |
| 2 × 16K | On | 24.10 | 19.978 | 1.400 |
| 8 × 4K | Off | 52.62 | 21.692 | 1.533 |
| 8 × 4K | On | 58.86 | 22.493 | 1.610 |

These are single runs with thermal pacing. A 4K request fits in one
4,096-row chunk and has no next chunk to prepare. The eight-client
difference cannot be attributed to embedding preparation.

### Comparing the December 8 short coding workload

`scripts/bench_n1x_short.ps1` preserves the archived Rust LRU prompt and
greedy non-streaming request settings. Start with a fresh server. The
default sequence submits one wave each at 1, 2, 4 and 8 clients. Rates
divide actual completion tokens by wave wall time, including queueing
and prefill. The 96-token cap is a throughput check and usually truncates
the requested implementation. It does not measure coding accuracy.

The December 14 rerun used the original PowerShell script and a release
built from `0d701e3` with the interleaved PLE change. PLE preparation was
off. Each client sent 712 tokens and generated 96. The historical Coding
configuration used 1,024-row prefill and prefix cache off. Interactive
used 4,096-row prefill, prefix cache on and k=3 replay.

| Release and settings | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Dec 8 Coding | 18.69 | 44.96 | 48.44 | 70.52 |
| Dec 14 Coding | 29.37 | 63.26 | 58.33 | 75.84 |
| Dec 14 Interactive | 30.23 | 61.33 | 58.78 | 81.01 |

The first eight-client wave generated 768 tokens in 10.89, 10.13 and
9.48 seconds respectively. Repeating it twice on Dec 14 yielded 80.35
and 81.11 tok/s with Coding. Interactive reached 148.73 and 146.99 tok/s
on the repeats, with 11,376 cached tokens across 16 repeated requests.
Keep these warm runs separate from the first wave.

The 58.86 tok/s result above used eight different 4K requests, streamed
sampled output with thinking enabled and 512 tokens per client. The wave
generated 4,096 tokens in 69.59 seconds. First content arrived between
2.34 and 22.49 seconds across clients. Prefill and decode overlapped.

A separate size check used one Interactive server with prefix caching off
and replay enabled. Run the default sequence followed by
`-Waves 8 -Rows 239` and then `-Waves 8 -Rows 239 -OutputTokens 512`.
All requests were greedy with thinking disabled and zero cached tokens.
The server logged thermal pacing during this series.

| Input per client | Output per client | Eight-client wall (s) | Aggregate output tok/s |
|---:|---:|---:|---:|
| 712 | 96 | 9.37 | 81.98 |
| 4,095 | 96 | 27.65 | 27.77 |
| 4,095 | 512 | 65.18 | 62.84 |

Longer replies spread the initial prompt cost over more output tokens.
The fixed 4K sampled benchmark uses different content and sampling settings.

### Preparing SSD embeddings while another client streams

Run `scripts/bench_n1x_coding.py --during-decode --long-source --expect-reuse`
with a pinned source directory, token log and output as above. Start on a
fresh Interactive server with replay and token dumps. Repeat on a fresh
server with `--n1x-ple-ahead` and pass the first run's JSON as `--reference`.
The first client streams 1,024 greedy tokens. Its first content triggers
the 74,758-token Rust request. The benchmark requires the first stream to
remain active through the second client's first content.

| Preparation | Rust first content (s) | Longest overlapping stream gap (s) | First client wall (s) |
|---|---:|---:|---:|
| Off | 72.466 | 3.189 | 79.474 |
| On | 53.404 | 2.437 | 60.448 |

Both runs used 37 prefill chunks with 2,048-row cap and two scheduler steps
between chunks. The sum of chunk times from `--sched-trace` fell from
64.45 to 45.39 seconds. Both runs logged thermal pacing. All 1,024 active
stream IDs matched, as did the three graded Rust answers and token traces.
The first stream used a predictable sequence of integers, so these timings
do not establish the same gain for two simultaneous coding agents.

### Reducing the first pause during a long prefill

With `--n1x-ple-ahead`, the first chunk still has to gather its own SSD
embeddings. In the preceding test that chunk took 2.057 s, followed by
1.182 and 1.165 s. For a cold prompt joining an active decode, split the
first full chunk in two when at least three chunks are planned and the
chunk width is at least 2,048. Resume the original grid at the second
boundary. This leaves solo prefill, resumed prefixes, checkpoint grids,
adaptive slicing and tensor parallelism unchanged.

The same pinned Rust workload and integer stream gave these results with
SSD preparation enabled. The 1,024-row trial set `--prefill-chunk 1024`
and `--prefill-interleave 1` to keep roughly the same number of decode
steps. The other runs used the Interactive profile with two steps.

| Rows per chunk | Rust first content (s) | Longest overlapping gap (s) | First client wall (s) |
|---|---:|---:|---:|
| 2,048 throughout | 53.404 | 2.437 | 60.448 |
| 1,024 throughout | 62.188 | 1.553 | 69.272 |
| 1,024 twice, then 2,048 | 53.377 | 1.548 | 60.308 |
| Same split, repeat | 54.996 | 1.592 | 61.742 |

Both split runs matched the 1,024 active token IDs and the three graded
Rust outputs token for token. Each logged thermal pacing. A separate
solo run started answering in 44.183 s and reused 74,757 and 74,825 rows
on follow-ups (0.399 and 0.465 s to first content).

### Reading the client rates

Both Python benchmarks report per-client effective prefill as uncached
input tokens divided by time to first streamed content. Queueing, other
clients' work and first-token generation count toward that time. For
example, the two split runs above delivered 1,401 and 1,359 input tok/s.
For a scheduler-only measurement, dividing 74,757 rows by the summed
prefill chunk times (45.274 and 46.822 s) gives 1,651 and 1,597 rows/s.

Decode uses output tokens after the first divided by the interval between
first and last content. Use the fixed 512-token workload for comparisons.
Short answers can arrive in bursts, and a single burst has no measurable
decode rate. End-to-end output throughput includes the entire request or
wave. The 58.86 tok/s eight-client run above had individual decode rates
of 8.00 to 10.86 tok/s. Clients started streaming at different times.
