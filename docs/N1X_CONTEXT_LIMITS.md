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

### Native decode kernel changes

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
