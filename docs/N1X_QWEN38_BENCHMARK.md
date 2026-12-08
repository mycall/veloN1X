# Qwen3.8 Flash-Next FP4-Local on RTX Spark N1X

The largest differences were workload-specific. On AC the laptop produced 88.4 tok/s on greedy code and 39.9 on sampled story with the DotH draft head active. The corresponding single-GB10 ledger entries were 40.7 and 35.0. GB10 led on the long-context cell. The tables below give the plain control, the power comparison and the evidence behind the 97 GiB CUDA memory test.

For native N1X capacity by client count, see the [C1/C2/C4/C8 context measurements and Windows release qualification](N1X_CONTEXT_LIMITS.md).

## Measurement conditions

December 8, 2026. The Windows runs used the native ARM64 release executable built from `3f81241c`, an RTX Spark N1X (PCI device `2E03`, 48 SMs), driver 621.47 and CUDA 13.5. Windows reported the Balanced power scheme. The benchmark used the local DotH directory at Hugging Face revision `7904531c3080aa486c51011d3d4161de1ad94e3f`. Its 843,843,256-byte sidecar has SHA-256 `3e268ee64627bde096323810914e75e1fafc64a0308ecc1e4f2d0b3a998baa25`. Both the plain and speculative cases used this directory. The local DotH tokenizer SHA-256 was `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` and the weight-map index SHA-256 was `5fa166bbb1cf25adda455117563efa72a2072272001f459eedece131ffc913e1`. The base directory was separately smoke-tested at revision `b9ce18a6887e18c089fdea8509a33e63429a3300`.

All ledger runs used one GPU, three resident lanes, a 65,536-token context limit, Q8 KV, SSD-backed PLE, prefix caching, blocking GPU waits and the pack's chat template with thinking disabled. The server allowed up to 512 generated tokens. The client set seed 6701 and used the workload-specific generation limit. The MTP case used the sidecar and the engine's default speculation and copy-span settings. The plain control disabled MTP and the sidecar. A writable CUDA JIT cache had a 2 GiB limit.

The upstream ledger identifies the pack family, topology, temperatures, concurrency and context lengths. The original request bodies and per-request traces for commits `abe245e5` and `d7adb4c5` were unavailable in this checkout. The native benchmark ships its own prompts. Prompt content, accepted speculative tokens, server revision, cache state and metric definitions all affect the comparison. The GB10 ledger supplies point estimates without dispersion. [GB10 performance ledger](PERFORMANCE.md#9-qwen38-flash-next-fp4-local-fp4l_fwd) · [Qwen setup and measurements](usage-guides/QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md)

## AC results against the published single-GB10 runs

| Workload and unit | GB10 Nov 30, MTP | N1X plain | N1X DotH MTP |
|---|---:|---:|---:|
| Greedy code, decode tok/s | 40.7 | 30.3 | 88.4 |
| Sampled code, decode tok/s | 37.0 | 29.5 | 77.6 |
| Sampled story, decode tok/s | 35.0 | 25.7 | 39.9 |
| Four clients, aggregate sustained tok/s | 88.4 | 44.1 | 74.0 |
| Four clients, aggregate end-to-end tok/s | 51.4 | 43.7 | 73.1 |
| 24K needle, prefill tok/s | 1,843 | 1,583 | 1,586 |
| 24K needle, decode tok/s | 62.4 | 27.3 | 54.2 |
| 3.8K prefix, initial → follow-up TTFT, ms | 3,298 → 224 | 2,486 → 259 | 2,462 → 257 |

The N1X code workload benefited substantially from speculation. Its MTP-on to MTP-off median ratio was 2.92 for greedy code and 1.55 for story. The sampled-code cell immediately follows the greedy request with the same prompt and reused 49 of its 50 prompt tokens. Both configurations recalled `ORCHID-5829` at 13,253 and 24,253 prompt tokens. The 24K request had zero cached prompt tokens. Its MTP prefill took 15.36 s to first content. The 3,884-token prefix follow-up reused 3,799 tokens.

The separate December 1 GB10 track reported 39.85 tok/s for greedy code, 39.61 for HTML/SVG, 36.53 for story and 1,696.2 prefill / 52.18 decode at approximately 12K–14K. Corresponding N1X MTP observations were 88.4, 93.3, 39.9 and 1,582.8 / 43.9. The two GB10 tracks used different revisions. [GB10 Track 2](PERFORMANCE.md#9-qwen38-flash-next-fp4-local-fp4l_fwd)

## AC and battery measurements

Each power trial ran five rounds. Each round generated 128 tokens from a 2,048-token prompt on one client, then ran four simultaneous requests of the same size. Each power window therefore covered 3,200 generated tokens. All measured requests recorded zero cached prompt tokens. The whole-window energy estimates include prefill, decode, tokenization and time between requests. Battery saver was off throughout.

| Configuration | C1 decode, tok/s | C1 TTFT, ms | C4 end-to-end, tok/s | C4 request p95 TTFT, s | GPU W / J per generated token | Battery W / J per generated token |
|---|---:|---:|---:|---:|---:|---:|
| Plain, AC | 28.8 | 1,297 | 33.7 | 10.93 | 40.0 / 1.32 | — |
| DotH MTP, AC | 58.9 | 1,336 | 43.6 | 9.35 | 42.3 / 1.02 | — |
| Plain, battery | 28.3 | 1,625 | 30.3 | 12.92 | 23.5 / 0.86 | 87.1 / 3.19 |
| DotH MTP, battery | 61.8 | 1,737 | 39.3 | 10.65 | 25.3 / 0.66 | 87.2 / 2.27 |

Battery power increased DotH interactive TTFT by 30% and reduced four-client end-to-end throughput by 10%. The single-client **decode-only** median was slightly higher on battery. AC observations spanned 43.7–67.7 tok/s, overlapping the battery range of 60.3–66.4. This experiment supports a difference in prefill latency and concurrent throughput. Single-client decode would need additional trials with alternating power order to establish a difference.

The energy estimate multiplies mean sampled watts by elapsed wall seconds and divides by generated tokens. GPU power came from one-second NVIDIA telemetry. System discharge came from the signed Windows battery gauge at roughly three-second intervals. There was no AC wall meter. GPU peak temperature / median SM clock were 76.7 °C / 2,184 MHz (plain AC), 76.6 °C / 2,119 MHz (MTP AC), 66.0 °C / 1,963 MHz (plain battery) and 66.2 °C / 1,787 MHz (MTP battery). GPU state was P4 throughout both battery windows, P0 on plain AC and P0/P4 on MTP AC. Runs occurred in AC-then-battery order on one laptop. [NVIDIA power guidance](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/power/index.html) · [Windows battery gauge](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_battery_state) · [Timestamped GPU and battery readings](N1X_QWEN38_POWER.csv)

## Correctness and recovery

Four same-pack, greedy, 128-token requests covered Rust code, prose, a 2,048-token prompt and a multi-turn chat. All 512 generated token IDs matched between the plain and DotH servers. Each server also handled a mid-stream disconnect and reproduced its deterministic code completion on the next request. The native gate matched 2,591 PTX entry signatures across 25 modules and matched 320 positioned reads against sequential reads on a real shard, including offsets across 2 and 4 GiB and a short read at EOF.

The pinned Linux ARM64 v0.8.3 archive (SHA-256 `00c3477ac787803ea2377b320ae07c4dc9999b9e8250355c2d3661ca5a0d4ee7`) also completed the same-pack GPU numerical probe under WSL with zero failing checks. Its normal serving path refused the full pack at one lane and 4,096 context: 118.0 GB required, 14.3 GB available in the guest. Full Linux-to-Windows token/logit parity requires a Linux host that can admit the pack. An isolated source archive of branch commit `d9f6166` also built and launched as a Linux AArch64 ELF using the real CUDA 13.4 compiler and Linux RDMA headers. Its `--version` returned v0.8.3, kernel build `36b21c58872c14c5`. The archive had no `.git` metadata. All measured N1X serving results in this report ran natively on Windows.

For an independent repeat, run the server with `-DumpTokens`, redirect stderr to a file, then run the `Parity` suite once per configuration. Compare the request-matched token traces with `scripts/compare_n1x_tokens.ps1`. The SHA-256 hashes below cover the ASCII comma-separated decimal token IDs with no spaces or trailing newline.

| Native greedy fixture | SHA-256 |
|---|---|
| Code | `58e73b222d3a3f7aef06b4338610c3c7100030a1b18f3877edd576344e2dec67` |
| Prose | `7fa2d29d155af37e8798e4f27938f156f5a97b561d57553aa496e56ef21024a6` |
| Long | `300a098b41930cce34ee4c832c257ca62edb687340973cbbc700094a50b54e3e` |
| Multi-turn | `ee19beacebb4e2e51ea4b255885da67c48e26c38eddcdd310f78d70950009621` |

## Above-carveout memory

A separate CUDA process incrementally allocated 97 one-GiB blocks, wrote an address-dependent pattern across every word on the GPU, then verified every block while all allocations were still live. At verification, DXGI reported 97.20 GiB process-local usage against a 109.88 GiB local budget, CUDA reported 6.24 GiB free, and Windows reported 17.04 GiB physical and 46.11 GiB commit headroom. After release CUDA reported 103.24 GiB free. A repeat using the adapter-wide sampler also verified 97 GiB. Windows reported 95.54 GiB dedicated and 2.83 GiB shared usage across the adapter at verification. During a competing compiler run, the same probe stopped at 95 GiB as host memory approached its 6 GiB floor and released all blocks. The native admissions tests also exercised independently reduced CUDA, DXGI, host and commit budgets. Reproduce the hardware test with `scripts\test_n1x_spill.cmd 97` after shutting down the server.

This adapter reported 95.99 GiB dedicated and 15.25 GiB shared, a nominal sum of 111.24 GiB. Available capacity varies with WDDM, other clients and host pressure. The highest sampled process-local GPU usage during the AC DotH serving run was 87.11 GiB. A second serving run recalled the correct key in an 8,071-token request and in all three concurrent 63,841-token prompts, each with zero cached tokens. The three near-limit requests delivered first content after 49.3, 99.8 and 149.9 seconds. The largest WDDM sample during this stress run was 89.11 GiB. The 97 GiB result qualifies device allocation and GPU access across the carveout. A serving workload with a measured model-process footprint greater than 96 GiB remains open.

### Competing processes

With the plain model resident, a second process wrote, verified and held 6 GiB for 30 seconds. The server returned its original greedy completion during the hold and again after release. The competing process initially reported 103.24 GiB CUDA free even with the server resident. Its DXGI budget dropped from 109.56 to 103.55 GiB during the hold. A simultaneous Windows adapter-wide counter observed approximately 92 GiB dedicated usage. This exposed a real difference between process-local allowance and physical residency.

The native admission provider now reads the Windows GPU Adapter Memory dedicated and shared usage counters for the CUDA adapter's LUID and node. It bounds additional demand by the remaining adapter capacity, process DXGI allowance, CUDA free bytes and host physical/commit headroom. On the rebuilt engine, a live plain server left 16.51 GiB dedicated and 14.98 GiB shared available adapter-wide. A new 65,536-context server still saw 103.24 GiB CUDA free and refused at 31.50 GiB effective room versus 100.72 GiB required. The first server remained healthy and reproduced its code fixture. On an otherwise idle GPU a separate three-lane, 131,072-context request refused at 104.55 GiB required versus 103.24 GiB available. Sampling failures stop admission. Snapshots can still race with unrelated allocations. The host watchdog continues to apply after boot. [Memory probe readings in bytes](N1X_QWEN38_MEMORY.csv)

## Reproduce

From the repository root, start the server in one PowerShell window. Add `-DisableMtp` for the plain control. Use `-DumpTokens` when comparing generated token IDs. The engine uses Rust, CUDA and C++. The streaming client uses PowerShell 7 and .NET.

```powershell
.\scripts\build_n1x.cmd
.\scripts\run_n1x.ps1 -Model DotH -Profile Benchmark -Port 9123
```

Run the client in a second window. Each invocation needs a fresh output directory. The client saves request bodies, completions, token usage, server timings, SSE arrival times and metrics. For power trials, select the observed power source. The client checks it at the beginning and end of every measured repetition.

```powershell
pwsh -NoProfile -File scripts/bench_n1x.ps1 -Suite All -OutputDirectory target/review-ac
pwsh -NoProfile -File scripts/bench_n1x.ps1 -Suite Power -ExpectedPower AC -OutputDirectory target/power-ac
```

Use `-Suite Context` for the 8K and three-client near-limit recall test. Run `scripts/test_n1x.ps1` for the native build, PE machine check, PTX ABI comparison, admission cases and high-offset reads from a real shard. The local model directory is configurable with `-ModelDir`.

Start `scripts/observe_n1x.ps1 -EnginePid <pid> -OutFile <file.csv>` to sample WDDM process usage, physical and commit headroom and AC line status. The sensor trace in this run used GPU ordinal 0. Check the ordinal with `nvidia-smi -L` before collecting another trace.

```powershell
nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,pstate --format=csv,noheader,nounits -lms 1000 -f target/gpu-sensors.csv
```

## Startup and SKU review

The first benchmark server reported 142.7 s to listen, including 132.2 s in the weight stage. A subsequent MTP boot with the same populated CUDA cache reported 62.7 s, including 52.3 s in the weight stage. A warm plain-control boot took 60.6 s. Prior smoke boots used different launch and cache settings and took approximately 318 s. The November GB10 ledger reports 278 s for its pre-PR #54 boot. Startup numbers depend on file cache, driver JIT cache and graph settings. The benchmark launcher makes the JIT cache location explicit and preserves caller overrides.

The new debug-level loader timers measured a one-lane, 4,096-context plain boot at 0.66 s for pack metadata, 1.71 s for CUDA modules/setup, 48.14 s for trunk layers, 2.02 s for output heads and 0.33 s for PLE/final device setup. With explicit `--mtp off`, this build skipped the unused draft head. The matching MTP boot loaded the 6,203-tensor sidecar and spent 4.90 s on output and draft heads. Both rebuilt configurations retained all four native token traces and passed cancellation/reuse. The observations ran under concurrent host compilation.

The 48-SM constant is also used in the generic GEMM launch grids, split-K scratch sizing, attention decode shape selection and optional DFlash2/DSpark drafts. On the measured `2E03`, it agrees with the CUDA device attribute. Qualifying a smaller SKU requires tracing persistent grid residency, split-K scratch and synchronization together, then exercising that hardware. The local data covers the 48-SM adapter. [GPU launch constants](../src/gpu/mod.rs) · [Decode shapes](../src/gpu/decode.rs) · [Porting plan](RTX_SPARK_N1X_PORTING_PLAN.md)

## How to read the timings

Interactive decode is (completion tokens minus one) divided by the interval from the first nonempty streamed delta to the end marker. TTFT is elapsed client time to that delta. Engine prefill comes from the response's prompt timing. Timings include localhost transport where measured by the client. A streamed delta can contain several tokens. The mixed four-client workload issues four requests together and queues the fourth behind the three resident lanes. End-to-end aggregate divides all completion tokens by makespan. The sustained estimate drops the time to the first streamed delta and the first token. Historical GB10 concurrency results depend on the original arrival pattern and request lengths.

Short workloads have five measured repetitions following a warm-up. Reported medians use the middle observation. The C4 p95 TTFT in the power table is the 19th sorted latency out of 20 requests (four clients across five repetitions). The long-context and prefix tests are individual observations. The first MTP server reported 11,500 accepted of 19,006 proposed draft tokens over its full lifetime, including warm-ups and an earlier partial harness run. Copy-span accepted 325 tokens over 88 rounds. These are server-wide counters. The request-level [timing records](N1X_QWEN38_RUNS.csv) include both client and server rates, cached-token counts and all five repetitions.
