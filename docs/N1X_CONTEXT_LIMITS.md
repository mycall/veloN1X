# Qwen3.8 context limits on native Windows ARM64

## Measured limits at the 96 GB setting

Qwen3.8 Flash-Next FP4-Local with DotH MTP served the following per-client windows on this laptop. Each row represents one simultaneous group on December 8, 2026. Every request finished all 128 output tokens with zero cached prompt tokens and returned its own key.

| Clients | Context per client | Input per client | Aggregate prefill tok/s | Client decode tok/s, median (range) | First content, seconds (range) | Group wall seconds | Sampled process-local GPU peak, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 262,144 | 261,984 | 1,464 | 34.32 | 179.0 | 182.7 | 85.71 |
| C2 | 262,144 | 261,984 | 1,567 | 23.55 (1.01–46.08) | 164.6–334.4 | 337.1 | 90.37 |
| C4 | 131,072 | 130,912 | 1,570 | 1.21 (0.97–31.03) | 79.9–333.6 | 337.7 | 90.53 |
| C8 | 61,440 | 61,280 | 1,578 | 0.96 (0.83–22.56) | 35.9–310.7 | 316.4 | 90.46 |

C1 and C2 reached the model’s trained ceiling. On the 4,096-token search grid, the next C4 and C8 settings were 135,168 and 65,536 tokens per client. The server refused them at 103.55 and 103.73 GiB required including reserve, against 103.24 GiB available for device allocations. Intermediate context lengths were not measured.

Large concurrent prefills delayed decode for clients that received their first token early. At C4 the four requests were dispatched within 14 ms, yet first content arrived between 80 and 334 seconds. The per-client CSV preserves these differences. GPU peaks are Windows process-local samples roughly four seconds apart. C1 sampling began during prefill. [Per-client timings and verified keys](N1X_CONTEXT_RUNS.csv)

## Workload

Each client sent a separate, cold chat request to the local Qwen3.8 Flash-Next FP4-Local DotH-MTP pack (revision `7904531c3080aa486c51011d3d4161de1ad94e3f`). At C1, C2, C4 and C8 the server's configured batch width equaled the number of clients. The client prepared all payloads before dispatch, put a different vault key halfway through each prompt, and asked for the key followed by enough prose to measure decode. A short warm-up preceded the measured group. All timings in this report are from the original 96 GB firmware setting.

The search starts at the pack's 262,144-token trained window and steps down by 4,096 tokens per lane on a native memory-admission refusal. Each request uses the selected context minus 160 as input, with 128 output tokens and 32 positions of guard space. The server uses one N1X, Q8 KV, SSD-backed PLE, blocking GPU waits, the bundled MTP sidecar, lazy graph capture and disabled prefix checkpoints. These settings maximize the space available for context while retaining the production admission checks. Available WDDM and host budgets can move between launches.

The timings measure live localhost HTTP streams. Aggregate prefill divides all uncached prompt tokens by elapsed time to the **last** client's first content. This includes queueing, scheduling and any work interleaved between client prefills. Per-client decode divides generated tokens after the first by time from the first content to the end marker. Overall output throughput divides all completions by the entire group makespan, including prefill. These are single capacity trials. The per-client rates are available in the accompanying data.

## Windows ARM64 qualification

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

Reducing the dedicated reservation increases the post-carveout pool. On a nominal 128 GB machine with an 8 GB reservation, the guide's 80% upper bound gives about 96 GB shared and 104 GB combined before platform reservations. Treat this as a sizing example. Read the actual dedicated, shared, CUDA-free and WDDM-budget values from the next boot's server logs. Compare the largest served context, prefill and decode per width using the same executable, model and prompt settings. If a width refuses even 4,096 tokens, retain its admission log. [NVIDIA unified memory architecture](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/) · [CUDA allocation and budgeting](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html)

### Fixed-work AC wall time

The 96 GB AC baseline already contains five rounds for each mode using the same local DotH pack. Each round measured one 2,048-token prompt with 128 generated tokens, then four simultaneous requests of the same size. For this historical fixed workload the server had three lanes, so the four-request wall time includes queueing. Total time runs from dispatch through the final stream marker. The raw baseline contains zero cached tokens on every measured request. [96 GB run data](N1X_QWEN38_RUNS.csv)

| Mode | C1 median wall seconds (range) | Four-request median wall seconds (range) |
|---|---:|---:|
| Plain | 5.723 (5.599–5.873) | 15.198 (15.009–15.991) |
| DotH MTP | 3.463 (3.212–4.293) | 11.735 (11.037–12.506) |

After the firmware change, repeat on AC using the same five rounds and the same server profile. Use a fresh server per mode and warm it with the same benchmark script. Verify the server reports `ctx=65536 batch=3` and `spec=plain` or `spec=mtp` for the corresponding run. Compare the median and full range for each workload. A positive `wall_change_pct` means the candidate took longer. The archived AC engine was `3f81241c`, kernel `3a4cc17a1be80264`. Record the candidate binary and kernel hashes, available budgets, measured cache counts, Windows power mode and any competing GPU workload. Sample the engine PID's Windows `GPU Process Memory` counters `Dedicated Usage` and `Shared Usage` during each trial. They distinguish the configured shared capacity from the memory the process used. For example, during the 96 GB C8 context run a process sample reported 96,805,822,464 bytes dedicated and 138,412,032 bytes shared. A changed engine, clock state, cached prefix or admission policy can also change wall time. If the original server profile cannot start, report its refusal and keep the capacity trial separate from the timing comparison.

Start the plain server with `scripts/run_n1x.ps1 -Model DotH -Profile Benchmark -DisableMtp -DumpTokens -Port 9123`. Run the first client command below. Stop that server, start the DotH server with `scripts/run_n1x.ps1 -Model DotH -Profile Benchmark -Port 9123`, then run the second and third commands.

```powershell
pwsh -NoProfile -File scripts/bench_n1x.ps1 -Port 9123 -Suite Power -ExpectedPower AC -Repetitions 5 -OutputDirectory target/8gb-plain-ac
pwsh -NoProfile -File scripts/bench_n1x.ps1 -Port 9123 -Suite Power -ExpectedPower AC -Repetitions 5 -OutputDirectory target/8gb-mtp-ac
.\scripts\compare_n1x_ac_wall.ps1 -PlainDirectory target/8gb-plain-ac -MtpDirectory target/8gb-mtp-ac
```

## Reproduce

Build the engine from the repository root and collect the matrix from a fresh output directory with the GPU free. PowerShell 7 runs the streaming client and launches one server at a time. The GPU memory reserve and host memory watchdog stay enabled.

```powershell
.\scripts\build_n1x.cmd
pwsh -NoProfile -File scripts/measure_n1x_context.ps1 -OutputDirectory target/context-matrix
```

For the post-reboot comparison, keep the existing release binary and run the second command with `-OutputDirectory target/context-8gb`. The sweep records its executable digest, admission outcomes, effective server configuration, full request/response data, per-stream usage and timing, and group results. Use `-Clients 4` to repeat one width. Run `scripts/inspect_n1x_runtime.ps1 -EnginePid <pid> -OutFile <path.json>` while a model is loaded to inspect the actual DLL paths, PE machine and CPU sets. Run `scripts/test_n1x.ps1 -SkipBuild -StageRuntime` with the GPU free to test the release binary from a staging directory with a space and a Unicode character, a restricted runtime PATH and the local pack.
