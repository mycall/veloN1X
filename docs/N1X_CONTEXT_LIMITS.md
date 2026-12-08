# Qwen3.8 context limits on native Windows ARM64

## Workload

Each client sent a separate, cold chat request to the local Qwen3.8 Flash-Next FP4-Local DotH-MTP pack (revision `7904531c3080aa486c51011d3d4161de1ad94e3f`). At C1, C2, C4 and C8 the server's configured batch width equaled the number of clients. The client prepared all payloads before dispatch, put a different vault key halfway through each prompt, and asked for the key followed by enough prose to measure decode. A short warm-up preceded the measured group.

The search starts at the pack's 262,144-token trained window and steps down by 4,096 tokens per lane on a native memory-admission refusal. Each request uses the selected context minus 160 as input, with 128 output tokens and 32 positions of guard space. The server uses one N1X, Q8 KV, SSD-backed PLE, blocking GPU waits, the bundled MTP sidecar, lazy graph capture and disabled prefix checkpoints. These settings maximize the space available for context while retaining the production admission checks. Available WDDM and host budgets can move between launches.

The timings measure live localhost HTTP streams. Aggregate prefill divides all uncached prompt tokens by elapsed time to the **last** client's first content. This includes queueing, scheduling and any work interleaved between client prefills. Per-client decode divides generated tokens after the first by time from the first content to the end marker. Overall output throughput divides all completions by the entire group makespan, including prefill. These are single capacity trials. The per-client rates are available in the accompanying data.

## Windows ARM64 qualification

The local test adapter was the 48-SM `10DE:2E03` RTX Spark N1X. The measurements used release-profile engine v0.8.3, kernel build `3a4cc17a1be80264`, source build `b0d5d1f2b6c3b8a6`, executable SHA-256 `db7f447ded630566c6edbc0a9b1a5b27728b241c12e3885a2769f47b656464be`. That executable identifies its build checkout as `d9f6166d + uncommitted changes`. Record the executable digest when comparing capacity or timing across builds.

| NVIDIA porting topic | Evidence on this laptop |
|---|---|
| [Windows on Arm](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/windowsarmosn1x.html) | `IsWow64Process2` and the executable PE header both identified native ARM64. The live probe queried CPU features from a native Windows process. |
| [ARM64, ARM64EC and ARM64X](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/arm64ecvsarm64.html) | The engine, loaded cuBLAS/cuBLASLt, NVIDIA driver entry points and VC runtime all exposed PE machine `AA64` to this process. The CUDA toolkit DLLs resolved from the ARM64 directory. |
| [Porting to pure native ARM64](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/portingx86x64toarm64ec.html) | The Windows build uses the MSVC ARM64 ABI. The release checks matched 2,591 CUDA entry signatures across 25 modules, and exercised positioned reads across the 2 and 4 GiB boundaries on a real model shard. |
| [CPU topology](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/cpuspecific.html) | Windows CPU sets reported efficiency class 0 on logical CPUs 0–4 and 10–14, and class 1 on 5–9 and 15–19. Windows scheduled the benchmark threads. Other SKUs should be queried at runtime. |
| [Instruction extensions](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/simd.html) | Windows advertised NEON, RCpc, SVE and SVE2. Two existing Rust BF12 tests ran as ARM64, including the NEON plane split/merge round-trip and scalar tail. Feature availability alone supplies no speedup measurement for SVE. |
| [Memory ordering](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/memorder.html) | The FP4-Local expert loader joins its scoped workers before the synchronous CUDA uploads. Per-lane keys exercise state isolation. Native parity and cancellation/reuse checks cover the served path. CPU/GPU mapped doorbells and multi-node transports would require separate ordering tests. |
| [Build systems](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/build.html) | The build selects the ARM64 host and target in VsDevCmd and passes the Cargo target explicitly. The machine had MSVC tools 14.52.37025, SDK 10.0.26100.0 and ARM64 CUDA 13.5. |
| [Compiler flags](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/porting/compilerflags.html) | Host and CUDA device flags are separate. The build enables the conforming MSVC preprocessor for nvcc and preserves each kernel's SM target. The benchmark used the existing host ISA and memory-order settings. Any global ISA, volatile or affinity change needs a correctness and performance comparison before shipping. |

Hardware coverage is limited to this 6,144-core laptop. The 5,120-core laptop and desktop N1X require physical qualification, particularly launch occupancy and scratch sizes derived from the existing 48-SM assumption. Clean-machine setup, upgrade and rollback are separate distribution tests.

## Reproduce

Build the engine from the repository root and collect the matrix from a fresh output directory with the GPU free. PowerShell 7 runs the streaming client and launches one server at a time. The GPU memory reserve and host memory watchdog stay enabled.

```powershell
.\scripts\build_n1x.cmd
pwsh -NoProfile -File scripts/measure_n1x_context.ps1 -OutputDirectory target/context-matrix
```

The sweep saves admission outcomes, effective server configuration, full request/response data, per-stream usage and timing, and group results. Use `-Clients 4` to repeat one width. Run `scripts/inspect_n1x_runtime.ps1 -EnginePid <pid> -OutFile <path.json>` while a model is loaded to inspect the actual DLL paths, PE machine and CPU sets. Run `scripts/test_n1x.ps1 -SkipBuild -StageRuntime` with the GPU free to test the release binary from a staging directory with a space and a Unicode character, a restricted runtime PATH and the local pack.
