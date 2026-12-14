# Mixed prefill and decode on N1X

The prototype runs the FP4-Local expert gate/up projection and SiLU for one decode token and one prompt chunk in a single GPU launch. The ten experts chosen for the decode row can overlap with any subset of the prompt's experts. Appending the row to each selected expert lets the prefill tile use its remaining row capacity. A full tile or a previously unused expert requires another tile.

The control runs the existing N1X prefill projection and single-row decode projection separately. The mixed arm uses the existing prefill projection on the merged expert list. A third arm constructs the merged list on device and scatters both results back to the layouts their callers expect. All three start with the same input activations and routing decisions. The probe checks every FP16 result bit against the control, separately for every routed prompt row and all ten decode routes. [CUDA probe](../tests/n1x/mixed_expert.cu)

## Result

The combined projection preserved every output bit across all six cases. Building the combined routes and separating the outputs cost more than the projection saved at both 256 and 512 prompt rows. An isolated substitution at this layer has little performance justification on this N1X. A design that keeps a shared layout through the down projection could amortize that cost.

| Prompt rows | Expert tile (16-row units) | Separate (µs) | Mixed with routes prepared (µs) | Mixed including handoff (µs) |
|---:|---:|---:|---:|---:|
| 32 | 1 | 1,799 | 1,758 | 1,773 |
| 32 | 4 | 1,704 | 1,688 | 1,726 |
| 256 | 1 | 3,562 | 3,543 | 3,607 |
| 256 | 4 | 3,614 | 3,519 | 3,651 |
| 512 | 1 | 3,799 | 3,743 | 3,891 |
| 512 | 4 | 3,736 | 3,659 | 3,773 |

Measurements used the 6,144-core N1X at its current clocks with CUDA 13.5. Each cell is the median of six CUDA-event timings, each averaged across ten invocations, after warm-up with rotating arm order. Weights, activations and routing are synthetic, with ten distinct experts chosen uniformly from 512 per token. Input activations are already contiguous and all buffers allocated. Real coding traffic may have different expert overlap. These results cover one operation. End-to-end token parity, recurrent-state isolation, speculative acceptance and inter-token latency still require a serving prototype.

## Extending the shared layout through the down projection

The `--down` arm sends compact SiLU output directly into the routed down projection. Only the final 2,560-wide rows are split. The second half of the random gate/up buffers doubles as synthetic down weights and scales.

All six cases matched every FP16 output bit, both for prepared routes and after the device merge and split. The table gives median CUDA event times on the N1X.

| Prompt rows | Tile | Separate (µs) | Prepared (µs) | Including handoff (µs) |
|---:|---:|---:|---:|---:|
| 32 | 1 | 2714 | 2636 | 2647 |
| 32 | 4 | 3559 | 3476 | 3457 |
| 256 | 1 | 5874 | 5812 | 5959 |
| 256 | 4 | 6556 | 6322 | 6599 |
| 512 | 1 | 6043 | 5919 | 6332 |
| 512 | 4 | 7480 | 7314 | 7729 |

Only the 32-row cases improved with the handoff included. The server keeps the separate paths.

## Consuming compact rows in the weighted sum

The `--combine` experiment starts one step earlier, with contiguous expert IDs, weights and input activations. It uses the N1X rank, offsets and scatter kernels to build the compact row indices. In the mixed arm the decode row follows the prompt rows. The existing weighted sum reads the compact down output directly, so no separate merge or split kernel is needed. A synthetic nonzero shared-expert contribution is identical in all arms.

The control uses the original down projection. The second arm skips empty 16-row groups in the down projection, keeping decode separate. The third arm uses that same optimization and incorporates the decode row. All three use MT4 for the prompt, including the small cases, to hold the tile geometry constant. The probe checked every mixed expert output against the control and compared the final FP16 sums of all three arms bit for bit. All four cases passed on 2026-12-13. The original gate and down experiments also passed all six cases each.

| Prompt rows | Separate, original down (µs) | Separate, partial tiles (µs) | Mixed, partial tiles (µs) | Time saved by mixing |
|---:|---:|---:|---:|---:|
| 32 | 3,500 | 2,699 | 2,626 | 2.7% |
| 256 | 6,803 | 5,516 | 5,437 | 1.4% |
| 512 | 7,223 | 5,954 | 5,884 | 1.2% |
| 1,024 | 6,659 | 6,185 | 6,056 | 2.1% |

Each cell is the median of six rotating CUDA-event measurements, ten invocations each. The last column compares the two partial-tile arms. Most of the measured improvement came from skipping empty groups, which is now enabled in the [N1X serving path](N1X_CONTEXT_LIMITS.md). Mixing saved another 69–129 µs per layer in these synthetic cases. The probe assumes both streams already have adjacent activations and routing decisions. It excludes the work to bring two requests to the same layer, model state management, and the shared expert's own projection. These results do not establish a serving gain from mixing.

## Reproduce

From the repository root in a native ARM64 Visual Studio developer shell with CUDA available, run:

```powershell
New-Item -ItemType Directory -Force target/n1x-mixed-expert | Out-Null
& "$env:CUDA_PATH/bin/nvcc.exe" -O3 -arch=sm_121a -Xcompiler /Zc:preprocessor -std=c++17 tests/n1x/mixed_expert.cu -o target/n1x-mixed-expert/probe.exe
if ($LASTEXITCODE) { throw 'Probe compilation failed' }
$env:PATH = "$env:CUDA_PATH/bin/arm64;$env:CUDA_PATH/bin;$env:PATH"
& ./target/n1x-mixed-expert/probe.exe
& ./target/n1x-mixed-expert/probe.exe --down
& ./target/n1x-mixed-expert/probe.exe --combine
```
