#include "gpu_fp4l.cu"
#include <type_traits>

// Down projection on compact, expert-major rows. MT4 and MT8 lists may
// contain many lightly used experts, even for a 1,024-token chunk.
extern "C" __global__ __launch_bounds__(256, 2) void xf_nv4_down_tc(
        const uint8_t* W, const uint8_t* S, const float* GS, const __half* X,
        const int* rowmap, __half* Y, const int* tiles, const int* ntiles,
        const int* offsets, const int* counts, int kn, int nsplit_mt) {
    XF_PDL_ENTRY();
    xf_nv4_tc_body<true, true>(W, S, GS, X, rowmap, Y, tiles, ntiles, offsets, counts, kn, nsplit_mt);
}

// Prefill keeps its own tile routing. Reuse the two exponentials per thread
// without running decode's slot compaction or last-block synchronization.
extern "C" __global__ __launch_bounds__(256) void xf_router_prefill_512(
        int* ids, float* weights, const float* logits) {
    XF_PDL_ENTRY();
    extern __shared__ float sm[];
    xf_router_select<true>(ids, weights, logits, 512, 10, sm);
}

// One 256-thread block selects ten of 512 experts for a decode row. The last
// arriving block constructs the first-seen slot order and a token mask per slot.
// The FP4L consumers address weights by idxmap and need no trellis word offsets.
extern "C" __global__ __launch_bounds__(256) void xf_router_topk_route(
        int* __restrict__ ids, float* __restrict__ wts, const float* __restrict__ logits,
        int* __restrict__ slotmap, int* __restrict__ idxmap, int* __restrict__ esel,
        unsigned* __restrict__ masks, unsigned* __restrict__ counter, int rows) {
    XF_PDL_ENTRY();
    extern __shared__ float sm[];
    const int t = threadIdx.x, lane = t & 31;
    xf_router_select<true>(ids, wts, logits, 512, 10, sm);
    if (rows == 1) {
        slotmap[t] = slotmap[t + 256] = -1;
        __syncthreads();
        if (t < 32) {
            // Nonfinite logits can produce ten copies of expert zero.
            const int e = t < 10 ? ids[t] : -1;
            const unsigned peers = __match_any_sync(0xffffffffu, e);
            const bool first = e >= 0 && t == __ffs(peers) - 1;
            const unsigned unique = __ballot_sync(0xffffffffu, first);
            if (first) {
                const int slot = __popc(unique & ((1u << t) - 1u));
                slotmap[e] = slot;
                idxmap[slot] = e;
                masks[slot] = 1;
            }
            if (t == 0) *esel = __popc(unique);
        }
        return;
    }

    __shared__ bool last;
    if (t == 0) {
        // Each ticket acquires its predecessor's published rows and releases
        // them with its own. No block waits for another block to be scheduled.
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrivals(*counter);
        last = arrivals.fetch_add(1, cuda::memory_order_acq_rel) == (unsigned)(rows - 1);
        if (last) arrivals.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (!last) return;
    // Reuse the top-k shared buffer. The first rank and OR of row bits are
    // independent of the order in which threads (or blocks above) ran.
    int* first_rank = reinterpret_cast<int*>(sm);
    unsigned* row_bits = reinterpret_cast<unsigned*>(first_rank + 512);
    int* warp_counts = reinterpret_cast<int*>(row_bits + 512);
    first_rank[t] = first_rank[t + 256] = 160;
    row_bits[t] = row_bits[t + 256] = 0;
    slotmap[t] = slotmap[t + 256] = -1;
    __syncthreads();
    const int e = t < rows * 10 ? __ldcg(ids + t) : -1;
    const bool valid = (unsigned)e < 512;
    if (valid) {
        atomicMin(first_rank + e, t);
        atomicOr(row_bits + e, 1u << (t / 10));
    }
    __syncthreads();
    const bool first = valid && first_rank[e] == t;
    const unsigned unique = __ballot_sync(0xffffffffu, first);
    const int warp = t >> 5;
    if (lane == 0) warp_counts[warp] = __popc(unique);
    __syncthreads();
    int prefix = 0;
    for (int w = 0; w < warp; ++w) prefix += warp_counts[w];
    if (first) {
        const int slot = prefix + __popc(unique & ((1u << lane) - 1u));
        slotmap[e] = slot;
        idxmap[slot] = e;
        masks[slot] = row_bits[e];
    }
    if (t == 255) *esel = prefix + __popc(unique);
}

// Single-GPU path. Compute exactly the sigmoid formerly reconstructed by the
// channel reduction, including its 2^-48 low bit and fminf's NaN treatment.
extern "C" __global__ void xf_sg_scalar(float* __restrict__ gate, const uint16_t* __restrict__ sg,
                                        const __half* __restrict__ x, int h, int M) {
    XF_PDL_ENTRY();
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float sm[256];
    const float logit = xf_sg_logit(sg, x + (long long)row * h, h, sm);
    if (threadIdx.x == 0) {
        const float mag = floorf(fminf(fabsf(logit), 65504.0f) * 0x1p48f) * 0x1p-48f;
        gate[row] = xf_sig(logit < 0.f ? -mag : mag);
    }
}

// Give independent hidden tiles to different CTAs. Decode looks up grouped
// [slot][M] rows and skips absent slots. Prefill already has compact row indices.
extern "C" __global__ void xf_sg_combine(__half* __restrict__ out, const __half* __restrict__ yd,
        const __half* __restrict__ ysh, const int* __restrict__ indices, const float* __restrict__ wts,
        const int* __restrict__ slotmap, const float* __restrict__ gate, int k, int h, int M) {
    XF_PDL_ENTRY();
    const int row = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= h) return;
    const long long i = (long long)row * h + col, first = (long long)row * k;
    float acc = gate[row] * xf_h2f(ysh[i]);
    for (int j = 0; j < k; ++j) {
        long long src = indices[first + j];
        if (slotmap) {
            const int slot = slotmap[src];
            if (slot < 0) continue;
            src = (long long)slot * M + row;
        }
        acc += wts[first + j] * xf_h2f(yd[src * h + col]);
    }
    out[i] = xf_f2h(acc);
}

// One 48-column tile per GDN projection. The existing GEMM writes FP32 slabs.
// The last CTA sums the 24 live column pairs per row in increasing slab order.
extern "C" __global__ void __launch_bounds__(96) xf_mx8_fixup48(
        const XfPair p, const __half* __restrict__ X, int M, int K, int ks) {
    XF_PDL_ENTRY();
    const bool second = blockIdx.z != 0;
    float* ws = second ? p.ws[1] : p.ws[0];
    unsigned* cnt = second ? p.cnt[1] : p.cnt[0];
    __half* y = second ? p.y[1] : p.y[0];
    xf_mx8_gemm_dev(second ? p.w[1] : p.w[0], second ? p.s[1] : p.s[0],
                    X, nullptr, nullptr, ws, nullptr, M, K, 48, ks);
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == (unsigned)(ks - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int pairs = M * 24;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        float a = 0.f, b = 0.f;
        for (int q = 0; q < ks; ++q) {
            const float2 v = __ldcg(reinterpret_cast<const float2*>(ws) + q * pairs + i);
            a += v.x;
            b += v.y;
        }
        reinterpret_cast<__half2*>(y)[i] = __floats2half2_rn(a, b);
    }
    if (threadIdx.x == 0) *cnt = 0u;
}

// Stable counting sort of FP4L prefill routes. A block owns 256 consecutive
// selections. Invalid expert IDs leave cand and the unused output tail alone.
extern "C" __global__ void __launch_bounds__(256)
xf_route_rank(const int* __restrict__ ids, int* __restrict__ cand, int* __restrict__ workspace,
              int routes, int experts) {
    XF_PDL_ENTRY();
    __shared__ unsigned char warp_counts[8][512];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int i = blockIdx.x * 256 + t;
    const int e = i < routes ? ids[i] : -1;
    const bool valid = e >= 0 && e < experts;
    for (int x = t; x < experts; x += 256) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) warp_counts[w][x] = 0;
    }
    __syncthreads();
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (valid && lane == __ffs(peers) - 1) warp_counts[warp][e] = __popc(peers);
    __syncthreads();
    // Convert each warp's count into its start within this block. At most
    // seven full warps precede it, so every exclusive start fits in a byte.
    for (int x = t; x < experts; x += 256) {
        int sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int count = warp_counts[w][x];
            warp_counts[w][x] = (unsigned char)sum;
            sum += count;
        }
        workspace[(size_t)blockIdx.x * experts + x] = sum;
    }
    __syncthreads();
    if (valid) cand[i] = warp_counts[warp][e] + __popc(peers & ((1u << lane) - 1u));
}

// One thread per expert. Convert block counts into relative row starts, then
// scan expert row and tile totals to reproduce the reference lists in order.
extern "C" __global__ void __launch_bounds__(512)
xf_route_offsets(int* __restrict__ workspace, int* __restrict__ counts, int* __restrict__ offsets,
                 int* __restrict__ tiles, int* __restrict__ ntiles, int blocks, int experts, int tile_rows) {
    XF_PDL_ENTRY();
    __shared__ int warp_rows[16], warp_tiles[16];
    const int e = threadIdx.x, warp = e / 32, lane = e % 32;
    int rows = 0;
    if (e < experts) {
        for (int b = 0; b < blocks; ++b) {
            int& cell = workspace[(size_t)b * experts + e];
            const int count = cell;
            cell = rows;
            rows += count;
        }
        counts[e] = rows;
    }
    const int nt = rows / tile_rows + (rows % tile_rows != 0);
    int row_end = rows, tile_end = nt;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int prev_rows = __shfl_up_sync(0xffffffffu, row_end, d);
        const int prev_tiles = __shfl_up_sync(0xffffffffu, tile_end, d);
        if (lane >= d) { row_end += prev_rows; tile_end += prev_tiles; }
    }
    if (lane == 31) { warp_rows[warp] = row_end; warp_tiles[warp] = tile_end; }
    __syncthreads();
    if (e >= experts) return;
    for (int w = 0; w < warp; ++w) { row_end += warp_rows[w]; tile_end += warp_tiles[w]; }
    offsets[e] = row_end - rows;
    for (int j = 0; j < nt; ++j) {
        const size_t at = (size_t)(tile_end - nt + j) * 2;
        tiles[at] = e;
        tiles[at + 1] = j;
    }
    if (e + 1 == experts) { offsets[experts] = row_end; *ntiles = tile_end; }
}

extern "C" __global__ void __launch_bounds__(256)
xf_route_scatter(const int* __restrict__ ids, int* __restrict__ cand, const int* __restrict__ workspace,
                 const int* __restrict__ offsets, int* __restrict__ row_tok, int* __restrict__ row_eidx,
                 int routes, int experts, int topk) {
    XF_PDL_ENTRY();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= routes) return;
    const int e = ids[i];
    if (e < 0 || e >= experts) return;
    const int dst = offsets[e] + workspace[(size_t)blockIdx.x * experts + e] + cand[i];
    row_tok[dst] = i / topk;
    row_eidx[dst] = e;
    cand[i] = dst;
}

// Decode/verify uses the union of experts across M (1..16) rows. Two warps
// compute 32 gate columns; two compute the matching up columns. Each warp
// runs the same projection, with the prefetch depth selected for its row count.
template<bool MASKED>
__device__ __forceinline__ void xf_decode_gu(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                      const float* __restrict__ GS, const __half* __restrict__ X,
                      __half* __restrict__ din, const int* __restrict__ idxmap,
                      const int* __restrict__ esel, int M, int K, int mi,
                      const int* ids, unsigned* masks) {
    const int slot = blockIdx.y;
    if (slot >= *esel) return;
    const int e = idxmap[slot], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // One warp per active expert records its selected token rows for down.
    // The ordinary launch dependency publishes this mask with din.
    if (MASKED && blockIdx.x == 0 && warp == 0) {
        bool selected = false;
        if (lane < M) {
            #pragma unroll
            for (int j = 0; j < 10; ++j) selected |= ids[lane * 10 + j] == e;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, selected);
        if (lane == 0) masks[slot] = mask;
    }
    const int tile = blockIdx.x * 2 + (warp & 1), projection = warp >> 1;
    float acc[2][4] = {};
    const int column_tile = tile + projection * (mi / 16);
    if (M == 1 && K == 2560 && mi == 640) {
        xf_nv4_moe_project<true, 1>(W, S, X, e, column_tile, M, K, 2 * mi, acc);
    } else {
        xf_nv4_moe_project<true>(W, S, X, e, column_tile, M, K, 2 * mi, acc);
    }

    // Index shared up pairs by their producing lane; the gate warp reads
    // the same lane and column, without changing the FP16 rounding points.
    __shared__ __half2 up[2][2][64];
    const float scale = GS[3 * e + projection];
    const int pair = threadIdx.x & 63, row0 = lane >> 2;
    if (projection) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (row0 + 8 * t >= M) continue;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                up[t][h][pair] = __floats2half2_rn(acc[h][2 * t] * scale, acc[h][2 * t + 1] * scale);
            }
        }
    }
    __syncthreads();
    if (projection) return;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int row = row0 + 8 * t;
        if (row >= M) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = tile * 16 + h * 8 + 2 * (lane & 3);
            const float2 g = __half22float2(__floats2half2_rn(acc[h][2 * t] * scale, acc[h][2 * t + 1] * scale));
            const float2 u = __half22float2(up[t][h][pair]);
            *reinterpret_cast<__half2*>(din + ((size_t)slot * M + row) * mi + col) =
                __floats2half2_rn((g.x / (1.f + __expf(-g.x))) * u.x,
                                  (g.y / (1.f + __expf(-g.y))) * u.y);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
xf_nv4_decode_gu_silu(const uint8_t* W, const uint8_t* S, const float* GS, const __half* X,
                      __half* din, const int* idxmap, const int* esel, int M, int K, int mi) {
    XF_PDL_ENTRY();
    xf_decode_gu<false>(W, S, GS, X, din, idxmap, esel, M, K, mi, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(128)
xf_nv4_decode_gu_mask(const uint8_t* W, const uint8_t* S, const float* GS, const __half* X,
                      __half* din, const int* idxmap, const int* esel, int M, int K, int mi,
                      const int* ids, unsigned* masks) {
    XF_PDL_ENTRY();
    xf_decode_gu<true>(W, S, GS, X, din, idxmap, esel, M, K, mi, ids, masks);
}

// A single Flash-Next row uses every selected slot. Fixing the dimensions
// here lets the compiler remove the second row group and the dynamic K loop.
extern "C" __global__ void __launch_bounds__(128)
xf_nv4_down_single(const uint8_t* W, const uint8_t* S, const float* GS, const __half* din,
                   __half* yd, const int* idxmap, const int* esel) {
    XF_PDL_ENTRY();
    xf_nv4_moe_body<true>(W, S, GS, din, 640, yd, idxmap, esel, 1, 640, 2560, 2560);
}

extern "C" __global__ void __launch_bounds__(128)
xf_nv4_down_mask(const uint8_t* W, const uint8_t* S, const float* GS, const __half* din,
                 __half* yd, const int* idxmap, const int* esel, const unsigned* masks,
                 int M, int K, int N) {
    XF_PDL_ENTRY();
    xf_nv4_moe_body<true, true>(W, S, GS, din, (long long)M * K, yd, idxmap, esel, M, K, N, N, masks);
}

// Each warp owns the same 16 columns in the gate and the up projection.
// Both products reuse the gathered activation fragments and retain the
// upstream per-64-K accumulation sequence. The only global output is din.
extern "C" __global__ void __launch_bounds__(128)
xf_nv4_gu_silu(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
               const __half* __restrict__ X, const int* __restrict__ rowmap, __half* __restrict__ din,
               const int* __restrict__ tiles, const int* __restrict__ ntiles,
               const int* __restrict__ offsets, const int* __restrict__ counts, int K, int mi_mt) {
    XF_PDL_ENTRY();
    const int list = blockIdx.y;
    if (list >= *ntiles) return;
    const int mi = mi_mt & 0xffff, mt = (unsigned)mi_mt >> 16;
    const int expert = tiles[2 * list], first = tiles[2 * list + 1] * 16 * mt;
    const int end = min(first + 16 * mt, counts[expert]);
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int n_tile = blockIdx.x * 4 + threadIdx.x / 32;
    const int kb = K / 128;
    const size_t gate_tile = (size_t)expert * (2 * mi / 16) + n_tile;
    const size_t up_tile = gate_tile + mi / 16;
    const float gate_scale = GS[3 * expert], up_scale = GS[3 * expert + 1];
    for (int start = first; start < end; start += 16) {
        const int base = offsets[expert] + start, rows = min(16, end - start);
        const __half* xa = X + (size_t)rowmap[base + min(gid, rows - 1)] * K + 16 * tig;
        const __half* xb = X + (size_t)rowmap[base + min(gid + 8, rows - 1)] * K + 16 * tig;
        float acc[2][2][4] = {};
        for (int b = 0; b < kb; ++b) {
            // Load both projections before processing either half of the K block.
            uint4 w0[2], w1[2];
            uint32_t scale[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const size_t block = (p ? up_tile : gate_tile) * kb + b;
                const uint8_t* w = W + block * 1024 + lane * 16;
                w0[p] = xf_ldw4(w);
                w1[p] = xf_ldw4(w + 512);
                scale[p] = __ldg(reinterpret_cast<const uint32_t*>(S + block * 128 + lane * 4));
            }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int k = 128 * b + 64 * half;
                const uint4 a0 = xf_lda4(xa + k), a1 = xf_lda4(xa + k + 8);
                const uint4 b0 = xf_lda4(xb + k), b1 = xf_lda4(xb + k + 8);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t s = scale[p] >> (8 * half);
                    xf_nv4_step<true>(acc[p], half ? w0[p].z : w0[p].x, half ? w0[p].w : w0[p].y,
                                      half ? w1[p].z : w1[p].x, half ? w1[p].w : w1[p].y,
                                      s & 255, (s >> 16) & 255, a0, a1, b0, b1);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int row = gid + 8 * t;
            if (row >= rows) continue;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = n_tile * 16 + h * 8 + 2 * tig;
                float out[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    // The reference first stores both GEMM outputs as f16, then
                    // evaluates xq_silu in f32. Both roundings are observable.
                    const float g = __half2float(__float2half_rn(acc[0][h][2 * t + j] * gate_scale));
                    const float u = __half2float(__float2half_rn(acc[1][h][2 * t + j] * up_scale));
                    out[j] = (g / (1.f + __expf(-g))) * u;
                }
                *reinterpret_cast<__half2*>(din + (size_t)(base + row) * mi + col) = __floats2half2_rn(out[0], out[1]);
            }
        }
    }
}

// Each CTA owns 64 gate columns and the matching 64 up columns. Its eight warps
// share the gathered activations and reuse each decoded weight over four 16-row
// MMA tiles, as in xf_nv4_tc. At the epilogue the upper four warps pass the
// rounded up values to the gate warps through the retired codes buffer.
extern "C" __global__ void __launch_bounds__(256, 2)
xf_nv4_gu_silu_tc(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ GS,
                  const __half* __restrict__ X, const int* __restrict__ rowmap, __half* __restrict__ din,
                  const int* __restrict__ tiles, const int* __restrict__ ntiles,
                  const int* __restrict__ offsets, const int* __restrict__ counts, int K, int mi_mt) {
    XF_PDL_ENTRY();
    const int list = blockIdx.y;
    if (list >= *ntiles) return;
    __shared__ __align__(128) uint8_t activations[2][64 * 256];
    __shared__ __align__(128) uint8_t codes[2][8 * 1024];
    const int mi = mi_mt & 0xffff, list_mt = (unsigned)mi_mt >> 16;
    const int expert = tiles[2 * list], first = tiles[2 * list + 1] * 16 * list_mt;
    const int end = min(first + 16 * list_mt, counts[expert]);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int kb = K / 128, projection_tiles = mi / 16;
    const size_t first_tile = (size_t)expert * (2 * projection_tiles) + blockIdx.x * 4;
    const size_t warp_tile = first_tile + (warp & 3) + (warp >> 2) * projection_tiles;
    const uint8_t* scales = S + warp_tile * kb * 128 + lane * 4;
    const float global_scale = GS[3 * expert + (warp >> 2)];
    // Each thread copies 16 bytes from a gate tile and the same offset in its up tile.
    const uint8_t* gate_codes = W + (first_tile + (tid >> 6)) * kb * 1024 + (tid & 63) * 16;
    const size_t up_stride = (size_t)projection_tiles * kb * 1024;
    for (int start = first; start < end; start += 64) {
        const int rows = min(64, end - start), base = offsets[expert] + start;
        // Every warp in the CTA processes the same expert tile. Choose the number
        // of live 16-row MMA groups once, outside the 128-K copy/compute loop.
        auto project = [&](auto group_count) {
            constexpr int groups = decltype(group_count)::value;
            auto stage = [&](int st, int b) {
                #pragma unroll
                for (int j = 0; j < groups; ++j) {
                    const int row = (tid >> 4) + 16 * j, ch = tid & 15;
                    const int src = rowmap[base + min(row, rows - 1)];
                    xf_cp16(&activations[st][row * 256 + ((ch ^ (row & 7)) << 4)],
                            X + (size_t)src * K + b * 128 + ch * 8);
                }
                xf_cp16(&codes[st][tid * 16], gate_codes + b * 1024);
                xf_cp16(&codes[st][4096 + tid * 16], gate_codes + up_stride + b * 1024);
            };
            float acc[groups][2][4] = {};
            stage(0, 0);
            xf_cp_commit();
            uint32_t sc = __ldg(reinterpret_cast<const uint32_t*>(scales));
            for (int b = 0; b < kb; ++b) {
                const int st = b & 1;
                if (b + 1 < kb) stage(st ^ 1, b + 1);
                xf_cp_commit();
                const uint32_t next_sc = b + 1 < kb
                    ? __ldg(reinterpret_cast<const uint32_t*>(scales + (size_t)(b + 1) * 128)) : sc;
                xf_cp_wait<1>();
                __syncthreads();
                const uint4 w0 = *reinterpret_cast<const uint4*>(&codes[st][warp * 1024 + lane * 16]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&codes[st][warp * 1024 + 512 + lane * 16]);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    uint32_t w_lo[8], w_hi[8];
                    xf_e2m1x8<true>(half ? w0.z : w0.x, w_lo);
                    xf_e2m1x8<true>(half ? w0.w : w0.y, w_lo + 4);
                    xf_e2m1x8<true>(half ? w1.z : w1.x, w_hi);
                    xf_e2m1x8<true>(half ? w1.w : w1.y, w_hi + 4);
                    const uint32_t s_lo = xf_e4m3_bcast((sc >> (8 * half)) & 255);
                    const uint32_t s_hi = xf_e4m3_bcast((sc >> (16 + 8 * half)) & 255);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        w_lo[j] = xf_hmul2(w_lo[j], s_lo);
                        w_hi[j] = xf_hmul2(w_hi[j], s_hi);
                    }
                    const int col = half * 8 + 2 * tig;
                    #pragma unroll
                    for (int mt = 0; mt < groups; ++mt) {
                        const int ra = mt * 16 + gid, rb = ra + 8;
                        const uint4 a0 = *reinterpret_cast<const uint4*>(&activations[st][ra * 256 + ((col ^ (ra & 7)) << 4)]);
                        const uint4 a1 = *reinterpret_cast<const uint4*>(&activations[st][ra * 256 + (((col + 1) ^ (ra & 7)) << 4)]);
                        const uint4 b0 = *reinterpret_cast<const uint4*>(&activations[st][rb * 256 + ((col ^ (rb & 7)) << 4)]);
                        const uint4 b1 = *reinterpret_cast<const uint4*>(&activations[st][rb * 256 + (((col + 1) ^ (rb & 7)) << 4)]);
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t* w = h == 0 ? w_lo : w_hi;
                            xf_mma(acc[mt][h], a0.x, b0.x, a0.y, b0.y, w[0], w[1]);
                            xf_mma(acc[mt][h], a0.z, b0.z, a0.w, b0.w, w[2], w[3]);
                            xf_mma(acc[mt][h], a1.x, b1.x, a1.y, b1.y, w[4], w[5]);
                            xf_mma(acc[mt][h], a1.z, b1.z, a1.w, b1.w, w[6], w[7]);
                        }
                    }
                }
                sc = next_sc;
                __syncthreads();
            }
            // 16 half2 fragments per lane x 128 lanes = 8192 bytes. In this
            // lane-major exchange every warp writes/reads contiguous 32-bit words.
            __half2* up = reinterpret_cast<__half2*>(codes[0]) + (tid & 127);
            if (warp >= 4) {
                #pragma unroll
                for (int mt = 0; mt < groups; ++mt) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        #pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            up[((mt * 2 + h) * 2 + t) * 128] =
                                __floats2half2_rn(acc[mt][h][t * 2] * global_scale, acc[mt][h][t * 2 + 1] * global_scale);
                        }
                    }
                }
            }
            __syncthreads();
            if (warp < 4) {
                #pragma unroll
                for (int mt = 0; mt < groups; ++mt) {
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int row = mt * 16 + gid + 8 * t;
                        if (row >= rows) continue;
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float2 g = __half22float2(__floats2half2_rn(acc[mt][h][t * 2] * global_scale,
                                                                             acc[mt][h][t * 2 + 1] * global_scale));
                            const float2 u = __half22float2(up[((mt * 2 + h) * 2 + t) * 128]);
                            const float gx = (g.x / (1.f + __expf(-g.x))) * u.x;
                            const float gy = (g.y / (1.f + __expf(-g.y))) * u.y;
                            const int col = blockIdx.x * 64 + warp * 16 + h * 8 + 2 * tig;
                            *reinterpret_cast<__half2*>(din + (size_t)(base + row) * mi + col) = __floats2half2_rn(gx, gy);
                        }
                    }
                }
            }
        };
        switch ((rows + 15) / 16) {
            case 1: project(std::integral_constant<int, 1>{}); break;
            case 2: project(std::integral_constant<int, 2>{}); break;
            case 3: project(std::integral_constant<int, 3>{}); break;
            default: project(std::integral_constant<int, 4>{}); break;
        }
        // An MT=8 list entry may still have a second group of 64 rows.
        if (start + 64 < end) __syncthreads();
    }
}
