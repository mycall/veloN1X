#include "gpu_fp4l.cu"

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
