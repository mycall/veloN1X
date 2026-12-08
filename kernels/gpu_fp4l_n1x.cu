#include "gpu_fp4l.cu"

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
