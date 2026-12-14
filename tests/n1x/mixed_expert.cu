// Native N1X experiment: share the FP4 gate/up pass between a prompt chunk
// and one independently routed decode token. No scheduler or cache mutation.
#include "../../kernels/gpu_fp4l_n1x.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <string>

static constexpr int hidden = 2560, intermediate = 640, experts = 512, picks = 10;

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}

template<class T> struct Buffer {
    T* ptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        check(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
};

// Sorted-by-expert routing metadata, as consumed by the prefill kernel.
// Row names are private to the fixture: [0, prompt) = B, prompt = A.
struct Plan {
    std::vector<int> offsets, counts, rows, tiles;
    Plan(const std::vector<std::vector<int>>& routes, int mt) {
        for (int e = 0; e < experts; ++e) {
            offsets.push_back(static_cast<int>(rows.size()));
            counts.push_back(static_cast<int>(routes[e].size()));
            rows.insert(rows.end(), routes[e].begin(), routes[e].end());
            for (int start = 0; start < counts.back(); start += 16 * mt) {
                tiles.push_back(e);
                tiles.push_back(start / (16 * mt));
            }
        }
        offsets.push_back(static_cast<int>(rows.size())); // xf_route_offsets writes the sentinel
    }
};

struct DevicePlan {
    Buffer<int> offsets, counts, rows, tiles, ntiles;
    int blocks;
    explicit DevicePlan(const Plan& p) : offsets(p.offsets), counts(p.counts),
        rows(p.rows), tiles(p.tiles), ntiles(std::vector<int>{int(p.tiles.size()/2)}),
        blocks(int(p.tiles.size()/2)) {}
};

// Insert the decode token after this expert's prompt rows. One CTA owns each
// expert. Tile order is immaterial because each tile writes disjoint rows.
__global__ void merge_routes(const int* pf_offsets, const int* pf_counts, const int* pf_rows,
                             const int* decode, int prompt, int mt, int* offsets, int* counts,
                             int* rows, int* tiles, int* ntiles) {
    const int e = blockIdx.x;
    int shift = 0, has_decode = 0;
    for (int j = 0; j < picks; ++j) {
        shift += decode[j] < e;
        has_decode |= decode[j] == e;
    }
    const int src = pf_offsets[e], n = pf_counts[e], dst = src + shift;
    for (int j = threadIdx.x; j < n; j += blockDim.x) rows[dst+j] = pf_rows[src+j];
    if (threadIdx.x == 0) {
        offsets[e] = dst;
        counts[e] = n + has_decode;
        if (has_decode) rows[dst+n] = prompt;
        const int blocks = (n + has_decode + 16*mt - 1) / (16*mt);
        if (blocks) {
            int base = atomicAdd(ntiles,blocks);
            for (int j = 0; j < blocks; ++j) {
                tiles[2*(base+j)] = e;
                tiles[2*(base+j)+1] = j;
            }
        }
    }
}

__global__ void split_projection(int width, const __half* joint, const int* offsets, const int* counts,
                                 const int* pf_offsets, const int* pf_counts, const int* decode,
                                 __half* pf, __half* dec) {
    int e = blockIdx.x;
    for (int i=threadIdx.x; i<pf_counts[e]*width; i+=blockDim.x) {
        pf[pf_offsets[e]*width+i] = joint[offsets[e]*width+i];
    }
    if (counts[e] == pf_counts[e]) return;
    int slot = 0;
    while (decode[slot] != e) ++slot;
    for (int i=threadIdx.x; i<width; i+=blockDim.x) {
        dec[slot*width+i] = joint[(offsets[e]+pf_counts[e])*width+i];
    }
}

static void probe(bool down, bool combine, int prompt, int mt, const Buffer<uint8_t>& weights, const Buffer<uint8_t>& scales,
                  const Buffer<float>& gains, std::mt19937& random) {
    std::vector<std::vector<int>> routes(experts);
    std::vector<int> selections;
    std::vector<int> permutation(experts);
    std::iota(permutation.begin(), permutation.end(), 0);
    for (int row = 0; row < prompt; ++row) {
        std::shuffle(permutation.begin(), permutation.end(), random);
        for (int j = 0; j < picks; ++j) {
            routes[permutation[j]].push_back(row);
            selections.push_back(permutation[j]);
        }
    }
    Plan before(routes, mt);
    std::shuffle(permutation.begin(), permutation.end(), random);
    std::vector<int> decode(permutation.begin(), permutation.begin() + picks);
    selections.insert(selections.end(),decode.begin(),decode.end());
    for (int e : decode) routes[e].push_back(prompt);
    Plan after(routes, mt);
    DevicePlan separate(before), mixed(after);
    Buffer<int> idx(decode), active(std::vector<int>{picks});
    std::vector<__half> activations((prompt + 1) * hidden);
    for (auto& x : activations) x = __float2half((int(random() % 2001) - 1000) * 0.001f);
    Buffer<__half> x(activations);
    const int width = down ? hidden : intermediate;
    Buffer<__half> pf_mid(before.rows.size()*intermediate), dec_mid(picks*intermediate),
                   joint_mid(after.rows.size()*intermediate);
    Buffer<__half> pf(before.rows.size()*width), dec(picks*width), joint(after.rows.size()*width);
    check(cudaMemset(pf.ptr, 0xa5, before.rows.size()*width*2));
    check(cudaMemset(dec.ptr, 0xa5, picks*width*2));
    check(cudaMemset(joint.ptr, 0x5a, after.rows.size()*width*2));
    Buffer<int> tile_capacity(2*(separate.blocks+picks));
    // The combine experiment starts with contiguous router outputs. Build
    // compact indices directly, then consume them in top-k selection order.
    const int total = (prompt+1)*picks;
    Buffer<int> ids(selections), cand(total), eidx(total), workspace(((total+255)/256)*experts);
    std::vector<int> slots(experts,-1);
    for (int i=0;i<picks;++i) slots[decode[i]]=i;
    Buffer<int> slotmap(slots);
    std::vector<float> wts(total), gate(prompt+1);
    std::mt19937 routing_rng(1023);
    for (auto& g : gate) g = (routing_rng()%1000)*0.001f;
    for (auto& w : wts) w = (1+routing_rng()%199)*0.001f;
    Buffer<float> route_weights(wts), shared_gate(gate);
    Buffer<__half> result(activations.size());
    auto run = [&](int variant) {
        const bool merge = combine ? variant == 2 : variant != 0;
        auto& p = merge ? mixed : separate;
        auto* out = merge ? joint.ptr : pf.ptr;
        auto* y = down ? (merge ? joint_mid.ptr : pf_mid.ptr) : out;
        auto* d = down ? dec_mid.ptr : dec.ptr;
        auto* tiles = p.tiles.ptr;
        int blocks = p.blocks;
        if (combine) {
            const int r = (prompt + int(merge))*picks, chunks = (r+255)/256;
            const int occupied = std::min(r, experts);
            blocks = occupied + (r-occupied)/(16*mt);
            xf_route_rank<<<chunks,256>>>(ids.ptr,cand.ptr,workspace.ptr,r,experts);
            xf_route_offsets<<<1,512>>>(workspace.ptr,p.counts.ptr,p.offsets.ptr,tiles,p.ntiles.ptr,
                chunks,experts,16*mt);
            xf_route_scatter<<<chunks,256>>>(ids.ptr,cand.ptr,workspace.ptr,p.offsets.ptr,p.rows.ptr,eidx.ptr,
                r,experts,picks);
        } else if (variant == 2) {
            // A decode token can add at most one tile per selected expert.
            // No device-to-host readback of the resulting tile count.
            blocks = separate.blocks + picks;
            tiles = tile_capacity.ptr;
            check(cudaMemsetAsync(p.ntiles.ptr,0,sizeof(int)));
            merge_routes<<<experts,64>>>(separate.offsets.ptr,separate.counts.ptr,separate.rows.ptr,
                idx.ptr,prompt,mt,p.offsets.ptr,p.counts.ptr,p.rows.ptr,tiles,p.ntiles.ptr);
        }
        dim3 grid(intermediate / 64, blocks);
        if (mt == 1) {
            xf_nv4_gu_silu<<<grid,128>>>(weights.ptr, scales.ptr, gains.ptr, x.ptr, p.rows.ptr, y,
                tiles,p.ntiles.ptr,p.offsets.ptr,p.counts.ptr,hidden,intermediate | (mt<<16));
        } else {
            xf_nv4_gu_silu_tc<<<grid,256>>>(weights.ptr, scales.ptr, gains.ptr, x.ptr, p.rows.ptr, y,
                tiles,p.ntiles.ptr,p.offsets.ptr,p.counts.ptr,hidden,intermediate | (mt<<16));
        }
        if (!merge) xf_nv4_decode_gu_silu<<<dim3(intermediate/32,picks),128>>>(weights.ptr,scales.ptr,gains.ptr,
            x.ptr+prompt*hidden,d,idx.ptr,active.ptr,1,hidden,intermediate);
        if (down) {
            // Keep the compact expert-major activation layout through both projections.
            // The synthetic down matrix uses the second half of the random code/scale buffers.
            const auto* w = weights.ptr + size_t(experts)*hidden*intermediate/2;
            const auto* sc = scales.ptr + size_t(experts)*hidden*intermediate/16;
            const dim3 dn_grid(hidden/128, blocks);
            const int kn = intermediate | (hidden << 16), nm = hidden | (mt << 16);
            if (mt == 1) {
                xf_nv4_tiles_m1<<<dn_grid,256>>>(w,sc,gains.ptr,y,nullptr,out,tiles,p.ntiles.ptr,
                    p.offsets.ptr,p.counts.ptr,kn,nm);
            } else if (combine && variant != 0) {
                xf_nv4_down_tc<<<dn_grid,256>>>(w,sc,gains.ptr,y,nullptr,out,tiles,p.ntiles.ptr,
                    p.offsets.ptr,p.counts.ptr,kn,nm);
            } else {
                xf_nv4_tc<<<dn_grid,256>>>(w,sc,gains.ptr,y,nullptr,out,tiles,p.ntiles.ptr,
                    p.offsets.ptr,p.counts.ptr,kn,nm);
            }
            if (!merge) xf_nv4_moe<<<dim3(hidden/64,picks),128>>>(w,sc,gains.ptr,d,intermediate,
                dec.ptr,idx.ptr,active.ptr,1,intermediate,hidden,hidden);
        }
        if (combine) {
            const int n = prompt + int(merge);
            // Use the input as a nonzero stand-in for the shared expert's output.
            xf_sg_combine<<<dim3(n,hidden/256),256>>>(result.ptr,out,x.ptr,cand.ptr,route_weights.ptr,
                nullptr,shared_gate.ptr,picks,hidden,n);
            if (!merge) xf_sg_combine<<<dim3(1,hidden/256),256>>>(result.ptr+prompt*hidden,dec.ptr,
                x.ptr+prompt*hidden,idx.ptr,route_weights.ptr+prompt*picks,slotmap.ptr,
                shared_gate.ptr+prompt,picks,hidden,1);
        } else if (variant == 2) split_projection<<<experts,128>>>(width,joint.ptr,p.offsets.ptr,p.counts.ptr,
            separate.offsets.ptr,separate.counts.ptr,idx.ptr,pf.ptr,dec.ptr);
        check(cudaGetLastError());
    };
    if (combine) {
        std::vector<uint16_t> ref(activations.size()), actual(ref.size());
        for (int v=0;v<3;++v) {
            check(cudaMemset(result.ptr,0x33+v,actual.size()*2));
            run(v);
            check(cudaMemcpy(actual.data(),result.ptr,actual.size()*2,cudaMemcpyDeviceToHost));
            if (v==0) ref=actual;
            if (actual != ref) {
                std::fprintf(stderr,"combine mismatch prompt=%d MT=%d variant=%d\n",prompt,mt,v);
                std::exit(1);
            }
        }
    }
    run(0); run(combine ? 2 : 1);
    std::vector<uint16_t> a(before.rows.size()*width), b(picks*width), c(after.rows.size()*width);
    check(cudaMemcpy(a.data(),pf.ptr,a.size()*2,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(),dec.ptr,b.size()*2,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.data(),joint.ptr,c.size()*2,cudaMemcpyDeviceToHost));
    for (int e=0;e<experts;++e) {
        for (int j=0;j<after.counts[e];++j) {
            const auto* ref = j < before.counts[e] ? a.data()+(before.offsets[e]+j)*width :
                b.data()+(std::find(decode.begin(),decode.end(),e)-decode.begin())*width;
            if (!std::equal(ref,ref+width,c.data()+(after.offsets[e]+j)*width)) {
                std::fprintf(stderr,"mismatch prompt=%d MT=%d expert=%d row=%d\n",prompt,mt,e,j);
                std::exit(1);
            }
        }
    }
    if (!combine) {
        check(cudaMemset(pf.ptr,0xa5,a.size()*2));
        check(cudaMemset(dec.ptr,0x5a,b.size()*2));
        check(cudaMemset(joint.ptr,0x33,c.size()*2));
        run(2);
        std::vector<uint16_t> actual_pf(a.size()), actual_dec(b.size());
        check(cudaMemcpy(actual_pf.data(),pf.ptr,a.size()*2,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual_dec.data(),dec.ptr,b.size()*2,cudaMemcpyDeviceToHost));
        if (actual_pf != a || actual_dec != b) {
            std::fprintf(stderr,"handoff mismatch prompt=%d MT=%d\n",prompt,mt);
            std::exit(1);
        }
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    for (int i=0;i<4;++i) {run(0);run(1);run(2);}
    for (int pair=0;pair<6;++pair) {
        float us[3];
        for (int j=0;j<3;++j) {
            int variant=(pair+j)%3;
            check(cudaEventRecord(start));
            for (int rep=0;rep<10;++rep) run(variant);
            check(cudaEventRecord(stop)); check(cudaEventSynchronize(stop));
            float ms; check(cudaEventElapsedTime(&ms,start,stop)); us[variant]=ms*100.f;
        }
        std::printf("%d,%d,%d,%.2f,%.2f,%.2f\n",prompt,mt,pair,us[0],us[1],us[2]);
    }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
}

int main(int argc, char** argv) {
    const bool combine = argc == 2 && std::string(argv[1]) == "--combine";
    const bool down = combine || (argc == 2 && std::string(argv[1]) == "--down");
    if (argc > 1 && !down) return 2;
    std::mt19937 random(8021);
    size_t n = size_t(experts)*intermediate*hidden;
    std::vector<uint8_t> w(n), s(n/8);
    // Generate packed, finite E2M1 weights and positive E4M3 scales.
    for (size_t i=0;i<w.size();i+=4) {auto v=random(); for (int j=0;j<4;++j) w[i+j]=uint8_t(v>>(8*j));}
    for (auto& v : s) v=uint8_t(24+random()%32);
    std::vector<float> g(3*experts);
    for(auto& v:g) v=0.03f+float(random()%997)*0.0001f;
    Buffer<uint8_t> weights(w), scales(s); Buffer<float> gains(g);
    if (combine) {
        std::puts("prompt_rows,mt,pair,separate_full_us,separate_partial_us,mixed_partial_us");
        for (int rows : {32,256,512,1024}) probe(true,true,rows,4,weights,scales,gains,random);
    } else {
        std::puts("prompt_rows,mt,pair,separate_us,mixed_us,with_handoff_us");
        for (int rows : {32, 256, 512}) for (int mt : {1,4}) probe(down,false,rows,mt,weights,scales,gains,random);
    }
}
