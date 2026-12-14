// Native N1X down projection. Compare identical compact routes and FP16 bits.
#include "../../kernels/gpu_fp4l_n1x.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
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

constexpr int H = 2560, K = 640, E = 512;

static void probe(const std::vector<int>& counts, int mt, const uint8_t* w, const uint8_t* s,
                  const float* gs, std::mt19937& rng, const char* label) {
    std::vector<int> tiles, offsets;
    int rows = 0;
    for (int e = 0; e < E; ++e) {
        offsets.push_back(rows);
        rows += counts[e];
        for (int r = 0; r < counts[e]; r += mt * 16) {
            tiles.push_back(e);
            tiles.push_back(r / (mt * 16));
        }
    }
    int blocks = int(tiles.size() / 2);
    Buffer<int> cnt(counts), off(offsets), t(tiles), nt(std::vector<int>{blocks});
    std::vector<__half> input(rows * K);
    for (auto& v : input) v = __float2half((int(rng() % 2001) - 1000) * 0.001f);
    Buffer<__half> x(input), a(rows * H), b(rows * H);
    size_t bytes = size_t(rows) * H * 2;
    check(cudaMemset(a.ptr, 0xa5, bytes));
    check(cudaMemset(b.ptr, 0x5a, bytes));
    auto run = [&](int partial) {
        dim3 grid(H / 128, blocks);
        const int kn = K | (H << 16), nm = H | (mt << 16);
        if (partial) xf_nv4_down_tc<<<grid,256>>>(w,s,gs,x.ptr,nullptr,b.ptr,t.ptr,nt.ptr,off.ptr,cnt.ptr,kn,nm);
        else xf_nv4_tc<<<grid,256>>>(w,s,gs,x.ptr,nullptr,a.ptr,t.ptr,nt.ptr,off.ptr,cnt.ptr,kn,nm);
        check(cudaGetLastError());
    };
    run(0);
    run(1);
    std::vector<uint16_t> ref(rows * H), actual(rows * H);
    check(cudaMemcpy(ref.data(), a.ptr, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data(), b.ptr, bytes, cudaMemcpyDeviceToHost));
    if (ref != actual) {
        auto i = std::mismatch(ref.begin(), ref.end(), actual.begin()).first - ref.begin();
        std::fprintf(stderr, "mismatch %s MT%d at %lld\n", label, mt, (long long)i);
        std::exit(1);
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int j = 0; j < 4; ++j) { run(0); run(1); }
    for (int pair = 0; pair < 8; ++pair) {
        float us[2];
        for (int j = 0; j < 2; ++j) {
            int v = (pair + j) % 2;
            check(cudaEventRecord(start));
            for (int rep = 0; rep < 10; ++rep) run(v);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            us[v] = ms * 100.f;
        }
        std::printf("%s,%d,%d,%d,%.2f,%.2f\n", label, rows, mt, pair, us[0], us[1]);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}

// Rotate expert sets so consecutive launches do not repeatedly hit the same
// weights in cache. Compare every output before collecting device timings.
static void single_row(const uint8_t* w, const uint8_t* s, const float* gs, std::mt19937& rng) {
    constexpr int top = 10, groups = 32;
    std::vector<int> experts(groups * top);
    for (int i = 0; i < groups * top; ++i) experts[i] = (i * 173 + 511) % E;
    Buffer<int> idx(experts), active(std::vector<int>{top});
    std::vector<__half> input(top * K);
    for (auto& v : input) v = __float2half((int(rng() % 2001) - 1000) * 0.001f);
    Buffer<__half> x(input), a(top * H), b(top * H);
    auto run = [&](int variant, int group) {
        const int* ids = idx.ptr + group * top;
        const dim3 grid(H / 64, top);
        if (variant) xf_nv4_down_single<<<grid,128>>>(w,s,gs,x.ptr,b.ptr,ids,active.ptr);
        else xf_nv4_moe<<<grid,128>>>(w,s,gs,x.ptr,K,a.ptr,ids,active.ptr,1,K,H,H);
        check(cudaGetLastError());
    };
    std::vector<uint16_t> ref(top * H), got(top * H);
    constexpr size_t bytes = top * H * sizeof(uint16_t);
    for (int g = 0; g < groups; ++g) {
        check(cudaMemset(a.ptr, 0xa5, bytes));
        check(cudaMemset(b.ptr, 0x5a, bytes));
        run(0, g);
        run(1, g);
        check(cudaMemcpy(ref.data(), a.ptr, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(), b.ptr, bytes, cudaMemcpyDeviceToHost));
        if (ref != got) {
            std::fprintf(stderr, "single-row mismatch in expert group %d\n", g);
            std::exit(1);
        }
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::puts("pair,generic_us,single_us");
    for (int pair = 0; pair < 42; ++pair) {
        float us[2];
        for (int j = 0; j < 2; ++j) {
            int v = (pair + j) % 2;
            check(cudaEventRecord(start));
            for (int g = 0; g < groups; ++g) run(v, g);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            us[v] = ms * 1000.f / groups;
        }
        if (pair) std::printf("%d,%.3f,%.3f\n", pair, us[0], us[1]);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--single"))) {
        std::fprintf(stderr, "Usage: down_tiles.exe [--single]\n");
        return 2;
    }
    std::mt19937 rng(4831);
    std::vector<uint8_t> codes(size_t(E)*K*H/2), scales(codes.size()/8);
    for (auto& v : codes) v = uint8_t(rng());
    for (auto& v : scales) v = uint8_t(24 + rng()%32);
    std::vector<float> gains(3*E);
    for (auto& v : gains) v = 0.03f + float(rng()%997)*0.0001f;
    Buffer<uint8_t> w(codes), s(scales);
    Buffer<float> gs(gains);
    if (argc == 2) {
        single_row(w.ptr, s.ptr, gs.ptr, rng);
        return 0;
    }
    std::puts("distribution,routes,mt,pair,full_us,partial_us");
    std::vector<int> counts(E);
    // Exercise every tail and the transition to the next list entry.
    for (int e = 0; e <= 129; ++e) counts[e] = e;
    for (int mt : {4,8}) probe(counts, mt, w.ptr, s.ptr, gs.ptr, rng, "tails");
    for (int prompt : {512,1024,2048}) {
        for (bool skew : {false,true}) {
            std::fill(counts.begin(), counts.end(), 0);
            for (int i = 0; i < prompt; ++i) {
                bool used[E] = {};
                for (int j = 0; j < 10; ++j) {
                    int e;
                    do { e = int(rng() % ((skew && j < 5) ? 32 : E)); } while (used[e]);
                    used[e] = true;
                    ++counts[e];
                }
            }
            probe(counts, 4, w.ptr, s.ptr, gs.ptr, rng, skew ? "skew" : "uniform");
        }
    }
}
