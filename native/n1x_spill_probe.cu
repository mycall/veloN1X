// Run on an otherwise idle N1X. Hold every allocation until its contents have been checked.
#include "n1x_budget.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <chrono>

constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t host_floor = 6 * GiB, gpu_floor = 5 * GiB;
static void check(cudaError_t result) {
    if (result != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(result)); std::exit(2); }
}
static N1xBudget sample() {
    N1xBudget b{};
    if (int stage = velo_n1x_budget(&b)) {
        std::fprintf(stderr, "Budget sampling failed at stage %d\n", stage); std::exit(2);
    }
    return b;
}
static void report(const char* phase, uint64_t held, const N1xBudget& b) {
    std::printf("%s,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", phase,
        (unsigned long long)held,(unsigned long long)b.local_budget,(unsigned long long)b.local_usage,
        (unsigned long long)b.cuda_free,(unsigned long long)b.host_available,(unsigned long long)b.commit_available,
        (unsigned long long)b.adapter_dedicated_usage,(unsigned long long)b.adapter_shared_usage);
    std::fflush(stdout);
}
static bool room(const N1xBudget& b, uint64_t next) {
    const uint64_t dedicated = b.dedicated - std::min(b.dedicated, b.adapter_dedicated_usage);
    const uint64_t shared = b.shared - std::min(b.shared, b.adapter_shared_usage);
    return dedicated + shared >= gpu_floor + next && b.cuda_free >= gpu_floor + next && b.local_budget >= b.local_usage + gpu_floor + next &&
           std::min(b.host_available,b.commit_available) >= host_floor + next;
}
__global__ void pattern(uint32_t* p, uint32_t words, uint32_t block, uint32_t offset, bool verify, uint32_t* errors) {
    for (uint32_t i=blockIdx.x*blockDim.x+threadIdx.x; i<words; i+=gridDim.x*blockDim.x) {
        uint32_t want=(i+offset)*0x9e3779b1u ^ (block+1)*0x85ebca6bu;
        if (!verify) p[i]=want;
        else if (p[i]!=want) atomicOr(errors, 1u);
    }
}
static void touch(uint32_t* p, uint32_t block, bool verify, uint32_t* errors) {
    constexpr uint32_t words=(64u << 20)/sizeof(uint32_t);
    for (uint32_t off=0; off<GiB/sizeof(uint32_t); off+=words) {
        pattern<<<512,256>>>(p+off,words,block,off,verify,errors);
        check(cudaGetLastError());
    }
    check(cudaDeviceSynchronize());
}
int main(int argc, char** argv) {
    const unsigned target = argc >= 2 ? (unsigned)std::strtoul(argv[1], nullptr, 10) : 97;
    const unsigned hold_seconds = argc == 3 ? (unsigned)std::strtoul(argv[2], nullptr, 10) : 0;
    if (argc > 3 || target < 1 || target > 100 || hold_seconds > 120) return 2;
    uint32_t* errors=nullptr;
    check(cudaMalloc(&errors,sizeof(*errors))); check(cudaMemset(errors,0,sizeof(*errors)));
    std::vector<uint32_t*> blocks;
    std::puts("phase,held_bytes,dxgi_budget,dxgi_usage,cuda_free,host_available,commit_available,adapter_dedicated_usage,adapter_shared_usage");
    report("start",0,sample());
    while (blocks.size()<target && room(sample(),GiB)) {
        uint32_t* p=nullptr;
        auto rc=cudaMalloc(&p,GiB);
        if (rc!=cudaSuccess) {std::fprintf(stderr,"Allocation stopped: %s\n",cudaGetErrorString(rc));break;}
        blocks.push_back(p);
        touch(p,(uint32_t)blocks.size()-1,false,errors);
        report("written",blocks.size()*GiB,sample());
    }
    bool verified=true;
    for (unsigned i=0;i<blocks.size();i++) {
        if (!room(sample(),0)) { verified=false; break; }
        touch(blocks[i],i,true,errors);
    }
    uint32_t mismatch=1;
    check(cudaMemcpy(&mismatch,errors,sizeof(mismatch),cudaMemcpyDeviceToHost));
    verified=verified && mismatch==0;
    report(verified?"verified":"incomplete",blocks.size()*GiB,sample());
    for (unsigned second = 0; verified && blocks.size() == target && second < hold_seconds; ++second) {
        auto budget = sample();
        if (!room(budget, 0)) { verified = false; break; }
        report("hold", blocks.size() * GiB, budget);
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    for (auto p:blocks) check(cudaFree(p));
    check(cudaFree(errors)); check(cudaDeviceSynchronize()); report("released",0,sample());
    return verified && blocks.size()==target ? 0 : 1;
}
