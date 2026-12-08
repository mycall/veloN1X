#include <windows.h>
#include <psapi.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <cstring>

using Microsoft::WRL::ComPtr;

struct N1xBudget {
    uint64_t dedicated, shared, local_budget, local_usage, cuda_free, cuda_total;
    uint64_t host_available, commit_available;
};

extern "C" int velo_n1x_host_memory(uint64_t* available, uint64_t* commit) {
    PERFORMANCE_INFORMATION perf{};
    if (!GetPerformanceInfo(&perf, sizeof(perf))) return 1;
    *available = uint64_t(perf.PhysicalAvailable) * perf.PageSize;
    *commit = uint64_t(perf.CommitLimit - perf.CommitTotal) * perf.PageSize;
    return 0;
}

extern "C" int velo_n1x_budget(N1xBudget* out) {
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return 1;
    char luid[sizeof(LUID)];
    unsigned int mask;
    CUdevice adapter_device;
    if (cuDeviceGet(&adapter_device, device) != CUDA_SUCCESS ||
        cuDeviceGetLuid(luid, &mask, adapter_device) != CUDA_SUCCESS || !mask) return 2;
    unsigned int node = 0;
    while ((mask & (1u << node)) == 0) ++node;

    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 3;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumAdapters1(i, &adapter))) return 4;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc))) return 5;
        if (std::memcmp(luid, &desc.AdapterLuid, sizeof(LUID)) != 0) continue;
        ComPtr<IDXGIAdapter3> adapter3;
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (FAILED(adapter.As(&adapter3)) ||
            FAILED(adapter3->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return 6;
        size_t free_bytes, total_bytes;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 7;
        out->dedicated = desc.DedicatedVideoMemory;
        out->shared = desc.SharedSystemMemory;
        out->local_budget = info.Budget;
        out->local_usage = info.CurrentUsage;
        out->cuda_free = free_bytes;
        out->cuda_total = total_bytes;
        return velo_n1x_host_memory(&out->host_available, &out->commit_available) ? 8 : 0;
    }
}
