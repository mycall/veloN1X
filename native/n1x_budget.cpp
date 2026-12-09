#include <windows.h>
#include <psapi.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <cwchar>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvml.h>
#include <stdint.h>
#include <cstring>

using Microsoft::WRL::ComPtr;

#include "n1x_budget.h"

// Bind NVML to the serving thread's CUDA device once. The sampler thread can
// then read its sensor without creating a second CUDA context or polling an NPU.
class GpuThermometer {
    HMODULE library = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    decltype(&nvmlDeviceGetTemperatureV) temperature = nullptr;
    decltype(&nvmlShutdown) shutdown = nullptr;
    nvmlDevice_t gpu = nullptr;
    bool initialized = false;

public:
    GpuThermometer() {
        if (!library) return;
        auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(GetProcAddress(library, "nvmlInit_v2"));
        auto lookup = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(
            GetProcAddress(library, "nvmlDeviceGetHandleByPciBusId_v2"));
        temperature = reinterpret_cast<decltype(temperature)>(GetProcAddress(library, "nvmlDeviceGetTemperatureV"));
        shutdown = reinterpret_cast<decltype(shutdown)>(GetProcAddress(library, "nvmlShutdown"));
        int device;
        char bus[32];
        if (!init || !lookup || !temperature || !shutdown || cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetPCIBusId(bus, sizeof(bus), device) != cudaSuccess || init() != NVML_SUCCESS) return;
        initialized = true;
        if (lookup(bus, &gpu) != NVML_SUCCESS) gpu = nullptr;
    }
    ~GpuThermometer() {
        if (initialized) shutdown();
        if (library) FreeLibrary(library);
    }
    int celsius() const {
        nvmlTemperature_t reading{};
        reading.version = nvmlTemperature_v1;
        reading.sensorType = NVML_TEMPERATURE_GPU;
        if (!gpu || temperature(gpu, &reading) != NVML_SUCCESS) return -1;
        return reading.temperature;
    }
};

extern "C" int velo_n1x_gpu_temperature_c() {
    static const GpuThermometer sensor;
    return sensor.celsius();
}

extern "C" int velo_n1x_host_memory(uint64_t* available, uint64_t* commit) {
    PERFORMANCE_INFORMATION perf{};
    if (!GetPerformanceInfo(&perf, sizeof(perf))) return 1;
    *available = uint64_t(perf.PhysicalAvailable) * perf.PageSize;
    *commit = uint64_t(perf.CommitLimit - perf.CommitTotal) * perf.PageSize;
    return 0;
}

// WDDM can report the same CUDA free bytes to two processes. Read the adapter
// counters for the CUDA LUID so admission also sees memory held by other clients.
static bool adapter_usage(const LUID& luid, unsigned node, N1xBudget* out) {
    PDH_HQUERY query{};
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return false;
    PDH_HCOUNTER counters[2]{};
    const wchar_t* names[] = {L"Dedicated Usage", L"Shared Usage"};
    bool ok = true;
    for (int i = 0; ok && i < 2; ++i) {
        wchar_t path[160];
        swprintf_s(path, L"\\GPU Adapter Memory(luid_0x%08lx_0x%08lx_phys_%u)\\%ls",
                   static_cast<DWORD>(luid.HighPart), luid.LowPart, node, names[i]);
        ok = PdhAddEnglishCounterW(query, path, 0, &counters[i]) == ERROR_SUCCESS;
    }
    ok = ok && PdhCollectQueryData(query) == ERROR_SUCCESS;
    uint64_t* usage[] = {&out->adapter_dedicated_usage, &out->adapter_shared_usage};
    for (int i = 0; ok && i < 2; ++i) {
        PDH_RAW_COUNTER raw{};
        ok = PdhGetRawCounterValue(counters[i], nullptr, &raw) == ERROR_SUCCESS &&
             (raw.CStatus == PDH_CSTATUS_VALID_DATA || raw.CStatus == PDH_CSTATUS_NEW_DATA) &&
             raw.FirstValue >= 0;
        if (ok) *usage[i] = static_cast<uint64_t>(raw.FirstValue);
    }
    PdhCloseQuery(query);
    return ok;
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
        if (!adapter_usage(desc.AdapterLuid, node, out)) return 9;
        return velo_n1x_host_memory(&out->host_available, &out->commit_available) ? 8 : 0;
    }
}
