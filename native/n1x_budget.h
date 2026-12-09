#pragma once
#include <stdint.h>

struct N1xBudget {
    uint64_t dedicated, shared, local_budget, local_usage, cuda_free, cuda_total;
    uint64_t host_available, commit_available;
    uint64_t adapter_dedicated_usage, adapter_shared_usage;
};
extern "C" int velo_n1x_budget(N1xBudget* out);
extern "C" int velo_n1x_host_memory(uint64_t* available, uint64_t* commit);
extern "C" int velo_n1x_gpu_temperature_c();
