// Compare the shipped general softmax with the existing 512-expert specialization.
#include "../../kernels/gpu_fp4l_n1x.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

int main(int argc, char** argv) {
    if (argc > 2) return 2;
    const int rows = argc == 2 ? std::atoi(argv[1]) : 1024;
    if (rows < 4 || rows > 65536) return 2;
    const int n = rows*10;
    std::mt19937 rng(8021);
    std::vector<float> input(rows*512);
    for (auto& x : input) x = (int(rng()%4001)-2000)*0.01f;
    std::fill_n(input.begin(), 512, 1.f);
    std::fill_n(input.begin()+512, 512, -INFINITY);
    input[1024] = NAN;
    input[1536] = INFINITY;
    int* ids;
    float *weights, *logits;
    check(cudaMalloc(&ids, 2*n*sizeof(int)));
    check(cudaMalloc(&weights, 2*n*sizeof(float)));
    check(cudaMalloc(&logits, input.size()*sizeof(float)));
    check(cudaMemcpy(logits,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto run = [&](bool reuse) {
        constexpr int sm = 5120;
        if (reuse) xf_router_prefill_512<<<rows,256,sm,stream>>>(ids+n,weights+n,logits);
        else xf_router_topk<<<rows,256,sm,stream>>>(ids,weights,logits,512,10,rows);
    };
    run(false); run(true);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
    std::vector<int> idx(2*n);
    std::vector<float> w(2*n);
    check(cudaMemcpy(idx.data(),ids,2*n*sizeof(int),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(w.data(),weights,2*n*sizeof(float),cudaMemcpyDeviceToHost));
    if (std::memcmp(idx.data(),idx.data()+n,n*sizeof(int)) ||
        std::memcmp(w.data(),w.data()+n,n*sizeof(float))) {
        std::fprintf(stderr, "router ID or weight mismatch\n");
        return 1;
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    cudaGraph_t graphs[2];
    cudaGraphExec_t executions[2];
    for (int arm=0; arm<2; ++arm) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i=0; i<100; ++i) run(arm);
        check(cudaStreamEndCapture(stream, &graphs[arm]));
        check(cudaGraphInstantiate(&executions[arm], graphs[arm], nullptr, nullptr, 0));
        check(cudaGraphLaunch(executions[arm], stream));
    }
    check(cudaStreamSynchronize(stream));
    std::puts("pair,general_us,reuse_us");
    for (int pair=0; pair<12; ++pair) {
        float us[2];
        for (int j=0; j<2; ++j) {
            int arm=(pair+j)%2;
            check(cudaEventRecord(start, stream));
            check(cudaGraphLaunch(executions[arm], stream));
            check(cudaEventRecord(stop, stream)); check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            us[arm]=ms*10;
        }
        std::printf("%d,%.3f,%.3f\n",pair,us[0],us[1]);
    }
    for (int arm=0; arm<2; ++arm) {
        check(cudaGraphExecDestroy(executions[arm]));
        check(cudaGraphDestroy(graphs[arm]));
    }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
    check(cudaStreamDestroy(stream));
    check(cudaFree(ids)); check(cudaFree(weights)); check(cudaFree(logits));
}
