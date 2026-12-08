// The native FP4L plain step uploads inputs from pinned host memory on the
// legacy stream, executes eager work or a graph on a blocking compute stream,
// and reads results back into its input region before one legacy-stream wait.
#include <cuda.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {
constexpr int width = 16;
constexpr int embedding_width = 2560;

// Match Wp05Stage, including its separate speculative draft/readback region.
struct StepInputs {
    int tokens[width];
    int positions[width];
    int pairs[2 * width];
    int slot_ids[width];
    int reserved[8];
    std::uint16_t embeddings[width][embedding_width];
};
static_assert(sizeof(int) == 4);
static_assert(offsetof(StepInputs, embeddings) == (5 * width + 8) * 4);

struct Field {
    const char* name;
    std::size_t offset;
    std::size_t bytes;
};
constexpr std::array<Field, 5> fields{{
    {"tokens", offsetof(StepInputs, tokens), sizeof(StepInputs::tokens)},
    {"positions", offsetof(StepInputs, positions), sizeof(StepInputs::positions)},
    {"slot/position pairs", offsetof(StepInputs, pairs), sizeof(StepInputs::pairs)},
    {"slot IDs", offsetof(StepInputs, slot_ids), sizeof(StepInputs::slot_ids)},
    {"embeddings", offsetof(StepInputs, embeddings), sizeof(StepInputs::embeddings)},
}};
using DeviceInputs = std::array<CUdeviceptr, fields.size()>;

void check(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    std::fprintf(stderr, "%s failed (%d): %s\n", operation, static_cast<int>(status),
                 message ? message : "unknown CUDA error");
    std::exit(EXIT_FAILURE);
}
#define CU(call) check((call), #call)

// Snapshot all input rows, including their padding. The last operation models
// writing only the active argmax results. Position values, distinct from the
// input tokens, make a premature readback into the token region observable.
void enqueue_step(CUstream compute, const DeviceInputs& inputs, CUdeviceptr snapshot,
                  CUdeviceptr result, int active) {
    for (std::size_t i = 0; i < fields.size(); ++i) {
        CU(cuMemcpyDtoDAsync(snapshot + fields[i].offset, inputs[i], fields[i].bytes, compute));
    }
    CU(cuMemcpyDtoDAsync(result, inputs[1], active * sizeof(int), compute));
}

StepInputs make_inputs(int round, int active) {
    StepInputs expected{};
    for (int row = 0; row < active; ++row) {
        expected.tokens[row] = 100000 + 211 * round + row * 7;
        expected.positions[row] = (round * 2051 + row * 1021) % 65536;
        expected.slot_ids[row] = (row * 7 + round) % width;
        expected.pairs[row * 2] = expected.slot_ids[row];
        expected.pairs[row * 2 + 1] = expected.positions[row];
        for (int col = 0; col < embedding_width; ++col) {
            expected.embeddings[row][col] = static_cast<std::uint16_t>(round * 1303 + row * 733 + col * 67);
        }
    }
    return expected;
}
} // namespace

int main() {
    CU(cuInit(0));
    CUdevice device{};
    CU(cuDeviceGet(&device, 0));
    CUcontext context{};
    CU(cuDevicePrimaryCtxRetain(&context, device));
    CU(cuCtxSetCurrent(context));
    CUstream compute{};
    CU(cuStreamCreate(&compute, CU_STREAM_DEFAULT));
    CUstream legacy = nullptr;

    void* input_memory = nullptr;
    void* observed = nullptr;
    CU(cuMemHostAlloc(&input_memory, sizeof(StepInputs), 0));
    CU(cuMemHostAlloc(&observed, sizeof(StepInputs), 0));
    auto* stage = new (input_memory) StepInputs{};
    DeviceInputs inputs{};
    for (std::size_t i = 0; i < fields.size(); ++i) CU(cuMemAlloc(&inputs[i], fields[i].bytes));
    CUdeviceptr snapshot{}, result{};
    CU(cuMemAlloc(&snapshot, sizeof(StepInputs)));
    CU(cuMemsetD8(snapshot, 0, sizeof(StepInputs)));
    CU(cuMemAlloc(&result, sizeof(stage->tokens)));
    std::array<int, width> expected_ids;
    expected_ids.fill(-1);
    CU(cuMemcpyHtoD(result, expected_ids.data(), sizeof(stage->tokens)));

    std::array<CUgraphExec, width + 1> graphs{};
    int eager = 0, replays = 0;
    for (int round = 0; round < 128; ++round) {
        const int active = 1 + (13 * round) % width;
        const StepInputs expected = make_inputs(round, active);
        *stage = expected;
        for (int row = 0; row < active; ++row) expected_ids[row] = expected.positions[row];
        for (std::size_t i = 0; i < fields.size(); ++i) {
            const auto* src = static_cast<const std::byte*>(input_memory) + fields[i].offset;
            CU(cuMemcpyHtoDAsync(inputs[i], src, fields[i].bytes, legacy));
        }
        if (graphs[active]) {
            CU(cuGraphLaunch(graphs[active], compute));
            ++replays;
        } else {
            enqueue_step(compute, inputs, snapshot, result, active);
            ++eager;
        }
        CU(cuMemcpyDtoHAsync(stage->tokens, result, sizeof(stage->tokens), legacy));
        CU(cuMemcpyDtoHAsync(observed, snapshot, sizeof(StepInputs), legacy));
        CU(cuStreamSynchronize(legacy));

        for (int row = 0; row < width; ++row) {
            if (stage->tokens[row] != expected_ids[row]) {
                std::fprintf(stderr, "round %d width %d row %d: readback %d, expected %d\n",
                             round, active, row, stage->tokens[row], expected_ids[row]);
                return EXIT_FAILURE;
            }
        }
        for (const Field& field : fields) {
            const auto* actual = static_cast<const std::byte*>(observed) + field.offset;
            const auto* wanted = reinterpret_cast<const std::byte*>(&expected) + field.offset;
            if (std::memcmp(actual, wanted, field.bytes) != 0) {
                std::fprintf(stderr, "round %d width %d: device observed incorrect %s\n", round, active, field.name);
                return EXIT_FAILURE;
            }
        }
        if (!graphs[active]) {
            CUgraph graph{};
            CU(cuStreamBeginCapture(compute, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
            enqueue_step(compute, inputs, snapshot, result, active);
            CU(cuStreamEndCapture(compute, &graph));
            CU(cuGraphInstantiate(&graphs[active], graph, 0));
            CU(cuGraphDestroy(graph));
        }
    }

    // Fail after a successful enqueue. Drain before allowing the host to reuse
    // the stage, as the production path does when it sees an in-flight region.
    stage->tokens[0] = 12345;
    CU(cuMemcpyHtoDAsync(inputs[0], stage->tokens, sizeof(int), legacy));
    const CUresult failed = cuMemcpyHtoDAsync(0, stage->tokens, sizeof(int), legacy);
    if (failed != CUDA_ERROR_INVALID_VALUE) {
        std::fprintf(stderr, "expected invalid destination, got CUDA status %d\n", static_cast<int>(failed));
        return EXIT_FAILURE;
    }
    CU(cuStreamSynchronize(compute));
    CU(cuStreamSynchronize(legacy));
    stage->tokens[0] = -1;
    int recovered = 0;
    CU(cuMemcpyDtoH(&recovered, inputs[0], sizeof(recovered)));
    if (recovered != 12345) {
        std::fprintf(stderr, "partial enqueue recovery read %d, expected 12345\n", recovered);
        return EXIT_FAILURE;
    }
    for (auto graph : graphs) if (graph) CU(cuGraphExecDestroy(graph));
    for (auto buf : inputs) CU(cuMemFree(buf));
    CU(cuMemFree(snapshot));
    CU(cuMemFree(result));
    CU(cuMemFreeHost(observed));
    CU(cuMemFreeHost(input_memory));
    CU(cuStreamDestroy(compute));
    CU(cuDevicePrimaryCtxRelease(device));
    std::printf("Pinned plain decode staging passed: %d eager steps and %d graph replays, widths 1..%d, partial enqueue recovery\n",
                eager, replays, width);
    return EXIT_SUCCESS;
}
