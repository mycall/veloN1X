// Compare the N1X dense QSA key append with the original two kernels in the release PTX.
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int key_width = 128;
constexpr int projection_width = 640;
constexpr int guard_words = 63;
constexpr uint16_t sentinel = 0x7a5a;

void check_cuda(CUresult status, const char* operation) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        std::fprintf(stderr, "%s: %s\n", operation, message ? message : "unknown CUDA error");
        std::exit(2);
    }
}
#define CUDA_CHECK(call) check_cuda((call), #call)

// Free every fixture allocation while its CUDA context is still current.
struct FixtureMemory {
    std::vector<CUdeviceptr> allocations;

    template<class T> CUdeviceptr upload(const std::vector<T>& values) {
        CUdeviceptr buffer = 0;
        const size_t bytes = values.size() * sizeof(T);
        CUDA_CHECK(cuMemAlloc(&buffer, bytes));
        allocations.push_back(buffer);
        CUDA_CHECK(cuMemcpyHtoD(buffer, values.data(), bytes));
        return buffer;
    }
    ~FixtureMemory() {
        for (CUdeviceptr buffer : allocations) CUDA_CHECK(cuMemFree(buffer));
    }
};

template<class T> std::vector<T> download(CUdeviceptr buffer, size_t count) {
    std::vector<T> values(count);
    CUDA_CHECK(cuMemcpyDtoH(values.data(), buffer, count * sizeof(T)));
    return values;
}

template<class T> void expect_same(const char* name, const std::vector<T>& expected, const std::vector<T>& actual) {
    if (expected.size() != actual.size()) {
        std::fprintf(stderr, "%s size differs: %zu versus %zu\n", name, expected.size(), actual.size());
        std::exit(3);
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::memcmp(&expected[i], &actual[i], sizeof(T))) {
            std::fprintf(stderr, "%s differs at element %zu\n", name, i);
            std::exit(3);
        }
    }
    std::printf("%s: %zu elements matched bit-for-bit\n", name, actual.size());
}

CUfunction lookup(CUmodule module, const char* name) {
    CUfunction function;
    check_cuda(cuModuleGetFunction(&function, module, name), name);
    return function;
}

template<class... Args>
void enqueue(CUfunction function, int blocks_x, int blocks_y, int threads, Args... arguments) {
    void* parameters[] = {static_cast<void*>(&arguments)...};
    CUDA_CHECK(cuLaunchKernel(function, blocks_x, blocks_y, 1, threads, 1, 1, 0, nullptr, parameters, nullptr));
}

template<class... Args>
void launch(CUfunction function, int blocks_x, int blocks_y, int threads, Args... arguments) {
    enqueue(function, blocks_x, blocks_y, threads, arguments...);
    CUDA_CHECK(cuCtxSynchronize());
}

int blocks_for(int count, int per_block) {
    return (count + per_block - 1) / per_block;
}

struct Kernels {
    CUfunction convert, write_bf16, write_direct, pool, score, select;
};

// Driver ABI of QsaParams in kernels/gpu_batch/14_qsa_indexer.cuh.
struct QsaParams {
    CUdeviceptr cosine, sine, key_weights, query_weights;
    float epsilon;
    int head_dim, query_heads, rotary_dim, compression_ratio, top_k, selection_stride, padding;
    CUdeviceptr mrope;
};
static_assert(sizeof(QsaParams) == 72);

void append_keys(const Kernels& kernels, bool direct, CUdeviceptr raw, CUdeviceptr projection, CUdeviceptr staged,
                 CUdeviceptr positions, CUdeviceptr slots, int stride, int rows) {
    const int blocks = blocks_for(rows * key_width, 256);
    if (direct) {
        launch(kernels.write_direct, blocks, 1, 256, raw, projection, positions, slots,
               stride, projection_width, key_width, rows);
    } else {
        const int values = rows * projection_width;
        launch(kernels.convert, blocks_for(values, 256), 1, 256, staged, projection, int64_t(values));
        launch(kernels.write_bf16, blocks, 1, 256, raw, staged, positions, slots, stride, 0,
               projection_width, projection_width - key_width, key_width, rows);
    }
}

void test_fp16_patterns(const Kernels& kernels) {
    constexpr int rows = 517, stride = 520, slots = 3;
    constexpr int cache_words = slots * stride * key_width;
    std::vector<uint16_t> projection(rows * projection_width, 0x0bad);
    std::vector<int> positions(rows), slot_ids(rows);
    for (int row = 0; row < rows; ++row) {
        positions[row] = row;
        slot_ids[row] = row % 2;
        // All 65,536 FP16 bit patterns occur in the first 512 valid rows.
        for (int column = 0; column < key_width; ++column)
            projection[(row + 1) * projection_width - key_width + column] = uint16_t(row * key_width + column);
    }
    positions[512] = -1;
    positions[514] = stride;
    positions[516] = stride + 1;
    FixtureMemory memory;
    auto input = memory.upload(projection);
    auto staged = memory.upload(std::vector<uint16_t>(rows * projection_width));
    auto pos = memory.upload(positions);
    auto slot = memory.upload(slot_ids);
    const std::vector<uint16_t> empty(cache_words + 2 * guard_words, sentinel);
    std::vector<uint16_t> output[2];
    for (int direct = 0; direct < 2; ++direct) {
        auto storage = memory.upload(empty);
        append_keys(kernels, direct != 0, storage + guard_words * sizeof(uint16_t), input, staged, pos, slot, stride, rows);
        output[direct] = download<uint16_t>(storage, empty.size());
    }
    expect_same("FP16 patterns and guarded key cache", output[0], output[1]);
    std::vector<bool> written(slots * stride, false);
    for (int row = 0; row < rows; ++row)
        if (positions[row] >= 0 && positions[row] < stride) written[slot_ids[row] * stride + positions[row]] = true;
    for (int i = 0; i < int(empty.size()); ++i) {
        const bool guard = i < guard_words || i >= cache_words + guard_words;
        if ((guard || !written[(i - guard_words) / key_width]) && output[1][i] != sentinel) {
            std::fprintf(stderr, "Unexpected key write at word %d\n", i);
            std::exit(3);
        }
    }
}

void test_sparse_boundary(const Kernels& kernels) {
    constexpr int slots = 2, dense_positions = 2052, positions_per_slot = 2060, stride = 2064;
    constexpr int ratio = 4, top_k = 512, selection_stride = ratio * top_k + ratio - 1;
    constexpr int blocks_per_slot = stride / ratio, pooled_blocks = positions_per_slot / ratio;
    constexpr int total_rows = slots * positions_per_slot, dense_rows = slots * dense_positions;
    constexpr int rotary_dim = 64, query_count = 4;
    const std::vector<int> query_positions{2051, 2052, 2056, 2059}, query_slots{0, 1, 0, 1};
    std::vector<uint16_t> projection(total_rows * projection_width);
    std::vector<int> positions(total_rows), slot_ids(total_rows);
    uint32_t seed = 47;
    for (int row = 0; row < total_rows; ++row) {
        positions[row] = row / slots;
        slot_ids[row] = row % slots;
        for (int column = 0; column < projection_width; ++column) {
            seed = seed * 1664525u + 1013904223u;
            projection[row * projection_width + column] = uint16_t(((seed >> 31) << 15) | 0x3600 | ((seed >> 12) & 0x7ff));
        }
    }
    FixtureMemory memory;
    auto input = memory.upload(projection);
    auto staged = memory.upload(std::vector<uint16_t>(total_rows * projection_width));
    auto pos = memory.upload(positions);
    auto slot = memory.upload(slot_ids);
    auto cosine = memory.upload(std::vector<float>(stride * rotary_dim, 1.0f));
    auto sine = memory.upload(std::vector<float>(stride * rotary_dim, 0.0f));
    auto weights = memory.upload(std::vector<float>(key_width, 0.0f));
    QsaParams params{cosine, sine, weights, weights, 1.0e-6f, key_width, 4, rotary_dim, ratio, top_k, selection_stride, 0, 0};
    auto device_params = memory.upload(std::vector<QsaParams>{params});
    auto query_pos = memory.upload(query_positions);
    auto query_slot = memory.upload(query_slots);
    auto queries = memory.upload(std::vector<uint16_t>(query_count * projection_width, 0x3f00));
    struct Output {
        std::vector<uint16_t> raw, pooled;
        std::vector<float> scores;
        std::vector<int> selected, last_index;
    } output[2];
    for (int direct = 0; direct < 2; ++direct) {
        const int raw_words = slots * stride * key_width + 2 * guard_words;
        auto storage = memory.upload(std::vector<uint16_t>(raw_words, sentinel));
        auto raw = storage + guard_words * sizeof(uint16_t);
        // Each slot crosses from the dense prefix into sparse attention with a shared cache.
        // Both arms switch to the original BF16 append for the eight sparse rows per slot.
        append_keys(kernels, direct != 0, raw, input, staged, pos, slot, stride, dense_rows);
        append_keys(kernels, false, raw, input + sizeof(uint16_t) * dense_rows * projection_width, staged,
                    pos + sizeof(int) * dense_rows, slot + sizeof(int) * dense_rows, stride, total_rows - dense_rows);
        const int pool_words = slots * blocks_per_slot * key_width;
        auto pool = memory.upload(std::vector<uint16_t>(pool_words, sentinel));
        for (int s = 0; s < slots; ++s)
            launch(kernels.pool, blocks_for(pooled_blocks, 8), 1, 256,
                   pool + sizeof(uint16_t) * s * blocks_per_slot * key_width, raw + sizeof(uint16_t) * s * stride * key_width,
                   device_params, 0, pooled_blocks, s);
        auto scores = memory.upload(std::vector<float>(query_count * blocks_per_slot, -1111.0f));
        auto selected = memory.upload(std::vector<int>(query_count * selection_stride, -177));
        auto last_index = memory.upload(std::vector<int>(query_count, -1));
        const int64_t geometry = stride | (int64_t(projection_width) << 20) | (int64_t(blocks_per_slot) << 40);
        launch(kernels.score, blocks_for(blocks_per_slot, 8), query_count, 256,
               scores, queries, pool, query_pos, query_slot, device_params, geometry);
        launch(kernels.select, query_count, 1, 1024, selected, last_index, scores, query_pos, device_params, blocks_per_slot, 0);
        output[direct] = {download<uint16_t>(storage, raw_words), download<uint16_t>(pool, pool_words),
                          download<float>(scores, query_count * blocks_per_slot), download<int>(selected, query_count * selection_stride),
                          download<int>(last_index, query_count)};
    }
    expect_same("Raw keys at the sparse boundary", output[0].raw, output[1].raw);
    expect_same("Pooled keys", output[0].pooled, output[1].pooled);
    expect_same("Block scores", output[0].scores, output[1].scores);
    expect_same("Selected positions", output[0].selected, output[1].selected);
    expect_same("Last selected index", output[0].last_index, output[1].last_index);
    for (int q = 0; q < query_count; ++q) {
        const int visible = query_positions[q] + 1;
        const int count = std::min(visible / ratio, top_k) * ratio + visible % ratio;
        const auto begin = output[1].selected.begin() + q * selection_stride;
        if (output[1].last_index[q] != count - 1 || begin[0] < 0 || begin[count - 1] >= visible ||
            !std::is_sorted(begin, begin + count) || std::adjacent_find(begin, begin + count) != begin + count) {
            std::fprintf(stderr, "Invalid selection at position %d in slot %d\n", query_positions[q], query_slots[q]);
            std::exit(3);
        }
    }
}

// Four splits of 2,051 entries represent the normal Q8 path. Two splits
// additionally exercise a second shared ID tile. Compare every FP32 partial.
void test_q8_gather(CUmodule module, int splits, int positions = 8192, bool benchmark = false) {
    constexpr int heads = 24, kv_heads = 2, hd = 256, slots = 2;
    constexpr int selected = 2051, row_bytes = hd + 16;
    const std::vector<int> counts{0, 1, 9, 10, 11, 512, 513, 528, 529, 1027, 2048, selected};
    const int rows = benchmark ? 512 : int(counts.size());
    std::vector<int> last(rows), ids(rows * selected, -1), slotpos(rows * 2);
    std::vector<float> query(rows * heads * hd);
    std::vector<uint8_t> kv(slots * 2 * kv_heads * positions * row_bytes);
    for (int r = 0; r < rows; ++r) {
        last[r] = benchmark ? 2047 + r % 4 : counts[r] - 1;
        slotpos[r * 2] = r % slots;
        slotpos[r * 2 + 1] = positions - rows + r;
        for (int i = 0; i <= last[r]; ++i) {
            if (!benchmark && r % 3 == 0 && i % 19 == 0) continue;
            ids[r * selected + i] = benchmark
                ? (i < 2048 ? (i / 4) * ((positions - rows) / 512) + i % 4 : positions - rows + r - (last[r] - i))
                : i * 3 + r;
        }
    }
    uint32_t state = 6701;
    auto next = [&]() { state = 1664525u * state + 1013904223u; return state >> 24; };
    for (float& x : query) x = (int(next()) - 128) / 128.f;
    for (size_t i = 0; i < kv.size(); ++i) {
        // Vary quantized codes and keep each little-endian half scale finite.
        kv[i] = uint8_t(i % row_bytes >= hd && (i & 1) ? 0x30 + next() % 12 : next());
    }
    FixtureMemory mem;
    const auto q = mem.upload(query), cache = mem.upload(kv), sel = mem.upload(ids);
    const auto last_id = mem.upload(last), sp = mem.upload(slotpos);
    // The selection width sets bit 31. Shift in u64 to preserve the upper cache descriptor.
    const uint64_t geom = (uint64_t((3u << 28) | positions) << 32) | (uint64_t(selected) << 20) | splits;
    const int shape = (hd << 16) | blocks_for(selected, splits);
    const int partials = rows * heads * splits;
    const int words = partials * (hd + 2);
    const CUfunction kernels[] = {lookup(module, "xq_attn_sel_pq8"), lookup(module, "xq_attn_sel_pq8_n1x")};
    const CUdeviceptr outputs[] = {mem.upload(std::vector<uint32_t>(words, 0x7fc00001u)),
                                   mem.upload(std::vector<uint32_t>(words, 0x7fc00002u))};
    auto gather = [&](int variant) {
        const auto dst = outputs[variant];
        enqueue(kernels[variant], rows * kv_heads * splits, 1, 128,
                dst, dst + 4 * partials, dst + 8 * partials, q, cache, sel, last_id, sp,
                heads | (kv_heads << 16), geom, shape);
    };
    gather(0);
    gather(1);
    CUDA_CHECK(cuCtxSynchronize());
    expect_same("Q8 sparse gather", download<uint32_t>(outputs[0], words), download<uint32_t>(outputs[1], words));
    if (!benchmark) return;

    // Time only the two PTX entries, alternating the order to reduce clock bias.
    CUevent start, stop;
    CUDA_CHECK(cuEventCreate(&start, CU_EVENT_DEFAULT));
    CUDA_CHECK(cuEventCreate(&stop, CU_EVENT_DEFAULT));
    std::vector<float> samples[2];
    constexpr int launches = 4;
    for (int pair = 0; pair < 16; ++pair) {
        for (int i = 0; i < 2; ++i) {
            const int variant = (pair + i) % 2;
            CUDA_CHECK(cuEventRecord(start, nullptr));
            for (int j = 0; j < launches; ++j) gather(variant);
            CUDA_CHECK(cuEventRecord(stop, nullptr));
            CUDA_CHECK(cuEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cuEventElapsedTime(&ms, start, stop));
            if (pair > 0) samples[variant].push_back(ms / launches);
        }
    }
    CUDA_CHECK(cuEventDestroy(start));
    CUDA_CHECK(cuEventDestroy(stop));
    for (auto& times : samples) std::sort(times.begin(), times.end());
    const auto mid = samples[0].size() / 2;
    std::printf("Q8 %d positions, %d rows, median ms: original %.4f, N1X %.4f\n",
                positions, rows, samples[0][mid], samples[1][mid]);
}

// Compare the N1X launch packet against the original gather and host-staged
// fields. Poison every output, including the extra guard on either end.
void test_prime_gather(CUmodule module, bool benchmark) {
    struct Inputs { int rows[16][4]; };
    static_assert(sizeof(Inputs) == 256 && alignof(Inputs) == 4);
    constexpr int he = 2560, tap_rows = 16, guard = -777;
    constexpr long long win = tap_rows * he;
    FixtureMemory source;
    std::vector<float> taps(16 * win);
    for (size_t i = 0; i < taps.size(); ++i) taps[i] = float(i) - 0.25f;
    const auto src = source.upload(taps);
    const auto old = lookup(module, "xq_gather_tap_rows");
    const auto fused = lookup(module, "xq_gather_prime_n1x");
    for (int m = 2; m <= 16; ++m) {
        for (bool shared : {false, true}) {
            FixtureMemory mem;
            const int width = shared ? m : 16;
            const int sid_count = shared ? 512 : width;
            Inputs packet{};
            std::vector<int> meta(m), tokens(width), positions(width), pairs(width * 2), ids(sid_count);
            for (int i = 0; i < m; ++i) {
                const int slot = (15 - i * 7) & 15;
                tokens[i] = packet.rows[i][0] = 248000 - i;
                positions[i] = pairs[2*i+1] = packet.rows[i][1] = 262000 - i * 103;
                ids[i] = pairs[2*i] = packet.rows[i][2] = slot;
                meta[i] = packet.rows[i][3] = (shared ? 0 : slot) | (((i + m) % tap_rows) << 12);
            }
            auto buffer = [&](size_t n) { return mem.upload(std::vector<int>(n + 2, guard)) + 4; };
            auto a = buffer(m * he), b = buffer(m * he);
            auto t = buffer(width), p = buffer(width), sp = buffer(width * 2), si = buffer(sid_count);
            meta.resize(width);
            const auto meta_dev = mem.upload(meta);
            launch(old, m, 1, 256, a, src, meta_dev, win, he, m);
            launch(fused, m, 1, 256, b, src, t, p, sp, si, packet, win, he, m, width, sid_count);
            auto matches = [&](CUdeviceptr ptr, std::vector<int> expected) {
                expected.insert(expected.begin(), guard);
                expected.push_back(guard);
                return expected == download<int>(ptr - 4, expected.size());
            };
            if (!matches(b, download<int>(a, m * he)) || !matches(t, tokens) || !matches(p, positions)
                    || !matches(sp, pairs) || !matches(si, ids)) {
                std::fprintf(stderr, "Prime gather mismatch at width %d, shared=%d\n", m, int(shared));
                std::exit(3);
            }
            if (!benchmark || shared || (m != 2 && m != 4 && m != 8 && m != 16)) continue;
            // Include host submission gaps in this measurement. The old path
            // overwrites the tap indices with tokens after the gather reads them.
            CUevent begin, end;
            CUDA_CHECK(cuEventCreate(&begin, 0));
            CUDA_CHECK(cuEventCreate(&end, 0));
            auto upload = [](CUdeviceptr ptr, const std::vector<int>& v) {
                CUDA_CHECK(cuMemcpyHtoDAsync(ptr, v.data(), v.size() * sizeof(int), nullptr));
            };
            std::vector<float> times[2];
            constexpr int launches = 64;
            for (int pair = 0; pair < 32; ++pair) {
                for (int j = 0; j < 2; ++j) {
                    int variant = (pair + j) % 2;
                    CUDA_CHECK(cuEventRecord(begin, nullptr));
                    for (int rep = 0; rep < launches; ++rep) {
                        if (variant) {
                            enqueue(fused, m, 1, 256, b, src, t, p, sp, si, packet, win, he, m, width, sid_count);
                        } else {
                            upload(t, meta);
                            enqueue(old, m, 1, 256, a, src, t, win, he, m);
                            upload(t, tokens);
                            upload(p, positions);
                            upload(sp, pairs);
                            upload(si, ids);
                        }
                    }
                    CUDA_CHECK(cuEventRecord(end, nullptr));
                    CUDA_CHECK(cuEventSynchronize(end));
                    float ms;
                    CUDA_CHECK(cuEventElapsedTime(&ms, begin, end));
                    if (pair) times[variant].push_back(ms * 1000 / launches);
                }
            }
            CUDA_CHECK(cuEventDestroy(begin));
            CUDA_CHECK(cuEventDestroy(end));
            for (auto& v : times) std::sort(v.begin(), v.end());
            std::printf("Prime gather %d lanes, median us: original %.3f, fused %.3f\n",
                        m, times[0][15], times[1][15]);
        }
    }
    std::puts("Prime gather, metadata, padding and guards matched at widths 2..16");
}

uint64_t kernel_build_id(CUmodule module) {
    FixtureMemory memory;
    auto buffer = memory.upload(std::vector<uint64_t>{0});
    launch(lookup(module, "kernel_build_id"), 1, 1, 1, buffer);
    return download<uint64_t>(buffer, 1)[0];
}
} // namespace

int main(int argc, char** argv) {
    const bool benchmark = argc == 4 && std::strcmp(argv[3], "--bench-q8") == 0;
    const bool bench_prime = argc == 4 && std::strcmp(argv[3], "--bench-prime") == 0;
    if (argc != 3 && !benchmark && !bench_prime) {
        std::fprintf(stderr, "Usage: dense_keys.exe exl3_bench.ptx gpu_batch.ptx [--bench-q8|--bench-prime]\n");
        return 1;
    }
    CUDA_CHECK(cuInit(0));
    CUdevice device;
    CUcontext context;
    CUDA_CHECK(cuDeviceGet(&device, 0));
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&context, device));
    CUDA_CHECK(cuCtxSetCurrent(context));
    CUmodule exl3, gpu_batch;
    CUDA_CHECK(cuModuleLoad(&exl3, argv[1]));
    CUDA_CHECK(cuModuleLoad(&gpu_batch, argv[2]));
    const auto exl3_id = kernel_build_id(exl3), gpu_batch_id = kernel_build_id(gpu_batch);
    if (!exl3_id || exl3_id != gpu_batch_id) {
        std::fprintf(stderr, "PTX build IDs differ or are unstamped: %016llx and %016llx\n",
                     (unsigned long long)exl3_id, (unsigned long long)gpu_batch_id);
        return 3;
    }
    std::printf("Testing QSA kernels from build %016llx\n", (unsigned long long)exl3_id);
    const Kernels kernels{lookup(exl3, "xq_qsa_h2b"), lookup(gpu_batch, "qsa_key_write_b"),
                          lookup(exl3, "xq_qsa_dense_key_append"), lookup(gpu_batch, "qsa_pool_range_b"),
                          lookup(gpu_batch, "qsa_score_pooled_b"), lookup(exl3, "xq_qsa_topk_asc")};
    test_fp16_patterns(kernels);
    test_sparse_boundary(kernels);
    test_q8_gather(exl3, 4);
    test_q8_gather(exl3, 2);
    test_prime_gather(exl3, bench_prime);
    if (benchmark) {
        for (int positions : {8192, 32768, 65536}) test_q8_gather(exl3, 4, positions, true);
    }
    CUDA_CHECK(cuModuleUnload(exl3));
    CUDA_CHECK(cuModuleUnload(gpu_batch));
    CUDA_CHECK(cuDevicePrimaryCtxRelease(device));
    return 0;
}
