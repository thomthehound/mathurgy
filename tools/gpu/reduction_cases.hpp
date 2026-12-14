#pragma once
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/scan.hpp>
#include "gemm_cases.hpp"
#include "fp32_reduction_cases.hpp"

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_reduction(Device& device, Pipeline& reduce, gpu::segmented_sum_pipelines<Pipeline>& segmented,
                       Pipeline& histogram, Pipeline& scan, Pipeline& add) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    for (const unsigned n : {1u, 257u, 4097u, 65537u, 1000003u}) {
        const auto bytes = std::size_t(n) * 4;
        std::vector<std::uint32_t> values(n);
        for (unsigned i = 0; i < n; ++i)
            values[i] = 0xf1234567u * (i + 1u) ^ (i >> 3);
        auto hv = stage(values);
        auto input = device.allocate(bytes, memory::device);
        auto total = device.allocate(4, memory::device);
        auto read_total = device.allocate(4, memory::readback);
        gpu::sum32 sum(device, n);

        // Empty, very short and uneven segments, including a long final segment.
        std::vector<std::uint32_t> offsets{0, 0, std::min(n, 1u), std::min(n, 128u),
            std::min(n, 129u), std::min(n, 4097u), n, n};
        const auto segments = static_cast<unsigned>(offsets.size() - 1);
        auto ho = stage(offsets);
        auto ranges = device.allocate(ho.size(), memory::device);
        auto results = device.allocate(std::size_t(segments) * 4, memory::device);
        auto read_results = device.allocate(results.size(), memory::readback);
        std::vector<std::uint32_t> actual(segments, 0xdeadbeefu);
        auto seed = stage(actual);
        const std::array<std::uint32_t, 1> poison{0xdeadbeefu};
        auto ht = stage(poison);
        device.begin();
        device.copy(hv, input); device.copy(ho, ranges);
        device.copy(ht, total); device.copy(seed, results);
        sum.record(reduce, segmented.fill, input, total);
        gpu::segmented_sum(device, segmented, gpu::view<std::uint32_t>(input, 0, n),
            gpu::view<std::uint32_t>(ranges, 0, segments + 1), gpu::view<std::uint32_t>(results, 0, segments));
        device.copy(total, read_total); device.copy(results, read_results);
        device.submit();
        std::uint32_t expected_total = 0;
        for (auto value : values) expected_total += value;
        std::array<std::uint32_t, 1> observed{};
        read_total.read(std::as_writable_bytes(std::span(observed)));
        read_results.read(std::as_writable_bytes(std::span(actual)));
        if (observed[0] != expected_total) throw std::runtime_error("uint reduction mismatch");
        for (unsigned s = 0; s < segments; ++s) {
            std::uint32_t expected = 0;
            for (unsigned i = offsets[s]; i < offsets[s + 1]; ++i) expected += values[i];
            if (actual[s] != expected) throw std::runtime_error("segmented uint reduction mismatch");
        }

        // Histogram -> exclusive scan, with device-resident bin offsets and total.
        // Reuse the histogram storage for a changed input to detect stale counts.
        const unsigned bins = n == 1 ? 1 : n == 257 ? 17 : 256;
        gpu::histogram_uint hist(device, n, bins);
        gpu::exclusive_scan prefix(device, bins);
        auto counts = device.allocate(std::size_t(bins) * 4, memory::device);
        auto starts = device.allocate(counts.size(), memory::device);
        auto read_counts = device.allocate(counts.size(), memory::readback);
        auto read_starts = device.allocate(counts.size(), memory::readback);
        std::vector<std::uint32_t> expected_counts(bins), actual_counts(bins, 0xdeadbeefu),
            actual_starts(bins, 0xdeadbeefu);
        auto bin_seed = stage(actual_counts);
        for (unsigned pattern = 0; pattern < 3; ++pattern) {
            std::fill(expected_counts.begin(), expected_counts.end(), 0);
            for (unsigned i = 0; i < n; ++i) {
                values[i] = pattern == 0 ? bins - 1 :
                    pattern == 1 ? (i * 73u + i / 17u) % (bins + 3) : bins;
                if (values[i] < bins) ++expected_counts[values[i]];
            }
            auto keys = stage(values);
            device.begin();
            device.copy(keys, input); device.copy(bin_seed, counts);
            device.copy(bin_seed, starts); device.copy(ht, total);
            hist.record(histogram, reduce, input, counts);
            prefix.record(scan, add, counts, starts, total);
            device.copy(counts, read_counts); device.copy(starts, read_starts);
            device.copy(total, read_total);
            device.submit();
            read_counts.read(std::as_writable_bytes(std::span(actual_counts)));
            read_starts.read(std::as_writable_bytes(std::span(actual_starts)));
            read_total.read(std::as_writable_bytes(std::span(observed)));
            std::uint32_t running = 0;
            for (unsigned b = 0; b < bins; ++b) {
                if (actual_counts[b] != expected_counts[b] || actual_starts[b] != running)
                    throw std::runtime_error("histogram or bin prefix mismatch");
                running += expected_counts[b];
            }
            if (observed[0] != running) throw std::runtime_error("histogram total mismatch");
        }
        std::cout << "Uint32 reduction + segmented sum + histogram/scan: " << n
                  << " elements, " << segments << " segments, " << bins << " bins, exact\n";
    }
}

template<class Device, class Pipeline>
void qualify_subgroup_reduction(Device& device, const std::filesystem::path& shaders,
                                Pipeline& fill, Pipeline& histogram, Pipeline& scan, Pipeline& add) {
    if (!device.supports_subgroup_arithmetic()) {
        std::cout << "Subgroup arithmetic unavailable; subgroup kernels not qualified\n";
        return;
    }
    auto uint_reduce = device.create_pipeline(gpu::kernel::reduce_subgroup_uint, shaders);
    auto fp32_reduce = device.create_pipeline(gpu::kernel::reduce_subgroup_fp32, shaders);
    auto dot = device.create_pipeline(gpu::kernel::dot_subgroup_fp32, shaders);
    gpu::segmented_sum_pipelines segments{
        device.create_pipeline(gpu::kernel::segmented_sum_subgroup_uint, shaders),
        device.create_pipeline(gpu::kernel::segmented_sum_subgroup_fp32, shaders), fill};
    qualify_reduction(device, uint_reduce, segments, histogram, scan, add);
    qualify_fp32_reduction(device, fp32_reduce, dot, segments);
}

template<class T, class Device, class Pipeline>
void qualify_segmented_views(Device& device, gpu::segmented_sum_pipelines<Pipeline>& pipelines) {
    using gpu::memory;
    const auto start = device.storage_alignment() / sizeof(T);
    constexpr T guard = T{12345};
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    for (const unsigned count : {7u, 0u}) {
        std::vector<T> input(start + 8, guard), output(start + 5, guard);
        std::vector<std::uint32_t> offsets(start + 5, 0xffffffffu);
        for (unsigned i = 0; i < count; ++i) input[start + i] = T(i + 1);
        const std::uint32_t boundaries[]{0, 0, count ? 2u : 0u, count, count};
        std::copy(std::begin(boundaries), std::end(boundaries), offsets.begin() + start);
        // Retain a guard after the logical offsets as well.
        offsets.push_back(0xffffffffu);
        auto expected = output;
        expected[start] = expected[start + 3] = T{0};
        expected[start + 1] = count ? T{3} : T{0};
        expected[start + 2] = count ? T{25} : T{0};
        auto hi = stage(input), ho = stage(offsets), hy = stage(output);
        auto di = device.allocate(hi.size(), memory::device);
        auto ds = device.allocate(ho.size(), memory::device);
        auto dy = device.allocate(hy.size(), memory::device);
        auto ry = device.allocate(hy.size(), memory::readback);
        const auto values = gpu::view<T>(di, start, count);
        const auto ranges = gpu::view<std::uint32_t>(ds, start, 5);
        const auto sums = gpu::view<T>(dy, start, 4);
        device.begin();
        device.copy(hi, di); device.copy(ho, ds); device.copy(hy, dy);
        gpu::segmented_sum(device, pipelines, values, ranges, sums);
        // No output elements means no dispatch, even with empty input.
        gpu::segmented_sum(device, pipelines, values.subview(0, 0),
            ranges.subview(0, 1), sums.subview(0, 0));
        device.copy(dy, ry);
        device.submit();
        ry.read(std::as_writable_bytes(std::span(output)));
        if (output != expected) throw std::runtime_error("segmented sum view or guard mismatch");
    }
    std::cout << "Typed segmented sum: " << (std::is_same_v<T, float> ? "FP32" : "uint32")
              << ", guarded subranges, all-empty input and zero segments passed\n";
}

template<class Device, class Pipeline>
void qualify_empty_reductions(Device& device, Pipeline& uint_sum, Pipeline& fp32_sum,
                              Pipeline& dot, Pipeline& fill) {
    using gpu::memory;
    const auto start = device.storage_alignment() / 4;
    constexpr std::uint32_t guard = 0xdeadbeefu;
    std::vector<std::uint32_t> values(start * 4 + 1, guard);
    auto seed = device.allocate(values.size() * 4, memory::upload);
    seed.write(std::as_bytes(std::span(values)));
    auto data = device.allocate(seed.size(), memory::device);
    auto readback = device.allocate(seed.size(), memory::readback);
    auto args = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
    const std::array full{gpu::groups{1}}, disabled{gpu::groups{0}};
    auto full_upload = device.allocate(sizeof(gpu::groups), memory::upload);
    auto zero_upload = device.allocate(sizeof(gpu::groups), memory::upload);
    full_upload.write(std::as_bytes(std::span(full)));
    zero_upload.write(std::as_bytes(std::span(disabled)));
    const gpu::buffer_view<float, decltype(data)> empty;
    gpu::sum32 sum(device, 0);
    device.begin();
    device.copy(seed, data);
    sum.record(uint_sum, fill, gpu::view<std::uint32_t>(data, 0, 0),
               gpu::view<std::uint32_t>(data, 0, 1));
    sum.record(fp32_sum, fill, empty, gpu::view<float>(data, start, 1));
    sum.record_dot(dot, fp32_sum, fill, empty, empty, gpu::view<float>(data, 2 * start, 1));
    decltype(args)* packets[]{&args};
    device.copy(zero_upload, args);
    sum.record_dot(dot, fp32_sum, fill, empty, empty, gpu::view<float>(data, 3 * start, 1), packets);
    device.copy(data, readback);
    device.submit();
    auto expected = values;
    expected[0] = expected[start] = expected[2 * start] = 0;
    readback.read(std::as_writable_bytes(std::span(values)));
    if (values != expected) throw std::runtime_error("empty reduction identity or disabled packet mismatch");
    device.begin();
    device.copy(full_upload, args);
    sum.record_dot(dot, fp32_sum, fill, empty, empty, gpu::view<float>(data, 3 * start, 1), packets);
    device.copy(data, readback);
    device.submit();
    expected[3 * start] = 0;
    readback.read(std::as_writable_bytes(std::span(values)));
    if (values != expected) throw std::runtime_error("empty indirect dot mismatch");
    std::cout << "Empty sum/dot: exact identities, full/zero indirect packets and guards passed\n";
}
}
