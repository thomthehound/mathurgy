#pragma once
#include <mathurgy/gpu/runs.hpp>
#include "gemm_cases.hpp"
#include "scan_cases.hpp"
#include <algorithm>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_runs(Device& device, Pipeline& segmented, Pipeline& mark,
                  Pipeline& scan, Pipeline& add, Pipeline& encode) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    for (const unsigned n : {1u, 255u, 256u, 257u, 65537u, 1000003u}) {
        const auto bytes = std::size_t(n) * 4;
        std::vector<std::uint32_t> values(n), actual(n), expected(n);
        for (unsigned i = 0; i < n; ++i)
            values[i] = 0xf1234567u * (i + 1u) ^ (i >> 3);
        std::vector<std::uint32_t> ranges{0, 0, std::min(n, 1u), std::min(n, 2u),
            std::min(n, 257u), std::min(n, 514u), n, n};
        for (std::size_t s = 1; s < ranges.size(); ++s) {
            std::uint32_t sum = 0;
            for (unsigned i = ranges[s - 1]; i < ranges[s]; ++i) {
                expected[i] = sum;
                sum += values[i];
            }
        }
        auto input = device.allocate(bytes, memory::device);
        auto output = device.allocate(bytes, memory::device);
        auto offsets = device.allocate(bytes + 4, memory::device);
        auto range_buffer = device.allocate(ranges.size() * 4, memory::device);
        auto total = device.allocate(4, memory::device);
        auto read_output = device.allocate(bytes, memory::readback);
        auto read_offsets = device.allocate(bytes + 4, memory::readback);
        auto read_total = device.allocate(4, memory::readback);
        constexpr std::uint32_t poison = 0xdeadbeefu;
        std::vector<std::uint32_t> seed(n, poison), offset_seed(n + 1, poison);
        auto hs = stage(seed), ho = stage(offset_seed), hv = stage(values), hr = stage(ranges);
        const std::array<std::uint32_t, 1> count_seed{poison};
        auto ht = stage(count_seed);
        device.begin();
        device.copy(hv, input); device.copy(hr, range_buffer); device.copy(hs, output);
        gpu::segmented_scan_uint(device, segmented, n, static_cast<unsigned>(ranges.size() - 1),
                                 input, range_buffer, output);
        device.copy(output, read_output);
        device.submit();
        read_output.read(std::as_writable_bytes(std::span(actual)));
        if (actual != expected) throw std::runtime_error("segmented scan mismatch");

        gpu::run_encoding_uint runs(device, n);
        std::vector<std::uint32_t> actual_offsets(n + 1);
        for (unsigned pattern = 0; pattern < 3; ++pattern) {
            for (unsigned i = 0; i < n; ++i)
                values[i] = pattern == 0 ? 0xffffffffu : pattern == 1 ? i :
                    i < 259 ? 0xffffffffu : ((i - 259) / 137) % 7;
            std::vector<std::uint32_t> expected_keys, expected_offsets;
            for (unsigned i = 0; i < n; ++i)
                if (i == 0 || values[i] != values[i - 1]) {
                    expected_keys.push_back(values[i]);
                    expected_offsets.push_back(i);
                }
            expected_offsets.push_back(n);
            auto keys = stage(values);
            device.begin();
            device.copy(keys, input); device.copy(hs, output);
            device.copy(ho, offsets); device.copy(ht, total);
            runs.record(mark, scan, add, encode, input, output, offsets, total);
            device.copy(output, read_output); device.copy(offsets, read_offsets);
            device.copy(total, read_total);
            device.submit();
            std::array<std::uint32_t, 1> count{};
            read_total.read(std::as_writable_bytes(std::span(count)));
            read_output.read(std::as_writable_bytes(std::span(actual)));
            read_offsets.read(std::as_writable_bytes(std::span(actual_offsets)));
            if (count[0] != expected_keys.size() ||
                !std::equal(expected_keys.begin(), expected_keys.end(), actual.begin()) ||
                !std::equal(expected_offsets.begin(), expected_offsets.end(), actual_offsets.begin()) ||
                !std::all_of(actual.begin() + count[0], actual.end(), [](auto x) { return x == poison; }) ||
                !std::all_of(actual_offsets.begin() + count[0] + 1, actual_offsets.end(),
                             [](auto x) { return x == poison; }))
                throw std::runtime_error("run encoding mismatch");
        }
        std::cout << "Segmented uint32 scan + run encoding: " << n
                  << " elements, exact, single/distinct/repeated runs\n";
    }
}
template<class Device, class Pipeline>
void qualify_subgroup_scans(Device& device, const std::filesystem::path& shaders,
                            Pipeline& add, Pipeline& compact, Pipeline& mark, Pipeline& encode) {
    if (!device.supports_subgroup_arithmetic() || !device.supports_subgroup_size(32)) {
        std::cout << "Full 32-lane subgroup unavailable; subgroup scans not qualified\n";
        return;
    }
    auto scan = device.create_pipeline(gpu::kernel::scan_subgroup_uint, shaders);
    auto segmented = device.create_pipeline(gpu::kernel::segmented_scan_subgroup_uint, shaders);
    qualify_scan(device, scan, add, compact);
    qualify_runs(device, segmented, mark, scan, add, encode);
}

}
