#pragma once
#include <mathurgy/gpu/scan.hpp>
#include "gemm_cases.hpp"

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_scan(Device& device, Pipeline& scan, Pipeline& add, Pipeline& compact) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        const auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    for (const unsigned n : {1u, 3u, 4u, 5u, 7u, 8u, 9u, 63u, 64u, 65u, 255u, 256u, 257u, 65536u, 65537u, 1000003u}) {
        const auto bytes = std::size_t(n) * 4;
        gpu::exclusive_scan workspace(device, n);
        auto input = device.allocate(bytes, memory::device);
        auto flags = device.allocate(bytes, memory::device);
        auto prefixes = device.allocate(bytes, memory::device);
        auto output = device.allocate(bytes, memory::device);
        auto total = device.allocate(4, memory::device);
        auto read_prefixes = device.allocate(bytes, memory::readback);
        auto read_output = device.allocate(bytes, memory::readback);
        auto read_total = device.allocate(4, memory::readback);
        std::vector<std::uint32_t> values(n), selection(n), expected(n), actual(n);
        for (unsigned i = 0; i < n; ++i)
            values[i] = 0xf1234567u * (i + 1u) ^ (i >> 3);
        auto hv = stage(values);
        std::vector<std::uint32_t> poison(n, 0xdeadbeefu);
        auto hp = stage(poison);
        const std::array<std::uint32_t, 1> total_poison{0xdeadbeefu};
        auto ht = stage(total_poison);
        const auto verify_scan = [&](const auto& source) {
            std::uint32_t sum = 0;
            for (unsigned i = 0; i < n; ++i) {
                expected[i] = sum;
                sum += source[i];
            }
            read_prefixes.read(std::as_writable_bytes(std::span(actual)));
            std::array<std::uint32_t, 1> result{};
            read_total.read(std::as_writable_bytes(std::span(result)));
            if (actual != expected || result[0] != sum)
                throw std::runtime_error("exclusive scan mismatch at count " + std::to_string(n));
            return sum;
        };
        device.begin();
        device.copy(hv, input); device.copy(hp, prefixes); device.copy(ht, total);
        workspace.record(scan, add, input, prefixes, total);
        device.copy(prefixes, read_prefixes); device.copy(total, read_total);
        device.submit();
        verify_scan(values);

        // Reuse the same workspace across submissions, including empty/full selections.
        for (unsigned pattern = 0; pattern < 3; ++pattern) {
            for (unsigned i = 0; i < n; ++i)
                selection[i] = pattern == 0 ? 0u : pattern == 1 ? 1u : unsigned((i * 17u + i / 13u) % 11u < 4u);
            auto hf = stage(selection);
            device.begin();
            device.copy(hf, flags); device.copy(hp, prefixes);
            device.copy(hp, output); device.copy(ht, total);
            workspace.record(scan, add, flags, prefixes, total);
            gpu::compact_uint(device, compact, n, input, flags, prefixes, output);
            device.copy(prefixes, read_prefixes); device.copy(total, read_total);
            device.copy(output, read_output);
            device.submit();
            const auto count = verify_scan(selection);
            read_output.read(std::as_writable_bytes(std::span(actual)));
            std::vector<std::uint32_t> selected;
            selected.reserve(count);
            for (unsigned i = 0; i < n; ++i)
                if (selection[i]) selected.push_back(values[i]);
            if (selected.size() != count || !std::equal(selected.begin(), selected.end(), actual.begin()) ||
                !std::all_of(actual.begin() + count, actual.end(), [](auto x) { return x == 0xdeadbeefu; }))
                throw std::runtime_error("stable compaction mismatch at count " + std::to_string(n));
        }
        std::cout << "Exclusive uint32 scan + stable compaction: " << n
                  << " elements, exact, empty/full/irregular selections\n";
    }
}
}
