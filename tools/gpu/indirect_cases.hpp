#pragma once
#include <mathurgy/gpu/indirect.hpp>
#include <mathurgy/gpu/scan.hpp>
#include "gemm_cases.hpp"
#include <algorithm>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_indirect(Device& device, Pipeline& scan, Pipeline& add, Pipeline& compact,
                      Pipeline& groups, Pipeline& consume) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    constexpr std::uint32_t poison = 0xdeadbeefu, mask = 0x92481357u, padding = 0xabcdef01u;
    for (unsigned n : {1u, 256u, 257u, 65537u}) {
        const auto bytes = std::size_t(n) * 4;
        const auto padded = gpu::scan_tiles(n) * 256;
        std::vector<std::uint32_t> values(n);
        for (unsigned i = 0; i < n; ++i) values[i] = i * 0x9e3779b9u;
        auto hv = stage(values);
        auto hs = stage(std::vector<std::uint32_t>(padded, poison));
        auto input = device.allocate(bytes, memory::device);
        auto flags = device.allocate(bytes, memory::device);
        auto prefixes = device.allocate(bytes, memory::device);
        auto selected = device.allocate(bytes, memory::device);
        auto count = device.allocate(4, memory::device);
        auto args = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
        auto output = device.allocate(hs.size(), memory::device);
        gpu::exclusive_scan workspace(device, n);
        struct fixture {
            std::vector<std::uint32_t> expected;
            std::uint32_t selected_count;
            decltype(hv) selection, result, packet;
        };
        std::vector<fixture> cases;
        // Nonzero -> zero -> partial/full: rewrite the indirect packet after it has been read.
        for (unsigned pattern : {1u, 0u, 2u}) {
            std::vector<std::uint32_t> selection(n), expected(padded, poison);
            unsigned active = 0;
            for (unsigned i = 0; i < n; ++i) {
                selection[i] = pattern == 1 || (pattern == 2 && i % 3 == 0);
                if (selection[i]) expected[active++] = values[i] ^ mask;
            }
            const auto end = (active + 255) / 256 * 256;
            std::fill(expected.begin() + active, expected.begin() + end, padding);
            cases.push_back({std::move(expected), active, stage(selection),
                device.allocate(output.size(), memory::readback),
                device.allocate(args.size(), memory::readback)});
        }
        device.begin();
        device.copy(hv, input);
        for (auto& c : cases) {
            device.copy(c.selection, flags);
            device.copy(hs, output);
            workspace.record(scan, add, flags, prefixes, count);
            gpu::compact_uint(device, compact, n, input, flags, prefixes, selected);
            gpu::dispatch_groups(device, groups, n, 256, 65535, count, args);
            decltype(input)* reads[]{&selected, &count};
            decltype(input)* writes[]{&output};
            device.dispatch_indirect(consume, args, reads, writes, {mask, 0, 0, 0});
            device.copy(output, c.result);
            device.copy(args, c.packet);
        }
        device.submit();
        std::vector<std::uint32_t> actual(padded);
        for (auto& c : cases) {
            std::array<std::uint32_t, 3> packet{};
            c.packet.read(std::as_writable_bytes(std::span(packet)));
            c.result.read(std::as_writable_bytes(std::span(actual)));
            if (packet != std::array<std::uint32_t, 3>{(c.selected_count + 255) / 256, 1, 1} ||
                actual != c.expected)
                throw std::runtime_error("resident indirect dispatch mismatch at extent " + std::to_string(n));
        }
        std::cout << "Resident compaction + indirect dispatch: " << n
                  << " elements, exact full/zero/irregular dispatches in one batch\n";
    }
}
}
