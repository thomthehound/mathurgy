#pragma once
#include <mathurgy/gpu/sort.hpp>
#include "gemm_cases.hpp"
#include <algorithm>
#include <utility>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_sort(Device& device, Pipeline& network, Pipeline& rank, Pipeline& scan,
                  Pipeline& add, Pipeline& scatter) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    for (const unsigned n : {1u, 31u, 255u, 256u, 257u, 4097u, 65537u, 1000003u}) {
        auto keys = device.allocate(std::size_t(n) * 4, memory::device);
        auto payloads = device.allocate(keys.size(), memory::device);
        auto read_keys = device.allocate(keys.size(), memory::readback);
        auto read_payloads = device.allocate(keys.size(), memory::readback);
        gpu::radix_sort_uint radix(device, n);
        std::vector<std::uint32_t> input_keys(n), input_payloads(n), actual_keys(n), actual_payloads(n);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> expected(n);
        for (unsigned pattern = 0; pattern < (n == 257 ? 5u : 4u); ++pattern) {
            for (unsigned i = 0; i < n; ++i) {
                const auto ordinal = i / 3;
                const auto mixed = (ordinal * 0x9e3779b9u) ^ (ordinal >> 5);
                input_keys[i] = pattern == 4 ? 0u : pattern == 0 ? 0xffffffffu : pattern == 1 ? n - i :
                    pattern == 2 ? i / 3 :
                    i % 13 == 0 ? 0xffffffffu : i % 7 == 0 ? 0u : mixed;
                input_payloads[i] = (i * 0x85ebca6bu) ^ 0x12345678u;
                expected[i] = {input_keys[i], input_payloads[i]};
            }
            std::stable_sort(expected.begin(), expected.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            auto hk = stage(input_keys), hp = stage(input_payloads);
            const auto run = [&](bool use_network) {
                device.begin();
                device.copy(hk, keys); device.copy(hp, payloads);
                if (use_network)
                    gpu::sort_network_uint(device, network, n, keys, payloads);
                else
                    radix.record(rank, scan, add, scatter, keys, payloads,
                                 pattern == 4 ? 0u : pattern == 1 ? n : pattern == 2 ? (n-1)/3 : UINT32_MAX);
                device.copy(keys, read_keys); device.copy(payloads, read_payloads);
                device.submit();
                read_keys.read(std::as_writable_bytes(std::span(actual_keys)));
                read_payloads.read(std::as_writable_bytes(std::span(actual_payloads)));
                for (unsigned i = 0; i < n; ++i)
                    if (actual_keys[i] != expected[i].first || actual_payloads[i] != expected[i].second)
                        throw std::runtime_error(std::string(use_network ? "network" : "radix") +
                            " stable sort mismatch at count " + std::to_string(n) +
                            ", index " + std::to_string(i));
            };
            if (n <= 256) run(true);
            run(false);
        }
        std::cout << "Stable uint32 key/payload sort: " << n << " elements, "
                  << (n <= 256 ? "network and radix" : "radix")
                  << ", exact, equal/reversed/ordered/irregular keys\n";
    }
}
}
