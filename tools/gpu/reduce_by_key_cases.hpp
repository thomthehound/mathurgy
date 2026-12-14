#pragma once
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/runs.hpp>
#include <mathurgy/gpu/sort.hpp>
#include "gemm_cases.hpp"
#include "fp32_reduction_cases.hpp"
#include <bit>
#include <map>
#include <algorithm>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_reduce_by_key(Device& device, Pipeline& network, Pipeline& rank, Pipeline& scan,
                           Pipeline& add, Pipeline& scatter, Pipeline& mark, Pipeline& encode,
                           Pipeline& groups, Pipeline& reduce, bool floating) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    constexpr std::uint32_t poison = 0xdeadbeefu;
    for (unsigned n : {1u, 257u, 65537u, 1000003u}) {
        const auto bytes = std::size_t(n) * 4;
        auto keys = device.allocate(bytes, memory::device);
        auto values = device.allocate(bytes, memory::device);
        auto unique_keys = device.allocate(bytes, memory::device);
        auto offsets = device.allocate(bytes + 4, memory::device);
        auto sums = device.allocate(bytes, memory::device);
        auto count = device.allocate(4, memory::device);
        auto args = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
        auto rk = device.allocate(bytes, memory::readback);
        auto rs = device.allocate(bytes, memory::readback);
        auto rc = device.allocate(4, memory::readback);
        auto ra = device.allocate(args.size(), memory::readback);
        gpu::radix_sort_uint radix(device, n);
        gpu::run_encoding_uint runs(device, n);
        std::vector<std::uint32_t> host_keys(n), host_values(n), actual_keys(n), actual_sums(n);
        auto seed = stage(std::vector<std::uint32_t>(n, poison));
        for (unsigned pattern = 0; pattern < 3; ++pattern) {
            struct reference { std::uint32_t integer = 0; double sum = 0, magnitude = 0; unsigned terms = 0; };
            std::map<std::uint32_t, reference> expected;
            for (unsigned i = 0; i < n; ++i) {
                host_keys[i] = pattern == 0 ? 0xffffffffu : pattern == 1 ? (n - i) * 0x9e3779b9u :
                    i % 13 == 0 ? 0xffffffffu : ((i * 73u) ^ (i / 17u)) % 1031;
                auto& r = expected[host_keys[i]];
                if (floating) {
                    constexpr float cancellation[]{16777216.0f, 1.0f, -16777216.0f, -0.25f};
                    const float v = pattern == 0 ? cancellation[i % 4] :
                        float(int(i % 17) - 8) / (pattern == 1 ? 8.0f : 13.0f);
                    host_values[i] = std::bit_cast<std::uint32_t>(v);
                    r.sum += v; r.magnitude += std::abs(double(v)); ++r.terms;
                } else {
                    host_values[i] = (i + 1) * 0xf1234567u;
                    r.integer += host_values[i];
                }
            }
            auto hk = stage(host_keys), hv = stage(host_values);
            device.begin();
            device.copy(hk, keys); device.copy(hv, values);
            device.copy(seed, unique_keys); device.copy(seed, sums);
            if (n <= 256) gpu::sort_network_uint(device, network, n, keys, values);
            else radix.record(rank, scan, add, scatter, keys, values);
            runs.record(mark, scan, add, encode, keys, unique_keys, offsets, count);
            gpu::segmented_sum_32_dynamic(device, groups, reduce, n, values, offsets, count, args, sums);
            device.copy(unique_keys, rk); device.copy(sums, rs);
            device.copy(count, rc); device.copy(args, ra);
            device.submit();
            std::array<std::uint32_t, 1> observed{};
            std::array<std::uint32_t, 3> packet{};
            rc.read(std::as_writable_bytes(std::span(observed)));
            ra.read(std::as_writable_bytes(std::span(packet)));
            rk.read(std::as_writable_bytes(std::span(actual_keys)));
            rs.read(std::as_writable_bytes(std::span(actual_sums)));
            const auto k = static_cast<unsigned>(expected.size());
            if (observed[0] != k ||
                packet != std::array<std::uint32_t, 3>{std::min(k, 256u), (k + 255) / 256, 1})
                throw std::runtime_error("reduce-by-key count or grid mismatch");
            unsigned i = 0;
            double maximum = 0, max_fraction = 0;
            for (const auto& [key, r] : expected) {
                if (actual_keys[i] != key)
                    throw std::runtime_error("reduce-by-key key mismatch");
                if (floating) {
                    const double error = std::abs(double(std::bit_cast<float>(actual_sums[i])) - r.sum);
                    const double bound = pattern == 1 ? 0 :
                        fp32_reduction_bound((r.terms + 127) / 128 + 7, r.terms, r.magnitude);
                    if (!std::isfinite(error) || error > bound)
                        throw std::runtime_error("FP32 reduce-by-key contract violated");
                    maximum = std::max(maximum, error);
                    if (bound > 0) max_fraction = std::max(max_fraction, error / bound);
                } else if (actual_sums[i] != r.integer)
                    throw std::runtime_error("uint32 reduce-by-key result mismatch");
                ++i;
            }
            if (!std::all_of(actual_keys.begin() + k, actual_keys.end(), [](auto x) { return x == poison; }) ||
                !std::all_of(actual_sums.begin() + k, actual_sums.end(), [](auto x) { return x == poison; }))
                throw std::runtime_error("reduce-by-key capacity tail modified");
            std::cout << "Resident " << (floating ? "FP32" : "uint32") << " reduce by key: "
                      << n << " entries, " << k << " distinct keys";
            if (floating) std::cout << (pattern == 1 ? ", exact" : ", bounded")
                                    << ", maximum absolute error " << maximum
                                    << ", maximum bound fraction " << max_fraction;
            else std::cout << ", exact";
            std::cout << '\n';
        }

        // Empty logical range with allocated capacity must launch no work.
        const std::array<std::uint32_t, 1> zero{0};
        auto hz = stage(zero);
        device.begin();
        device.copy(hz, count); device.copy(seed, sums);
        gpu::segmented_sum_32_dynamic(device, groups, reduce, n, values, offsets, count, args, sums);
        device.copy(sums, rs); device.copy(args, ra);
        device.submit();
        std::array<std::uint32_t, 3> packet{};
        ra.read(std::as_writable_bytes(std::span(packet)));
        rs.read(std::as_writable_bytes(std::span(actual_sums)));
        if (packet != std::array<std::uint32_t, 3>{0, 1, 1} ||
            !std::all_of(actual_sums.begin(), actual_sums.end(), [](auto x) { return x == poison; }))
            throw std::runtime_error("empty dynamic reduction modified output");
    }
}
}
