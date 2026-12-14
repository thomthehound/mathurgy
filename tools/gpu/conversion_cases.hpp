#pragma once
#include <mathurgy/core/binary.hpp>
#include <mathurgy/gpu/packed_matrix.hpp>
#include "gemm_cases.hpp"
#include <bit>

namespace mathurgy::qualification {

// All 16-bit encodings and both sides of every finite rounding boundary.
template<class Device, class Pipeline>
void qualify_conversion(Device& device, Pipeline& pack, Pipeline& unpack, format narrow) {
    using gpu::memory;
    const unsigned fraction_bits = narrow == format::fp16 ? 10 : 7;
    const unsigned exponent_mask = (1u << traits(narrow).exponent_bits) - 1;
    const unsigned fraction_mask = (1u << fraction_bits) - 1;
    const auto decode = [&](std::uint16_t x) {
        const auto v = convert(narrow, format::fp32,
            {bool(x >> 15), static_cast<std::uint16_t>((x >> fraction_bits) & exponent_mask),
             std::uint64_t(x & fraction_mask)}).value;
        return (std::uint32_t(v.sign) << 31) | (std::uint32_t(v.exponent) << 23) |
            std::uint32_t(v.fraction);
    };
    const auto encode = [&](std::uint32_t x) {
        const auto v = convert(format::fp32, narrow,
            {bool(x >> 31), static_cast<std::uint16_t>((x >> 23) & 255u), x & 0x7fffffu}).value;
        return static_cast<std::uint16_t>((unsigned(v.sign) << 15) |
            (unsigned(v.exponent) << fraction_bits) | v.fraction);
    };
    const auto stage = [&](const auto& values) {
        const auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    std::vector<std::uint16_t> narrow_bits(65536);
    std::vector<std::uint32_t> expected_wide(65536);
    for (unsigned i = 0; i < 65536; ++i) {
        narrow_bits[i] = static_cast<std::uint16_t>(i);
        expected_wide[i] = decode(narrow_bits[i]);
    }
    auto hn = stage(narrow_bits);
    auto dn = device.allocate(hn.size(), memory::device);
    auto dw = device.allocate(expected_wide.size() * sizeof(std::uint32_t), memory::device);
    auto rw = device.allocate(dw.size(), memory::readback);
    std::vector<std::uint32_t> actual_wide(expected_wide.size(), 0xdeadbeefu);
    auto wide_seed = stage(actual_wide);
    device.begin();
    device.copy(hn, dn);
    device.copy(wide_seed, dw);
    gpu::unpack_narrow(device, unpack, 256, 256, 256, 256, dn, dw);
    device.copy(dw, rw);
    device.submit();
    rw.read(std::as_writable_bytes(std::span(actual_wide)));
    for (std::size_t i = 0; i < actual_wide.size(); ++i)
        if (actual_wide[i] != expected_wide[i])
            throw std::runtime_error("narrow expansion mismatch at encoding " + std::to_string(i));

    // Include each representable value, both signs at every midpoint and neighboring
    // FP32 encodings, the overflow threshold, and representative FP32 NaN payloads.
    std::vector<std::uint32_t> source = expected_wide;
    const unsigned infinity = exponent_mask << fraction_bits;
    const auto boundary = [&](std::uint32_t midpoint) {
        for (std::uint32_t v : {midpoint - 1, midpoint, midpoint + 1}) {
            source.push_back(v);
            source.push_back(v | 0x80000000u);
        }
    };
    for (unsigned i = 0; i + 1 < infinity; ++i) {
        const double a = std::bit_cast<float>(decode(static_cast<std::uint16_t>(i)));
        const double b = std::bit_cast<float>(decode(static_cast<std::uint16_t>(i + 1)));
        boundary(std::bit_cast<std::uint32_t>(static_cast<float>((a + b) * 0.5)));
    }
    const double largest = std::bit_cast<float>(decode(static_cast<std::uint16_t>(infinity - 1)));
    const double previous = std::bit_cast<float>(decode(static_cast<std::uint16_t>(infinity - 2)));
    boundary(std::bit_cast<std::uint32_t>(static_cast<float>(largest + (largest - previous) * 0.5)));
    for (std::uint32_t x : {0x00000001u, 0x007fffffu, 0x00800000u, 0x7f7fffffu,
                            0x7f800001u, 0x7fc00001u, 0x7fffffffu}) {
        source.push_back(x);
        source.push_back(x | 0x80000000u);
    }
    // An odd logical row exercises the final packed pair and additional row padding.
    constexpr unsigned cols = 257, stride = 260;
    const unsigned rows = static_cast<unsigned>((source.size() + cols - 1) / cols);
    source.resize(std::size_t(rows) * cols);
    std::vector<std::uint16_t> expected(std::size_t(rows + 1) * stride);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < cols; ++c)
            expected[r * stride + c] = encode(source[r * cols + c]);
    auto hs = stage(source);
    auto ds = device.allocate(hs.size(), memory::device);
    auto dp = device.allocate(expected.size() * sizeof(std::uint16_t), memory::device);
    auto rp = device.allocate(dp.size(), memory::readback);
    std::vector<std::uint16_t> actual(expected.size(), 0x7e00u);
    auto seed = stage(actual);
    auto expanded = device.allocate(ds.size(), memory::device);
    auto expanded_readback = device.allocate(ds.size(), memory::readback);
    std::vector<std::uint32_t> expanded_values(source.size(), 0xdeadbeefu);
    auto expanded_seed = stage(expanded_values);
    device.begin();
    device.copy(expanded_seed, expanded);
    device.copy(hs, ds); device.copy(seed, dp);
    gpu::pack_narrow(device, pack, rows, cols, rows + 1, stride, ds, dp);
    gpu::unpack_narrow(device, unpack, rows, cols, rows + 1, stride, dp, expanded);
    device.copy(dp, rp);
    device.copy(expanded, expanded_readback);
    device.submit();
    rp.read(std::as_writable_bytes(std::span(actual)));
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (actual[i] != expected[i])
            throw std::runtime_error("narrow packing mismatch at element " + std::to_string(i));
    expanded_readback.read(std::as_writable_bytes(std::span(expanded_values)));
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < cols; ++c)
            if (expanded_values[r * cols + c] != decode(expected[r * stride + c]))
                throw std::runtime_error("padded narrow expansion mismatch");
    std::cout << (narrow == format::fp16 ? "FP16" : "BF16")
              << " conversion: all 65536 encodings expanded, " << source.size()
              << " FP32 inputs rounded, exact padding and encodings\n";
}
}
