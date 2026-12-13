#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/layer_norm.hpp>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace mathurgy::qualification {

using gpu::dimensions;

inline unsigned adapter_index(std::string_view text) {
    unsigned index{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), index);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("invalid adapter index");
    return index;
}

inline std::vector<char> read_shader(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open shader: " + path.string());
    const auto size = file.tellg();
    if (size <= 0) throw std::runtime_error("empty shader");
    std::vector<char> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("cannot read shader");
    return bytes;
}

template<class Execute>
void qualify_gemm(Execute&& execute) {
    struct test { dimensions d; bool exact; };
    constexpr std::array cases{
        test{{1, 1, 1}, true},
        test{{17, 33, 19}, true},
        test{{33, 17, 96}, true},
        test{{37, 96, 384}, false},
        test{{29, 384, 96}, false},
        test{{23, 96, 9}, false}
    };
    for (const auto& [d, exact] : cases) {
        std::vector<float> a(std::size_t(d.rows) * d.inner);
        std::vector<float> b(std::size_t(d.inner) * d.cols);
        for (std::size_t i = 0; i < a.size(); ++i)
            a[i] = float(int((i * 37 + i / 7) % 31) - 15) / (exact ? 16.f : 11.f);
        for (std::size_t i = 0; i < b.size(); ++i)
            b[i] = float(int((i * 19 + i / 5 + 3) % 29) - 14) / (exact ? 16.f : 13.f);
        std::vector<float> c(std::size_t(d.rows) * d.cols,
                             std::numeric_limits<float>::quiet_NaN());
        execute(d, std::span<const float>(a), std::span<const float>(b), std::span<float>(c));
        const double u = std::numeric_limits<float>::epsilon() / 2.0;
        const double rounding = 2.0 * d.inner * u;
        const double gamma = rounding / (1.0 - rounding);
        double maximum_error = 0.0;
        for (std::uint32_t row = 0; row < d.rows; ++row) {
            for (std::uint32_t col = 0; col < d.cols; ++col) {
                double reference = 0.0, magnitude = 0.0;
                for (std::uint32_t k = 0; k < d.inner; ++k) {
                    const double product = double(a[row * d.inner + k]) * b[k * d.cols + col];
                    reference += product;
                    magnitude += std::abs(product);
                }
                const double result = c[row * d.cols + col];
                const double error = std::abs(result - reference);
                const double bound = exact ? 0.0 : gamma * magnitude;
                if (!std::isfinite(result) || error > bound)
                    throw std::runtime_error("GEMM mismatch at row " + std::to_string(row) +
                        ", column " + std::to_string(col) + ": result " + std::to_string(result) +
                        ", reference " + std::to_string(reference));
                if (error > maximum_error) maximum_error = error;
            }
        }
        std::cout << d.rows << 'x' << d.inner << " * " << d.inner << 'x' << d.cols
                  << ": passed, maximum absolute error " << maximum_error << '\n';
    }
}

template<class Device, class Pipeline>
void qualify_device(Device& device, Pipeline& contraction, Pipeline& norm) {
    using gpu::memory;
    qualify_gemm([&](dimensions d, auto a, auto b, auto c) {
        auto ha = device.allocate(a.size_bytes(), memory::upload);
        auto hb = device.allocate(b.size_bytes(), memory::upload);
        auto hc = device.allocate(c.size_bytes(), memory::upload);
        auto da = device.allocate(a.size_bytes(), memory::device);
        auto db = device.allocate(b.size_bytes(), memory::device);
        auto dc = device.allocate(c.size_bytes(), memory::device);
        auto out = device.allocate(c.size_bytes(), memory::readback);
        ha.write(std::as_bytes(std::span(a))); hb.write(std::as_bytes(std::span(b))); hc.write(std::as_bytes(std::span(c)));
        device.begin();
        device.copy(ha, da); device.copy(hb, db); device.copy(hc, dc);
        gpu::gemm(device, contraction, d, da, db, dc);
        device.copy(dc, out);
        device.submit();
        out.read(std::as_writable_bytes(std::span(c)));
    });

    constexpr dimensions first{17, 33, 19}, second{17, 11, 33};
    std::vector<float> a(17 * 19), b(19 * 33), w(33 * 11);
    std::vector<float> seed_mid(17 * 33, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> result(17 * 11, std::numeric_limits<float>::quiet_NaN());
    auto ha = device.allocate(a.size() * sizeof(float), memory::upload);
    auto hb = device.allocate(b.size() * sizeof(float), memory::upload);
    auto hw = device.allocate(w.size() * sizeof(float), memory::upload);
    auto hm = device.allocate(seed_mid.size() * sizeof(float), memory::upload);
    auto hz = device.allocate(result.size() * sizeof(float), memory::upload);
    auto da = device.allocate(a.size() * sizeof(float), memory::device);
    auto db = device.allocate(b.size() * sizeof(float), memory::device);
    auto dw = device.allocate(w.size() * sizeof(float), memory::device);
    auto mid = device.allocate(seed_mid.size() * sizeof(float), memory::device);
    auto final = device.allocate(result.size() * sizeof(float), memory::device);
    auto out = device.allocate(result.size() * sizeof(float), memory::readback);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = float(int(i % 13) - 6) / 16.f;
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = float(int(i % 11) - 5) / 16.f;
    hb.write(std::as_bytes(std::span(b))); hw.write(std::as_bytes(std::span(w))); hm.write(std::as_bytes(std::span(seed_mid))); hz.write(std::as_bytes(std::span(result)));

    for (int iteration = 0; iteration < 3; ++iteration) {
        for (std::size_t i = 0; i < a.size(); ++i)
            a[i] = float(int((i + 3 * iteration) % 17) - 8) / 16.f;
        ha.write(std::as_bytes(std::span(a)));
        device.begin();
        device.copy(ha, da);
        if (iteration == 0) {
            device.copy(hb, db); device.copy(hw, dw);
        }
        device.copy(hm, mid); device.copy(hz, final);
        gpu::gemm(device, contraction, first, da, db, mid);
        gpu::gemm(device, contraction, second, mid, dw, final);
        device.copy(final, out);
        device.submit();
        out.read(std::as_writable_bytes(std::span(result)));
        for (unsigned r = 0; r < 17; ++r) {
            for (unsigned n = 0; n < 11; ++n) {
                double expected = 0;
                for (unsigned j = 0; j < 33; ++j)
                    for (unsigned k = 0; k < 19; ++k)
                        expected += double(a[r * 19 + k]) * b[k * 33 + j] * w[j * 11 + n];
                if (result[r * 11 + n] != expected)
                    throw std::runtime_error("resident dependent contraction mismatch");
            }
        }
    }
    std::cout << "Resident dependent contractions: 3 submissions passed\n";

    // The normalization consumes a GPU-produced matrix, with no host access between operators.
    for (const unsigned cols : {1u, 33u, 96u, 257u, 384u}) {
        constexpr unsigned rows = 17, inner = 19;
        constexpr float epsilon = 1e-5f;
        std::vector<float> weights(inner * cols);
        std::vector<float> normalized(rows * cols, std::numeric_limits<float>::quiet_NaN());
        for (unsigned i = 0; i < weights.size(); ++i)
            weights[i] = float(int(i % 23) - 11) / 16.f;
        auto hweights = device.allocate(weights.size() * sizeof(float), memory::upload);
        auto dweights = device.allocate(weights.size() * sizeof(float), memory::device);
        auto product = device.allocate(normalized.size() * sizeof(float), memory::device);
        auto output = device.allocate(normalized.size() * sizeof(float), memory::device);
        auto seed = device.allocate(normalized.size() * sizeof(float), memory::upload);
        auto readback = device.allocate(normalized.size() * sizeof(float), memory::readback);
        hweights.write(std::as_bytes(std::span(weights)));
        seed.write(std::as_bytes(std::span(normalized)));
        device.begin();
        device.copy(hweights, dweights);
        device.copy(seed, product); device.copy(seed, output);
        gpu::gemm(device, contraction, {rows, cols, inner}, da, dweights, product);
        gpu::layer_norm(device, norm, rows, cols, epsilon, product, output);
        device.copy(output, readback);
        device.submit();
        readback.read(std::as_writable_bytes(std::span(normalized)));
        double max_error = 0;
        for (unsigned row = 0; row < rows; ++row) {
            std::vector<double> ref(cols);
            double mean = 0;
            for (unsigned col = 0; col < cols; ++col) {
                for (unsigned k = 0; k < inner; ++k)
                    ref[col] += double(a[row * inner + k]) * weights[k * cols + col];
                mean += ref[col];
            }
            mean /= cols;
            double variance = 0;
            for (auto& value : ref) { value -= mean; variance += value * value; }
            const double scale = 1 / std::sqrt(variance / cols + epsilon);
            for (unsigned col = 0; col < cols; ++col) {
                const double actual = normalized[row * cols + col];
                const double error = std::abs(actual - ref[col] * scale);
                if (!std::isfinite(actual) || error > 2e-5)
                    throw std::runtime_error("resident layer normalization mismatch");
                max_error = std::max(max_error, error);
            }
        }
        std::cout << "GEMM + layer normalization: " << rows << 'x' << cols
                  << ", maximum absolute error " << max_error << '\n';
    }
}

} // namespace mathurgy::qualification
