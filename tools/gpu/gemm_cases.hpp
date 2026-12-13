#pragma once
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

struct dimensions {
    std::uint32_t rows, cols, inner, padding = 0;
};
static_assert(sizeof(dimensions) == 16);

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

} // namespace mathurgy::qualification
