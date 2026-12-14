#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/layer_norm.hpp>
#include <mathurgy/gpu/neural.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mathurgy::qualification {

inline double reference_activation(double x, gpu::activation op) {
    switch (op) {
    case gpu::activation::identity: return x;
    case gpu::activation::silu: return x / (1 + std::exp(-x));
    case gpu::activation::gelu: return 0.5 * x * std::erfc(-x / std::sqrt(2.0));
    case gpu::activation::tanh: return std::tanh(x);
    }
    throw std::invalid_argument("invalid reference activation");
}

inline void compare_values(const char* label, std::span<const float> actual,
                           std::span<const double> expected, double tolerance) {
    double maximum = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(double(actual[i]) - expected[i]);
        if (!std::isfinite(actual[i]) || error > tolerance)
            throw std::runtime_error(std::string(label) + " mismatch at " + std::to_string(i) +
                                     ": actual " + std::to_string(actual[i]) +
                                     ", expected " + std::to_string(expected[i]));
        maximum = std::max(maximum, error);
    }
    std::cout << label << ": passed, maximum absolute error " << maximum << '\n';
}

template<class Device, class Pipeline>
void qualify_narrow_contractions(Device& device, Pipeline& three, Pipeline& vector) {
    using gpu::memory;
    using gpu::activation;
    const auto test = [&](unsigned rows, unsigned inner, unsigned cols, activation op) {
        std::vector<float> a(rows * inner), b(inner * cols), bias(cols);
        for (unsigned i = 0; i < a.size(); ++i) a[i] = float(int(i % 23) - 11) / 16.f;
        for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int((i * 7 + i / 3) % 29) - 14) / 32.f;
        for (unsigned i = 0; i < cols; ++i) bias[i] = float(int(i % 7) - 3) / 16.f;
        std::vector<float> actual(rows * cols, std::numeric_limits<float>::quiet_NaN());
        const auto stage = [&](const auto& values) {
            auto bytes = std::as_bytes(std::span(values));
            auto result = device.allocate(bytes.size(), memory::upload);
            result.write(bytes);
            return result;
        };
        auto ha = stage(a), hb = stage(b), hc = stage(bias), seed = stage(actual);
        auto da = device.allocate(ha.size(), memory::device);
        auto db = device.allocate(hb.size(), memory::device);
        auto dc = device.allocate(hc.size(), memory::device);
        auto out = device.allocate(seed.size(), memory::device);
        auto readback = device.allocate(out.size(), memory::readback);
        device.begin();
        device.copy(ha, da); device.copy(hb, db); device.copy(hc, dc); device.copy(seed, out);
        if (cols == 3)
            gpu::gemm_three(device, three, rows, inner, op, da, db, dc, out);
        else
            gpu::gemv_activation(device, vector, inner, cols, op, da, db, dc, out);
        device.copy(out, readback);
        device.submit();
        readback.read(std::as_writable_bytes(std::span(actual)));
        std::vector<double> expected(actual.size());
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < cols; ++c) {
                double sum = bias[c];
                for (unsigned k = 0; k < inner; ++k)
                    sum += double(a[r * inner + k]) * b[k * cols + c];
                expected[r * cols + c] = reference_activation(sum, op);
            }
        const std::string label = std::to_string(rows) + "x" + std::to_string(inner) +
            " * " + std::to_string(inner) + "x" + std::to_string(cols) + " specialized contraction";
        compare_values(label.c_str(), actual, expected, 2e-5);
    };
    test(5, 97, 3, activation::tanh);
    test(1, 7, 35, activation::silu);
    test(1, 97, 65, activation::silu);
    test(1, 7, 3, activation::identity);
}

template<class Device, class Pipeline>
void qualify_graph(Device& device, Pipeline& gemm, Pipeline& norm, Pipeline& activate,
                   Pipeline& residual, Pipeline& mean) {
    using gpu::memory;
    constexpr unsigned rows = 17, width = 96, hidden = 384;
    constexpr float epsilon = 1e-5f;
    using buffer = decltype(device.allocate(4, memory::device));

    // Keep staging and resident storage alive independently of command recording.
    struct input {
        buffer staging, resident;
    };
    const auto upload = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        input result{device.allocate(bytes.size(), memory::upload),
                     device.allocate(bytes.size(), memory::device)};
        result.staging.write(bytes);
        return result;
    };
    const auto transfer = [&](input& value) { device.copy(value.staging, value.resident); };

    const auto fixture = [](unsigned count, unsigned period, unsigned salt, float divisor) -> std::vector<float> {
        std::vector<float> values(count);
        for (unsigned i = 0; i < count; ++i)
            values[i] = float(int((i * 37 + i / 7 + salt) % period) - int(period / 2)) / divisor;
        return values;
    };

    // Direct activation qualification includes negative tails, zero and saturation.
    {
        const std::vector<float> values{-20, -10, -6, -3, -1, -0.125f, 0, 0.125f, 1, 3, 6, 10, 20};
        auto bias = fixture(static_cast<unsigned>(values.size()), 7, 2, 16);
        bias[0] = bias[6] = bias.back() = 0;
        auto x = upload(values), b = upload(bias);
        std::vector<float> actual(values.size(), std::numeric_limits<float>::quiet_NaN());
        auto poison = device.allocate(actual.size() * sizeof(float), memory::upload);
        poison.write(std::as_bytes(std::span(actual)));
        auto output = device.allocate(actual.size() * sizeof(float), memory::device);
        auto readback = device.allocate(output.size(), memory::readback);
        for (const auto op : {gpu::activation::identity, gpu::activation::silu,
                              gpu::activation::gelu, gpu::activation::tanh}) {
            device.begin();
            transfer(x); transfer(b);
            device.copy(poison, output);
            gpu::bias_activation(device, activate, 1, static_cast<unsigned>(values.size()),
                                 op, x.resident, b.resident, output);
            device.copy(output, readback);
            device.submit();
            readback.read(std::as_writable_bytes(std::span(actual)));
            std::vector<double> expected(values.size());
            for (std::size_t i = 0; i < values.size(); ++i)
                expected[i] = reference_activation(double(values[i]) + bias[i], op);
            const char* names[]{"Bias + identity", "Bias + SiLU", "Bias + GELU", "Bias + tanh"};
            compare_values(names[static_cast<unsigned>(op)], actual, expected, 5e-6);
        }
    }

    const std::vector<float> x = fixture(rows * width, 31, 1, 16);
    auto gamma1 = fixture(width, 11, 3, 32);
    auto gamma2 = fixture(width, 13, 7, 32);
    for (auto& v : gamma1) v += 1;
    for (auto& v : gamma2) v += 1;
    const auto beta1 = fixture(width, 9, 4, 32);
    const auto beta2 = fixture(width, 7, 6, 32);
    const auto projection = fixture(width * width, 17, 2, 128);
    const auto projection_bias = fixture(width, 11, 9, 64);
    const auto up = fixture(width * hidden, 19, 5, 128);
    const auto up_bias = fixture(hidden, 13, 1, 64);
    const auto down = fixture(hidden * width, 23, 11, 256);
    const auto down_bias = fixture(width, 9, 8, 64);

    std::vector<std::uint32_t> offsets{0}, neighbors;
    for (unsigned row = 0; row < rows; ++row) {
        // Include empty rows, self edges, duplicates and a high-degree row.
        const unsigned degree = row == 0 ? 0 : row == 1 ? 257 : row % 5 + 1;
        for (unsigned j = 0; j < degree; ++j)
            neighbors.push_back((row + j * 3) % rows);
        offsets.push_back(static_cast<std::uint32_t>(neighbors.size()));
    }
    gpu::validate_csr(rows, rows, offsets, neighbors);

    auto dx = upload(x), dg1 = upload(gamma1), db1 = upload(beta1);
    auto dg2 = upload(gamma2), db2 = upload(beta2);
    auto dp = upload(projection), dpb = upload(projection_bias);
    auto du = upload(up), dub = upload(up_bias), dd = upload(down), ddb = upload(down_bias);
    auto dor = upload(offsets), dni = upload(neighbors);

    const std::vector<float> poison_width(rows * width, std::numeric_limits<float>::quiet_NaN());
    const std::vector<float> poison_hidden(rows * hidden, std::numeric_limits<float>::quiet_NaN());
    auto pw = device.allocate(poison_width.size() * sizeof(float), memory::upload);
    auto ph = device.allocate(poison_hidden.size() * sizeof(float), memory::upload);
    pw.write(std::as_bytes(std::span(poison_width)));
    ph.write(std::as_bytes(std::span(poison_hidden)));
    auto n1 = device.allocate(pw.size(), memory::device);
    auto aggregate = device.allocate(n1.size(), memory::device);
    auto projected = device.allocate(n1.size(), memory::device);
    auto r1 = device.allocate(n1.size(), memory::device);
    auto n2 = device.allocate(n1.size(), memory::device);
    auto expanded = device.allocate(ph.size(), memory::device);
    auto activated = device.allocate(expanded.size(), memory::device);
    auto contracted = device.allocate(n1.size(), memory::device);
    auto output = device.allocate(n1.size(), memory::device);

    auto mean_readback = device.allocate(aggregate.size(), memory::readback);
    auto activation_readback = device.allocate(activated.size(), memory::readback);
    auto final_readback = device.allocate(output.size(), memory::readback);

    device.begin();
    for (auto* value : {&dx, &dg1, &db1, &dg2, &db2, &dp, &dpb, &du, &dub, &dd, &ddb,
                        &dor, &dni})
        transfer(*value);
    for (auto* target : {&n1, &aggregate, &projected, &r1, &n2, &contracted, &output})
        device.copy(pw, *target);
    device.copy(ph, expanded);
    device.copy(ph, activated);

    gpu::affine_layer_norm(device, norm, rows, width, epsilon, dx.resident, dg1.resident, db1.resident, n1);
    gpu::csr_mean(device, mean, rows, rows, width, n1, dor.resident, dni.resident, aggregate);
    gpu::gemm(device, gemm, {rows, width, width}, aggregate, dp.resident, projected);
    gpu::bias_residual(device, residual, rows, width, projected, dpb.resident, dx.resident, r1);
    gpu::affine_layer_norm(device, norm, rows, width, epsilon, r1, dg2.resident, db2.resident, n2);
    gpu::gemm(device, gemm, {rows, hidden, width}, n2, du.resident, expanded);
    gpu::bias_activation(device, activate, rows, hidden, gpu::activation::gelu, expanded, dub.resident, activated);
    gpu::gemm(device, gemm, {rows, width, hidden}, activated, dd.resident, contracted);
    gpu::bias_residual(device, residual, rows, width, contracted, ddb.resident, r1, output);
    device.copy(aggregate, mean_readback);
    device.copy(activated, activation_readback);
    device.copy(output, final_readback);
    device.submit();

    const auto reference_norm = [&](std::span<const double> values, const auto& gamma, const auto& beta) {
        std::vector<double> result(values.size());
        for (unsigned r = 0; r < rows; ++r) {
            double average = 0, variance = 0;
            for (unsigned c = 0; c < width; ++c) average += values[r * width + c];
            average /= width;
            for (unsigned c = 0; c < width; ++c) {
                const double d = values[r * width + c] - average;
                variance += d * d;
            }
            const double scale = 1 / std::sqrt(variance / width + epsilon);
            for (unsigned c = 0; c < width; ++c)
                result[r * width + c] = (values[r * width + c] - average) * scale * gamma[c] + beta[c];
        }
        return result;
    };
    const auto reference_linear = [&](std::span<const double> values, unsigned k, unsigned n,
                                      const auto& weights, const auto& bias) {
        std::vector<double> result(rows * n);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < n; ++c) {
                double sum = 0;
                for (unsigned i = 0; i < k; ++i) sum += values[r * k + i] * weights[i * n + c];
                result[r * n + c] = sum + bias[c];
            }
        return result;
    };

    const std::vector<double> source(x.begin(), x.end());
    const auto ref_n1 = reference_norm(source, gamma1, beta1);
    std::vector<double> ref_aggregate(rows * width);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < width; ++c) {
            double sum = 0;
            for (auto edge = offsets[r]; edge < offsets[r + 1]; ++edge)
                sum += ref_n1[neighbors[edge] * width + c];
            if (offsets[r] != offsets[r + 1])
                ref_aggregate[r * width + c] = sum / (offsets[r + 1] - offsets[r]);
        }
    auto ref_r1 = reference_linear(ref_aggregate, width, width, projection, projection_bias);
    for (std::size_t i = 0; i < source.size(); ++i) ref_r1[i] += source[i];
    const auto ref_n2 = reference_norm(ref_r1, gamma2, beta2);
    auto ref_activation = reference_linear(ref_n2, width, hidden, up, up_bias);
    for (auto& v : ref_activation) v = reference_activation(v, gpu::activation::gelu);
    auto ref_output = reference_linear(ref_activation, hidden, width, down, down_bias);
    for (std::size_t i = 0; i < ref_output.size(); ++i) ref_output[i] += ref_r1[i];

    std::vector<float> actual_mean(rows * width), actual_activation(rows * hidden), actual_output(rows * width);
    mean_readback.read(std::as_writable_bytes(std::span(actual_mean)));
    activation_readback.read(std::as_writable_bytes(std::span(actual_activation)));
    final_readback.read(std::as_writable_bytes(std::span(actual_output)));
    compare_values("Affine normalization + CSR mean", actual_mean, ref_aggregate, 2e-5);
    compare_values("Graph block expanded GELU", actual_activation, ref_activation, 5e-5);
    compare_values("Resident residual graph block", actual_output, ref_output, 1e-4);
}
}
