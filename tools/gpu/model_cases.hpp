#pragma once
#include <mathurgy/gpu/graph_optimizer.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <vector>
#include <stdexcept>
#include <utility>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_model(Device& device, gpu::optimizer_pipelines<Pipeline> kernels) {
    using gpu::memory;
    using gpu::activation;
    using vector = std::vector<double>;
    using host = std::span<const float>;
    using linear = gpu::linear_parameters<host>;
    using norm = gpu::norm_parameters<host>;
    constexpr unsigned rows = 257, width = 96, expanded = 384;
    constexpr double epsilon = 1e-5f;

    // All arrays are distinct, with nonzero biases and asymmetric weights.
    std::vector<std::vector<float>> parameters;
    parameters.reserve(24);
    const auto fixture = [&](unsigned count, float divisor, float shift = 0.f) -> host {
        const auto salt = static_cast<unsigned>(parameters.size());
        auto& data = parameters.emplace_back(count);
        for (unsigned i = 0; i < count; ++i)
            data[i] = shift + float(int((i * 37 + i / 11 + salt * 7) % 31) - 15) / divisor;
        return data;
    };
    const auto dense = [&](unsigned k, unsigned n) -> linear {
        return {fixture(k * n, 128.f), fixture(n, 64.f)};
    };
    const auto affine = [&]() -> norm {
        return {fixture(width, 128.f, 1.f), fixture(width, 64.f)};
    };
    const gpu::graph_optimizer_parameters<host> p{
        dense(9, width), dense(width, width), dense(width, width),
        dense(width, expanded), dense(expanded, width),
        affine(), affine(), affine(),
        dense(width, width), dense(width, 3), dense(width, width), dense(width, 3)
    };
    std::vector<std::uint32_t> offsets{0}, neighbors, pinned(rows);
    for (unsigned r = 0; r < rows; ++r) {
        pinned[r] = r % 7 == 0;
        const unsigned degree = r == 0 ? 0 : r == 1 ? 257 : 1 + r % 5;
        for (unsigned j = 0; j < degree; ++j)
            neighbors.push_back((r + j * 3) % rows);
        offsets.push_back(static_cast<std::uint32_t>(neighbors.size()));
    }
    gpu::graph_optimizer model(device, kernels, rows, width, p, offsets, neighbors);

    const auto allocate = [&](std::size_t bytes) { return device.allocate(bytes, memory::device); };
    const auto stage = [&](const auto& values) {
        const auto bytes = std::as_bytes(std::span(values));
        auto staging = device.allocate(bytes.size(), memory::upload);
        staging.write(bytes);
        return staging;
    };
    std::vector<float> gradient(rows * 3), previous_gradient(rows * 3), previous_update(rows * 3);
    std::array<float, 3> initial_log{-19.75f, -8.f, -3.f};
    for (unsigned i = 0; i < rows * 3; ++i) {
        previous_gradient[i] = float(int(i % 13) - 6) / 32.f;
        previous_update[i] = float(int(i % 11) - 5) * float(std::exp(double(initial_log[i % 3]))) / 8.f;
    }
    auto hg = stage(gradient), hpg = stage(previous_gradient), hpu = stage(previous_update);
    auto hl = stage(initial_log), hp = stage(pinned);
    auto dg = allocate(hg.size()), dp = allocate(hp.size());
    auto pg = allocate(hpg.size()), pu = allocate(hpu.size()), log = allocate(hl.size());
    auto next_pg = allocate(pg.size()), next_pu = allocate(pu.size()), next_log = allocate(log.size());
    auto rg = device.allocate(pg.size(), memory::readback);
    auto ru = device.allocate(pu.size(), memory::readback);
    auto rl = device.allocate(log.size(), memory::readback);
    device.begin();
    device.copy(hpg, pg); device.copy(hpu, pu); device.copy(hl, log); device.copy(hp, dp);
    device.submit();

    const auto reference_linear = [](const vector& x, unsigned n, unsigned k, unsigned out,
                                     const linear& weight, activation op) {
        vector result(n * out);
        for (unsigned r = 0; r < n; ++r)
            for (unsigned c = 0; c < out; ++c) {
                double value = weight.bias[c];
                for (unsigned j = 0; j < k; ++j)
                    value += x[r * k + j] * weight.weight[j * out + c];
                switch (op) {
                case activation::identity: break;
                case activation::silu: value /= 1 + std::exp(-value); break;
                case activation::gelu: value *= 0.5 * std::erfc(-value / std::sqrt(2.0)); break;
                case activation::tanh: value = std::tanh(value); break;
                }
                result[r * out + c] = value;
            }
        return result;
    };
    const auto reference_norm = [&](const vector& x, const norm& weight) {
        vector result(x.size());
        for (unsigned r = 0; r < rows; ++r) {
            double average = 0, variance = 0;
            for (unsigned c = 0; c < width; ++c) average += x[r * width + c];
            average /= width;
            for (unsigned c = 0; c < width; ++c) {
                double centered = x[r * width + c] - average;
                variance += centered * centered;
            }
            const double inv = 1 / std::sqrt(variance / width + epsilon);
            for (unsigned c = 0; c < width; ++c)
                result[r * width + c] = (x[r * width + c] - average) * inv * weight.gamma[c] + weight.beta[c];
        }
        return result;
    };

    vector ref_pg(previous_gradient.begin(), previous_gradient.end());
    vector ref_pu(previous_update.begin(), previous_update.end());
    vector ref_log(initial_log.begin(), initial_log.end());
    std::vector<float> actual_pg(rows * 3), actual_pu(rows * 3);
    std::array<float, 3> actual_log{};
    for (unsigned iteration = 0; iteration < 3; ++iteration) {
        for (unsigned i = 0; i < gradient.size(); ++i)
            gradient[i] = float(int((i * 17 + iteration * 5 + i / 7) % 31) - 15) / 16.f;

        hg.write(std::as_bytes(std::span(gradient)));
        device.begin();
        device.copy(hg, dg);
        model.record(dg, pg, pu, dp, log, next_pg, next_log, next_pu);
        decltype(&next_pg) results[]{&next_pg, &next_pu, &next_log};
        device.prepare_copy_sources(results);
        device.copy(next_pg, rg); device.copy(next_pu, ru); device.copy(next_log, rl);
        device.submit();
        rg.read(std::as_writable_bytes(std::span(actual_pg)));
        ru.read(std::as_writable_bytes(std::span(actual_pu)));
        rl.read(std::as_writable_bytes(std::span(actual_log)));

        vector raw(rows * 3), features(rows * 9);
        double squares = 0;
        unsigned count = 0;
        for (unsigned r = 0; r < rows; ++r)
            if (!pinned[r])
                for (unsigned c = 0; c < 3; ++c) {
                    const unsigned i = 3 * r + c;
                    raw[i] = gradient[i];
                    squares += raw[i] * raw[i];
                    ++count;
                }
        const double rms = std::max(std::sqrt(squares / std::max(count, 1u)),
                                    double(std::numeric_limits<float>::min()));
        for (unsigned r = 0; r < rows; ++r)
            if (!pinned[r])
                for (unsigned c = 0; c < 3; ++c) {
                    const unsigned i = 3 * r + c;
                    features[9 * r + c] = 10 * std::tanh(raw[i] / rms / 10);
                    features[9 * r + c + 3] = 10 * std::tanh(ref_pg[i] / rms / 10);
                    features[9 * r + c + 6] = 10 * std::tanh(ref_pu[i] / std::exp(ref_log[c]) / 10);
                }

        auto hidden = reference_linear(features, rows, 9, width, p.encoder_in, activation::silu);
        hidden = reference_linear(hidden, rows, width, width, p.encoder_out, activation::identity);
        const auto normalized = reference_norm(hidden, p.norm1);
        vector mean(rows * width);
        for (unsigned r = 0; r < rows; ++r) {
            const auto degree = offsets[r + 1] - offsets[r];
            if (degree)
                for (unsigned c = 0; c < width; ++c) {
                    for (auto j = offsets[r]; j < offsets[r + 1]; ++j)
                        mean[r * width + c] += normalized[neighbors[j] * width + c];
                    mean[r * width + c] /= degree;
                }
        }
        auto projected = reference_linear(mean, rows, width, width, p.projection, activation::identity);
        for (unsigned i = 0; i < hidden.size(); ++i) hidden[i] += projected[i];
        auto mlp = reference_linear(reference_norm(hidden, p.norm2), rows, width, expanded, p.expand, activation::gelu);
        mlp = reference_linear(mlp, rows, expanded, width, p.contract, activation::identity);
        for (unsigned i = 0; i < hidden.size(); ++i) hidden[i] += mlp[i];
        hidden = reference_norm(hidden, p.output_norm);
        auto direction = reference_linear(hidden, rows, width, width, p.direction_in, activation::silu);
        direction = reference_linear(direction, rows, width, 3, p.direction_out, activation::tanh);
        vector pooled(width);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < width; ++c) pooled[c] += hidden[r * width + c] / rows;
        auto logits = reference_linear(pooled, 1, width, width, p.scale_in, activation::silu);
        logits = reference_linear(logits, 1, width, 3, p.scale_out, activation::identity);
        for (unsigned c = 0; c < 3; ++c) {
            ref_log[c] = std::max(ref_log[c] + 2 * std::tanh(logits[c] / 2) - 1, -20.0);
            if (!std::isfinite(actual_log[c]) || std::abs(actual_log[c] - ref_log[c]) > 3e-5)
                throw std::runtime_error("complete optimizer log scale mismatch");
        }
        double maximum = 0;
        for (unsigned i = 0; i < raw.size(); ++i) {
            if (actual_pg[i] != raw[i]) throw std::runtime_error("complete optimizer raw gradient mismatch");
            const double scale = std::exp(ref_log[i % 3]);
            const double error = std::abs(actual_pu[i] / scale - direction[i]);
            if (!std::isfinite(actual_pu[i]) || error > 1e-4)
                throw std::runtime_error("complete optimizer proposal mismatch");
            maximum = std::max(maximum, error);
            ref_pu[i] = direction[i] * scale;
        }
        ref_pg = std::move(raw);
        // This fixture accepts the proposal unchanged; an application may accept a different update.
        std::swap(pg, next_pg); std::swap(pu, next_pu); std::swap(log, next_log);
        std::cout << "Resident complete optimizer step " << iteration + 1
                  << ": passed, maximum scale-normalized proposal error " << maximum << '\n';
    }
}
}
