#pragma once
#include <mathurgy/gpu/optimizer.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/neural.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_optimizer(Device& device, Pipeline& rms_partial, Pipeline& rms_final,
                       Pipeline& feature_pipeline, Pipeline& pool_partial, Pipeline& pool_final,
                       Pipeline& step, Pipeline& apply, Pipeline& contraction, Pipeline& activation) {
    using gpu::memory;
    using buffer = decltype(device.allocate(4, memory::device));
    struct input { buffer staging, resident; };
    const auto upload = [&](const auto& values) {
        const auto bytes = std::as_bytes(std::span(values));
        input value{device.allocate(bytes.size(), memory::upload),
                    device.allocate(bytes.size(), memory::device)};
        value.staging.write(bytes);
        return value;
    };
    const auto transfer = [&](input& value) { device.copy(value.staging, value.resident); };
    const auto read = [](buffer& source, auto& values) {
        source.read(std::as_writable_bytes(std::span(values)));
    };

    constexpr unsigned rows = 513;
    constexpr double tiny = std::numeric_limits<float>::min();
    const std::array<float, 3> logs{-19.f, -8.f, -2.f};
    std::vector<float> gradient(rows * 3), last_gradient(rows * 3), last_update(rows * 3);
    std::vector<std::uint32_t> mask(rows);
    for (unsigned i = 0; i < rows * 3; ++i) {
        last_gradient[i] = float(int(i % 19) - 9) / 32.f;
        last_update[i] = float(int(i % 17) - 8) * float(std::exp(double(logs[i % 3]))) / 8.f;
    }
    auto dhg = upload(last_gradient), dhu = upload(last_update), dl = upload(logs);
    auto dg = upload(gradient), dm = upload(mask);
    auto workspace = device.allocate(gpu::rms_workspace_bytes(rows), memory::device);
    auto rms = device.allocate(sizeof(float), memory::device);
    auto features = device.allocate(gpu::matrix_bytes(rows, 9), memory::device);
    auto raw = device.allocate(gpu::matrix_bytes(rows, 3), memory::device);
    auto rr = device.allocate(rms.size(), memory::readback);
    auto rf = device.allocate(features.size(), memory::readback);
    auto rg = device.allocate(raw.size(), memory::readback);
    std::vector<float> actual_features(rows * 9), actual_raw(rows * 3);
    std::array<float, 1> actual_rms{};
    const std::array<float, 1> poison{std::numeric_limits<float>::quiet_NaN()};
    const std::vector<float> poison_features(rows * 9, poison[0]), poison_raw(rows * 3, poison[0]);
    auto pr = device.allocate(rms.size(), memory::upload);
    auto pf = device.allocate(features.size(), memory::upload);
    auto pg = device.allocate(raw.size(), memory::upload);
    pr.write(std::as_bytes(std::span(poison)));
    pf.write(std::as_bytes(std::span(poison_features)));
    pg.write(std::as_bytes(std::span(poison_raw)));

    for (unsigned test = 0; test < 6; ++test) {
        const float magnitude = test == 1 ? 1e20f : test == 2 ? 1e-20f : test == 3 ? 0.f : 1.f;
        for (unsigned row = 0; row < rows; ++row) {
            mask[row] = test == 4 ? 1 : test == 5 ? unsigned(row != rows - 1) : unsigned(row % 7 == 0);
            for (unsigned c = 0; c < 3; ++c)
                gradient[3 * row + c] = mask[row] ? 1e30f :
                    magnitude * (float(int((row * 13 + c * 7) % 31) - 15) / 16.f);
        }
        dg.staging.write(std::as_bytes(std::span(gradient)));
        dm.staging.write(std::as_bytes(std::span(mask)));
        device.begin();
        if (test == 0) { transfer(dhg); transfer(dhu); transfer(dl); }
        transfer(dg); transfer(dm);
        device.copy(pr, rms); device.copy(pf, features); device.copy(pg, raw);
        gpu::masked_rms(device, rms_partial, rms_final, rows, dg.resident, dm.resident, workspace, rms);
        gpu::history_features(device, feature_pipeline, rows, dg.resident, dhg.resident, dhu.resident,
                              dm.resident, rms, dl.resident, features, raw);
        device.copy(rms, rr); device.copy(features, rf); device.copy(raw, rg);
        device.submit();
        read(rr, actual_rms); read(rf, actual_features); read(rg, actual_raw);

        double peak = 0, squares = 0;
        unsigned count = 0;
        for (unsigned row = 0; row < rows; ++row)
            if (!mask[row])
                for (unsigned c = 0; c < 3; ++c)
                    peak = std::max(peak, std::abs(double(gradient[3 * row + c])));
        for (unsigned row = 0; row < rows; ++row)
            if (!mask[row])
                for (unsigned c = 0; c < 3; ++c) {
                    const double value = gradient[3 * row + c] / (peak > 0 ? peak : 1);
                    squares += value * value;
                    ++count;
                }
        const double expected_rms = std::max(peak * std::sqrt(std::max(squares / std::max(count, 1u), tiny)), tiny);
        if (!std::isfinite(actual_rms[0]) || std::abs(actual_rms[0] / expected_rms - 1) > 2e-6)
            throw std::runtime_error("masked RMS mismatch in case " + std::to_string(test));
        double maximum = 0;
        for (unsigned row = 0; row < rows; ++row)
            for (unsigned c = 0; c < 3; ++c) {
                const unsigned i = row * 3 + c;
                const float g = mask[row] ? 0.f : gradient[i];
                if (actual_raw[i] != g) throw std::runtime_error("masked raw gradient mismatch");
                const double expected[]{10 * std::tanh(double(g) / expected_rms / 10),
                    mask[row] ? 0 : 10 * std::tanh(double(last_gradient[i]) / expected_rms / 10),
                    mask[row] ? 0 : 10 * std::tanh(double(last_update[i]) / std::exp(double(logs[c])) / 10)};
                for (unsigned k = 0; k < 3; ++k) {
                    const float value = actual_features[row * 9 + 3 * k + c];
                    const double error = std::abs(value - expected[k]);
                    if (!std::isfinite(value) || error > 2e-5)
                        throw std::runtime_error("history feature mismatch in case " + std::to_string(test));
                    maximum = std::max(maximum, error);
                }
            }
        std::cout << "Masked RMS + history features case " << test
                  << ": passed, maximum feature error " << maximum << '\n';
    }

    // The scale controller consumes a pooled matrix; all rows participate.
    constexpr unsigned width = 97;
    std::vector<float> hidden(rows * width), weights(width * 3), direction(rows * 3);
    for (unsigned i = 0; i < hidden.size(); ++i)
        hidden[i] = float(int((i * 17 + i / 7) % 41) - 20) / 16.f;
    for (unsigned i = 0; i < weights.size(); ++i)
        weights[i] = float(int(i % 13) - 6) / 64.f;
    for (unsigned i = 0; i < direction.size(); ++i)
        direction[i] = float(int(i % 31) - 15) / 16.f;
    const std::array<float, 3> bias{-20.f, 0.f, 2.f};
    auto dh = upload(hidden), dw = upload(weights), db = upload(bias), dd = upload(direction);
    auto pool_workspace = device.allocate(gpu::mean_workspace_bytes(rows, width), memory::device);
    auto pooled = device.allocate(gpu::matrix_bytes(1, width), memory::device);
    auto projected = device.allocate(12, memory::device);
    auto logits = device.allocate(12, memory::device);
    auto next = device.allocate(12, memory::device);
    auto scale = device.allocate(12, memory::device);
    auto update = device.allocate(gpu::matrix_bytes(rows, 3), memory::device);
    auto rp = device.allocate(pooled.size(), memory::readback);
    auto rn = device.allocate(next.size(), memory::readback);
    auto rs = device.allocate(scale.size(), memory::readback);
    auto ru = device.allocate(update.size(), memory::readback);

    device.begin();
    transfer(dh); transfer(dw); transfer(db); transfer(dd);
    gpu::column_mean(device, pool_partial, pool_final, rows, width, dh.resident, pool_workspace, pooled);
    gpu::gemm(device, contraction, {1, 3, width}, pooled, dw.resident, projected);
    gpu::bias_activation(device, activation, 1, 3, gpu::activation::identity, projected, db.resident, logits);
    gpu::step_scale(device, step, -20.f, logits, dl.resident, next, scale);
    gpu::scale_direction(device, apply, rows, dd.resident, scale, update);
    device.copy(pooled, rp); device.copy(next, rn); device.copy(scale, rs); device.copy(update, ru);
    device.submit();

    std::vector<float> actual_pool(width), actual_update(rows * 3);
    std::array<float, 3> actual_next{}, actual_scale{};
    read(rp, actual_pool); read(rn, actual_next); read(rs, actual_scale); read(ru, actual_update);
    std::vector<double> expected_pool(width);
    for (unsigned c = 0; c < width; ++c) {
        for (unsigned row = 0; row < rows; ++row)
            expected_pool[c] += hidden[row * width + c];
        expected_pool[c] /= rows;
        if (!std::isfinite(actual_pool[c]) || std::abs(actual_pool[c] - expected_pool[c]) > 2e-6)
            throw std::runtime_error("column pooling mismatch");
    }
    std::array<double, 3> expected_scale{};
    for (unsigned c = 0; c < 3; ++c) {
        double logit = bias[c];
        for (unsigned k = 0; k < width; ++k) logit += expected_pool[k] * weights[k * 3 + c];
        const double expected_next = std::max(double(logs[c]) + 2 * std::tanh(logit / 2) - 1, -20.0);
        expected_scale[c] = std::exp(expected_next);
        if (!std::isfinite(actual_next[c]) || std::abs(actual_next[c] - expected_next) > 2e-6 ||
            !std::isfinite(actual_scale[c]) || std::abs(actual_scale[c] / expected_scale[c] - 1) > 4e-6)
            throw std::runtime_error("scale controller mismatch");
    }
    if (actual_next[0] != -20.f) throw std::runtime_error("minimum log scale not enforced");
    for (unsigned i = 0; i < actual_update.size(); ++i)
        if (!std::isfinite(actual_update[i]) ||
            std::abs(actual_update[i] - expected_scale[i % 3] * direction[i]) > 4e-6 * expected_scale[i % 3])
            throw std::runtime_error("scaled direction mismatch");
    std::cout << "Resident column pooling + scale controller + direction: passed\n";
}
}
