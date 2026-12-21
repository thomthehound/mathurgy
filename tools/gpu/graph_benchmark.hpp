#pragma once
#include <mathurgy/gpu/layer_norm.hpp>
#include <mathurgy/gpu/neural.hpp>
#include <mathurgy/gpu/optimizer.hpp>

namespace mathurgy::qualification {

template<class Device>
void benchmark_graph_heads(Device& device, const std::filesystem::path& shaders) {
    using gpu::activation;
    using gpu::memory;
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    auto norm = device.create_pipeline(gpu::kernel::affine_norm, shaders);
    auto dense = device.create_pipeline(gpu::kernel::gemm_activation, shaders);
    auto three = device.create_pipeline(gpu::kernel::gemm_three, shaders);
    auto partial = device.create_pipeline(gpu::kernel::column_mean, shaders);
    auto final = device.create_pipeline(gpu::kernel::column_mean_final, shaders);
    constexpr float epsilon = 1e-5f;
    constexpr float poison = -12345.f;
    for (unsigned rows : {17u, 257u, 4096u})
        for (unsigned width : {32u, 96u}) {
            const auto fixture = [](unsigned count, unsigned salt, float divisor, float shift = 0.f) {
                std::vector<float> values(count);
                for (unsigned i = 0; i < count; ++i)
                    values[i] = shift + float(int((i * 37 + i / 11 + salt * 7) % 31) - 15) / divisor;
                return values;
            };
            auto x = fixture(rows * width, 1, 16.f);
            auto gamma = fixture(width, 2, 128.f, 1.f);
            auto beta = fixture(width, 3, 64.f);
            auto w1 = fixture(width * width, 4, 128.f);
            auto b1 = fixture(width, 5, 64.f);
            auto w2 = fixture(width * 3, 6, 128.f);
            auto b2 = fixture(3, 7, 64.f);
            auto dx = foundation_upload(device, x);
            auto dg = foundation_upload(device, gamma);
            auto db = foundation_upload(device, beta);
            auto dw1 = foundation_upload(device, w1);
            auto db1 = foundation_upload(device, b1);
            auto dw2 = foundation_upload(device, w2);
            auto db2 = foundation_upload(device, b2);
            auto features = gpu::allocate<float>(device, x.size(), memory::device);
            auto hidden = gpu::allocate<float>(device, x.size(), memory::device);
            auto workspace = gpu::allocate<float>(device, gpu::mean_workspace_bytes(rows, width) / sizeof(float), memory::device);
            auto direction = gpu::allocate<float>(device, rows * 3, memory::device);
            auto mean = gpu::allocate<float>(device, width, memory::device);
            auto read_direction = gpu::allocate<float>(device, direction.size(), memory::readback);
            auto read_mean = gpu::allocate<float>(device, mean.size(), memory::readback);
            std::vector<float> actual_direction(direction.size()), actual_mean(mean.size());
            std::vector<double> expected_direction(direction.size()), expected_mean(width);
            std::vector<double> normalized(width), local_hidden(width);
            for (unsigned r = 0; r < rows; ++r) {
                double average = 0., variance = 0.;
                for (unsigned c = 0; c < width; ++c) average += x[r * width + c];
                average /= width;
                for (unsigned c = 0; c < width; ++c) {
                    const double centered = x[r * width + c] - average;
                    variance += centered * centered;
                }
                const double inverse = 1. / std::sqrt(variance / width + epsilon);
                for (unsigned c = 0; c < width; ++c) {
                    normalized[c] = (x[r * width + c] - average) * inverse * gamma[c] + beta[c];
                    expected_mean[c] += normalized[c] / rows;
                }
                for (unsigned c = 0; c < width; ++c) {
                    double value = b1[c];
                    for (unsigned j = 0; j < width; ++j) value += normalized[j] * w1[j * width + c];
                    local_hidden[c] = value / (1. + std::exp(-value));
                }
                for (unsigned c = 0; c < 3; ++c) {
                    double value = b2[c];
                    for (unsigned j = 0; j < width; ++j) value += local_hidden[j] * w2[j * 3 + c];
                    expected_direction[r * 3 + c] = std::tanh(value);
                }
            }
            const gpu::column_mean_job pool(rows, width, features.native(), workspace.native(), mean.native());
            const auto record_direction = [&] {
                gpu::gemm_three(device, three, rows, width, activation::tanh,
                                hidden.native(), dw2.native(), db2.native(), direction.native());
            };
            const auto prepare = [&] {
                device.begin();
                for (auto* b : {&features, &hidden, &workspace, &direction, &mean})
                    gpu::fill32(device, fill, b->view(), poison);
                device.submit();
            };
            const auto verify = [&] {
                device.begin();
                gpu::copy(device, direction.view(), read_direction.view());
                gpu::copy(device, mean.view(), read_mean.view());
                device.submit();
                read_direction.read(actual_direction);
                read_mean.read(actual_mean);
                for (std::size_t i = 0; i < actual_direction.size(); ++i)
                    if (!(std::abs(double(actual_direction[i]) - expected_direction[i]) <= 3e-5))
                        throw std::runtime_error("graph direction reference mismatch");
                for (unsigned i = 0; i < width; ++i)
                    if (!(std::abs(double(actual_mean[i]) - expected_mean[i]) <= 3e-5))
                        throw std::runtime_error("graph mean reference mismatch");
                return 0u;
            };
            for (unsigned order = 0; order < 3; ++order)
                foundation_samples(device, "graph_heads", rows, width, 3, order, prepare, [&] {
                    gpu::affine_layer_norm(device, norm, rows, width, epsilon,
                        dx.native(), dg.native(), db.native(), features.native());
                    gpu::gemm_activation(device, dense, {rows, width, width}, activation::silu,
                        features.native(), dw1.native(), db1.native(), hidden.native());
                    if (!order) record_direction();
                    pool.record_partials(device, partial);
                    if (order == 2) {
                        decltype(&hidden.native()) reads[]{&hidden.native(), &workspace.native()};
                        device.prepare_reads(reads);
                    }
                    if (order) record_direction();
                    pool.record_final(device, final);
                }, verify);
        }
}

}
