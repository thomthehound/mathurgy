#pragma once
#include <mathurgy/gpu/graph_optimizer.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>
#include <utility>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_checkpoint(Device& device, gpu::optimizer_pipelines<Pipeline> kernels,
                        const std::filesystem::path& path, bool benchmark) {
    using gpu::memory;
    using host = std::span<const float>;
    using linear = gpu::linear_parameters<host>;
    using norm = gpu::norm_parameters<host>;
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open optimizer fixture");
    const auto read = [&](auto& values) {
        auto bytes = std::as_writable_bytes(std::span(values));
        if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
            throw std::runtime_error("truncated optimizer fixture");
    };
    std::array<char, 4> magic{};
    std::array<std::uint32_t, 4> header{};
    read(magic); read(header);
    const auto [rows, width, edges, steps] = header;
    if (magic != std::array{'M', 'G', 'O', 'P'} || !rows || rows > 65535 ||
        !width || width > 65535 || !edges || !steps || steps > 32)
        throw std::runtime_error("invalid optimizer fixture header");

    // Size must match the complete schema before allocating payload storage.
    const std::uint64_t w = width, r = rows;
    const std::uint64_t parameter_count = 12 * w * w + 31 * w + 6;
    // Dense matrices: 9w + 4w² + 8w² + 6w; biases and affine vectors: 16w + 6.
    const std::uint64_t expected_bytes = 20 + 4 * (parameter_count +
        (r + 1) + edges + r + 6 * r + 3 + steps * (9 * r + 3));
    if (std::filesystem::file_size(path) != expected_bytes)
        throw std::runtime_error("optimizer fixture size mismatch");

    std::vector<std::vector<float>> storage;
    storage.reserve(24);
    const auto floats = [&](std::size_t count) -> host {
        auto& result = storage.emplace_back(count);
        read(result);
        if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite optimizer fixture parameters");
        return result;
    };
    const auto dense = [&](unsigned k, unsigned n) -> linear {
        return {floats(gpu::matrix_bytes(k, n) / sizeof(float)), floats(n)};
    };
    const auto affine = [&]() -> norm { return {floats(width), floats(width)}; };
    const gpu::graph_optimizer_parameters<host> p{
        dense(9, width), dense(width, width), dense(width, width),
        dense(width, 4 * width), dense(4 * width, width),
        affine(), affine(), affine(),
        dense(width, width), dense(width, 3), dense(width, width), dense(width, 3)
    };
    std::vector<std::uint32_t> offsets(std::size_t(rows) + 1), neighbors(edges), pinned(rows);
    read(offsets); read(neighbors); read(pinned);
    gpu::validate_csr(rows, rows, offsets, neighbors);
    gpu::graph_optimizer model(device, kernels, rows, width, p, offsets, neighbors);
    const auto allocate = [&](std::size_t bytes) { return device.allocate(bytes, memory::device); };
    const auto upload = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    std::vector<float> previous_gradient(rows * 3), previous_update(rows * 3), gradient(rows * 3);
    std::array<float, 3> initial_log{};
    read(previous_gradient); read(previous_update); read(initial_log);
    auto hpg = upload(previous_gradient), hpu = upload(previous_update), hl = upload(initial_log);
    auto hp = upload(pinned), hg = upload(gradient);
    auto pg = allocate(hpg.size()), pu = allocate(hpu.size()), log = allocate(hl.size());
    auto dp = allocate(hp.size()), dg = allocate(hg.size());
    auto next_pg = allocate(pg.size()), next_pu = allocate(pu.size()), next_log = allocate(log.size());
    auto rg = device.allocate(pg.size(), memory::readback);
    auto ru = device.allocate(pu.size(), memory::readback);
    auto rl = device.allocate(log.size(), memory::readback);
    device.begin();
    device.copy(hpg, pg); device.copy(hpu, pu); device.copy(hl, log); device.copy(hp, dp);
    device.submit();

    std::vector<float> expected_raw(rows * 3), expected_update(rows * 3);
    std::vector<float> actual_raw(rows * 3), actual_update(rows * 3);
    std::array<float, 3> expected_log{}, actual_log{};
    for (unsigned i = 0; i < steps; ++i) {
        read(gradient); read(expected_raw); read(expected_update); read(expected_log);
        hg.write(std::as_bytes(std::span(gradient)));
        device.begin();
        device.copy(hg, dg);
        model.record(dg, pg, pu, dp, log, next_pg, next_log, next_pu);
        device.copy(next_pg, rg); device.copy(next_pu, ru); device.copy(next_log, rl);
        device.submit();
        rg.read(std::as_writable_bytes(std::span(actual_raw)));
        ru.read(std::as_writable_bytes(std::span(actual_update)));
        rl.read(std::as_writable_bytes(std::span(actual_log)));
        const auto verify = [&] {
            double maximum = 0, log_error = 0;
            for (unsigned c = 0; c < 3; ++c) {
                const double error = std::abs(double(actual_log[c]) - expected_log[c]);
                if (!std::isfinite(error) || error > 1e-4)
                    throw std::runtime_error("checkpoint log scale mismatch");
                log_error = std::max(log_error, error);
            }
            for (std::size_t j = 0; j < actual_raw.size(); ++j) {
                if (actual_raw[j] != expected_raw[j])
                    throw std::runtime_error("checkpoint raw gradient mismatch");
                const double error = std::abs(double(actual_update[j]) - expected_update[j]) /
                                     std::exp(double(expected_log[j % 3]));
                if (!std::isfinite(error) || error > 2e-4)
                    throw std::runtime_error("checkpoint proposal mismatch");
                maximum = std::max(maximum, error);
            }
            return std::pair{maximum, log_error};
        };
        const auto [maximum, log_error] = verify();
        if (benchmark && i + 1 == steps) {
            // Replay the final qualified input with fixed history and resident parameters.
            // No gradient upload or result readback is included in the measured interval.
            using clock = std::chrono::steady_clock;
            constexpr unsigned warmups = 3, samples = 21;
            std::array<double, samples> gpu_ms{}, host_ms{};
            for (unsigned sample = 0; sample < warmups + samples; ++sample) {
                const auto start = clock::now();
                device.begin(true);
                model.record(dg, pg, pu, dp, log, next_pg, next_log, next_pu);
                device.submit();
                const auto end = clock::now();
                const auto elapsed = device.elapsed_ms();
                if (!std::isfinite(elapsed) || elapsed <= 0)
                    throw std::runtime_error("invalid GPU timestamp interval");
                if (sample >= warmups) {
                    gpu_ms[sample - warmups] = elapsed;
                    host_ms[sample - warmups] = std::chrono::duration<double, std::milli>(end - start).count();
                }
            }
            device.begin();
            device.copy(next_pg, rg); device.copy(next_pu, ru); device.copy(next_log, rl);
            device.submit();
            rg.read(std::as_writable_bytes(std::span(actual_raw)));
            ru.read(std::as_writable_bytes(std::span(actual_update)));
            rl.read(std::as_writable_bytes(std::span(actual_log)));
            verify();
            std::sort(gpu_ms.begin(), gpu_ms.end());
            std::sort(host_ms.begin(), host_ms.end());
            const auto report = [](const char* label, const auto& values) {
                std::cout << label << " ms: min " << values.front()
                          << ", median " << values[values.size() / 2]
                          << ", max " << values.back() << '\n';
            };
            std::cout << "Resident optimizer replay: " << rows << " rows, width " << width
                      << ", " << warmups << " warmups, " << samples << " samples\n";
            report("GPU queue interval", gpu_ms);
            report("Host record + submit + wait", host_ms);
        }
        std::swap(pg, next_pg); std::swap(pu, next_pu); std::swap(log, next_log);
        std::cout << "Checkpoint optimizer step " << i + 1
                  << ": passed, maximum scale-normalized proposal error " << maximum
                  << ", maximum log scale error " << log_error << '\n';
    }
}
}
