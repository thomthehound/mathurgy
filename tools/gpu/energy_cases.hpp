#pragma once
#include <mathurgy/gpu/energy.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/index.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/sort.hpp>
#include "fp32_reduction_cases.hpp"

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_springs(Device& device, Pipeline& iota, Pipeline& network, Pipeline& rank,
                     Pipeline& scan, Pipeline& add, Pipeline& scatter, Pipeline& offset_kernel,
                     Pipeline& energy_kernel, Pipeline& gradient_kernel, Pipeline& reduce, Pipeline& fill) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    struct shape { unsigned vertices, edges; };
    for (const auto [n, m] : {shape{3, 1}, shape{17, 127}, shape{257, 4097}, shape{1025, 65537}}) {
        std::vector<std::uint32_t> endpoints(2 * m);
        std::vector<float> parameters(2 * m), positions(3 * n);
        for (unsigned e = 0; e < m; ++e) {
            endpoints[2 * e] = e == 0 || e % 3 == 0 ? 0 : (e * 73u) % (n - 1);
            endpoints[2 * e + 1] = e == 0 ? 1 : (e * 17u + e / 13u + 1) % (n - 1);
            parameters[2 * e] = e % 19 == 18 ? 0.0f : float(1 + e % 7) / 4.0f;
            parameters[2 * e + 1] = float(1 + e % 11) / 8.0f;
        }
        if (m > 2) {
            endpoints[2] = 0; endpoints[3] = 1;
            endpoints[4] = 0; endpoints[5] = 0;
            parameters[3] = 0;
        }
        gpu::validate_springs(n, endpoints, parameters);
        auto he = stage(endpoints), hp = stage(parameters);
        auto edges = device.allocate(he.size(), memory::device);
        auto params = device.allocate(hp.size(), memory::device);
        auto incidence = device.allocate(he.size(), memory::device);
        auto offsets = device.allocate((std::size_t(n) + 1) * 4, memory::device);
        // Incidence is immutable across evaluation submissions.
        {
            auto keys = device.allocate(he.size(), memory::device);
            gpu::radix_sort_uint radix(device, 2 * m);
            device.begin();
            device.copy(he, edges); device.copy(hp, params);
            device.copy(he, keys);
            gpu::iota_uint(device, iota, 2 * m, incidence);
            if (2 * m <= 256) gpu::sort_network_uint(device, network, 2 * m, keys, incidence);
            else radix.record(rank, scan, add, scatter, keys, incidence);
            gpu::csr_offsets(device, offset_kernel, n, 2 * m, keys, offsets);
            device.submit();
        }
        auto x = device.allocate(gpu::matrix_bytes(n, 3), memory::device);
        auto e = device.allocate(gpu::matrix_bytes(m, 1), memory::device);
        auto g = device.allocate(gpu::matrix_bytes(m, 3), memory::device);
        auto result = device.allocate(x.size(), memory::device);
        auto total = device.allocate(4, memory::device);
        auto re = device.allocate(e.size(), memory::readback);
        auto rg = device.allocate(g.size(), memory::readback);
        auto rr = device.allocate(result.size(), memory::readback);
        auto rt = device.allocate(4, memory::readback);
        gpu::sum32 energy_sum(device, m);
        const auto poison = std::numeric_limits<float>::quiet_NaN();
        auto se = stage(std::vector<float>(m, poison));
        auto sg = stage(std::vector<float>(3 * m, poison));
        auto sr = stage(std::vector<float>(3 * n, poison));
        const std::array<float, 1> total_seed{poison};
        auto st = stage(total_seed);
        for (unsigned pose = 0; pose < 3; ++pose) {
            for (unsigned v = 0; v < n; ++v) {
                positions[3 * v] = float(v) / 64.0f;
                positions[3 * v + 1] = float(int(v % 11) - 5) / 7.0f;
                positions[3 * v + 2] = float(int(v % 13) - 6) / 9.0f;
                if (pose == 1) positions[3 * v + 2] *= 1.3f;
            }
            if (pose == 2) std::copy_n(positions.begin(), 3, positions.begin() + 3);
            auto hx = stage(positions);
            device.begin();
            device.copy(hx, x); device.copy(se, e); device.copy(sg, g);
            device.copy(sr, result); device.copy(st, total);
            gpu::spring_energy(device, energy_kernel, n, m, x, edges, params, e, g);
            energy_sum.record(reduce, fill, e, total);
            gpu::edge_gradient_sum(device, gradient_kernel, n, m, offsets, incidence, g, result);
            device.copy(e, re); device.copy(g, rg); device.copy(result, rr); device.copy(total, rt);
            device.submit();

            std::vector<float> actual_e(m), actual_g(3 * m), actual(3 * n);
            std::array<float, 1> actual_total{};
            re.read(std::as_writable_bytes(std::span(actual_e)));
            rg.read(std::as_writable_bytes(std::span(actual_g)));
            rr.read(std::as_writable_bytes(std::span(actual)));
            rt.read(std::as_writable_bytes(std::span(actual_total)));
            std::vector<double> expected(3 * n), magnitude(3 * n), local_error(3 * n);
            std::vector<unsigned> degree(n);
            double expected_total = 0, energy_error = 0, max_gradient_error = 0;
            const auto check = [](double actual, double expected, double bound) {
                if (!std::isfinite(actual) || std::abs(actual - expected) > bound)
                    throw std::runtime_error("spring numerical contract violated");
            };
            for (unsigned j = 0; j < m; ++j) {
                const unsigned a = endpoints[2 * j], b = endpoints[2 * j + 1];
                const double k = parameters[2 * j], rest = parameters[2 * j + 1];
                std::array<double, 3> d{};
                for (unsigned c = 0; c < 3; ++c)
                    d[c] = double(positions[3 * a + c]) - positions[3 * b + c];
                const double l = std::sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
                const double extension = l - rest;
                const double reference_energy = 0.5 * k * extension * extension;
                check(actual_e[j], reference_energy, 2e-6 * k * (l + rest) * (l + rest));
                expected_total += reference_energy;
                energy_error += std::abs(double(actual_e[j]) - reference_energy);
                ++degree[a]; ++degree[b];
                for (unsigned c = 0; c < 3; ++c) {
                    const double v = l == 0 ? 0 : k * extension * d[c] / l;
                    check(actual_g[3 * j + c], v, l == 0 ? 0 : 2e-6 * k * (l + rest));
                    expected[3 * a + c] += v;
                    expected[3 * b + c] -= v;
                    for (auto vertex : {a, b}) {
                        magnitude[3 * vertex + c] += std::abs(double(actual_g[3 * j + c]));
                        local_error[3 * vertex + c] += std::abs(double(actual_g[3 * j + c]) - v);
                    }
                }
            }
            if (m == 1 && pose != 2) {
                const auto evaluate = [&](unsigned coordinate, double shift) {
                    double squared = 0;
                    for (unsigned c = 0; c < 3; ++c) {
                        const double d = double(positions[c]) - positions[3 + c] +
                            (coordinate == c ? shift : 0.0);
                        squared += d * d;
                    }
                    const double extension = std::sqrt(squared) - parameters[1];
                    return 0.5 * parameters[0] * extension * extension;
                };
                constexpr double h = 1e-5;
                for (unsigned c = 0; c < 3; ++c)
                    check(actual[c], (evaluate(c, h) - evaluate(c, -h)) / (2 * h), 2e-6);
            }
            unsigned levels = 1;
            for (auto tiles = (m + 255) / 256; tiles > 1; tiles = (tiles + 255) / 256) ++levels;
            const double stored_energy = [&] { double s = 0; for (auto v : actual_e) s += v; return s; }();
            check(actual_total[0], expected_total,
                  energy_error + fp32_reduction_bound(9 * levels, m, stored_energy));
            for (unsigned i = 0; i < actual.size(); ++i) {
                const unsigned terms = degree[i / 3];
                check(actual[i], expected[i], local_error[i] +
                      fp32_reduction_bound((terms + 127) / 128 + 7, terms, magnitude[i]));
                max_gradient_error = std::max(max_gradient_error, std::abs(double(actual[i]) - expected[i]));
            }
            std::cout << "Resident spring energy + gradient: " << n << " vertices, " << m
                      << " edges, pose " << pose << ", energy error "
                      << std::abs(double(actual_total[0]) - expected_total)
                      << ", maximum gradient error " << max_gradient_error << '\n';
        }
    }
}
}
