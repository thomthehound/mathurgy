#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/conjugate_gradient.hpp>
#include <limits>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_cg(Device& device, gpu::cg_pipelines<Pipeline>& kernels) {
    using gpu::memory;
    // Qualify the control shader's dispatch packets across terminal transitions.
    {
        auto scalar = device.allocate(4, memory::device);
        auto state = device.allocate(sizeof(iteration_state), memory::device);
        auto rows = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
        auto tiles = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
        auto tail = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
        struct phase_case { unsigned phase; float value; bool running; };
        constexpr phase_case cases[]{
            {0, 4.f, true}, {1, 0.f, false}, {1, 2.f, false},
            {0, 4.f, true}, {1, 2.f, true}, {2, 0.f, false}, {0, 0.f, false}};
        std::vector<decltype(scalar)> uploads, snapshots;
        for (const auto& c : cases) {
            auto upload = device.allocate(4, memory::upload);
            upload.write(std::as_bytes(std::span(&c.value, 1)));
            uploads.push_back(std::move(upload));
            for (unsigned i = 0; i < 3; ++i)
                snapshots.push_back(device.allocate(sizeof(gpu::groups), memory::readback));
        }
        device.begin();
        decltype(scalar)* reads[]{&scalar};
        decltype(scalar)* writes[]{&state, &rows, &tiles, &tail};
        for (unsigned i = 0; i < std::size(cases); ++i) {
            device.copy(uploads[i], scalar);
            device.dispatch(kernels.control, {1}, reads, writes, {cases[i].phase, 0, 1025, 5});
            device.copy(rows, snapshots[3*i]);
            device.copy(tiles, snapshots[3*i+1]);
            device.copy(tail, snapshots[3*i+2]);
        }
        device.submit();
        for (unsigned i = 0; i < std::size(cases); ++i) {
            const std::array<std::uint32_t, 3> full{1025, 5, 1};
            for (unsigned j = 0; j < full.size(); ++j) {
                std::array<std::uint32_t, 3> packet{};
                snapshots[3*i+j].read(std::as_writable_bytes(std::span(packet)));
                if (packet != std::array<std::uint32_t, 3>{cases[i].running ? full[j] : 0, 1, 1})
                    throw std::runtime_error("CG dispatch packet mismatch");
            }
        }
        std::cout << "CG dispatch packets: full/zero grids and reinitialization passed\n";
    }
    struct fixture { unsigned n; float diagonal; bool exact_initial, limited; };
    for (const auto test : {fixture{1,4,false,false}, fixture{17,4,false,false},
             fixture{257,4,false,false}, fixture{1025,4,false,false},
             fixture{17,4,true,false}, fixture{1,-1,false,false},
             fixture{1,0,false,false}, fixture{17,4,false,true}}) {
        const auto n = test.n;
        std::vector<std::uint32_t> offsets{0}, columns;
        std::vector<float> coefficients, expected(n), rhs(n), initial(n), actual(n);
        for (unsigned i = 0; i < n; ++i) {
            if (i) { columns.push_back(i - 1); coefficients.push_back(-1); }
            columns.push_back(i); coefficients.push_back(test.diagonal);
            if (i + 1 < n) { columns.push_back(i + 1); coefficients.push_back(-1); }
            offsets.push_back(static_cast<unsigned>(columns.size()));
            expected[i] = float(int(i % 17) - 8) / 8.f;
            initial[i] = test.exact_initial ? expected[i] : float(int(i % 5) - 2) / 16.f;
        }
        for (unsigned row = 0; row < n; ++row)
            for (auto j = offsets[row]; j < offsets[row + 1]; ++j)
                rhs[row] += coefficients[j] * expected[columns[j]];
        if (test.diagonal == 0) rhs[0] = 1; // Inconsistent singular system.
        gpu::validate_csr(n, n, offsets, columns);
        const auto stage = [&](const auto& data) {
            const auto bytes = std::as_bytes(std::span(data));
            auto storage = device.allocate(bytes.size(), memory::upload);
            storage.write(bytes);
            return storage;
        };
        auto ho = stage(offsets), hc = stage(columns), ha = stage(coefficients),
             hb = stage(rhs), hx = stage(initial);
        auto o = device.allocate(ho.size(), memory::device);
        auto c = device.allocate(hc.size(), memory::device);
        auto a = device.allocate(ha.size(), memory::device);
        auto b = device.allocate(hb.size(), memory::device);
        auto x = device.allocate(hx.size(), memory::device);
        auto rx = device.allocate(x.size(), memory::readback);
        auto rs = device.allocate(sizeof(iteration_state), memory::readback);
        auto norm = device.allocate(4, memory::device);
        auto rn = device.allocate(4, memory::readback);
        constexpr float tolerance_squared = 1e-10f;
        const gpu::csr_view matrix(n, gpu::view<std::uint32_t>(o, 0, offsets.size()),
            gpu::view<std::uint32_t>(c, 0, columns.size()), gpu::view<float>(a, 0, coefficients.size()));
        const auto rhs_view = gpu::view<float>(b, 0, n);
        const auto norm_view = gpu::view<float>(norm, 0, 1);
        gpu::conjugate_gradient solver(device, kernels, matrix, tolerance_squared, gpu::view<float>(x, 0, n));
        device.begin();
        device.copy(ho, o); device.copy(hc, c); device.copy(ha, a);
        device.copy(hb, b); device.copy(hx, x);
        solver.record_init(rhs_view);
        device.submit();

        // Record bounded batches without reading convergence or coefficients.
        const unsigned budget = test.limited ? 1 : 24;
        for (unsigned first = 0; first < budget; first += 3) {
            device.begin();
            for (unsigned j = first; j < std::min(first + 3, budget); ++j)
                solver.record_step();
            if (first == 0 && budget > 3)
                solver.record_residual_sq(rhs_view, norm_view);
            device.submit();
        }
        float recomputed_squared = 0;
        const auto observe = [&] {
            device.begin();
            solver.record_residual_sq(rhs_view, norm_view);
            device.copy(norm, rn);
            device.copy(x, rx); device.copy(solver.status_buffer(), rs);
            device.submit();
            rx.read(std::as_writable_bytes(std::span(actual)));
            rn.read(std::as_writable_bytes(std::span(&recomputed_squared, 1)));
            std::array<iteration_state, 1> data{};
            rs.read(std::as_writable_bytes(std::span(data)));
            return data[0];
        };
        const auto result = observe();
        double true_squared = 0, max_error = 0, residual_error_squared = 0;
        constexpr double epsilon = std::numeric_limits<float>::epsilon();
        for (unsigned row = 0; row < n; ++row) {
            double ax = 0, magnitude = std::abs(double(rhs[row]));
            for (auto j = offsets[row]; j < offsets[row + 1]; ++j) {
                const double term = double(coefficients[j]) * actual[columns[j]];
                ax += term;
                magnitude += std::abs(term);
            }
            const double row_error = 8 * epsilon * magnitude;
            residual_error_squared += row_error * row_error;
            const double residual = double(rhs[row]) - ax;
            true_squared += residual * residual;
            if (!std::isfinite(actual[row])) throw std::runtime_error("nonfinite CG solution");
            max_error = std::max(max_error, std::abs(double(actual[row]) - expected[row]));
        }
        // Account for FP32 row products, cancellation and the norm reduction.
        const double norm_error = std::sqrt(residual_error_squared) +
                                  16 * epsilon * std::sqrt(true_squared);
        if (!std::isfinite(recomputed_squared) || recomputed_squared < 0 ||
            std::abs(std::sqrt(double(recomputed_squared)) - std::sqrt(true_squared)) > norm_error ||
            (test.exact_initial && recomputed_squared != 0))
            throw std::runtime_error("CG recomputed residual mismatch");
        if (test.diagonal <= 0) {
            if (result.status != iteration_status::breakdown || result.iterations != 0 || actual != initial)
                throw std::runtime_error("CG curvature breakdown not preserved");
        } else if (test.limited) {
            if (result.status != iteration_status::running || result.iterations != 1 ||
                !(max_error > 1e-5))
                throw std::runtime_error("CG iteration budget not preserved");
        } else {
            if (result.status != iteration_status::residual_converged ||
                !(result.residual_squared >= 0 && result.residual_squared <= tolerance_squared) ||
                !(true_squared <= 4e-10) || max_error > 1e-5 ||
                (test.exact_initial ? result.iterations != 0 || actual != initial :
                 result.iterations == 0 || result.iterations > budget))
                throw std::runtime_error("CG convergence or true residual mismatch");
        }
        if (!test.limited) {
            const auto saved = actual;
            const float saved_norm = recomputed_squared;
            device.begin();
            solver.record_step();
            device.submit();
            const auto after = observe();
            if (actual != saved || after.status != result.status || after.iterations != result.iterations ||
                after.residual_squared != result.residual_squared || recomputed_squared != saved_norm)
                throw std::runtime_error("terminal CG state changed");
        }
        std::cout << "Resident CG: " << n << " rows, status " << static_cast<unsigned>(result.status)
                  << ", iterations " << result.iterations << ", recursive residual squared "
                  << result.residual_squared << ", true residual squared " << true_squared
                  << ", recomputed FP32 residual squared " << recomputed_squared
                  << ", maximum solution error " << max_error << '\n';
    }
}
}
