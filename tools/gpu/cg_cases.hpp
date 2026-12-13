#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/conjugate_gradient.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_cg(Device& device, gpu::cg_pipelines<Pipeline> kernels) {
    using gpu::memory;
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
        constexpr float tolerance_squared = 1e-10f;
        gpu::conjugate_gradient solver(device, kernels, n, static_cast<unsigned>(columns.size()),
                                       tolerance_squared, o, c, a, x);
        device.begin();
        device.copy(ho, o); device.copy(hc, c); device.copy(ha, a);
        device.copy(hb, b); device.copy(hx, x);
        solver.record_initialize(b);
        device.submit();

        // Record bounded batches without reading convergence or coefficients.
        const unsigned budget = test.limited ? 1 : 24;
        for (unsigned first = 0; first < budget; first += 3) {
            device.begin();
            for (unsigned j = first; j < std::min(first + 3, budget); ++j)
                solver.record_iteration();
            device.submit();
        }
        const auto observe = [&] {
            device.begin();
            device.copy(x, rx); device.copy(solver.status_buffer(), rs);
            device.submit();
            rx.read(std::as_writable_bytes(std::span(actual)));
            std::array<iteration_state, 1> data{};
            rs.read(std::as_writable_bytes(std::span(data)));
            return data[0];
        };
        const auto result = observe();
        double true_squared = 0, max_error = 0;
        for (unsigned row = 0; row < n; ++row) {
            double ax = 0;
            for (auto j = offsets[row]; j < offsets[row + 1]; ++j)
                ax += double(coefficients[j]) * actual[columns[j]];
            const double residual = double(rhs[row]) - ax;
            true_squared += residual * residual;
            if (!std::isfinite(actual[row])) throw std::runtime_error("nonfinite CG solution");
            max_error = std::max(max_error, std::abs(double(actual[row]) - expected[row]));
        }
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
            device.begin();
            solver.record_iteration();
            device.submit();
            const auto after = observe();
            if (actual != saved || after.status != result.status || after.iterations != result.iterations ||
                after.residual_squared != result.residual_squared)
                throw std::runtime_error("terminal CG state changed");
        }
        std::cout << "Resident CG: " << n << " rows, status " << static_cast<unsigned>(result.status)
                  << ", iterations " << result.iterations << ", recursive residual squared "
                  << result.residual_squared << ", true residual squared " << true_squared
                  << ", maximum solution error " << max_error << '\n';
    }
}
}
