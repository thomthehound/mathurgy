#pragma once
#include <mathurgy/core/convergence.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

template<class Pipeline>
struct cg_pipelines {
    Pipeline &spmv, &combine, &dot, &reduce, &control, &update, &direction;
};

// Unpreconditioned FP32 conjugate gradient for a square SPD matrix.
// CSR topology is valid at ingestion; matrix and solution storage remain
// borrowed and unchanged by other operations during the recurrence.
// The caller provides a squared absolute residual tolerance and records
// initialization before iterations. Terminal states preserve the solution.
// The caller owns the iteration budget (at most UINT32_MAX completed iterations)
// and submission/completion policy. Ordinary FP32 arithmetic requires finite
// normal or zero inputs and no overflow or nonzero subnormal intermediates.
template<class Device, class Pipeline>
class conjugate_gradient {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    cg_pipelines<Pipeline> kernels;
    std::uint32_t rows, entries;
    float tolerance_squared;
    buffer &offsets, &columns, &values, &solution;
    buffer residual, direction, product, scalar, state;
    sum32<Device> reduction;

    static std::uint32_t extent(std::uint32_t n, float tolerance) {
        if (!n || n > 65535 || !std::isfinite(tolerance) || tolerance < 0)
            throw std::invalid_argument("invalid CG extent or squared tolerance");
        return n;
    }

    void multiply(buffer& input, buffer& output) {
        csr_spmv(device, kernels.spmv, rows, rows, entries, offsets, columns, values, input, output);
    }

    void control(std::uint32_t phase) {
        buffer* reads[]{&scalar};
        buffer* writes[]{&state};
        device.dispatch(kernels.control, {1}, reads, writes,
                        {phase, std::bit_cast<std::uint32_t>(tolerance_squared), 0, 0});
    }

public:
    conjugate_gradient(Device& d, cg_pipelines<Pipeline> p, std::uint32_t n,
                       std::uint32_t nnz, float tolerance, buffer& row_offsets,
                       buffer& column_indices, buffer& coefficients, buffer& x)
        : device(d), kernels(p), rows(extent(n, tolerance)), entries(nnz),
          tolerance_squared(tolerance), offsets(row_offsets), columns(column_indices),
          values(coefficients), solution(x),
          residual(d.allocate(std::size_t(rows) * 4, memory::device)),
          direction(d.allocate(residual.size(), memory::device)),
          product(d.allocate(residual.size(), memory::device)),
          scalar(d.allocate(4, memory::device)),
          state(d.allocate(sizeof(iteration_state), memory::device)), reduction(d, rows) {}

    void record_initialize(buffer& rhs) {
        if (rhs.size() != residual.size()) throw std::invalid_argument("invalid CG right-hand side");
        multiply(solution, product);
        axpby(device, kernels.combine, 1.0f, view<float>(rhs, 0, rows),
              -1.0f, view<float>(product, 0, rows), view<float>(residual, 0, rows));
        device.copy(residual, direction);
        reduction.record_dot(kernels.dot, kernels.reduce, residual, residual, scalar);
        control(0);
    }

    void record_iteration() {
        multiply(direction, product);
        reduction.record_dot(kernels.dot, kernels.reduce, direction, product, scalar);
        control(1);
        const auto tiles = scan_tiles(rows);
        buffer* reads[]{&direction, &product, &state};
        buffer* writes[]{&solution, &residual};
        device.dispatch(kernels.update, {tiles}, reads, writes, {rows, 0, 0, 0});
        reduction.record_dot(kernels.dot, kernels.reduce, residual, residual, scalar);
        control(2);
        buffer* direction_reads[]{&residual, &state};
        buffer* direction_writes[]{&direction};
        device.dispatch(kernels.direction, {tiles}, direction_reads, direction_writes, {rows, 0, 0, 0});
    }

    // Copy to readback after any recorded batch. The caller must not write it.
    buffer& status_buffer() noexcept { return state; }
};
}
