#pragma once
#include <mathurgy/core/convergence.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/kernels.hpp>
#include <filesystem>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

template<class Pipeline>
struct cg_pipelines {
    Pipeline spmv, combine, dot, reduce, control, update, direction, combine_inplace;
    Pipeline& fill;
};

// Create once per device; share the pipelines across solver instances and
// other numerical operations. Retain the collection until all uses complete.
template<class Device, class Pipeline>
auto make_cg_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    return cg_pipelines{
        device.create_pipeline(kernel::csr_spmv, shaders),
        device.create_pipeline(kernel::vector_combine_fp32, shaders),
        device.create_pipeline(kernel::dot_fp32, shaders),
        device.create_pipeline(kernel::reduce_fp32, shaders),
        device.create_pipeline(kernel::cg_control, shaders),
        device.create_pipeline(kernel::cg_update, shaders),
        device.create_pipeline(kernel::cg_direction, shaders),
        device.create_pipeline(kernel::vector_update_fp32, shaders), fill};
}

// Unpreconditioned FP32 conjugate gradient for a square SPD matrix.
// CSR topology is valid at ingestion; matrix and solution storage remain
// borrowed and unchanged by other operations during the recurrence.
// The pipeline collection must outlive the solver and its recorded work.
// The caller provides a squared absolute residual tolerance and records
// initialization before iterations. Terminal states preserve the solution.
// The caller owns the iteration budget (at most UINT32_MAX completed iterations)
// and submission/completion policy. Ordinary FP32 arithmetic requires finite
// normal or zero inputs and no overflow or nonzero subnormal intermediates.
template<class Device, class Pipeline>
class conjugate_gradient {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    cg_pipelines<Pipeline>& kernels;
    using vector = buffer_view<float, buffer>;
    using matrix_type = csr_view<float, std::uint32_t, buffer>;
    using range = buffer_range<buffer>;
    std::uint32_t rows;
    float tolerance_squared;
    matrix_type matrix;
    vector solution;
    buffer residual, direction, product, scalar, state;
    buffer row_args, tile_args, scalar_args;
    sum32<Device> reduction;

    static std::uint32_t extent(matrix_type a, vector x, float tolerance) {
        if (!a.rows() || a.rows() > 65535 || a.cols() != a.rows() || x.size() != a.rows() ||
            !a.nnz() || a.nnz() > 65535u * 256 || !std::isfinite(tolerance) || tolerance < 0)
            throw std::invalid_argument("invalid CG extent or squared tolerance");
        return static_cast<std::uint32_t>(a.rows());
    }

    void multiply(vector input, buffer* arguments = nullptr) {
        spmv(device, kernels.spmv, kernels.fill, matrix, input, view<float>(product, 0, rows), arguments);
    }

    void control(std::uint32_t phase) {
        buffer* reads[]{&scalar};
        buffer* writes[]{&state, &row_args, &tile_args, &scalar_args};
        device.dispatch(kernels.control, {1}, reads, writes,
                        {phase, std::bit_cast<std::uint32_t>(tolerance_squared), rows, scan_tiles(rows)});
    }

public:
    conjugate_gradient(Device& d, cg_pipelines<Pipeline>& p, matrix_type a,
                       float tolerance, vector x)
        : device(d), kernels(p), rows(extent(a, x, tolerance)),
          tolerance_squared(tolerance), matrix(a), solution(x),
          residual(d.allocate(std::size_t(rows) * 4, memory::device)),
          direction(d.allocate(residual.size(), memory::device)),
          product(d.allocate(residual.size(), memory::device)),
          scalar(d.allocate(4, memory::device)),
          state(d.allocate(sizeof(iteration_state), memory::device)),
          row_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)),
          tile_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)),
          scalar_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)),
          reduction(d, rows) {}

    void record_init(vector rhs) {
        if (rhs.size() != rows) throw std::invalid_argument("invalid CG right-hand side");
        multiply(solution);
        axpby(device, kernels.combine, 1.0f, rhs,
              -1.0f, view<float>(product, 0, rows), view<float>(residual, 0, rows));
        device.copy(residual, direction);
        reduction.record_dot(kernels.dot, kernels.reduce, kernels.fill, residual, residual, scalar);
        control(0);
    }

    void record_step() {
        multiply(view<float>(direction, 0, rows), &row_args);
        // At most 256 first-level tiles, followed by one final reduction group.
        buffer* packets[]{&tile_args, &scalar_args};
        const std::span<buffer* const> dot_args(packets, scan_tiles(rows) > 1 ? 2 : 1);
        reduction.record_dot(kernels.dot, kernels.reduce, kernels.fill, direction, product, scalar, dot_args);
        control(1);
        const range reads[]{range(direction), range(product), range(state)},
                    writes[]{solution.bytes(), range(residual)};
        device.dispatch_indirect(kernels.update, tile_args, reads, writes, {rows, 0, 0, 0});
        reduction.record_dot(kernels.dot, kernels.reduce, kernels.fill, residual, residual, scalar, dot_args);
        control(2);
        buffer* direction_reads[]{&residual, &state};
        buffer* direction_writes[]{&direction};
        device.dispatch_indirect(kernels.direction, tile_args, direction_reads, direction_writes, {rows, 0, 0, 0});
    }

    // Independently recompute ||b - A*x||^2 in ordinary FP32, without changing
    // the recurrence or its status. Product and reduction scratch are reused.
    // The caller supplies the same RHS and an independent scalar destination.
    void record_residual_sq(vector rhs, vector total) {
        if (rhs.size() != rows || total.size() != 1)
            throw std::invalid_argument("invalid CG residual buffers");
        multiply(solution);
        const auto difference = view<float>(product, 0, rows);
        axpby_inplace(device, kernels.combine_inplace, 1.0f, rhs, -1.0f, difference);
        reduction.record_dot(kernels.dot, kernels.reduce, kernels.fill, difference, difference, total);
    }

    // Copy to readback after any recorded batch. The caller must not write it.
    buffer& status_buffer() noexcept { return state; }
};

// Device and pipeline determine the solver type; buffer arguments need not
// deduce the dependent allocation type.
template<class Device, class Pipeline, class Buffer>
conjugate_gradient(Device&, cg_pipelines<Pipeline>&, csr_view<float, std::uint32_t, Buffer>,
                   float, buffer_view<float, Buffer>)
    -> conjugate_gradient<Device, Pipeline>;
}
