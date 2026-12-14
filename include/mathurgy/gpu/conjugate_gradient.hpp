#pragma once
#include <mathurgy/core/convergence.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/kernels.hpp>
#include <filesystem>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <bit>
#include <cmath>
#include <optional>
#include <type_traits>

namespace mathurgy::gpu {

template<class Pipeline>
struct cg_pipelines {
    Pipeline combine, dot, reduce, control, update, direction, combine_inplace;
    Pipeline& fill;
};

// Create once per device; share the pipelines across solver instances and
// other numerical operations. Retain the collection until all uses complete.
template<class Device, class Pipeline>
auto make_cg_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    return cg_pipelines{
        device.create_pipeline(kernel::vector_combine_fp32, shaders),
        device.create_pipeline(kernel::dot_fp32, shaders),
        device.create_pipeline(kernel::reduce_fp32, shaders),
        device.create_pipeline(kernel::cg_control, shaders),
        device.create_pipeline(kernel::cg_update, shaders),
        device.create_pipeline(kernel::cg_direction, shaders),
        device.create_pipeline(kernel::vector_update_fp32, shaders), fill};
}

// Optional Jacobi preconditioning. The producer establishes that inverse
// contains finite positive diagonal reciprocals with representable products.
// The multiply and PCG control pipelines are retained by the caller.
template<class Pipeline, class Buffer>
struct diagonal_preconditioner {
    buffer_view<float, Buffer> inverse;
    Pipeline& multiply;
    Pipeline& control;
};

// FP32 conjugate gradient for a square SPD dense or CSR matrix. The matrix,
// preconditioner and solution storage are borrowed; the matrix and inverse
// diagonal remain immutable throughout the recurrence. The solution must not
// alias the matrix or preconditioner. CSR topology is valid at ingestion.
// The pipeline collection and borrowed pipelines must outlive the solver and
// its recorded work.
// The caller provides a squared absolute residual tolerance and records
// initialization before iterations. Terminal states preserve the solution.
// The caller owns the iteration budget (at most UINT32_MAX completed iterations)
// and submission/completion policy. Ordinary FP32 arithmetic requires finite
// normal or zero inputs and no overflow or nonzero subnormal intermediates.
// Positive normal recurrence coefficients are rounded to nearest-even;
// nonnormal or nonpositive recurrence ratios cause breakdown.
template<class Device, class Pipeline, class Matrix>
class conjugate_gradient {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    cg_pipelines<Pipeline>& kernels;
    Pipeline& matvec;
    using vector = buffer_view<float, buffer>;
    using preconditioner_type = diagonal_preconditioner<Pipeline, buffer>;
    static constexpr bool dense = std::is_same_v<Matrix, matrix_view<float, buffer>>;
    static_assert(dense || std::is_same_v<Matrix, csr_view<float, std::uint32_t, buffer>>);
    using range = buffer_range<buffer>;
    std::uint32_t rows;
    float tolerance_squared;
    Matrix matrix;
    vector solution;
    std::optional<preconditioner_type> preconditioner;
    buffer residual, direction, product, scalar, state;
    std::optional<buffer> rho;
    buffer row_args, tile_args, scalar_args;
    sum32<Device> reduction;

    static std::uint32_t extent(Matrix a, vector x, float tolerance,
                                const std::optional<preconditioner_type>& preconditioner) {
        std::size_t n, cols;
        if constexpr (dense) {
            const auto layout = a.layout();
            n = layout.rows; cols = layout.cols;
            validate_matrix_indexing(a);
        } else {
            n = a.rows(); cols = a.cols();
            if (!a.nnz() || a.nnz() > 65535u * 256)
                throw std::invalid_argument("invalid CG CSR extent");
        }
        if (!n || n > 65535 || cols != n || x.size() != n ||
            !std::isfinite(tolerance) || tolerance < 0 ||
            (preconditioner && preconditioner->inverse.size() != n))
            throw std::invalid_argument("invalid CG extent or squared tolerance");
        return static_cast<std::uint32_t>(n);
    }

    void multiply(vector input, buffer* arguments = nullptr) {
        const auto output = view<float>(product, 0, rows);
        if constexpr (dense)
            gemv(device, matvec, kernels.fill, matrix, input, output, matrix_op::none, arguments);
        else
            spmv(device, matvec, kernels.fill, matrix, input, output, arguments);
    }

    // A*p is dead after the solution/residual update; reuse product for z=M^-1*r.
    void apply_preconditioner(buffer* arguments = nullptr, std::span<buffer* const> dot_args = {}) {
        gpu::multiply(device, preconditioner->multiply, preconditioner->inverse,
                      view<float>(residual, 0, rows), view<float>(product, 0, rows), arguments);
        reduction.record_dot(kernels.dot, kernels.reduce, kernels.fill, residual, product, *rho, dot_args);
    }

    void control(std::uint32_t phase) {
        buffer* writes[]{&state, &row_args, &tile_args, &scalar_args};
        const constants params{phase, std::bit_cast<std::uint32_t>(tolerance_squared), rows, scan_tiles(rows)};
        if (preconditioner) {
            buffer* reads[]{&scalar, &*rho};
            device.dispatch(preconditioner->control, {1}, reads, writes, params);
        } else {
            buffer* reads[]{&scalar};
            device.dispatch(kernels.control, {1}, reads, writes, params);
        }
    }

public:
    conjugate_gradient(Device& d, cg_pipelines<Pipeline>& p, Pipeline& matrix_vector,
                       Matrix a, float tolerance, vector x,
                       std::optional<preconditioner_type> diagonal = std::nullopt)
        : device(d), kernels(p), matvec(matrix_vector), rows(extent(a, x, tolerance, diagonal)),
          tolerance_squared(tolerance), matrix(a), solution(x), preconditioner(diagonal),
          residual(d.allocate(std::size_t(rows) * 4, memory::device)),
          direction(d.allocate(residual.size(), memory::device)),
          product(d.allocate(residual.size(), memory::device)),
          scalar(d.allocate(4, memory::device)),
          state(d.allocate(sizeof(iteration_state) + (preconditioner ? sizeof(float) : 0), memory::device)),
          row_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)),
          tile_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)),
          scalar_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)),
          reduction(d, rows) {
        if (preconditioner) rho.emplace(d.allocate(sizeof(float), memory::device));
    }

    void record_init(vector rhs) {
        if (rhs.size() != rows) throw std::invalid_argument("invalid CG right-hand side");
        multiply(solution);
        axpby(device, kernels.combine, 1.0f, rhs,
              -1.0f, view<float>(product, 0, rows), view<float>(residual, 0, rows));
        if (preconditioner) {
            apply_preconditioner();
            device.copy(product, direction);
        } else device.copy(residual, direction);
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
        if (preconditioner) apply_preconditioner(&tile_args, dot_args);
        control(2);
        buffer* direction_reads[]{preconditioner ? &product : &residual, &state};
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

    // Copy the public state prefix after any recorded batch. The optional
    // preconditioned recurrence product is private. The caller must not write it.
    auto status_view() { return view<iteration_state>(state, 0, 1); }
};

// Device and pipeline determine the solver type; buffer arguments need not
// deduce the dependent allocation type.
template<class Device, class Pipeline, class Matrix, class Buffer>
conjugate_gradient(Device&, cg_pipelines<Pipeline>&, Pipeline&, Matrix, float, buffer_view<float, Buffer>)
    -> conjugate_gradient<Device, Pipeline, Matrix>;

template<class Device, class Pipeline, class Matrix, class Buffer>
conjugate_gradient(Device&, cg_pipelines<Pipeline>&, Pipeline&, Matrix, float, buffer_view<float, Buffer>,
                   diagonal_preconditioner<Pipeline, Buffer>)
    -> conjugate_gradient<Device, Pipeline, Matrix>;
}
