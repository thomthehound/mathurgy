#pragma once
#include <mathurgy/core/convergence.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/kernels.hpp>
#include <filesystem>
#include <mathurgy/gpu/reduction.hpp>
#include <bit>
#include <cmath>
#include <optional>
#include <type_traits>
#include <array>

namespace mathurgy::gpu {

template<class Pipeline>
struct cg_pipelines {
    Pipeline init, dot, reduce, control, update, direction, squared_distance;
    Pipeline csr_init, csr_pcg_init, csr_residual_sq;
    Pipeline& fill;
};

// Create once per device; share the pipelines across solver instances and
// other numerical operations. Retain the collection until all uses complete.
template<class Device, class Pipeline>
auto make_cg_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    return cg_pipelines{
        device.create_pipeline(kernel::cg_init, shaders),
        device.create_pipeline(kernel::dot_fp32, shaders),
        device.create_pipeline(kernel::reduce_fp32, shaders),
        device.create_pipeline(kernel::cg_control, shaders),
        device.create_pipeline(kernel::cg_update, shaders),
        device.create_pipeline(kernel::cg_direction, shaders),
        device.create_pipeline(kernel::squared_distance_fp32, shaders),
        device.create_pipeline(kernel::csr_cg_init, shaders),
        device.create_pipeline(kernel::csr_pcg_init, shaders),
        device.create_pipeline(kernel::csr_residual_sq, shaders), fill};
}

// Optional Jacobi preconditioning. The producer establishes that inverse
// contains finite positive diagonal reciprocals with representable products.
// The PCG initialization, control and update pipelines are retained by the caller.
template<class Pipeline, class Buffer>
struct diagonal_preconditioner {
    buffer_view<float, Buffer> inverse;
    Pipeline& init;
    Pipeline& control;
    Pipeline& update;
};

template<class Pipeline>
struct cg_residual_completion {
    Pipeline& residual;
    Pipeline& direction;
};

template<class Pipeline>
struct cg_completion_pipelines {
    Pipeline& curvature;
    std::optional<cg_residual_completion<Pipeline>> update;
};

// FP32 conjugate gradient for a square SPD linear operator, including dense
// and CSR matrices. A positive-semidefinite operator requires the caller to
// restrict the recurrence to its positive-definite subspace. The operator,
// preconditioner and solution storage are borrowed; the matrix and inverse
// diagonal remain immutable throughout the recurrence. The solution must not
// alias the matrix or preconditioner. CSR topology is valid at ingestion.
// The scalar CSR schedule uses csr_cg_scalar; other CSR schedules use
// csr_spmv, and dense matrices use gemv_fp32. A matrix-free operator supplies
// rows(), cols(), dispatch_groups() and record(device,pipeline,input,output,args).
// Its direct and indirect grids must agree; zero indirect X groups do no work.
// Explicit completion pipelines select scalar CSR curvature fusion or
// full iteration fusion. They must match the preconditioning mode and
// the device's memory publication contract.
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
    const cg_completion_pipelines<Pipeline>* completion;
    using vector = buffer_view<float, buffer>;
    using preconditioner_type = diagonal_preconditioner<Pipeline, buffer>;
    static constexpr bool dense = std::is_same_v<Matrix, matrix_view<float, buffer>>;
    static constexpr bool csr = std::is_same_v<Matrix, csr_view<float, std::uint32_t, buffer>>;
    using range = buffer_range<buffer>;
    std::uint32_t rows, tiles;
    csr_row_lanes row_lanes;
    std::uint32_t matvec_groups;
    float tolerance_squared;
    Matrix matrix;
    vector solution;
    std::optional<preconditioner_type> preconditioner;
    enum scratch_slot { residual_slot, direction_slot, product_slot, partials_slot, state_slot };
    std::vector<buffer> scratch;
    buffer row_args, tile_args;
    std::optional<buffer> arrivals;

    static std::vector<buffer> allocate_scratch(Device& device, std::uint32_t n,
                                                std::uint32_t tiles, bool preconditioned) {
        const auto vector_bytes = std::size_t(n)*sizeof(float);
        // Norm/curvature and optional rho occupy consecutive planes.
        const auto partial_bytes = std::size_t(tiles)*sizeof(float)*(preconditioned ? 2 : 1);
        const std::array sizes{vector_bytes, vector_bytes, vector_bytes, partial_bytes,
            sizeof(iteration_state) + (preconditioned ? sizeof(float) : 0)};
        return device.allocate_group(sizes);
    }

    static std::uint32_t extent(Matrix a, vector x, float tolerance,
                                const std::optional<preconditioner_type>& preconditioner) {
        std::size_t n, cols;
        if constexpr (dense) {
            const auto layout = a.layout();
            n = layout.rows; cols = layout.cols;
            validate_matrix_indexing(a);
        } else {
            n = a.rows(); cols = a.cols();
            if constexpr (csr)
                if (!a.nnz() || a.nnz() > 65535u * 256)
                    throw std::invalid_argument("invalid CG CSR extent");
        }
        // Dense and CSR retain their existing matrix execution domains.
        constexpr auto max_rows=(dense || csr)?65535u:65535u*256;
        if (!n || n > max_rows || cols != n || x.size() != n ||
            !std::isfinite(tolerance) || tolerance < 0 ||
            (preconditioner && preconditioner->inverse.size() != n))
            throw std::invalid_argument("invalid CG extent or squared tolerance");
        return static_cast<std::uint32_t>(n);
    }

    static std::uint32_t matrix_groups(const Matrix& a, std::uint32_t n, csr_row_lanes schedule, bool fused) {
        if (fused && (!csr || schedule != csr_row_lanes::scalar))
            throw std::invalid_argument("fused curvature requires scalar CSR");
        if constexpr (csr) {
            return schedule == csr_row_lanes::scalar ? scan_tiles(n) : spmv_groups(n, schedule);
        } else {
            if (schedule != csr_row_lanes::workgroup)
                throw std::invalid_argument("CSR row schedule requires a CSR matrix");
            if constexpr (dense) return n;
            else {
                const auto count=a.dispatch_groups();
                if (!count || count>65535)
                    throw std::invalid_argument("invalid CG operator dispatch extent");
                return count;
            }
        }
    }

    bool scalar_csr() const {
        return csr && row_lanes == csr_row_lanes::scalar;
    }

    void multiply(vector input, buffer* arguments = nullptr) {
        const auto output = view<float>(scratch[product_slot], 0, rows);
        if constexpr (dense)
            gemv(device, matvec, kernels.fill, matrix, input, output, matrix_op::none, arguments);
        else if constexpr (csr)
            spmv(device, matvec, kernels.fill, matrix, input, output, arguments, row_lanes);
        else
            matrix.record(device,matvec,input,output,arguments);
    }

    void record_curvature() {
        if constexpr (csr) {
            const range reads[]{matrix.offsets().bytes(), matrix.indices().bytes(), matrix.values().bytes(),
                                range(scratch[direction_slot])},
                        writes[]{range(scratch[product_slot]), range(scratch[partials_slot]),
                                 range(scratch[state_slot]), range(tile_args), range(*arrivals)};
            device.dispatch_indirect(completion->curvature, row_args, reads, writes, {rows,tiles,0,0});
        }
    }

    void record_completed_update() {
        const constants params{rows,tiles,std::bit_cast<std::uint32_t>(tolerance_squared),0};
        if (preconditioner) {
            const range reads[]{range(scratch[direction_slot]),preconditioner->inverse.bytes()},
                        writes[]{solution.bytes(),range(scratch[residual_slot]),range(scratch[product_slot]),
                                 range(scratch[partials_slot]),
                                 range(scratch[state_slot]),range(tile_args),range(*arrivals)};
            device.dispatch_indirect(completion->update->residual,row_args,reads,writes,params);
        } else {
            const range reads[]{range(scratch[direction_slot]),range(scratch[product_slot])},
                        writes[]{solution.bytes(),range(scratch[residual_slot]),range(scratch[partials_slot]),
                                 range(scratch[state_slot]),range(tile_args),range(*arrivals)};
            device.dispatch_indirect(completion->update->residual,row_args,reads,writes,params);
        }
        // A terminal residual pass requests one direction group to retire
        // the numerical grid. It cannot retire the packet that launched it.
        const range reads[]{range(scratch[preconditioner ? product_slot : residual_slot]),range(scratch[state_slot])},
                    writes[]{range(scratch[direction_slot]),range(row_args)};
        device.dispatch_indirect(completion->update->direction,tile_args,reads,writes,{rows,0,0,0});
    }

    void control(std::uint32_t phase) {
        buffer* writes[]{&scratch[state_slot], &row_args, &tile_args};
        const constants params{phase, std::bit_cast<std::uint32_t>(tolerance_squared), matvec_groups, tiles};
        buffer* reads[]{&scratch[partials_slot]};
        device.dispatch(preconditioner ? preconditioner->control : kernels.control, {1}, reads, writes, params);
    }

public:
    conjugate_gradient(Device& d, cg_pipelines<Pipeline>& p, Pipeline& matrix_vector,
                       Matrix a, float tolerance, vector x,
                       csr_row_lanes schedule = csr_row_lanes::workgroup,
                       std::optional<preconditioner_type> diagonal = std::nullopt,
                       const cg_completion_pipelines<Pipeline>* fused_iteration = nullptr)
        : device(d), kernels(p), matvec(matrix_vector), completion(fused_iteration),
          rows(extent(a, x, tolerance, diagonal)), tiles(scan_tiles(rows)),
          row_lanes(schedule), matvec_groups(matrix_groups(a, rows, schedule, completion != nullptr)),
          tolerance_squared(tolerance), matrix(a), solution(x), preconditioner(diagonal),
          scratch(allocate_scratch(d, rows, tiles, preconditioner.has_value())),
          row_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)),
          tile_args(d.allocate(sizeof(groups), memory::device, buffer_usage::indirect)) {
        if (completion) arrivals.emplace(d.allocate(sizeof(std::uint32_t), memory::device));
    }

    void record_init(vector rhs) {
        if (rhs.size() != rows) throw std::invalid_argument("invalid CG right-hand side");
        if (scalar_csr()) {
            if constexpr (csr) {
                if (preconditioner) {
                    const range reads[]{matrix.offsets().bytes(),matrix.indices().bytes(),matrix.values().bytes(),
                                        solution.bytes(),rhs.bytes(),preconditioner->inverse.bytes()},
                                writes[]{range(scratch[direction_slot]),range(scratch[residual_slot]),
                                         range(scratch[partials_slot])};
                    device.dispatch(kernels.csr_pcg_init,{tiles},reads,writes,{rows,0,0,0});
                } else {
                    const range reads[]{matrix.offsets().bytes(),matrix.indices().bytes(),matrix.values().bytes(),
                                        solution.bytes(),rhs.bytes()},
                                writes[]{range(scratch[direction_slot]),range(scratch[residual_slot]),
                                         range(scratch[partials_slot])};
                    device.dispatch(kernels.csr_init,{tiles},reads,writes,{rows,0,0,0});
                }
            }
        } else {
            multiply(solution);
            if (preconditioner) {
                const range reads[]{rhs.bytes(), range(scratch[product_slot]), preconditioner->inverse.bytes()},
                            writes[]{range(scratch[direction_slot]), range(scratch[residual_slot]), range(scratch[partials_slot])};
                device.dispatch(preconditioner->init,{tiles},reads,writes,{rows,0,0,0});
            } else {
                const range reads[]{rhs.bytes(), range(scratch[product_slot])},
                            writes[]{range(scratch[direction_slot]), range(scratch[residual_slot]), range(scratch[partials_slot])};
                device.dispatch(kernels.init,{tiles},reads,writes,{rows,0,0,0});
            }
        }
        control(0);
        if (completion) detail::fill_words(device, kernels.fill, range(*arrivals), 1, 0);
    }

    void record_step() {
        if (completion) record_curvature();
        else {
            if (scalar_csr()) {
                if constexpr (csr) {
                    const range reads[]{matrix.offsets().bytes(),matrix.indices().bytes(),matrix.values().bytes(),
                                        range(scratch[direction_slot])},
                                writes[]{range(scratch[product_slot]),range(scratch[partials_slot])};
                    device.dispatch_indirect(matvec,row_args,reads,writes,{rows,0,1,0});
                }
            } else {
                multiply(view<float>(scratch[direction_slot], 0, rows), &row_args);
                const range reads[]{range(scratch[direction_slot]),range(scratch[product_slot])},
                            writes[]{range(scratch[partials_slot])};
                device.dispatch_indirect(kernels.dot,tile_args,reads,writes,{rows,256,0,0});
            }
            control(1);
        }
        if (completion && completion->update) {
            record_completed_update();
            return;
        }
        if (preconditioner) {
            const range reads[]{range(scratch[direction_slot]),preconditioner->inverse.bytes(),range(scratch[state_slot])},
                        writes[]{solution.bytes(),range(scratch[residual_slot]),range(scratch[product_slot]),range(scratch[partials_slot])};
            device.dispatch_indirect(preconditioner->update,tile_args,reads,writes,{rows,0,0,0});
        } else {
            const range reads[]{range(scratch[direction_slot]),range(scratch[product_slot]),range(scratch[state_slot])},
                        writes[]{solution.bytes(),range(scratch[residual_slot]),range(scratch[partials_slot])};
            device.dispatch_indirect(kernels.update,tile_args,reads,writes,{rows,0,0,0});
        }
        control(2);
        buffer* direction_reads[]{preconditioner ? &scratch[product_slot] : &scratch[residual_slot], &scratch[state_slot]};
        buffer* direction_writes[]{&scratch[direction_slot]};
        device.dispatch_indirect(kernels.direction, tile_args, direction_reads, direction_writes, {rows, 0, 0, 0});
    }

    // Independently recompute ||b - A*x||^2 in ordinary FP32, without changing
    // the recurrence or its status. Scalar CSR reduces the residual directly
    // from each row product; other schedules reuse the product workspace.
    // The caller supplies the same RHS and an independent scalar destination.
    void record_residual_sq(vector rhs, vector total) {
        if (rhs.size() != rows || total.size() != 1)
            throw std::invalid_argument("invalid CG residual buffers");
        const auto norm_partials = view<float>(scratch[partials_slot],0,tiles).bytes();
        const range partial_output[]{tiles == 1 ? total.bytes() : norm_partials};
        if (scalar_csr()) {
            if constexpr (csr) {
                const range reads[]{matrix.offsets().bytes(),matrix.indices().bytes(),matrix.values().bytes(),
                                    solution.bytes(),rhs.bytes()};
                device.dispatch(kernels.csr_residual_sq,{tiles},reads,partial_output,{rows,0,0,0});
            }
        } else {
            multiply(solution);
            const range reads[]{rhs.bytes(), range(scratch[product_slot])};
            device.dispatch(kernels.squared_distance,{tiles},reads,partial_output,{rows,256,0,0});
        }
        if (tiles > 1)
            reduce_blocks_32(device,kernels.reduce,tiles,tiles,norm_partials,total.bytes());
    }

    // Copy the public state prefix after any recorded batch. The optional
    // preconditioned recurrence product is private. The caller must not write it.
    auto status_view() { return view<iteration_state>(scratch[state_slot], 0, 1); }
};

// One workgroup per square system (1..256 rows), sharing CSR topology.
// Coefficients, RHS, solution and optional positive inverse diagonal are
// contiguous system-major arrays. Offsets are relative to one matrix.
// Each system stops independently at convergence, breakdown or budget.
// The producer guarantees valid topology and nonoverlapping writable ranges.
// No recurrence workspace survives dispatch; each call starts a new solve.
template<bool Preconditioned = false, class Device, class Pipeline, class Buffer>
void record_csr_cg_batch(Device& device, Pipeline& pipeline,
                         buffer_view<std::uint32_t, Buffer> offsets,
                         buffer_view<std::uint32_t, Buffer> indices,
                         buffer_view<float, Buffer> coefficients,
                         buffer_view<float, Buffer> rhs, buffer_view<float, Buffer> solution,
                         buffer_view<iteration_state, Buffer> status, float tolerance_squared,
                         std::uint32_t budget, buffer_view<float, Buffer> inverse = {}) {
    const auto count=status.size(), entries=indices.size();
    if (offsets.size()<2 || offsets.size()>257 || !count || count>65535 ||
        !entries || entries>65535u*256/count ||
        coefficients.size()!=entries*count ||
        rhs.size()!=(offsets.size()-1)*count || solution.size()!=rhs.size() ||
        inverse.size()!=(Preconditioned ? rhs.size() : 0) ||
        !std::isfinite(tolerance_squared) || tolerance_squared<0)
        throw std::invalid_argument("invalid resident CSR CG batch extent or tolerance");
    const constants params{static_cast<std::uint32_t>(offsets.size()-1),budget,
                           std::bit_cast<std::uint32_t>(tolerance_squared),static_cast<std::uint32_t>(entries)};
    const buffer_range<Buffer> writes[]{solution.bytes(),status.bytes()};
    if constexpr (Preconditioned) {
        const buffer_range<Buffer> reads[]{offsets.bytes(),indices.bytes(),coefficients.bytes(),
                                         rhs.bytes(),inverse.bytes()};
        device.dispatch(pipeline,{static_cast<std::uint32_t>(count)},reads,writes,params);
    } else {
        const buffer_range<Buffer> reads[]{offsets.bytes(),indices.bytes(),coefficients.bytes(),rhs.bytes()};
        device.dispatch(pipeline,{static_cast<std::uint32_t>(count)},reads,writes,params);
    }
}

// Single system, starting a new recurrence from the supplied solution.
template<bool Preconditioned = false, class Device, class Pipeline, class Buffer>
void record_csr_cg(Device& device, Pipeline& pipeline, csr_view<float, std::uint32_t, Buffer> matrix,
                   buffer_view<float, Buffer> rhs, buffer_view<float, Buffer> solution,
                   buffer_view<iteration_state, Buffer> status, float tolerance_squared,
                   std::uint32_t budget, buffer_view<float, Buffer> inverse = {}) {
    if (matrix.rows()!=matrix.cols() || status.size()!=1)
        throw std::invalid_argument("invalid resident CSR CG extent");
    record_csr_cg_batch<Preconditioned>(device,pipeline,matrix.offsets(),matrix.indices(),matrix.values(),
                                        rhs,solution,status,tolerance_squared,budget,inverse);
}

// Device and pipeline determine the solver type; buffer arguments need not
// deduce the dependent allocation type.
template<class Device, class Pipeline, class Matrix, class Buffer>
conjugate_gradient(Device&, cg_pipelines<Pipeline>&, Pipeline&, Matrix, float, buffer_view<float, Buffer>,
                   csr_row_lanes = csr_row_lanes::workgroup)
    -> conjugate_gradient<Device, Pipeline, Matrix>;

template<class Device, class Pipeline, class Matrix, class Buffer>
conjugate_gradient(Device&, cg_pipelines<Pipeline>&, Pipeline&, Matrix, float, buffer_view<float, Buffer>,
                   csr_row_lanes, diagonal_preconditioner<Pipeline, Buffer>)
    -> conjugate_gradient<Device, Pipeline, Matrix>;
}
