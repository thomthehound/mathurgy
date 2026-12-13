#include <mathurgy/vulkan/runtime.hpp>
#include "gemm_cases.hpp"
#include "view_cases.hpp"
#include "layout_cases.hpp"
#include "allocation_cases.hpp"
#include "vector_cases.hpp"
#include "cg_cases.hpp"
#include "host_visible_cases.hpp"
#include "async_cases.hpp"
#include "workspace_cases.hpp"
#include "memory_cases.hpp"
#include "graph_cases.hpp"
#include "optimizer_cases.hpp"
#include "model_cases.hpp"
#include "checkpoint_cases.hpp"
#include "conversion_cases.hpp"
#include "scan_cases.hpp"
#include "reduction_cases.hpp"
#include "sort_cases.hpp"
#include "sparse_cases.hpp"
#include "run_cases.hpp"
#include "indirect_cases.hpp"
#include "reduce_by_key_cases.hpp"
#include "energy_cases.hpp"
#include "matrix_cases.hpp"
#include "integer_matrix_cases.hpp"
#include "packed_matrix_cases.hpp"

int main(int argc, char** argv) {
    using namespace mathurgy;
    using namespace mathurgy::qualification;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            vulkan::list_adapters();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--matrix-packed") {
            qualify_packed_matrix(adapter_index(argv[3]), argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--matrix-int8") {
            qualify_cooperative_int8(adapter_index(argv[3]), argv[2]);
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--matrix" ||
                          std::string_view(argv[1]) == "--matrix-bounded")) {
            qualify_cooperative_fp16(adapter_index(argv[3]), argv[2],
                                     std::string_view(argv[1]) == "--matrix-bounded");
            return 0;
        }
        if (argc == 5 && std::string_view(argv[1]) == "--memory") {
            const auto placement = adapter_index(argv[4]);
            vulkan::device device(adapter_index(argv[3]), 1, 2);
            auto stream = device.create_pipeline(read_shader(std::filesystem::path(argv[2]) / "bandwidth_probe_uint.spv"), {1, 1});
            std::cout << "Host placement: memory type " << placement << '\n';
            qualify_memory(device, stream, [&](std::size_t bytes) {
                return device.allocate(bytes, gpu::memory::host_visible, gpu::buffer_usage::storage, placement);
            });
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--async") {
            vulkan::device device(adapter_index(argv[3]), 1, 3, vulkan::matrix_arithmetic::none, 3);
            qualify_async(device, argv[2]);
            qualify_workspace(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--host-visible") {
            vulkan::device device(adapter_index(argv[3]), 2, 5);
            qualify_host_visible(device, argv[2]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--capabilities") {
            vulkan::report_capabilities(adapter_index(argv[2]));
            return 0;
        }
        if (argc != 3 && argc != 4 && !(argc == 5 && std::string_view(argv[4]) == "--benchmark")) throw std::invalid_argument("usage: mathurgy-qualify-vulkan <shader-directory> <adapter-index> [optimizer-fixture [--benchmark]] | --memory <shader-directory> <adapter-index> <memory-type-index> | --async <shader-directory> <adapter-index> | --host-visible <shader-directory> <adapter-index> | --list | --capabilities <adapter-index> | --matrix/--matrix-bounded/--matrix-int8/--matrix-packed <shader-directory> <adapter-index>");
        const std::filesystem::path shaders(argv[1]);
        using model = gpu::graph_optimizer<vulkan::device, vulkan::pipeline>;
        using radix = gpu::radix_sort_uint<vulkan::device>;
        vulkan::device device(adapter_index(argv[2]),
            std::max(model::dispatch_count, radix::dispatch_capacity + 9),
            std::max(model::storage_binding_count, radix::storage_binding_capacity + 27));
        auto pack_fp16 = device.create_pipeline(gpu::kernel::pack_fp16, shaders);
        auto unpack_fp16 = device.create_pipeline(gpu::kernel::unpack_fp16, shaders);
        auto pack_bf16 = device.create_pipeline(gpu::kernel::pack_bf16, shaders);
        auto unpack_bf16 = device.create_pipeline(gpu::kernel::unpack_bf16, shaders);
        qualify_conversion(device, pack_fp16, unpack_fp16, format::fp16);
        qualify_conversion(device, pack_bf16, unpack_bf16, format::bf16);
        auto scan = device.create_pipeline(gpu::kernel::scan_uint, shaders);
        auto scan_add = device.create_pipeline(gpu::kernel::scan_add_uint, shaders);
        auto compact = device.create_pipeline(gpu::kernel::compact_uint, shaders);
        qualify_scan(device, scan, scan_add, compact);
        auto reduce = device.create_pipeline(gpu::kernel::reduce_uint, shaders);
        auto segmented = device.create_pipeline(gpu::kernel::segmented_sum_uint, shaders);
        auto histogram = device.create_pipeline(gpu::kernel::histogram_uint, shaders);
        qualify_reduction(device, reduce, segmented, histogram, scan, scan_add);
        auto network = device.create_pipeline(gpu::kernel::sort_network_uint, shaders);
        auto rank = device.create_pipeline(gpu::kernel::radix_rank_uint, shaders);
        auto scatter = device.create_pipeline(gpu::kernel::radix_scatter_uint, shaders);
        qualify_sort(device, network, rank, scan, scan_add, scatter);
        auto iota = device.create_pipeline(gpu::kernel::iota_uint, shaders);
        auto gather = device.create_pipeline(gpu::kernel::gather_uint, shaders);
        auto offsets_kernel = device.create_pipeline(gpu::kernel::csr_offsets, shaders);
        auto spmv = device.create_pipeline(gpu::kernel::csr_spmv, shaders);
        qualify_sparse(device, iota, network, rank, scan, scan_add, scatter, offsets_kernel, gather, spmv);
        auto segmented_scan = device.create_pipeline(gpu::kernel::segmented_scan_uint, shaders);
        auto run_heads = device.create_pipeline(gpu::kernel::run_heads_uint, shaders);
        auto run_encode = device.create_pipeline(gpu::kernel::run_encode_uint, shaders);
        qualify_runs(device, segmented_scan, run_heads, scan, scan_add, run_encode);
        auto groups = device.create_pipeline(gpu::kernel::dispatch_groups, shaders);
        auto consume = device.create_pipeline(read_shader(shaders / "indirect_probe_uint.spv"), {2, 1});
        qualify_indirect(device, scan, scan_add, compact, groups, consume);
        auto dynamic_reduce = device.create_pipeline(gpu::kernel::dynamic_segmented_sum_uint, shaders);
        qualify_reduce_by_key(device, network, rank, scan, scan_add, scatter, run_heads, run_encode,
                              groups, dynamic_reduce, false);
        auto fp32_reduce = device.create_pipeline(gpu::kernel::reduce_fp32, shaders);
        auto fp32_dot = device.create_pipeline(gpu::kernel::dot_fp32, shaders);
        auto fp32_segmented = device.create_pipeline(gpu::kernel::segmented_sum_fp32, shaders);
        auto fp32_dynamic = device.create_pipeline(gpu::kernel::dynamic_segmented_sum_fp32, shaders);
        qualify_fp32_reduction(device, fp32_reduce, fp32_dot, fp32_segmented);
        qualify_reduce_by_key(device, network, rank, scan, scan_add, scatter, run_heads, run_encode,
                              groups, fp32_dynamic, true);
        auto spring = device.create_pipeline(gpu::kernel::spring_energy, shaders);
        auto gradient_sum = device.create_pipeline(gpu::kernel::edge_gradient_sum, shaders);
        qualify_springs(device, iota, network, rank, scan, scan_add, scatter, offsets_kernel,
                        spring, gradient_sum, fp32_reduce);
        auto contraction = device.create_pipeline(gpu::kernel::gemm, shaders);
        auto norm = device.create_pipeline(gpu::kernel::layer_norm, shaders);
        auto affine = device.create_pipeline(gpu::kernel::affine_norm, shaders);
        auto activation = device.create_pipeline(gpu::kernel::bias_activation, shaders);
        auto residual = device.create_pipeline(gpu::kernel::bias_residual, shaders);
        auto mean = device.create_pipeline(gpu::kernel::csr_mean, shaders);
        qualify_device(device, contraction, norm);
        qualify_views(device, contraction, fp32_reduce);
        auto matrix_copy = device.create_pipeline(gpu::kernel::matrix_copy_32, shaders);
        auto matrix_transpose = device.create_pipeline(gpu::kernel::matrix_transpose_32, shaders);
        auto matrix_row_sum = device.create_pipeline(gpu::kernel::matrix_row_sum_fp32, shaders);
        qualify_layouts(device, matrix_copy, matrix_transpose, matrix_row_sum);
        qualify_allocation_group(device, contraction, fp32_reduce);
        auto combine = device.create_pipeline(gpu::kernel::vector_combine_fp32, shaders);
        auto update = device.create_pipeline(gpu::kernel::vector_update_fp32, shaders);
        auto resident_combine = device.create_pipeline(gpu::kernel::vector_combine_resident_fp32, shaders);
        auto resident_update = device.create_pipeline(gpu::kernel::vector_update_resident_fp32, shaders);
        qualify_vector(device, combine, update, resident_combine, resident_update, fp32_dot, fp32_reduce);
        auto cg_control = device.create_pipeline(gpu::kernel::cg_control, shaders);
        auto cg_update = device.create_pipeline(gpu::kernel::cg_update, shaders);
        auto cg_direction = device.create_pipeline(gpu::kernel::cg_direction, shaders);
        qualify_cg(device, gpu::cg_pipelines{spmv, combine, fp32_dot, fp32_reduce,
                                           cg_control, cg_update, cg_direction}, update);
        qualify_graph(device, contraction, affine, activation, residual, mean);
        auto rms = device.create_pipeline(gpu::kernel::masked_rms, shaders);
        auto rms_final = device.create_pipeline(gpu::kernel::masked_rms_final, shaders);
        auto features = device.create_pipeline(gpu::kernel::history_features, shaders);
        auto pool = device.create_pipeline(gpu::kernel::column_mean, shaders);
        auto pool_final = device.create_pipeline(gpu::kernel::column_mean_final, shaders);
        auto step = device.create_pipeline(gpu::kernel::step_scale, shaders);
        auto apply = device.create_pipeline(gpu::kernel::scale_direction, shaders);
        qualify_optimizer(device, rms, rms_final, features, pool, pool_final, step, apply,
                          contraction, activation);
        auto dense = device.create_pipeline(gpu::kernel::gemm_activation, shaders);
        auto dense_residual = device.create_pipeline(gpu::kernel::gemm_residual, shaders);
        auto three = device.create_pipeline(gpu::kernel::gemm_three, shaders);
        auto vector = device.create_pipeline(gpu::kernel::gemv_activation, shaders);
        qualify_narrow_contractions(device, three, vector);
        const gpu::optimizer_pipelines kernels{dense, affine, dense_residual, mean, three, vector,
                      rms, rms_final, features, pool, pool_final, step, apply};
        qualify_model(device, kernels);
        if (argc >= 4) qualify_checkpoint(device, kernels, argv[3], argc == 5);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
