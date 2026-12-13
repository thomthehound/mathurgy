#include <mathurgy/d3d12/runtime.hpp>
#include "gemm_cases.hpp"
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

int main(int argc, char** argv) {
    using namespace mathurgy;
    using namespace mathurgy::qualification;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            d3d12::list_adapters();
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--capabilities") {
            d3d12::report_capabilities(adapter_index(argv[2]));
            return 0;
        }
        if (argc != 3 && argc != 4 && !(argc == 5 && std::string_view(argv[4]) == "--benchmark")) throw std::invalid_argument("usage: mathurgy-qualify-d3d12 <shader-directory> <adapter-index> [optimizer-fixture [--benchmark]] | --list | --capabilities <adapter-index>");
        const std::filesystem::path shaders(argv[1]);
        d3d12::device device(adapter_index(argv[2]));
        auto pack_fp16 = device.create_pipeline(read_shader(shaders / "pack_fp16.dxil"), {1, 1});
        auto unpack_fp16 = device.create_pipeline(read_shader(shaders / "unpack_fp16.dxil"), {1, 1});
        auto pack_bf16 = device.create_pipeline(read_shader(shaders / "pack_bf16.dxil"), {1, 1});
        auto unpack_bf16 = device.create_pipeline(read_shader(shaders / "unpack_bf16.dxil"), {1, 1});
        qualify_conversion(device, pack_fp16, unpack_fp16, format::fp16);
        qualify_conversion(device, pack_bf16, unpack_bf16, format::bf16);
        auto scan = device.create_pipeline(read_shader(shaders / "scan_uint.dxil"), {1, 2});
        auto scan_add = device.create_pipeline(read_shader(shaders / "scan_add_uint.dxil"), {1, 1});
        auto compact = device.create_pipeline(read_shader(shaders / "compact_uint.dxil"), {3, 1});
        qualify_scan(device, scan, scan_add, compact);
        auto reduce = device.create_pipeline(read_shader(shaders / "reduce_uint.dxil"), {1, 1});
        auto segmented = device.create_pipeline(read_shader(shaders / "segmented_sum_uint.dxil"), {2, 1});
        auto histogram = device.create_pipeline(read_shader(shaders / "histogram_uint.dxil"), {1, 1});
        qualify_reduction(device, reduce, segmented, histogram, scan, scan_add);
        auto network = device.create_pipeline(read_shader(shaders / "sort_network_uint.dxil"), {0, 2});
        auto rank = device.create_pipeline(read_shader(shaders / "radix_rank_uint.dxil"), {1, 2});
        auto scatter = device.create_pipeline(read_shader(shaders / "radix_scatter_uint.dxil"), {4, 2});
        qualify_sort(device, network, rank, scan, scan_add, scatter);
        auto iota = device.create_pipeline(read_shader(shaders / "iota_uint.dxil"), {0, 1});
        auto gather = device.create_pipeline(read_shader(shaders / "gather_uint.dxil"), {2, 1});
        auto offsets_kernel = device.create_pipeline(read_shader(shaders / "csr_offsets.dxil"), {1, 1});
        auto spmv = device.create_pipeline(read_shader(shaders / "csr_spmv.dxil"), {4, 1});
        qualify_sparse(device, iota, network, rank, scan, scan_add, scatter, offsets_kernel, gather, spmv);
        auto segmented_scan = device.create_pipeline(read_shader(shaders / "segmented_scan_uint.dxil"), {2, 1});
        auto run_heads = device.create_pipeline(read_shader(shaders / "run_heads_uint.dxil"), {1, 1});
        auto run_encode = device.create_pipeline(read_shader(shaders / "run_encode_uint.dxil"), {4, 2});
        qualify_runs(device, segmented_scan, run_heads, scan, scan_add, run_encode);
        auto groups = device.create_pipeline(read_shader(shaders / "dispatch_groups.dxil"), {1, 1});
        auto consume = device.create_pipeline(read_shader(shaders / "indirect_probe_uint.dxil"), {2, 1});
        qualify_indirect(device, scan, scan_add, compact, groups, consume);
        auto dynamic_reduce = device.create_pipeline(read_shader(shaders / "dynamic_segmented_sum_uint.dxil"), {3, 1});
        qualify_reduce_by_key(device, network, rank, scan, scan_add, scatter, run_heads, run_encode,
                              groups, dynamic_reduce, false);
        auto fp32_reduce = device.create_pipeline(read_shader(shaders / "reduce_fp32.dxil"), {1, 1});
        auto fp32_dot = device.create_pipeline(read_shader(shaders / "dot_fp32.dxil"), {2, 1});
        auto fp32_segmented = device.create_pipeline(read_shader(shaders / "segmented_sum_fp32.dxil"), {2, 1});
        auto fp32_dynamic = device.create_pipeline(read_shader(shaders / "dynamic_segmented_sum_fp32.dxil"), {3, 1});
        qualify_fp32_reduction(device, fp32_reduce, fp32_dot, fp32_segmented);
        qualify_reduce_by_key(device, network, rank, scan, scan_add, scatter, run_heads, run_encode,
                              groups, fp32_dynamic, true);
        auto spring = device.create_pipeline(read_shader(shaders / "spring_energy.dxil"), {3, 2});
        auto gradient_sum = device.create_pipeline(read_shader(shaders / "edge_gradient_sum.dxil"), {3, 1});
        qualify_springs(device, iota, network, rank, scan, scan_add, scatter, offsets_kernel,
                        spring, gradient_sum, fp32_reduce);
        auto contraction = device.create_pipeline(read_shader(shaders / "gemm.dxil"), {2, 1});
        auto norm = device.create_pipeline(read_shader(shaders / "layer_norm.dxil"), {1, 1});
        auto affine = device.create_pipeline(read_shader(shaders / "affine_norm.dxil"), {3, 1});
        auto activation = device.create_pipeline(read_shader(shaders / "bias_activation.dxil"), {2, 1});
        auto residual = device.create_pipeline(read_shader(shaders / "bias_residual.dxil"), {3, 1});
        auto mean = device.create_pipeline(read_shader(shaders / "csr_mean.dxil"), {3, 1});
        qualify_device(device, contraction, norm);
        qualify_graph(device, contraction, affine, activation, residual, mean);
        auto rms = device.create_pipeline(read_shader(shaders / "masked_rms.dxil"), {2, 1});
        auto rms_final = device.create_pipeline(read_shader(shaders / "masked_rms_final.dxil"), {1, 1});
        auto features = device.create_pipeline(read_shader(shaders / "history_features.dxil"), {6, 2});
        auto pool = device.create_pipeline(read_shader(shaders / "column_mean.dxil"), {1, 1});
        auto pool_final = device.create_pipeline(read_shader(shaders / "column_mean_final.dxil"), {1, 1});
        auto step = device.create_pipeline(read_shader(shaders / "step_scale.dxil"), {2, 2});
        auto apply = device.create_pipeline(read_shader(shaders / "scale_direction.dxil"), {2, 1});
        qualify_optimizer(device, rms, rms_final, features, pool, pool_final, step, apply,
                          contraction, activation);
        auto dense = device.create_pipeline(read_shader(shaders / "gemm_activation.dxil"), {3, 1});
        auto dense_residual = device.create_pipeline(read_shader(shaders / "gemm_residual.dxil"), {4, 1});
        auto three = device.create_pipeline(read_shader(shaders / "gemm_three.dxil"), {3, 1});
        auto vector = device.create_pipeline(read_shader(shaders / "gemv_activation.dxil"), {3, 1});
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
