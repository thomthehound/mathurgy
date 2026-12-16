#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <mathurgy/d3d12/runtime.hpp>
#include "gemm_cases.hpp"
#include "view_cases.hpp"
#include "layout_cases.hpp"
#include "linear_algebra_cases.hpp"
#include "direct_solve_cases.hpp"
#include "qr_cases.hpp"
#include "eigen_cases.hpp"
#include "precision_cases.hpp"
#include "allocation_cases.hpp"
#include "vector_cases.hpp"
#include "complex_cases.hpp"
#include "fourier_cases.hpp"
#include "field_cases.hpp"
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
#include "exact_dot_cases.hpp"
#include "banded_dot_cases.hpp"
#include "dot_benchmark.hpp"
#include "foundation_benchmark.hpp"
#include "sparse_lifecycle.hpp"
#include "provisioned_execution.hpp"
#include "execution_plan.hpp"
#include "inflight_execution.hpp"
#include "overlap_stream_benchmark.hpp"
#include "wide_matrix_cases.hpp"
#include "sort_cases.hpp"
#include "sparse_cases.hpp"
#include "csr_transpose_cases.hpp"
#include "run_cases.hpp"
#include "indirect_cases.hpp"
#include "completion_cases.hpp"
#include "reduce_by_key_cases.hpp"
#include "indexed_cases.hpp"
#include "attention_cases.hpp"
#include "nonlinear_cases.hpp"
#include "energy_cases.hpp"
#include <cstdio>
#include "spatial_hold.hpp"

namespace {
void spatial_context_prime(std::string_view mode,unsigned index,const char* hold=nullptr) {
    using Microsoft::WRL::ComPtr;
    const auto check=[](HRESULT result,const char* operation) {
        if (FAILED(result))
            throw std::runtime_error(std::string(operation)+": HRESULT "+
                                     std::to_string(static_cast<unsigned>(result)));
    };
    if (mode=="process") return;
    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"CreateDXGIFactory1");
    if (mode=="factory") return;
    ComPtr<IDXGIAdapter1> adapter;
    check(factory->EnumAdapters1(index,&adapter),"EnumAdapters1");
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc),"GetDesc1");
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("physical adapter required");
    std::cout << "D3D12 adapter " << index << ", vendor " << desc.VendorId
              << ", device " << desc.DeviceId << '\n';
    if (mode=="adapter") return;
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&device)),"D3D12CreateDevice");
    ComPtr<ID3D12CommandQueue> queue;
    if (mode!="device" && mode!="device-split") {
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type=mode=="queue-direct"?D3D12_COMMAND_LIST_TYPE_DIRECT:
                        mode=="queue-copy"?D3D12_COMMAND_LIST_TYPE_COPY:D3D12_COMMAND_LIST_TYPE_COMPUTE;
        check(device->CreateCommandQueue(&queue_desc,IID_PPV_ARGS(&queue)),"CreateCommandQueue");
    }
    if (hold) {
        mathurgy::qualification::wait_spatial_release(hold);
        if (mode=="queue-split" || mode=="device-split") {
            queue.Reset();
            std::cout << "spatial split,queue,PASS\n";
            mathurgy::qualification::wait_spatial_release(hold);
            device.Reset();
            std::cout << "spatial split,device,PASS\n";
            mathurgy::qualification::wait_spatial_release(hold);
        }
    }
}
}

int main(int argc, char** argv) {
    const auto host_placement=[](const mathurgy::d3d12::buffer&,bool direct) { return std::string(direct?"d3d12:write_back":"d3d12:readback"); };
    using namespace mathurgy;
    using namespace mathurgy::qualification;
    try {
        if (argc == 4 && (std::string_view(argv[1]) == "--curvature" ||
                          std::string_view(argv[1]) == "--bench-curvature" ||
                          std::string_view(argv[1]) == "--bench-curvature-closeout")) {
            d3d12::device device(adapter_index(argv[3]));
            const std::filesystem::path shaders(argv[2]);
            auto cg_curvature=device.create_pipeline(read_shader(shaders / "cg_curvature.dxil"),{4,5});
            auto pcg_curvature=device.create_pipeline(read_shader(shaders / "pcg_curvature.dxil"),{4,5});
            auto cg_residual=device.create_pipeline(read_shader(shaders / "cg_residual.dxil"),{2,6});
            auto pcg_residual=device.create_pipeline(read_shader(shaders / "pcg_residual.dxil"),{2,7});
            auto direction=device.create_pipeline(read_shader(shaders / "cg_completion_direction.dxil"),{2,2});
            using Completion = gpu::cg_completion_pipelines<decltype(cg_curvature)>;
            const Completion cg_partial{cg_curvature,std::nullopt}, pcg_partial{pcg_curvature,std::nullopt};
            const Completion cg_completion{cg_curvature,gpu::cg_residual_completion{cg_residual,direction}};
            const Completion pcg_completion{pcg_curvature,gpu::cg_residual_completion{pcg_residual,direction}};
            auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
            if (std::string_view(argv[1]) == "--curvature") {
                auto kernels=gpu::make_cg_pipelines(device,shaders,fill);
                auto scalar=device.create_pipeline(gpu::kernel::csr_cg_scalar,shaders);
                qualify_csr_cg_schedules(device,shaders,kernels,scalar,&cg_partial,&pcg_partial);
                qualify_csr_cg_schedules(device,shaders,kernels,scalar,&cg_completion,&pcg_completion);
            } else {
                auto spmv=device.create_pipeline(gpu::kernel::csr_spmv,shaders);
                auto gemv=device.create_pipeline(gpu::kernel::gemv_fp32,shaders);
                std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
                          << "operation,rows,cols,inner,variant,sample,gpu_ms,record_ms,submit_wait_ms,wall_ms,iterations\n";
                if (std::string_view(argv[1]) == "--bench-curvature-closeout")
                    benchmark_solvers(device,shaders,fill,spmv,gemv,"solver-closeout",&cg_partial,&pcg_partial,
                                      &cg_completion,&pcg_completion);
                else for (auto suite : {"iterative","iterative-phases"})
                    benchmark_solvers(device,shaders,fill,spmv,gemv,suite,&cg_partial,&pcg_partial,
                                      &cg_completion,&pcg_completion);
            }
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--completion" ||
                          std::string_view(argv[1]) == "--bench-completion")) {
            d3d12::device device(adapter_index(argv[3]));
            auto probe = device.create_pipeline(read_shader(std::filesystem::path(argv[2]) / "completion_probe.dxil"), {1,1});
            if (std::string_view(argv[1]) == "--bench-completion")
                benchmark_completion(device, probe, argv[2]);
            else qualify_completion(device, probe);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--nonlinear") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_nonlinear(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--attention") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_attention(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--indexed") {
            d3d12::device device(adapter_index(argv[3]));
            const std::filesystem::path shaders(argv[2]);
            auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
            qualify_indexed(device,shaders,fill);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--precision") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_precision(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--eigen") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_eigensystems(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--qr") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_qr(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--field") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_field(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--fourier") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_fourier(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--complex") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_complex(device, argv[2]);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            d3d12::list_adapters();
            return 0;
        }
        if (argc == 5 && std::string_view(argv[1]) == "--memory") {
            const std::string_view placement(argv[4]);
            if (placement != "write-back" && placement != "write-combine")
                throw std::invalid_argument("select write-back or write-combine");
            const auto cache = placement == "write-back" ? d3d12::host_cache::write_back : d3d12::host_cache::write_combine;
            d3d12::device device(adapter_index(argv[3]));
            auto stream = device.create_pipeline(read_shader(std::filesystem::path(argv[2]) / "bandwidth_probe_uint.dxil"), {1, 1});
            std::cout << "Host placement: " << placement << '\n';
            qualify_memory(device, stream, [&](std::size_t bytes) { return device.allocate_host_visible(bytes, cache); });
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--async") {
            d3d12::device device(adapter_index(argv[3]), 3);
            qualify_async(device, argv[2]);
            qualify_workspace(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand53-matrix-native") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_wide_matrix<53, true>(device, argv[2], gpu::kernel::gemm_int8,
                gpu::specification(gpu::kernel::gemm_int8).dxil_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand53-matrix") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_wide_matrix<53>(device, argv[2], gpu::kernel::gemm_int8,
                gpu::specification(gpu::kernel::gemm_int8).dxil_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand-matrix-native") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_wide_matrix<24, true>(device, argv[2], gpu::kernel::gemm_int8,
                                              gpu::specification(gpu::kernel::gemm_int8).dxil_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand-matrix") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_wide_matrix<24>(device, argv[2], gpu::kernel::gemm_int8,
                                        gpu::specification(gpu::kernel::gemm_int8).dxil_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-wide-matrix") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_wide_matrix(device, argv[2], gpu::kernel::gemm_int8,
                                  gpu::specification(gpu::kernel::gemm_int8).dxil_tile,
                                  gpu::kernel::gemm_int15_dot4);
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--bench-sustained-gemm" ||
                          std::string_view(argv[1]) == "--bench-gemm-preparation")) {
            d3d12::device device(adapter_index(argv[3]),8);
            benchmark_sustained_gemm(device,argv[2],host_placement,std::string_view(argv[1]) == "--bench-gemm-preparation");
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-overlap-stream") {
            d3d12::device device(adapter_index(argv[3]),8);
            benchmark_overlap_stream(device,argv[2],host_placement);
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--bench-inflight-execution" ||
                          std::string_view(argv[1]) == "--bench-inflight-placement" ||
                          std::string_view(argv[1]) == "--bench-inflight-fusion")) {
            d3d12::device device(adapter_index(argv[3]),8);
            const auto mode=std::string_view(argv[1]);
            benchmark_inflight(device,argv[2],mode=="--bench-inflight-fusion"?inflight_study::fusion:
                mode=="--bench-inflight-placement"?inflight_study::placement:inflight_study::execution,host_placement);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-execution-plan") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_execution_plan(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-provisioned-execution") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_provisioned(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-sparse-lifecycle") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_sparse_lifecycle(device);
            return 0;
        }
        if ((argc == 5 || argc == 6 || argc == 7) && std::string_view(argv[1]) == "--bench-spatial-prime") {
            FILE* output=nullptr;
            if (freopen_s(&output,argv[4],"w",stdout)!=0)
                throw std::runtime_error("cannot open spatial prime output");
            const std::string_view mode=argc>=6?argv[5]:"sustained";
            const bool split=mode=="device-split" || mode=="queue-split";
            if ((argc==7 && !split && mode!="device" && mode!="queue") ||
                (split && argc!=7))
                throw std::invalid_argument("invalid retained intervention");
            if (mode=="process" || mode=="factory" || mode=="adapter" || mode=="device" || mode=="queue" ||
                mode=="queue-direct" || mode=="queue-copy" || split) {
                spatial_context_prime(mode,adapter_index(argv[3]),argc==7?argv[6]:nullptr);
            } else {
                d3d12::device device(adapter_index(argv[3]));
                if (mode=="sustained") {
                    benchmark_foundation(device,argv[2],"spatial-regime");
                } else if (mode=="empty") {
                    device.begin(); device.submit();
                } else if (mode=="setup" || mode=="dispatch") {
                    auto fill=device.create_pipeline(gpu::kernel::fill32,argv[2]);
                    auto output=gpu::allocate<float>(device,1,gpu::memory::host_visible);
                    const std::array<float,1> seed{-12345.f};
                    {
                        auto mapped=output.template map<gpu::host_access::write>();
                        mapped.write(seed);
                    }
                    if (mode=="dispatch") {
                        device.begin();
                        gpu::fill32(device,fill,output.view(),42.f);
                        device.publish_host(output.native());
                        device.submit();
                        std::array<float,1> actual{};
                        auto mapped=output.template map<gpu::host_access::read>();
                        mapped.read(actual);
                        if (actual[0]!=42.f) throw std::runtime_error("minimal intervention numerical mismatch");
                    }
                } else if (mode!="context") {
                    throw std::invalid_argument("invalid spatial prime mode");
                }
            }
            if (mode!="sustained") std::cout << "spatial prime," << mode << ",PASS\n";
            std::cout.flush();
            if (!std::cout) throw std::runtime_error("spatial prime output failed");
            return 0;
        }
        if ((argc == 4 || argc == 5) && std::string_view(argv[1]) == "--bench-foundation") {
            const std::string_view suite=argc==5?argv[4]:"all";
            if (suite=="probe-clock-profiling" || suite=="probe-clock-peak")
                throw std::invalid_argument("clock override requires Vulkan");
            d3d12::device device(adapter_index(argv[3]));
            benchmark_foundation(device, argv[2], suite);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-dot") {
            d3d12::device device(adapter_index(argv[3]));
            benchmark_dots(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--host-visible") {
            d3d12::device device(adapter_index(argv[3]));
            qualify_host_visible(device, argv[2]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--capabilities") {
            d3d12::report_capabilities(adapter_index(argv[2]));
            return 0;
        }
        if (argc != 3 && argc != 4 && !(argc == 5 && std::string_view(argv[4]) == "--benchmark")) throw std::invalid_argument("usage: mathurgy-qualify-d3d12 <shader-directory> <adapter-index> [optimizer-fixture [--benchmark]] | --memory <shader-directory> <adapter-index> <write-back|write-combine> | --async <shader-directory> <adapter-index> | --host-visible <shader-directory> <adapter-index> | --bench-significand53-matrix-native <shader-directory> <adapter-index> | --bench-significand53-matrix <shader-directory> <adapter-index> | --bench-significand-matrix-native <shader-directory> <adapter-index> | --bench-significand-matrix <shader-directory> <adapter-index> | --bench-wide-matrix <shader-directory> <adapter-index> | --bench-foundation <shader-directory> <adapter-index> [suite] | --bench-dot <shader-directory> <adapter-index> | --bench-overlap-stream <shader-directory> <adapter-index> | --bench-sustained-gemm <shader-directory> <adapter-index> | --bench-gemm-preparation <shader-directory> <adapter-index> | --bench-execution-plan <shader-directory> <adapter-index> | --nonlinear <shader-directory> <adapter-index> | --attention <shader-directory> <adapter-index> | --indexed <shader-directory> <adapter-index> | --precision <shader-directory> <adapter-index> | --eigen <shader-directory> <adapter-index> | --qr <shader-directory> <adapter-index> | --field <shader-directory> <adapter-index> | --fourier <shader-directory> <adapter-index> | --complex <shader-directory> <adapter-index> | --list | --capabilities <adapter-index>");
        const std::filesystem::path shaders(argv[1]);
        d3d12::device device(adapter_index(argv[2]));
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
        auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
        auto segmented = gpu::make_segmented_sum_pipelines(device, shaders, fill);
        auto histogram = device.create_pipeline(gpu::kernel::histogram_uint, shaders);
        auto packed_segments = gpu::make_segmented_sum_pipelines<true>(device,shaders,fill);
        qualify_reduction(device, reduce, segmented, histogram, scan, scan_add, packed_segments);
        auto network = device.create_pipeline(gpu::kernel::sort_network_uint, shaders);
        auto rank = device.create_pipeline(gpu::kernel::radix_rank_uint, shaders);
        auto scatter = device.create_pipeline(gpu::kernel::radix_scatter_uint, shaders);
        qualify_sort(device, network, rank, scan, scan_add, scatter);
        auto iota = device.create_pipeline(gpu::kernel::iota_uint, shaders);
        auto gather = device.create_pipeline(gpu::kernel::gather_uint, shaders);
        auto offsets_kernel = device.create_pipeline(gpu::kernel::csr_offsets, shaders);
        auto cg = gpu::make_cg_pipelines(device, shaders, fill);
        auto spmv = device.create_pipeline(gpu::kernel::csr_spmv, shaders);
        qualify_sparse(device, iota, network, rank, scan, scan_add, scatter, offsets_kernel, gather, spmv, fill);
        qualify_sliced_csr(device, shaders, fill);
        auto transpose_rows = device.create_pipeline(gpu::kernel::csr_transpose_rows, shaders);
        qualify_csr_transpose(device,iota,network,rank,scan,scan_add,scatter,offsets_kernel,transpose_rows,gather,spmv,fill);
        auto segmented_scan = device.create_pipeline(gpu::kernel::segmented_scan_uint, shaders);
        auto run_heads = device.create_pipeline(gpu::kernel::run_heads_uint, shaders);
        auto run_encode = device.create_pipeline(gpu::kernel::run_encode_uint, shaders);
        qualify_runs(device, segmented_scan, run_heads, scan, scan_add, run_encode);
        auto groups = device.create_pipeline(gpu::kernel::dispatch_groups, shaders);
        auto consume = device.create_pipeline(read_shader(shaders / "indirect_probe_uint.dxil"), {2, 1});
        qualify_indirect(device, scan, scan_add, compact, groups, consume);
        auto dynamic_reduce = device.create_pipeline(gpu::kernel::dynamic_segmented_sum_uint, shaders);
        qualify_reduce_by_key(device, network, rank, scan, scan_add, scatter, run_heads, run_encode,
                              groups, dynamic_reduce, false);
        auto& fp32_reduce = cg.reduce;
        auto& fp32_dot = cg.dot;
        auto fp32_dynamic = device.create_pipeline(gpu::kernel::dynamic_segmented_sum_fp32, shaders);
        qualify_fp32_reduction(device, fp32_reduce, fp32_dot, segmented, packed_segments);
        auto fp16_dot = gpu::make_narrow_dot_pipelines<format::fp16>(device, shaders, fp32_reduce, fill);
        auto bf16_dot = gpu::make_narrow_dot_pipelines<format::bf16>(device, shaders, fp32_reduce, fill);
        qualify_packed_dot(device, fp16_dot);
        qualify_packed_dot(device, bf16_dot);
        auto exact_dot = gpu::make_exact_fp16_dot_pipelines(device, shaders, fill);
        auto round_dot = device.create_pipeline(gpu::kernel::round_fp16_dot_fp32, shaders);
        qualify_fixed_rounding(device, round_dot);
        qualify_exact_fp16_dot(device, exact_dot, round_dot);
        auto reduce_bands = device.create_pipeline(gpu::kernel::reduce_dot_bands, shaders);
        auto banded_dot = gpu::make_exact_banded_dot_pipelines<format::bf16>(device, shaders, reduce_bands, fill);
        auto round_bands = device.create_pipeline(gpu::kernel::round_bf16_dot_fp32, shaders);
        qualify_band_rounding<format::bf16>(device, round_bands);
        qualify_exact_banded_dot(device, banded_dot, round_bands);
        auto fp32_banded_dot = gpu::make_exact_banded_dot_pipelines<format::fp32>(device, shaders, reduce_bands, fill);
        auto round_fp32_bands = device.create_pipeline(gpu::kernel::round_fp32_dot_fp32, shaders);
        qualify_band_rounding<format::fp32>(device, round_fp32_bands);
        qualify_exact_banded_dot(device, fp32_banded_dot, round_fp32_bands);
        qualify_segmented_views<std::uint32_t>(device, segmented);
        qualify_segmented_views<float>(device, segmented);
        qualify_segmented_views<std::uint32_t>(device,packed_segments);
        qualify_segmented_views<float>(device,packed_segments);
        qualify_empty_reductions(device, reduce, fp32_reduce, fp32_dot, fill);
        qualify_reduce_by_key(device, network, rank, scan, scan_add, scatter, run_heads, run_encode,
                              groups, fp32_dynamic, true);
        auto spring = device.create_pipeline(gpu::kernel::spring_energy, shaders);
        auto gradient_sum = device.create_pipeline(gpu::kernel::edge_gradient_sum, shaders);
        qualify_springs(device, iota, network, rank, scan, scan_add, scatter, offsets_kernel,
                        spring, gradient_sum, fp32_reduce, fill);
        auto gemm = gpu::make_gemm_pipelines(device, shaders, fill);
        auto& contraction = gemm.compact;
        auto norm = device.create_pipeline(gpu::kernel::layer_norm, shaders);
        auto affine = device.create_pipeline(gpu::kernel::affine_norm, shaders);
        auto activation = device.create_pipeline(gpu::kernel::bias_activation, shaders);
        auto residual = device.create_pipeline(gpu::kernel::bias_residual, shaders);
        auto mean = device.create_pipeline(gpu::kernel::csr_mean, shaders);
        qualify_device(device, contraction, norm);
        qualify_views(device, gemm, fp32_reduce, fp32_dot);
        qualify_strided_gemm(device, gemm);
        auto blocked_gemm = gpu::make_gemm_pipelines<64>(device, shaders, fill);
        qualify_views(device, blocked_gemm, fp32_reduce, fp32_dot);
        qualify_strided_gemm(device, blocked_gemm);
        qualify_empty_matrices(device, gemm, spmv);
        qualify_large_fill(device, fill);
        auto matrix_copy = device.create_pipeline(gpu::kernel::matrix_copy_32, shaders);
        auto matrix_transpose = device.create_pipeline(gpu::kernel::matrix_transpose_32, shaders);
        auto matrix_sum = device.create_pipeline(gpu::kernel::matrix_sum_fp32, shaders);
        auto matrix_column_partials = device.create_pipeline(gpu::kernel::matrix_column_partials, shaders);
        qualify_layouts(device, matrix_copy, matrix_transpose, matrix_sum, fill, matrix_column_partials);
        auto gemv = device.create_pipeline(gpu::kernel::gemv_fp32, shaders);
        auto spmm = device.create_pipeline(gpu::kernel::csr_spmm, shaders);
        auto column_partials = device.create_pipeline(gpu::kernel::gemv_column_partials, shaders);
        auto adaptive = device.create_pipeline(gpu::kernel::csr_spmv_adaptive, shaders);
        auto packed_spmm = device.create_pipeline(gpu::kernel::csr_spmm_packed, shaders);
        qualify_linear_algebra(device, gemv, spmm, packed_spmm, gemm, spmv, column_partials, matrix_sum, adaptive);
        qualify_diagonal_algebra(device, shaders, matrix_sum, fill, fp32_dot, fp32_reduce);
        qualify_allocation_group(device, contraction, fp32_reduce, fill);
        auto combine = device.create_pipeline(gpu::kernel::vector_combine_fp32, shaders);
        auto update = device.create_pipeline(gpu::kernel::vector_update_fp32, shaders);
        auto resident_combine = device.create_pipeline(gpu::kernel::vector_combine_resident_fp32, shaders);
        auto resident_update = device.create_pipeline(gpu::kernel::vector_update_resident_fp32, shaders);
        auto fused_vector = device.create_pipeline(gpu::kernel::vector_combine_add_fp32, shaders);
        qualify_vector(device, combine, update, fused_vector, resident_combine, resident_update, fp32_dot, fp32_reduce, fill);
        qualify_binding_reuse(device, shaders, combine, update);
        qualify_complex(device, shaders);
        qualify_fourier(device, shaders);
        qualify_field(device, shaders);
        auto scalar_cg = device.create_pipeline(gpu::kernel::csr_cg_scalar, shaders);
        qualify_cg(device, cg, spmv, gemv, scalar_cg);
        qualify_pcg(device, shaders, cg, spmv, gemv, scalar_cg);
        qualify_csr_cg_schedules(device, shaders, cg, scalar_cg);
        qualify_csr_cg_batch(device,shaders);
        qualify_direct_solve(device, shaders, fill);
        qualify_qr(device, shaders);
        qualify_eigensystems(device, shaders);
        qualify_indexed(device,shaders,fill);
        qualify_attention(device,shaders);
        qualify_nonlinear(device,shaders);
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
