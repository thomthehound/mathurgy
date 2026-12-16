#include <mathurgy/vk/runtime.hpp>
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
#include "matrix_cases.hpp"
#include "integer_matrix_cases.hpp"
#include "wide_matrix_cases.hpp"
#include "packed_matrix_cases.hpp"
#ifdef _WIN32
#include <process.h>
#include <fstream>
#include <optional>
#include "spatial_hold.hpp"
#endif

int main(int argc, char** argv) {
    const auto host_placement=[](const mathurgy::vk::buffer& b,bool) { return std::string("vk:")+std::to_string(b.memory_type_index()); };
    using namespace mathurgy;
    using namespace mathurgy::qualification;
    try {
        if (argc == 4 && (std::string_view(argv[1]) == "--curvature" ||
                          std::string_view(argv[1]) == "--bench-curvature" ||
                          std::string_view(argv[1]) == "--bench-curvature-closeout")) {
            vk::device device(adapter_index(argv[3]), 1, vk::matrix_arithmetic::none, {}, vk::shader_memory::device_scope);
            const std::filesystem::path shaders(argv[2]);
            auto cg_curvature=device.create_pipeline(read_shader(shaders / "cg_curvature.spv"),{4,5});
            auto pcg_curvature=device.create_pipeline(read_shader(shaders / "pcg_curvature.spv"),{4,5});
            auto cg_residual=device.create_pipeline(read_shader(shaders / "cg_residual.spv"),{2,6});
            auto pcg_residual=device.create_pipeline(read_shader(shaders / "pcg_residual.spv"),{2,7});
            auto direction=device.create_pipeline(read_shader(shaders / "cg_completion_direction.spv"),{2,2});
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
            vk::device device(adapter_index(argv[3]), 1, vk::matrix_arithmetic::none, {}, vk::shader_memory::device_scope);
            auto probe = device.create_pipeline(read_shader(std::filesystem::path(argv[2]) / "completion_probe.spv"), {1,1});
            if (std::string_view(argv[1]) == "--bench-completion")
                benchmark_completion(device, probe, argv[2]);
            else qualify_completion(device, probe);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--nonlinear") {
            vk::device device(adapter_index(argv[3]));
            qualify_nonlinear(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--attention") {
            vk::device device(adapter_index(argv[3]));
            qualify_attention(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--indexed") {
            vk::device device(adapter_index(argv[3]));
            const std::filesystem::path shaders(argv[2]);
            auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
            qualify_indexed(device,shaders,fill);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--precision") {
            vk::device device(adapter_index(argv[3]),1,vk::matrix_arithmetic::none,{false,true});
            qualify_precision(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--eigen") {
            vk::device device(adapter_index(argv[3]));
            qualify_eigensystems(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--qr") {
            vk::device device(adapter_index(argv[3]));
            qualify_qr(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--field") {
            vk::device device(adapter_index(argv[3]));
            qualify_field(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--fourier") {
            vk::device device(adapter_index(argv[3]));
            qualify_fourier(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--complex") {
            vk::device device(adapter_index(argv[3]));
            qualify_complex(device, argv[2]);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            vk::list_adapters();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--matrix-packed") {
            qualify_packed_matrix(adapter_index(argv[3]), argv[2]);
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--bench-significand53-matrix-native" ||
                          std::string_view(argv[1]) == "--bench-significand53-matrix-native-cooperative")) {
            const bool cooperative = std::string_view(argv[1]) == "--bench-significand53-matrix-native-cooperative";
            vk::device device(adapter_index(argv[3]), 1,
                cooperative ? vk::matrix_arithmetic::int8 : vk::matrix_arithmetic::none, {true, false});
            const auto kernel = cooperative ? gpu::kernel::cooperative_int8_blocked : gpu::kernel::gemm_int8;
            benchmark_wide_matrix<53, true>(device, argv[2], kernel, gpu::specification(kernel).spirv_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand53-matrix") {
            vk::device device(adapter_index(argv[3]));
            benchmark_wide_matrix<53>(device, argv[2], gpu::kernel::gemm_int8,
                gpu::specification(gpu::kernel::gemm_int8).spirv_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand53-matrix-cooperative") {
            vk::device device(adapter_index(argv[3]), 1, vk::matrix_arithmetic::int8);
            benchmark_wide_matrix<53>(device, argv[2], gpu::kernel::cooperative_int8_blocked,
                gpu::specification(gpu::kernel::cooperative_int8_blocked).spirv_tile);
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--bench-significand-matrix-native" ||
                          std::string_view(argv[1]) == "--bench-significand-matrix-native-cooperative")) {
            const bool cooperative = std::string_view(argv[1]) == "--bench-significand-matrix-native-cooperative";
            vk::device device(adapter_index(argv[3]), 1,
                              cooperative ? vk::matrix_arithmetic::int8 : vk::matrix_arithmetic::none,
                              {true, true});
            const auto kernel = cooperative ? gpu::kernel::cooperative_int8_blocked : gpu::kernel::gemm_int8;
            benchmark_wide_matrix<24, true>(device, argv[2], kernel, gpu::specification(kernel).spirv_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand-matrix") {
            vk::device device(adapter_index(argv[3]));
            benchmark_wide_matrix<24>(device, argv[2], gpu::kernel::gemm_int8,
                                        gpu::specification(gpu::kernel::gemm_int8).spirv_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-significand-matrix-cooperative") {
            vk::device device(adapter_index(argv[3]), 1, vk::matrix_arithmetic::int8);
            benchmark_wide_matrix<24>(device, argv[2], gpu::kernel::cooperative_int8_blocked,
                                        gpu::specification(gpu::kernel::cooperative_int8_blocked).spirv_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-wide-matrix") {
            vk::device device(adapter_index(argv[3]));
            benchmark_wide_matrix(device, argv[2], gpu::kernel::gemm_int8,
                                  gpu::specification(gpu::kernel::gemm_int8).spirv_tile);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-wide-matrix-cooperative") {
            vk::device device(adapter_index(argv[3]), 1, vk::matrix_arithmetic::int8);
            benchmark_wide_matrix(device, argv[2], gpu::kernel::cooperative_int8_blocked,
                                  gpu::specification(gpu::kernel::cooperative_int8_blocked).spirv_tile);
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
            vk::device device(adapter_index(argv[3]));
            auto stream = device.create_pipeline(read_shader(std::filesystem::path(argv[2]) / "bandwidth_probe_uint.spv"), {1, 1});
            std::cout << "Host placement: memory type " << placement << '\n';
            qualify_memory(device, stream, [&](std::size_t bytes) {
                return device.allocate(bytes, gpu::memory::host_visible, gpu::buffer_usage::storage, placement);
            });
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--async") {
            vk::device device(adapter_index(argv[3]), 3);
            qualify_async(device, argv[2]);
            qualify_workspace(device, argv[2]);
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--bench-sustained-gemm" ||
                          std::string_view(argv[1]) == "--bench-gemm-preparation")) {
            vk::device device(adapter_index(argv[3]),8);
            benchmark_sustained_gemm(device,argv[2],host_placement,std::string_view(argv[1]) == "--bench-gemm-preparation");
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-overlap-stream") {
            vk::device device(adapter_index(argv[3]),8);
            benchmark_overlap_stream(device,argv[2],host_placement);
            return 0;
        }
        if (argc == 4 && (std::string_view(argv[1]) == "--bench-inflight-execution" ||
                          std::string_view(argv[1]) == "--bench-inflight-placement" ||
                          std::string_view(argv[1]) == "--bench-inflight-fusion")) {
            vk::device device(adapter_index(argv[3]),8);
            const auto mode=std::string_view(argv[1]);
            benchmark_inflight(device,argv[2],mode=="--bench-inflight-fusion"?inflight_study::fusion:
                mode=="--bench-inflight-placement"?inflight_study::placement:inflight_study::execution,host_placement);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-execution-plan") {
            vk::device device(adapter_index(argv[3]));
            benchmark_execution_plan(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-provisioned-execution") {
            vk::device device(adapter_index(argv[3]));
            benchmark_provisioned(device,argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-sparse-lifecycle") {
            vk::device device(adapter_index(argv[3]));
            benchmark_sparse_lifecycle(device);
            return 0;
        }
#ifdef _WIN32
        if ((argc == 5 || argc == 6) && std::string_view(argv[1]) == "--bench-spatial-timeline") {
            std::ofstream timeline;
            timeline.exceptions(std::ios::failbit|std::ios::badbit);
            timeline.open(argv[4]);
            const auto family = argc == 6 ? std::optional<unsigned>{adapter_index(argv[5])} : std::nullopt;
            vk::device device(adapter_index(argv[3]), 1, vk::matrix_arithmetic::none, {},
                              vk::shader_memory::ordinary, family);
            benchmark_spatial(device,argv[2],"spatial-timeline",{},{},{},&timeline);
            timeline.close();
            return 0;
        }
        if (argc == 5 && (std::string_view(argv[1]) == "--bench-spatial-recovery" ||
                          std::string_view(argv[1]) == "--bench-spatial-recovery-minimal" ||
                          std::string_view(argv[1]) == "--bench-spatial-recovery-context" ||
                          std::string_view(argv[1]) == "--bench-spatial-recovery-queues" ||
                          std::string_view(argv[1]) == "--bench-spatial-recovery-lifetime" ||
                          std::string_view(argv[1]) == "--bench-spatial-recovery-release")) {
            const std::string_view study=std::string_view(argv[1]).substr(8);
            const bool minimal=study=="spatial-recovery-minimal";
            const bool context=study=="spatial-recovery-context";
            const bool queues=study=="spatial-recovery-queues";
            const bool split=study=="spatial-recovery-release";
            const bool lifetime=study=="spatial-recovery-lifetime" || split;
            const std::filesystem::path shaders(argv[2]), evidence(argv[4]);
            const auto executable=std::filesystem::absolute(argv[0]).parent_path()/"mathurgy-qualify-d3d12.exe";
            // The CRT passes a quoted command line to the child.
            const auto quote=[](const std::filesystem::path& path) { return L"\""+path.wstring()+L"\""; };
            const auto exe=quote(executable), shader_arg=quote(std::filesystem::absolute(shaders));
            const auto adapter=std::to_wstring(adapter_index(argv[3]));
            std::ofstream events(evidence/"interventions.csv");
            events.exceptions(std::ios::failbit|std::ios::badbit);
            events << "cycle,wall_ms\n";
            std::optional<spatial_hold> hold;
            const auto prime=[&](unsigned cycle) {
                const auto start=std::chrono::steady_clock::now();
                constexpr std::array modes{L"context",L"empty",L"setup",L"dispatch"};
                constexpr std::array context_modes{L"process",L"factory",L"adapter",L"device",L"queue",L"context"};
                const auto mode=split?spatial_release_modes[cycle]:lifetime?spatial_lifetime_modes[cycle]:
                    queues?spatial_queue_modes[cycle]:context?context_modes[cycle]:
                    minimal && cycle<modes.size()?modes[cycle]:nullptr;
                const unsigned first=minimal || context || queues || lifetime?cycle+1:cycle*2+1;
                for (unsigned i=0;i<(mode?1u:2u);++i) {
                    const auto log=quote(evidence/("d3d12-prime-"+std::to_string(first+i)+".stdout.log"));
                    if (lifetime) {
                        hold.emplace();
                        const wchar_t* args[]{exe.c_str(),L"--bench-spatial-prime",shader_arg.c_str(),
                                              adapter.c_str(),log.c_str(),mode,hold->token.c_str(),nullptr};
                        hold->start(executable,args);
                    } else {
                        const wchar_t* args[]{exe.c_str(),L"--bench-spatial-prime",shader_arg.c_str(),
                                              adapter.c_str(),log.c_str(),mode,nullptr};
                        if (_wspawnv(_P_WAIT,executable.c_str(),args)!=0)
                            throw std::runtime_error("D3D12 spatial intervention failed");
                    }
                }
                const auto duration=std::chrono::steady_clock::now()-start;
                events << cycle << ',' << std::chrono::duration<double,std::milli>(duration).count() << std::endl;
                return duration;
            };
            vk::device device(adapter_index(argv[3]));
            std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
                      << "operation,rows,cols,inner,variant,sample,gpu_ms,record_ms,submit_wait_ms,wall_ms,iterations\n";
            benchmark_spatial(device,shaders,study,prime,[&] {
                hold->finish();
                hold.reset();
            },[&] { hold->advance(); });
            return 0;
        }
#endif
        if (argc == 3 && (std::string_view(argv[1]) == "--hold-profiling-clocks" ||
                          std::string_view(argv[1]) == "--hold-peak-clocks")) {
            vk::device device(adapter_index(argv[2]),1,vk::matrix_arithmetic::none,{},
                              vk::shader_memory::ordinary,std::nullopt,true);
            const bool peak=std::string_view(argv[1])=="--hold-peak-clocks";
            device.set_clock_policy(peak ? vk::clock_policy::peak : vk::clock_policy::profiling);
            std::cout << (peak ? "Peak" : "Profiling") << " clocks active; press Enter to restore defaults." << std::endl;
            std::string release;
            std::getline(std::cin,release);
            device.set_clock_policy(vk::clock_policy::default_mode);
            return 0;
        }
        if ((argc == 4 || argc == 5) && std::string_view(argv[1]) == "--bench-foundation") {
            const std::string_view suite=argc==5?argv[4]:"all";
            const bool clocks=suite=="probe-clock" || suite=="probe-clock-profiling" || suite=="probe-clock-peak";
            const auto policy=suite=="probe-clock-peak" ? vk::clock_policy::peak :
                suite=="probe-clock-profiling" ? vk::clock_policy::profiling : vk::clock_policy::default_mode;
            vk::device device(adapter_index(argv[3]),1,vk::matrix_arithmetic::none,{false,suite=="precision"},
                              vk::shader_memory::ordinary,std::nullopt,clocks);
            if (clocks) device.set_clock_policy(policy);
            benchmark_foundation(device, argv[2], suite);
            if (policy!=vk::clock_policy::default_mode) device.set_clock_policy(vk::clock_policy::default_mode);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-dot") {
            vk::device device(adapter_index(argv[3]));
            benchmark_dots(device, argv[2]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--host-visible") {
            vk::device device(adapter_index(argv[3]));
            qualify_host_visible(device, argv[2]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--capabilities") {
            vk::report_capabilities(adapter_index(argv[2]));
            return 0;
        }
        if (argc != 3 && argc != 4 && !(argc == 5 && std::string_view(argv[4]) == "--benchmark")) throw std::invalid_argument("usage: mathurgy-qualify-vk <shader-directory> <adapter-index> [optimizer-fixture [--benchmark]] | --memory <shader-directory> <adapter-index> <memory-type-index> | --async <shader-directory> <adapter-index> | --host-visible <shader-directory> <adapter-index> | --bench-foundation <shader-directory> <adapter-index> [suite] | --bench-dot <shader-directory> <adapter-index> | --bench-overlap-stream <shader-directory> <adapter-index> | --bench-sustained-gemm <shader-directory> <adapter-index> | --bench-gemm-preparation <shader-directory> <adapter-index> | --bench-execution-plan <shader-directory> <adapter-index> | --nonlinear <shader-directory> <adapter-index> | --attention <shader-directory> <adapter-index> | --indexed <shader-directory> <adapter-index> | --precision <shader-directory> <adapter-index> | --eigen <shader-directory> <adapter-index> | --qr <shader-directory> <adapter-index> | --field <shader-directory> <adapter-index> | --fourier <shader-directory> <adapter-index> | --complex <shader-directory> <adapter-index> | --list | --capabilities <adapter-index> | --matrix/--matrix-bounded/--matrix-int8/--matrix-packed/--bench-wide-matrix/--bench-wide-matrix-cooperative/--bench-significand-matrix/--bench-significand-matrix-cooperative/--bench-significand-matrix-native/--bench-significand-matrix-native-cooperative/--bench-significand53-matrix/--bench-significand53-matrix-cooperative/--bench-significand53-matrix-native/--bench-significand53-matrix-native-cooperative <shader-directory> <adapter-index>");
        const std::filesystem::path shaders(argv[1]);
        vk::device device(adapter_index(argv[2]));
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
        auto consume = device.create_pipeline(read_shader(shaders / "indirect_probe_uint.spv"), {2, 1});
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
