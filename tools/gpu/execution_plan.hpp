#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void benchmark_execution_plan(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    using Buffer = decltype(device.allocate(std::size_t{}, memory::device));
    using clock = std::chrono::steady_clock;
    const auto ms = [](auto duration) { return std::chrono::duration<double,std::milli>(duration).count(); };
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    auto combine = device.create_pipeline(gpu::kernel::vector_combine_fp32, shaders);
    constexpr unsigned tile=32;
    auto gemm = gpu::make_gemm_pipelines<tile>(device, shaders, fill);
    using Pipeline = decltype(combine);
    using Range = gpu::buffer_range<Buffer>;
    struct packet {
        Pipeline* pipeline;
        gpu::groups grid;
        std::array<Range,2> reads;
        std::array<Range,1> writes;
        std::array<std::uint32_t,4> params;
    };
    struct bound_program {
        std::array<packet,2> first, repeat;
        std::array<packet,4> tail;
    };
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,scratch_bytes,live_scratch_bytes,"
                 "scratch_alloc_ms,bind_ms,gpu_ms,record_ms,submit_wait_ms,wall_ms,readback_ms\n";

    for (auto [rows,width] : {std::array{17u,48u}, std::array{257u,96u}, std::array{1024u,256u}}) {
        const std::size_t count = std::size_t(rows)*width, bytes = count*sizeof(float);
        const row_major_layout layout{rows,width}, weight_layout{width,width};
        std::vector<float> input(count), expected(count), actual(count);
        std::array<std::vector<float>,4> weights;
        for (auto& weight : weights) weight.resize(std::size_t(width)*width);
        // The two producer pairs implement a Hadamard transform and its
        // inverse with a cyclic output permutation. All intermediates are exact.
        for (unsigned c=0; c<width; ++c) {
            weights[0][std::size_t(c)*width+c] = 1.f;
            weights[1][std::size_t(c^1u)*width+c] = c%2 ? -1.f : 1.f;
            const unsigned d=(c+1)%width;
            weights[2][std::size_t(c)*width+d] = .5f;
            weights[3][std::size_t(c^1u)*width+d] = c%2 ? .5f : -.5f;
        }
        for (unsigned r=0; r<rows; ++r)
            for (unsigned c=0; c<width; ++c)
                input[std::size_t(r)*width+c] = float(int((r*97u+c*23u+7u)%101u)-50);

        auto source = device.allocate(bytes,memory::device);
        auto output = device.allocate(bytes,memory::device);
        std::array<Buffer,4> w{
            device.allocate(weights[0].size()*sizeof(float),memory::device),
            device.allocate(weights[1].size()*sizeof(float),memory::device),
            device.allocate(weights[2].size()*sizeof(float),memory::device),
            device.allocate(weights[3].size()*sizeof(float),memory::device)};
        auto upload = device.allocate(bytes,memory::upload);
        auto weight_upload = device.allocate(weights[0].size()*sizeof(float),memory::upload);
        auto readback = device.allocate(bytes,memory::readback);
        upload.write(std::as_bytes(std::span(input)));
        for (unsigned i=0; i<w.size(); ++i) {
            weight_upload.write(std::as_bytes(std::span(weights[i])));
            device.begin(); device.copy(weight_upload,w[i]); device.submit();
        }

        for (unsigned repeats : {1u,8u,32u}) {
            for (unsigned r=0; r<rows; ++r)
                for (unsigned c=0; c<width; ++c)
                    expected[std::size_t(r)*width+c] = input[std::size_t(r)*width+(c+width-repeats%width)%width];

            for (int sample=-1; sample<3; ++sample) for (unsigned slot=0; slot<4; ++slot) {
                const unsigned variant = (slot+unsigned(sample+1))%4;
                const bool reuse = variant&1u, prebound = variant&2u;
                const unsigned slots = reuse ? 3u : 5u;
                const std::vector<std::size_t> sizes(slots,bytes);
                const auto alloc_start = clock::now();
                auto scratch = device.allocate_group(sizes);
                const auto allocated = clock::now();
                auto& u = scratch[0]; auto& v = scratch[1]; auto& h = scratch[2];
                auto& p = scratch[reuse?0:3]; auto& q = scratch[reuse?1:4];
                Buffer* first_frontier[]{&u,&v};
                Buffer* second_frontier[]{&p,&q};

                const auto mat = [&](Buffer& b) { return gpu::matrix<float>(b,layout); };
                const auto weight = [&](unsigned i) { return gpu::matrix<float>(w[i],weight_layout); };
                const auto vec = [&](Buffer& b) { return gpu::view<float>(b,0,count); };
                const auto direct = [&](Buffer& x) {
                    gpu::gemm(device,gemm,mat(x),weight(0),mat(u));
                    gpu::gemm(device,gemm,mat(x),weight(1),mat(v));
                    device.prepare_reads(first_frontier);
                    gpu::axpby(device,combine,1.f,vec(u),1.f,vec(v),vec(h));
                    gpu::gemm(device,gemm,mat(h),weight(2),mat(p));
                    gpu::gemm(device,gemm,mat(h),weight(3),mat(q));
                    device.prepare_reads(second_frontier);
                    gpu::axpby(device,combine,1.f,vec(p),1.f,vec(q),vec(output));
                };
                std::optional<bound_program> program;
                const auto bind_start = clock::now();
                if (prebound) {
                    const gpu::dimensions dims{rows,width,width};
                    if (!gpu::valid_dispatch(dims,tile) || count>65535u*256)
                        throw std::invalid_argument("invalid execution plan extent");
                    const auto contraction = [&](Buffer& a, unsigned b, Buffer& c) {
                        const auto av=mat(a), bv=weight(b), cv=mat(c);
                        gpu::validate_matrix_indexing(av); gpu::validate_matrix_indexing(bv);
                        gpu::validate_matrix_indexing(cv);
                        return packet{&gemm.compact,{(width+tile-1)/tile,(rows+tile-1)/tile},
                                      {av.bytes(),bv.bytes()},{cv.bytes()},{rows,width,width,0}};
                    };
                    const auto add = [&](Buffer& a, Buffer& b, Buffer& c) {
                        return packet{&combine,{(static_cast<unsigned>(count)+255)/256},
                                      {vec(a).bytes(),vec(b).bytes()},{vec(c).bytes()},
                                      {static_cast<unsigned>(count),std::bit_cast<std::uint32_t>(1.f),
                                       std::bit_cast<std::uint32_t>(1.f),0}};
                    };
                    const auto bind = [&](Buffer& x) {
                        return std::array{contraction(x,0,u),contraction(x,1,v)};
                    };
                    program.emplace(bound_program{bind(source),bind(output),
                        {add(u,v,h),contraction(h,2,p),contraction(h,3,q),add(p,q,output)}});
                }
                const double bind_ms = prebound ? ms(clock::now()-bind_start) : 0.;
                const auto record = [&] {
                    if (program) {
                        const auto dispatch = [&](const packet& op) {
                            const auto& c=op.params;
                            device.dispatch(*op.pipeline,op.grid,op.reads,op.writes,{c[0],c[1],c[2],c[3]});
                        };
                        for (unsigned i=0; i<repeats; ++i) {
                            const auto& ops=i?program->repeat:program->first;
                            dispatch(ops[0]); dispatch(ops[1]); device.prepare_reads(first_frontier);
                            const auto& tail=program->tail;
                            dispatch(tail[0]); dispatch(tail[1]); dispatch(tail[2]);
                            device.prepare_reads(second_frontier); dispatch(tail[3]);
                        }
                    } else {
                        for (unsigned i=0; i<repeats; ++i) direct(i?output:source);
                    }
                };

                // Warm the same bindings and scratch with a different input.
                device.begin();
                gpu::fill32(device,fill,vec(source),37.f);
                device.submit();
                device.begin(true); record(); device.submit();
                device.begin(); device.copy(upload,source); device.submit();

                const auto started = clock::now();
                device.begin(true); record();
                const auto recorded = clock::now();
                device.submit();
                const auto completed = clock::now();
                const double gpu_ms = device.elapsed_ms();
                if (!(gpu_ms>0) || !std::isfinite(gpu_ms))
                    throw std::runtime_error("invalid execution plan timestamp");
                const auto read_started = clock::now();
                device.begin(); device.copy(output,readback); device.submit();
                readback.read(std::as_writable_bytes(std::span(actual)));
                const auto consumed = clock::now();
                if (actual!=expected) throw std::runtime_error("execution plan recurrence mismatch");
                if (sample>=0)
                    std::cout << "branched_contraction," << rows << ',' << width << ',' << repeats
                              << ',' << variant << ',' << sample << ',' << slots*bytes << ',' << 3*bytes
                              << ',' << ms(allocated-alloc_start) << ',' << bind_ms << ',' << gpu_ms
                              << ',' << ms(recorded-started) << ',' << ms(completed-recorded)
                              << ',' << ms(completed-started) << ',' << ms(consumed-read_started) << '\n';
            }
        }
    }
}
}
