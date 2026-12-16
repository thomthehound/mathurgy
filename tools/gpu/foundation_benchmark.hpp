#pragma once
#include <mathurgy/gpu/storage.hpp>
#include "cg_batch_fixture.hpp"
#include "indexed_cases.hpp"
#include "fourier_cases.hpp"
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/precision.hpp>
#include <mathurgy/gpu/complex.hpp>
#include <mathurgy/gpu/fourier.hpp>
#include <complex>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/index.hpp>
#include <mathurgy/gpu/block_csr.hpp>
#include <mathurgy/gpu/spatial.hpp>
#include <mathurgy/gpu/sliced_csr.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/sort.hpp>
#include <mathurgy/gpu/conjugate_gradient.hpp>
#include <mathurgy/gpu/direct_solve.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _WIN32
#include "spatial_clock.hpp"
#endif

namespace mathurgy::qualification {

template<class Device, class Record, class Verify>
void foundation_sample(Device& device,std::string_view operation,
                       unsigned rows,unsigned cols,unsigned inner,unsigned variant,int sample,
                       Record&& record,Verify&& verify,unsigned checkpoints=0) {
    using clock = std::chrono::steady_clock;
    const auto ms = [](auto duration) { return std::chrono::duration<double,std::milli>(duration).count(); };
    const auto start=clock::now();
    if (checkpoints) device.begin_trace(checkpoints);
    else device.begin(true);
    record();
    const auto recorded=clock::now();
    device.submit();
    const auto completed=clock::now();
    const double gpu_ms=device.elapsed_ms(), record_ms=ms(recorded-start),
                 submit_ms=ms(completed-recorded), wall_ms=ms(completed-start);
    if (!(gpu_ms>0 && record_ms>=0 && submit_ms>0 && wall_ms>0) ||
        !std::isfinite(gpu_ms) || !std::isfinite(wall_ms))
        throw std::runtime_error("invalid foundation benchmark timestamp");
    const unsigned iterations=verify();
    if (sample>=0)
        std::cout << operation << ',' << rows << ',' << cols << ',' << inner << ',' << variant
                  << ',' << sample << ',' << gpu_ms << ',' << record_ms << ','
                  << submit_ms << ',' << wall_ms << ',' << iterations << '\n';
}

template<class Device, class Prepare, class Record, class Verify>
void foundation_samples(Device& device, std::string_view operation,
                        unsigned rows, unsigned cols, unsigned inner, unsigned variant,
                        Prepare prepare, Record record, Verify verify) {
    for (int sample=-1; sample<3; ++sample) {
        prepare();
        foundation_sample(device,operation,rows,cols,inner,variant,sample,record,verify);
    }
}

template<class Device, class T>
auto foundation_upload(Device& device, const std::vector<T>& values) {
    auto upload=gpu::allocate<T>(device,values.size(),gpu::memory::upload);
    auto resident=gpu::allocate<T>(device,values.size(),gpu::memory::device);
    upload.write(values);
    device.begin();
    gpu::copy(device,upload.view(),resident.view());
    device.submit();
    return resident;
}

template<class Device, class Pipeline, class Output, class T, class Record>
void foundation_exact(Device& device, Pipeline& fill, std::string_view operation,
                      unsigned rows, unsigned cols, unsigned inner, unsigned variant,
                      Output& output, const std::vector<T>& expected, Record record,
                      T seed=(std::numeric_limits<T>::max)()) {
    auto readback=gpu::allocate<T>(device,expected.size(),gpu::memory::readback);
    std::vector<T> actual(expected.size());
    foundation_samples(device,operation,rows,cols,inner,variant,[&] {
        device.begin();
        gpu::fill32(device,fill,output.view(),seed);
        device.submit();
    },record,[&] {
        device.begin();
        gpu::copy(device,output.view(),readback.view());
        device.submit();
        readback.read(actual);
        if (actual!=expected) throw std::runtime_error("foundation numerical mismatch: "+std::string(operation));
        return 0u;
    });
}

}

#include "dense_benchmark.hpp"
#include "periodic_benchmark.hpp"
#include "attention_benchmark.hpp"
#include "graph_benchmark.hpp"
#include "nonlinear_benchmark.hpp"

namespace mathurgy::qualification {

template<class Device>
void benchmark_precision(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto ordinary=gpu::make_gemm_pipelines(device,shaders,fill);
    auto blocked=gpu::make_gemm_pipelines<64>(device,shaders,fill);
    auto compensated=device.create_pipeline(gpu::kernel::gemm_compensated,shaders);
    auto native=device.create_pipeline(gpu::kernel::gemm_fp64,shaders);
    std::cerr << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto shape:{std::array{64u,64u,257u},std::array{192u,128u,1024u},std::array{512u,512u,256u}})
        for (unsigned pattern:{0u,1u}) {
            const auto [m,n,k]=shape;
            std::vector<float> a(std::size_t(m)*k),b(std::size_t(k)*n);
            for (unsigned r=0;r<m;++r) for (unsigned i=0;i<k;++i) {
                if (pattern==0)
                    a[r*k+i]=float(int((r*123457u+i*456791u+11)%2097143u)-1048571)/1048576.f;
                else {
                    const std::array<float,5> terms{1.f,0x1p-25f,-1.f,1.f+0x1p-13f,-1.f};
                    a[r*k+i]=i<k-k%5?std::ldexp(terms[i%5],int(r%5)-2):0.f;
                }
            }
            for (unsigned i=0;i<k;++i) for (unsigned c=0;c<n;++c) {
                if (pattern==0)
                    b[i*n+c]=float(int((i*65713u+c*91381u+23)%2097131u)-1048565)/1048576.f;
                else
                    b[i*n+c]=std::ldexp(i%5==3?1.f-0x1p-13f:1.f,int(c%5)-2);
            }
            // Exact binary64 reference: pattern 0 has at most 1024
            // products of 20-bit integer numerators over 2^40.
            // Pattern 1 consists of complete dyadic cancellation blocks.
            std::vector<double> expected(std::size_t(m)*n),magnitude(expected.size());
            for (unsigned r=0;r<m;++r) for (unsigned i=0;i<k;++i)
                for (unsigned c=0;c<n;++c) {
                    const double p=double(a[r*k+i])*b[i*n+c];
                    expected[r*n+c]+=p;
                    magnitude[r*n+c]+=std::abs(p);
                }
            auto da=foundation_upload(device,a),db=foundation_upload(device,b);
            const std::vector<double> aw(a.begin(),a.end()),bw(b.begin(),b.end());
            auto wa=foundation_upload(device,aw),wb=foundation_upload(device,bw);
            const row_major_layout al{m,k},bl{k,n},cl{m,n};
            auto run=[&]<class T>(std::string_view operation,auto record,bool corrected) {
                const std::vector<T> seed(expected.size(),(std::numeric_limits<T>::max)());
                auto initial=foundation_upload(device,seed);
                auto output=gpu::allocate<T>(device,seed.size(),memory::device);
                auto readback=gpu::allocate<T>(device,seed.size(),memory::readback);
                std::vector<T> actual(seed.size());
                int sample=-1;
                foundation_samples(device,operation,m,n,k,pattern,[&] {
                    device.begin(); gpu::copy(device,initial.view(),output.view()); device.submit();
                },[&] { record(output.matrix(cl)); },[&] {
                    device.begin(); gpu::copy(device,output.view(),readback.view()); device.submit();
                    readback.read(actual);
                    double max_error=0.,error_sq=0.,reference_sq=0.,scaled_error=0.;
                    std::size_t rounded_matches=0;
                    for (std::size_t j=0;j<actual.size();++j) {
                        const double e=std::abs(double(actual[j])-expected[j]);
                        if constexpr (std::is_same_v<T,double>) {
                            if (actual[j]!=expected[j])
                                throw std::runtime_error("FP64 precision benchmark exact reference mismatch");
                        } else {
                            const double bound=corrected?6e-8*std::abs(expected[j])+3e-11*magnitude[j]:
                                2.*double(k)*std::numeric_limits<float>::epsilon()*magnitude[j];
                            if (!(e<=bound) || (corrected && pattern==1 && actual[j]!=static_cast<float>(expected[j])))
                                throw std::runtime_error("FP32 precision benchmark numerical mismatch");
                        }
                        max_error=std::max(max_error,e);
                        error_sq+=e*e; reference_sq+=expected[j]*expected[j];
                        if (magnitude[j]>0.) scaled_error=std::max(scaled_error,e/magnitude[j]);
                        if (actual[j]==static_cast<T>(expected[j])) ++rounded_matches;
                    }
                    std::cerr << "Precision accuracy," << operation << ',' << m << ',' << n << ',' << k
                              << ',' << pattern << ',' << sample++ << ',' << max_error << ','
                              << std::sqrt(error_sq/reference_sq) << ',' << scaled_error << ','
                              << rounded_matches << ',' << actual.size() << '\n';
                    return 0u;
                });
            };
            run.template operator()<float>("precision_fp32",[&](auto c) {
                gpu::gemm(device,ordinary,da.matrix(al),db.matrix(bl),c);
            },false);
            run.template operator()<float>("precision_fp32_blocked",[&](auto c) {
                gpu::gemm(device,blocked,da.matrix(al),db.matrix(bl),c);
            },false);
            run.template operator()<float>("precision_compensated",[&](auto c) {
                gpu::gemm_compensated(device,compensated,fill,da.matrix(al),db.matrix(bl),c);
            },true);
            run.template operator()<double>("precision_fp64",[&](auto c) {
                gpu::gemm(device,native,fill,wa.matrix(al),wb.matrix(bl),c);
            },false);
        }
}

template<class Device>
void benchmark_fourier(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto zero=device.create_pipeline(gpu::kernel::complex_zero,shaders);
    auto local=device.create_pipeline(gpu::kernel::fft_local,shaders);
    auto mixed=device.create_pipeline(gpu::kernel::fft_mixed,shaders);
    auto first=device.create_pipeline(gpu::kernel::fft_staged_first,shaders);
    auto second=device.create_pipeline(gpu::kernel::fft_staged_second,shaders);
    auto tiled_first=device.create_pipeline(gpu::kernel::fft_staged_tiled_first,shaders);
    auto tiled_second=device.create_pipeline(gpu::kernel::fft_staged_tiled_second,shaders);
    auto mixed_first=device.create_pipeline(gpu::kernel::fft_mixed_first,shaders);
    auto mixed_second=device.create_pipeline(gpu::kernel::fft_mixed_second,shaders);
    auto blue_local=device.create_pipeline(gpu::kernel::fft_bluestein_local,shaders);
    auto fused_prepare=device.create_pipeline(gpu::kernel::fft_bluestein_fused_prepare,shaders);
    auto fused_product=device.create_pipeline(gpu::kernel::fft_bluestein_fused_product,shaders);
    auto fused_finish=device.create_pipeline(gpu::kernel::fft_bluestein_fused_finish,shaders);
    auto fused_tiled_prepare=device.create_pipeline(gpu::kernel::fft_bluestein_fused_tiled_prepare,shaders);
    auto fused_tiled_product=device.create_pipeline(gpu::kernel::fft_bluestein_fused_tiled_product,shaders);
    auto fused_tiled_finish=device.create_pipeline(gpu::kernel::fft_bluestein_fused_tiled_finish,shaders);

    const auto run=[&](unsigned n,unsigned batches,bool radix2,bool mixed_local,bool blue,
                       std::initializer_list<gpu::fft_factors> pairs) {
        const row_major_layout layout{batches,n};
        const auto count=layout.span_size();
        std::vector<complex32> input(count);
        std::vector<std::complex<double>> expected(count);
        for (unsigned batch=0;batch<batches;++batch) {
            const unsigned positions[]{0u,n/3,n-1};
            const complex32 values[]{{1.f,float(int(batch%5)-2)/4.f},
                                     {-0.5f,0.25f},{0.125f,-0.75f}};
            for (unsigned j=0;j<3;++j)
                input[std::size_t(batch)*n+positions[j]]=values[j];
            for (unsigned k=0;k<n;++k) {
                std::complex<double> sum{};
                for (unsigned j=0;j<3;++j) {
                    const auto phase=(std::uint64_t(positions[j])*k)%n;
                    const double angle=-2*std::numbers::pi_v<double>*double(phase)/n;
                    sum+=std::complex<double>(values[j].real,values[j].imag)*
                         std::complex<double>(std::cos(angle),std::sin(angle));
                }
                expected[std::size_t(batch)*n+k]=sum;
            }
        }
        auto x=foundation_upload(device,input);
        auto y=gpu::allocate<complex32>(device,count,memory::device);
        auto readback=gpu::allocate<complex32>(device,count,memory::readback);
        std::vector<complex32> actual(count);
        const double bound=8e-6*(1+std::bit_width(n));
        const auto measure=[&](std::string_view op,unsigned geometry,auto record) {
            foundation_samples(device,op,n,batches,geometry,0,[&] {
                device.begin();
                gpu::detail::fill_words(device,zero,y.view().bytes(),static_cast<std::uint32_t>(count),
                    std::bit_cast<std::uint32_t>(-12345.f));
                device.submit();
            },record,[&] {
                device.begin(); gpu::copy(device,y.view(),readback.view()); device.submit();
                readback.read(actual);
                for (unsigned batch=0;batch<batches;++batch) {
                    double error_energy=0, energy=0;
                    for (unsigned k=0;k<n;++k) {
                        const auto i=std::size_t(batch)*n+k;
                        const auto error=std::abs(std::complex<double>(actual[i].real,actual[i].imag)-expected[i]);
                        if (!std::isfinite(error) || error>4*bound)
                            throw std::runtime_error("FFT benchmark spectrum mismatch");
                        error_energy+=error*error;
                        energy+=std::norm(expected[i]);
                    }
                    if (error_energy>bound*bound*energy)
                        throw std::runtime_error("FFT benchmark relative L2 mismatch");
                }
                return 0u;
            });
        };
        constexpr auto direction=fft_direction::forward;
        constexpr auto normalization=fft_normalization::none;
        if (radix2) {
            const radix2_fft_plan plan(n);
            auto roots=foundation_upload(device,plan.coefficients());
            if (n<=1024) {
                measure("fft_radix2_local",0,[&] {
                    gpu::fft_local(device,local,plan,roots.view(),x.matrix(layout),y.matrix(layout),
                                   direction,normalization);
                });
            }
            auto scratch=gpu::allocate<complex32>(device,count,memory::device);
            const auto factor=gpu::fft_staged_factors(plan).first;
            measure("fft_radix2_staged",factor,[&] {
                gpu::fft_staged(device,first,second,plan,roots.view(),x.matrix(layout),y.matrix(layout),
                    scratch.matrix(layout),direction,normalization);
            });
            measure("fft_radix2_tiled",factor,[&] {
                gpu::fft_staged<4>(device,tiled_first,tiled_second,plan,roots.view(),x.matrix(layout),y.matrix(layout),
                    scratch.matrix(layout),direction,normalization);
            });
        }
        if (mixed_local) {
            const mixed_radix_fft_plan plan(n);
            auto roots=foundation_upload(device,plan.coefficients());
            measure("fft_mixed_local",0,[&] {
                gpu::fft_local(device,mixed,plan,roots.view(),x.matrix(layout),y.matrix(layout),
                               direction,normalization);
            });
        }
        if (pairs.size()) {
            const staged_mixed_fft_plan initial(pairs.begin()->first,pairs.begin()->second);
            auto roots=foundation_upload(device,initial.coefficients());
            auto scratch=gpu::allocate<complex32>(device,count,memory::device);
            for (auto factors:pairs) {
                const staged_mixed_fft_plan plan(factors.first,factors.second);
                if (plan.length()!=n) throw std::invalid_argument("invalid benchmark factor pair");
                measure("fft_mixed_staged",factors.first,[&] {
                    gpu::fft_staged(device,mixed_first,mixed_second,plan,roots.view(),
                        x.matrix(layout),y.matrix(layout),scratch.matrix(layout),direction,normalization);
                });
            }
        }
        if (blue) {
            const bluestein_fft_plan plan(n);
            const auto convolution=plan.convolution_plan();
            const auto m=convolution.length();
            const bool staged=m>1024;
            const auto host_chirp=plan.coefficients();
            auto chirp=foundation_upload(device,host_chirp);
            auto roots=foundation_upload(device,convolution.coefficients());
            auto kernel=foundation_upload(device,plan.convolution_kernel(host_chirp));
            auto spectrum=gpu::allocate<complex32>(device,m,memory::device);
            const auto work_layout=gpu::fft_bluestein_workspace(plan,batches);
            auto work=gpu::allocate<complex32>(device,work_layout.span_size(),memory::device);
            auto scratch=gpu::allocate<complex32>(device,work_layout.span_size(),memory::device);
            device.begin();
            if (staged)
                gpu::fft_staged(device,first,second,convolution,roots.view(),kernel.matrix({1,m}),
                    spectrum.matrix({1,m}),scratch.matrix({1,m}),direction,normalization);
            else
                gpu::fft_local(device,local,convolution,roots.view(),kernel.matrix({1,m}),
                               spectrum.matrix({1,m}),direction,normalization);
            device.submit();
            measure("fft_bluestein_fused",m,[&] {
                gpu::fft_bluestein_fused(device,fused_prepare,fused_product,first,fused_finish,plan,
                    chirp.view(),roots.view(),spectrum.view(),x.matrix(layout),y.matrix(layout),
                    work.matrix(work_layout),scratch.matrix(work_layout),direction,normalization);
            });
            measure("fft_bluestein_fused_tiled",m,[&] {
                gpu::fft_bluestein_fused<4>(device,fused_tiled_prepare,fused_tiled_product,tiled_first,
                    fused_tiled_finish,plan,chirp.view(),roots.view(),spectrum.view(),x.matrix(layout),
                    y.matrix(layout),work.matrix(work_layout),scratch.matrix(work_layout),
                    direction,normalization);
            });
            if (!staged) {
                measure("fft_bluestein_local",m,[&] {
                    gpu::fft_bluestein_local(device,blue_local,plan,chirp.view(),roots.view(),
                        spectrum.view(),x.matrix(layout),y.matrix(layout),direction,normalization);
                });
            }
        }
    };
    for (unsigned n:{32u,256u,512u,1024u})
        for (unsigned batches:{1u,64u}) run(n,batches,true,true,true,{});
    for (unsigned n:{60u,125u,243u,625u,900u,1000u})
        for (unsigned batches:{1u,64u}) run(n,batches,false,true,true,{});
    for (unsigned batches:{1u,8u}) {
        run(2700,batches,false,false,true,{{45,60},{60,45}});
        run(10125,batches,false,false,true,{{81,125},{125,81}});
        run(96000,batches,false,false,true,{{256,375},{375,256}});
        run(2048,batches,true,false,false,{{32,64}});
        run(65536,batches,true,false,false,{{256,256}});
    }
    run(1000000,1,false,false,false,{{1000,1000}});
    run(1048576,1,true,false,false,{{1024,1024}});
    for (unsigned n:{127u,509u,521u,2053u,65521u})
        for (unsigned batches:{1u,8u}) run(n,batches,false,false,true,{});
    run(524287,1,false,false,true,{});
}

template<class Device>
void benchmark_real_fourier(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto zero=device.create_pipeline(gpu::kernel::complex_zero,shaders);
    auto local=device.create_pipeline(gpu::kernel::fft_local,shaders);
    auto mixed=device.create_pipeline(gpu::kernel::fft_mixed,shaders);
    auto mf=device.create_pipeline(gpu::kernel::fft_mixed_first,shaders);
    auto ms=device.create_pipeline(gpu::kernel::fft_mixed_second,shaders);
    auto first=device.create_pipeline(gpu::kernel::fft_staged_first,shaders);
    auto second=device.create_pipeline(gpu::kernel::fft_staged_second,shaders);
    auto tf=device.create_pipeline(gpu::kernel::fft_staged_tiled_first,shaders);
    auto rf=device.create_pipeline(gpu::kernel::fft_real_forward,shaders);
    auto ri=device.create_pipeline(gpu::kernel::fft_real_inverse,shaders);
    auto rff=device.create_pipeline(gpu::kernel::fft_real_staged_forward_first,shaders);
    auto rfs=device.create_pipeline(gpu::kernel::fft_real_staged_forward_second,shaders);
    auto rif=device.create_pipeline(gpu::kernel::fft_real_staged_inverse_first,shaders);
    auto ris=device.create_pipeline(gpu::kernel::fft_real_staged_inverse_second,shaders);
    auto of=device.create_pipeline(gpu::kernel::fft_real_odd_forward_first,shaders);
    auto os=device.create_pipeline(gpu::kernel::fft_real_odd_forward_second,shaders);
    auto oi=device.create_pipeline(gpu::kernel::fft_real_odd_inverse_first,shaders);
    auto ot=device.create_pipeline(gpu::kernel::fft_real_odd_inverse_second,shaders);
    auto reconstruct=device.create_pipeline(gpu::kernel::fft_real_reconstruct,shaders);
    auto bl=device.create_pipeline(gpu::kernel::fft_bluestein_local,shaders);
    auto bp=device.create_pipeline(gpu::kernel::fft_bluestein_fused_prepare,shaders);
    auto bm=device.create_pipeline(gpu::kernel::fft_bluestein_fused_product,shaders);
    auto be=device.create_pipeline(gpu::kernel::fft_bluestein_fused_finish,shaders);
    auto tm=device.create_pipeline(gpu::kernel::fft_bluestein_fused_tiled_product,shaders);
    auto te=device.create_pipeline(gpu::kernel::fft_bluestein_fused_tiled_finish,shaders);
    auto blf=device.create_pipeline(gpu::kernel::fft_real_bluestein_local_forward,shaders);
    auto bli=device.create_pipeline(gpu::kernel::fft_real_bluestein_local_inverse,shaders);
    auto bff=device.create_pipeline(gpu::kernel::fft_real_bluestein_forward_prepare,shaders);
    auto bfs=device.create_pipeline(gpu::kernel::fft_real_bluestein_forward_finish,shaders);
    auto bif=device.create_pipeline(gpu::kernel::fft_real_bluestein_inverse_prepare,shaders);
    auto bis=device.create_pipeline(gpu::kernel::fft_real_bluestein_inverse_finish,shaders);
    auto plf=device.create_pipeline(gpu::kernel::fft_packed_bluestein_local_forward,shaders);
    auto pli=device.create_pipeline(gpu::kernel::fft_packed_bluestein_local_inverse,shaders);
    auto pff=device.create_pipeline(gpu::kernel::fft_packed_bluestein_forward_prepare,shaders);
    auto pif=device.create_pipeline(gpu::kernel::fft_packed_bluestein_inverse_prepare,shaders);
    auto pis=device.create_pipeline(gpu::kernel::fft_packed_bluestein_inverse_finish,shaders);
    auto ptf=device.create_pipeline(gpu::kernel::fft_packed_bluestein_tiled_forward_prepare,shaders);
    auto pti=device.create_pipeline(gpu::kernel::fft_packed_bluestein_tiled_inverse_prepare,shaders);
    auto pts=device.create_pipeline(gpu::kernel::fft_packed_bluestein_tiled_inverse_finish,shaders);
    constexpr auto fwd=fft_direction::forward, inv=fft_direction::inverse;
    constexpr auto unscaled=fft_normalization::none, normalized=fft_normalization::by_length;
    const auto wide=[](auto z) -> std::complex<double> {
        if constexpr (std::is_same_v<decltype(z),complex32>) return {z.real,z.imag};
        else return {double(z),0.0};
    };
    // Generation and upload are part of the preparation sample, not
    // resident execution. Allocation and readback verification are outside.
    const auto prepare_roots=[&](const auto& plan,std::string_view op,unsigned geometry,bool measure) {
        if (!measure) return foundation_upload(device,plan.coefficients());
        const auto expected=plan.coefficients();
        auto upload=gpu::allocate<complex32>(device,expected.size(),memory::upload);
        auto resident=gpu::allocate<complex32>(device,expected.size(),memory::device);
        auto readback=gpu::allocate<complex32>(device,expected.size(),memory::readback);
        std::vector<complex32> actual(expected.size());
        foundation_samples(device,op,plan.length(),1,geometry,0,[]{},[&] {
            upload.write(plan.coefficients());
            gpu::copy(device,upload.view(),resident.view());
        },[&] {
            device.begin(); gpu::copy(device,resident.view(),readback.view()); device.submit();
            readback.read(actual);
            if (actual!=expected) throw std::runtime_error("Fourier coefficient preparation mismatch");
            return 0u;
        });
        return resident;
    };
    // Geometry: full complex first factor for smooth staging; zero for
    // local and Bluestein cases. The packed factor pair is explicit.
    const auto run=[&](unsigned n,unsigned batches,gpu::fft_factors full,gpu::fft_factors packed,bool blue) {
        const unsigned bins=n/2+1;
        const row_major_layout rl{batches,n}, hl{batches,bins};
        std::vector<float> signal(rl.span_size());
        std::vector<complex32> complex_signal(signal.size()), full_spectrum(signal.size()), half_spectrum(hl.span_size());
        for (unsigned batch=0;batch<batches;++batch) {
            const unsigned positions[]{0u,n/3,n-1};
            const float amplitudes[]{1.f+float(batch%5)/4.f,-0.5f,0.125f};
            for (unsigned j=0;j<3;++j) {
                const auto i=std::size_t(batch)*n+positions[j];
                signal[i]=amplitudes[j]; complex_signal[i]={amplitudes[j],0.f};
            }
            for (unsigned k=0;k<n;++k) {
                std::complex<double> z{};
                for (unsigned j=0;j<3;++j) {
                    const auto phase=(std::uint64_t(positions[j])*k)%n;
                    const double angle=-2*std::numbers::pi_v<double>*double(phase)/n;
                    z+=double(amplitudes[j])*std::complex<double>(std::cos(angle),std::sin(angle));
                }
                const complex32 v{float(z.real()),k==0 || (n%2==0 && k==n/2)?0.f:float(z.imag())};
                full_spectrum[std::size_t(batch)*n+k]=v;
                if (k<bins) half_spectrum[std::size_t(batch)*bins+k]=v;
            }
        }
        auto x=foundation_upload(device,signal);
        auto h=foundation_upload(device,half_spectrum);
        auto cx=foundation_upload(device,complex_signal), ch=foundation_upload(device,full_spectrum);
        auto y=gpu::allocate<complex32>(device,half_spectrum.size(),memory::device);
        auto z=gpu::allocate<float>(device,signal.size(),memory::device);
        auto cy=gpu::allocate<complex32>(device,complex_signal.size(),memory::device);
        const double bound=8e-6*(1+std::bit_width(n));
        const auto measure=[&](std::string_view op,unsigned geometry,unsigned direction,auto& output,
                               const auto& expected,auto record) {
            using T=typename std::remove_cvref_t<decltype(expected)>::value_type;
            auto readback=gpu::allocate<T>(device,expected.size(),memory::readback);
            std::vector<T> actual(expected.size());
            const auto columns=expected.size()/batches;
            foundation_samples(device,op,n,batches,geometry,direction,[&] {
                device.begin();
                gpu::detail::fill_words(device,std::is_same_v<T,complex32>?zero:fill,output.view().bytes(),
                    static_cast<std::uint32_t>(expected.size()),std::bit_cast<std::uint32_t>(-12345.f));
                device.submit();
            },record,[&] {
                device.begin(); gpu::copy(device,output.view(),readback.view()); device.submit();
                readback.read(actual);
                for (unsigned batch=0;batch<batches;++batch) {
                    double error_energy=0, energy=0;
                    for (std::size_t k=0;k<columns;++k) {
                        const auto i=std::size_t(batch)*columns+k;
                        const auto v=wide(expected[i]);
                        const auto error=std::abs(wide(actual[i])-v);
                        if (!std::isfinite(error) || error>4*bound)
                            throw std::runtime_error("real Fourier benchmark mismatch");
                        error_energy+=error*error; energy+=std::norm(v);
                    }
                    if (error_energy>bound*bound*energy)
                        throw std::runtime_error("real Fourier benchmark relative L2 mismatch");
                }
                return 0u;
            });
        };
        const auto complex_pair=[&](std::string_view op,unsigned geometry,auto record) {
            measure(op,geometry,0,cy,full_spectrum,[&] { record(cx.matrix(rl),cy.matrix(rl),fwd,unscaled); });
            measure(op,geometry,1,cy,complex_signal,[&] { record(ch.matrix(rl),cy.matrix(rl),inv,normalized); });
        };
        const auto real_pair=[&](std::string_view op,unsigned geometry,auto forward,auto inverse) {
            measure(op,geometry,0,y,half_spectrum,[&] { forward(x.matrix(rl),y.matrix(hl)); });
            measure(op,geometry,1,z,signal,[&] { inverse(h.matrix(hl),z.matrix(rl)); });
        };
        if (!blue && !full.first) {
            const mixed_radix_fft_plan cp(n);
            const real_fft_plan rp(n);
            // Identical full-circle root representation serves both.
            auto roots=prepare_roots(cp,"fft_prepare_full_roots",0,batches==1);
            complex_pair("realbench_complex_local",0,[&](auto in,auto out,auto d,auto norm) {
                gpu::fft_local(device,mixed,cp,roots.view(),in,out,d,norm);
            });
            real_pair("realbench_real_local",0,[&](auto in,auto out) {
                gpu::rfft_local(device,rf,rp,roots.view(),in,out,unscaled);
            },[&](auto in,auto out) { gpu::irfft_local(device,ri,rp,roots.view(),in,out,normalized); });
        } else if (!blue) {
            const staged_mixed_fft_plan cp(full.first,full.second);
            auto roots=prepare_roots(cp,"fft_prepare_full_roots",full.first,batches==1);
            auto scratch=gpu::allocate<complex32>(device,rl.span_size(),memory::device);
            complex_pair("realbench_complex_staged",full.first,[&](auto in,auto out,auto d,auto norm) {
                gpu::fft_staged(device,mf,ms,cp,roots.view(),in,out,scratch.matrix(rl),d,norm);
            });
            if (packed.first) {
                const staged_real_fft_plan rp(packed.first,packed.second);
                const auto w=gpu::fft_staged_workspace(rp,batches);
                auto a=gpu::allocate<complex32>(device,w.span_size(),memory::device);
                auto b=gpu::allocate<complex32>(device,w.span_size(),memory::device);
                real_pair("realbench_real_staged",packed.first,[&](auto in,auto out) {
                    gpu::rfft_staged(device,rff,rfs,reconstruct,rp,roots.view(),in,out,a.matrix(w),b.matrix(w),unscaled);
                },[&](auto in,auto out) { gpu::irfft_staged(device,rif,ris,rp,roots.view(),in,out,a.matrix(w),normalized); });
            } else {
                real_pair("realbench_real_odd",full.first,[&](auto in,auto out) {
                    gpu::fft_real_staged(device,of,os,cp,roots.view(),in,out,scratch.matrix(rl),unscaled);
                },[&](auto in,auto out) {
                    gpu::fft_real_staged(device,oi,ot,cp,roots.view(),in,out,scratch.matrix(rl),normalized);
                });
            }
        } else {
            const auto convolution=[&](const auto& plan,std::string_view prep,auto record) {
                const auto conv=plan.convolution_plan();
                const auto m=conv.length();
                const auto w=gpu::fft_bluestein_workspace(plan,batches);
                auto work=gpu::allocate<complex32>(device,w.span_size(),memory::device);
                auto scratch=gpu::allocate<complex32>(device,w.span_size(),memory::device);
                auto coeff=gpu::allocate<complex32>(device,plan.coefficient_count(),memory::device);
                auto roots=gpu::allocate<complex32>(device,conv.coefficient_count(),memory::device);
                auto kernel=gpu::allocate<complex32>(device,m,memory::device);
                auto spectrum=gpu::allocate<complex32>(device,m,memory::device);
                auto hc=gpu::allocate<complex32>(device,plan.coefficient_count(),memory::upload);
                auto hr=gpu::allocate<complex32>(device,conv.coefficient_count(),memory::upload);
                auto hk=gpu::allocate<complex32>(device,m,memory::upload);
                const auto prepare=[&] {
                    const auto table=plan.coefficients();
                    hc.write(table); hr.write(conv.coefficients()); hk.write(plan.convolution_kernel(table));
                    gpu::copy(device,hc.view(),coeff.view()); gpu::copy(device,hr.view(),roots.view());
                    gpu::copy(device,hk.view(),kernel.view());
                    if (m<=1024)
                        gpu::fft_local(device,local,conv,roots.view(),kernel.matrix({1,m}),spectrum.matrix({1,m}),fwd,unscaled);
                    else
                        gpu::fft_staged(device,first,second,conv,roots.view(),kernel.matrix({1,m}),
                            spectrum.matrix({1,m}),scratch.matrix({1,m}),fwd,unscaled);
                };
                if (batches==1) {
                    const auto table=plan.coefficients(), kernel_host=plan.convolution_kernel(table);
                    const auto root_host=conv.coefficients();
                    auto rc=gpu::allocate<complex32>(device,table.size(),memory::readback);
                    auto rr=gpu::allocate<complex32>(device,root_host.size(),memory::readback);
                    auto rs=gpu::allocate<complex32>(device,m,memory::readback);
                    std::vector<complex32> actual(m), ac(table.size()), ar(root_host.size());
                    const unsigned indices[]{0u,1u,m/7,m/2,m-1};
                    std::array<std::complex<double>,5> expected{};
                    double energy=0, magnitude=0;
                    for (unsigned j=0;j<m;++j) {
                        const auto v=wide(kernel_host[j]);
                        energy+=std::norm(v); magnitude+=std::abs(v);
                    }
                    for (unsigned k=0;k<expected.size();++k)
                        for (unsigned j=0;j<m;++j) {
                            const auto phase=(std::uint64_t(indices[k])*j)%m;
                            const double angle=-2*std::numbers::pi_v<double>*double(phase)/m;
                            expected[k]+=wide(kernel_host[j])*std::complex<double>(std::cos(angle),std::sin(angle));
                        }
                    foundation_samples(device,prep,n,1,m,0,[]{},prepare,[&] {
                        device.begin(); gpu::copy(device,coeff.view(),rc.view()); gpu::copy(device,roots.view(),rr.view());
                        gpu::copy(device,spectrum.view(),rs.view()); device.submit();
                        rc.read(ac); rr.read(ar); rs.read(actual);
                        if (ac!=table || ar!=root_host) throw std::runtime_error("Bluestein coefficient preparation mismatch");
                        double spectral_energy=0;
                        for (auto v:actual) spectral_energy+=std::norm(wide(v));
                        if (!std::isfinite(spectral_energy) || std::abs(spectral_energy-energy*m)>bound*energy*m)
                            throw std::runtime_error("Bluestein preparation Parseval mismatch");
                        for (unsigned k=0;k<expected.size();++k)
                            if (std::abs(wide(actual[indices[k]])-expected[k])>bound*magnitude)
                                throw std::runtime_error("Bluestein preparation spectrum mismatch");
                        return 0u;
                    });
                } else {
                    device.begin(); prepare(); device.submit();
                }
                record(m,coeff.view(),roots.view(),spectrum.view(),work.matrix(w),scratch.matrix(w));
            };
            const bluestein_fft_plan cp(n);
            convolution(cp,"fft_prepare_bluestein",[&](auto m,auto c,auto r,auto k,auto w,auto t) {
                if (m<=1024) {
                    complex_pair("realbench_complex_blue_local",m,[&](auto in,auto out,auto d,auto norm) {
                        gpu::fft_bluestein_local(device,bl,cp,c,r,k,in,out,d,norm);
                    });
                    real_pair("realbench_real_blue_local",m,[&](auto in,auto out) {
                        gpu::fft_bluestein_local(device,blf,cp,c,r,k,in,out,fwd,unscaled);
                    },[&](auto in,auto out) { gpu::fft_bluestein_local(device,bli,cp,c,r,k,in,out,inv,normalized); });
                }
                complex_pair("realbench_complex_blue_staged",m,[&](auto in,auto out,auto d,auto norm) {
                    gpu::fft_bluestein_fused(device,bp,bm,first,be,cp,c,r,k,in,out,w,t,d,norm);
                });
                real_pair("realbench_real_blue_staged",m,[&](auto in,auto out) {
                    gpu::fft_bluestein_fused(device,bff,bm,first,bfs,cp,c,r,k,in,out,w,t,fwd,unscaled);
                },[&](auto in,auto out) {
                    gpu::fft_bluestein_fused(device,bif,bm,first,bis,cp,c,r,k,in,out,w,t,inv,normalized);
                });
            });
            if (n%2==0) {
                const packed_real_bluestein_plan rp(n);
                convolution(rp,"fft_prepare_packed_blue",[&](auto m,auto c,auto r,auto k,auto w,auto t) {
                    if (m<=1024)
                        real_pair("realbench_packed_blue_local",m,[&](auto in,auto out) {
                            gpu::fft_bluestein_local(device,plf,rp,c,r,k,in,out,unscaled);
                        },[&](auto in,auto out) { gpu::fft_bluestein_local(device,pli,rp,c,r,k,in,out,normalized); });
                    real_pair("realbench_packed_blue_staged",m,[&](auto in,auto out) {
                        gpu::fft_bluestein_packed(device,pff,bm,first,be,reconstruct,rp,c,r,k,in,out,w,t,unscaled);
                    },[&](auto in,auto out) {
                        gpu::fft_bluestein_packed(device,pif,bm,first,pis,reconstruct,rp,c,r,k,in,out,w,t,normalized);
                    });
                    real_pair("realbench_packed_blue_tiled",m,[&](auto in,auto out) {
                        gpu::fft_bluestein_packed<4>(device,ptf,tm,tf,te,reconstruct,rp,c,r,k,in,out,w,t,unscaled);
                    },[&](auto in,auto out) {
                        gpu::fft_bluestein_packed<4>(device,pti,tm,tf,pts,reconstruct,rp,c,r,k,in,out,w,t,normalized);
                    });
                });
            }
        }
    };
    for (unsigned n:{60u,256u,625u,1000u})
        for (unsigned batches:{1u,64u}) run(n,batches,{0,0},{0,0},false);
    for (unsigned batches:{1u,8u}) {
        run(5400,batches,{60,90},{45,60},false);
        run(65536,batches,{256,256},{128,256},false);
        run(192000,batches,{384,500},{256,375},false);
        run(3375,batches,{45,75},{0,0},false);
        run(10125,batches,{81,125},{0,0},false);
        for (unsigned n:{127u,254u,509u,521u,1018u,1034u,4106u,65521u,131042u})
            run(n,batches,{0,0},{0,0},true);
    }
    run(524286,1,{0,0},{0,0},true);
    run(524287,1,{0,0},{0,0},true);
}

inline constexpr fourier_grid_case nd_fourier_cases[]{
    {1,16,32,1},{1,16,32,64},{1,60,125,1},{1,60,125,8},
    {1,256,256,1},{1,256,256,8},{1,1000,1024,1},
    {8,12,15,1},{8,12,15,8},{32,40,60,1},{32,40,60,8},
    {64,64,64,1},{64,64,64,4},{96,100,120,1},{96,100,120,2},{128,128,128,1}
};

template<class Device>
void benchmark_nd_fourier(Device& device, const std::filesystem::path& shaders) {
    const auto run=[&](std::string_view op,fourier_grid_case grid,unsigned schedule,unsigned direction,
                       auto prepare,auto record,auto verify) {
        foundation_samples(device,op,grid.nz,grid.ny,grid.nx,8*grid.batches+4*direction+schedule,
                           prepare,record,verify);
    };
    exercise_fourier_nd<complex32>(device,shaders,nd_fourier_cases,run);
    exercise_fourier_nd<float>(device,shaders,nd_fourier_cases,run);
}

template<class Device>
void benchmark_periodic_poisson(Device& device,const std::filesystem::path& shaders) {
    constexpr double periods[]{2.0,3.5,7.0};
    constexpr unsigned schedules[]{0,1,2,3};
    for (const auto grid:nd_fourier_cases) {
        const unsigned lengths[]{grid.nx,grid.ny,grid.nz};
        const unsigned rank=grid.nz==1?2:3;
        exercise_periodic_poisson(device,shaders,std::span(lengths).first(rank),
            std::span(periods).first(rank),std::span(schedules).first(grid.nz==1?2:4),grid.batches,
            [&](unsigned schedule,auto prepare_source,auto prepare,auto record,auto verify) {
                prepare_source(0);
                foundation_samples(device,"periodic_poisson",grid.nz,grid.ny,grid.nx,
                    4*grid.batches+schedule,prepare,record,verify);
            });
    }
}

// Mirror the queue order around a bare-device control.
inline constexpr std::array spatial_queue_modes{L"device",L"queue",L"queue-direct",L"queue-copy",
    L"device",L"queue-copy",L"queue-direct",L"queue",L"device"};
inline constexpr std::array spatial_lifetime_modes{L"device",L"queue",L"queue",L"device"};
inline constexpr std::array spatial_release_modes{L"device-split",L"queue-split",L"queue-split",L"device-split"};

// Match output semantics across boundary and quantization schedules.
// Resident coefficient/input preparation and allocation are outside timing.
template<class Device>
void benchmark_spatial(Device& device,const std::filesystem::path& shaders,std::string_view study,
                       const std::function<std::chrono::steady_clock::duration(unsigned)>& prime = {},
                       const std::function<void()>& release = {},
                       const std::function<void()>& advance = {},
                       std::ostream* timeline = nullptr) {
    const bool regime=study!="spatial";
    const bool transition=study=="spatial-transition-direct" || study=="spatial-transition-tiled";
    using gpu::memory;
    using enum field_boundary;
    auto direct=device.create_pipeline(gpu::kernel::spatial_contract,shaders);
    auto tiled=device.create_pipeline(gpu::kernel::spatial_contract_tiled,shaders);
    auto halo=device.create_pipeline(gpu::kernel::materialize_halo,shaders);
    auto integer=device.create_pipeline(gpu::kernel::spatial_contract_i8,shaders);
    auto quant=device.create_pipeline(gpu::kernel::requantize_i8,shaders);
    auto fused=device.create_pipeline(gpu::kernel::spatial_contract_requantize_i8,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    constexpr unsigned channels=16;
    constexpr std::uint32_t multiplier=3,shift=6;
    const auto pack=[](const std::vector<float>& codes) {
        std::vector<std::uint32_t> words((codes.size()+3)/4);
        for (std::size_t i=0;i<codes.size();++i)
            words[i/4]|=(static_cast<std::uint32_t>(static_cast<int>(codes[i]))&255u)<<(8*(i%4));
        return words;
    };
    for (auto shape:{std::array{63u,47u},std::array{256u,192u}}) {
        const auto [nx,ny]=shape;
        if (regime && nx!=256) continue;
        const field_layout a{{nx,ny,channels},nx,std::size_t(nx)*ny};
        const field_layout h{{nx+2,ny+2,channels},nx+2,std::size_t(nx+2)*(ny+2)};
        const unsigned words=(nx+3)/4;
        const field_layout packed{{words,ny,channels},words,std::size_t(words)*ny};
        std::vector<float> source(a.span_size());
        for (std::size_t i=0;i<source.size();++i)
            source[i]=static_cast<float>(int((i*37+i/17)%63)-31);
        auto df=foundation_upload(device,source);
        auto di=foundation_upload(device,pack(source));
        auto out=gpu::allocate<float>(device,a.span_size(),memory::device);
        auto dh=gpu::allocate<float>(device,h.span_size(),memory::device);
        auto accum=gpu::allocate<std::int32_t>(device,a.span_size(),memory::device);
        auto narrow=gpu::allocate<std::uint32_t>(device,packed.span_size(),memory::device);
        const auto src=gpu::field(df.view(),a),dst=gpu::field(out.view(),a),hv=gpu::field(dh.view(),h);
        const auto ai=gpu::field(accum.view(),a);
        const auto qi=gpu::field(narrow.view(),packed);
        for (unsigned groups:{1u,4u,16u}) {
            if (regime && groups!=1) continue;
            const unsigned local=channels/groups,inner=local*9;
            const row_major_layout wl{channels,inner};
            std::vector<float> weights(wl.span_size());
            for (std::size_t i=0;i<weights.size();++i)
                weights[i]=static_cast<float>(int((i*13+i/7)%17)-8);
            auto wf=foundation_upload(device,weights);
            auto wi=foundation_upload(device,pack(weights));
            for (unsigned boundary:{0u,1u}) {
                if (regime && boundary!=0) continue;
                const std::array edges{boundary?periodic:zero,boundary?periodic:zero};
                const gpu::spatial_window window{{3,3},{1,1},{1,1},{1,1},edges,groups};
                const gpu::spatial_window interior{{3,3},{1,1},{1,1},{0,0},{zero,zero},groups};
                const unsigned variant=groups*2+boundary;
                const auto sample=[&](int x,int y,unsigned c) -> int {
                    const int w=static_cast<int>(nx),hh=static_cast<int>(ny);
                    if (boundary) { x=(x+w)%w; y=(y+hh)%hh; }
                    if (x<0 || y<0 || x>=w || y>=hh) return 0;
                    return static_cast<int>(source[c*a.plane_stride+std::size_t(y)*nx+std::size_t(x)]);
                };
                std::vector<float> expected_halo(h.span_size()),expected(a.span_size());
                std::vector<std::int32_t> exact(a.span_size());
                std::vector<std::uint32_t> expected_quant(packed.span_size());
                for (unsigned c=0;c<channels;++c) for (unsigned y=0;y<ny+2;++y)
                    for (unsigned x=0;x<nx+2;++x)
                        expected_halo[c*h.plane_stride+std::size_t(y)*h.row_stride+x]=
                            static_cast<float>(sample(int(x)-1,int(y)-1,c));
                for (unsigned c=0;c<channels;++c) for (unsigned y=0;y<ny;++y)
                    for (unsigned x=0;x<nx;++x) {
                        std::int64_t sum=0;
                        for (unsigned i=0;i<local;++i) for (unsigned j=0;j<3;++j)
                            for (unsigned k=0;k<3;++k)
                                sum+=std::int64_t(sample(int(x)+int(k)-1,int(y)+int(j)-1,
                                    (c/local)*local+i))*static_cast<int>(weights[c*inner+(i*3+j)*3+k]);
                        const auto p=c*a.plane_stride+std::size_t(y)*nx+x;
                        exact[p]=static_cast<std::int32_t>(sum);
                        expected[p]=static_cast<float>(sum);
                        const auto product=sum*multiplier;
                        const std::int64_t divisor=std::int64_t(1)<<shift;
                        auto q=product/divisor;
                        const auto r=std::abs(product%divisor);
                        if (2*r>divisor || (2*r==divisor && q%2!=0)) q+=product<0?-1:1;
                        const auto code=static_cast<std::uint32_t>(std::clamp(q,std::int64_t(-128),std::int64_t(127)))&255u;
                        expected_quant[c*packed.plane_stride+std::size_t(y)*words+x/4]|=code<<(8*(x%4));
                    }
                if (regime) {
                    auto preceding=gpu::allocate<float>(device,a.span_size(),memory::device);
                    const auto pre_dst=gpu::field(preceding.view(),a);
                    auto readback=gpu::allocate<float>(device,a.span_size(),memory::readback);
                    std::vector<float> actual(expected.size());
#ifdef _WIN32
                    if (timeline) {
                        constexpr unsigned dispatches=8;
                        const auto frequency=qpc_frequency();
                        *timeline << std::setprecision(std::numeric_limits<double>::max_digits10)
                                  << "qpc_hz,sequence,begin_qpc,submit_qpc,complete_qpc,verified_qpc,dispatches,gpu_ms\n";
                        const auto deadline=qpc_now()+30*frequency;
                        unsigned sequence=0;
                        do {
                            device.begin(); gpu::fill32(device,fill,out.view(),-12345.f); device.submit();
                            const auto begin=qpc_now();
                            device.begin(true);
                            for (unsigned i=0;i<dispatches;++i)
                                gpu::spatial_contract(device,direct,src,wf.matrix(wl),dst,window);
                            const auto submit=qpc_now();
                            device.submit();
                            const auto complete=qpc_now();
                            const double gpu_ms=device.elapsed_ms();
                            if (!(gpu_ms>0) || !std::isfinite(gpu_ms))
                                throw std::runtime_error("invalid spatial timeline timestamp");
                            device.begin(); gpu::copy(device,out.view(),readback.view());
                            device.submit(); readback.read(actual);
                            if (actual!=expected)
                                throw std::runtime_error("spatial timeline reference mismatch");
                            const auto verified=qpc_now();
                            *timeline << frequency << ',' << sequence++ << ',' << begin << ',' << submit
                                      << ',' << complete << ',' << verified << ',' << dispatches << ',' << gpu_ms << '\n';
                        } while (qpc_now()<deadline);
                        timeline->flush();
                        return;
                    }
#endif
                    if (study=="spatial-recovery" || study=="spatial-recovery-minimal" ||
                        study=="spatial-recovery-context" || study=="spatial-recovery-queues" ||
                        study=="spatial-recovery-lifetime" || study=="spatial-recovery-release") {
                        if (!prime) throw std::invalid_argument("spatial recovery requires D3D12 intervention");
                        const auto operation=study=="spatial-recovery"?"spatial_recovery_probe":
                            study=="spatial-recovery-minimal"?"spatial_recovery_minimal_probe":
                            study=="spatial-recovery-context"?"spatial_recovery_context_probe":
                            study=="spatial-recovery-queues"?"spatial_recovery_queues_probe":
                            study=="spatial-recovery-lifetime"?"spatial_recovery_lifetime_probe":"spatial_recovery_release_probe";
                        const auto probe=[&](unsigned phase) {
                            for (int sample=0;sample<3;++sample) {
                                device.begin(); gpu::fill32(device,fill,out.view(),-12345.f); device.submit();
                                foundation_sample(device,operation,
                                    ny,nx,channels,phase,sample,[&] {
                                    gpu::spatial_contract(device,direct,src,wf.matrix(wl),dst,window);
                                },[&] {
                                    device.begin(); gpu::copy(device,out.view(),readback.view());
                                    device.submit(); readback.read(actual);
                                    if (actual!=expected) throw std::runtime_error("spatial recovery reference mismatch");
                                    return 0u;
                                });
                            }
                        };
                        if (study=="spatial-recovery-release") {
                            if (!release || !advance) throw std::invalid_argument("spatial release requires staged intervention");
                            for (unsigned cycle=0;cycle<spatial_release_modes.size();++cycle) {
                                const auto phase=9*cycle;
                                std::this_thread::sleep_for(std::chrono::seconds(5));
                                probe(phase);
                                prime(cycle);
                                probe(phase+1);
                                std::this_thread::sleep_for(std::chrono::seconds(1));
                                probe(phase+2);
                                advance();
                                probe(phase+3);
                                std::this_thread::sleep_for(std::chrono::seconds(1));
                                probe(phase+4);
                                advance();
                                probe(phase+5);
                                std::this_thread::sleep_for(std::chrono::seconds(1));
                                probe(phase+6);
                                release();
                                probe(phase+7);
                                std::this_thread::sleep_for(std::chrono::seconds(1));
                                probe(phase+8);
                            }
                            return;
                        }
                        if (study=="spatial-recovery-lifetime") {
                            if (!release) throw std::invalid_argument("spatial lifetime requires release");
                            for (unsigned cycle=0;cycle<spatial_lifetime_modes.size();++cycle) {
                                const auto phase=6*cycle;
                                std::this_thread::sleep_for(std::chrono::seconds(5));
                                probe(phase);
                                prime(cycle);
                                probe(phase+1);
                                std::this_thread::sleep_for(std::chrono::seconds(1));
                                probe(phase+2);
                                std::this_thread::sleep_for(std::chrono::seconds(5));
                                probe(phase+3);
                                release();
                                probe(phase+4);
                                std::this_thread::sleep_for(std::chrono::seconds(1));
                                probe(phase+5);
                            }
                            return;
                        }
                        if (study!="spatial-recovery") {
                            const auto cycles=study=="spatial-recovery-queues"?spatial_queue_modes.size():
                                study=="spatial-recovery-context"?6u:5u;
                            for (unsigned cycle=0;cycle<cycles;++cycle) {
                                std::this_thread::sleep_for(std::chrono::seconds(5));
                                probe(2*cycle);
                                prime(cycle);
                                probe(2*cycle+1);
                            }
                            return;
                        }
                        std::this_thread::sleep_for(std::chrono::seconds(5));
                        probe(0);
                        for (unsigned cycle=0;cycle<2;++cycle) {
                            const unsigned phase=1+4*cycle;
                            const auto duration=prime(cycle);
                            probe(phase);
                            std::this_thread::sleep_for(std::chrono::seconds(1));
                            probe(phase+1);
                            std::this_thread::sleep_for(std::chrono::seconds(5));
                            probe(phase+2);
                            std::this_thread::sleep_for(duration);
                            probe(phase+3);
                        }
                        return;
                    }
                    if (transition) {
                        constexpr std::array depths{0u,1u,8u,32u,32u,32u,32u,32u,
                                                    32u,32u,32u,32u,32u,0u,0u,0u};
                        constexpr std::array idle_seconds{1u,5u,15u};
                        constexpr auto idle_start=depths.size()-idle_seconds.size();
                        const bool tiled_prelude=study=="spatial-transition-tiled";
                        const auto verify_output=[&](auto& storage) {
                            device.begin(); gpu::copy(device,storage.view(),readback.view());
                            device.submit(); readback.read(actual);
                            if (actual!=expected)
                                throw std::runtime_error("spatial transition reference mismatch");
                        };
                        for (unsigned phase=0;phase<depths.size();++phase) {
                            const unsigned depth=depths[phase];
                            if (phase>=idle_start)
                                std::this_thread::sleep_for(std::chrono::seconds(idle_seconds[phase-idle_start]));
                            for (int sample=0;sample<3;++sample) {
                                device.begin();
                                gpu::fill32(device,fill,out.view(),-12345.f);
                                if (depth) gpu::fill32(device,fill,preceding.view(),-12345.f);
                                device.submit();
                                if (depth)
                                    foundation_sample(device,tiled_prelude?"spatial_transition_tiled":
                                        "spatial_transition_direct",ny,nx,depth,phase,sample,[&] {
                                            for (unsigned i=0;i<depth;++i) {
                                                if (tiled_prelude)
                                                    gpu::spatial_contract_tiled(device,tiled,src,wf.matrix(wl),pre_dst,window);
                                                else
                                                    gpu::spatial_contract(device,direct,src,wf.matrix(wl),pre_dst,window);
                                            }
                                        },[]{return 0u;});
                                foundation_sample(device,"spatial_transition_probe",ny,nx,channels,phase,sample,[&] {
                                    gpu::spatial_contract(device,direct,src,wf.matrix(wl),dst,window);
                                },[&] {
                                    verify_output(out);
                                    if (depth) verify_output(preceding);
                                    return 0u;
                                });
                            }
                        }
                        return;
                    }
                    for (unsigned order=0;order<2;++order)
                        for (unsigned index=0;index<3;++index) {
                            const unsigned predecessor=order?2-index:index;
                            for (unsigned batch=0;batch<2;++batch) {
                                foundation_samples(device,"spatial_regime",ny,nx,channels,
                                    2*(3*order+predecessor)+batch,[&] {
                                        device.begin();
                                        gpu::fill32(device,fill,out.view(),-12345.f);
                                        if (predecessor)
                                            for (unsigned i=0;i<32;++i)
                                                if (predecessor==1)
                                                    gpu::spatial_contract(device,direct,src,wf.matrix(wl),pre_dst,window);
                                                else
                                                    gpu::spatial_contract_tiled(device,tiled,src,wf.matrix(wl),pre_dst,window);
                                        device.submit();
                                    },[&] {
                                        for (unsigned i=0;i<(batch?32u:1u);++i)
                                            gpu::spatial_contract(device,direct,src,wf.matrix(wl),dst,window);
                                    },[&] {
                                        device.begin(); gpu::copy(device,out.view(),readback.view());
                                        device.submit(); readback.read(actual);
                                        if (actual!=expected)
                                            throw std::runtime_error("spatial regime reference mismatch");
                                        return 0u;
                                    });
                            }
                        }
                    return;
                }
                const auto materialize=[&] { gpu::materialize_halo(device,halo,src,hv,{1,1},edges); };
                foundation_exact(device,fill,"spatial_halo",ny,nx,channels,variant,dh,expected_halo,materialize);
                const auto record_direct=[&] { gpu::spatial_contract(device,direct,src,wf.matrix(wl),dst,window); };
                const auto record_tiled=[&] { gpu::spatial_contract_tiled(device,tiled,src,wf.matrix(wl),dst,window); };
                const auto record_prepared=[&] { gpu::spatial_contract(device,direct,hv,wf.matrix(wl),dst,interior); };
                foundation_exact(device,fill,"spatial_direct",ny,nx,channels,variant,out,expected,record_direct);
                foundation_exact(device,fill,"spatial_tiled",ny,nx,channels,variant,out,expected,record_tiled);
                foundation_exact(device,fill,"spatial_prepared",ny,nx,channels,variant,out,expected,record_prepared);
                foundation_exact(device,fill,"spatial_materialized",ny,nx,channels,variant,out,expected,[&] {
                    materialize(); record_prepared();
                });
                const auto record_integer=[&] {
                    gpu::spatial_contract_i8(device,integer,di.view(),a,wi.view(),wl,ai,window);
                };
                foundation_exact(device,fill,"spatial_i32",ny,nx,channels,variant,accum,exact,record_integer);
                const auto record_quant=[&] { gpu::requantize_i8(device,quant,ai,qi,multiplier,shift,0); };
                foundation_exact(device,fill,"spatial_quantize",ny,nx,channels,variant,narrow,expected_quant,record_quant);
                foundation_exact(device,fill,"spatial_quantized",ny,nx,channels,variant,narrow,expected_quant,[&] {
                    record_integer(); record_quant();
                });
                foundation_exact(device,fill,"spatial_fused",ny,nx,channels,variant,narrow,expected_quant,[&] {
                    gpu::spatial_contract_requantize_i8(device,fused,di.view(),a,wi.view(),wl,qi,nx,
                        window,multiplier,shift,0);
                });
            }
        }
    }
}

// Matched block-structured matrices. Input topology is already in block CSR
// order. Measure explicit expansion separately from prepared execution.
template<class Device>
void benchmark_block_sparse(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using clock=std::chrono::steady_clock;
    const auto ms=[](auto elapsed) {
        return std::chrono::duration<double,std::milli>(elapsed).count();
    };
    auto block=device.create_pipeline(gpu::kernel::block_spmm,shaders);
    auto scalar=device.create_pipeline(gpu::kernel::csr_spmm,shaders);
    auto packed=device.create_pipeline(gpu::kernel::csr_spmm_packed,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto dense=gpu::make_gemm_pipelines(device,shaders,fill);
    for (auto shape:{std::array{512u,32u},std::array{1024u,128u}}) {
        const auto [m,n]=shape;
        const unsigned k=m;
        const row_major_layout al{m,k},bl{k,n},cl{m,n};
        std::vector<float> rhs(bl.span_size());
        for (unsigned i=0;i<k;++i) for (unsigned j=0;j<n;++j)
            rhs[i*n+j]=float(int((i*7+j*3)%13)-6)*.125f;
        auto b=foundation_upload(device,rhs);
        auto c=gpu::allocate<float>(device,cl.span_size(),memory::device);
        auto readback=gpu::allocate<float>(device,cl.span_size(),memory::readback);
        std::vector<float> actual(cl.span_size());
        for (unsigned side:{4u,16u}) for (unsigned density:{4u,16u}) {
            const unsigned block_rows=m/side,depth=block_rows/density;
            const unsigned variant=100*side+density;
            std::vector<std::uint32_t> offsets(block_rows+1),indices;
            std::array<std::vector<float>,2> values,full,scalar_values;
            std::array<std::vector<double>,2> expected;
            for (auto& v:values) v.resize(std::size_t(block_rows)*depth*side*side);
            // A cyclic, unique column population in every block row.
            for (unsigned r=0;r<block_rows;++r) {
                for (unsigned q=0;q<depth;++q)
                    indices.push_back((r+q*density)%block_rows);
                offsets[r+1]=static_cast<std::uint32_t>(indices.size());
            }
            for (unsigned g=0;g<2;++g) {
                for (std::size_t i=0;i<values[g].size();++i) {
                    const int v=int((i*7+g*3)%8);
                    values[g][i]=float(v<4?v-4:v-3)*.125f;
                }
                auto& reference=expected[g];
                reference.resize(cl.span_size());
                for (unsigned r=0;r<block_rows;++r)
                    for (unsigned q=offsets[r];q<offsets[r+1];++q)
                        for (unsigned i=0;i<side;++i)
                            for (unsigned j=0;j<side;++j) {
                                const double a=values[g][(q*side+i)*side+j];
                                for (unsigned x=0;x<n;++x)
                                    reference[(r*side+i)*n+x]+=a*rhs[(indices[q]*side+j)*n+x];
                            }
            }
            const auto block_start=clock::now();
            gpu::validate_csr(block_rows,block_rows,offsets,indices);
            const double block_prepare=ms(clock::now()-block_start);
            const auto scalar_start=clock::now();
            std::vector<std::uint32_t> scalar_offsets(m+1),scalar_indices;
            for (auto& v:scalar_values) v.resize(values[0].size());
            scalar_indices.reserve(values[0].size());
            for (unsigned r=0;r<block_rows;++r)
                for (unsigned i=0;i<side;++i) {
                    for (unsigned q=offsets[r];q<offsets[r+1];++q)
                        for (unsigned j=0;j<side;++j) {
                            const auto p=scalar_indices.size();
                            scalar_indices.push_back(indices[q]*side+j);
                            for (unsigned g=0;g<2;++g)
                                scalar_values[g][p]=values[g][(q*side+i)*side+j];
                        }
                    scalar_offsets[r*side+i+1]=static_cast<std::uint32_t>(scalar_indices.size());
                }
            gpu::validate_csr(m,k,scalar_offsets,scalar_indices);
            const double scalar_prepare=ms(clock::now()-scalar_start);
            const auto dense_start=clock::now();
            for (auto& a:full) a.resize(al.span_size());
            for (unsigned r=0;r<block_rows;++r)
                for (unsigned q=offsets[r];q<offsets[r+1];++q)
                    for (unsigned i=0;i<side;++i)
                        for (unsigned j=0;j<side;++j)
                            for (unsigned g=0;g<2;++g)
                                full[g][(r*side+i)*k+indices[q]*side+j]=values[g][(q*side+i)*side+j];
            const double dense_prepare=ms(clock::now()-dense_start);
            const auto btop_start=clock::now();
            auto bo=foundation_upload(device,offsets),bi=foundation_upload(device,indices);
            const double block_topology_ms=ms(clock::now()-btop_start);
            const auto stop_start=clock::now();
            auto so=foundation_upload(device,scalar_offsets),si=foundation_upload(device,scalar_indices);
            const double scalar_topology_ms=ms(clock::now()-stop_start);
            const gpu::block_csr_topology topology(block_rows,side,side,bo.view(),bi.view());
            const auto measure=[&](std::string_view resident,std::string_view refresh,
                                    const auto& coefficients,std::size_t topology_words,
                                    double preparation_ms,double topology_ms,auto record) {
                const auto upload_start=clock::now();
                auto h0=gpu::allocate<float>(device,coefficients[0].size(),memory::upload);
                auto h1=gpu::allocate<float>(device,coefficients[1].size(),memory::upload);
                auto a=gpu::allocate<float>(device,coefficients[0].size(),memory::device);
                h0.write(coefficients[0]); h1.write(coefficients[1]);
                device.begin(); gpu::copy(device,h0.view(),a.view()); device.submit();
                const double initial_values_ms=ms(clock::now()-upload_start);
                std::cerr << "Block sparse setup," << resident << ',' << m << ',' << n << ','
                          << side << ',' << density << ',' << 4*topology_words << ','
                          << 4*coefficients[0].size() << ',' << preparation_ms << ','
                          << topology_ms << ',' << initial_values_ms << '\n';
                unsigned generation=0;
                const auto verify=[&] {
                    device.begin(); gpu::copy(device,c.view(),readback.view()); device.submit();
                    readback.read(actual);
                    if (!std::equal(actual.begin(),actual.end(),expected[generation].begin(),expected[generation].end()))
                        throw std::runtime_error("matched block sparse contraction mismatch");
                    return 0u;
                };
                foundation_samples(device,resident,m,n,k,variant,[]{},[&] { record(a); },verify);
                foundation_samples(device,refresh,m,n,k,variant,[&] { generation^=1u; },[&] {
                    gpu::copy(device,generation?h1.view():h0.view(),a.view());
                    record(a);
                },verify);
            };
            measure("block_dense","block_dense_refresh",full,0,dense_prepare,0.,[&](auto& a) {
                gpu::gemm(device,dense,a.matrix(al),b.matrix(bl),c.matrix(cl));
            });
            measure("block_csr_scalar","block_csr_scalar_refresh",scalar_values,
                scalar_offsets.size()+scalar_indices.size(),scalar_prepare,scalar_topology_ms,[&](auto& a) {
                    gpu::spmm(device,scalar,fill,gpu::csr_view(k,so.view(),si.view(),a.view()),b.matrix(bl),c.matrix(cl));
                });
            measure("block_csr_packed","block_csr_packed_refresh",scalar_values,
                scalar_offsets.size()+scalar_indices.size(),scalar_prepare,scalar_topology_ms,[&](auto& a) {
                    gpu::spmm<true>(device,packed,fill,gpu::csr_view(k,so.view(),si.view(),a.view()),b.matrix(bl),c.matrix(cl));
                });
            measure("block_sparse","block_sparse_refresh",values,offsets.size()+indices.size(),
                block_prepare,block_topology_ms,[&](auto& a) {
                    gpu::block_spmm(device,block,fill,topology,a.view(),b.matrix(bl),c.matrix(cl));
                });
        }
    }
}

// Common continuous RHS, fixed physical domain, and independent analytic
// solutions of the continuous and centered-difference operators.
template<class Device>
void benchmark_field_poisson(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto forward=device.create_pipeline(gpu::kernel::fft_real_forward,shaders);
    auto inverse=device.create_pipeline(gpu::kernel::fft_real_inverse,shaders);
    auto rows=device.create_pipeline(gpu::kernel::fft_mixed,shaders);
    auto columns=device.create_pipeline(gpu::kernel::fft_mixed_columns,shaders);
    auto transpose=device.create_pipeline(gpu::kernel::matrix_transpose_64,shaders);
    auto scale=device.create_pipeline(gpu::kernel::spectral_diagonal,shaders);
    auto lap=device.create_pipeline(gpu::kernel::negative_laplacian_linear,shaders);
    auto csr_lap=device.create_pipeline(gpu::kernel::csr_cg_scalar,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto cg=gpu::make_cg_pipelines(device,shaders,fill);
    constexpr double pi=std::numbers::pi_v<double>;
    constexpr double periods[]{1.,1.,1.};
    constexpr unsigned budget=32;
    double previous_discretization=0.;
    for (unsigned n:{16u,32u,64u,128u}) {
        const unsigned cells=n*n*n;
        const float weight=float(n*n);
        struct mode { unsigned x,y,z; double amplitude; };
        constexpr mode modes[]{{3,0,0,.5},{1,2,0,.25},{1,2,1,.125}};
        std::array<double,3> continuous{},discrete{};
        for (unsigned j=0;j<3;++j) {
            const auto [x,y,z,a]=modes[j];
            continuous[j]=4*pi*pi*(x*x+y*y+z*z);
            const auto term=[&](unsigned k) { return 2.*(1.-std::cos(2*pi*k/n))*weight; };
            discrete[j]=term(x)+term(y)+term(z);
        }
        std::vector<float> rhs(cells),actual(cells);
        std::vector<double> exact(cells),finite_difference(cells);
        double rhs_sq=0.,exact_sq=0.,fd_sq=0.,discretization_sq=0.;
        for (unsigned z=0;z<n;++z) for (unsigned y=0;y<n;++y)
            for (unsigned x=0;x<n/2;++x) {
                double f=0.,u=0.,v=0.;
                for (unsigned j=0;j<3;++j) {
                    const auto m=modes[j];
                    const double wave=m.amplitude*std::cos(2*pi*(m.x*x+m.y*y+m.z*z)/n);
                    u+=wave; f+=continuous[j]*wave; v+=continuous[j]/discrete[j]*wave;
                }
                const auto i=(z*n+y)*n+x;
                // All modes are odd in the half-period x translation.
                // Mirroring preserves an exactly compatible FP32 RHS.
                rhs[i]=float(f); rhs[i+n/2]=-rhs[i];
                exact[i]=u; exact[i+n/2]=-u;
                finite_difference[i]=v; finite_difference[i+n/2]=-v;
                rhs_sq+=2.*double(rhs[i])*rhs[i];
                exact_sq+=2*u*u; fd_sq+=2*v*v; discretization_sq+=2*(v-u)*(v-u);
            }
        auto source=foundation_upload(device,rhs);
        auto solution=gpu::allocate<float>(device,cells,memory::device);
        auto readback=gpu::allocate<float>(device,cells,memory::readback);
        const auto verify=[&](bool centered) {
            device.begin(); gpu::copy(device,solution.view(),readback.view()); device.submit();
            readback.read(actual);
            double error=0.,physical_error=0.,residual=0.,mean=0.;
            const auto& reference=centered?finite_difference:exact;
            for (unsigned z=0;z<n;++z) for (unsigned y=0;y<n;++y)
                for (unsigned x=0;x<n;++x) {
                    const auto i=(z*n+y)*n+x;
                    const double u=actual[i],e=u-reference[i],p=u-exact[i];
                    error+=e*e; physical_error+=p*p; mean+=u;
                    if (centered) {
                        const auto at=[&](unsigned a,unsigned b,unsigned c) {
                            return double(actual[(c*n+b)*n+a]);
                        };
                        const double ax=weight*(6*u-at((x+n-1)%n,y,z)-at((x+1)%n,y,z)
                            -at(x,(y+n-1)%n,z)-at(x,(y+1)%n,z)
                            -at(x,y,(z+n-1)%n)-at(x,y,(z+1)%n));
                        const double r=ax-rhs[i]; residual+=r*r;
                    }
                }
            const double relative=std::sqrt(error/(centered?fd_sq:exact_sq));
            const double physical=std::sqrt(physical_error/exact_sq);
            const double residual_relative=std::sqrt(residual/rhs_sq);
            const double predicted=std::sqrt(discretization_sq/exact_sq);
            if (!(relative<=2e-4 && std::abs(mean/cells)<=2e-5 &&
                  (!centered || (residual_relative<=3e-4 &&
                                 std::abs(physical-predicted)<=2e-4))))
                throw std::runtime_error("matched Poisson solution or residual mismatch");
            return physical;
        };
        // Reuse the root table on all three equally sized axes.
        auto roots=foundation_upload(device,mathurgy::detail::fft_full_roots(n));
        const std::array coefficients{roots.view(),roots.view(),roots.view()};
        auto work_a=gpu::allocate<complex32>(device,std::size_t(n)*n*(n/2+1),memory::device);
        auto work_b=gpu::allocate<complex32>(device,work_a.size(),memory::device);
        const std::array workspace{work_a.view(),work_b.view()};
        auto spectrum=gpu::allocate<complex32>(device,work_a.size(),memory::device);
        double measured_discretization=0.;
        for (unsigned variant:{0u,3u}) {
            const auto access=variant?gpu::fft_axis_access::transposed:gpu::fft_axis_access::strided;
            const gpu::fft_grid_axis axes[]{{n,access},{n,access}};
            const gpu::fft_grid_plan<real_fft_plan> plan(real_fft_plan(n),axes,1);
            for (bool centered:{false,true}) {
                const auto kind=centered?gpu::poisson_operator::centered_difference:gpu::poisson_operator::continuous;
                auto diagonal=foundation_upload(device,gpu::periodic_poisson_diagonal(plan,periods,kind));
                const auto record=[&] {
                    gpu::fft_grid<fft_direction::forward>(device,forward,rows,columns,transpose,plan,
                        coefficients,source.matrix(plan.signal_layout()),spectrum.matrix(plan.spectrum_layout()),
                        std::span(workspace).first(plan.workspace_count()),fft_normalization::none);
                    gpu::apply_spectral_diagonal(device,scale,plan,diagonal.view(),spectrum.matrix(plan.spectrum_layout()));
                    gpu::fft_grid<fft_direction::inverse>(device,inverse,rows,columns,transpose,plan,
                        coefficients,spectrum.matrix(plan.spectrum_layout()),solution.matrix(plan.signal_layout()),
                        std::span(workspace).first(plan.workspace_count()),fft_normalization::by_length);
                };
                foundation_samples(device,centered?"field_poisson_discrete":"field_poisson_continuous",
                    n,n,n,variant,[]{},record,[&] {
                        const auto physical=verify(centered);
                        if (centered && variant==0) measured_discretization=physical;
                        return 0u;
                    });
            }
        }
        if (previous_discretization && !(previous_discretization/measured_discretization>3.5 &&
                                          previous_discretization/measured_discretization<4.5))
            throw std::runtime_error("periodic Poisson second-order grid refinement mismatch");
        std::cerr << "Poisson grid " << n << "^3, relative discretization error " << measured_discretization
                  << ", analytic " << std::sqrt(discretization_sq/exact_sq) << '\n';
        previous_discretization=measured_discretization;
        const auto measure_cg=[&](auto matrix,auto& pipeline,gpu::csr_row_lanes schedule,
                                  std::string_view operation) {
            gpu::conjugate_gradient solver(device,cg,pipeline,matrix,float(rhs_sq*1e-8),solution.view(),schedule);
            auto state_readback=gpu::allocate<iteration_state>(device,1,memory::readback);
            foundation_samples(device,operation,n,n,n,budget,[]{},[&] {
                gpu::fill32(device,fill,solution.view(),0.f);
                solver.record_init(source.view());
                for (unsigned i=0;i<budget;++i) solver.record_step();
            },[&] {
                verify(true);
                device.begin(); gpu::copy(device,solver.status_view(),state_readback.view()); device.submit();
                std::array<iteration_state,1> state{}; state_readback.read(state);
                if (state[0].status!=iteration_status::residual_converged ||
                    !(state[0].residual_squared>=0 && state[0].residual_squared<=float(rhs_sq*1e-8)) ||
                    !state[0].iterations || state[0].iterations>budget)
                    throw std::runtime_error("matched Poisson CG convergence mismatch");
                return state[0].iterations;
            });
        };
        const gpu::field_laplacian op({n,n,n},{weight,weight,weight},{periodic,periodic,periodic});
        measure_cg(op,lap,gpu::csr_row_lanes::workgroup,"field_poisson_cg");
        if (cells<=65535) {
            std::vector<std::uint32_t> offsets(cells+1),indices;
            std::vector<float> values;
            indices.reserve(7*cells); values.reserve(7*cells);
            for (unsigned z=0;z<n;++z) for (unsigned y=0;y<n;++y)
                for (unsigned x=0;x<n;++x) {
                    const auto i=(z*n+y)*n+x;
                    const std::uint32_t neighbors[]{i,(z*n+y)*n+(x+n-1)%n,(z*n+y)*n+(x+1)%n,
                        (z*n+(y+n-1)%n)*n+x,(z*n+(y+1)%n)*n+x,
                        (((z+n-1)%n)*n+y)*n+x,(((z+1)%n)*n+y)*n+x};
                    indices.insert(indices.end(),std::begin(neighbors),std::end(neighbors));
                    values.push_back(6*weight);
                    values.insert(values.end(),6,-weight);
                    offsets[i+1]=static_cast<std::uint32_t>(indices.size());
                }
            gpu::validate_csr(cells,cells,offsets,indices);
            auto off=foundation_upload(device,offsets),idx=foundation_upload(device,indices);
            auto val=foundation_upload(device,values);
            const gpu::csr_view matrix(cells,off.view(),idx.view(),val.view());
            measure_cg(matrix,csr_lap,gpu::csr_row_lanes::scalar,"field_poisson_csr");
        }
    }
}

template<class Device>
void benchmark_complex(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto zero=device.create_pipeline(gpu::kernel::complex_zero,shaders);
    auto product=device.create_pipeline(gpu::kernel::complex_multiply,shaders);
    auto reduce=device.create_pipeline(gpu::kernel::reduce_fp32,shaders);
    auto norm=device.create_pipeline(gpu::kernel::complex_norm_squared,shaders);
    auto sums=gpu::make_complex_sum_pipelines(device,shaders,fill);
    auto gemm=device.create_pipeline(gpu::kernel::complex_gemm,shaders);
    auto gemv=device.create_pipeline(gpu::kernel::complex_gemv,shaders);
    auto split=device.create_pipeline(gpu::kernel::complex_gemv_split,shaders);
    auto batch_gemm=device.create_pipeline(gpu::kernel::complex_gemm_batch,shaders);
    const auto wide=[](complex32 z) { return std::complex<double>(z.real,z.imag); };
    const auto narrow=[](std::complex<double> z) { return complex32{float(z.real()),float(z.imag())}; };
    constexpr complex32 guard{-12345.f,-12345.f};
    const auto measure=[&](std::string_view op,unsigned rows,unsigned cols,unsigned inner,unsigned variant,
                            auto& output,const std::vector<complex32>& expected,auto record) {
        auto readback=gpu::allocate<complex32>(device,expected.size(),memory::readback);
        std::vector<complex32> actual(expected.size());
        foundation_samples(device,op,rows,cols,inner,variant,[&] {
            device.begin();
            gpu::detail::fill_words(device,zero,output.view().bytes(),
                static_cast<std::uint32_t>(output.size()),std::bit_cast<std::uint32_t>(guard.real));
            device.submit();
        },record,[&] {
            device.begin(); gpu::copy(device,output.view(),readback.view()); device.submit();
            readback.read(actual);
            if (actual!=expected) throw std::runtime_error("complex benchmark mismatch: "+std::string(op));
            return 0u;
        });
    };
    for (unsigned n:{1024u,65536u,1048576u,8388608u}) {
        std::vector<complex32> a(n),b(n);
        std::complex<double> sum{},dot{},dotc{};
        double squared=0;
        for (unsigned i=0;i<n;++i) {
            a[i]={float(int(i%3)-1),float(int((i/3)%3)-1)};
            b[i]={float(int((i/7)%3)-1),float(int((i/11)%3)-1)};
            const auto x=wide(a[i]),y=wide(b[i]);
            sum+=x; dot+=x*y; dotc+=std::conj(x)*y; squared+=std::norm(x);
        }
        auto da=foundation_upload(device,a),db=foundation_upload(device,b);
        auto total=gpu::allocate<complex32>(device,1,memory::device);
        auto products=gpu::allocate<complex32>(device,n,memory::device);
        auto real=gpu::allocate<float>(device,1,memory::device);
        gpu::complex_sum workspace(device,n);
        gpu::sum32 real_workspace(device,n);
        measure("complex_sum",n,1,0,0,total,{narrow(sum)},[&] {
            workspace.record(sums,da.view(),total.view());
        });
        measure("complex_dot",n,1,0,0,total,{narrow(dot)},[&] {
            workspace.record_dot(sums,da.view(),db.view(),total.view());
        });
        measure("complex_dot",n,1,0,1,total,{narrow(dot)},[&] {
            gpu::multiply(device,product,da.view(),db.view(),products.view());
            workspace.record(sums,products.view(),total.view());
        });
        measure("complex_dotc",n,1,0,0,total,{narrow(dotc)},[&] {
            workspace.record_dotc(sums,da.view(),db.view(),total.view());
        });
        foundation_exact(device,fill,"complex_norm_squared",n,1,0,0,real,std::vector<float>{float(squared)},[&] {
            real_workspace.record_norm_squared(norm,reduce,fill,da.view(),real.view());
        });
    }
    // Integer components and an eight-term repeating inner dimension make
    // every intermediate exactly representable and bound host reference cost.
    const auto left=[](unsigned r,unsigned k) {
        return complex32{float(int((r+3*k)%3)-1),float(int((r/3+k)%3)-1)};
    };
    const auto right=[](unsigned k,unsigned c) {
        return complex32{float(int((k+c/3)%3)-1),float(int((3*k+c)%3)-1)};
    };
    for (unsigned n:{32u,128u,512u,1024u}) {
        std::vector<complex32> a(std::size_t(n)*n),b(a.size()),expected(a.size());
        for (unsigned r=0;r<n;++r) for (unsigned c=0;c<n;++c) {
            a[r*n+c]=left(r,c%8); b[r*n+c]=right(r%8,c);
            std::complex<double> sum{};
            for (unsigned k=0;k<8;++k) sum+=wide(left(r,k))*wide(right(k,c));
            expected[r*n+c]=narrow(sum*double(n/8));
        }
        auto da=foundation_upload(device,a),db=foundation_upload(device,b);
        auto dc=gpu::allocate<complex32>(device,expected.size(),memory::device);
        measure("complex_gemm",n,n,n,0,dc,expected,[&] {
            gpu::gemm(device,gemm,zero,da.matrix({n,n}),db.matrix({n,n}),dc.matrix({n,n}));
        });
    }
    for (const auto d:{gpu::dimensions{32,128,0},gpu::dimensions{256,4096,0},
                       gpu::dimensions{4096,256,0},gpu::dimensions{2048,2048,0}}) {
        std::vector<complex32> a(std::size_t(d.rows)*d.cols);
        for (unsigned r=0;r<d.rows;++r) for (unsigned c=0;c<d.cols;++c)
            a[r*d.cols+c]=left(r,c);
        auto da=foundation_upload(device,a);
        for (unsigned variant:{0u,1u}) {
            const unsigned rows=variant?d.cols:d.rows,inner=variant?d.rows:d.cols;
            std::vector<complex32> x(inner),expected(rows);
            for (unsigned k=0;k<inner;++k) x[k]=right(k,k);
            for (unsigned r=0;r<rows;++r) {
                std::complex<double> sum{};
                for (unsigned k=0;k<inner;++k)
                    sum+=(variant?std::conj(wide(a[k*d.cols+r])):wide(a[r*d.cols+k]))*wide(x[k]);
                expected[r]=narrow(sum);
            }
            auto dx=foundation_upload(device,x);
            auto dy=gpu::allocate<complex32>(device,rows,memory::device);
            measure("complex_gemv",d.rows,d.cols,0,variant,dy,expected,[&] {
                gpu::gemv(device,gemv,zero,da.matrix({d.rows,d.cols}),dx.view(),dy.view(),
                          variant?gpu::matrix_op::adjoint:gpu::matrix_op::none);
            });
            if (variant) {
                const auto layout=gpu::complex_column_partials_layout({d.rows,d.cols});
                auto partials=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
                measure("complex_gemv",d.rows,d.cols,0,2,dy,expected,[&] {
                    gpu::gemv_transpose_split(device,split,sums.sum,zero,da.matrix({d.rows,d.cols}),
                        dx.view(),dy.view(),partials.view(),gpu::matrix_op::adjoint);
                });
            }
        }
    }
    // Identical resident storage and arithmetic for individually recorded
    // matrices and one population dispatch. Align the former's native bindings.
    const auto alignment=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    for (unsigned n:{4u,8u,16u}) for (unsigned batches:{1u,32u,256u}) {
        const unsigned stride=static_cast<unsigned>(((n*n+alignment-1)/alignment)*alignment);
        const std::size_t count=std::size_t(batches-1)*stride+n*n;
        std::vector<complex32> a(count,guard),b(count,guard),expected(count,guard);
        for (unsigned batch=0;batch<batches;++batch) {
            for (unsigned r=0;r<n;++r) for (unsigned c=0;c<n;++c) {
                a[batch*stride+r*n+c]=left(r+batch,c);
                b[batch*stride+r*n+c]=right(r,c+batch);
            }
            for (unsigned r=0;r<n;++r) for (unsigned c=0;c<n;++c) {
                std::complex<double> sum{};
                for (unsigned k=0;k<n;++k)
                    sum+=wide(a[batch*stride+r*n+k])*wide(b[batch*stride+k*n+c]);
                expected[batch*stride+r*n+c]=narrow(sum);
            }
        }
        auto da=foundation_upload(device,a),db=foundation_upload(device,b);
        auto dc=gpu::allocate<complex32>(device,count,memory::device);
        measure("complex_gemm_batch",n,batches,n,0,dc,expected,[&] {
            for (unsigned batch=0;batch<batches;++batch) {
                const auto offset=std::size_t(batch)*stride;
                gpu::gemm(device,gemm,zero,da.matrix({n,n},offset),
                          db.matrix({n,n},offset),dc.matrix({n,n},offset));
            }
        });
        measure("complex_gemm_batch",n,batches,n,1,dc,expected,[&] {
            gpu::gemm_batch(device,batch_gemm,{n,n,n},batches,{stride,stride,stride},
                            da.view(),db.view(),dc.view());
        });
    }
}

template<class Device, class Pipeline>
void benchmark_solvers(Device& device, const std::filesystem::path& shaders,
                       Pipeline& fill, Pipeline& spmv, Pipeline& gemv, std::string_view suite,
                       const gpu::cg_completion_pipelines<Pipeline>* curvature_pipeline = nullptr,
                       const gpu::cg_completion_pipelines<Pipeline>* pcg_curvature_pipeline = nullptr,
                       const gpu::cg_completion_pipelines<Pipeline>* completion = nullptr,
                       const gpu::cg_completion_pipelines<Pipeline>* pcg_completion = nullptr) {
    using gpu::memory;
    const bool phases = suite == "iterative-phases";
    const bool resident = suite == "resident-solvers";
    const bool closeout = suite == "solver-closeout";
    if (suite == "all" || suite == "iterative" || phases || resident || closeout) {
        auto cg=gpu::make_cg_pipelines(device,shaders,fill);
        auto scalar=device.create_pipeline(gpu::kernel::csr_cg_scalar,shaders);
        auto init=device.create_pipeline(gpu::kernel::pcg_init,shaders);
        auto control=device.create_pipeline(gpu::kernel::pcg_control,shaders);
        auto update=device.create_pipeline(gpu::kernel::pcg_update,shaders);
        const auto extents=resident ? std::array{64u,129u,256u} : std::array{1024u,32768u,65535u};
        for (unsigned n : extents) {
            std::vector<float> expected(n),rhs(n),inverse(n),values;
            std::vector<std::uint32_t> offsets(n+1),columns;
            for (unsigned i=0;i<n;++i) expected[i]=float(int((i*17u+i/11u)%29)-14)/16.f;
            double b_squared=0;
            for (unsigned r=0;r<n;++r) {
                const float diagonal=r%3==0?8.f:4.f;
                inverse[r]=1.f/diagonal;
                const auto add_entry=[&](unsigned c,float v) {
                    columns.push_back(c); values.push_back(v); rhs[r]+=v*expected[c];
                };
                if (r) add_entry(r-1,-1.f);
                add_entry(r,diagonal);
                if (r+1<n) add_entry(r+1,-1.f);
                offsets[r+1]=static_cast<std::uint32_t>(columns.size());
                b_squared+=double(rhs[r])*rhs[r];
            }
            gpu::validate_csr(n,n,offsets,columns);
            auto o=foundation_upload(device,offsets),i=foundation_upload(device,columns);
            auto v=foundation_upload(device,values),b=foundation_upload(device,rhs),
                 inv=foundation_upload(device,inverse);
            auto x=gpu::allocate<float>(device,n,memory::device),
                 rx=gpu::allocate<float>(device,n,memory::readback);
            auto rs=gpu::allocate<iteration_state>(device,1,memory::readback);
            std::vector<float> actual(n);
            const gpu::csr_view csr(n,o.view(),i.view(),v.view());
            const gpu::diagonal_preconditioner preconditioner{inv.view(),init,control,update};
            const float tolerance=static_cast<float>(b_squared*1e-12);
            const auto exercise=[&](auto matrix, Pipeline& matvec, gpu::csr_row_lanes schedule,
                                    unsigned variant) {
                using Solver=gpu::conjugate_gradient<Device,Pipeline,decltype(matrix)>;
                for (bool pcg : {false,true}) {
                    Solver solver(device,cg,matvec,matrix,tolerance,x.view(),schedule,
                                  pcg ? std::optional{preconditioner} : std::nullopt,
                                  variant==2 ? (pcg ? pcg_curvature_pipeline : curvature_pipeline) :
                                  variant==3 ? (pcg ? pcg_completion : completion) : nullptr);
                    const auto reset=[&] {
                        device.begin();
                        gpu::fill32(device,fill,x.view(),0.f);
                        device.submit();
                    };
                    const auto observe_status=[&](auto status_view) {
                        device.begin();
                        gpu::copy(device,x.view(),rx.view());
                        gpu::copy(device,status_view,rs.view());
                        device.submit();
                        std::array<iteration_state,1> state{};
                        rs.read(state); rx.read(actual);
                        return state[0];
                    };
                    const auto observe=[&] { return observe_status(solver.status_view()); };
                    const auto verify_converged=[&](iteration_state state, unsigned budget=32) {
                        double residual=0;
                        for (unsigned r=0;r<n;++r) {
                            if (!std::isfinite(actual[r]) || std::abs(actual[r]-expected[r])>2e-4f)
                                throw std::runtime_error("foundation solver solution mismatch");
                            double ax=0;
                            for (auto j=offsets[r];j<offsets[r+1];++j)
                                ax+=double(values[j])*actual[columns[j]];
                            const double e=rhs[r]-ax; residual+=e*e;
                        }
                        if (state.status!=iteration_status::residual_converged ||
                            !(state.residual_squared>=0 && state.residual_squared<=tolerance) ||
                            !state.iterations || state.iterations>budget || residual>4e-12*b_squared)
                            throw std::runtime_error("foundation solver residual mismatch");
                        return state.iterations;
                    };
                    const auto steps=[&](unsigned budget=32) {
                        for (unsigned step=0;step<budget;++step) solver.record_step();
                    };
                    if (closeout) {
                        if (variant==1 || variant==3) for (unsigned budget : {16u,32u,64u}) {
                            foundation_samples(device,pcg?"pcg_budget":"cg_budget",n,n,budget,variant,reset,[&] {
                                solver.record_init(b.view()); steps(budget);
                            },[&] { return verify_converged(observe(),budget); });
                        }
                        // The independent residual is the same operation for CG and PCG.
                        if (!pcg && variant!=3) {
                            auto norm=gpu::allocate<float>(device,1,memory::device);
                            auto read_norm=gpu::allocate<float>(device,1,memory::readback);
                            iteration_state saved{};
                            std::vector<float> first(n);
                            foundation_samples(device,"cg_residual",n,n,0,variant,[&] {
                                reset();
                                device.begin(); solver.record_init(b.view()); solver.record_step(); device.submit();
                                saved=observe(); first=actual;
                                if (saved.status!=iteration_status::running || saved.iterations!=1)
                                    throw std::runtime_error("residual diagnostic requires an active recurrence");
                            },[&] { solver.record_residual_sq(b.view(),norm.view()); },[&] {
                                const auto state=observe();
                                if (state.status!=saved.status || state.iterations!=saved.iterations ||
                                    state.residual_squared!=saved.residual_squared ||
                                    state.coefficient!=saved.coefficient || actual!=first)
                                    throw std::runtime_error("residual diagnostic modified recurrence");
                                device.begin(); gpu::copy(device,norm.view(),read_norm.view()); device.submit();
                                std::array<float,1> observed{}; read_norm.read(observed);
                                double squared=0;
                                for (unsigned r=0;r<n;++r) {
                                    double ax=0;
                                    for (auto j=offsets[r];j<offsets[r+1];++j)
                                        ax+=double(values[j])*actual[columns[j]];
                                    const double error=double(rhs[r])-ax;
                                    squared+=error*error;
                                }
                                if (!std::isfinite(observed[0]) || observed[0]<0 ||
                                    std::abs(observed[0]-squared)>2e-5*b_squared)
                                    throw std::runtime_error("independent solver residual mismatch");
                                device.begin(); steps(31); device.submit();
                                verify_converged(observe());
                                return 0u;
                            });
                        }
                        continue;
                    }
                    if constexpr (std::is_same_v<decltype(matrix),std::remove_cv_t<decltype(csr)>>) {
                        if (resident) {
                            auto native=device.create_pipeline(pcg?gpu::kernel::pcg_resident:gpu::kernel::cg_resident,shaders);
                            auto status=gpu::allocate<iteration_state>(device,1,memory::device);
                            for (unsigned method : {0u,1u}) {
                                foundation_samples(device,pcg?"pcg_resident":"cg_resident",n,n,32,method,reset,[&] {
                                    if (!method) {
                                        solver.record_init(b.view()); steps();
                                    } else if (pcg)
                                        gpu::record_csr_cg<true>(device,native,matrix,b.view(),x.view(),status.view(),
                                            tolerance,32,inv.view());
                                    else gpu::record_csr_cg(device,native,matrix,b.view(),x.view(),status.view(),tolerance,32);
                                },[&] { return verify_converged(observe_status(method?status.view():solver.status_view())); });
                            }
                            continue;
                        }
                    }
                    if (!phases) {
                        foundation_samples(device,pcg?"pcg":"cg",n,n,32,variant,reset,[&] {
                            solver.record_init(b.view());
                            steps();
                        },[&] { return verify_converged(observe()); });
                        continue;
                    }

                    // Independent first-iteration reference from x=0.
                    std::vector<double> direction(n), product(n);
                    double rho=0, curvature=0;
                    for (unsigned r=0;r<n;++r) {
                        direction[r]=double(rhs[r])*(pcg?inverse[r]:1.f);
                        rho+=rhs[r]*direction[r];
                    }
                    for (unsigned r=0;r<n;++r) {
                        for (auto j=offsets[r];j<offsets[r+1];++j)
                            product[r]+=values[j]*direction[columns[j]];
                        curvature+=direction[r]*product[r];
                    }
                    const double alpha=rho/curvature;
                    double first_norm=0;
                    for (unsigned r=0;r<n;++r) {
                        const double residual=rhs[r]-alpha*product[r];
                        first_norm+=residual*residual;
                    }
                    const auto verify_initial=[&] {
                        const auto state=observe();
                        if (state.status!=iteration_status::running || state.iterations!=0 ||
                            !std::isfinite(state.residual_squared) ||
                            std::abs(state.residual_squared-b_squared)>2e-5*b_squared ||
                            std::any_of(actual.begin(),actual.end(),[](float v){return v!=0.f;}))
                            throw std::runtime_error("foundation solver initialization mismatch");
                        return 0u;
                    };
                    foundation_samples(device,pcg?"pcg_init":"cg_init",n,n,0,variant,reset,
                        [&] { solver.record_init(b.view()); },verify_initial);
                    foundation_samples(device,pcg?"pcg_step":"cg_step",n,n,1,variant,[&] {
                        reset();
                        device.begin(); solver.record_init(b.view()); device.submit();
                        verify_initial();
                    },[&] { solver.record_step(); },[&] {
                        const auto state=observe();
                        if (state.status!=iteration_status::running || state.iterations!=1 ||
                            !std::isfinite(state.residual_squared) ||
                            std::abs(state.residual_squared-first_norm)>2e-5*b_squared)
                            throw std::runtime_error("foundation solver first-step residual mismatch");
                        for (unsigned r=0;r<n;++r)
                            if (!std::isfinite(actual[r]) ||
                                std::abs(actual[r]-alpha*direction[r])>2e-5)
                                throw std::runtime_error("foundation solver first-step solution mismatch");
                        return 1u;
                    });
                    std::vector<float> terminal(n);
                    iteration_state saved{};
                    foundation_samples(device,pcg?"pcg_terminal":"cg_terminal",n,n,32,variant,[&] {
                        reset();
                        device.begin(); solver.record_init(b.view()); steps(); device.submit();
                        saved=observe();
                        verify_converged(saved);
                        terminal=actual;
                    },steps,[&] {
                        const auto state=observe();
                        if (state.status!=saved.status || state.iterations!=saved.iterations ||
                            state.residual_squared!=saved.residual_squared ||
                            state.coefficient!=saved.coefficient || actual!=terminal)
                            throw std::runtime_error("foundation solver terminal state changed");
                        return 0u;
                    });
                }
            };
            exercise(csr,scalar,gpu::csr_row_lanes::scalar,1);
            if (curvature_pipeline) {
                if (!closeout) exercise(csr,scalar,gpu::csr_row_lanes::scalar,2);
                exercise(csr,scalar,gpu::csr_row_lanes::scalar,3);
                if (!closeout) continue;
            }
            if (resident) continue;
            exercise(csr,spmv,gpu::csr_row_lanes::eight,8);
            exercise(csr,spmv,gpu::csr_row_lanes::workgroup,128);
            if (n==1024) {
                std::vector<float> dense(std::size_t(n)*n);
                for (unsigned r=0;r<n;++r)
                    for (auto j=offsets[r];j<offsets[r+1];++j) dense[r*n+columns[j]]=values[j];
                auto a=foundation_upload(device,dense);
                exercise(a.matrix({n,n}),gemv,gpu::csr_row_lanes::workgroup,0);
            }
        }

    }
    if (suite == "all" || suite == "direct") {
        auto chol=gpu::make_cholesky_pipelines(device,shaders,fill);
        auto tri=gpu::make_triangular_pipelines(device,shaders,fill);
        for (unsigned n : {64u,256u,1024u}) {
            // L has diagonal 2 and strict lower triangle 1/8. A=L*L^T
            // is exactly representable, with a nontrivial dense trailing update.
            std::vector<float> a(std::size_t(n)*n,-12345.f),factor(a);
            for (unsigned r=0;r<n;++r) for (unsigned c=0;c<=r;++c) {
                factor[r*n+c]=r==c?2.f:0.125f;
                a[r*n+c]=float(c)/64.f+(r==c?4.f:0.25f);
            }
            auto source=foundation_upload(device,a);
            auto resident=gpu::allocate<float>(device,a.size(),memory::device),
                 read_factor=gpu::allocate<float>(device,a.size(),memory::readback);
            auto status=gpu::allocate<std::uint32_t>(device,1,memory::device),
                 read_status=gpu::allocate<std::uint32_t>(device,1,memory::readback);
            std::vector<float> actual(a.size());
            const auto av=resident.matrix({n,n});
            foundation_samples(device,"cholesky",n,n,0,0,[&] {
                device.begin(); gpu::copy(device,source.view(),resident.view()); device.submit();
            },[&] {
                gpu::cholesky_factor(device,chol,av,status.view());
            },[&] {
                device.begin();
                gpu::copy(device,resident.view(),read_factor.view());
                gpu::copy(device,status.view(),read_status.view()); device.submit();
                std::array<std::uint32_t,1> result{}; read_status.read(result); read_factor.read(actual);
                if (result[0]!=gpu::no_invalid_pivot || actual!=factor)
                    throw std::runtime_error("foundation Cholesky factor mismatch");
                return 0u;
            });
            for (unsigned cols : {1u,32u,128u}) {
                std::vector<float> expected(std::size_t(n)*cols),rhs(expected.size()),observed(expected.size());
                for (unsigned r=0;r<n;++r) for (unsigned c=0;c<cols;++c)
                    expected[r*cols+c]=float(int((r*7+c*13)%11)-5)/8.f;
                for (unsigned r=0;r<n;++r) for (unsigned c=0;c<cols;++c) {
                    double sum=0;
                    for (unsigned k=0;k<n;++k)
                        sum+=double(a[std::max(r,k)*n+std::min(r,k)])*expected[k*cols+c];
                    rhs[r*cols+c]=static_cast<float>(sum);
                }
                auto b=foundation_upload(device,rhs);
                auto x=gpu::allocate<float>(device,rhs.size(),memory::device),
                     rx=gpu::allocate<float>(device,rhs.size(),memory::readback);
                foundation_samples(device,"cholesky_solve",n,cols,0,0,[&] {
                    device.begin(); gpu::copy(device,b.view(),x.view()); device.submit();
                },[&] {
                    gpu::cholesky_solve(device,tri,av,x.matrix({n,cols}),status.view());
                },[&] {
                    device.begin(); gpu::copy(device,x.view(),rx.view()); device.submit();
                    rx.read(observed);
                    if (observed!=expected) throw std::runtime_error("foundation Cholesky solve mismatch");
                    return 0u;
                });
            }
        }
    }
}

template<class Device>
void benchmark_foundation_suite(Device& device, const std::filesystem::path& shaders, std::string_view suite) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto combine=device.create_pipeline(gpu::kernel::vector_combine_fp32,shaders);
    auto dot=device.create_pipeline(gpu::kernel::dot_fp32,shaders);
    auto reduce=device.create_pipeline(gpu::kernel::reduce_fp32,shaders);
    auto scan=device.create_pipeline(gpu::kernel::scan_uint,shaders);
    auto add=device.create_pipeline(gpu::kernel::scan_add_uint,shaders);
    auto rank=device.create_pipeline(gpu::kernel::radix_rank_uint,shaders);
    auto scatter=device.create_pipeline(gpu::kernel::radix_scatter_uint,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    auto gemv=device.create_pipeline(gpu::kernel::gemv_fp32,shaders);
    auto spmv=device.create_pipeline(gpu::kernel::csr_spmv,shaders);
    auto spmm=device.create_pipeline(gpu::kernel::csr_spmm,shaders);
    auto packed_spmm=device.create_pipeline(gpu::kernel::csr_spmm_packed,shaders);

    if (suite == "all" || suite == "vector") for (unsigned n : {1024u,65536u,1048576u,8388608u}) {
        std::vector<float> a(n),b(n),expected(n);
        std::int64_t dot_reference=0;
        for (unsigned i=0;i<n;++i) {
            a[i]=float(int(i%3)-1);
            b[i]=float(int((i/7+i)%3)-1);
            expected[i]=2*a[i]-b[i];
            dot_reference+=static_cast<int>(a[i]*b[i]);
        }
        // Every partial sum is an integer of magnitude at most n.
        auto da=foundation_upload(device,a), db=foundation_upload(device,b);
        auto out=gpu::allocate<float>(device,n,memory::device);
        foundation_exact(device,fill,"axpby",n,1,0,0,out,expected,[&] {
            gpu::axpby(device,combine,2.f,da.view(),-1.f,db.view(),out.view());
        });
        auto total=gpu::allocate<float>(device,1,memory::device);
        gpu::sum32 workspace(device,n);
        foundation_exact(device,fill,"dot",n,1,0,0,total,std::vector<float>{float(dot_reference)},[&] {
            workspace.record_dot(dot,reduce,fill,da.view(),db.view(),total.view());
        });
    }

    if (suite == "bandwidth") {
        auto scale=device.create_pipeline(gpu::kernel::vector_scale_fp32,shaders);
        auto fused=device.create_pipeline(gpu::kernel::vector_combine_add_fp32,shaders);
        for (unsigned n : {65536u,1048576u,8388608u,65535u*256u}) {
            std::vector<float> a(n),b(n),c(n),expected(n);
            std::int64_t sum=0, product=0;
            for (unsigned i=0;i<n;++i) {
                a[i]=float(int(i%7)-3);
                b[i]=float(int((i/7)%3)-1);
                c[i]=float(int((i/11)%5)-2);
                sum+=static_cast<int>(a[i]);
                product+=static_cast<int>(a[i]*b[i]);
            }
            auto da=foundation_upload(device,a),db=foundation_upload(device,b),dc=foundation_upload(device,c);
            auto out=gpu::allocate<float>(device,n,memory::device);
            foundation_exact(device,fill,"bandwidth_copy",n,1,0,0,out,a,[&] {
                gpu::copy(device,da.view(),out.view());
            });
            std::fill(expected.begin(),expected.end(),3.f);
            foundation_exact(device,fill,"bandwidth_fill",n,1,0,0,out,expected,[&] {
                gpu::fill32(device,fill,out.view(),3.f);
            });
            for (unsigned i=0;i<n;++i) expected[i]=2.f*a[i];
            foundation_exact(device,fill,"bandwidth_scale",n,1,0,0,out,expected,[&] {
                gpu::scale(device,scale,2.f,da.view(),out.view());
            });
            for (unsigned i=0;i<n;++i) expected[i]=2.f*a[i]-b[i];
            foundation_exact(device,fill,"bandwidth_axpby",n,1,0,0,out,expected,[&] {
                gpu::axpby(device,combine,2.f,da.view(),-1.f,db.view(),out.view());
            });
            for (unsigned i=0;i<n;++i) expected[i]+=c[i];
            foundation_exact(device,fill,"bandwidth_fused",n,1,0,0,out,expected,[&] {
                gpu::axpby_add(device,fused,2.f,da.view(),-1.f,db.view(),dc.view(),out.view());
            });
            auto total=gpu::allocate<float>(device,1,memory::device);
            gpu::sum32 workspace(device,n);
            foundation_exact(device,fill,"bandwidth_sum",n,1,0,0,total,std::vector<float>{float(sum)},[&] {
                workspace.record(reduce,fill,da.view(),total.view());
            });
            foundation_exact(device,fill,"bandwidth_dot",n,1,0,0,total,std::vector<float>{float(product)},[&] {
                workspace.record_dot(dot,reduce,fill,da.view(),db.view(),total.view());
            });
        }
    }

    if (suite == "indexed-reductions") {
        using op=gpu::indexed_operation;
        auto atomic=device.create_pipeline(gpu::kernel::indexed_atomic_uint,shaders);
        auto local=device.create_pipeline(gpu::kernel::indexed_atomic_local_uint,shaders);
        auto gather=device.create_pipeline(gpu::kernel::indexed_gather_uint,shaders);
        auto fp=device.create_pipeline(gpu::kernel::indexed_gather_fp32,shaders);
        auto finish=device.create_pipeline(gpu::kernel::indexed_finish_uint,shaders);
        auto fp_finish=device.create_pipeline(gpu::kernel::indexed_finish_fp32,shaders);
        for (unsigned n : {1024u,65536u,1048576u}) for (unsigned destinations : {64u,4096u})
            for (unsigned pattern : {0u,1u,2u}) {
                const indexed_fixture data(n,destinations,pattern);
                auto keys=foundation_upload(device,data.keys),values=foundation_upload(device,data.values);
                auto offsets=foundation_upload(device,data.offsets),incidence=foundation_upload(device,data.incidence);
                auto tiles=foundation_upload(device,data.tile_offsets),destination_tiles=foundation_upload(device,data.destination_tiles);
                auto partial=gpu::allocate<std::uint32_t>(device,data.tile_offsets.size()-1,memory::device);
                auto out=gpu::allocate<std::uint32_t>(device,destinations,memory::device);
                for (auto operation : {op::sum,op::minimum,op::maximum}) {
                    const auto identity=gpu::indexed_identity(operation);
                    const auto expected=data.expected(operation,identity);
                    const auto name=operation==op::sum?"indexed_sum":operation==op::minimum?"indexed_min":"indexed_max";
                    for (unsigned variant : {0u,1u,2u,3u,4u,5u})
                        foundation_exact(device,fill,name,n,destinations,pattern,variant,out,expected,[&] {
                            if (variant==3)
                                gpu::indexed_reduce_tiled(device,gather,finish,fill,operation,values.view(),incidence.view(),
                                                          tiles.view(),destination_tiles.view(),partial.view(),out.view());
                            else if (variant==1)
                                gpu::indexed_reduce(device,gather,fill,operation,values.view(),offsets.view(),incidence.view(),out.view());
                            else {
                                if (variant==0 || variant==4) gpu::fill32(device,fill,out.view(),identity);
                                auto& pipeline=variant>=4?local:atomic;
                                gpu::indexed_accumulate(device,pipeline,operation,keys.view(),values.view(),out.view());
                            }
                        },variant==2 || variant==5 ? identity : UINT32_MAX);
                }
                // Exact integer-valued FP32 fixture: all partial magnitudes <= n.
                std::vector<float> fv(n),expected(destinations);
                for (unsigned i=0;i<n;++i) {
                    fv[i]=float(int(i%3)-1);
                    expected[data.keys[i]]+=fv[i];
                }
                auto input=foundation_upload(device,fv);
                auto result=gpu::allocate<float>(device,destinations,memory::device);
                auto fp_partial=gpu::allocate<float>(device,data.tile_offsets.size()-1,memory::device);
                for (unsigned variant : {1u,3u})
                    foundation_exact(device,fill,"indexed_fp32_sum",n,destinations,pattern,variant,result,expected,[&] {
                        if (variant==3)
                            gpu::indexed_reduce_tiled(device,fp,fp_finish,fill,op::sum,input.view(),incidence.view(),
                                                      tiles.view(),destination_tiles.view(),fp_partial.view(),result.view());
                        else gpu::indexed_reduce(device,fp,fill,op::sum,input.view(),offsets.view(),incidence.view(),result.view());
                    });
            }
    }

    if (suite == "segmented-schedules") {
        auto common = gpu::make_segmented_sum_pipelines(device,shaders,fill);
        auto packed = gpu::make_segmented_sum_pipelines<true>(device,shaders,fill);
        auto segmented_scan = device.create_pipeline(gpu::kernel::segmented_scan_uint,shaders);
        constexpr unsigned n=1048576;
        for (unsigned width : {32u,256u,4096u}) {
            const auto segments=n/width;
            std::vector<std::uint32_t> offsets(segments+1),words(n),prefix(n),sums(segments);
            std::vector<float> a(n),fp_sums(segments);
            for (unsigned s=0;s<segments;++s) {
                offsets[s]=s*width;
                for (unsigned i=s*width;i<(s+1)*width;++i) {
                    words[i]=0xf1234567u*(i+1u)^(i>>3);
                    a[i]=float(int(i%7)-3);
                    prefix[i]=sums[s];
                    sums[s]+=words[i]; fp_sums[s]+=a[i];
                }
            }
            offsets.back()=n;
            auto ranges=foundation_upload(device,offsets),dw=foundation_upload(device,words);
            auto da=foundation_upload(device,a);
            auto us=gpu::allocate<std::uint32_t>(device,segments,memory::device);
            auto fs=gpu::allocate<float>(device,segments,memory::device);
            const auto measure=[&](auto& kernels,unsigned variant) {
                foundation_exact(device,fill,"segmented_uint_sum",n,segments,width,variant,us,sums,[&] {
                    gpu::segmented_sum(device,kernels,dw.view(),ranges.view(),us.view());
                });
                foundation_exact(device,fill,"segmented_fp32_sum",n,segments,width,variant,fs,fp_sums,[&] {
                    gpu::segmented_sum(device,kernels,da.view(),ranges.view(),fs.view());
                });
            };
            measure(common,0);
            measure(packed,2);
            auto out=gpu::allocate<std::uint32_t>(device,n,memory::device);
            foundation_exact(device,fill,"segmented_scan",n,segments,width,0,out,prefix,[&] {
                gpu::segmented_scan_uint(device,segmented_scan,n,segments,dw.native(),ranges.native(),out.native());
            });
        }
    }

    if (suite == "radix-diagnostic" || suite == "radix-trace" || suite == "radix-probe") {
        const bool trace_suite = suite == "radix-trace";
        struct trace_row {
            unsigned rotation, bits;
            int sample;
            double total;
            std::vector<double> intervals;
        };
        std::vector<trace_row> traces;
        if (trace_suite) traces.reserve(36);
        constexpr unsigned n=65536, tiles=n/256;
        gpu::radix_sort_uint sorting(device,n);
        auto hk=gpu::allocate<std::uint32_t>(device,n,memory::upload);
        auto hp=gpu::allocate<std::uint32_t>(device,n,memory::upload);
        auto keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto payload=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto rk=gpu::allocate<std::uint32_t>(device,n,memory::readback);
        auto rp=gpu::allocate<std::uint32_t>(device,n,memory::readback);
        std::vector<std::uint32_t> values(n),indices(n),order(n),actual(n),observed(n);
        std::iota(indices.begin(),indices.end(),0u);
        hp.write(indices);
        const auto prepare=[&] {
            device.begin(); gpu::copy(device,hk.view(),keys.view());
            gpu::copy(device,hp.view(),payload.view()); device.submit();
        };
        const auto verify=[&](auto& sorted_keys,auto& sorted_payload) {
            device.begin(); gpu::copy(device,sorted_keys.view(),rk.view());
            gpu::copy(device,sorted_payload.view(),rp.view()); device.submit();
            rk.read(actual); rp.read(observed);
            if (observed!=order) throw std::runtime_error("radix diagnostic stability mismatch");
            for (unsigned i=0;i<n;++i)
                if (actual[i]!=values[order[i]]) throw std::runtime_error("radix diagnostic key mismatch");
            return 0u;
        };
        constexpr std::array widths{8u,16u,32u};
        if (suite == "radix-probe") {
            constexpr unsigned side=128, matrix_count=side*side, copy_count=262144;
            const row_major_layout layout{side,side};
            std::vector<float> a(matrix_count),b(matrix_count),expected(matrix_count),matrix_actual(matrix_count);
            for (unsigned r=0;r<side;++r) for (unsigned col=0;col<side;++col) {
                a[r*side+col]=float(int(r%5)-2);
                b[r*side+col]=float(int(col%7)-3);
                expected[r*side+col]=side*a[r*side+col]*b[r*side+col];
            }
            std::vector<std::uint32_t> copy_values(copy_count),copy_actual(copy_count);
            for (unsigned i=0;i<copy_count;++i) copy_values[i]=0x9e3779b9u*(i+1u);
            auto da=foundation_upload(device,a),db=foundation_upload(device,b);
            auto source=foundation_upload(device,copy_values);
            auto matrices=std::array{gpu::allocate<float>(device,matrix_count,memory::device),
                                     gpu::allocate<float>(device,matrix_count,memory::device)};
            auto copies=std::array{gpu::allocate<std::uint32_t>(device,copy_count,memory::device),
                                   gpu::allocate<std::uint32_t>(device,copy_count,memory::device)};
            auto rm=gpu::allocate<float>(device,matrix_count,memory::readback);
            auto rc=gpu::allocate<std::uint32_t>(device,copy_count,memory::readback);
            struct probe_row {
                unsigned rotation,bits,variant;
                int sample;
                double total;
                std::vector<double> intervals;
            };
            std::vector<probe_row> probe_traces;
            probe_traces.reserve(108);
            for (unsigned rotation=0;rotation<3;++rotation)
                for (unsigned j=0;j<3;++j) {
                    const auto bits=widths[(rotation+j)%3], maximum=UINT32_MAX>>(32-bits);
                    for (unsigned i=0;i<n;++i) values[i]=(0x9e3779b9u*(i+1u)^(i>>7))&maximum;
                    hk.write(values); order=indices;
                    std::stable_sort(order.begin(),order.end(),[&](auto x,auto y){return values[x]<values[y];});
                    for (unsigned k=0;k<3;++k) {
                        const unsigned variant=(rotation+k)%3;
                        const bool sort=variant!=2, probes=variant!=0;
                        for (unsigned mode=0;mode<2;++mode) {
                            const bool traced=(rotation+j+k+mode)%2!=0;
                            const unsigned checkpoints=traced?(3u+4u*probes+(sort?3u*(bits/4):0u)):0u;
                            for (int sample=-1;sample<3;++sample) {
                                device.begin();
                                gpu::copy(device,hk.view(),keys.view());
                                gpu::copy(device,hp.view(),payload.view());
                                for (unsigned p=0;p<2;++p) {
                                    gpu::fill32(device,fill,matrices[p].view(),-1.f);
                                    gpu::fill32(device,fill,copies[p].view(),0u);
                                }
                                device.submit();
                                foundation_sample(device,traced?"radix_probe_trace":"radix_probe",
                                    n,bits,rotation,variant,sample,[&] {
                                    const auto mark=[&] {if (traced) device.mark_timestamp();};
                                    const auto probe=[&](unsigned p) {
                                        gpu::gemm(device,gemm,da.matrix(layout),db.matrix(layout),matrices[p].matrix(layout));
                                        mark();
                                        gpu::copy(device,source.view(),copies[p].view());
                                        mark();
                                    };
                                    mark(); mark();
                                    if (probes) probe(0);
                                    if (sort) {
                                        if (traced)
                                            sorting.record(rank,scan,add,scatter,keys.native(),payload.native(),maximum,
                                                           [&] {device.mark_timestamp();});
                                        else
                                            sorting.record(rank,scan,add,scatter,keys.native(),payload.native(),maximum);
                                    }
                                    if (probes) probe(1);
                                    mark();
                                },[&] {
                                    if (traced)
                                        probe_traces.push_back({rotation,bits,variant,sample,
                                            device.elapsed_ms(),device.trace_intervals_ms()});
                                    if (sort) verify(keys,payload);
                                    if (probes) for (unsigned p=0;p<2;++p) {
                                        device.begin();
                                        gpu::copy(device,matrices[p].view(),rm.view());
                                        gpu::copy(device,copies[p].view(),rc.view());
                                        device.submit();
                                        rm.read(matrix_actual); rc.read(copy_actual);
                                        if (matrix_actual!=expected || copy_actual!=copy_values)
                                            throw std::runtime_error("radix independent probe mismatch");
                                    }
                                    return 0u;
                                },checkpoints);
                            }
                        }
                    }
                }
            std::cerr << std::setprecision(std::numeric_limits<double>::max_digits10);
            for (const auto& row:probe_traces) {
                std::cerr << "radix_probe_intervals," << row.rotation << ',' << row.bits << ','
                          << row.variant << ',' << row.sample << ',' << row.total;
                for (const auto t:row.intervals) std::cerr << ',' << t;
                std::cerr << '\n';
            }
            return;
        }
        for (unsigned rotation=0;rotation<3;++rotation)
            for (unsigned mode=0;mode<(trace_suite?2u:1u);++mode)
                for (unsigned j=0;j<3;++j) {
                    const bool traced=trace_suite && ((rotation+mode)%2!=0);
                    const auto bits=widths[(rotation+j)%3], maximum=UINT32_MAX>>(32-bits);
                    for (unsigned i=0;i<n;++i) values[i]=(0x9e3779b9u*(i+1u)^(i>>7))&maximum;
                    hk.write(values); order=indices;
                    std::stable_sort(order.begin(),order.end(),[&](auto x,auto y){return values[x]<values[y];});
                    if (!traced) {
                        foundation_samples(device,"radix_repeat",n,1,rotation,bits,prepare,[&] {
                            sorting.record(rank,scan,add,scatter,keys.native(),payload.native(),maximum);
                        },[&] {return verify(keys,payload);});
                        continue;
                    }
                    const unsigned checkpoints=3*(bits/4);
                    for (int sample=-1;sample<3;++sample) {
                        prepare();
                        foundation_sample(device,"radix_trace",n,1,rotation,bits,sample,[&] {
                            sorting.record(rank,scan,add,scatter,keys.native(),payload.native(),maximum,
                                           [&] {device.mark_timestamp();});
                        },[&] {
                            const auto total=device.elapsed_ms();
                            auto intervals=device.trace_intervals_ms();
                            const auto sum=std::accumulate(intervals.begin(),intervals.end(),0.);
                            if (intervals.size()!=checkpoints+1 ||
                                !std::all_of(intervals.begin(),intervals.end(),[](double t) {
                                    return std::isfinite(t) && t>=0.;
                                }) || std::abs(sum-total)>1e-9*total+1e-9)
                                throw std::runtime_error("radix timestamp trace mismatch");
                            const auto iterations=verify(keys,payload);
                            traces.push_back({rotation,bits,sample,total,std::move(intervals)});
                            return iterations;
                        },checkpoints);
                    }
                }
        if (trace_suite) {
            std::cerr << std::setprecision(std::numeric_limits<double>::max_digits10);
            for (const auto& row:traces) {
                std::cerr << "radix_trace_intervals," << row.rotation << ',' << row.bits << ','
                          << row.sample << ',' << row.total;
                for (const auto t:row.intervals) std::cerr << ',' << t;
                std::cerr << '\n';
            }
            return;
        }
        // Isolate a digit with the actual stable order entering that pass.
        // Separate submissions deliberately change the execution boundary.
        auto next_keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto next_payload=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto ranks=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto counts=gpu::allocate<std::uint32_t>(device,tiles*16,memory::device);
        auto offsets=gpu::allocate<std::uint32_t>(device,tiles*16,memory::device);
        auto total=gpu::allocate<std::uint32_t>(device,1,memory::device);
        gpu::exclusive_scan prefix(device,tiles*16);
        for (unsigned i=0;i<n;++i) values[i]=(0x9e3779b9u*(i+1u)^(i>>7))&65535u;
        order=indices;
        std::vector<std::uint32_t> incoming(n);
        for (unsigned shift : {0u,4u,8u,12u}) {
            for (unsigned i=0;i<n;++i) incoming[i]=values[order[i]];
            hk.write(incoming); hp.write(order);
            std::stable_sort(order.begin(),order.end(),[&](auto x,auto y){
                return ((values[x]>>shift)&15u)<((values[y]>>shift)&15u);
            });
            foundation_samples(device,"radix_pass",n,1,shift,16,prepare,[&] {
                using Buffer=std::remove_reference_t<decltype(keys.native())>;
                Buffer* rank_reads[]{&keys.native()};
                Buffer* rank_writes[]{&ranks.native(),&counts.native()};
                device.dispatch(rank,{tiles},rank_reads,rank_writes,{n,shift,tiles,0});
                prefix.record(scan,add,counts.native(),offsets.native(),total.native());
                Buffer* scatter_reads[]{&keys.native(),&payload.native(),&ranks.native(),&offsets.native()};
                Buffer* scatter_writes[]{&next_keys.native(),&next_payload.native()};
                device.dispatch(scatter,{tiles},scatter_reads,scatter_writes,{n,shift,tiles,0});
            },[&] {return verify(next_keys,next_payload);});
        }
    }

    if (suite == "all" || suite == "ordering") for (unsigned n : {1024u,65536u,1048576u}) {
        std::vector<std::uint32_t> values(n),expected(n),actual(n);
        std::uint32_t sum=0;
        for (unsigned i=0;i<n;++i) {
            values[i]=0xf1234567u*(i+1u)^(i>>3);
            expected[i]=sum; sum+=values[i];
        }
        auto input=foundation_upload(device,values);
        auto output=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto total=gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto readback=gpu::allocate<std::uint32_t>(device,n,memory::readback);
        auto rt=gpu::allocate<std::uint32_t>(device,1,memory::readback);
        gpu::exclusive_scan workspace(device,n);
        foundation_samples(device,"scan",n,1,0,0,[&] {
            device.begin();
            gpu::fill32(device,fill,output.view(),0xdeadbeefu);
            gpu::fill32(device,fill,total.view(),~sum);
            device.submit();
        },[&] {
            workspace.record(scan,add,input.native(),output.native(),total.native());
        },[&] {
            device.begin();
            gpu::copy(device,output.view(),readback.view());
            gpu::copy(device,total.view(),rt.view());
            device.submit();
            readback.read(actual);
            std::array<std::uint32_t,1> observed{}; rt.read(observed);
            if (actual!=expected || observed[0]!=sum) throw std::runtime_error("foundation scan mismatch");
            return 0u;
        });

        gpu::radix_sort_uint sorting(device,n);
        auto hk=gpu::allocate<std::uint32_t>(device,n,memory::upload);
        auto hp=gpu::allocate<std::uint32_t>(device,n,memory::upload);
        auto keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto payload=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto rp=gpu::allocate<std::uint32_t>(device,n,memory::readback);
        std::vector<std::uint32_t> order(n), indices(n), observed(n);
        std::iota(indices.begin(),indices.end(),0u); hp.write(indices);
        for (unsigned bits : {8u,16u,32u}) {
            const auto maximum=UINT32_MAX>>(32-bits);
            for (unsigned i=0;i<n;++i) values[i]=(0x9e3779b9u*(i+1u)^(i>>7))&maximum;
            hk.write(values);
            order=indices;
            std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return values[a]<values[b];});
            foundation_samples(device,"radix",n,1,0,bits,[&] {
                device.begin();
                gpu::copy(device,hk.view(),keys.view());
                gpu::copy(device,hp.view(),payload.view());
                device.submit();
            },[&] {
                sorting.record(rank,scan,add,scatter,keys.native(),payload.native(),maximum);
            },[&] {
                device.begin();
                gpu::copy(device,keys.view(),readback.view());
                gpu::copy(device,payload.view(),rp.view());
                device.submit();
                readback.read(actual); rp.read(observed);
                if (observed!=order) throw std::runtime_error("foundation radix stability mismatch");
                for (unsigned i=0;i<n;++i)
                    if (actual[i]!=values[order[i]]) throw std::runtime_error("foundation radix key mismatch");
                return 0u;
            });
        }
    }

    if (suite == "all" || suite == "gemm" || suite == "contraction-schedules") {
        auto blocked = gpu::make_gemm_pipelines<64>(device,shaders,fill);
        for (auto d : {gpu::dimensions{32,32,32},gpu::dimensions{128,128,128},
                       gpu::dimensions{512,512,512},gpu::dimensions{1024,1024,1024},
                       gpu::dimensions{64,1024,128}}) {
            const auto m=d.rows,n=d.cols,k=d.inner;
            std::vector<float> a(std::size_t(m)*k),b(std::size_t(k)*n),expected(std::size_t(m)*n);
            int contraction=0;
            for (unsigned i=0;i<k;++i) contraction+=(int(i%5)-2)*(int(i%3)+1);
            for (unsigned r=0;r<m;++r) for (unsigned i=0;i<k;++i)
                a[r*k+i]=float((int(r%7)-3)*(int(i%5)-2));
            for (unsigned i=0;i<k;++i) for (unsigned c=0;c<n;++c)
                b[i*n+c]=float((int(c%9)-4)*(int(i%3)+1));
            for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c)
                expected[r*n+c]=float((int(r%7)-3)*(int(c%9)-4)*contraction);
            auto da=foundation_upload(device,a),db=foundation_upload(device,b);
            auto dc=gpu::allocate<float>(device,expected.size(),memory::device);
            const auto measure = [&](auto& pipelines, std::string_view operation, unsigned variant) {
                foundation_exact(device,fill,operation,m,n,k,variant,dc,expected,[&] {
                    gpu::gemm(device,pipelines,da.matrix({m,k}),db.matrix({k,n}),dc.matrix({m,n}));
                });
            };
            if (suite == "contraction-schedules") {
                measure(gemm,"gemm_schedule",32);
                measure(blocked,"gemm_schedule",64);
            } else if (m >= 512 && n >= 512)
                measure(blocked,"gemm",0);
            else
                measure(gemm,"gemm",0);
        }
    }

    if (suite == "all" || suite == "gemv" || suite == "contraction-schedules") for (auto d : {gpu::dimensions{32,128,0},gpu::dimensions{256,4096,0},
                   gpu::dimensions{4096,256,0},gpu::dimensions{2048,2048,0}}) {
        const auto m=d.rows,n=d.cols;
        std::vector<float> a(std::size_t(m)*n),x(n),z(m),y(m),yt(n),column_sum(n);
        for (unsigned r=0;r<m;++r) {
            z[r]=float(int(r%7)-3);
            for (unsigned c=0;c<n;++c) a[r*n+c]=float(int((r*7+c*13)%17)-8);
        }
        for (unsigned c=0;c<n;++c) x[c]=float(int(c%5)-2);
        for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c) {
            y[r]+=a[r*n+c]*x[c]; yt[c]+=a[r*n+c]*z[r]; column_sum[c]+=a[r*n+c];
        }
        auto da=foundation_upload(device,a),dx=foundation_upload(device,x),dz=foundation_upload(device,z);
        auto dy=gpu::allocate<float>(device,m,memory::device),dt=gpu::allocate<float>(device,n,memory::device);
        const bool paired = suite == "contraction-schedules";
        if (!paired)
            foundation_exact(device,fill,"gemv",m,n,0,0,dy,y,[&] {
                gpu::gemv(device,gemv,fill,da.matrix({m,n}),dx.view(),dy.view());
            });
        if (paired || m < 2048)
            foundation_exact(device,fill,paired ? "gemv_column_schedule" : "gemv",m,n,0,paired ? 0u : 1u,dt,yt,[&] {
                gpu::gemv(device,gemv,fill,da.matrix({m,n}),dz.view(),dt.view(),gpu::matrix_op::transpose);
            });
        if (paired || m >= 2048) {
            auto column_partials=device.create_pipeline(gpu::kernel::gemv_column_partials,shaders);
            auto matrix_sum=device.create_pipeline(gpu::kernel::matrix_sum_fp32,shaders);
            const auto layout=gpu::column_partials_layout({m,n});
            auto partials=gpu::allocate<float>(device,layout.span_size(),memory::device);
            foundation_exact(device,fill,paired ? "gemv_column_schedule" : "gemv",m,n,0,1,dt,yt,[&] {
                gpu::gemv_transpose_split(device,column_partials,matrix_sum,fill,da.matrix({m,n}),
                                          dz.view(),dt.view(),partials.matrix(layout));
            });
            if (paired) {
                auto sum_partials=device.create_pipeline(gpu::kernel::matrix_column_partials,shaders);
                foundation_exact(device,fill,"matrix_column_schedule",m,n,0,0,dt,column_sum,[&] {
                    gpu::sum_matrix(device,matrix_sum,fill,da.matrix({m,n}),dt.view(),gpu::matrix_axis::columns);
                });
                foundation_exact(device,fill,"matrix_column_schedule",m,n,0,1,dt,column_sum,[&] {
                    gpu::sum_columns_split(device,sum_partials,matrix_sum,fill,da.matrix({m,n}),dt.view(),partials.matrix(layout));
                });
            }
        }
    }

    if (suite == "all" || suite == "sparse") for (unsigned n : {1024u,32768u,65535u}) for (unsigned width : {3u,17u,129u}) {
        std::vector<std::uint32_t> offsets(n+1),indices(std::size_t(n)*width);
        std::vector<float> values(indices.size()),x(n),expected(n);
        for (unsigned i=0;i<n;++i) x[i]=float(int(i%13)-6);
        for (unsigned r=0;r<n;++r) {
            offsets[r]=r*width;
            for (unsigned j=0;j<width;++j) {
                const auto i=r*width+j;
                indices[i]=(r*17u+j*31u)%n;
                values[i]=float(int((r+j)%7)-3);
                expected[r]+=values[i]*x[indices[i]];
            }
        }
        offsets[n]=n*width;
        gpu::validate_csr(n,n,offsets,indices);
        auto o=foundation_upload(device,offsets),i=foundation_upload(device,indices);
        auto v=foundation_upload(device,values),dx=foundation_upload(device,x);
        auto dy=gpu::allocate<float>(device,n,memory::device);
        const gpu::csr_view matrix(n,o.view(),i.view(),v.view());
        for (auto schedule : {gpu::csr_row_lanes::scalar,gpu::csr_row_lanes::eight,
                              gpu::csr_row_lanes::thirty_two,gpu::csr_row_lanes::workgroup})
            foundation_exact(device,fill,"spmv",n,n,width,static_cast<unsigned>(schedule),dy,expected,[&] {
                gpu::spmv(device,spmv,fill,matrix,dx.view(),dy.view(),nullptr,schedule);
            });

        if (n==1024 && width<=17) for (unsigned cols : {16u,129u,257u}) {
            std::vector<float> b(std::size_t(n)*cols),c(b.size());
            for (unsigned r=0;r<n;++r) for (unsigned j=0;j<cols;++j) {
                const float scale=float(int(j%7)-3);
                b[r*cols+j]=x[r]*scale;
                c[r*cols+j]=expected[r]*scale;
            }
            auto db=foundation_upload(device,b);
            auto dc=gpu::allocate<float>(device,c.size(),memory::device);
            foundation_exact(device,fill,"spmm",n,cols,width,0,dc,c,[&] {
                if (cols <= 128)
                    gpu::spmm<true>(device,packed_spmm,fill,matrix,db.matrix({n,cols}),dc.matrix({n,cols}));
                else
                    gpu::spmm(device,spmm,fill,matrix,db.matrix({n,cols}),dc.matrix({n,cols}));
            });
        }
    }
    if (suite == "batched-solvers") {
        auto cg=device.create_pipeline(gpu::kernel::cg_resident,shaders);
        auto pcg=device.create_pipeline(gpu::kernel::pcg_resident,shaders);
        for (unsigned n : {64u,129u,256u}) for (unsigned count : {1u,32u,256u}) {
            const csr_cg_batch_fixture data(n,count,false);
            auto o=foundation_upload(device,data.offsets),i=foundation_upload(device,data.columns);
            auto v=foundation_upload(device,data.values),rhs=foundation_upload(device,data.rhs);
            auto initial=foundation_upload(device,data.initial),inv=foundation_upload(device,data.inverse);
            auto x=gpu::allocate<float>(device,data.rhs.size(),memory::device);
            auto state=gpu::allocate<iteration_state>(device,count,memory::device);
            auto rx=gpu::allocate<float>(device,data.rhs.size(),memory::readback);
            auto rs=gpu::allocate<iteration_state>(device,count,memory::readback);
            std::vector<float> actual(data.rhs.size());
            std::vector<iteration_state> states(count);
            constexpr float tolerance=1e-10f;
            for (bool preconditioned : {false,true}) {
                foundation_samples(device,preconditioned?"pcg_batch":"cg_batch",n,count,32,0,[&] {
                    device.begin(); gpu::copy(device,initial.view(),x.view()); device.submit();
                },[&] {
                    if (preconditioned)
                        gpu::record_csr_cg_batch<true>(device,pcg,o.view(),i.view(),v.view(),rhs.view(),x.view(),
                                                       state.view(),tolerance,32,inv.view());
                    else
                        gpu::record_csr_cg_batch(device,cg,o.view(),i.view(),v.view(),rhs.view(),x.view(),
                                                 state.view(),tolerance,32);
                },[&] {
                    device.begin();
                    gpu::copy(device,x.view(),rx.view()); gpu::copy(device,state.view(),rs.view());
                    device.submit(); rx.read(actual); rs.read(states);
                    return data.verify(n,actual,states,tolerance,32,false);
                });
            }
        }
    }
    if (suite == "prepared-sparse") {
        auto sliced=device.create_pipeline(gpu::kernel::csr_spmv_sliced,shaders);
        auto pack=device.create_pipeline(gpu::kernel::csr_pack_sliced,shaders);
        auto tiled_pack=device.create_pipeline(gpu::kernel::csr_pack_sliced_tiled,shaders);
        auto adaptive=device.create_pipeline(gpu::kernel::csr_spmv_adaptive,shaders);
        for (unsigned n : {1024u,32768u,65535u}) for (unsigned pattern : {0u,1u,2u,3u}) {
            std::vector<std::uint32_t> offsets(n+1),indices;
            std::vector<float> values,x(n),expected(n);
            for (unsigned i=0;i<n;++i) x[i]=float(int(i%13)-6);
            for (unsigned row=0;row<n;++row) {
                const unsigned width=pattern==0 ? 3u : pattern==1 ? 17u :
                    pattern==2 ? row%9 : row%127==0 ? 129u : row%9;
                for (unsigned j=0;j<width;++j) {
                    const auto col=(row*17u+j*31u)%n;
                    const float v=float(int((row+j)%7)-3);
                    indices.push_back(col); values.push_back(v); expected[row]+=v*x[col];
                }
                offsets[row+1]=static_cast<unsigned>(indices.size());
            }
            auto o=foundation_upload(device,offsets),i=foundation_upload(device,indices);
            auto v=foundation_upload(device,values),dx=foundation_upload(device,x);
            auto dy=gpu::allocate<float>(device,n,memory::device);
            const gpu::csr_view csr(n,o.view(),i.view(),v.view());
            const gpu::sliced_csr_topology data(n,n,offsets,indices);
            std::vector<float> packed(data.packed_slots(),(std::numeric_limits<float>::max)());
            data.pack_values(values,packed);
            auto packed_values=gpu::allocate<float>(device,packed.size(),memory::device);
            gpu::sliced_csr_storage staging(device,data,gpu::memory::upload), prepared(device,data,gpu::memory::device);
            device.begin(); prepared.record_copy_from(device,staging); device.submit();
            foundation_exact(device,fill,"sliced_pack",n,n,pattern,0,packed_values,packed,[&] {
                prepared.record_pack_values(device,pack,o.view(),v.view(),packed_values.view());
            });
            foundation_exact(device,fill,"sliced_pack",n,n,pattern,1,packed_values,packed,[&] {
                prepared.template record_pack_values<true>(device,tiled_pack,o.view(),v.view(),packed_values.view());
            });
            for (auto schedule : {gpu::csr_row_lanes::scalar,gpu::csr_row_lanes::eight,gpu::csr_row_lanes::thirty_two,gpu::csr_row_lanes::workgroup})
                foundation_exact(device,fill,"spmv_prepared",n,n,pattern,static_cast<unsigned>(schedule),dy,expected,[&] {
                    gpu::spmv(device,spmv,fill,csr,dx.view(),dy.view(),nullptr,schedule);
                });
            foundation_exact(device,fill,"spmv_prepared",n,n,pattern,0,dy,expected,[&] {
                prepared.record_spmv(device,sliced,fill,packed_values.view(),dx.view(),dy.view());
            });
            foundation_exact(device,fill,"spmv_prepared",n,n,pattern,256,dy,expected,[&] {
                gpu::spmv_adaptive(device,adaptive,fill,csr,dx.view(),dy.view());
            });
            foundation_exact(device,fill,"spmv_pack_sliced",n,n,pattern,0,dy,expected,[&] {
                prepared.record_pack_values(device,pack,o.view(),v.view(),packed_values.view());
                prepared.record_spmv(device,sliced,fill,packed_values.view(),dx.view(),dy.view());
            });
            foundation_exact(device,fill,"spmv_pack_sliced",n,n,pattern,1,dy,expected,[&] {
                prepared.template record_pack_values<true>(device,tiled_pack,o.view(),v.view(),packed_values.view());
                prepared.record_spmv(device,sliced,fill,packed_values.view(),dx.view(),dy.view());
            });
        }
    }
    if (suite == "sparse-irregular") {
        auto adaptive = device.create_pipeline(gpu::kernel::csr_spmv_adaptive,shaders);
        for (unsigned n : {32768u,65535u}) for (unsigned pattern : {0u,1u,2u}) {
            std::vector<std::uint32_t> offsets(n+1),indices;
            std::vector<float> values,x(n),expected(n);
            for (unsigned i=0;i<n;++i) x[i]=float(int(i%13)-6);
            for (unsigned r=0;r<n;++r) {
                const unsigned width = pattern==0 ? (r%127==0 ? 1024u : r%9) :
                    pattern==1 ? ((r/128)%8==0 ? 129u : r%8) : (r%2 ? 129u : 0u);
                for (unsigned j=0;j<width;++j) {
                    const auto col=(r*17u+j*31u)%n;
                    const float v=float(int((r+j)%7)-3);
                    indices.push_back(col); values.push_back(v);
                    expected[r]+=v*x[col];
                }
                offsets[r+1]=static_cast<std::uint32_t>(indices.size());
            }
            gpu::validate_csr(n,n,offsets,indices);
            auto o=foundation_upload(device,offsets),i=foundation_upload(device,indices);
            auto v=foundation_upload(device,values),dx=foundation_upload(device,x);
            auto dy=gpu::allocate<float>(device,n,memory::device);
            const gpu::csr_view matrix(n,o.view(),i.view(),v.view());
            for (auto schedule : {gpu::csr_row_lanes::scalar,gpu::csr_row_lanes::eight,
                                  gpu::csr_row_lanes::thirty_two,gpu::csr_row_lanes::workgroup})
                foundation_exact(device,fill,"spmv_irregular",n,n,pattern,static_cast<unsigned>(schedule),dy,expected,[&] {
                    gpu::spmv(device,spmv,fill,matrix,dx.view(),dy.view(),nullptr,schedule);
                });
            foundation_exact(device,fill,"spmv_irregular",n,n,pattern,0,dy,expected,[&] {
                gpu::spmv_adaptive(device,adaptive,fill,matrix,dx.view(),dy.view());
            });
        }
    }
    if (suite == "all" || suite == "iterative" || suite == "direct" || suite == "iterative-phases" || suite == "resident-solvers")
        benchmark_solvers(device,shaders,fill,spmv,gemv,suite);
}
template<class Device>
void benchmark_probe_gap(Device& device, const std::filesystem::path& shaders, bool fine, bool clock_probe=false) {
    using clock=std::chrono::steady_clock;
    const auto ms=[](auto t) {return std::chrono::duration<double,std::milli>(t).count();};
    constexpr unsigned n=65536,side=128,matrix_count=side*side,copy_count=262144;
#ifdef _WIN32
    std::unique_ptr<void, decltype(&CloseHandle)> timer(
        fine && !clock_probe ? CreateWaitableTimerExW(nullptr,nullptr,CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                     TIMER_MODIFY_STATE | SYNCHRONIZE) : nullptr, CloseHandle);
    if (fine && !clock_probe && !timer) throw std::runtime_error("CreateWaitableTimerExW failed");
#else
    if (fine && !clock_probe) throw std::runtime_error("high-resolution wait control requires Windows");
#endif
    const row_major_layout layout{side,side};
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    std::vector<float> a(matrix_count),b(matrix_count),expected(matrix_count),matrix_actual(matrix_count);
    for (unsigned r=0;r<side;++r) for (unsigned col=0;col<side;++col) {
        a[r*side+col]=float(int(r%5)-2);
        b[r*side+col]=float(int(col%7)-3);
        expected[r*side+col]=side*a[r*side+col]*b[r*side+col];
    }
    std::vector<std::uint32_t> copy_values(copy_count),copy_actual(copy_count),values(n),order(n);
    for (unsigned i=0;i<copy_count;++i) copy_values[i]=0x9e3779b9u*(i+1u);
    auto da=foundation_upload(device,a),db=foundation_upload(device,b);
    auto source=foundation_upload(device,copy_values);
    auto matrices=std::array{gpu::allocate<float>(device,matrix_count,gpu::memory::device),
                             gpu::allocate<float>(device,matrix_count,gpu::memory::device)};
    auto copies=std::array{gpu::allocate<std::uint32_t>(device,copy_count,gpu::memory::device),
                           gpu::allocate<std::uint32_t>(device,copy_count,gpu::memory::device)};
    auto rm=gpu::allocate<float>(device,matrix_count,gpu::memory::readback);
    auto rc=gpu::allocate<std::uint32_t>(device,copy_count,gpu::memory::readback);
    struct row {
        unsigned gap_us,bits,position;
        bool traced;
        int sample;
        double preceding_ms,gap_ms,prepare_ms,total;
        std::vector<double> intervals;
    };
    std::vector<row> results;
    std::vector<std::pair<unsigned,unsigned>> interventions;
    if (clock_probe) {
        for (unsigned gap : {1000u,2000u,3000u,8000u}) interventions.emplace_back(gap,1u);
    } else if (fine) {
        for (unsigned gap : {100u,500u,1000u,2000u,3000u,4000u,6000u,8000u,12000u,16000u,32000u})
            for (unsigned method : {1u,2u}) interventions.emplace_back(gap,method);
    } else {
        interventions={{0u,0u},{100u,0u},{1000u,0u},{4000u,0u},{16000u,0u},{64000u,0u},
                       {0u,8u},{0u,16u},{0u,32u}};
    }
    results.reserve(interventions.size()*16);
    auto last_completion=clock::now();
    for (unsigned j=0;j<interventions.size();++j) {
        const auto [gap_us,bits]=interventions[j];
        for (unsigned k=0;k<2;++k) {
            const unsigned position=(j+k)%2;
            for (unsigned mode=0;mode<2;++mode) {
                const bool traced=(j+k+mode)%2!=0;
                for (int sample=-1;sample<3;++sample) {
                    double gap_ms=0.,prepare_ms=0.;
                    const auto gap=[&] {
                        const auto start=clock::now();
                        if (fine) {
                            if (bits==1) {
                                const auto deadline=start+std::chrono::microseconds(gap_us);
                                while (clock::now()<deadline) {}
                            }
#ifdef _WIN32
                            else {
                                LARGE_INTEGER due{};
                                due.QuadPart=-10LL*gap_us;
                                if (!SetWaitableTimer(timer.get(),&due,0,nullptr,nullptr,FALSE))
                                    throw std::runtime_error("SetWaitableTimer failed");
                                if (WaitForSingleObject(timer.get(),INFINITE)!=WAIT_OBJECT_0)
                                    throw std::runtime_error("WaitForSingleObject failed");
                            }
#endif
                        } else if (bits) {
                            const auto maximum=UINT32_MAX>>(32-bits);
                            for (unsigned i=0;i<n;++i) values[i]=(0x9e3779b9u*(i+1u)^(i>>7))&maximum;
                            std::iota(order.begin(),order.end(),0u);
                            std::stable_sort(order.begin(),order.end(),[&](auto x,auto y){return values[x]<values[y];});
                        } else if (gap_us) {
                            std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
                        }
                        gap_ms=ms(clock::now()-start);
                    };
                    if (position==0) gap();
                    const auto prepare_start=clock::now();
                    const double preceding_ms=ms(prepare_start-last_completion);
                    device.begin();
                    for (unsigned p=0;p<2;++p) {
                        gpu::fill32(device,fill,matrices[p].view(),-1.f);
                        gpu::fill32(device,fill,copies[p].view(),0u);
                    }
                    device.submit();
                    prepare_ms=ms(clock::now()-prepare_start);
                    if (position==1) gap();
                    foundation_sample(device,traced?"probe_gap_trace":"probe_gap",n,gap_us,bits,position,sample,[&] {
                        const auto mark=[&] {if (traced) device.mark_timestamp();};
                        mark(); mark();
                        for (unsigned p=0;p<2;++p) {
                            gpu::gemm(device,gemm,da.matrix(layout),db.matrix(layout),matrices[p].matrix(layout));
                            mark();
                            gpu::copy(device,source.view(),copies[p].view());
                            mark();
                        }
                        mark();
                    },[&] {
                        const auto total=device.elapsed_ms();
                        std::vector<double> intervals;
                        if (traced) intervals=device.trace_intervals_ms();
                        for (unsigned p=0;p<2;++p) {
                            device.begin();
                            gpu::copy(device,matrices[p].view(),rm.view());
                            gpu::copy(device,copies[p].view(),rc.view());
                            device.submit();
                            last_completion=clock::now();
                            rm.read(matrix_actual); rc.read(copy_actual);
                            if (matrix_actual!=expected || copy_actual!=copy_values)
                                throw std::runtime_error("independent gap probe mismatch");
                        }
                        if (!fine && bits && !std::is_sorted(order.begin(),order.end(),
                            [&](auto x,auto y){return values[x]<values[y];}))
                            throw std::runtime_error("host reference order mismatch");
                        results.push_back({gap_us,bits,position,traced,sample,preceding_ms,
                                           gap_ms,prepare_ms,total,std::move(intervals)});
                        return 0u;
                    },traced?7u:0u);
                }
            }
        }
    }
    std::cerr << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& r:results) {
        std::cerr << "probe_gap_intervals," << r.gap_us << ',' << r.bits << ',' << r.position
                  << ',' << r.traced << ',' << r.sample << ',' << r.preceding_ms << ','
                  << r.gap_ms << ',' << r.prepare_ms << ',' << r.total;
        for (const auto t:r.intervals) std::cerr << ',' << t;
        std::cerr << '\n';
    }
}

template<class Device>
void benchmark_probe_composition(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    constexpr unsigned copy_count=262144;
    std::vector<std::uint32_t> words(copy_count),actual_words(copy_count);
    for (unsigned i=0;i<copy_count;++i) words[i]=0x9e3779b9u*(i+1u);
    auto source=foundation_upload(device,words);
    for (unsigned side:{128u,512u}) {
        const row_major_layout layout{side,side};
        std::vector<float> a(layout.span_size()),b(a.size()),expected(a.size()),actual(a.size());
        for (unsigned r=0;r<side;++r) for (unsigned c=0;c<side;++c) {
            a[r*side+c]=float(int(r%5)-2);
            b[r*side+c]=float(int(c%7)-3);
            expected[r*side+c]=side*a[r*side+c]*b[r*side+c];
        }
        auto da=foundation_upload(device,a),db=foundation_upload(device,b);
        std::vector<decltype(da)> matrices,matrix_reads;
        std::vector<decltype(source)> copies,copy_reads;
        const unsigned capacity=side==128?64:32;
        for (unsigned i=0;i<capacity;++i) {
            matrices.push_back(gpu::allocate<float>(device,a.size(),memory::device));
            matrix_reads.push_back(gpu::allocate<float>(device,a.size(),memory::readback));
            if (side==128) {
                copies.push_back(gpu::allocate<std::uint32_t>(device,copy_count,memory::device));
                copy_reads.push_back(gpu::allocate<std::uint32_t>(device,copy_count,memory::readback));
            }
        }
        const auto run=[&](unsigned count,unsigned mode,unsigned gap_us,bool traced) {
            const bool arithmetic=mode==0 || mode==2 || mode==3;
            const bool movement=mode!=0;
            const auto multiply=[&](unsigned i) {
                gpu::gemm(device,gemm,da.matrix(layout),db.matrix(layout),matrices[i].matrix(layout));
            };
            const auto copy=[&](unsigned i) {
                gpu::copy(device,mode==4 && i?copies[i-1].view():source.view(),copies[i].view());
            };
            for (int sample=-1;sample<3;++sample) {
                device.begin();
                for (unsigned i=0;i<count;++i) {
                    if (arithmetic) gpu::fill32(device,fill,matrices[i].view(),-12345.f);
                    if (movement) gpu::fill32(device,fill,copies[i].view(),0u);
                }
                device.submit();
                const auto start=std::chrono::steady_clock::now();
                if (gap_us) {
                    const auto deadline=start+std::chrono::microseconds(gap_us);
                    while (std::chrono::steady_clock::now()<deadline) {}
                }
                const double gap_ms=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-start).count();
                const auto operation=side==128?"probe_composition":
                    traced?"probe_recovery_trace":"probe_recovery";
                foundation_sample(device,operation,side,side==128?copy_count:gap_us,count,mode,sample,[&] {
                    if (mode==2) {
                        for (unsigned i=0;i<count;++i) { multiply(i); copy(i); }
                    } else {
                        if (arithmetic) for (unsigned i=0;i<count;++i) {
                            multiply(i);
                            if (traced && ((i+1)&i)==0) device.mark_timestamp();
                        }
                        if (movement) for (unsigned i=0;i<count;++i) copy(i);
                    }
                },[&] {
                    if (traced) {
                        std::cerr << std::setprecision(std::numeric_limits<double>::max_digits10)
                                  << "probe_recovery_intervals," << gap_us << ',' << count << ',' << sample
                                  << ',' << gap_ms << ',' << device.elapsed_ms();
                        for (double t:device.trace_intervals_ms()) std::cerr << ',' << t;
                        std::cerr << '\n';
                    }
                    device.begin();
                    for (unsigned i=0;i<count;++i) {
                        if (arithmetic) gpu::copy(device,matrices[i].view(),matrix_reads[i].view());
                        if (movement) gpu::copy(device,copies[i].view(),copy_reads[i].view());
                    }
                    device.submit();
                    for (unsigned i=0;i<count;++i) {
                        if (arithmetic) {
                            matrix_reads[i].read(actual);
                            if (actual!=expected) throw std::runtime_error("composition GEMM mismatch");
                        }
                        if (movement) {
                            copy_reads[i].read(actual_words);
                            if (actual_words!=words) throw std::runtime_error("composition copy mismatch");
                        }
                    }
                    return 0u;
                },traced?6u:0u);
            }
        };
        if (side==128) {
            for (unsigned count:{2u,16u,64u})
                for (unsigned mode=0;mode<5;++mode) run(count,mode,0,false);
        } else {
            for (unsigned count:{1u,8u,32u})
                for (unsigned gap:{0u,8000u}) run(count,0,gap,false);
            for (unsigned gap:{0u,8000u}) run(32,0,gap,true);
        }
    }
}

template<class Device>
void benchmark_dependency_frontier(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    constexpr unsigned jobs=64;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    for (unsigned side:{128u,512u}) {
        const row_major_layout layout{side,side};
        const auto n=layout.span_size();
        std::vector<float> a(n),b(n),actual(n);
        float column_sum=0;
        for (unsigned c=0;c<side;++c) column_sum+=float(int(c%7)-3);
        for (unsigned r=0;r<side;++r) for (unsigned c=0;c<side;++c)
            b[r*side+c]=float(int(c%7)-3);
        auto db=foundation_upload(device,b);
        std::vector<decltype(db)> inputs,intermediate,outputs,readbacks;
        for (unsigned j=0;j<jobs;++j) {
            for (unsigned r=0;r<side;++r)
                for (unsigned c=0;c<side;++c)
                    a[r*side+c]=float(int(r%5)-2+int(j));
            inputs.push_back(foundation_upload(device,a));
            intermediate.push_back(gpu::allocate<float>(device,n,memory::device));
            outputs.push_back(gpu::allocate<float>(device,n,memory::device));
            readbacks.push_back(gpu::allocate<float>(device,n,memory::readback));
        }
        std::array<decltype(&db.native()),jobs> reads;
        for (unsigned j=0;j<jobs;++j) reads[j]=&intermediate[j].native();
        for (unsigned width:{1u,8u,64u}) for (bool batched:{false,true})
            foundation_samples(device,batched?"dependency_frontier_batched":"dependency_frontier",
                               side,side,jobs,width,[&] {
                device.begin();
                for (unsigned j=0;j<jobs;++j) {
                    gpu::fill32(device,fill,intermediate[j].view(),-12345.f);
                    gpu::fill32(device,fill,outputs[j].view(),-12345.f);
                }
                device.submit();
            },[&] {
                // Advance a population of independent producers before its consumers.
                for (unsigned first=0;first<jobs;first+=width) {
                    for (unsigned j=first;j<first+width;++j)
                        gpu::gemm(device,gemm,inputs[j].matrix(layout),db.matrix(layout),
                                  intermediate[j].matrix(layout));
                    if (batched) device.prepare_reads(std::span(reads).subspan(first,width));
                    for (unsigned j=first;j<first+width;++j)
                        gpu::gemm(device,gemm,intermediate[j].matrix(layout),db.matrix(layout),
                                  outputs[j].matrix(layout));
                }
            },[&] {
                device.begin();
                for (unsigned j=0;j<jobs;++j)
                    gpu::copy(device,outputs[j].view(),readbacks[j].view());
                device.submit();
                for (unsigned j=0;j<jobs;++j) {
                    readbacks[j].read(actual);
                    for (unsigned r=0;r<side;++r) for (unsigned c=0;c<side;++c) {
                        const float expected=side*float(int(r%5)-2+int(j))*column_sum*b[r*side+c];
                        if (actual[r*side+c]!=expected)
                            throw std::runtime_error("dependency frontier GEMM mismatch");
                    }
                }
                return 0u;
            });
    }
}

template<class Device>
void benchmark_copy_frontier(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    for (unsigned elements : {4096u, 262144u})
        for (unsigned jobs : {8u, 64u}) {
            using Storage = decltype(gpu::allocate<float>(device, elements, memory::device));
            std::vector<Storage> outputs, readbacks;
            outputs.reserve(jobs);
            readbacks.reserve(jobs);
            for (unsigned j = 0; j < jobs; ++j) {
                outputs.push_back(gpu::allocate<float>(device, elements, memory::device));
                readbacks.push_back(gpu::allocate<float>(device, elements, memory::readback));
            }
            std::vector<decltype(&outputs.front().native())> sources;
            sources.reserve(jobs);
            for (auto& output : outputs) sources.push_back(&output.native());
            std::vector<float> actual(elements);
            device.begin();
            for (auto& output : outputs) gpu::fill32(device, fill, output.view(), -12345.f);
            device.prepare_copy_sources(sources);
            for (unsigned j = 0; j < jobs; ++j)
                gpu::copy(device, outputs[j].view(), readbacks[j].view());
            device.submit();

            unsigned epoch = 0;
            for (int sample = -1; sample < 3; ++sample)
                for (unsigned slot = 0; slot < 2; ++slot) {
                    // Alternate the matched cases to reduce predecessor effects.
                    const bool batched = (slot + unsigned(sample + 1)) % 2 != 0;
                    ++epoch;
                    foundation_sample(device, "copy_frontier", elements, jobs, 0, batched ? 1u : 0u, sample, [&] {
                        for (unsigned j = 0; j < jobs; ++j)
                            gpu::fill32(device, fill, outputs[j].view(), float(epoch * jobs + j));
                        if (batched) device.prepare_copy_sources(sources);
                        for (unsigned j = 0; j < jobs; ++j)
                            gpu::copy(device, outputs[j].view(), readbacks[j].view());
                    }, [&] {
                        for (unsigned j = 0; j < jobs; ++j) {
                            readbacks[j].read(actual);
                            const float expected = float(epoch * jobs + j);
                            if (!std::all_of(actual.begin(), actual.end(), [expected](float value) { return value == expected; }))
                                throw std::runtime_error("copy frontier result mismatch");
                        }
                        return 0u;
                    });
                }
        }
}

template<class Device>
void benchmark_csr_topology_frontier(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    auto iota = device.create_pipeline(gpu::kernel::iota_uint, shaders);
    auto network = device.create_pipeline(gpu::kernel::sort_network_uint, shaders);
    auto rank = device.create_pipeline(gpu::kernel::radix_rank_uint, shaders);
    auto scan = device.create_pipeline(gpu::kernel::scan_uint, shaders);
    auto add = device.create_pipeline(gpu::kernel::scan_add_uint, shaders);
    auto scatter = device.create_pipeline(gpu::kernel::radix_scatter_uint, shaders);
    auto make_offsets = device.create_pipeline(gpu::kernel::csr_offsets, shaders);
    auto make_columns = device.create_pipeline(gpu::kernel::csr_transpose_rows, shaders);
    struct shape { unsigned rows, cols, entries; };
    for (auto [rows, cols, entries] : {shape{17,33,255}, shape{97,257,4097}, shape{513,1025,65537}}) {
        std::vector<std::uint32_t> offsets(rows+1), columns(entries), order(entries),
            source_rows(entries), expected_offsets(cols+1), expected_indices(entries);
        for (unsigned i=0; i<entries; ++i) {
            ++offsets[(i%3 ? rows/2 : (i*73u)%rows)+1];
            columns[i] = i%3 ? cols/2 : (i*17u)%cols;
            ++expected_offsets[columns[i]+1];
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        std::partial_sum(expected_offsets.begin(), expected_offsets.end(), expected_offsets.begin());
        for (unsigned r=0; r<rows; ++r)
            for (unsigned j=offsets[r]; j<offsets[r+1]; ++j) source_rows[j]=r;
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return columns[a]<columns[b]; });
        for (unsigned i=0; i<entries; ++i) expected_indices[i]=source_rows[order[i]];
        gpu::validate_csr(rows, cols, offsets, columns);
        auto source_offsets = foundation_upload(device, offsets);
        auto source_columns = foundation_upload(device, columns);
        auto keys = gpu::allocate<std::uint32_t>(device, entries, memory::device);
        auto permutation = gpu::allocate<std::uint32_t>(device, entries, memory::device);
        auto out_offsets = gpu::allocate<std::uint32_t>(device, cols+1, memory::device);
        auto out_indices = gpu::allocate<std::uint32_t>(device, entries, memory::device);
        auto read_offsets = gpu::allocate<std::uint32_t>(device, cols+1, memory::readback);
        auto read_indices = gpu::allocate<std::uint32_t>(device, entries, memory::readback);
        auto read_order = gpu::allocate<std::uint32_t>(device, entries, memory::readback);
        std::vector<std::uint32_t> actual_offsets(cols+1), actual_indices(entries), actual_order(entries);
        std::optional<gpu::radix_sort_uint<Device>> radix;
        if (entries>256) radix.emplace(device, entries);
        using Buffer = std::remove_reference_t<decltype(keys.native())>;
        Buffer* frontier[]{&keys.native(), &permutation.native(), &source_offsets.native()};
        const gpu::buffer_range<Buffer> reads[]{source_offsets.view().bytes(), permutation.view().bytes()},
            writes[]{out_indices.view().bytes()};
        for (int sample=-1; sample<3; ++sample)
            for (unsigned slot=0; slot<2; ++slot) {
                const bool batched = (slot + unsigned(sample+1)) % 2 != 0;
                device.begin();
                gpu::fill32(device, fill, out_offsets.view(), UINT32_MAX);
                gpu::fill32(device, fill, out_indices.view(), UINT32_MAX);
                gpu::fill32(device, fill, permutation.view(), UINT32_MAX);
                device.submit();
                foundation_sample(device, "csr_topology_frontier", rows, cols, entries, batched?1u:0u, sample, [&] {
                    gpu::copy(device, source_columns.view(), keys.view());
                    gpu::iota_uint(device, iota, entries, permutation.native());
                    if (entries<=256)
                        gpu::sort_network_uint(device, network, entries, keys.native(), permutation.native());
                    else radix->record(rank, scan, add, scatter, keys.native(), permutation.native(), cols-1);
                    if (batched) device.prepare_reads(frontier);
                    gpu::csr_offsets(device, make_offsets, cols, entries, keys.native(), out_offsets.native());
                    device.dispatch(make_columns, {gpu::scan_tiles(entries)}, reads, writes, {rows, entries, 0, 0});
                }, [&] {
                    device.begin();
                    gpu::copy(device, out_offsets.view(), read_offsets.view());
                    gpu::copy(device, out_indices.view(), read_indices.view());
                    gpu::copy(device, permutation.view(), read_order.view());
                    device.submit();
                    read_offsets.read(actual_offsets);
                    read_indices.read(actual_indices);
                    read_order.read(actual_order);
                    if (actual_offsets!=expected_offsets || actual_indices!=expected_indices || actual_order!=order)
                        throw std::runtime_error("CSR topology frontier mismatch");
                    return 0u;
                });
            }
    }
}

template<class Device>
void benchmark_foundation(Device& device, const std::filesystem::path& shaders, std::string_view suite = "all") {
    constexpr std::array<std::string_view,50> suites{"all", "vector", "ordering", "gemm", "gemv", "sparse", "complex", "fourier", "real-fourier", "nd-fourier", "poisson", "field-poisson", "block-sparse", "spatial", "spatial-regime", "spatial-transition-direct", "spatial-transition-tiled", "precision", "dense-solvers", "periodic-pairs", "periodic-full-schedules", "attention", "attention-single", "attention-frontier", "graph-heads", "nonlinear",
        "iterative", "direct", "iterative-phases", "sparse-irregular", "segmented-schedules",
        "contraction-schedules", "resident-solvers", "prepared-sparse", "batched-solvers", "indexed-reductions", "radix-diagnostic", "radix-trace", "radix-probe", "probe-gap", "probe-gap-fine", "probe-clock", "probe-clock-profiling", "probe-clock-peak", "probe-composition", "dependency-frontier", "copy-frontier", "csr-topology-frontier", "bandwidth", "campaign"};
    if (std::find(suites.begin(),suites.end(),suite)==suites.end())
        throw std::invalid_argument("invalid foundation benchmark suite");
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,gpu_ms,record_ms,submit_wait_ms,wall_ms,iterations\n";
    const bool clock_probe=suite == "probe-clock" || suite == "probe-clock-profiling" || suite == "probe-clock-peak";
    if (suite == "probe-gap" || suite == "probe-gap-fine" || clock_probe) {
        benchmark_probe_gap(device,shaders,suite != "probe-gap",clock_probe);
    } else if (suite == "probe-composition") {
        benchmark_probe_composition(device,shaders);
    } else if (suite == "dependency-frontier") {
        benchmark_dependency_frontier(device,shaders);
    } else if (suite == "copy-frontier") {
        benchmark_copy_frontier(device,shaders);
    } else if (suite == "csr-topology-frontier") {
        benchmark_csr_topology_frontier(device,shaders);
    } else if (suite == "fourier") {
        benchmark_fourier(device,shaders);
    } else if (suite == "real-fourier") {
        benchmark_real_fourier(device,shaders);
    } else if (suite == "nd-fourier") {
        benchmark_nd_fourier(device,shaders);
    } else if (suite == "poisson") {
        benchmark_periodic_poisson(device,shaders);
    } else if (suite == "field-poisson") {
        benchmark_field_poisson(device,shaders);
    } else if (suite == "block-sparse") {
        benchmark_block_sparse(device,shaders);
    } else if (suite == "spatial" || suite == "spatial-regime" ||
               suite == "spatial-transition-direct" || suite == "spatial-transition-tiled") {
        benchmark_spatial(device,shaders,suite);
    } else if (suite == "periodic-pairs" || suite == "periodic-full-schedules") {
        benchmark_periodic_pairs(device,shaders,suite == "periodic-full-schedules");
    } else if (suite == "attention" || suite == "attention-single" || suite == "attention-frontier") {
        benchmark_attention(device,shaders,suite == "attention" ? attention_study::full :
            suite == "attention-single" ? attention_study::single : attention_study::frontier);
    } else if (suite == "graph-heads") {
        benchmark_graph_heads(device,shaders);
    } else if (suite == "nonlinear") {
        benchmark_nonlinear(device,shaders);
    } else if (suite == "dense-solvers") {
        benchmark_dense_solvers(device,shaders);
    } else if (suite == "precision") {
        benchmark_precision(device,shaders);
    } else if (suite == "complex") {
        benchmark_complex(device,shaders);
    } else if (suite == "campaign") {
        for (std::string_view part : {"all", "iterative-phases", "sparse-irregular",
                                     "segmented-schedules", "contraction-schedules", "resident-solvers"})
            benchmark_foundation_suite(device,shaders,part);
    } else benchmark_foundation_suite(device,shaders,suite);
}

}
