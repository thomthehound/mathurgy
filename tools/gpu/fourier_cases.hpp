#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/fourier.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <complex>
#include <numbers>

namespace mathurgy::qualification {

template<class Device, class Plan, class Record>
void qualify_fourier_case(Device& device, const Plan& plan, const char* name,
                          bool reuse_input, Record record) {
    using gpu::memory;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    constexpr complex32 guard{-12345.f,98765.f};
    constexpr unsigned batches=3;
    const auto wide=[](complex32 z){return std::complex<double>(z.real,z.imag);};
    const auto n=plan.length();
    const bool sparse_reference=n>4096 && !std::has_single_bit(n);
    const row_major_layout a{batches,n,n+3}, b{batches,n,n+5};
    std::vector<complex32> input(start+a.span_size()+3,guard), seed(start+b.span_size()+3,guard);
    for (unsigned j=0;j<n;++j) {
        input[start+j]=j==n/2?complex32{1.f,-0.5f}:complex32{};
        const double angle=2*std::numbers::pi_v<double>*double(j)*double(n/4)/n;
        input[start+a.row_stride+j]={float(std::cos(angle)),float(std::sin(angle))};
        input[start+2*a.row_stride+j]=sparse_reference?complex32{}:
            complex32{float(int((7*j+3)%17)-8)/11.f,float(int((13*j+5)%19)-9)/13.f};
    }
    if (sparse_reference)
        for (unsigned j=0;j<17;++j)
            input[start+2*a.row_stride+std::size_t(j)*(n-1)/16]={
                float(int(j%7)-3)/8.f,float(int(j%5)-2)/8.f};
    auto hx=gpu::allocate<complex32>(device,input.size(),memory::upload);
    auto hz=gpu::allocate<complex32>(device,seed.size(),memory::upload);
    auto hi=gpu::allocate<complex32>(device,input.size(),memory::upload);
    auto hc=gpu::allocate<complex32>(device,plan.coefficient_count(),memory::upload);
    auto dx=gpu::allocate<complex32>(device,input.size(),memory::device);
    auto dy=gpu::allocate<complex32>(device,seed.size(),memory::device);
    auto dz=gpu::allocate<complex32>(device,input.size(),memory::device);
    auto dc=gpu::allocate<complex32>(device,plan.coefficient_count(),memory::device);
    auto ry=gpu::allocate<complex32>(device,seed.size(),memory::readback);
    auto rz=gpu::allocate<complex32>(device,input.size(),memory::readback);
    const auto transform=[&](auto in,auto out,fft_direction direction,fft_normalization normalization) {
        record(dc.view(),in,out,direction,normalization);
    };
    // Binary64 decimation-in-frequency reference, with natural input
    // and bit-reversed output. For small lengths use direct DFT instead.
    std::vector<std::complex<double>> reference(std::size_t(batches)*n);
    for (unsigned batch=0;batch<batches;++batch) {
        auto* ref=reference.data()+std::size_t(batch)*n;
        if (sparse_reference) {
            // Analytic spectra of an impulse, a single tone and 17
            // nonuniform impulses. The tone has binary32 input rounding.
            if (batch==1) ref[n/4]=double(n);
            else {
                const auto terms=batch==0?1u:17u;
                for (unsigned k=0;k<n;++k) {
                    for (unsigned j=0;j<terms;++j) {
                        const auto index=batch==0?n/2:static_cast<unsigned>(std::size_t(j)*(n-1)/16);
                        const auto phase=(std::uint64_t(index)*k)%n;
                        const double angle=-2*std::numbers::pi_v<double>*double(phase)/n;
                        ref[k]+=wide(input[start+batch*a.row_stride+index])*
                            std::complex<double>(std::cos(angle),std::sin(angle));
                    }
                }
            }
        } else if (n<=4096) {
            for (unsigned k=0;k<n;++k)
                for (unsigned j=0;j<n;++j) {
                    const double angle=-2*std::numbers::pi_v<double>*double(j)*double(k)/n;
                    ref[k]+=wide(input[start+batch*a.row_stride+j])*
                        std::complex<double>(std::cos(angle),std::sin(angle));
                }
        } else {
            for (unsigned j=0;j<n;++j) ref[j]=wide(input[start+batch*a.row_stride+j]);
            for (unsigned width=n;width>1;width/=2) {
                const unsigned half=width/2;
                for (unsigned j=0;j<half;++j) {
                    const double angle=-2*std::numbers::pi_v<double>*double(j)/width;
                    const std::complex<double> w(std::cos(angle),std::sin(angle));
                    for (unsigned i=j;i<n;i+=width) {
                        const auto u=ref[i],v=ref[i+half];
                        ref[i]=u+v;
                        ref[i+half]=(u-v)*w;
                    }
                }
            }
            for (unsigned i=1,j=0;i<n;++i) {
                unsigned bit=n/2;
                for (;j&bit;bit/=2) j^=bit;
                j^=bit;
                if (i<j) std::swap(ref[i],ref[j]);
            }
        }
    }
    const auto roots=plan.coefficients();
    hx.write(input); hz.write(seed); hc.write(roots);
    hi.write(std::vector<complex32>(input.size(),guard));
    device.begin();
    gpu::copy(device,hx.view(),dx.view());
    gpu::copy(device,hz.view(),dy.view());
    gpu::copy(device,hc.view(),dc.view());
    device.submit();
    for (const auto normalization:{fft_normalization::none,fft_normalization::unitary,fft_normalization::by_length}) {
        const double scale=normalization==fft_normalization::none?1.0:
            normalization==fft_normalization::unitary?1.0/std::sqrt(double(n)):1.0/n;
        const auto inverse_normalization=normalization==fft_normalization::none?fft_normalization::by_length:
            normalization==fft_normalization::by_length?fft_normalization::none:fft_normalization::unitary;
        device.begin();
        gpu::copy(device,hz.view(),dy.view());
        if (reuse_input && normalization==fft_normalization::unitary) {
            gpu::copy(device,hx.view(),dz.view());
            transform(dz.matrix(a,start),dz.matrix(a,start),fft_direction::forward,normalization);
            gpu::copy(device,dz.view(),ry.view(0,input.size()));
            transform(dz.matrix(a,start),dz.matrix(a,start),fft_direction::inverse,inverse_normalization);
            gpu::copy(device,dz.view(),rz.view());
        } else {
            gpu::copy(device,hi.view(),dz.view());
            transform(dx.matrix(a,start),dy.matrix(b,start),fft_direction::forward,normalization);
            transform(dy.matrix(b,start),dz.matrix(a,start),fft_direction::inverse,inverse_normalization);
            gpu::copy(device,dz.view(),rz.view());
        }
        const bool aliased=reuse_input && normalization==fft_normalization::unitary;
        if (!aliased) gpu::copy(device,dy.view(),ry.view());
        device.submit();
        std::vector<complex32> spectrum(seed.size()), roundtrip(input.size());
        ry.read(spectrum); rz.read(roundtrip);
        if (aliased) spectrum.resize(input.size());
        const auto spectrum_pitch=aliased?a.row_stride:b.row_stride;
        auto spectrum_guards=spectrum, roundtrip_guards=roundtrip, input_guards=input;
        for (unsigned batch=0;batch<batches;++batch) {
            double magnitude=0, energy=0, spectrum_energy=0, error_energy=0;
            for (unsigned j=0;j<n;++j) {
                const auto z=wide(input[start+batch*a.row_stride+j]);
                magnitude+=std::abs(z); energy+=std::norm(z);
            }
            for (unsigned k=0;k<n;++k) {
                const auto expected=reference[std::size_t(batch)*n+k]*scale;
                const auto i=start+batch*spectrum_pitch+k, q=start+batch*a.row_stride+k;
                const auto error=std::abs(wide(spectrum[i])-expected);
                if (!std::isfinite(error) || error>3e-6*(1+plan.stages())*magnitude*scale)
                    throw std::runtime_error("FFT reference mismatch");
                error_energy+=error*error;
                const auto back_error=std::abs(wide(roundtrip[q])-wide(input[q]));
                if (!std::isfinite(back_error) || back_error>4e-6*(1+plan.stages()))
                    throw std::runtime_error("FFT round trip mismatch");
                spectrum_energy+=std::norm(wide(spectrum[i]));
                spectrum_guards[i]=guard; roundtrip_guards[q]=guard; input_guards[q]=guard;
            }
            if (error_energy>std::pow(4e-6*(1+plan.stages()),2)*energy*n*scale*scale)
                throw std::runtime_error("FFT relative L2 error exceeded bound");
            if (std::abs(spectrum_energy-energy*n*scale*scale)>5e-6*(1+plan.stages())*energy*n*scale*scale)
                throw std::runtime_error("FFT Parseval mismatch");
        }
        if (spectrum_guards!=(aliased?input_guards:seed) || roundtrip_guards!=input_guards)
            throw std::runtime_error("FFT pitch or guard modified");
    }
    device.begin();
    transform(dx.matrix({0,n}),dy.matrix({0,n}),fft_direction::forward,fft_normalization::none);
    device.submit();
    std::cout << name << " complex FFT: " << n << " x " << batches
              << ", reference, round trip, normalization, Parseval and guards passed\n";
}

template<class Device, class Plan, class Forward, class Inverse>
void qualify_real_case(Device& device, const Plan& plan, const char* name,
                       Forward forward, Inverse inverse) {
    using gpu::memory;
    constexpr unsigned batches=3;
    constexpr float guard=-12345.f;
    constexpr complex32 complex_guard{guard,guard};
    const auto align=device.storage_alignment();
    const auto start=std::max<std::size_t>(1,align/sizeof(float));
    const auto packed_start=std::max<std::size_t>(1,align/sizeof(complex32));
    const auto wide=[](complex32 z){return std::complex<double>(z.real,z.imag);};
    const auto n=plan.length();
    const auto bins=n/2+1;
    const row_major_layout a{batches,n,n+3}, b{batches,bins,bins+5};
    std::vector<float> input(start+a.span_size()+3,guard), real_seed(input.size(),guard);
    std::vector<complex32> complex_seed(packed_start+b.span_size()+3,complex_guard),
                           arbitrary=complex_seed;
    std::vector<std::complex<double>> reference(std::size_t(batches)*bins);
    std::vector<double> inverse_reference(std::size_t(batches)*n);
    for (unsigned batch=0;batch<batches;++batch) {
        // Large lengths use sparse time-domain and spectral fixtures.
        // The direct sums remain independent of the tested FFT.
        std::vector<unsigned> sample_indices, bin_indices;
        for (unsigned j=0;j<n;++j) {
            const double angle=2*std::numbers::pi_v<double>*double(j)*double(n/4)/n;
            const bool active=n<=2048 || j==0 || j==n/3 || j==n/2 || j==n-1;
            const float x=active?(batch==0?(j==n/2?1.f:0.f):
                batch==1?float(std::cos(angle)):
                float(int((7*j+3)%17)-8)/11.f):0.f;
            input[start+batch*a.row_stride+j]=x;
            if (x!=0.f) sample_indices.push_back(j);
        }
        for (unsigned k=0;k<bins;++k) {
            const bool active=n<=2048 || k==0 || k==1 || k==bins/3 || k==bins-1;
            arbitrary[packed_start+batch*b.row_stride+k]=active?complex32{
                float(int((3*k+batch)%11)-5)/7.f,float(int((5*k+batch)%13)-6)/9.f}:complex32{};
            if (active && k) bin_indices.push_back(k);
            for (unsigned j:sample_indices) {
                const double angle=-2*std::numbers::pi_v<double>*double((std::uint64_t(j)*k)%n)/n;
                reference[std::size_t(batch)*bins+k]+=
                    double(input[start+batch*a.row_stride+j])*
                    std::complex<double>(std::cos(angle),std::sin(angle));
            }
        }
        for (unsigned j=0;j<n;++j) {
            double sum=arbitrary[packed_start+batch*b.row_stride].real;
            for (unsigned k:bin_indices) {
                const auto z=wide(arbitrary[packed_start+batch*b.row_stride+k]);
                const double angle=2*std::numbers::pi_v<double>*double((std::uint64_t(j)*k)%n)/n;
                if (n%2==0 && k==n/2)
                    sum+=z.real()*(j%2?-1.0:1.0);
                else
                    sum+=2*std::real(z*std::complex<double>(std::cos(angle),std::sin(angle)));
            }
            inverse_reference[std::size_t(batch)*n+j]=sum;
        }
    }
    auto hx=gpu::allocate<float>(device,input.size(),memory::upload);
    auto hs=gpu::allocate<float>(device,input.size(),memory::upload);
    auto hy=gpu::allocate<complex32>(device,complex_seed.size(),memory::upload);
    auto hi=gpu::allocate<complex32>(device,arbitrary.size(),memory::upload);
    const auto roots=plan.coefficients();
    auto hc=gpu::allocate<complex32>(device,roots.size(),memory::upload);
    auto dx=gpu::allocate<float>(device,input.size(),memory::device);
    auto dz=gpu::allocate<float>(device,input.size(),memory::device);
    auto dy=gpu::allocate<complex32>(device,complex_seed.size(),memory::device);
    auto dc=gpu::allocate<complex32>(device,roots.size(),memory::device);
    auto ry=gpu::allocate<complex32>(device,complex_seed.size(),memory::readback);
    auto rz=gpu::allocate<float>(device,input.size(),memory::readback);
    hx.write(input); hs.write(real_seed); hy.write(complex_seed); hi.write(arbitrary); hc.write(roots);
    device.begin();
    gpu::copy(device,hx.view(),dx.view()); gpu::copy(device,hc.view(),dc.view());
    device.submit();
    std::vector<float> result(input.size());
    std::vector<complex32> spectrum(complex_seed.size());
    const double bound=4e-6*(1+plan.stages());
    for (auto normalization:{fft_normalization::none,fft_normalization::by_length,fft_normalization::unitary}) {
        const auto inv_norm=normalization==fft_normalization::none?fft_normalization::by_length:
            normalization==fft_normalization::by_length?fft_normalization::none:fft_normalization::unitary;
        const double scale=plan.scale(normalization), inv_scale=plan.scale(inv_norm);
        device.begin();
        gpu::copy(device,hy.view(),dy.view()); gpu::copy(device,hs.view(),dz.view());
        forward(dc.view(),dx.matrix(a,start),dy.matrix(b,packed_start),normalization);
        inverse(dc.view(),dy.matrix(b,packed_start),dz.matrix(a,start),inv_norm);
        gpu::copy(device,dy.view(),ry.view()); gpu::copy(device,dz.view(),rz.view());
        device.submit();
        ry.read(spectrum); rz.read(result);
        for (unsigned batch=0;batch<batches;++batch) {
            double energy=0, magnitude=0, spectral_energy=0;
            for (unsigned j=0;j<n;++j) {
                const auto i=start+batch*a.row_stride+j;
                const double x=input[i], error=std::abs(double(result[i])-x);
                if (!std::isfinite(error) || error>bound)
                    throw std::runtime_error("real FFT round trip mismatch");
                energy+=x*x; magnitude+=std::abs(x); result[i]=guard;
            }
            for (unsigned k=0;k<bins;++k) {
                const auto i=packed_start+batch*b.row_stride+k;
                const bool endpoint=k==0 || (n%2==0 && k==n/2);
                const auto value=wide(spectrum[i]);
                const auto error=std::abs(value-reference[std::size_t(batch)*bins+k]*scale);
                if (!std::isfinite(error) || error>bound*magnitude*scale ||
                    (endpoint && spectrum[i].imag!=0.f))
                    throw std::runtime_error("real FFT half-spectrum mismatch");
                spectral_energy+=(endpoint?1.0:2.0)*std::norm(value);
                spectrum[i]=complex_guard;
            }
            if (std::abs(spectral_energy-energy*n*scale*scale)>bound*energy*n*scale*scale)
                throw std::runtime_error("real FFT Parseval mismatch");
        }
        if (spectrum!=complex_seed || result!=real_seed)
            throw std::runtime_error("real FFT guard modified");
        // Independently supplied Hermitian bins; nonzero imaginary
        // endpoint values exercise the real-signal projection contract.
        device.begin();
        gpu::copy(device,hi.view(),dy.view()); gpu::copy(device,hs.view(),dz.view());
        inverse(dc.view(),dy.matrix(b,packed_start),dz.matrix(a,start),inv_norm);
        gpu::copy(device,dz.view(),rz.view());
        device.submit();
        rz.read(result);
        for (unsigned batch=0;batch<batches;++batch) {
            double magnitude=0;
            for (unsigned k=0;k<bins;++k)
                magnitude+=2*std::abs(wide(arbitrary[packed_start+batch*b.row_stride+k]));
            for (unsigned j=0;j<n;++j) {
                const auto i=start+batch*a.row_stride+j;
                const auto error=std::abs(double(result[i])-inverse_reference[std::size_t(batch)*n+j]*inv_scale);
                if (!std::isfinite(error) || error>bound*magnitude*inv_scale)
                    throw std::runtime_error("independent real inverse FFT mismatch");
                result[i]=guard;
            }
        }
        if (result!=real_seed) throw std::runtime_error("real inverse FFT guard modified");
    }
    device.begin();
    forward(dc.view(),dx.matrix({0,n}),dy.matrix({0,bins}),fft_normalization::none);
    inverse(dc.view(),dy.matrix({0,bins}),dz.matrix({0,n}),fft_normalization::none);
    device.submit();
    std::cout << name << " real FFT: " << n << " x " << batches
              << ", Hermitian spectrum, independent inverse, normalization, Parseval and guards passed\n";
}

template<class Device>
void qualify_real_fourier(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto forward=device.create_pipeline(gpu::kernel::fft_real_forward,shaders);
    auto inverse=device.create_pipeline(gpu::kernel::fft_real_inverse,shaders);
    for (unsigned n:{1u,2u,3u,5u,6u,10u,25u,60u,125u,256u,512u,625u,1000u,2048u}) {
        const real_fft_plan plan(n);
        qualify_real_case(device,plan,"Local",
            [&](auto roots,auto in,auto out,auto norm) {
                gpu::rfft_local(device,forward,plan,roots,in,out,norm);
            },[&](auto roots,auto in,auto out,auto norm) {
                gpu::irfft_local(device,inverse,plan,roots,in,out,norm);
            });
    }
    auto fwd_first=device.create_pipeline(gpu::kernel::fft_real_staged_forward_first,shaders);
    auto fwd_second=device.create_pipeline(gpu::kernel::fft_real_staged_forward_second,shaders);
    auto reconstruct=device.create_pipeline(gpu::kernel::fft_real_reconstruct,shaders);
    auto inv_first=device.create_pipeline(gpu::kernel::fft_real_staged_inverse_first,shaders);
    auto inv_second=device.create_pipeline(gpu::kernel::fft_real_staged_inverse_second,shaders);
    for (auto f:{gpu::fft_factors{2,2},gpu::fft_factors{5,12},
                 gpu::fft_factors{45,60},gpu::fft_factors{125,81},
                 gpu::fft_factors{256,375},gpu::fft_factors{1024,1024}}) {
        const staged_real_fft_plan plan(f.first,f.second);
        const auto layout=gpu::fft_staged_workspace(plan,3);
        auto scratch=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
        auto packed=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
        qualify_real_case(device,plan,"Staged",
            [&](auto roots,auto in,auto out,auto norm) {
                const auto w=gpu::fft_staged_workspace(plan,in.layout().rows);
                gpu::rfft_staged(device,fwd_first,fwd_second,reconstruct,plan,roots,in,out,
                    scratch.matrix(w),packed.matrix(w),norm);
            },[&](auto roots,auto in,auto out,auto norm) {
                const auto w=gpu::fft_staged_workspace(plan,in.layout().rows);
                gpu::irfft_staged(device,inv_first,inv_second,plan,roots,in,out,scratch.matrix(w),norm);
            });
    }
    auto odd_ff=device.create_pipeline(gpu::kernel::fft_real_odd_forward_first,shaders);
    auto odd_fs=device.create_pipeline(gpu::kernel::fft_real_odd_forward_second,shaders);
    auto odd_if=device.create_pipeline(gpu::kernel::fft_real_odd_inverse_first,shaders);
    auto odd_is=device.create_pipeline(gpu::kernel::fft_real_odd_inverse_second,shaders);
    for (auto f:{gpu::fft_factors{3,5},gpu::fft_factors{45,75},
                 gpu::fft_factors{81,125},gpu::fft_factors{625,625}}) {
        const staged_mixed_fft_plan plan(f.first,f.second);
        auto scratch=gpu::allocate<complex32>(device,gpu::fft_staged_workspace(plan,3).span_size(),memory::device);
        qualify_real_case(device,plan,"Odd staged",
            [&](auto roots,auto in,auto out,auto norm) {
                gpu::fft_real_staged(device,odd_ff,odd_fs,plan,roots,in,out,
                    scratch.matrix(gpu::fft_staged_workspace(plan,in.layout().rows)),norm);
            },[&](auto roots,auto in,auto out,auto norm) {
                gpu::fft_real_staged(device,odd_if,odd_is,plan,roots,in,out,
                    scratch.matrix(gpu::fft_staged_workspace(plan,in.layout().rows)),norm);
            });
    }
    auto local=device.create_pipeline(gpu::kernel::fft_local,shaders);
    auto first=device.create_pipeline(gpu::kernel::fft_staged_first,shaders);
    auto second=device.create_pipeline(gpu::kernel::fft_staged_second,shaders);
    auto product=device.create_pipeline(gpu::kernel::fft_bluestein_fused_product,shaders);
    auto blue_f=device.create_pipeline(gpu::kernel::fft_real_bluestein_local_forward,shaders);
    auto blue_i=device.create_pipeline(gpu::kernel::fft_real_bluestein_local_inverse,shaders);
    auto blue_ff=device.create_pipeline(gpu::kernel::fft_real_bluestein_forward_prepare,shaders);
    auto blue_fs=device.create_pipeline(gpu::kernel::fft_real_bluestein_forward_finish,shaders);
    auto blue_if=device.create_pipeline(gpu::kernel::fft_real_bluestein_inverse_prepare,shaders);
    auto blue_is=device.create_pipeline(gpu::kernel::fft_real_bluestein_inverse_finish,shaders);
    for (unsigned n:{1u,2u,7u,14u,127u,254u,509u,512u,521u,1034u,2053u,65521u,524287u}) {
        const bluestein_fft_plan plan(n);
        const auto convolution=plan.convolution_plan();
        const auto m=convolution.length();
        const auto roots=convolution.coefficients();
        const auto kernel=plan.convolution_kernel(plan.coefficients());
        auto hr=gpu::allocate<complex32>(device,roots.size(),memory::upload);
        auto hk=gpu::allocate<complex32>(device,m,memory::upload);
        auto dr=gpu::allocate<complex32>(device,roots.size(),memory::device);
        auto dk=gpu::allocate<complex32>(device,m,memory::device);
        auto spectrum=gpu::allocate<complex32>(device,m,memory::device);
        const auto layout=m>=4?gpu::fft_bluestein_workspace(plan,3):row_major_layout{0,m};
        auto work=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
        auto scratch=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
        hr.write(roots); hk.write(kernel);
        device.begin();
        gpu::copy(device,hr.view(),dr.view()); gpu::copy(device,hk.view(),dk.view());
        if (m<=1024)
            gpu::fft_local(device,local,convolution,dr.view(),dk.matrix({1,m}),spectrum.matrix({1,m}),
                fft_direction::forward,fft_normalization::none);
        else
            gpu::fft_staged(device,first,second,convolution,dr.view(),dk.matrix({1,m}),spectrum.matrix({1,m}),
                scratch.matrix({1,m}),fft_direction::forward,fft_normalization::none);
        device.submit();
        if (m<=1024)
            qualify_real_case(device,plan,"Local Bluestein",
                [&](auto chirp,auto in,auto out,auto norm) {
                    gpu::fft_bluestein_local(device,blue_f,plan,chirp,dr.view(),spectrum.view(),in,out,
                        fft_direction::forward,norm);
                },[&](auto chirp,auto in,auto out,auto norm) {
                    gpu::fft_bluestein_local(device,blue_i,plan,chirp,dr.view(),spectrum.view(),in,out,
                        fft_direction::inverse,norm);
                });
        if (m>=4)
            qualify_real_case(device,plan,"Staged Bluestein",
                [&](auto chirp,auto in,auto out,auto norm) {
                    const auto w=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_fused(device,blue_ff,product,first,blue_fs,plan,chirp,dr.view(),
                        spectrum.view(),in,out,work.matrix(w),scratch.matrix(w),fft_direction::forward,norm);
                },[&](auto chirp,auto in,auto out,auto norm) {
                    const auto w=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_fused(device,blue_if,product,first,blue_is,plan,chirp,dr.view(),
                        spectrum.view(),in,out,work.matrix(w),scratch.matrix(w),fft_direction::inverse,norm);
                });
    }
    auto packed_local_forward=device.create_pipeline(gpu::kernel::fft_packed_bluestein_local_forward,shaders);
    auto packed_local_inverse=device.create_pipeline(gpu::kernel::fft_packed_bluestein_local_inverse,shaders);
    auto packed_forward_prepare=device.create_pipeline(gpu::kernel::fft_packed_bluestein_forward_prepare,shaders);
    auto packed_forward_finish=device.create_pipeline(gpu::kernel::fft_bluestein_fused_finish,shaders);
    auto packed_inverse_prepare=device.create_pipeline(gpu::kernel::fft_packed_bluestein_inverse_prepare,shaders);
    auto packed_inverse_finish=device.create_pipeline(gpu::kernel::fft_packed_bluestein_inverse_finish,shaders);
    auto packed_tiled_forward_prepare=device.create_pipeline(gpu::kernel::fft_packed_bluestein_tiled_forward_prepare,shaders);
    auto packed_tiled_forward_finish=device.create_pipeline(gpu::kernel::fft_bluestein_fused_tiled_finish,shaders);
    auto packed_tiled_inverse_prepare=device.create_pipeline(gpu::kernel::fft_packed_bluestein_tiled_inverse_prepare,shaders);
    auto packed_tiled_inverse_finish=device.create_pipeline(gpu::kernel::fft_packed_bluestein_tiled_inverse_finish,shaders);
    auto tiled_first=device.create_pipeline(gpu::kernel::fft_staged_tiled_first,shaders);
    auto tiled_product=device.create_pipeline(gpu::kernel::fft_bluestein_fused_tiled_product,shaders);
    for (unsigned n:{2u,14u,254u,512u,1018u,1034u,4106u,131042u,1048574u}) {
        const packed_real_bluestein_plan plan(n);
        const auto convolution=plan.convolution_plan();
        const auto m=convolution.length();
        const auto roots=convolution.coefficients();
        const auto kernel=plan.convolution_kernel(plan.coefficients());
        auto hr=gpu::allocate<complex32>(device,roots.size(),memory::upload);
        auto hk=gpu::allocate<complex32>(device,m,memory::upload);
        auto dr=gpu::allocate<complex32>(device,roots.size(),memory::device);
        auto dk=gpu::allocate<complex32>(device,m,memory::device);
        auto spectrum=gpu::allocate<complex32>(device,m,memory::device);
        const auto layout=m>=4?gpu::fft_bluestein_workspace(plan,3):row_major_layout{0,m};
        auto work=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
        auto scratch=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
        hr.write(roots); hk.write(kernel);
        device.begin();
        gpu::copy(device,hr.view(),dr.view()); gpu::copy(device,hk.view(),dk.view());
        if (m<=1024)
            gpu::fft_local(device,local,convolution,dr.view(),dk.matrix({1,m}),spectrum.matrix({1,m}),
                fft_direction::forward,fft_normalization::none);
        else
            gpu::fft_staged(device,first,second,convolution,dr.view(),dk.matrix({1,m}),spectrum.matrix({1,m}),
                scratch.matrix({1,m}),fft_direction::forward,fft_normalization::none);
        device.submit();
        if (m<=1024)
            qualify_real_case(device,plan,"Local packed Bluestein",
                [&](auto coeff,auto in,auto out,auto norm) {
                    gpu::fft_bluestein_local(device,packed_local_forward,plan,coeff,dr.view(),spectrum.view(),in,out,norm);
                },[&](auto coeff,auto in,auto out,auto norm) {
                    gpu::fft_bluestein_local(device,packed_local_inverse,plan,coeff,dr.view(),spectrum.view(),in,out,norm);
                });
        if (m>=4)
            qualify_real_case(device,plan,"Staged packed Bluestein",
                [&](auto coeff,auto in,auto out,auto norm) {
                    const auto w=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_packed(device,packed_forward_prepare,product,first,packed_forward_finish,
                        reconstruct,plan,coeff,dr.view(),spectrum.view(),in,out,work.matrix(w),scratch.matrix(w),norm);
                },[&](auto coeff,auto in,auto out,auto norm) {
                    const auto w=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_packed(device,packed_inverse_prepare,product,first,packed_inverse_finish,
                        reconstruct,plan,coeff,dr.view(),spectrum.view(),in,out,work.matrix(w),scratch.matrix(w),norm);
                });
        if (m>=16)
            qualify_real_case(device,plan,"Tiled packed Bluestein",
                [&](auto coeff,auto in,auto out,auto norm) {
                    const auto w=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_packed<4>(device,packed_tiled_forward_prepare,tiled_product,tiled_first,
                        packed_tiled_forward_finish,reconstruct,plan,coeff,dr.view(),spectrum.view(),in,out,
                        work.matrix(w),scratch.matrix(w),norm);
                },[&](auto coeff,auto in,auto out,auto norm) {
                    const auto w=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_packed<4>(device,packed_tiled_inverse_prepare,tiled_product,tiled_first,
                        packed_tiled_inverse_finish,reconstruct,plan,coeff,dr.view(),spectrum.view(),in,out,
                        work.matrix(w),scratch.matrix(w),norm);
                });
    }
}

// Schedule bits select explicit permutations before the y and z FFTs.
// A zero bit retains the current physical order and uses column FFTs.
struct fourier_grid_case { unsigned nz,ny,nx,batches; };

template<class T, class Device, class Run>
void exercise_fourier_nd(Device& device, const std::filesystem::path& shaders,
                         std::span<const fourier_grid_case> cases, Run run) {
    using gpu::memory;
    constexpr bool real=std::is_same_v<T,float>;
    constexpr complex32 guard{-12345.f,98765.f};
    const T signal_guard=[] {
        if constexpr (real) return -12345.f;
        else return complex32{-12345.f,98765.f};
    }();
    const auto wide=[](auto z) -> std::complex<double> {
        if constexpr (std::is_same_v<decltype(z),complex32>) return {z.real,z.imag};
        else return {double(z),0.0};
    };
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(T));
    const auto cs=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    auto mixed=device.create_pipeline(gpu::kernel::fft_mixed,shaders);
    auto columns=device.create_pipeline(gpu::kernel::fft_mixed_columns,shaders);
    auto transpose=device.create_pipeline(gpu::kernel::matrix_transpose_64,shaders);
    auto rfft=device.create_pipeline(gpu::kernel::fft_real_forward,shaders);
    auto irfft=device.create_pipeline(gpu::kernel::fft_real_inverse,shaders);
    constexpr auto fwd=fft_direction::forward, inv=fft_direction::inverse;
    constexpr auto none=fft_normalization::none, normalized=fft_normalization::by_length;
    for (const auto [nz,ny,nx,batches]:cases) {
        const unsigned bins=real?nx/2+1:nx;
        const bool volume=nz!=1;
        const row_major_layout signal{batches*nz*ny,nx,nx+3};
        const row_major_layout a{batches*nz*ny,bins}, b{batches*nz*bins,ny},
                               planes{batches*nz,ny*bins}, c{batches*bins*ny,nz};
        const mixed_radix_fft_plan px(nx), py(ny), pz(nz);
        const real_fft_plan pr(nx);
        const auto rx=px.coefficients(), ry=py.coefficients(), root_z=pz.coefficients();
        std::vector<T> input(start+signal.span_size()+3,signal_guard), seed(input.size(),signal_guard);
        double input_energy=0;
        for (unsigned batch=0;batch<batches;++batch) {
            for (unsigned row=0;row<nz*ny;++row)
                for (unsigned x=0;x<nx;++x)
                    input[start+(batch*nz*ny+row)*signal.row_stride+x]=T{};
            const unsigned zs[]{0,nz/2,nz-1}, ys[]{0,ny/2,ny-1}, xs[]{0,nx/3,nx-1};
            const complex32 amplitudes[]{{1.f+float(batch)/4.f,real?0.f:0.25f},
                                         {-0.5f,real?0.f:-0.125f},{0.125f,real?0.f:0.5f}};
            for (unsigned j=0;j<3;++j) {
                const auto i=start+((batch*nz+zs[j])*ny+ys[j])*signal.row_stride+xs[j];
                if constexpr (real) input[i]=amplitudes[j].real;
                else input[i]=amplitudes[j];
                input_energy+=std::norm(wide(amplitudes[j]));
            }
        }
        auto hx=gpu::allocate<T>(device,input.size(),memory::upload);
        auto hz=gpu::allocate<T>(device,seed.size(),memory::upload);
        auto dx=gpu::allocate<T>(device,input.size(),memory::device);
        auto dz=gpu::allocate<T>(device,seed.size(),memory::device);
        auto rz=gpu::allocate<T>(device,seed.size(),memory::readback);
        auto hcx=gpu::allocate<complex32>(device,rx.size(),memory::upload);
        auto hcy=gpu::allocate<complex32>(device,ry.size(),memory::upload);
        auto hcz=gpu::allocate<complex32>(device,root_z.size(),memory::upload);
        auto dcx=gpu::allocate<complex32>(device,rx.size(),memory::device);
        auto dcy=gpu::allocate<complex32>(device,ry.size(),memory::device);
        auto dcz=gpu::allocate<complex32>(device,root_z.size(),memory::device);
        auto da=gpu::allocate<complex32>(device,a.span_size(),memory::device);
        auto db=gpu::allocate<complex32>(device,a.span_size(),memory::device);
        hx.write(input); hz.write(seed); hcx.write(rx); hcy.write(ry); hcz.write(root_z);
        device.begin();
        gpu::copy(device,hx.view(),dx.view()); gpu::copy(device,hcx.view(),dcx.view());
        gpu::copy(device,hcy.view(),dcy.view()); gpu::copy(device,hcz.view(),dcz.view());
        device.submit();
        // Compute the analytic spectrum once; only its physical placement
        // changes between schedules.
        std::vector<complex32> reference(a.span_size());
        for (unsigned batch=0;batch<batches;++batch) {
            const unsigned zs[]{0,nz/2,nz-1}, ys[]{0,ny/2,ny-1}, xs[]{0,nx/3,nx-1};
            for (unsigned z=0;z<nz;++z)
                for (unsigned y=0;y<ny;++y)
                    for (unsigned x=0;x<bins;++x) {
                        std::complex<double> value{};
                        for (unsigned j=0;j<3;++j) {
                            const double phase=-2*std::numbers::pi_v<double>*
                                (double(xs[j])*x/nx+double(ys[j])*y/ny+double(zs[j])*z/nz);
                            const auto i=start+((batch*nz+zs[j])*ny+ys[j])*signal.row_stride+xs[j];
                            value+=wide(input[i])*std::complex<double>(std::cos(phase),std::sin(phase));
                        }
                        reference[((batch*nz+z)*ny+y)*bins+x]={float(value.real()),float(value.imag())};
                    }
        }
        for (unsigned schedule=0;schedule<(volume?4u:2u);++schedule) {
            const bool transpose_y=(schedule&1u)!=0, transpose_z=(schedule&2u)!=0;
            const auto physical=volume?(transpose_z?c:planes):(transpose_y?b:a);
            const row_major_layout spectrum{physical.rows,physical.cols,physical.cols+5};
            std::vector<complex32> spectral_seed(cs+spectrum.span_size()+3,guard), expected=spectral_seed;
            const auto index=[&](unsigned batch,unsigned z,unsigned y,unsigned x) {
                const unsigned xy=transpose_y?x*ny+y:y*bins+x;
                if (volume)
                    return cs+(transpose_z?(batch*ny*bins+xy)*spectrum.row_stride+z:
                                            (batch*nz+z)*spectrum.row_stride+xy);
                return cs+(transpose_y?(batch*bins+x)*spectrum.row_stride+y:
                                        (batch*ny+y)*spectrum.row_stride+x);
            };
            for (unsigned batch=0;batch<batches;++batch)
                for (unsigned z=0;z<nz;++z)
                    for (unsigned y=0;y<ny;++y)
                        for (unsigned x=0;x<bins;++x)
                            expected[index(batch,z,y,x)]=reference[((batch*nz+z)*ny+y)*bins+x];
            auto hs=gpu::allocate<complex32>(device,spectral_seed.size(),memory::upload);
            auto he=gpu::allocate<complex32>(device,expected.size(),memory::upload);
            auto ds=gpu::allocate<complex32>(device,expected.size(),memory::device);
            auto rs=gpu::allocate<complex32>(device,expected.size(),memory::readback);
            hs.write(spectral_seed); he.write(expected);
            std::vector<complex32> actual(expected.size());
            const auto forward_prepare=[&] {
                device.begin();
                gpu::copy(device,hs.view(),ds.view());
                device.submit();
            };
            const auto forward_record=[&] {
                if constexpr (real)
                    gpu::rfft_local(device,rfft,pr,dcx.view(),dx.matrix(signal,start),da.matrix(a),none);
                else
                    gpu::fft_local(device,mixed,px,dcx.view(),dx.matrix(signal,start),da.matrix(a),fwd,none);
                if (!volume) {
                    if (transpose_y) {
                        gpu::transpose_matrices_64(device,transpose,da.matrix(a),db.matrix(b),batches);
                        gpu::fft_local(device,mixed,py,dcy.view(),db.matrix(b),ds.matrix(spectrum,cs),fwd,none);
                    } else
                        gpu::fft_columns(device,columns,py,dcy.view(),da.matrix(a),ds.matrix(spectrum,cs),fwd,none);
                    return;
                }
                // y-transposed data is in da; strided y data is in db.
                if (transpose_y) {
                    gpu::transpose_matrices_64(device,transpose,da.matrix(a),db.matrix(b),batches*nz);
                    gpu::fft_local(device,mixed,py,dcy.view(),db.matrix(b),da.matrix(b),fwd,none);
                } else
                    gpu::fft_columns(device,columns,py,dcy.view(),da.matrix(a),db.matrix(a),fwd,none);
                auto& y_result=transpose_y?da:db;
                auto& alternate=transpose_y?db:da;
                if (transpose_z) {
                    gpu::transpose_matrices_64(device,transpose,y_result.matrix(planes),alternate.matrix(c),batches);
                    gpu::fft_local(device,mixed,pz,dcz.view(),alternate.matrix(c),ds.matrix(spectrum,cs),fwd,none);
                } else
                    gpu::fft_columns(device,columns,pz,dcz.view(),y_result.matrix(planes),ds.matrix(spectrum,cs),fwd,none);
            };
            const auto forward_verify=[&] {
                device.begin(); gpu::copy(device,ds.view(),rs.view()); device.submit();
                rs.read(actual);
                double spectral_energy=0;
                for (unsigned batch=0;batch<batches;++batch)
                    for (unsigned z=0;z<nz;++z)
                        for (unsigned y=0;y<ny;++y)
                            for (unsigned x=0;x<bins;++x) {
                                const auto i=index(batch,z,y,x);
                                const auto err=std::abs(wide(actual[i])-wide(expected[i]));
                                if (!std::isfinite(err) || err>5e-5)
                                    throw std::runtime_error("multidimensional Fourier spectrum mismatch");
                                const bool endpoint=x==0 || (nx%2==0 && x==nx/2);
                                spectral_energy+=(real && !endpoint?2.0:1.0)*std::norm(wide(actual[i]));
                                actual[i]=guard;
                            }
                if (actual!=spectral_seed) throw std::runtime_error("multidimensional Fourier spectrum guard modified");
                const double target_energy=input_energy*nx*ny*nz;
                if (std::abs(spectral_energy-target_energy)>5e-5*target_energy)
                    throw std::runtime_error("multidimensional Fourier Parseval mismatch");
                return 0u;
            };
            run(real?"nd_fft_real":"nd_fft_complex",fourier_grid_case{nz,ny,nx,batches},schedule,0u,
                forward_prepare,forward_record,forward_verify);
            // Independently prepared spectrum in the selected physical order.
            const auto inverse_prepare=[&] {
                device.begin();
                gpu::copy(device,he.view(),ds.view()); gpu::copy(device,hz.view(),dz.view());
                device.submit();
            };
            const auto inverse_record=[&] {
                if (volume) {
                    if (transpose_z) {
                        gpu::fft_local(device,mixed,pz,dcz.view(),ds.matrix(spectrum,cs),da.matrix(c),inv,normalized);
                        gpu::transpose_matrices_64(device,transpose,da.matrix(c),db.matrix(planes),batches);
                    } else
                        gpu::fft_columns(device,columns,pz,dcz.view(),ds.matrix(spectrum,cs),db.matrix(planes),inv,normalized);
                    if (transpose_y) {
                        gpu::fft_local(device,mixed,py,dcy.view(),db.matrix(b),da.matrix(b),inv,normalized);
                        gpu::transpose_matrices_64(device,transpose,da.matrix(b),db.matrix(a),batches*nz);
                    } else
                        gpu::fft_columns(device,columns,py,dcy.view(),db.matrix(a),da.matrix(a),inv,normalized);
                } else if (transpose_y) {
                    gpu::fft_local(device,mixed,py,dcy.view(),ds.matrix(spectrum,cs),da.matrix(b),inv,normalized);
                    gpu::transpose_matrices_64(device,transpose,da.matrix(b),db.matrix(a),batches);
                } else
                    gpu::fft_columns(device,columns,py,dcy.view(),ds.matrix(spectrum,cs),da.matrix(a),inv,normalized);
                auto& x_input=transpose_y?db:da;
                if constexpr (real)
                    gpu::irfft_local(device,irfft,pr,dcx.view(),x_input.matrix(a),dz.matrix(signal,start),normalized);
                else
                    gpu::fft_local(device,mixed,px,dcx.view(),x_input.matrix(a),dz.matrix(signal,start),inv,normalized);
            };
            std::vector<T> result(seed.size());
            const auto inverse_verify=[&] {
                device.begin(); gpu::copy(device,dz.view(),rz.view()); device.submit();
                rz.read(result);
                for (unsigned row=0;row<batches*nz*ny;++row)
                    for (unsigned x=0;x<nx;++x) {
                        const auto i=start+row*signal.row_stride+x;
                        const auto err=std::abs(wide(result[i])-wide(input[i]));
                        if (!std::isfinite(err) || err>5e-5)
                            throw std::runtime_error("multidimensional Fourier independent inverse mismatch");
                        result[i]=signal_guard;
                    }
                if (result!=seed) throw std::runtime_error("multidimensional Fourier signal guard modified");
                return 0u;
            };
            run(real?"nd_fft_real":"nd_fft_complex",fourier_grid_case{nz,ny,nx,batches},schedule,1u,
                inverse_prepare,inverse_record,inverse_verify);
        }
    }
}

template<class T, class Device>
void qualify_fourier_nd(Device& device, const std::filesystem::path& shaders) {
    constexpr fourier_grid_case cases[]{{1,3,5,3},{1,8,12,3},{1,25,60,3},
        {1,27,32,3},{1,32,16,3},{3,5,8,3},{4,12,15,3},{8,25,60,3},
        {15,16,32,3},{32,27,40,3}};
    exercise_fourier_nd<T>(device,shaders,cases,[&](std::string_view op,fourier_grid_case grid,
        unsigned schedule,unsigned direction,auto prepare,auto record,auto verify) {
        prepare(); device.begin(); record(); device.submit(); verify();
        std::cout << op << ": " << grid.nz << " x " << grid.ny << " x " << grid.nx
                  << " x " << grid.batches << ", schedule " << schedule
                  << (direction?", independent inverse":", spectrum and Parseval") << ", guards passed\n";
    });
}

template<class Device>
void qualify_fourier(Device& device, const std::filesystem::path& shaders) {
    qualify_fourier_nd<complex32>(device,shaders);
    qualify_fourier_nd<float>(device,shaders);
    qualify_real_fourier(device,shaders);
    using gpu::memory;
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
    for (unsigned n:{1u,2u,4u,16u,128u,256u,512u,1024u}) {
        const radix2_fft_plan plan(n);
        qualify_fourier_case(device,plan,"Local",false,[&](auto roots,auto in,auto out,auto direction,auto normalization) {
            gpu::fft_local(device,local,plan,roots,in,out,direction,normalization);
        });
    }
    for (unsigned n:{4u,32u,256u,512u,1024u,2048u,8192u,65536u,1048576u}) {
        const radix2_fft_plan plan(n);
        const auto workspace=gpu::fft_staged_workspace(plan,3);
        auto scratch=gpu::allocate<complex32>(device,workspace.span_size(),memory::device);
        qualify_fourier_case(device,plan,"Staged",true,[&](auto roots,auto in,auto out,auto direction,auto normalization) {
            gpu::fft_staged(device,first,second,plan,roots,in,out,
                scratch.matrix(gpu::fft_staged_workspace(plan,in.layout().rows)),direction,normalization);
        });
        if (n>=16)
            qualify_fourier_case(device,plan,"Tiled staged",true,[&](auto roots,auto in,auto out,auto direction,auto normalization) {
                gpu::fft_staged<4>(device,tiled_first,tiled_second,plan,roots,in,out,
                    scratch.matrix(gpu::fft_staged_workspace(plan,in.layout().rows)),direction,normalization);
            });
    }
    for (unsigned n:{1u,3u,5u,6u,9u,10u,15u,25u,45u,60u,75u,125u,243u,625u,900u,1000u,1024u}) {
        const mixed_radix_fft_plan plan(n);
        qualify_fourier_case(device,plan,"Mixed-radix",false,[&](auto roots,auto in,auto out,auto direction,auto normalization) {
            gpu::fft_local(device,mixed,plan,roots,in,out,direction,normalization);
        });
    }
    // Both factor orders, pure odd radices, mixed factors and the
    // largest all-smooth factor pair within the local tile extent.
    for (const auto f:{gpu::fft_factors{3,5},gpu::fft_factors{45,60},
                       gpu::fft_factors{60,45},gpu::fft_factors{81,125},
                       gpu::fft_factors{125,81},gpu::fft_factors{256,375},
                       gpu::fft_factors{1000,1000},gpu::fft_factors{1024,1024}}) {
        const staged_mixed_fft_plan plan(f.first,f.second);
        const auto layout=gpu::fft_staged_workspace(plan,3);
        auto scratch=gpu::allocate<complex32>(device,layout.span_size(),memory::device);
        qualify_fourier_case(device,plan,"Staged mixed-radix",true,
            [&](auto roots,auto in,auto out,auto direction,auto normalization) {
                gpu::fft_staged(device,mixed_first,mixed_second,plan,roots,in,out,
                    scratch.matrix(gpu::fft_staged_workspace(plan,in.layout().rows)),direction,normalization);
            });
    }
    for (unsigned n:{1u,7u,11u,17u,31u,49u,127u,257u,509u,512u,521u,1031u,2053u,65521u,524287u}) {
        const bluestein_fft_plan plan(n);
        const auto convolution=plan.convolution_plan();
        const auto m=convolution.length();
        const bool staged=m>1024;
        const auto chirp=plan.coefficients();
        const auto roots=convolution.coefficients();
        const auto kernel=plan.convolution_kernel(chirp);
        auto hr=gpu::allocate<complex32>(device,roots.size(),memory::upload);
        auto hk=gpu::allocate<complex32>(device,m,memory::upload);
        auto dr=gpu::allocate<complex32>(device,roots.size(),memory::device);
        auto dk=gpu::allocate<complex32>(device,m,memory::device);
        auto spectrum=gpu::allocate<complex32>(device,m,memory::device);
        const auto workspace=m>=4?gpu::fft_bluestein_workspace(plan,3):row_major_layout{0,m};
        auto work=gpu::allocate<complex32>(device,workspace.span_size(),memory::device);
        auto scratch=gpu::allocate<complex32>(device,workspace.span_size(),memory::device);
        hr.write(roots); hk.write(kernel);
        device.begin();
        gpu::copy(device,hr.view(),dr.view()); gpu::copy(device,hk.view(),dk.view());
        if (staged)
            gpu::fft_staged(device,first,second,convolution,dr.view(),dk.matrix({1,m}),
                spectrum.matrix({1,m}),scratch.matrix({1,m}),fft_direction::forward,fft_normalization::none);
        else
            gpu::fft_local(device,local,convolution,dr.view(),dk.matrix({1,m}),
                spectrum.matrix({1,m}),fft_direction::forward,fft_normalization::none);
        device.submit();
        if (!staged)
            qualify_fourier_case(device,plan,"Local Bluestein",false,
                [&](auto coefficients,auto in,auto out,auto direction,auto normalization) {
                    gpu::fft_bluestein_local(device,blue_local,plan,coefficients,dr.view(),
                        spectrum.view(),in,out,direction,normalization);
                });
        if (m>=4)
            qualify_fourier_case(device,plan,"Fused Bluestein",true,
                [&](auto coefficients,auto in,auto out,auto direction,auto normalization) {
                    const auto layout=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_fused(device,fused_prepare,fused_product,first,fused_finish,
                        plan,coefficients,dr.view(),spectrum.view(),in,out,work.matrix(layout),
                        scratch.matrix(layout),direction,normalization);
                });
        if (m>=16)
            qualify_fourier_case(device,plan,"Tiled fused Bluestein",true,
                [&](auto coefficients,auto in,auto out,auto direction,auto normalization) {
                    const auto layout=gpu::fft_bluestein_workspace(plan,in.layout().rows);
                    gpu::fft_bluestein_fused<4>(device,fused_tiled_prepare,fused_tiled_product,tiled_first,
                        fused_tiled_finish,plan,coefficients,dr.view(),spectrum.view(),in,out,
                        work.matrix(layout),scratch.matrix(layout),direction,normalization);
                });
    }
}

}
