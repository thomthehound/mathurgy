#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/fourier.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <complex>
#include <numbers>

namespace mathurgy::qualification {

template<class Device>
void qualify_fourier(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto pipeline=device.create_pipeline(gpu::kernel::fft_local,shaders);
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    constexpr complex32 guard{-12345.f,98765.f};
    constexpr unsigned batches=3;
    const auto wide=[](complex32 z){return std::complex<double>(z.real,z.imag);};
    for (unsigned n:{1u,2u,4u,16u,128u,256u,512u,1024u}) {
        const radix2_fft_plan plan(n);
        const row_major_layout a{batches,n,n+3}, b{batches,n,n+5};
        std::vector<complex32> input(start+a.span_size()+3,guard), seed(start+b.span_size()+3,guard);
        for (unsigned j=0;j<n;++j) {
            input[start+j]=j==n/2?complex32{1.f,-0.5f}:complex32{};
            const double angle=2*std::numbers::pi_v<double>*double(j*(n/4))/n;
            input[start+a.row_stride+j]={float(std::cos(angle)),float(std::sin(angle))};
            input[start+2*a.row_stride+j]={float(int((7*j+3)%17)-8)/11.f,
                                          float(int((13*j+5)%19)-9)/13.f};
        }
        auto hx=gpu::allocate<complex32>(device,input.size(),memory::upload);
        auto hz=gpu::allocate<complex32>(device,seed.size(),memory::upload);
        auto hc=gpu::allocate<complex32>(device,plan.coefficient_count(),memory::upload);
        auto dx=gpu::allocate<complex32>(device,input.size(),memory::device);
        auto dy=gpu::allocate<complex32>(device,seed.size(),memory::device);
        auto dz=gpu::allocate<complex32>(device,input.size(),memory::device);
        auto dc=gpu::allocate<complex32>(device,plan.coefficient_count(),memory::device);
        auto ry=gpu::allocate<complex32>(device,seed.size(),memory::readback);
        auto rz=gpu::allocate<complex32>(device,input.size(),memory::readback);
        const auto roots=plan.coefficients();
        hx.write(input); hz.write(seed); hc.write(roots);
        device.begin();
        gpu::copy(device,hx.view(),dx.view());
        gpu::copy(device,hz.view(),dy.view());
        gpu::copy(device,hx.view(),dz.view());
        gpu::copy(device,hc.view(),dc.view());
        device.submit();
        for (const auto normalization:{fft_normalization::none,fft_normalization::unitary,fft_normalization::by_length}) {
            const double scale=normalization==fft_normalization::none?1.0:
                normalization==fft_normalization::unitary?1.0/std::sqrt(double(n)):1.0/n;
            const auto inverse_normalization=normalization==fft_normalization::none?fft_normalization::by_length:
                normalization==fft_normalization::by_length?fft_normalization::none:fft_normalization::unitary;
            device.begin();
            gpu::copy(device,hz.view(),dy.view());
            gpu::copy(device,hx.view(),dz.view());
            gpu::fft_local(device,pipeline,plan,dc.view(),dx.matrix(a,start),dy.matrix(b,start),
                           fft_direction::forward,normalization);
            gpu::fft_local(device,pipeline,plan,dc.view(),dy.matrix(b,start),dz.matrix(a,start),
                           fft_direction::inverse,inverse_normalization);
            gpu::copy(device,dy.view(),ry.view()); gpu::copy(device,dz.view(),rz.view());
            device.submit();
            std::vector<complex32> spectrum(seed.size()), roundtrip(input.size());
            ry.read(spectrum); rz.read(roundtrip);
            auto spectrum_guards=spectrum, roundtrip_guards=roundtrip, input_guards=input;
            for (unsigned batch=0;batch<batches;++batch) {
                double magnitude=0, energy=0, spectrum_energy=0;
                for (unsigned j=0;j<n;++j) {
                    const auto z=wide(input[start+batch*a.row_stride+j]);
                    magnitude+=std::abs(z); energy+=std::norm(z);
                }
                for (unsigned k=0;k<n;++k) {
                    std::complex<double> expected{};
                    for (unsigned j=0;j<n;++j) {
                        const double angle=-2*std::numbers::pi_v<double>*double(j)*double(k)/n;
                        expected+=wide(input[start+batch*a.row_stride+j])*
                                  std::complex<double>(std::cos(angle),std::sin(angle));
                    }
                    expected*=scale;
                    const auto i=start+batch*b.row_stride+k, q=start+batch*a.row_stride+k;
                    const auto error=std::abs(wide(spectrum[i])-expected);
                    if (!std::isfinite(error) || error>3e-6*(1+plan.stages())*magnitude*scale)
                        throw std::runtime_error("FFT direct DFT mismatch");
                    const auto back_error=std::abs(wide(roundtrip[q])-wide(input[q]));
                    if (!std::isfinite(back_error) || back_error>4e-6*(1+plan.stages()))
                        throw std::runtime_error("FFT round trip mismatch");
                    spectrum_energy+=std::norm(wide(spectrum[i]));
                    spectrum_guards[i]=guard; roundtrip_guards[q]=guard; input_guards[q]=guard;
                }
                if (std::abs(spectrum_energy-energy*n*scale*scale)>5e-6*(1+plan.stages())*energy*n*scale*scale)
                    throw std::runtime_error("FFT Parseval mismatch");
            }
            if (spectrum_guards!=seed || roundtrip_guards!=input_guards)
                throw std::runtime_error("FFT pitch or guard modified");
        }
        device.begin();
        gpu::fft_local(device,pipeline,plan,dc.view(),dx.matrix({0,n}),dy.matrix({0,n}),
                       fft_direction::forward,fft_normalization::none);
        device.submit();
        std::cout << "Local complex FFT: " << n << " x " << batches
                  << ", DFT, round trip, normalization, Parseval and guards passed\n";
    }
}
}
