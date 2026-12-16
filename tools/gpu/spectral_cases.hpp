#pragma once
#include <mathurgy/gpu/spectral.hpp>
#include <mathurgy/gpu/field.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <array>
#include <numeric>
#include <functional>
#include <filesystem>
#include <iostream>

namespace mathurgy::qualification {

// Anisotropic periodic manufactured solutions, including a constant-only
// source, nonzero means, oblique modes and Nyquist modes. Both transforms
// and the diagonal application remain in one resident command sequence.
template<gpu::poisson_operator Operator=gpu::poisson_operator::continuous,class Device,class Run>
void exercise_periodic_poisson(Device& device,const std::filesystem::path& shaders,
                               std::span<const unsigned> lengths,std::span<const double> periods,
                               std::span<const unsigned> schedules,unsigned batches,Run run) {
    using gpu::memory;
    auto forward=device.create_pipeline(gpu::kernel::fft_real_forward,shaders);
    auto inverse=device.create_pipeline(gpu::kernel::fft_real_inverse,shaders);
    auto rows=device.create_pipeline(gpu::kernel::fft_mixed,shaders);
    auto columns=device.create_pipeline(gpu::kernel::fft_mixed_columns,shaders);
    auto transpose=device.create_pipeline(gpu::kernel::matrix_transpose_64,shaders);
    auto scale=device.create_pipeline(gpu::kernel::spectral_diagonal,shaders);
    constexpr float guard=-12345.f;
    constexpr complex32 complex_guard{guard,98765.f};
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto cs=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    const auto rank=lengths.size();
    const auto n=lengths[0];
    const auto cells=std::accumulate(lengths.begin(),lengths.end(),std::size_t{1},std::multiplies<>{});
    const row_major_layout signal{batches*cells/n,n,n+3};
    std::vector<float> source(start+signal.span_size()+3,guard), expected=source, seed=source;
    std::vector<unsigned> coordinate(rank);
    // Wave vectors are signed logical modes, not storage indices.
    std::vector<std::array<int,3>> modes(rank);
    std::array<double,3> lambda{};
    for (std::size_t a=0;a<rank;++a) {
        const auto extent=lengths[a];
        modes[a]={extent>1?(a%2?-1:1):0,
                  extent>4?(a%2?2:-2):0,
                  static_cast<int>(std::min(extent/2,16u))};
        for (unsigned j=0;j<3;++j) {
            if constexpr (Operator==gpu::poisson_operator::centered_difference) {
                const double angle=2.0*std::numbers::pi_v<double>*modes[a][j]/extent;
                const double inv_h=double(extent)/periods[a];
                lambda[j]+=2.0*(1.0-std::cos(angle))*inv_h*inv_h;
            } else {
                const double k=2.0*std::numbers::pi_v<double>*modes[a][j]/periods[a];
                lambda[j]+=k*k;
            }
        }
    }
    // Distinct mixtures on repeated invocations; the final grid in a
    // multi-grid population is pure nullspace.
    const auto manufacture=[&](unsigned repetition) {
        for (unsigned batch=0;batch<batches;++batch) {
            const double factor=batches>1 && batch==batches-1?0.0:double(1+batch%4)*(repetition?-.75:1.0);
            for (std::size_t i=0;i<cells;++i) {
                auto q=i;
                for (std::size_t a=0;a<rank;++a) {
                    coordinate[a]=static_cast<unsigned>(q%lengths[a]); q/=lengths[a];
                }
                double u=0.0, f=3.0+batch+repetition;
                for (unsigned j=0;j<3;++j) {
                    if (lambda[j]==0.0) continue;
                    double cycles=0.0;
                    for (std::size_t a=0;a<rank;++a)
                        cycles+=double(modes[a][j])*coordinate[a]/lengths[a];
                    const double phase=2.0*std::numbers::pi_v<double>*cycles;
                    const double v=factor*(j==0?std::sin(phase):j==1?.375*std::cos(phase):.125*std::cos(phase));
                    u+=v; f+=lambda[j]*v;
                }
                const auto k=start+(batch*cells/n+i/n)*signal.row_stride+i%n;
                source[k]=static_cast<float>(f);
                expected[k]=static_cast<float>(u);
            }
        }
    };
    using Roots=decltype(gpu::allocate<complex32>(device,0,memory::device));
    using View=decltype(std::declval<Roots&>().view());
    std::vector<Roots> host_roots,roots;
    host_roots.reserve(rank); roots.reserve(rank);
    for (auto length:lengths) {
        const auto table=mathurgy::detail::fft_full_roots(length);
        host_roots.push_back(gpu::allocate<complex32>(device,table.size(),memory::upload));
        roots.push_back(gpu::allocate<complex32>(device,table.size(),memory::device));
        host_roots.back().write(table);
    }
    std::vector<View> coefficients;
    coefficients.reserve(rank);
    device.begin();
    for (std::size_t a=0;a<rank;++a) {
        coefficients.push_back(roots[a].view());
        gpu::copy(device,host_roots[a].view(),coefficients.back());
    }
    device.submit();
    auto hf=gpu::allocate<float>(device,source.size(),memory::upload);
    auto hg=gpu::allocate<float>(device,seed.size(),memory::upload);
    auto df=gpu::allocate<float>(device,source.size(),memory::device);
    auto du=gpu::allocate<float>(device,seed.size(),memory::device);
    auto ru=gpu::allocate<float>(device,seed.size(),memory::readback);
    hg.write(seed);
    std::vector<float> observed(seed.size());
    const auto packed=batches*cells/n*(n/2+1);
    auto da=gpu::allocate<complex32>(device,rank>1?packed:0,memory::device);
    auto db=gpu::allocate<complex32>(device,rank>1?packed:0,memory::device);
    const std::array<View,2> workspace{da.view(),db.view()};
    for (auto schedule:schedules) {
        std::vector<gpu::fft_grid_axis> axes;
        for (std::size_t a=1;a<rank;++a)
            axes.push_back({lengths[a],(schedule&(1u<<(a-1)))?
                gpu::fft_axis_access::transposed:gpu::fft_axis_access::strided});
        const gpu::fft_grid_plan<real_fft_plan> plan(real_fft_plan(n),axes,batches);
        const auto physical=plan.spectrum_layout();
        const row_major_layout spectrum{physical.rows,physical.cols,physical.cols+5};
        const auto diagonal=gpu::periodic_poisson_diagonal(plan,periods,Operator);
        auto hd=gpu::allocate<float>(device,diagonal.size(),memory::upload);
        auto dd=gpu::allocate<float>(device,diagonal.size(),memory::device);
        std::vector<complex32> spectral_seed(cs+spectrum.span_size()+3,complex_guard),
                               spectral_result(spectral_seed.size());
        auto hs=gpu::allocate<complex32>(device,spectral_seed.size(),memory::upload);
        auto ds=gpu::allocate<complex32>(device,spectral_seed.size(),memory::device);
        auto rs=gpu::allocate<complex32>(device,spectral_seed.size(),memory::readback);
        hd.write(diagonal); hs.write(spectral_seed);
        device.begin(); gpu::copy(device,hd.view(),dd.view()); device.submit();
        const auto work=std::span(workspace).first(plan.workspace_count());
        const auto prepare_source=[&](unsigned repetition) {
            manufacture(repetition); hf.write(source);
            device.begin(); gpu::copy(device,hf.view(),df.view()); device.submit();
        };
        const auto prepare=[&] {
            device.begin();
            gpu::copy(device,hg.view(),du.view());
            gpu::copy(device,hs.view(),ds.view());
            device.submit();
        };
        const auto record=[&] {
            gpu::fft_grid<fft_direction::forward>(device,forward,rows,columns,transpose,plan,
                coefficients,df.matrix(signal,start),ds.matrix(spectrum,cs),work,fft_normalization::none);
            gpu::apply_spectral_diagonal(device,scale,plan,dd.view(),ds.matrix(spectrum,cs));
            gpu::fft_grid<fft_direction::inverse>(device,inverse,rows,columns,transpose,plan,
                coefficients,ds.matrix(spectrum,cs),du.matrix(signal,start),work,fft_normalization::by_length);
        };
        const auto verify=[&] {
            device.begin();
            gpu::copy(device,du.view(),ru.view()); gpu::copy(device,ds.view(),rs.view());
            device.submit();
            ru.read(observed); rs.read(spectral_result);
            const auto rows_per_grid=physical.rows/batches;
            for (unsigned batch=0;batch<batches;++batch) {
                const auto dc=cs+batch*rows_per_grid*spectrum.row_stride;
                if (spectral_result[dc]!=complex32{})
                    throw std::runtime_error("periodic Poisson zero mode mismatch");
                double sum=0.0,error_energy=0.0,solution_energy=0.0;
                for (std::size_t i=0;i<cells;++i) {
                    const auto k=start+(batch*cells/n+i/n)*signal.row_stride+i%n;
                    const double v=observed[k], ref=expected[k], error=std::abs(v-ref);
                    if (!std::isfinite(error) || error>5e-4)
                        throw std::runtime_error("periodic Poisson manufactured solution mismatch");
                    sum+=v; error_energy+=error*error; solution_energy+=ref*ref;
                    observed[k]=guard;
                }
                if (std::abs(sum/cells)>5e-6 ||
                    (solution_energy>0.0 && error_energy>2.5e-9*solution_energy))
                    throw std::runtime_error("periodic Poisson mean or relative L2 mismatch");
            }
            for (std::size_t row=0;row<spectrum.rows;++row)
                for (std::size_t col=0;col<spectrum.cols;++col)
                    spectral_result[cs+row*spectrum.row_stride+col]=complex_guard;
            if (observed!=seed || spectral_result!=spectral_seed)
                throw std::runtime_error("periodic Poisson storage guard modified");
            return 0u;
        };
        if constexpr (Operator==gpu::poisson_operator::centered_difference) {
            // Apply the independently implemented spatial operator to the
            // resident solution. Reuse the consumed source allocation.
            if (rank>3 || batches!=1)
                throw std::invalid_argument("stencil cross-check requires one spatial field");
            const field_layout layout{{n,rank>1?lengths[1]:1u,rank>2?lengths[2]:1u},
                signal.row_stride,signal.row_stride*(rank>1?lengths[1]:1u)};
            std::array<float,3> weights{};
            for (std::size_t a=0;a<rank;++a) {
                const double inv_h=double(lengths[a])/periods[a];
                weights[a]=static_cast<float>(inv_h*inv_h);
            }
            auto lap=device.create_pipeline(gpu::kernel::negative_laplacian,shaders);
            const auto record_checked=[&] {
                record();
                using enum field_boundary;
                gpu::negative_laplacian(device,lap,
                    gpu::field(du.view(start,layout.span_size()),layout),
                    gpu::field(df.view(start,layout.span_size()),layout),
                    weights,{periodic,periodic,periodic});
            };
            const auto verify_checked=[&] {
                verify();
                device.begin(); gpu::copy(device,df.view(),ru.view()); device.submit();
                ru.read(observed);
                double mean=0.0;
                for (std::size_t i=0;i<cells;++i)
                    mean+=source[start+i/n*signal.row_stride+i%n];
                mean/=cells;
                double residual=0.0,rhs_energy=0.0;
                for (std::size_t i=0;i<cells;++i) {
                    const auto k=start+i/n*signal.row_stride+i%n;
                    const double rhs=source[k]-mean,err=observed[k]-rhs;
                    residual+=err*err; rhs_energy+=rhs*rhs;
                    observed[k]=source[k];
                }
                if (!std::isfinite(residual) || residual>1e-8*(std::max)(1.0,rhs_energy) ||
                    observed!=source)
                    throw std::runtime_error("discrete Poisson spatial residual or guard mismatch");
                return 0u;
            };
            run(schedule,prepare_source,prepare,record_checked,verify_checked);
        } else {
            run(schedule,prepare_source,prepare,record,verify);
        }
    }
}

template<class Device>
void qualify_periodic_poisson(Device& device,const std::filesystem::path& shaders) {
    const auto exercise=[&](std::span<const unsigned> lengths,std::span<const double> periods,
                            std::span<const unsigned> schedules) {
        exercise_periodic_poisson(device,shaders,lengths,periods,schedules,3,
            [&](unsigned schedule,auto prepare_source,auto prepare,auto record,auto verify) {
                for (unsigned repetition=0;repetition<2;++repetition) {
                    prepare_source(repetition); prepare(); device.begin(); record(); device.submit(); verify();
                }
                std::cout << "Periodic Poisson: rank " << lengths.size() << ", schedule " << schedule
                          << ", manufactured solution, zero mode, reuse and guards passed\n";
            });
    };
    constexpr unsigned one[]{15}, two[]{12,25}, three[]{32,15,8}, four[]{6,5,1,4};
    constexpr double l1[]{3.5}, l2[]{2.0,5.0}, l3[]{2.0,3.5,7.0}, l4[]{2.0,4.0,3.0,5.0};
    constexpr unsigned s1[]{0}, s2[]{0,1}, s3[]{0,1,2,3}, s4[]{5};
    exercise(one,l1,s1); exercise(two,l2,s2); exercise(three,l3,s3); exercise(four,l4,s4);
}

template<class Device>
void qualify_discrete_poisson(Device& device,const std::filesystem::path& shaders) {
    const auto exercise=[&](std::span<const unsigned> lengths,std::span<const double> periods,
                            std::span<const unsigned> schedules) {
        exercise_periodic_poisson<gpu::poisson_operator::centered_difference>(
            device,shaders,lengths,periods,schedules,1,
            [&](unsigned schedule,auto prepare_source,auto prepare,auto record,auto verify) {
                for (unsigned repetition=0;repetition<2;++repetition) {
                    prepare_source(repetition); prepare(); device.begin(); record(); device.submit(); verify();
                }
                std::cout << "Discrete Poisson: rank " << lengths.size() << ", schedule " << schedule
                          << ", manufactured solution and spatial residual passed\n";
            });
    };
    constexpr unsigned singleton[]{1},one[]{15},two[]{12,25},three[]{32,15,8};
    constexpr unsigned thin[]{8,1,15};
    constexpr double l1[]{3.5},l2[]{2.0,5.0},l3[]{2.0,3.5,7.0};
    constexpr unsigned s1[]{0},s2[]{0,1},s3[]{0,1,2,3};
    exercise(singleton,l1,s1); exercise(one,l1,s1); exercise(two,l2,s2);
    exercise(three,l3,s3); exercise(thin,l3,s3);
}

}
