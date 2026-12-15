#pragma once
#include <mathurgy/gpu/lattice.hpp>
#include <mathurgy/gpu/eigen.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <vector>
#include <type_traits>

namespace mathurgy::qualification {

template<class Device>
void qualify_lattice_dynamics(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using W=std::complex<double>;
    auto assemble=device.create_pipeline(gpu::kernel::dynamical_matrix,shaders);
    auto eigen=device.create_pipeline(gpu::kernel::hermitian_eigen,shaders);
    constexpr float guard=-12345.f;
    constexpr complex32 zguard{guard,98765.f};
    constexpr double pi=std::numbers::pi;
    constexpr std::array q{0.,pi/7.,-pi/7.,pi/3.,-pi/3.,pi/2.,pi};
    constexpr unsigned batches=static_cast<unsigned>(q.size());
    const auto fs=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto zs=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    const auto wide=[](complex32 x) { return W(x.real,x.imag); };
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto h=gpu::allocate<T>(device,values.size(),memory::upload);
        h.write(values); return h;
    };
    for (unsigned polarizations:{1u,3u}) {
        const unsigned n=2*polarizations;
        const row_major_layout fl{3*n,n,n+3},pl{batches,3,5},dl{batches*n,n,n+5},
                               vl{batches*n,n,n+7},el{batches,n,n+2};
        std::vector<float> weights(n,.5f),force(fs+fl.span_size()+3,guard),
                           values(fs+el.span_size()+3,guard);
        std::fill_n(weights.begin(),polarizations,1.f);
        std::vector<complex32> phases(zs+pl.span_size()+3,zguard),
            matrices(zs+dl.span_size()+3,zguard),vectors(zs+vl.span_size()+3,zguard);
        for (unsigned b=0;b<batches;++b) {
            const complex32 phase{static_cast<float>(std::cos(q[b])),
                b==0 || b==batches-1?0.f:static_cast<float>(std::sin(q[b]))};
            phases[zs+b*pl.row_stride]={1.f,0.f};
            phases[zs+b*pl.row_stride+1]=phase;
            phases[zs+b*pl.row_stride+2]={phase.real,-phase.imag};
        }
        auto hp=upload(phases),hm=upload(matrices),hv=upload(vectors);
        auto hw=upload(weights),hd=upload(values),hf=upload(force);
        auto p=gpu::allocate<complex32>(device,phases.size(),memory::device);
        auto d=gpu::allocate<complex32>(device,matrices.size(),memory::device);
        auto v=gpu::allocate<complex32>(device,vectors.size(),memory::device);
        auto w=gpu::allocate<float>(device,weights.size(),memory::device);
        auto e=gpu::allocate<float>(device,values.size(),memory::device);
        auto a=gpu::allocate<float>(device,force.size(),memory::device);
        auto rd=gpu::allocate<complex32>(device,matrices.size(),memory::readback);
        auto rv=gpu::allocate<complex32>(device,vectors.size(),memory::readback);
        auto re=gpu::allocate<float>(device,values.size(),memory::readback);
        auto rs=gpu::allocate<gpu::eigen_status>(device,batches,memory::readback);
        auto status=gpu::allocate<gpu::eigen_status>(device,batches,memory::device);
        device.begin(); gpu::copy(device,hp.view(),p.view()); gpu::copy(device,hw.view(),w.view()); device.submit();
        const auto at=[&](row_major_layout l,unsigned b,unsigned r,unsigned c) {
            return zs+(std::size_t(b)*n+r)*l.row_stride+c;
        };
        for (bool unstable:{false,true}) {
            for (unsigned r=0;r<3*n;++r) for (unsigned c=0;c<n;++c)
                force[fs+r*fl.row_stride+c]=0.f;
            const auto set=[&](unsigned translation,unsigned r,unsigned c,float value) {
                force[fs+(translation*n+r)*fl.row_stride+c]=value;
            };
            for (unsigned s=0;s<polarizations;++s) {
                const unsigned t=s+polarizations;
                const float k1=float(2+s),k2=unstable && s+1==polarizations?-1.f:float(1+s);
                set(0,s,s,k1+k2); set(0,t,t,k1+k2);
                set(0,t,s,-k1); set(0,s,t,-k1);
                set(1,t,s,-k2); set(2,s,t,-k2);
            }
            hf.write(force);
            device.begin();
            gpu::copy(device,hf.view(),a.view()); gpu::copy(device,hm.view(),d.view());
            gpu::copy(device,hv.view(),v.view()); gpu::copy(device,hd.view(),e.view());
            gpu::dynamical_matrix(device,assemble,a.matrix(fl,fs),p.matrix(pl,zs),w.view(),d.matrix(dl,zs));
            gpu::hermitian_eigen(device,eigen,d.matrix(dl,zs),e.matrix(el,fs),v.matrix(vl,zs),
                                 status.view(),2e-6f,32);
            gpu::copy(device,d.view(),rd.view()); gpu::copy(device,v.view(),rv.view());
            gpu::copy(device,e.view(),re.view()); gpu::copy(device,status.view(),rs.view());
            device.submit();
            rd.read(matrices); rv.read(vectors); re.read(values);
            std::array<gpu::eigen_status,batches> states{}; rs.read(states);
            double max_assembly=0.,max_spectrum=0.,max_residual=0.,max_orth=0.,acoustic=0.,projector=0.,minimum=0.;
            for (unsigned b=0;b<batches;++b) {
                std::vector<W> reference(n*n);
                std::vector<double> spectrum;
                for (unsigned s=0;s<polarizations;++s) {
                    const unsigned t=s+polarizations;
                    const double k1=2.+s,k2=unstable && s+1==polarizations?-1.:1.+s;
                    const W off=-.5*(k1+k2*std::exp(W(0.,q[b])));
                    reference[s*n+s]=k1+k2; reference[t*n+t]=.25*(k1+k2);
                    reference[t*n+s]=off; reference[s*n+t]=std::conj(off);
                    const double trace=1.25*(k1+k2);
                    const double gap=std::sqrt(std::pow(.75*(k1+k2),2)+4.*std::norm(off));
                    spectrum.push_back(.5*(trace-gap)); spectrum.push_back(.5*(trace+gap));
                }
                std::sort(spectrum.begin(),spectrum.end());
                const auto x=[&](unsigned r,unsigned c) { return wide(vectors[at(vl,b,r,c)]); };
                double norm=0.,residual=0.,orth=0.;
                for (unsigned r=0;r<n;++r) for (unsigned c=0;c<n;++c) {
                    const W m=reference[r*n+c]; norm+=std::norm(m);
                    if (r>=c) {
                        const double error=std::abs(wide(matrices[at(dl,b,r,c)])-m);
                        if (!(error<=1e-6)) throw std::runtime_error("lattice matrix assembly mismatch");
                        max_assembly=std::max(max_assembly,error);
                    }
                    const double lambda=values[fs+b*el.row_stride+c];
                    W av=0.,o=0.;
                    for (unsigned k=0;k<n;++k) {
                        av+=reference[r*n+k]*x(k,c); o+=std::conj(x(k,r))*x(k,c);
                    }
                    residual+=std::norm(av-lambda*x(r,c)); orth+=std::norm(o-(r==c?1.:0.));
                    if (b==0) {
                        W projected=0.;
                        for (unsigned k=0;k<polarizations;++k) projected+=x(r,k)*std::conj(x(c,k));
                        const double expected=r%polarizations==c%polarizations?
                            (r<polarizations?1.:2.)*(c<polarizations?1.:2.)/5.:0.;
                        projector+=std::norm(projected-expected);
                    }
                }
                for (unsigned c=0;c<n;++c) {
                    const double lambda=values[fs+b*el.row_stride+c];
                    if (!std::isfinite(lambda) || (c && lambda<values[fs+b*el.row_stride+c-1]))
                        throw std::runtime_error("lattice eigenvalue ordering");
                    max_spectrum=std::max(max_spectrum,std::abs(lambda-spectrum[c]));
                    minimum=std::min(minimum,lambda);
                    if (b==0 && c<polarizations) acoustic=std::max(acoustic,std::abs(lambda));
                }
                if (!states[b].converged || !(states[b].relative_offdiag<=2e-6f))
                    throw std::runtime_error("lattice eigen convergence");
                if (unstable && b!=0 && !(values[fs+b*el.row_stride]<0.f))
                    throw std::runtime_error("unstable lattice mode lost");
                const double rel=std::sqrt(residual/norm),unitarity=std::sqrt(orth/n);
                if (!(rel<=1e-5 && unitarity<=2e-5))
                    throw std::runtime_error("lattice eigenpair residual or orthogonality mismatch");
                max_residual=std::max(max_residual,rel);
                max_orth=std::max(max_orth,unitarity);
            }
            const auto check_guards=[](const auto& data,row_major_layout l,std::size_t offset,auto sentinel,bool lower) {
                for (std::size_t i=0;i<data.size();++i) {
                    const bool logical=i>=offset && i-offset<l.span_size() && (i-offset)%l.row_stride<l.cols;
                    if ((!logical || (lower && (i-offset)%l.row_stride>(i-offset)/l.row_stride%l.cols))
                        && data[i]!=sentinel) throw std::runtime_error("lattice guard changed");
                }
            };
            check_guards(matrices,dl,zs,zguard,true); check_guards(vectors,vl,zs,zguard,false);
            check_guards(values,el,fs,guard,false);
            if (!(max_spectrum<=2e-5 && acoustic<=2e-6 && std::sqrt(projector)<=2e-5 &&
                  (unstable?minimum<-.1:minimum>=-2e-6)))
                throw std::runtime_error("lattice dispersion, acoustic subspace or assembly mismatch");
            std::cout << "Lattice dynamics: " << polarizations << " polarizations, unstable " << unstable
                      << ", max assembly error " << max_assembly << ", max eigenvalue error " << max_spectrum
                      << ", relative eigenpair residual " << max_residual << ", orthogonality RMS " << max_orth
                      << ", Gamma acoustic error " << acoustic << ", acoustic projector error " << std::sqrt(projector)
                      << ", minimum eigenvalue " << minimum << '\n';
        }
    }
}

}
