#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/complex.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <complex>

namespace mathurgy::qualification {

template<class Device>
void qualify_complex_reductions(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    auto pipelines = gpu::make_complex_sum_pipelines(device, shaders, fill);
    auto norm = device.create_pipeline(gpu::kernel::complex_norm_squared, shaders);
    auto reduce = device.create_pipeline(gpu::kernel::reduce_fp32, shaders);
    const auto start = std::max<std::size_t>(1, device.storage_alignment()/sizeof(complex32));
    constexpr complex32 guard{-12345.f,98765.f};
    const auto wide = [](complex32 z) { return std::complex<double>(z.real,z.imag); };

    for (const unsigned n : {0u,1u,255u,256u,257u,65536u,65537u}) {
        gpu::complex_sum sum(device,n);
        gpu::sum32 real_sum(device,n);
        auto x = gpu::allocate<complex32>(device,start+n+1,memory::device);
        auto y = gpu::allocate<complex32>(device,start+n+1,memory::device);
        auto hx = gpu::allocate<complex32>(device,x.size(),memory::upload);
        auto hy = gpu::allocate<complex32>(device,y.size(),memory::upload);
        auto result = gpu::allocate<complex32>(device,start+2,memory::device);
        auto seed = gpu::allocate<complex32>(device,result.size(),memory::upload);
        std::vector<decltype(seed)> snapshots;
        for (unsigned j=0; j<5; ++j)
            snapshots.push_back(gpu::allocate<complex32>(device,result.size(),memory::readback));
        auto real = gpu::allocate<float>(device,1,memory::device);
        auto real_read = gpu::allocate<float>(device,1,memory::readback);
        std::vector<complex32> guards(result.size(),guard), actual(guards);
        seed.write(guards);
        const auto xv=n?x.view(start,n):decltype(x.view()){},
                   yv=n?y.view(start,n):decltype(y.view()){}, out=result.view(start,1);
        for (const bool exact : {true,false}) {
            std::vector<complex32> a(x.size(),guard), b(y.size(),guard);
            std::array<std::complex<double>,5> expected{};
            double magnitude=0, norm_ref=0, sum_magnitude=0;
            for (unsigned i=0; i<n; ++i) {
                const auto v=[&](unsigned k,unsigned m) {
                    return float(int((i/2*k+m)%15)-7)/(exact?16.f:11.f);
                };
                const float sign=(i%4==1)?-1.f:1.f;
                a[start+i]={sign*v(7,3),sign*v(11,5)};
                b[start+i]={v(13,9),v(17,2)};
                const auto u=wide(a[start+i]), w=wide(b[start+i]);
                expected[0]+=u; expected[1]+=u*w; expected[2]+=std::conj(u)*w;
                expected[3]+=std::conj(w)*u; expected[4]+=std::conj(u)*u;
                sum_magnitude+=std::abs(u);
                magnitude+=std::abs(u)*std::abs(w);
                norm_ref+=std::norm(u);
            }
            hx.write(a); hy.write(b);
            device.begin();
            gpu::copy(device,hx.view(),x.view());
            gpu::copy(device,hy.view(),y.view());
            gpu::fill32(device,fill,real.view(),-1.f);
            for (unsigned operation=0; operation<5; ++operation) {
                gpu::copy(device,seed.view(),result.view());
                switch (operation) {
                case 0: sum.record(pipelines,xv,out); break;
                case 1: sum.record_dot(pipelines,xv,yv,out); break;
                case 2: sum.record_dotc(pipelines,xv,yv,out); break;
                case 3: sum.record_dotc(pipelines,yv,xv,out); break;
                case 4: sum.record_dotc(pipelines,xv,xv,out); break;
                }
                gpu::copy(device,result.view(),snapshots[operation].view());
            }
            real_sum.record_norm_squared(norm,reduce,fill,xv,real.view());
            gpu::copy(device,real.view(),real_read.view());
            device.submit();

            std::array<std::complex<double>,5> observed{};
            for (unsigned operation=0; operation<5; ++operation) {
                snapshots[operation].read(actual);
                observed[operation]=wide(actual[start]);
                actual[start]=guard;
                if (actual!=guards) throw std::runtime_error("complex reduction guard modified");
                const auto bound=operation==0?sum_magnitude:operation==4?norm_ref:magnitude;
                const double tolerance=exact?0:4e-6*bound;
                const auto error=observed[operation]-expected[operation];
                if (!std::isfinite(error.real()) || !std::isfinite(error.imag()) ||
                    std::abs(error.real())>tolerance || std::abs(error.imag())>tolerance)
                    throw std::runtime_error("complex reduction mismatch");
            }
            if (std::abs(observed[2]-std::conj(observed[3]))>(exact?0:8e-6*magnitude))
                throw std::runtime_error("Hermitian symmetry mismatch");
            std::array<float,1> squared{};
            real_read.read(squared);
            if (!std::isfinite(squared[0]) || squared[0]<0 ||
                std::abs(double(squared[0])-norm_ref)>(exact?0:4e-6*norm_ref))
                throw std::runtime_error("complex squared norm mismatch");
        }
        std::cout << "Complex reductions: " << n << " elements, sum, dot, dotc, norm and guards passed\n";
    }
}

template<class Device>
void qualify_complex_matrices(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    using gpu::matrix_op;
    auto gemm=device.create_pipeline(gpu::kernel::complex_gemm,shaders);
    auto gemv=device.create_pipeline(gpu::kernel::complex_gemv,shaders);
    auto split=device.create_pipeline(gpu::kernel::complex_gemv_split,shaders);
    auto sum=device.create_pipeline(gpu::kernel::complex_sum,shaders);
    auto zero=device.create_pipeline(gpu::kernel::complex_zero,shaders);
    constexpr std::array ops{matrix_op::none,matrix_op::transpose,matrix_op::adjoint};
    constexpr complex32 guard{-12345.f,98765.f};
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    const auto wide=[](complex32 z){ return std::complex<double>(z.real,z.imag); };
    const auto physical=[](unsigned rows,unsigned cols,matrix_op op,unsigned padding) {
        if (op!=matrix_op::none) std::swap(rows,cols);
        return row_major_layout{rows,cols,cols+padding};
    };
    const auto stage=[&](const auto& values,memory kind) {
        auto storage=gpu::allocate<complex32>(device,values.size(),kind);
        if (kind==memory::upload) storage.write(values);
        return storage;
    };
    struct test { gpu::dimensions d; bool exact; unsigned padding; };
    constexpr std::array cases{
        test{{1,1,1},true,0}, test{{17,33,19},true,3}, test{{33,17,96},true,5},
        test{{37,96,384},false,3}, test{{5,7,0},true,3},
        test{{0,7,5},true,3}, test{{5,0,7},true,3}
    };
    for (const auto& [d,exact,padding]:cases) {
        const auto values=[&](row_major_layout l,unsigned seed) {
            std::vector<complex32> v(start+l.span_size()+3,guard);
            for (std::size_t r=0; r<l.rows; ++r)
                for (std::size_t c=0; c<l.cols; ++c) {
                    const auto i=r*l.cols+c;
                    const auto denom=exact?16.f:11.f;
                    v[start+r*l.row_stride+c]={
                        float(int((i*7+seed)%15)-7)/denom,
                        float(int((i*11+seed+3)%15)-7)/denom};
                }
            return v;
        };
        const auto at=[&](const auto& v,row_major_layout l,matrix_op op,unsigned r,unsigned c) {
            if (op!=matrix_op::none) std::swap(r,c);
            const auto z=wide(v[start+r*l.row_stride+c]);
            return op==matrix_op::adjoint?std::conj(z):z;
        };
        const auto check=[&](const auto& actual,const auto& expected,const auto& bounds) {
            for (std::size_t i=0; i<actual.size(); ++i) {
                const auto error=wide(actual[i])-expected[i];
                if (!std::isfinite(error.real()) || !std::isfinite(error.imag()) ||
                    std::abs(error.real())>bounds[i] || std::abs(error.imag())>bounds[i])
                    throw std::runtime_error("complex matrix contraction or guard mismatch");
            }
        };
        const auto tol=[&](unsigned k,double magnitude) {
            return exact?0.0:(2.0*k+8.0)*std::numeric_limits<float>::epsilon()*magnitude;
        };
        for (const auto oa:ops) for (const auto ob:ops) {
            const auto al=physical(d.rows,d.inner,oa,padding),
                       bl=physical(d.inner,d.cols,ob,padding?padding+2:0),
                       cl=physical(d.rows,d.cols,matrix_op::none,padding?padding+4:0);
            const auto a=values(al,1), b=values(bl,5);
            const auto x=values({1,d.inner},9), z=values({1,d.cols},12);
            std::vector<complex32> c(start+cl.span_size()+3,guard), y(start+d.rows+3,guard);
            std::vector<std::complex<double>> cr(c.size(),wide(guard)),
                yr(y.size(),wide(guard)), zr(yr);
            std::vector<double> cb(c.size()), yb(y.size()), zb(y.size());
            for (unsigned r=0; r<d.rows; ++r) {
                std::complex<double> v{}; double mag=0;
                for (unsigned k=0; k<d.inner; ++k) {
                    const auto t=at(a,al,oa,r,k), w=wide(x[start+k]);
                    v+=t*w; mag+=std::abs(t)*std::abs(w);
                }
                yr[start+r]=v; yb[start+r]=tol(d.inner,mag);
                for (unsigned col=0; col<d.cols; ++col) {
                    std::complex<double> sum{}; double magnitude=0;
                    for (unsigned k=0; k<d.inner; ++k) {
                        const auto t=at(a,al,oa,r,k), w=at(b,bl,ob,k,col);
                        sum+=t*w; magnitude+=std::abs(t)*std::abs(w);
                    }
                    const auto i=start+r*cl.row_stride+col;
                    cr[i]=sum; cb[i]=tol(d.inner,magnitude);
                }
                std::complex<double> chain{}; double chain_mag=0, propagated=0;
                for (unsigned col=0; col<d.cols; ++col) {
                    const auto i=start+r*cl.row_stride+col;
                    const auto w=wide(z[start+col]);
                    chain+=cr[i]*w; chain_mag+=std::abs(cr[i])*std::abs(w);
                    propagated+=2*cb[i]*std::abs(w);
                }
                zr[start+r]=chain;
                zb[start+r]=propagated+tol(d.cols,chain_mag+propagated);
            }

            auto ha=stage(a,memory::upload), hb=stage(b,memory::upload),
                 hx=stage(x,memory::upload), hz=stage(z,memory::upload),
                 hc=stage(c,memory::upload), hy=stage(y,memory::upload);
            auto da=stage(a,memory::device), db=stage(b,memory::device),
                 dx=stage(x,memory::device), dz=stage(z,memory::device),
                 dc=stage(c,memory::device), dy=stage(y,memory::device);
            auto rc=stage(c,memory::readback), ry=stage(y,memory::readback),
                 rz=stage(y,memory::readback);
            device.begin();
            gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
            gpu::copy(device,hx.view(),dx.view()); gpu::copy(device,hz.view(),dz.view());
            gpu::copy(device,hc.view(),dc.view()); gpu::copy(device,hy.view(),dy.view());
            gpu::gemm(device,gemm,zero,da.matrix(al,start),db.matrix(bl,start),
                      dc.matrix(cl,start),oa,ob);
            gpu::gemv(device,gemv,zero,da.matrix(al,start),dx.view(start,d.inner),
                      dy.view(start,d.rows),oa);
            gpu::copy(device,dy.view(),ry.view());
            gpu::copy(device,hy.view(),dy.view());
            gpu::gemv(device,gemv,zero,dc.matrix(cl,start),dz.view(start,d.cols),
                      dy.view(start,d.rows));
            gpu::copy(device,dy.view(),rz.view()); gpu::copy(device,dc.view(),rc.view());
            device.submit();
            rc.read(c); ry.read(y);
            check(c,cr,cb); check(y,yr,yb);
            rz.read(y); check(y,zr,zb);
            if (oa!=matrix_op::none && d.rows && d.inner) {
                const auto tiles=(d.inner+255)/256;
                auto partials=gpu::allocate<complex32>(device,std::size_t(d.rows)*tiles,memory::device);
                device.begin();
                gpu::copy(device,hy.view(),dy.view());
                gpu::gemv_transpose_split(device,split,sum,da.matrix(al,start),
                    dx.view(start,d.inner),dy.view(start,d.rows),partials.view(),oa);
                gpu::copy(device,dy.view(),ry.view());
                device.submit(); ry.read(y); check(y,yr,yb);
            }
        }
        std::cout << "Complex GEMM/GEMV: " << d.rows << "x" << d.cols << "x" << d.inner
                  << ", pitched normal/transpose/adjoint, split and dependent results passed\n";
    }
}

template<class Device>
void qualify_complex_batch(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto pipeline=device.create_pipeline(gpu::kernel::complex_gemm_batch,shaders);
    constexpr complex32 guard{-12345.f,98765.f};
    for (const auto d:{gpu::dimensions{1,1,1},gpu::dimensions{3,5,7},gpu::dimensions{16,16,16}}) {
        constexpr unsigned batches=137;
        const gpu::batch_strides stride{d.rows*d.inner+3,d.inner*d.cols+5,d.rows*d.cols+7};
        std::vector<complex32> a((batches-1)*stride.a+d.rows*d.inner,guard),
            b((batches-1)*stride.b+d.inner*d.cols,guard),
            expected((batches-1)*stride.c+d.rows*d.cols,guard);
        for (unsigned batch=0; batch<batches; ++batch) {
            for (unsigned i=0; i<d.rows*d.inner; ++i)
                a[batch*stride.a+i]={float(int((i+batch)%7)-3),float(int((i*3+batch)%5)-2)};
            for (unsigned i=0; i<d.inner*d.cols; ++i)
                b[batch*stride.b+i]={float(int((i*5+batch)%7)-3),float(int((i+batch*3)%5)-2)};
            for (unsigned r=0; r<d.rows; ++r) for (unsigned c=0; c<d.cols; ++c) {
                std::complex<double> sum{};
                for (unsigned k=0; k<d.inner; ++k) {
                    const auto x=a[batch*stride.a+r*d.inner+k],y=b[batch*stride.b+k*d.cols+c];
                    sum+=std::complex<double>(x.real,x.imag)*std::complex<double>(y.real,y.imag);
                }
                expected[batch*stride.c+r*d.cols+c]={float(sum.real()),float(sum.imag())};
            }
        }
        auto ha=gpu::allocate<complex32>(device,a.size(),memory::upload);
        auto hb=gpu::allocate<complex32>(device,b.size(),memory::upload);
        auto hc=gpu::allocate<complex32>(device,expected.size(),memory::upload);
        auto da=gpu::allocate<complex32>(device,a.size(),memory::device);
        auto db=gpu::allocate<complex32>(device,b.size(),memory::device);
        auto dc=gpu::allocate<complex32>(device,expected.size(),memory::device);
        auto rc=gpu::allocate<complex32>(device,expected.size(),memory::readback);
        std::vector<complex32> actual(expected.size(),guard);
        ha.write(a); hb.write(b); hc.write(actual);
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
        gpu::copy(device,hc.view(),dc.view());
        gpu::gemm_batch(device,pipeline,d,batches,stride,da.view(),db.view(),dc.view());
        gpu::gemm_batch(device,pipeline,d,0,stride,decltype(da.view()){},decltype(db.view()){},decltype(dc.view()){});
        gpu::copy(device,dc.view(),rc.view());
        device.submit(); rc.read(actual);
        if (actual!=expected) throw std::runtime_error("complex batch contraction or guard mismatch");
        std::cout << "Complex GEMM batch: " << batches << " of " << d.rows << "x" << d.cols
                  << "x" << d.inner << ", independent strides passed\n";
    }
}

template<class Device>
void qualify_complex(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto add = device.create_pipeline(gpu::kernel::complex_add, shaders);
    auto subtract = device.create_pipeline(gpu::kernel::complex_subtract, shaders);
    auto multiply = device.create_pipeline(gpu::kernel::complex_multiply, shaders);
    auto conjugate = device.create_pipeline(gpu::kernel::complex_conjugate, shaders);
    auto scale_real = device.create_pipeline(gpu::kernel::complex_scale_real, shaders);
    auto scale = device.create_pipeline(gpu::kernel::complex_scale, shaders);

    const auto start = std::max<std::size_t>(1, device.storage_alignment() / sizeof(complex32));
    constexpr complex32 guard{-12345.f, 98765.f}, factor{0.5f, -0.25f};
    const auto wide = [](complex32 v) { return std::complex<double>(v.real, v.imag); };
    const auto upload = [&](const auto& values) {
        auto h = gpu::allocate<complex32>(device, values.size(), memory::upload);
        h.write(values);
        return h;
    };

    for (const unsigned n : {1u, 255u, 256u, 257u, 65537u}) {
        for (const bool exact : {true, false}) {
            std::vector<complex32> x(start + n + 3, guard), y(x), seed(x), actual(x);
            for (unsigned i = 0; i < n; ++i) {
                const auto v = [&](unsigned k, unsigned m) {
                    return float(int((i * k + m) % 29) - 14) / (exact ? 16.f : 11.f);
                };
                x[start+i] = {v(7, 3), v(11, 5)};
                y[start+i] = {v(13, 9), v(17, 2)};
            }
            auto hx = upload(x), hy = upload(y), hs = upload(seed);
            auto dx = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto dy = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto da = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto db = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto read_x = gpu::allocate<complex32>(device, x.size(), memory::readback);
            auto read_y = gpu::allocate<complex32>(device, x.size(), memory::readback);
            std::vector<decltype(read_x)> results;
            for (unsigned j = 0; j < 6; ++j)
                results.push_back(gpu::allocate<complex32>(device, x.size(), memory::readback));

            const auto xv = dx.view(start,n), yv = dy.view(start,n);
            const auto a = da.view(start,n), b = db.view(start,n);
            device.begin();
            gpu::copy(device, hx.view(), dx.view());
            gpu::copy(device, hy.view(), dy.view());
            gpu::copy(device, hs.view(), da.view());
            gpu::copy(device, hs.view(), db.view());
            gpu::add(device, add, xv, yv, a);
            gpu::copy(device, da.view(), results[0].view());
            gpu::subtract(device, subtract, a, yv, b);
            gpu::copy(device, db.view(), results[1].view());
            gpu::multiply(device, multiply, b, yv, a);
            gpu::copy(device, da.view(), results[2].view());
            gpu::conjugate(device, conjugate, a, b);
            gpu::copy(device, db.view(), results[3].view());
            gpu::scale(device, scale_real, -0.5f, b, a);
            gpu::copy(device, da.view(), results[4].view());
            gpu::scale(device, scale, factor, a, b);
            gpu::scale(device, scale, factor, xv.subview(n,0), b.subview(n,0));
            gpu::copy(device, db.view(), results[5].view());
            gpu::copy(device, dx.view(), read_x.view());
            gpu::copy(device, dy.view(), read_y.view());
            device.submit();

            read_x.read(actual);
            if (actual != x) throw std::runtime_error("complex input modified");
            read_y.read(actual);
            if (actual != y) throw std::runtime_error("complex input modified");
            for (unsigned j = 0; j < results.size(); ++j) {
                results[j].read(actual);
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    if (i < start || i >= start+n) {
                        if (actual[i] != guard) throw std::runtime_error("complex guard modified");
                        continue;
                    }
                    const auto u = wide(x[i]), v = wide(y[i]);
                    const auto product = u*v, conjugated = std::conj(product);
                    const std::array expected{u+v, u, product, conjugated,
                                              -0.5*conjugated, wide(factor)*(-0.5*conjugated)};
                    // Bounds include the preceding add/subtract rounding and
                    // cancellation; exact dyadic fixtures require equality.
                    const double tolerance = exact ? 0.0 : 2e-6*(1+std::abs(u)+std::abs(v)+std::abs(u)*std::abs(v));
                    const auto error = wide(actual[i])-expected[j];
                    if (!std::isfinite(error.real()) || !std::isfinite(error.imag()) ||
                        std::abs(error.real()) > tolerance || std::abs(error.imag()) > tolerance)
                        throw std::runtime_error("complex arithmetic mismatch");
                }
            }
        }
        std::cout << "Resident complex FP32: " << n << " elements, dependent arithmetic and guards passed\n";
    }
    qualify_complex_reductions(device, shaders);
    qualify_complex_matrices(device, shaders);
    qualify_complex_batch(device, shaders);
}
}
