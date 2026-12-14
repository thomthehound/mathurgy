#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/direct_solve.hpp>
#include <mathurgy/gpu/storage.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_direct_solve(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    using gpu::memory;
    auto triangular = gpu::make_triangular_pipelines(device,shaders,fill);
    auto cholesky = gpu::make_cholesky_pipelines(device,shaders,fill);
    auto wide = gpu::make_cholesky_pipelines<32>(device,shaders,fill);
    const auto start = device.storage_alignment()/sizeof(float);
    constexpr float guard = -12345.f;
    const auto upload = [&](const auto& values) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        auto h = gpu::allocate<T>(device,values.size(),memory::upload);
        h.write(values); return h;
    };
    struct shape { unsigned n, columns; bool exact; };
    for (const auto d : {shape{1,1,true},shape{17,3,true},shape{33,19,true},
                        shape{64,8,true},shape{65,1,false},shape{65,9,false},
                        shape{65,129,false},shape{113,5,false},shape{257,7,false}}) {
        const auto n=d.n, cols=d.columns;
        const row_major_layout al{n,n,n+3}, bl{n,cols,cols+5};
        std::vector<float> a(start+al.span_size()+3,guard), lower(n*n),
                           x(n*cols), b(start+bl.span_size()+3,guard);
        for (unsigned i=0;i<n;++i) {
            lower[i*n+i] = d.exact ? float(2u<<(i%2)) : 2.5f+float(i%13)/17.f;
            for (unsigned j=0;j<i;++j)
                lower[i*n+j] = float(int((i*7+j*13)%9)-4)/(d.exact?64.f:97.f);
        }
        for (unsigned i=0;i<n;++i)
            for (unsigned j=0;j<=i;++j) {
                double sum=0;
                for (unsigned k=0;k<=j;++k) sum+=double(lower[i*n+k])*lower[j*n+k];
                a[start+i*al.row_stride+j]=static_cast<float>(sum);
            }
        for (unsigned i=0;i<n;++i)
            for (unsigned j=0;j<cols;++j) x[i*cols+j]=float(int((i*3+j*5)%15)-7)/8.f;
        for (unsigned i=0;i<n;++i)
            for (unsigned j=0;j<cols;++j) {
                double sum=0;
                for (unsigned k=0;k<n;++k)
                    sum+=double(a[start+std::max(i,k)*al.row_stride+std::min(i,k)])*x[k*cols+j];
                b[start+i*bl.row_stride+j]=static_cast<float>(sum);
            }
        auto ha=upload(a), hb=upload(b);
        auto da=gpu::allocate<float>(device,a.size(),memory::device),
             db=gpu::allocate<float>(device,b.size(),memory::device),
             ra=gpu::allocate<float>(device,a.size(),memory::readback),
             rb=gpu::allocate<float>(device,b.size(),memory::readback);
        auto status=gpu::allocate<std::uint32_t>(device,1,memory::device),
             rs=gpu::allocate<std::uint32_t>(device,1,memory::readback);
        const auto av=da.matrix(al,start), bv=db.matrix(bl,start);
        for (bool wider : {false,true}) {
            device.begin();
            gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
            if (wider) gpu::cholesky_factor(device,wide,av,status.view());
            else gpu::cholesky_factor(device,cholesky,av,status.view());
            gpu::cholesky_solve(device,triangular,av,bv,status.view());
            gpu::copy(device,da.view(),ra.view()); gpu::copy(device,db.view(),rb.view());
            gpu::copy(device,status.view(),rs.view()); device.submit();
            std::array<std::uint32_t,1> result{}; rs.read(result);
            if (result[0]!=gpu::no_invalid_pivot) throw std::runtime_error("SPD factorization failed");
            std::vector<float> actual(a.size()), solution(b.size());
            ra.read(actual); rb.read(solution);
            const double eps=std::numeric_limits<float>::epsilon();
            double factor_error=0, solve_error=0, residual_error=0;
            for (std::size_t i=0;i<a.size();++i) {
                const bool logical=i>=start && i-start<al.span_size() &&
                    (i-start)%al.row_stride<= (i-start)/al.row_stride &&
                    (i-start)%al.row_stride<n;
                if (!logical && actual[i]!=a[i]) throw std::runtime_error("factor guard or upper triangle changed");
            }
            for (unsigned i=0;i<n;++i)
                for (unsigned j=0;j<=i;++j) {
                    double reconstructed=0,magnitude=0;
                    for (unsigned k=0;k<=j;++k) {
                        const double p=double(actual[start+i*al.row_stride+k])*actual[start+j*al.row_stride+k];
                        reconstructed+=p; magnitude+=std::abs(p);
                    }
                    const double error=std::abs(reconstructed-a[start+i*al.row_stride+j]);
                    if (!std::isfinite(error) || !(actual[start+i*al.row_stride+i]>0) ||
                        error>(d.exact?0.:12*n*eps*magnitude))
                        throw std::runtime_error("Cholesky reconstruction mismatch");
                    factor_error=std::max(factor_error,error);
                }
            const auto verify_solution=[&](const std::vector<float>& rhs, const std::vector<float>& expected,
                                           bool spd, bool transposed) {
                rb.read(solution);
                for (std::size_t i=0;i<solution.size();++i) {
                    if (i<start || i-start>=bl.span_size() || (i-start)%bl.row_stride>=cols) {
                        if (solution[i]!=rhs[i]) throw std::runtime_error("solve padding changed");
                        continue;
                    }
                    const auto row=(i-start)/bl.row_stride,col=(i-start)%bl.row_stride;
                    const double error=std::abs(double(solution[i])-expected[row*cols+col]);
                    if (!std::isfinite(error) || error>(d.exact?0.:3e-4))
                        throw std::runtime_error("direct solve solution mismatch");
                    double sum=0,magnitude=std::abs(double(rhs[i]));
                    for (unsigned k=0;k<n;++k) {
                        double c=0;
                        if (spd) c=a[start+std::max(row,std::size_t(k))*al.row_stride+std::min(row,std::size_t(k))];
                        else if ((!transposed && k<=row)||(transposed && row<=k))
                            c=lower[transposed?k*n+row:row*n+k];
                        const double term=c*solution[start+k*bl.row_stride+col];
                        sum+=term; magnitude+=std::abs(term);
                    }
                    const double r=std::abs(sum-rhs[i]);
                    if (!std::isfinite(r)||r>(d.exact?0.:12*n*eps*magnitude))
                        throw std::runtime_error("direct solve residual mismatch");
                    solve_error=std::max(solve_error,error); residual_error=std::max(residual_error,r);
                }
            };
            verify_solution(b,x,true,false);
            // Reuse the factor for a different RHS in a later submission.
            for (auto& v:x) v*=-0.5f;
            auto second=b;
            for (unsigned i=0;i<n;++i)
                for (unsigned j=0;j<cols;++j) second[start+i*bl.row_stride+j]*=-0.5f;
            hb.write(second);
            device.begin(); gpu::copy(device,hb.view(),db.view());
            gpu::cholesky_solve(device,triangular,av,bv,status.view());
            gpu::copy(device,db.view(),rb.view()); device.submit();
            verify_solution(second,x,true,false);
            if (!wider) {
                for (auto& v:x) v*=-2.f;
                hb.write(b);
                continue;
            }
            // Independent triangular matrices exercise both physical triangles
            // and transposed access, with the opposite triangle poisoned.
            for (bool upper:{false,true}) {
                auto t=a;
                for (unsigned i=0;i<n;++i)
                    for (unsigned j=0;j<n;++j)
                        t[start+i*al.row_stride+j] = upper ?
                            (j>=i?lower[j*n+i]:guard) : (j<=i?lower[i*n+j]:guard);
                ha.write(t);
                for (bool transpose:{false,true}) {
                    const bool transposed=upper!=transpose;
                    auto rhs=b;
                    for (unsigned i=0;i<n;++i)
                        for (unsigned j=0;j<cols;++j) {
                            double sum=0;
                            for (unsigned k=0;k<n;++k)
                                if ((!transposed&&k<=i)||(transposed&&i<=k))
                                    sum+=double(lower[transposed?k*n+i:i*n+k])*x[k*cols+j];
                            rhs[start+i*bl.row_stride+j]=static_cast<float>(sum);
                        }
                    hb.write(rhs);
                    device.begin();
                    gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
                    gpu::triangular_solve(device,triangular,av,bv,status.view(),
                        upper?gpu::triangle::upper:gpu::triangle::lower,
                        transpose?gpu::matrix_op::transpose:gpu::matrix_op::none);
                    gpu::copy(device,db.view(),rb.view()); gpu::copy(device,da.view(),ra.view());
                    gpu::copy(device,status.view(),rs.view()); device.submit();
                    rs.read(result); ra.read(actual);
                    if (result[0]!=gpu::no_invalid_pivot || actual!=t)
                        throw std::runtime_error("triangular factor changed or failed");
                    verify_solution(rhs,x,false,transposed);
                }
            }
            std::cout<<"Direct SPD / triangular solve: "<<n<<" rows, "<<cols
                     <<" RHS, factor error "<<factor_error<<", solution error "<<solve_error
                     <<", residual error "<<residual_error<<'\n';
        }
    }

    // A failed second panel must publish the first bad pivot and suppress
    // all subsequent solves. Standalone triangular validation also fails
    // before modifying any RHS, including negative zero and infinity.
    constexpr unsigned n=33, cols=3;
    std::vector<float> a(n*n), b(n*cols,1.f), actual(b.size());
    for (unsigned i=0;i<n;++i) a[i*n+i]=4.f;
    a[19*n+19]=-1.f; a[27*n+27]=-2.f;
    auto ha=upload(a), hb=upload(b);
    auto da=gpu::allocate<float>(device,a.size(),memory::device),
         db=gpu::allocate<float>(device,b.size(),memory::device),
         rb=gpu::allocate<float>(device,b.size(),memory::readback),
         ra=gpu::allocate<float>(device,a.size(),memory::readback);
    auto status=gpu::allocate<std::uint32_t>(device,1,memory::device),
         rs=gpu::allocate<std::uint32_t>(device,1,memory::readback);
    const auto av=da.matrix({n,n}),bv=db.matrix({n,cols});
    std::array<std::uint32_t,1> result{};
    device.begin();
    gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
    gpu::cholesky_factor(device,cholesky,av,status.view());
    gpu::cholesky_solve(device,triangular,av,bv,status.view());
    gpu::copy(device,db.view(),rb.view()); gpu::copy(device,status.view(),rs.view());
    gpu::copy(device,da.view(),ra.view()); device.submit();
    rs.read(result); rb.read(actual);
    auto partial_factor=a;
    for (unsigned i=0;i<16;++i) partial_factor[i*n+i]=2.f;
    std::vector<float> observed_factor(a.size()); ra.read(observed_factor);
    if (result[0]!=19 || actual!=b || observed_factor!=partial_factor)
        throw std::runtime_error("Cholesky breakdown or incomplete panel publication");
    device.begin();
    gpu::copy(device,ha.view(),da.view());
    gpu::cholesky_factor(device,wide,av,status.view());
    gpu::copy(device,da.view(),ra.view()); gpu::copy(device,status.view(),rs.view()); device.submit();
    rs.read(result); ra.read(observed_factor);
    if (result[0]!=19 || observed_factor!=a)
        throw std::runtime_error("wide Cholesky incomplete panel publication");
    a[19*n+19]=-0.f; a[27*n+27]=std::numeric_limits<float>::infinity();
    ha.write(a);
    device.begin();
    gpu::copy(device,ha.view(),da.view());
    gpu::triangular_solve(device,triangular,av,bv,status.view(),gpu::triangle::upper);
    gpu::copy(device,db.view(),rb.view()); gpu::copy(device,status.view(),rs.view()); device.submit();
    rs.read(result); rb.read(actual);
    if (result[0]!=19 || actual!=b) throw std::runtime_error("singular triangular solve modified RHS");
    auto empty=gpu::allocate<float>(device,0,memory::device);
    device.begin();
    gpu::cholesky_factor(device,cholesky,empty.matrix({0,0}),status.view());
    gpu::cholesky_solve(device,triangular,empty.matrix({0,0}),empty.matrix({0,cols}),status.view());
    gpu::triangular_solve(device,triangular,av,empty.matrix({n,0}),status.view(),gpu::triangle::lower);
    gpu::copy(device,status.view(),rs.view()); device.submit();
    rs.read(result);
    if (result[0]!=gpu::no_invalid_pivot) throw std::runtime_error("empty direct solve status mismatch");
    std::cout<<"Direct solve breakdown and empty domains passed\n";
}
}
