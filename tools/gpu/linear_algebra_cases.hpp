#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/matrix_ops.hpp>
#include <mathurgy/gpu/reduction.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_diagonal_algebra(Device& device, const std::filesystem::path& shaders,
                              Pipeline& matrix_sum, Pipeline& fill, Pipeline& dot, Pipeline& reduce) {
    using gpu::memory;
    auto multiply = device.create_pipeline(gpu::kernel::vector_multiply_fp32, shaders);
    auto scale = device.create_pipeline(gpu::kernel::vector_scale_fp32, shaders);
    auto reciprocal = device.create_pipeline(gpu::kernel::vector_reciprocal_fp32, shaders);
    auto root = device.create_pipeline(gpu::kernel::vector_sqrt_fp32, shaders);
    auto dense_diag = device.create_pipeline(gpu::kernel::matrix_diagonal_fp32, shaders);
    auto sparse_diag = device.create_pipeline(gpu::kernel::csr_diagonal_fp32, shaders);
    auto diagonal_scale = device.create_pipeline(gpu::kernel::matrix_scale_diagonal_fp32, shaders);
    const auto start = device.storage_alignment() / sizeof(float);
    constexpr float guard = -12345.f;
    const auto upload = [&](const auto& values) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        auto storage = gpu::allocate<T>(device, values.size(), memory::upload);
        storage.write(values);
        return storage;
    };
    for (const unsigned n : {1u, 17u, 257u}) {
        const row_major_layout layout{n, n, n+3};
        std::vector<float> a(start + layout.span_size() + 3, guard), v(start+n+3, guard);
        std::vector<std::uint32_t> offsets(n+1), indices;
        std::vector<float> values;
        for (unsigned i = 0; i < n; ++i) {
            const float d = float(1u << (i%4));
            for (unsigned j = 0; j < n; ++j)
                a[start+i*layout.row_stride+j] = i == j ? d : float(int((i+j)%7)-3)/8.f;
            // Duplicate diagonal contributions, with an unrelated off-diagonal entry.
            indices.push_back(i); values.push_back(d/2);
            if (n > 1) { indices.push_back((i+1)%n); values.push_back(-3.f); }
            indices.push_back(i); values.push_back(d/2);
            offsets[i+1] = static_cast<std::uint32_t>(indices.size());
        }
        auto ha=upload(a), hv=upload(v), hc=upload(values);
        auto ho=upload(offsets), hi=upload(indices);
        auto da=gpu::allocate<float>(device,a.size(),memory::device);
        auto diag=gpu::allocate<float>(device,v.size(),memory::device),
             csrdiag=gpu::allocate<float>(device,v.size(),memory::device),
             inverse=gpu::allocate<float>(device,v.size(),memory::device),
             unit=gpu::allocate<float>(device,v.size(),memory::device),
             row=gpu::allocate<float>(device,v.size(),memory::device),
             col=gpu::allocate<float>(device,v.size(),memory::device);
        auto doff=gpu::allocate<std::uint32_t>(device,offsets.size(),memory::device),
             di=gpu::allocate<std::uint32_t>(device,indices.size(),memory::device);
        auto dv=gpu::allocate<float>(device,values.size(),memory::device);
        auto norm=gpu::allocate<float>(device,1,memory::device);
        auto ra=gpu::allocate<float>(device,a.size(),memory::readback),
             rd=gpu::allocate<float>(device,v.size(),memory::readback),
             rs=gpu::allocate<float>(device,v.size(),memory::readback),
             ri=gpu::allocate<float>(device,v.size(),memory::readback),
             ru=gpu::allocate<float>(device,v.size(),memory::readback),
             rr=gpu::allocate<float>(device,v.size(),memory::readback),
             rc=gpu::allocate<float>(device,v.size(),memory::readback),
             rn=gpu::allocate<float>(device,1,memory::readback);
        const gpu::csr_view csr(n,doff.view(),di.view(),dv.view());
        gpu::sum32 norm_workspace(device,n);
        device.begin();
        gpu::copy(device,ha.view(),da.view());
        for (auto* b : {&diag,&csrdiag,&inverse,&unit,&row,&col})
            gpu::copy(device,hv.view(),b->view());
        gpu::copy(device,ho.view(),doff.view()); gpu::copy(device,hi.view(),di.view());
        gpu::copy(device,hc.view(),dv.view());
        gpu::diagonal(device,dense_diag,da.matrix(layout,start),diag.view(start,n));
        gpu::diagonal(device,sparse_diag,fill,csr,csrdiag.view(start,n));
        gpu::reciprocal(device,reciprocal,csrdiag.view(start,n),inverse.view(start,n));
        gpu::multiply(device,multiply,diag.view(start,n),inverse.view(start,n),unit.view(start,n));
        gpu::scale(device,scale,-2.f,inverse.view(start,n),row.view(start,n));
        norm_workspace.record_norm2(dot,reduce,fill,root,row.view(start,n),norm.view());
        gpu::scale_diagonal(device,diagonal_scale,row.view(start,n),da.matrix(layout,start),gpu::matrix_axis::rows);
        gpu::scale_diagonal(device,diagonal_scale,diag.view(start,n),da.matrix(layout,start),gpu::matrix_axis::columns);
        gpu::sum_matrix(device,matrix_sum,fill,da.matrix(layout,start),row.view(start,n),gpu::matrix_axis::rows);
        gpu::sum_matrix(device,matrix_sum,fill,da.matrix(layout,start),col.view(start,n),gpu::matrix_axis::columns);
        gpu::copy(device,da.view(),ra.view()); gpu::copy(device,diag.view(),rd.view());
        gpu::copy(device,csrdiag.view(),rs.view()); gpu::copy(device,inverse.view(),ri.view());
        gpu::copy(device,unit.view(),ru.view()); gpu::copy(device,row.view(),rr.view());
        gpu::copy(device,col.view(),rc.view()); gpu::copy(device,norm.view(),rn.view());
        device.submit();
        auto expected_diag=v, expected_inverse=v, expected_unit=v, expected_row=v, expected_col=v;
        for (unsigned i=0;i<n;++i) {
            expected_diag[start+i]=float(1u<<(i%4));
            expected_inverse[start+i]=1.f/expected_diag[start+i];
            expected_unit[start+i]=1;
            expected_row[start+i]=expected_col[start+i]=0;
        }
        for (unsigned i=0;i<n;++i)
            for (unsigned j=0;j<n;++j) {
                auto& e=a[start+i*layout.row_stride+j];
                e*= -2.f*expected_inverse[start+i]*expected_diag[start+j];
                expected_row[start+i]+=e;
                expected_col[start+j]+=e;
            }
        const auto check = [&](auto& storage, const auto& expected) {
            std::vector<float> actual(expected.size()); storage.read(actual);
            if (actual != expected) throw std::runtime_error("diagonal algebra or guard mismatch");
        };
        check(ra,a); check(rd,expected_diag); check(rs,expected_diag);
        check(ri,expected_inverse); check(ru,expected_unit); check(rr,expected_row); check(rc,expected_col);
        std::array<float,1> observed{}; rn.read(observed);
        double squared = 0;
        for (unsigned i=0;i<n;++i) squared += 4.0*expected_inverse[start+i]*expected_inverse[start+i];
        const double expected_norm=std::sqrt(squared);
        if (!std::isfinite(observed[0]) || std::abs(observed[0]-expected_norm)>2e-7*expected_norm)
            throw std::runtime_error("vector norm mismatch");

        auto empty=gpu::allocate<float>(device,0,memory::device);
        auto empty_indices=gpu::allocate<std::uint32_t>(device,0,memory::device);
        std::fill(offsets.begin(),offsets.end(),0); ho.write(offsets);
        const gpu::csr_view zero(n,doff.view(),empty_indices.view(),empty.view());
        gpu::sum32 empty_norm(device,0);
        device.begin();
        gpu::copy(device,ho.view(),doff.view());
        gpu::diagonal(device,sparse_diag,fill,zero,csrdiag.view(start,n));
        gpu::sum_matrix(device,matrix_sum,fill,empty.matrix({n,0}),row.view(start,n),gpu::matrix_axis::rows);
        gpu::sum_matrix(device,matrix_sum,fill,empty.matrix({0,n}),col.view(start,n),gpu::matrix_axis::columns);
        empty_norm.record_norm2(dot,reduce,fill,root,empty.view(),norm.view());
        gpu::copy(device,csrdiag.view(),rs.view()); gpu::copy(device,row.view(),rr.view());
        gpu::copy(device,col.view(),rc.view()); gpu::copy(device,norm.view(),rn.view());
        device.submit();
        auto zero_expected=v; std::fill(zero_expected.begin()+start,zero_expected.begin()+start+n,0.f);
        check(rs,zero_expected); check(rr,zero_expected); check(rc,zero_expected);
        rn.read(observed); if (observed[0]!=0.f) throw std::runtime_error("empty norm mismatch");
    }
    std::cout << "Diagonal algebra: dense/CSR extraction, reciprocal, products, norm, pitched scaling and reductions passed\n";
}

// Cross-check dense and sparse contractions over the same logical matrix,
// with repeated entries, empty rows, signed dyadic inputs and guarded pitches.
template<class Device, class Pipeline>
void qualify_linear_algebra(Device& device, Pipeline& gemv, Pipeline& spmm, Pipeline& packed_spmm,
                            gpu::gemm_pipelines<Pipeline>& gemm, Pipeline& spmv,
                            Pipeline& column_partials, Pipeline& matrix_sum, Pipeline& adaptive) {
    using gpu::memory;
    const auto start = device.storage_alignment() / sizeof(float);
    constexpr float guard = -12345.f;
    const auto upload = [&](const auto& data) {
        using T = typename std::decay_t<decltype(data)>::value_type;
        auto h = gpu::allocate<T>(device, data.size(), memory::upload);
        h.write(data);
        return h;
    };
    for (const auto shape : {gpu::dimensions{1,1,1}, gpu::dimensions{17,129,33},
                             gpu::dimensions{7,257,513}, gpu::dimensions{257,3,17},
                             gpu::dimensions{513,1,1}, gpu::dimensions{513,1,33}, gpu::dimensions{19,16,33},
                             gpu::dimensions{19,17,33}, gpu::dimensions{5,64,17},
                             gpu::dimensions{5,65,17}, gpu::dimensions{5,128,17}, gpu::dimensions{129,1,33}}) {
        const auto m = shape.rows, n = shape.cols, k = shape.inner;
        const row_major_layout al{m,k,k+3}, bl{k,n,n+5}, cl{m,n,n+7};
        std::vector<float> a(start+al.span_size()+3, guard), b(start+bl.span_size()+3, guard),
                           c(start+cl.span_size()+3, guard), x(start+k+3, guard),
                           z(start+m+3, guard), y(start+m+3, guard), yt(start+k+3, guard);
        std::vector<std::uint32_t> offsets(m+1), columns;
        std::vector<float> values;
        for (unsigned row=0; row<m; ++row) {
            for (unsigned col=0; col<k; ++col) a[start+row*al.row_stride+col]=0;
            unsigned width = row%3 == 1 ? 0 :
                m==257 && row%5!=0 ? row%7 : m==129 && row%41!=0 ? row%7 : k+2;
            if (m==513 && k==33) {
                // Long-row populations 128, 32, 4, 5 and 1, including
                // empty lists, uneven lists and the final partial group.
                const unsigned local=row%128, group=row/128;
                const bool long_row=group==0 || (group==1 && local>=64 && local<96) ||
                    (group==2 && local%32==31) || (group==3 && (local<4 || local==127)) ||
                    group==4;
                width=long_row ? 129 : row%9;
            }
            for (unsigned j=0; j<width; ++j) {
                const unsigned col=(j*17u+row)%k;
                const float v=float(int(j%7)-3)/8;
                columns.push_back(col); values.push_back(v);
                a[start+row*al.row_stride+col]+=v;
            }
            offsets[row+1]=static_cast<std::uint32_t>(columns.size());
            z[start+row]=float(int(row%9)-4)/4;
        }
        for (unsigned i=0;i<k;++i) {
            x[start+i]=float(int(i%11)-5)/4;
            for (unsigned j=0;j<n;++j) b[start+i*bl.row_stride+j]=float(int((i*3+j)%13)-6)/8;
        }
        auto expected=c, ev=y, et=yt;
        for (unsigned r=0;r<m;++r) {
            ev[start+r]=0;
            for (unsigned j=0;j<n;++j) {
                float sum=0;
                for (unsigned i=0;i<k;++i) sum+=a[start+r*al.row_stride+i]*b[start+i*bl.row_stride+j];
                expected[start+r*cl.row_stride+j]=sum;
            }
            for (unsigned i=0;i<k;++i) ev[start+r]+=a[start+r*al.row_stride+i]*x[start+i];
        }
        for (unsigned i=0;i<k;++i) {
            et[start+i]=0;
            for (unsigned r=0;r<m;++r) et[start+i]+=a[start+r*al.row_stride+i]*z[start+r];
        }
        gpu::validate_csr(m,k,offsets,columns);
        auto ha=upload(a), hb=upload(b), hc=upload(c), hx=upload(x), hz=upload(z),
             hy=upload(y), ht=upload(yt), hv=upload(values);
        auto ho=upload(offsets), hi=upload(columns);
        auto da=gpu::allocate<float>(device,a.size(),memory::device),
             db=gpu::allocate<float>(device,b.size(),memory::device),
             dc=gpu::allocate<float>(device,c.size(),memory::device),
             ds=gpu::allocate<float>(device,c.size(),memory::device),
             dx=gpu::allocate<float>(device,x.size(),memory::device),
             dz=gpu::allocate<float>(device,z.size(),memory::device),
             dy=gpu::allocate<float>(device,y.size(),memory::device),
             dv=gpu::allocate<float>(device,y.size(),memory::device),
             dt=gpu::allocate<float>(device,yt.size(),memory::device),
             dval=gpu::allocate<float>(device,values.size(),memory::device);
        auto doff=gpu::allocate<std::uint32_t>(device,offsets.size(),memory::device),
             di=gpu::allocate<std::uint32_t>(device,columns.size(),memory::device);
        auto rc=gpu::allocate<float>(device,c.size(),memory::readback),
             rs=gpu::allocate<float>(device,c.size(),memory::readback),
             ry=gpu::allocate<float>(device,y.size(),memory::readback),
             rv=gpu::allocate<float>(device,y.size(),memory::readback),
             rt=gpu::allocate<float>(device,yt.size(),memory::readback);
        const auto partial_layout = gpu::column_partials_layout(al);
        auto partials = gpu::allocate<float>(device,partial_layout.span_size(),memory::device);
        const gpu::csr_view csr(k,doff.view(),di.view(),dval.view());
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
        gpu::copy(device,hc.view(),dc.view()); gpu::copy(device,hc.view(),ds.view());
        gpu::copy(device,hx.view(),dx.view()); gpu::copy(device,hz.view(),dz.view());
        gpu::copy(device,hy.view(),dy.view()); gpu::copy(device,hy.view(),dv.view());
        gpu::copy(device,ht.view(),dt.view()); gpu::copy(device,hv.view(),dval.view());
        gpu::copy(device,ho.view(),doff.view()); gpu::copy(device,hi.view(),di.view());
        gpu::gemm(device,gemm,da.matrix(al,start),db.matrix(bl,start),dc.matrix(cl,start));
        gpu::spmm(device,spmm,gemm.fill,csr,db.matrix(bl,start),ds.matrix(cl,start));
        gpu::gemv(device,gemv,gemm.fill,da.matrix(al,start),dx.view(start,k),dy.view(start,m));
        gpu::spmv(device,spmv,gemm.fill,csr,dx.view(start,k),dv.view(start,m));
        gpu::gemv(device,gemv,gemm.fill,da.matrix(al,start),dz.view(start,m),dt.view(start,k),
                  gpu::matrix_op::transpose);
        gpu::copy(device,dc.view(),rc.view()); gpu::copy(device,ds.view(),rs.view());
        gpu::copy(device,dy.view(),ry.view()); gpu::copy(device,dv.view(),rv.view());
        gpu::copy(device,dt.view(),rt.view()); device.submit();
        auto check = [&](auto& result, const auto& reference) {
            std::vector<float> actual(reference.size());
            result.read(actual);
            if (actual != reference) throw std::runtime_error("dense/sparse algebra or guard mismatch");
        };
        check(rc,expected); check(rs,expected); check(ry,ev); check(rv,ev); check(rt,et);
        if (n <= 128) {
            device.begin();
            gpu::copy(device,hc.view(),ds.view());
            gpu::spmm<true>(device,packed_spmm,gemm.fill,csr,db.matrix(bl,start),ds.matrix(cl,start));
            gpu::copy(device,ds.view(),rs.view()); device.submit();
            check(rs,expected);
        }
        device.begin();
        gpu::copy(device,ht.view(),dt.view());
        gpu::copy(device,hy.view(),dv.view());
        gpu::spmv_adaptive(device,adaptive,gemm.fill,csr,dx.view(start,k),dv.view(start,m));
        gpu::copy(device,dv.view(),rv.view());
        gpu::gemv_transpose_split(device,column_partials,matrix_sum,gemm.fill,da.matrix(al,start),
                                  dz.view(start,m),dt.view(start,k),partials.matrix(partial_layout));
        gpu::copy(device,dt.view(),rt.view()); device.submit();
        check(rt,et); check(rv,ev);

        // An empty sparse domain and empty dense inner dimension overwrite
        // logical elements only, including the pitched output's guards.
        std::fill(offsets.begin(),offsets.end(),0);
        ho.write(offsets);
        auto empty_indices=gpu::allocate<std::uint32_t>(device,0,memory::device);
        auto empty_values=gpu::allocate<float>(device,0,memory::device);
        const gpu::csr_view zero(k,doff.view(),empty_indices.view(),empty_values.view());
        device.begin(); gpu::copy(device,ho.view(),doff.view());
        gpu::spmm(device,spmm,gemm.fill,zero,db.matrix(bl,start),ds.matrix(cl,start));
        gpu::gemv(device,gemv,gemm.fill,empty_values.matrix({m,0}),empty_values.view(),dy.view(start,m));
        gpu::gemv(device,gemv,gemm.fill,empty_values.matrix({0,k}),empty_values.view(),dt.view(start,k),
                  gpu::matrix_op::transpose);
        gpu::copy(device,ds.view(),rs.view()); gpu::copy(device,dy.view(),ry.view());
        gpu::copy(device,dt.view(),rt.view()); device.submit();
        for (unsigned r=0;r<m;++r) {
            ev[start+r]=0;
            for (unsigned j=0;j<n;++j) expected[start+r*cl.row_stride+j]=0;
        }
        std::fill(et.begin()+start,et.begin()+start+k,0.f);
        check(rs,expected); check(ry,ev); check(rt,et);
        device.begin();
        gpu::copy(device,ht.view(),dt.view());
        gpu::gemv_transpose_split(device,column_partials,matrix_sum,gemm.fill,empty_values.matrix({0,k}),
                                  empty_values.view(),dt.view(start,k),empty_values.matrix({0,k}));
        gpu::copy(device,dt.view(),rt.view()); device.submit();
        check(rt,et);

        if (m == 257) {
            for (unsigned r=0;r<m;++r) {
                z[start+r] = float(int(r%19)-9)/17.f;
                for (unsigned i=0;i<k;++i)
                    a[start+r*al.row_stride+i] = float(int((r*13+i*7)%29)-14)/11.f;
            }
            ha.write(a); hz.write(z);
            for (bool split : {false,true}) {
                device.begin();
                gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hz.view(),dz.view());
                gpu::copy(device,ht.view(),dt.view());
                if (split)
                    gpu::gemv_transpose_split(device,column_partials,matrix_sum,gemm.fill,da.matrix(al,start),
                                              dz.view(start,m),dt.view(start,k),partials.matrix(partial_layout));
                else
                    gpu::gemv(device,gemv,gemm.fill,da.matrix(al,start),dz.view(start,m),dt.view(start,k),
                              gpu::matrix_op::transpose);
                gpu::copy(device,dt.view(),rt.view()); device.submit();
                std::vector<float> actual(et.size()); rt.read(actual);
                const double u=std::numeric_limits<float>::epsilon()/2.0, gamma=2*m*u/(1-2*m*u);
                for (std::size_t i=0;i<actual.size();++i) {
                    if (i<start || i>=start+k) {
                        if (actual[i]!=et[i]) throw std::runtime_error("column GEMV guard mismatch");
                        continue;
                    }
                    double reference=0, magnitude=0;
                    for (unsigned r=0;r<m;++r) {
                        const double p=double(a[start+r*al.row_stride+i-start])*z[start+r];
                        reference+=p; magnitude+=std::abs(p);
                    }
                    if (!std::isfinite(actual[i]) || std::abs(double(actual[i])-reference)>gamma*magnitude)
                        throw std::runtime_error("column GEMV bounded-error mismatch");
                }
            }
            std::cout << "Column GEMV: direct and split long pitched reductions, bounded and guarded\n";
        }
        std::cout << "Dense GEMV / CSR SpMM: " << m << 'x' << k << 'x' << n
                  << ", exact cross-check, pitched guards and empty domains\n";
    }
}
}
