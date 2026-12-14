#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <numeric>

namespace mathurgy::qualification {

// Cross-check dense and sparse contractions over the same logical matrix,
// with repeated entries, empty rows, signed dyadic inputs and guarded pitches.
template<class Device, class Pipeline>
void qualify_linear_algebra(Device& device, Pipeline& gemv, Pipeline& spmm,
                            gpu::gemm_pipelines<Pipeline>& gemm, Pipeline& spmv) {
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
                             gpu::dimensions{7,257,513}}) {
        const auto m = shape.rows, n = shape.cols, k = shape.inner;
        const row_major_layout al{m,k,k+3}, bl{k,n,n+5}, cl{m,n,n+7};
        std::vector<float> a(start+al.span_size()+3, guard), b(start+bl.span_size()+3, guard),
                           c(start+cl.span_size()+3, guard), x(start+k+3, guard),
                           z(start+m+3, guard), y(start+m+3, guard), yt(start+k+3, guard);
        std::vector<std::uint32_t> offsets(m+1), columns;
        std::vector<float> values;
        for (unsigned row=0; row<m; ++row) {
            for (unsigned col=0; col<k; ++col) a[start+row*al.row_stride+col]=0;
            if (row%3 != 1)
                for (unsigned j=0; j<k+2; ++j) {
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
        std::fill(et.begin()+start,et.begin()+start+k,0);
        check(rs,expected); check(ry,ev); check(rt,et);
        std::cout << "Dense GEMV / CSR SpMM: " << m << 'x' << k << 'x' << n
                  << ", exact cross-check, pitched guards and empty domains\n";
    }
}
}
