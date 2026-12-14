#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/csr_transpose.hpp>
#include <algorithm>
#include <bit>
#include <numeric>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_csr_transpose(Device& device, Pipeline& iota, Pipeline& network, Pipeline& rank,
                           Pipeline& scan, Pipeline& add, Pipeline& scatter, Pipeline& offsets_kernel,
                           Pipeline& columns_kernel, Pipeline& gather, Pipeline& spmv, Pipeline& fill) {
    using gpu::memory;
    struct shape { unsigned rows, cols, entries; };
    const auto start = device.storage_alignment()/4;
    const auto upload = [&](const auto& values) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        auto h = gpu::allocate<T>(device, values.size(), memory::upload);
        h.write(values); return h;
    };
    for (auto d : {shape{0,7,0}, shape{7,0,0}, shape{3,5,0}, shape{1,1,1},
                   shape{17,33,255}, shape{97,257,4097}, shape{513,1025,65537}}) {
        std::vector<std::uint32_t> offsets(d.rows+1), columns(d.entries), order(d.entries);
        std::vector<float> values(d.entries), x(d.rows);
        if (d.entries) {
            for (unsigned i=0;i<d.entries;++i) {
                const unsigned r=d.rows==1 ? 0 : (i%3 ? d.rows/2 : (i*73u)%d.rows);
                ++offsets[r+1];
                columns[i]=i%3 ? d.cols/2 : (i*17u)%d.cols;
            }
            std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
        }
        for (unsigned i=0;i<d.rows;++i) x[i]=float(int(i%9)-4)/8.f;
        for (unsigned i=0;i<d.entries;++i) values[i]=i%11==0 ? -0.f : float(int(i%13)-6)/8.f;
        std::iota(order.begin(),order.end(),0u);
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return columns[a]<columns[b];});
        std::vector<std::uint32_t> expected_offsets(d.cols+1), expected_indices(d.entries), source_rows(d.entries);
        for (unsigned row=0;row<d.rows;++row)
            for (unsigned i=offsets[row];i<offsets[row+1];++i) source_rows[i]=row;
        for (unsigned i=0;i<d.entries;++i) {
            ++expected_offsets[columns[i]+1]; expected_indices[i]=source_rows[order[i]];
        }
        std::partial_sum(expected_offsets.begin(),expected_offsets.end(),expected_offsets.begin());
        gpu::validate_csr(d.rows,d.cols,offsets,columns);
        auto o=gpu::allocate<std::uint32_t>(device,start+offsets.size(),memory::device),
             c=gpu::allocate<std::uint32_t>(device,start+columns.size(),memory::device);
        auto a=gpu::allocate<float>(device,start+values.size(),memory::device),
             ta=gpu::allocate<float>(device,d.entries,memory::device),
             dx=gpu::allocate<float>(device,d.rows,memory::device),
             dy=gpu::allocate<float>(device,d.cols,memory::device);
        auto ro=gpu::allocate<std::uint32_t>(device,d.cols+1,memory::readback),
             rc=gpu::allocate<std::uint32_t>(device,d.entries,memory::readback);
        auto rv=gpu::allocate<float>(device,d.entries,memory::readback),
             ry=gpu::allocate<float>(device,d.cols,memory::readback);
        auto ho=upload(offsets), hc=upload(columns);
        auto hx=upload(x);
        gpu::csr_transpose transpose(device,d.rows,d.cols,d.entries);
        const auto t=transpose.view(ta.view());
        {
            gpu::csr_transpose_workspace scratch(device,d.entries);
            device.begin();
            gpu::copy(device,ho.view(),o.view(start,offsets.size()));
            gpu::copy(device,hc.view(),c.view(start,columns.size()));
            gpu::copy(device,hx.view(),dx.view());
            transpose.record_topology(scratch,iota,network,rank,scan,add,scatter,
                                      offsets_kernel,columns_kernel,fill,
                                      o.view(start,offsets.size()),c.view(start,columns.size()));
            gpu::copy(device,t.offsets(),ro.view()); gpu::copy(device,t.indices(),rc.view());
            device.submit();
        }
        std::vector<std::uint32_t> actual_offsets(d.cols+1), actual_indices(d.entries);
        ro.read(actual_offsets); rc.read(actual_indices);
        if (actual_offsets!=expected_offsets || actual_indices!=expected_indices)
            throw std::runtime_error("CSR transpose topology mismatch");
        for (unsigned pass=0;pass<2;++pass) {
            if (pass) for (auto& v : values) v *= -2.f;
            auto hv=upload(values);
            device.begin();
            gpu::copy(device,hv.view(),a.view(start,values.size()));
            transpose.record_values(gather,a.view(start,values.size()),ta.view());
            gpu::spmv(device,spmv,fill,t,dx.view(),dy.view());
            gpu::copy(device,ta.view(),rv.view()); gpu::copy(device,dy.view(),ry.view());
            device.submit();
            std::vector<float> actual(d.entries), y(d.cols), expected(d.cols);
            rv.read(actual); ry.read(y);
            for (unsigned i=0;i<d.entries;++i) {
                if (std::bit_cast<std::uint32_t>(actual[i])!=std::bit_cast<std::uint32_t>(values[order[i]]))
                    throw std::runtime_error("CSR transpose value refresh mismatch");
                expected[columns[i]] += values[i]*x[source_rows[i]];
            }
            if (y!=expected) throw std::runtime_error("CSR transpose SpMV mismatch");
        }
        std::cout << "CSR transpose: " << d.rows << 'x' << d.cols << ", " << d.entries
                  << " entries, stable topology and repeated resident values\n";
    }
}
}
