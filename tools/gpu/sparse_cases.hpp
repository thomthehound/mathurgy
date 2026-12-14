#pragma once
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/sliced_csr.hpp>
#include <mathurgy/gpu/index.hpp>
#include <mathurgy/gpu/sort.hpp>
#include "gemm_cases.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_sparse(Device& device, Pipeline& iota, Pipeline& network, Pipeline& rank,
                    Pipeline& scan, Pipeline& add, Pipeline& scatter, Pipeline& offsets_kernel,
                    Pipeline& gather, Pipeline& spmv, Pipeline& fill) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    struct shape { unsigned rows, cols, entries; };
    for (const auto d : {shape{1, 1, 1}, shape{17, 33, 255}, shape{257, 97, 4097},
                         shape{1025, 513, 65537}}) {
        const auto n = d.entries;
        const auto bytes = std::size_t(n) * 4;
        std::vector<std::uint32_t> row(n), col(n), order(n);
        std::vector<float> values(n), x(d.cols);
        auto rows = device.allocate(bytes, memory::device);
        auto columns = device.allocate(bytes, memory::device);
        auto coefficients = device.allocate(bytes, memory::device);
        auto permutation = device.allocate(bytes, memory::device);
        auto csr_columns = device.allocate(bytes, memory::device);
        auto csr_values = device.allocate(bytes, memory::device);
        auto offsets = device.allocate((std::size_t(d.rows) + 1) * 4, memory::device);
        auto vector = device.allocate(std::size_t(d.cols) * 4, memory::device);
        auto output = device.allocate(std::size_t(d.rows) * 4, memory::device);
        auto ro = device.allocate(offsets.size(), memory::readback);
        auto rc = device.allocate(bytes, memory::readback);
        auto rv = device.allocate(bytes, memory::readback);
        auto ry = device.allocate(output.size(), memory::readback);
        auto rp = device.allocate(bytes, memory::readback);
        gpu::radix_sort_uint radix(device, n);
        std::vector<std::uint32_t> actual_offsets(d.rows + 1), actual_columns(n), actual_order(n);
        std::vector<float> actual_values(n), actual_y(d.rows);
        std::vector<std::uint32_t> index_poison(n, 0xffffffffu), offset_poison(d.rows + 1, 0xffffffffu);
        std::vector<float> value_poison(n, std::numeric_limits<float>::quiet_NaN()),
            output_poison(d.rows, std::numeric_limits<float>::quiet_NaN());
        auto hi = stage(index_poison), hf = stage(offset_poison);
        auto hp = stage(value_poison), hy = stage(output_poison);
        for (unsigned pattern = 0; pattern < 2; ++pattern) {
            for (unsigned i = 0; i < n; ++i) {
                // Leave many rows empty, retain duplicates, and exercise a long row.
                row[i] = d.rows == 1 ? 0 : pattern == 1 && i % 3 != 0 ? d.rows / 2 :
                    1 + 2 * (((i * 73u) ^ (i / 7u)) % (d.rows / 2));
                col[i] = (i * 17u + i / 13u) % d.cols;
                values[i] = i % 17u == 8 ? -0.0f : float(int(i % 17u) - 8) / (pattern == 0 ? 8.0f : 13.0f);
            }
            for (unsigned i = 0; i < d.cols; ++i)
                x[i] = float(int(i % 19u) - 9) / (pattern == 0 ? 4.0f : 7.0f);
            std::iota(order.begin(), order.end(), 0u);
            std::stable_sort(order.begin(), order.end(),
                             [&](auto a, auto b) { return row[a] < row[b]; });
            std::vector<std::uint32_t> expected_offsets(d.rows + 1);
            std::vector<double> expected(d.rows), magnitude(d.rows);
            for (unsigned i = 0; i < n; ++i) {
                ++expected_offsets[row[i] + 1];
                const double product = double(values[i]) * x[col[i]];
                expected[row[i]] += product;
                magnitude[row[i]] += std::abs(product);
            }
            std::partial_sum(expected_offsets.begin(), expected_offsets.end(), expected_offsets.begin());

            auto hr = stage(row), hc = stage(col), hv = stage(values), hx = stage(x);
            device.begin();
            device.copy(hr, rows); device.copy(hc, columns);
            device.copy(hv, coefficients); device.copy(hx, vector);
            device.copy(hi, permutation); device.copy(hi, csr_columns);
            device.copy(hp, csr_values); device.copy(hf, offsets); device.copy(hy, output);
            gpu::iota_uint(device, iota, n, permutation);
            if (n <= 256)
                gpu::sort_network_uint(device, network, n, rows, permutation);
            else
                radix.record(rank, scan, add, scatter, rows, permutation, d.rows - 1);
            gpu::csr_offsets(device, offsets_kernel, d.rows, n, rows, offsets);
            gpu::gather_uint(device, gather, n, columns, permutation, csr_columns);
            gpu::gather_uint(device, gather, n, coefficients, permutation, csr_values);
            const gpu::csr_view matrix(d.cols, gpu::view<std::uint32_t>(offsets, 0, d.rows + 1),
                gpu::view<std::uint32_t>(csr_columns, 0, n), gpu::view<float>(csr_values, 0, n));
            gpu::spmv(device, spmv, fill, matrix, gpu::view<float>(vector, 0, d.cols),
                      gpu::view<float>(output, 0, d.rows));
            device.copy(output, ry);
            device.copy(offsets, ro); device.copy(csr_columns, rc);
            device.copy(csr_values, rv); device.copy(permutation, rp);
            device.submit();
            ro.read(std::as_writable_bytes(std::span(actual_offsets)));
            rc.read(std::as_writable_bytes(std::span(actual_columns)));
            rv.read(std::as_writable_bytes(std::span(actual_values)));
            rp.read(std::as_writable_bytes(std::span(actual_order)));
            if (actual_offsets != expected_offsets || actual_order != order)
                throw std::runtime_error("COO to CSR ordering/offset mismatch");
            for (unsigned i = 0; i < n; ++i)
                if (actual_columns[i] != col[order[i]] || std::bit_cast<std::uint32_t>(actual_values[i]) !=
                    std::bit_cast<std::uint32_t>(values[order[i]]))
                    throw std::runtime_error("CSR gather mismatch");
            double maximum = 0;
            constexpr double u = std::numeric_limits<float>::epsilon() / 2.0;
            for (const auto schedule : {gpu::csr_row_lanes::workgroup, gpu::csr_row_lanes::scalar,
                                        gpu::csr_row_lanes::eight, gpu::csr_row_lanes::thirty_two}) {
                if (schedule != gpu::csr_row_lanes::workgroup) {
                    device.begin();
                    device.copy(hy, output);
                    gpu::spmv(device, spmv, fill, matrix, gpu::view<float>(vector, 0, d.cols),
                              gpu::view<float>(output, 0, d.rows), nullptr, schedule);
                    device.copy(output, ry);
                    device.submit();
                }
                ry.read(std::as_writable_bytes(std::span(actual_y)));
                for (unsigned r = 0; r < d.rows; ++r) {
                    const double error = std::abs(double(actual_y[r]) - expected[r]);
                    const double ku = 2.0 * (expected_offsets[r + 1] - expected_offsets[r]) * u;
                    const double limit = pattern == 0 ? 0 : ku / (1 - ku) * magnitude[r];
                    if (!std::isfinite(error) || error > limit)
                        throw std::runtime_error("CSR SpMV mismatch at row " + std::to_string(r));
                    maximum = std::max(maximum, error);
                }
            }
            std::cout << "Resident COO to CSR + SpMV: " << d.rows << 'x' << d.cols
                      << ", " << n << " entries, " << (pattern == 0 ? "exact" : "bounded")
                      << ", all four row schedules, maximum absolute error " << maximum << '\n';
        }
    }
}
template<class Device,class Pipeline>
void qualify_sliced_csr(Device& device,const std::filesystem::path& shaders,Pipeline& fill) {
    using gpu::memory;
    auto pipeline=device.create_pipeline(gpu::kernel::csr_spmv_sliced,shaders);
    auto pack=device.create_pipeline(gpu::kernel::csr_pack_sliced,shaders);
    auto tiled=device.create_pipeline(gpu::kernel::csr_pack_sliced_tiled,shaders);
    constexpr float guard=-12345.f;
    constexpr unsigned cols=19;
    for (unsigned rows : {0u,1u,31u,32u,33u,129u,257u}) for (bool empty : {false,true}) {
        std::vector<std::uint32_t> offsets(rows+1), columns;
        std::vector<float> values,x(cols),expected(rows);
        for (unsigned i=0;i<cols;++i) x[i]=float(int(i)-9)/8.f;
        for (unsigned row=0;row<rows;++row) {
            const unsigned length=empty ? 0 : rows==1 ? 3 : row/32==1 || row%7==0 ? 0 : row%37==0 ? 67 : row%9+1;
            for (unsigned j=0;j<length;++j) {
                const auto col=(row+j*7)%cols;
                const float v=j%11==5 ? -0.0f : float(int(j%11)-5)/4.f;
                columns.push_back(col); values.push_back(v);
            }
            offsets[row+1]=static_cast<unsigned>(columns.size());
        }
        const gpu::sliced_csr_topology data(rows,cols,offsets,columns);
        gpu::sliced_csr_storage staging(device,data,memory::upload), matrix(device,data,memory::device);
        std::vector<float> packed(data.packed_slots()), actual_packed(packed.size());
        auto ho=gpu::allocate<std::uint32_t>(device,offsets.size(),memory::upload);
        auto od=gpu::allocate<std::uint32_t>(device,offsets.size(),memory::device);
        auto hv=gpu::allocate<float>(device,values.size(),memory::upload);
        auto source=gpu::allocate<float>(device,values.size(),memory::device);
        auto dv=gpu::allocate<float>(device,packed.size(),memory::device);
        auto rv=gpu::allocate<float>(device,packed.size(),memory::readback);
        ho.write(offsets); hv.write(values);
        const auto start=device.storage_alignment()/sizeof(float);
        std::vector<float> guarded(start+rows+3,guard), actual(guarded.size());
        auto hx=gpu::allocate<float>(device,cols,memory::upload), dx=gpu::allocate<float>(device,cols,memory::device);
        auto hy=gpu::allocate<float>(device,guarded.size(),memory::upload), dy=gpu::allocate<float>(device,guarded.size(),memory::device);
        auto ry=gpu::allocate<float>(device,guarded.size(),memory::readback);
        hx.write(x); hy.write(guarded);
        device.begin();
        matrix.record_copy_from(device,staging);
        gpu::copy(device,hx.view(),dx.view());
        gpu::copy(device,ho.view(),od.view());
        gpu::copy(device,hv.view(),source.view());
        device.submit();
        for (unsigned pass=0;pass<2;++pass) {
            if (pass) std::fill(values.begin(),values.end(),0.25f);
            for (bool use_tiled : {false,true}) {
                std::fill(packed.begin(),packed.end(),guard);
                data.pack_values(values,packed);
                device.begin();
                if (pass) gpu::fill32(device,fill,source.view(),0.25f);
                gpu::fill32(device,fill,dv.view(),guard);
                if (use_tiled) matrix.template record_pack_values<true>(device,tiled,od.view(),source.view(),dv.view());
                else matrix.record_pack_values(device,pack,od.view(),source.view(),dv.view());
                gpu::copy(device,hy.view(),dy.view());
                matrix.record_spmv(device,pipeline,fill,dv.view(),dx.view(),dy.view(start,rows));
                gpu::copy(device,dv.view(),rv.view());
                gpu::copy(device,dy.view(),ry.view());
                device.submit();
                rv.read(actual_packed); ry.read(actual);
                for (std::size_t i=0;i<packed.size();++i)
                    if (std::bit_cast<std::uint32_t>(actual_packed[i])!=std::bit_cast<std::uint32_t>(packed[i]))
                        throw std::runtime_error("sliced CSR coefficient packing or padding mismatch");
                std::fill(expected.begin(),expected.end(),0.f);
                for (unsigned row=0;row<rows;++row)
                    for (auto j=offsets[row];j<offsets[row+1];++j)
                        expected[row]+=values[j]*x[columns[j]];
                std::copy(expected.begin(),expected.end(),guarded.begin()+start);
                if (actual!=guarded) throw std::runtime_error("sliced CSR product or guard mismatch");
            }
        }
    }
    std::cout << "Prepared sliced CSR: empty, partial and complete slices, duplicate columns, scalar and tiled resident coefficient refresh and guards passed\n";
}

}
