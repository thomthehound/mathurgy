#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/matrix_ops.hpp>
#include <cstring>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_layouts(Device& device, Pipeline& copy, Pipeline& transpose, Pipeline& sum,
                     Pipeline& fill, Pipeline& column_partials) {
    using gpu::memory;
    const auto start = device.storage_alignment() / sizeof(float);
    constexpr float guard = -12345.0f;
    const auto stage = [&](const auto& values) {
        const auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    for (const auto a : {row_major_layout{1, 1, 1}, row_major_layout{3, 19, 23},
                         row_major_layout{33, 17, 41}, row_major_layout{7, 513, 517},
                         row_major_layout{513, 19, 23}}) {
        const row_major_layout b{a.rows, a.cols, a.cols + 7};
        const row_major_layout t{a.cols, a.rows, a.rows + 5};
        std::vector<float> input(start + a.span_size() + 3, guard),
            packed(start + b.span_size() + 3, guard),
            transposed(start + t.span_size() + 3, guard), sums(start + a.rows + 3, guard),
            column_sums(start + a.cols + 3, guard);
        auto expected_b = packed, expected_t = transposed, expected_sums = sums,
             expected_columns = column_sums;
        std::fill_n(expected_columns.begin()+start, a.cols, 0.f);
        for (std::size_t row = 0; row < a.rows; ++row) {
            float sum = 0;
            for (std::size_t col = 0; col < a.cols; ++col) {
                const float v = col == 0 && a.cols > 1 ? -0.0f :
                    float(int((row * 73 + col * 19) % 37) - 18) / 8.0f;
                input[start + row * a.row_stride + col] = v;
                expected_b[start + row * b.row_stride + col] = v;
                expected_t[start + col * t.row_stride + row] = v;
                sum += v;
                expected_columns[start + col] += v;
            }
            expected_sums[start + row] = sum;
        }
        auto ha = stage(input), hb = stage(packed), ht = stage(transposed), hs = stage(sums);
        auto da = device.allocate(ha.size(), memory::device);
        auto db = device.allocate(hb.size(), memory::device);
        auto dt = device.allocate(ht.size(), memory::device);
        auto ds = device.allocate(hs.size(), memory::device);
        auto hc = stage(column_sums);
        auto dc = device.allocate(hc.size(), memory::device);
        auto rc = device.allocate(hc.size(), memory::readback);
        const auto partial_layout = gpu::column_partials_layout(a);
        auto dp = device.allocate(partial_layout.span_size()*sizeof(float), memory::device);
        auto ra = device.allocate(ha.size(), memory::readback);
        auto rb = device.allocate(hb.size(), memory::readback);
        auto rt = device.allocate(ht.size(), memory::readback);
        auto rs = device.allocate(hs.size(), memory::readback);
        const auto av = gpu::matrix<float>(da, a, start);
        const auto bv = gpu::matrix<float>(db, b, start);
        const auto tv = gpu::matrix<float>(dt, t, start);
        const auto sv = gpu::view<float>(ds, start, a.rows);
        device.begin();
        device.copy(ha, da); device.copy(hb, db); device.copy(ht, dt); device.copy(hs, ds);
        gpu::transform_matrix_32(device, copy, gpu::layout_operation::copy, av, bv);
        gpu::transform_matrix_32(device, transpose, gpu::layout_operation::transpose, bv, tv);
        gpu::sum_matrix(device, sum, fill, bv, sv, gpu::matrix_axis::rows);
        device.copy(hc, dc);
        const auto cv = gpu::view<float>(dc, start, a.cols);
        gpu::sum_columns_split(device, column_partials, sum, fill, av, cv,
                               gpu::matrix<float>(dp, partial_layout));
        device.copy(dc, rc);
        // A zero-sized view is valid and produces no dispatch.
        gpu::transform_matrix_32(device, copy, gpu::layout_operation::copy,
            gpu::matrix<float>(da, {0, a.cols, a.row_stride}, start),
            gpu::matrix<float>(db, {0, b.cols, b.row_stride}, start));
        device.copy(da, ra); device.copy(db, rb); device.copy(dt, rt); device.copy(ds, rs);
        device.submit();
        auto original = input;
        ra.read(std::as_writable_bytes(std::span(input)));
        rb.read(std::as_writable_bytes(std::span(packed)));
        rt.read(std::as_writable_bytes(std::span(transposed)));
        rs.read(std::as_writable_bytes(std::span(sums)));
        rc.read(std::as_writable_bytes(std::span(column_sums)));
        if (column_sums != expected_columns)
            throw std::runtime_error("split column sum or guard region mismatch");
        device.begin();
        device.copy(hc, dc);
        gpu::sum_columns_split(device, column_partials, sum, fill,
            gpu::matrix_view<float, decltype(da)>({0, a.cols}), cv,
            gpu::matrix_view<float, decltype(da)>({0, a.cols}));
        device.copy(dc, rc);
        device.submit();
        rc.read(std::as_writable_bytes(std::span(column_sums)));
        std::fill_n(expected_columns.begin()+start, a.cols, 0.f);
        if (column_sums != expected_columns)
            throw std::runtime_error("empty split column sum or guard region mismatch");
        const auto same_bits = [](const auto& x, const auto& y) {
            return std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        };
        if (!same_bits(input, original) || !same_bits(packed, expected_b) ||
            !same_bits(transposed, expected_t) || sums != expected_sums)
            throw std::runtime_error("strided layout or guard region mismatch");
        if constexpr (requires { ra.memory_type_index(); }) {
            if (a.rows == 1)
                std::cout << "Default Vulkan readback memory type: " << ra.memory_type_index() << '\n';
        }
        std::cout << "Strided copy/transpose/row and split column sums: " << a.rows << 'x' << a.cols
                  << ", exact with padding and offset guards\n";
    }
}
}
