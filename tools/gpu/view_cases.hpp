#pragma once
#include <mathurgy/gpu/storage.hpp>
#include "gemm_cases.hpp"
#include <mathurgy/gpu/view.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/csr.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline, unsigned Tile>
void qualify_views(Device& device, gpu::gemm_pipelines<Pipeline, Tile>& contraction, Pipeline& reduce, Pipeline& dot) {
    using gpu::memory;
    constexpr gpu::dimensions d = Tile == 64 ? gpu::dimensions{65, 67, 33} : gpu::dimensions{17, 33, 19};
    const auto align = device.storage_alignment() / sizeof(float);
    const auto round = [&](std::size_t n) { return (n + align - 1) / align * align; };
    const auto a_start = align, b_start = round(a_start + d.rows * d.inner);
    const auto total_start = round(b_start + d.inner * d.cols);
    const auto dot_start = round(total_start + 1);
    const auto c_start = align;
    constexpr float poison = -12345.0f;
    std::vector<float> input(dot_start + align + 1, poison),
                       output(c_start + d.rows * d.cols + align, poison);
    auto expected_input = input, expected_output = output;
    std::vector<float> a(d.rows * d.inner), b(d.inner * d.cols);
    for (unsigned i = 0; i < a.size(); ++i) a[i] = float(int(i % 7) - 3);
    for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 11) - 5);
    std::copy(a.begin(), a.end(), expected_input.begin() + a_start);
    std::copy(b.begin(), b.end(), expected_input.begin() + b_start);
    float sum = 0, squares = 0;
    for (unsigned row = 0; row < d.rows; ++row)
        for (unsigned col = 0; col < d.cols; ++col) {
            float value = 0;
            for (unsigned k = 0; k < d.inner; ++k)
                value += a[row * d.inner + k] * b[k * d.cols + col];
            expected_output[c_start + row * d.cols + col] = value;
            sum += value;
            squares += value * value;
        }
    expected_input[total_start] = sum;
    expected_input[dot_start] = squares;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto buffer = device.allocate(bytes.size(), memory::upload);
        buffer.write(bytes);
        return buffer;
    };
    std::vector<float> packed = a;
    packed.insert(packed.end(), b.begin(), b.end());
    auto hi = stage(input), ho = stage(output), source = stage(packed);
    auto arena = device.allocate(hi.size(), memory::device);
    auto result = device.allocate(ho.size(), memory::device);
    auto ri = device.allocate(hi.size(), memory::readback);
    auto ro = device.allocate(ho.size(), memory::readback);
    const auto av = gpu::view<float>(arena, a_start, a.size());
    const auto bv = gpu::view<float>(arena, b_start, b.size());
    const auto cv = gpu::view<float>(result, 0, output.size()).subview(c_start, d.rows * d.cols);
    const auto total = gpu::view<float>(arena, total_start, 1);
    const auto product = gpu::view<float>(arena, dot_start, 1);
    gpu::sum32 reduction(device, d.rows * d.cols);
    const auto empty = av.subview(av.size(), 0);

    for (unsigned pass = 0; pass < 2; ++pass) {
        device.begin();
        device.copy(hi, arena); device.copy(ho, result);
        device.copy(hi, ri);
        device.copy(gpu::view<float>(source, 0, a.size()).bytes(), av.bytes());
        device.copy(gpu::view<float>(source, a.size(), b.size()).bytes(), bv.bytes());
        device.copy(gpu::buffer_range(source, 0, 0), empty.bytes());
        gpu::gemm(device, contraction,
            gpu::matrix<float>(arena, {d.rows, d.inner}, a_start),
            gpu::matrix<float>(arena, {d.inner, d.cols}, b_start),
            gpu::matrix<float>(result, {d.rows, d.cols}, c_start));
        reduction.record(reduce, contraction.fill, cv, total);
        reduction.record_dot(dot, reduce, contraction.fill, cv, cv, product);
        // Overwrite the poisoned readback in two ranges before publishing it.
        const auto split=b_start*sizeof(float);
        device.copy(gpu::buffer_range(arena,0,split),gpu::buffer_range(ri,0,split));
        device.copy(gpu::buffer_range(arena,split,arena.size()-split),
                    gpu::buffer_range(ri,split,ri.size()-split));
        device.copy(result, ro);
        device.submit();
        ri.read(std::as_writable_bytes(std::span(input)));
        ro.read(std::as_writable_bytes(std::span(output)));
        if (input != expected_input || output != expected_output)
            throw std::runtime_error("resident view composition or guard region mismatch");
    }

    bool rejected = false;
    try { (void)av.subview(av.size(), 1); }
    catch (const std::out_of_range&) { rejected = true; }
    if (!rejected) throw std::runtime_error("out-of-range typed subview accepted");
    // Equal element counts do not imply compatible matrix shapes.
    const auto ma = gpu::matrix<float>(arena, {d.rows, d.inner}, a_start);
    const auto mc = gpu::matrix<float>(result, {d.rows, d.cols}, c_start);
    rejected = false;
    try { gpu::gemm(device, contraction, ma,
              gpu::matrix<float>(arena, {d.cols, d.inner}, b_start), mc); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("incompatible GEMM shape accepted");
    std::cout << "Resident typed views: partial copies, shared input allocation, dependent GEMM/sum/dot, exact guards\n";
}

template<class Device, class Pipeline, unsigned Tile>
void qualify_strided_gemm(Device& device, gpu::gemm_pipelines<Pipeline, Tile>& kernels) {
    using gpu::memory;
    using gpu::matrix_op;
    const auto start = device.storage_alignment() / sizeof(float);
    constexpr float guard = -12345.f;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto buffer = device.allocate(bytes.size(), memory::upload);
        buffer.write(bytes);
        return buffer;
    };
    for (const auto d : {gpu::dimensions{1,1,1}, gpu::dimensions{17,33,19},
                         gpu::dimensions{35,21,97}, gpu::dimensions{65,67,33}})
        for (bool ta : {false, true})
            for (bool tb : {false, true}) {
                const row_major_layout al{ta ? d.inner : d.rows, ta ? d.rows : d.inner,
                                          (ta ? d.rows : d.inner) + 3};
                const row_major_layout bl{tb ? d.cols : d.inner, tb ? d.inner : d.cols,
                                          (tb ? d.inner : d.cols) + 5};
                const row_major_layout cl{d.rows, d.cols, d.cols + 7};
                std::vector<float> a(start + al.span_size() + 3, guard),
                    b(start + bl.span_size() + 3, guard), c(start + cl.span_size() + 3, guard);
                auto expected = c;
                const auto ai = [&](unsigned row, unsigned k) {
                    return start + (ta ? k * al.row_stride + row : row * al.row_stride + k);
                };
                const auto bi = [&](unsigned k, unsigned col) {
                    return start + (tb ? col * bl.row_stride + k : k * bl.row_stride + col);
                };
                for (unsigned row = 0; row < d.rows; ++row)
                    for (unsigned k = 0; k < d.inner; ++k)
                        a[ai(row,k)] = float(int((row * 13 + k * 7) % 19) - 9) / 8.f;
                for (unsigned k = 0; k < d.inner; ++k)
                    for (unsigned col = 0; col < d.cols; ++col)
                        b[bi(k,col)] = float(int((k * 11 + col * 17) % 23) - 11) / 8.f;
                for (unsigned row = 0; row < d.rows; ++row)
                    for (unsigned col = 0; col < d.cols; ++col) {
                        double sum = 0;
                        for (unsigned k = 0; k < d.inner; ++k)
                            sum += double(a[ai(row,k)]) * b[bi(k,col)];
                        expected[start + row * cl.row_stride + col] = static_cast<float>(sum);
                    }
                auto ha = stage(a), hb = stage(b), hc = stage(c);
                auto da = device.allocate(ha.size(), memory::device);
                auto db = device.allocate(hb.size(), memory::device);
                auto dc = device.allocate(hc.size(), memory::device);
                auto ra = device.allocate(ha.size(), memory::readback);
                auto rb = device.allocate(hb.size(), memory::readback);
                auto rc = device.allocate(hc.size(), memory::readback);
                device.begin();
                device.copy(ha, da); device.copy(hb, db); device.copy(hc, dc);
                if (d.rows == 1 && !ta && !tb) {
                    const gpu::buffer_range<decltype(da)> reads[]{gpu::buffer_range(da), gpu::buffer_range(db)},
                        writes[]{gpu::buffer_range(dc)};
                    bool rejected = false;
                    try { device.dispatch(kernels.strided, {1}, reads, writes, {1, 1, 1, 0}); }
                    catch (const std::invalid_argument&) { rejected = true; }
                    if (!rejected) throw std::runtime_error("incomplete GEMM parameter block accepted");
                }
                gpu::gemm(device, kernels, gpu::matrix<float>(da, al, start),
                    gpu::matrix<float>(db, bl, start), gpu::matrix<float>(dc, cl, start),
                    ta ? matrix_op::transpose : matrix_op::none,
                    tb ? matrix_op::transpose : matrix_op::none);
                device.copy(da, ra); device.copy(db, rb); device.copy(dc, rc);
                device.submit();
                auto observed_a = a, observed_b = b;
                ra.read(std::as_writable_bytes(std::span(observed_a)));
                rb.read(std::as_writable_bytes(std::span(observed_b)));
                rc.read(std::as_writable_bytes(std::span(c)));
                if (observed_a != a || observed_b != b || c != expected)
                    throw std::runtime_error("strided GEMM or guard mismatch");
            }
    std::cout << "Pitched GEMM (" << Tile << "): 16 exact contractions, all input orientations and guards passed\n";
}

template<class Device, class Pipeline>
void qualify_empty_matrices(Device& device, gpu::gemm_pipelines<Pipeline>& kernels, Pipeline& spmv) {
    using gpu::memory;
    const auto start = device.storage_alignment() / sizeof(float);
    constexpr float guard = -12345.f;
    const row_major_layout layout{17, 33, 39};
    std::vector<float> values(start + layout.span_size() + 1, guard);
    auto seed = device.allocate(values.size() * sizeof(float), memory::upload);
    seed.write(std::as_bytes(std::span(values)));
    auto storage = device.allocate(seed.size(), memory::device);
    auto readback = device.allocate(seed.size(), memory::readback);
    const std::vector<std::uint32_t> offsets(layout.rows + 1, 0);
    gpu::validate_csr(static_cast<unsigned>(layout.rows), 0, offsets, {});
    gpu::validate_csr(0, 3, std::span(offsets).first(1), {});
    auto ho = device.allocate(offsets.size() * 4, memory::upload);
    ho.write(std::as_bytes(std::span(offsets)));
    auto o = device.allocate(ho.size(), memory::device);
    auto matrix = gpu::matrix<float>(storage, layout, start);
    auto empty = gpu::allocate<float>(device, 0, memory::device);
    auto indices = gpu::allocate<std::uint32_t>(device, 0, memory::device);
    device.begin();
    device.copy(seed, storage);
    device.copy(ho, o);
    gpu::gemm(device, kernels, empty.matrix({layout.rows, 0}),
              empty.matrix({0, layout.cols}), matrix);
    // These empty outputs must not bind any storage or modify the result.
    gpu::gemm(device, kernels, empty.matrix({0, 3}),
              empty.matrix({3, 0}), empty.matrix({0, 0}));
    gpu::spmv(device, spmv, kernels.fill,
              gpu::csr_view(3, gpu::view<std::uint32_t>(o, 0, 1), indices.view(), empty.view()),
              gpu::view<float>(storage, 0, 3), empty.view());
    device.copy(storage, readback);
    device.submit();
    auto expected = values;
    for (std::size_t row = 0; row < layout.rows; ++row)
        std::fill_n(expected.begin() + start + row * layout.row_stride, layout.cols, 0.f);
    readback.read(std::as_writable_bytes(std::span(values)));
    if (values != expected) throw std::runtime_error("zero-inner GEMM or zero-output guard mismatch");

    device.begin();
    device.copy(seed, storage);
    auto y = gpu::view<float>(storage, start, layout.rows);
    gpu::spmv(device, spmv, kernels.fill,
              gpu::csr_view(0, gpu::view<std::uint32_t>(o, 0, offsets.size()), indices.view(), empty.view()), empty.view(), y);
    device.copy(storage, readback);
    device.submit();
    std::fill(expected.begin(), expected.end(), guard);
    std::fill_n(expected.begin() + start, layout.rows, 0.f);
    readback.read(std::as_writable_bytes(std::span(values)));
    if (values != expected) throw std::runtime_error("all-zero CSR product mismatch");
    std::cout << "Empty GEMM/SpMV: zero inner extent, zero entries, zero output and padding guards passed\n";
}

template<class Device, class Pipeline>
void qualify_large_fill(Device& device, Pipeline& fill) {
    using gpu::memory;
    // Cross the one-dimensional native dispatch limit by one element.
    constexpr std::uint32_t count = 65535u * 256 + 1, value = 0x87654321u;
    const auto start = device.storage_alignment() / 4;
    const auto bytes = (start + count + 1) * 4;
    auto storage = device.allocate(bytes, memory::device);
    auto readback = device.allocate(bytes, memory::readback);
    device.begin();
    gpu::fill32(device, fill, gpu::view<std::uint32_t>(storage, 0, start + count + 1), 0u);
    gpu::fill32(device, fill, gpu::view<std::uint32_t>(storage, start, count), value);
    device.copy(storage, readback);
    device.submit();
    std::vector<std::uint32_t> actual(start + count + 1);
    readback.read(std::as_writable_bytes(std::span(actual)));
    if (!std::all_of(actual.begin(), actual.begin() + start, [](auto v) { return v == 0; }) ||
        !std::all_of(actual.begin() + start, actual.end() - 1, [=](auto v) { return v == value; }) ||
        actual.back() != 0)
        throw std::runtime_error("multi-row fill or guard mismatch");
    std::cout << "Multi-row fill: " << count << " elements, exact guards passed\n";
}
}
