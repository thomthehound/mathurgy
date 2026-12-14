#ifdef MATHURGY_TEST_D3D12
#include <mathurgy/d3d12/runtime.hpp>
#else
#include <mathurgy/vk/runtime.hpp>
#endif
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/conjugate_gradient.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <array>
#include <charconv>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    using namespace mathurgy;
    using gpu::memory;
    try {
        if (argc != 3) throw std::invalid_argument("expected shader directory and adapter index");
        unsigned adapter{};
        const std::string_view index(argv[2]);
        const auto [end, error] = std::from_chars(index.data(), index.data() + index.size(), adapter);
        if (error != std::errc{} || end != index.data() + index.size())
            throw std::invalid_argument("invalid adapter index");
#ifdef MATHURGY_TEST_D3D12
        d3d12::device device(adapter);
#else
        vk::device device(adapter);
#endif
        auto fill = device.create_pipeline(gpu::kernel::fill32, argv[1]);
        auto gemm = gpu::make_gemm_pipelines(device, argv[1], fill);
        auto cg = gpu::make_cg_pipelines(device, argv[1], fill);
        auto segmented = gpu::make_segmented_sum_pipelines(device, argv[1], fill);
        constexpr gpu::dimensions d{17, 33, 19};
        constexpr unsigned a_pitch = d.inner + 3;
        std::vector<float> a(d.rows * a_pitch, -12345.f), b(d.inner * d.cols), expected(d.rows * d.cols),
            actual(expected.size());
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned k = 0; k < d.inner; ++k)
                a[r * a_pitch + k] = float(int((r * d.inner + k) % 7) - 3);
        for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 11) - 5);
        float expected_sum = 0;
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned c = 0; c < d.cols; ++c) {
                int sum = 0;
                for (unsigned k = 0; k < d.inner; ++k)
                    sum += int(a[r * a_pitch + k]) * int(b[k * d.cols + c]);
                expected[r * d.cols + c] = float(sum);
                expected_sum += float(sum);
            }
        const auto upload = [&](const auto& values) {
            using T = typename std::decay_t<decltype(values)>::value_type;
            auto storage = gpu::allocate<T>(device, values.size(), memory::upload);
            storage.write(values);
            return storage;
        };
        auto ha = upload(a), hb = upload(b);
        auto da = gpu::allocate<float>(device, ha.size(), memory::device);
        auto db = gpu::allocate<float>(device, hb.size(), memory::device);
        auto dc = gpu::allocate<float>(device, expected.size(), memory::device);
        auto total = gpu::allocate<float>(device, 1, memory::device);
        auto read_matrix = gpu::allocate<float>(device, dc.size(), memory::readback);
        auto read_total = gpu::allocate<float>(device, 1, memory::readback);
        auto read_window = gpu::allocate<float>(device, 3, memory::readback);
        try {
            (void)gpu::allocate<float>(device,
                (std::numeric_limits<std::size_t>::max)() / sizeof(float) + 2, memory::device);
            throw std::runtime_error("typed allocation accepted overflowing extent");
        } catch (const std::length_error&) {
        }
        gpu::sum32 sum(device, d.rows * d.cols);

        device.begin();
        gpu::copy(device, ha.view(), da.view());
        gpu::copy(device, hb.view(), db.view());
        gpu::gemm(device, gemm,
            da.matrix({d.rows, d.inner, a_pitch}),
            db.matrix({d.inner, d.cols}),
            dc.matrix({d.rows, d.cols}));
        sum.record(cg.reduce, fill, dc.view(), total.view());
        gpu::copy(device, dc.view(), read_matrix.view());
        gpu::copy(device, dc.view(1, 3), read_window.view());
        gpu::copy(device, total.view(), read_total.view());
        device.submit();

        std::array<float, 1> observed{};
        std::array<float, 3> window{};
        read_matrix.read(actual);
        read_total.read(observed);
        read_window.read(window);
        if (actual != expected || observed[0] != expected_sum ||
            window != std::array{expected[1], expected[2], expected[3]})
            throw std::runtime_error("installed GPU contraction/reduction mismatch");
        std::cout << "Installed GPU consumer: exact dependent pitched GEMM and reduction passed\n";

        // The empty domain overwrites a nonzero resident scalar with the sum identity.
        const std::array<std::uint32_t, 2> empty_offsets{0, 0};
        auto empty_upload = gpu::allocate<float>(device, 0, memory::upload);
        auto empty = gpu::allocate<float>(device, 0, memory::device);
        auto empty_readback = gpu::allocate<float>(device, 0, memory::readback);
        empty_upload.write({});
        if (empty.size() || empty.view().size()) throw std::runtime_error("nonempty zero allocation");
        auto he = upload(empty_offsets);
        auto de = gpu::allocate<std::uint32_t>(device, he.size(), memory::device);
        auto read_seed = gpu::allocate<float>(device, 1, memory::readback);
        device.begin();
        gpu::copy(device, he.view(), de.view());
        gpu::copy(device, empty_upload.view(), empty.view());
        gpu::copy(device, empty.view(), empty_readback.view());
        gpu::fill32(device, segmented.fill, total.view(), 12345.f);
        gpu::copy(device, total.view(), read_seed.view());
        gpu::segmented_sum(device, segmented, empty.view(),
            de.view(), total.view());
        gpu::copy(device, total.view(), read_total.view());
        device.submit();
        empty_readback.read({});
        read_total.read(observed);
        std::array<float, 1> seed{};
        read_seed.read(seed);
        if (seed[0] != 12345.f || observed[0] != 0.f)
            throw std::runtime_error("installed fill/empty segmented sum mismatch");

        gpu::sum32 empty_sum(device, 0);
        device.begin();
        gpu::fill32(device, fill, total.view(), 12345.f);
        empty_sum.record(cg.reduce, fill, empty.view().subview(0, 0), total.view());
        gpu::copy(device, total.view(), read_total.view());
        device.submit();
        read_total.read(observed);
        if (observed[0] != 0.f) throw std::runtime_error("installed empty sum mismatch");

        // Solve a diagonal system across a reduction tile boundary.
        constexpr unsigned n = 257;
        std::vector<std::uint32_t> offsets(n + 1), columns(n);
        std::vector<float> values(n, 2.f), rhs(n), x(n, 0.f), solution(n);
        for (unsigned i = 0; i < n; ++i) {
            offsets[i] = columns[i] = i;
            solution[i] = float(int(i % 7) - 3);
            rhs[i] = 2.f * solution[i];
        }
        offsets[n] = n;
        gpu::validate_csr(n, n, offsets, columns);
        const auto start = device.storage_alignment() / sizeof(float);
        const auto guarded = [start](auto data) {
            using T = typename decltype(data)::value_type;
            data.insert(data.begin(), start, T{12345});
            data.push_back(T{12345});
            return data;
        };
        auto ho = upload(guarded(offsets)), hc = upload(guarded(columns));
        auto hv = upload(guarded(values)), hr = upload(guarded(rhs)), hx = upload(guarded(x));
        auto o = gpu::allocate<std::uint32_t>(device, ho.size(), memory::device);
        auto c = gpu::allocate<std::uint32_t>(device, hc.size(), memory::device);
        auto v = gpu::allocate<float>(device, hv.size(), memory::device);
        auto r = gpu::allocate<float>(device, hr.size(), memory::device);
        auto dx = gpu::allocate<float>(device, hx.size(), memory::device);
        auto rx = gpu::allocate<float>(device, hx.size(), memory::readback);
        auto rs = device.allocate(sizeof(iteration_state), memory::readback);
        const gpu::csr_view matrix(n, o.view(start, n + 1), c.view(start, n), v.view(start, n));
        const auto rhs_view = r.view(start, n);
        gpu::conjugate_gradient solver(device, cg, matrix, 0.f, dx.view(start, n));
        device.begin();
        gpu::copy(device, ho.view(), o.view()); gpu::copy(device, hc.view(), c.view());
        gpu::copy(device, hv.view(), v.view()); gpu::copy(device, hr.view(), r.view());
        gpu::copy(device, hx.view(), dx.view());
        solver.record_init(rhs_view);
        for (unsigned i = 0; i < 3; ++i) solver.record_step();
        solver.record_residual_sq(rhs_view, total.view());
        gpu::copy(device, dx.view(), rx.view());
        device.copy(solver.status_buffer(), rs);
        gpu::copy(device, total.view(), read_total.view());
        device.submit();
        std::array<iteration_state, 1> state{};
        x.resize(start + n + 1);
        rx.read(x);
        rs.read(std::as_writable_bytes(std::span(state)));
        read_total.read(observed);
        if (x != guarded(solution) || state[0].status != iteration_status::residual_converged ||
            state[0].iterations != 1 || state[0].residual_squared != 0 || observed[0] != 0)
            throw std::runtime_error("installed GPU CG mismatch");
        std::cout << "Installed GPU consumer: exact resident CG with guarded CSR and solution views passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
