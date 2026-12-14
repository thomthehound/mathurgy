#ifdef MATHURGY_TEST_D3D12
#include <mathurgy/d3d12/runtime.hpp>
#else
#include <mathurgy/vk/runtime.hpp>
#endif
#include <mathurgy/gpu/gemm.hpp>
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
            const auto bytes = std::as_bytes(std::span(values));
            auto storage = device.allocate(bytes.size(), memory::upload);
            storage.write(bytes);
            return storage;
        };
        auto ha = upload(a), hb = upload(b);
        auto da = device.allocate(ha.size(), memory::device);
        auto db = device.allocate(hb.size(), memory::device);
        auto dc = device.allocate(expected.size() * sizeof(float), memory::device);
        auto total = device.allocate(sizeof(float), memory::device);
        auto read_matrix = device.allocate(dc.size(), memory::readback);
        auto read_total = device.allocate(total.size(), memory::readback);
        gpu::sum32 sum(device, d.rows * d.cols);

        device.begin();
        device.copy(ha, da);
        device.copy(hb, db);
        gpu::gemm(device, gemm,
            gpu::matrix<float>(da, {d.rows, d.inner, a_pitch}),
            gpu::matrix<float>(db, {d.inner, d.cols}),
            gpu::matrix<float>(dc, {d.rows, d.cols}));
        sum.record(cg.reduce, fill, gpu::view<float>(dc, 0, expected.size()), gpu::view<float>(total, 0, 1));
        device.copy(dc, read_matrix);
        device.copy(total, read_total);
        device.submit();

        std::array<float, 1> observed{};
        read_matrix.read(std::as_writable_bytes(std::span(actual)));
        read_total.read(std::as_writable_bytes(std::span(observed)));
        if (actual != expected || observed[0] != expected_sum)
            throw std::runtime_error("installed GPU contraction/reduction mismatch");
        std::cout << "Installed GPU consumer: exact dependent pitched GEMM and reduction passed\n";

        // The empty domain overwrites a nonzero resident scalar with the sum identity.
        const std::array<std::uint32_t, 2> empty_offsets{0, 0};
        auto he = upload(empty_offsets);
        auto de = device.allocate(he.size(), memory::device);
        auto read_seed = device.allocate(sizeof(float), memory::readback);
        device.begin();
        device.copy(he, de);
        gpu::fill32(device, segmented.fill, gpu::view<float>(total, 0, 1), 12345.f);
        device.copy(total, read_seed);
        gpu::segmented_sum(device, segmented, gpu::view<float>(dc, 0, 0),
            gpu::view<std::uint32_t>(de, 0, 2), gpu::view<float>(total, 0, 1));
        device.copy(total, read_total);
        device.submit();
        read_total.read(std::as_writable_bytes(std::span(observed)));
        std::array<float, 1> seed{};
        read_seed.read(std::as_writable_bytes(std::span(seed)));
        if (seed[0] != 12345.f || observed[0] != 0.f)
            throw std::runtime_error("installed fill/empty segmented sum mismatch");

        gpu::sum32 empty_sum(device, 0);
        device.begin();
        gpu::fill32(device, fill, gpu::view<float>(total, 0, 1), 12345.f);
        empty_sum.record(cg.reduce, fill, gpu::view<float>(dc, 0, 0), gpu::view<float>(total, 0, 1));
        device.copy(total, read_total);
        device.submit();
        read_total.read(std::as_writable_bytes(std::span(observed)));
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
        auto ho = upload(guarded(offsets)), hc = upload(guarded(columns)), hv = upload(guarded(values)),
             hr = upload(guarded(rhs)), hx = upload(guarded(x));
        auto o = device.allocate(ho.size(), memory::device);
        auto c = device.allocate(hc.size(), memory::device);
        auto v = device.allocate(hv.size(), memory::device);
        auto r = device.allocate(hr.size(), memory::device);
        auto dx = device.allocate(hx.size(), memory::device);
        auto rx = device.allocate(hx.size(), memory::readback);
        auto rs = device.allocate(sizeof(iteration_state), memory::readback);
        const gpu::csr_view matrix(n, gpu::view<std::uint32_t>(o, start, n + 1),
            gpu::view<std::uint32_t>(c, start, n), gpu::view<float>(v, start, n));
        const auto rhs_view = gpu::view<float>(r, start, n);
        gpu::conjugate_gradient solver(device, cg, matrix, 0.f, gpu::view<float>(dx, start, n));
        device.begin();
        device.copy(ho, o); device.copy(hc, c); device.copy(hv, v);
        device.copy(hr, r); device.copy(hx, dx);
        solver.record_init(rhs_view);
        for (unsigned i = 0; i < 3; ++i) solver.record_step();
        solver.record_residual_sq(rhs_view, gpu::view<float>(total, 0, 1));
        device.copy(dx, rx);
        device.copy(solver.status_buffer(), rs);
        device.copy(total, read_total);
        device.submit();
        std::array<iteration_state, 1> state{};
        x.resize(start + n + 1);
        rx.read(std::as_writable_bytes(std::span(x)));
        rs.read(std::as_writable_bytes(std::span(state)));
        read_total.read(std::as_writable_bytes(std::span(observed)));
        if (x != guarded(solution) || state[0].status != iteration_status::residual_converged ||
            state[0].iterations != 1 || state[0].residual_squared != 0 || observed[0] != 0)
            throw std::runtime_error("installed GPU CG mismatch");
        std::cout << "Installed GPU consumer: exact resident CG with guarded CSR and solution views passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
