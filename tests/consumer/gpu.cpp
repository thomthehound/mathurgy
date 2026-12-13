#ifdef MATHURGY_TEST_D3D12
#include <mathurgy/d3d12/runtime.hpp>
#else
#include <mathurgy/vulkan/runtime.hpp>
#endif
#include <mathurgy/gpu/gemm.hpp>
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
        vulkan::device device(adapter, 3, 7);
#endif
        auto gemm = device.create_pipeline(gpu::kernel::gemm, argv[1]);
        auto reduce = device.create_pipeline(gpu::kernel::reduce_fp32, argv[1]);
        constexpr gpu::dimensions d{17, 33, 19};
        std::vector<float> a(d.rows * d.inner), b(d.inner * d.cols), expected(d.rows * d.cols),
            actual(expected.size());
        for (unsigned i = 0; i < a.size(); ++i) a[i] = float(int(i % 7) - 3);
        for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 11) - 5);
        float expected_sum = 0;
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned c = 0; c < d.cols; ++c) {
                int sum = 0;
                for (unsigned k = 0; k < d.inner; ++k)
                    sum += int(a[r * d.inner + k]) * int(b[k * d.cols + c]);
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
        gpu::gemm(device, gemm, d, da, db, dc);
        sum.record(reduce, dc, total);
        device.copy(dc, read_matrix);
        device.copy(total, read_total);
        device.submit();

        std::array<float, 1> observed{};
        read_matrix.read(std::as_writable_bytes(std::span(actual)));
        read_total.read(std::as_writable_bytes(std::span(observed)));
        if (actual != expected || observed[0] != expected_sum)
            throw std::runtime_error("installed GPU contraction/reduction mismatch");
        std::cout << "Installed GPU consumer: exact dependent GEMM and reduction passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
