#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/reduction.hpp>
#include <cstring>

namespace mathurgy::qualification {

template<class Device>
void qualify_host_visible(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    using gpu::host_access;
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    auto gemm = gpu::make_gemm_pipelines(device, shaders, fill);
    auto reduce = device.create_pipeline(gpu::kernel::reduce_fp32, shaders);
    for (const auto d : {gpu::dimensions{1, 1, 1}, gpu::dimensions{17, 5, 19}}) {
        const auto alignment = device.storage_alignment() / sizeof(float);
        const auto start = alignment;
        const auto size_a = d.rows * d.inner, size_b = d.inner * d.cols, size_c = d.rows * d.cols;
        auto a = device.allocate((start + size_a + 1) * sizeof(float), memory::host_visible);
        auto b = device.allocate(size_b * sizeof(float), memory::host_visible);
        auto c = device.allocate((start + size_c + 1) * sizeof(float), memory::host_visible);
        auto total = device.allocate(sizeof(float), memory::host_visible);
        if constexpr (requires { a.memory_type_index(); })
            std::cout << "Host-visible memory types (A/B/C/total): " << a.memory_type_index()
                      << '/' << b.memory_type_index() << '/' << c.memory_type_index()
                      << '/' << total.memory_type_index() << '\n';
        constexpr float guard = -12345.0f;
        const auto put = [](auto& buffer, std::size_t first, std::span<const float> values) {
            auto mapped = buffer.template map<host_access::write>(first * sizeof(float), values.size_bytes());
            std::memcpy(mapped.bytes().data(), values.data(), values.size_bytes());
        };
        const auto get = [](auto& buffer, std::span<float> values) {
            auto mapped = buffer.template map<host_access::read>(0, values.size_bytes());
            std::memcpy(values.data(), mapped.bytes().data(), values.size_bytes());
        };
        std::vector<float> av(size_a), bv(size_b), actual(start + size_c + 1, guard);
        std::vector<float> seed_a(start + size_a + 1, guard), seed_c = actual;
        put(a, 0, seed_a); put(c, 0, seed_c);
        {
            auto mapped = a.template map<host_access::read>(0, sizeof(float));
            bool rejected = false;
            try { (void)a.template map<host_access::write>(0, sizeof(float)); }
            catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) throw std::runtime_error("overlapping host mapping accepted");
        }
        bool rejected = false;
        try { (void)a.template map<host_access::read>(a.size(), sizeof(float)); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("out-of-range host mapping accepted");
        const auto a_view = gpu::matrix<float>(a, {d.rows, d.inner}, start);
        const auto b_view = gpu::matrix<float>(b, {d.inner, d.cols});
        const auto c_view = gpu::matrix<float>(c, {d.rows, d.cols}, start);
        gpu::sum32 reduction(device, size_c);
        for (unsigned pass = 0; pass < 3; ++pass) {
            for (unsigned i = 0; i < size_a; ++i) av[i] = float(int((i + pass) % 7) - 3);
            for (unsigned i = 0; i < size_b; ++i) bv[i] = float(int((i + 2 * pass) % 11) - 5);
            put(a, start, av); put(b, 0, bv);
            std::array<float, 1> observed{guard};
            put(total, 0, observed);
            auto expected = seed_c;
            float sum = 0;
            for (unsigned row = 0; row < d.rows; ++row)
                for (unsigned col = 0; col < d.cols; ++col) {
                    float value = 0;
                    for (unsigned k = 0; k < d.inner; ++k)
                        value += av[row * d.inner + k] * bv[k * d.cols + col];
                    expected[start + row * d.cols + col] = value;
                    sum += value;
                }

            device.begin();
            gpu::gemm(device, gemm, a_view, b_view, c_view);
            reduction.record(reduce, fill, gpu::view<float>(c, start, size_c), gpu::view<float>(total, 0, 1));
            device.publish_host(c);
            device.publish_host(total);
            const auto submission = device.submit_async();
            device.wait(submission);
            get(c, actual); get(total, observed);
            if (actual != expected || observed[0] != sum)
                throw std::runtime_error("host-visible numerical composition mismatch");
        }
        // Read/modify/write the GPU result directly before its next device use.
        {
            auto mapped = c.template map<host_access::read_write>(start * sizeof(float), sizeof(float));
            float v;
            std::memcpy(&v, mapped.bytes().data(), sizeof(v));
            if (v != actual[start]) throw std::runtime_error("host read/write mapping mismatch");
            v += 1.0f;
            std::memcpy(mapped.bytes().data(), &v, sizeof(v));
            actual[start] += 1.0f;
        }
        // Native transfer into a mapped allocation uses the same publication contract.
        auto scratch = device.allocate(c_view.bytes().size(), memory::device);
        device.begin();
        device.copy(c_view.bytes(), gpu::buffer_range(scratch));
        device.copy(gpu::buffer_range(scratch), gpu::view<float>(a, start, size_c).bytes());
        device.publish_host(a);
        device.submit();
        std::vector<float> actual_a(seed_a.size());
        get(a, actual_a);
        auto expected_a = seed_a;
        std::copy(av.begin(), av.end(), expected_a.begin() + start);
        std::copy_n(actual.begin() + start, size_c, expected_a.begin() + start);
        if (actual_a != expected_a) throw std::runtime_error("host-visible transfer mismatch");
        std::cout << "Host-visible GEMM/reduction: " << d.rows << 'x' << d.inner << " * "
                  << d.inner << 'x' << d.cols << ", three CPU/GPU access cycles, exact guards and transfer\n";
    }
}
}
