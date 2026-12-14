#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/storage.hpp>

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
        auto a = gpu::allocate<float>(device, start + size_a + 1, memory::host_visible);
        auto b = gpu::allocate<float>(device, size_b, memory::host_visible);
        auto c = gpu::allocate<float>(device, start + size_c + 1, memory::host_visible);
        auto total = gpu::allocate<float>(device, 1, memory::host_visible);
        if constexpr (requires { a.native().memory_type_index(); })
            std::cout << "Host-visible memory types (A/B/C/total): " << a.native().memory_type_index()
                      << '/' << b.native().memory_type_index() << '/' << c.native().memory_type_index()
                      << '/' << total.native().memory_type_index() << '\n';
        constexpr float guard = -12345.0f;
        const auto put = [](auto& buffer, std::size_t first, std::span<const float> values) {
            auto mapped = buffer.template map<host_access::write>(first, values.size());
            mapped.write(values);
        };
        const auto get = [](auto& buffer, std::span<float> values) {
            auto mapped = buffer.template map<host_access::read>();
            mapped.read(values);
        };
        std::vector<float> av(size_a), bv(size_b), actual(start + size_c + 1, guard);
        std::vector<float> seed_a(start + size_a + 1, guard), seed_c = actual;
        put(a, 0, seed_a); put(c, 0, seed_c);
        {
            auto mapped = a.template map<host_access::read>(0, 1);
            bool rejected = false;
            try { (void)a.template map<host_access::write>(0, 1); }
            catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) throw std::runtime_error("overlapping host mapping accepted");
        }
        bool rejected = false;
        try { (void)a.template map<host_access::read>(a.size(), 1); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("out-of-range host mapping accepted");
        const auto a_view = a.matrix({d.rows, d.inner}, start);
        const auto b_view = b.matrix({d.inner, d.cols});
        const auto c_view = c.matrix({d.rows, d.cols}, start);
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
            reduction.record(reduce, fill, c.view(start, size_c), total.view());
            device.publish_host(c.native());
            device.publish_host(total.native());
            const auto submission = device.submit_async();
            device.wait(submission);
            get(c, actual); get(total, observed);
            if (actual != expected || observed[0] != sum)
                throw std::runtime_error("host-visible numerical composition mismatch");
        }
        // Read/modify/write the GPU result directly before its next device use.
        {
            auto mapped = c.template map<host_access::read_write>(start, 1);
            std::array<float, 1> v;
            mapped.read(v);
            if (v[0] != actual[start]) throw std::runtime_error("host read/write mapping mismatch");
            bool rejected = false;
            try { mapped.write(std::span<const float>{}); }
            catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) throw std::runtime_error("mismatched mapped write accepted");
            v[0] += 1.0f;
            mapped.write(v);
            actual[start] += 1.0f;
        }
        // Native transfer into a mapped allocation uses the same publication contract.
        auto scratch = gpu::allocate<float>(device, size_c, memory::device);
        device.begin();
        gpu::copy(device, c.view(start, size_c), scratch.view());
        gpu::copy(device, scratch.view(), a.view(start, size_c));
        device.publish_host(a.native());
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
