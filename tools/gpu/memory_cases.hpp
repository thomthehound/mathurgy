#pragma once
#include "gemm_cases.hpp"
#include <chrono>
#include <cstring>
#include <type_traits>

namespace mathurgy::qualification {

template<class Device, class Pipeline, class AllocateHost>
void qualify_memory(Device& device, Pipeline& stream, AllocateHost&& allocate_host) {
    using gpu::memory;
    using gpu::host_access;
    using clock = std::chrono::steady_clock;
    const auto median = [](auto samples) {
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };
    for (const unsigned count : {262144u, 8388608u}) {
        const auto bytes = std::size_t(count) * sizeof(std::uint32_t);
        std::vector<std::uint32_t> input(count), actual(count), poison(count, 0xdeadbeefu);
        for (unsigned i = 0; i < count; ++i) input[i] = i * 0x9e3779b9u + 17u;
        auto upload = device.allocate(bytes, memory::upload);
        auto seed = device.allocate(bytes, memory::upload);
        auto readback = device.allocate(bytes, memory::readback);
        auto a = device.allocate(bytes, memory::device);
        auto b = device.allocate(bytes, memory::device);
        auto x = allocate_host(bytes);
        auto y = allocate_host(bytes);
        upload.write(std::as_bytes(std::span(input)));
        seed.write(std::as_bytes(std::span(poison)));
        std::cout << "Memory workload: " << bytes / (1024 * 1024) << " MiB";
        if constexpr (requires { x.memory_type_index(); })
            std::cout << ", native types device/upload/readback/host "
                      << a.memory_type_index() << '/' << upload.memory_type_index() << '/'
                      << readback.memory_type_index() << '/' << x.memory_type_index();
        std::cout << '\n';

        const auto host_write = [&] {
            auto mapping = x.template map<host_access::write>(0, bytes);
            std::memcpy(mapping.bytes().data(), input.data(), bytes);
        };
        const auto host_read = [&](auto& storage) {
            auto mapping = storage.template map<host_access::read>(0, bytes);
            std::memcpy(actual.data(), mapping.bytes().data(), bytes);
        };
        const auto cpu_measure = [&](const char* name, auto&& operation, auto&& verify) {
            std::array<double, 7> samples{};
            for (unsigned i = 0; i < 10; ++i) {
                const auto begin = clock::now();
                operation();
                const auto ms = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
                verify();
                if (i >= 3) samples[i - 3] = ms;
            }
            const auto ms = median(samples);
            if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("invalid host timestamp");
            std::cout << name << ": " << ms << " ms, " << double(bytes) / (ms * 1e6)
                      << " GB/s payload\n";
        };
        cpu_measure("CPU mapped write", host_write, [&] {
            host_read(x);
            if (actual != input) throw std::runtime_error("mapped write mismatch");
        });
        cpu_measure("CPU mapped read", [&] { host_read(x); }, [&] {
            if (actual != input) throw std::runtime_error("mapped read mismatch");
        });
        device.begin();
        device.copy(upload, a);
        device.submit();

        const auto measure = [&](const char* name, auto& src, auto& dst,
                                 memory destination_kind, bool shader) {
            // Seed the actual destination, not a separate witness buffer.
            device.begin();
            device.copy(seed, dst);
            device.submit();
            std::array<double, 7> gpu_ms{}, wall_ms{};
            constexpr std::uint32_t mask = 0xa5a5a5a5u;
            for (unsigned i = 0; i < 10; ++i) {
                const auto begin = clock::now();
                device.begin(true);
                if (shader) {
                    using buffer = std::remove_reference_t<decltype(src)>;
                    buffer* reads[]{&src};
                    buffer* writes[]{&dst};
                    device.dispatch(stream, {(count + 255) / 256}, reads, writes, {count, mask ^ i, 0, 0});
                } else {
                    device.copy(src, dst);
                }
                device.submit();
                const double wall = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
                const double gpu = device.elapsed_ms();
                if (!(gpu > 0) || !std::isfinite(gpu))
                    throw std::runtime_error("invalid bandwidth timestamp");
                if (i >= 3) { gpu_ms[i - 3] = gpu; wall_ms[i - 3] = wall; }
            }
            if (destination_kind == memory::host_visible) {
                device.begin();
                device.publish_host(dst);
                device.submit();
                host_read(dst);
            } else if (destination_kind == memory::readback) {
                dst.read(std::as_writable_bytes(std::span(actual)));
            } else {
                device.begin();
                device.copy(dst, readback);
                device.submit();
                readback.read(std::as_writable_bytes(std::span(actual)));
            }
            const auto expected_mask = shader ? mask ^ 9u : 0u;
            for (unsigned i = 0; i < count; ++i)
                if (actual[i] != (input[i] ^ expected_mask))
                    throw std::runtime_error(std::string(name) + " data mismatch at " + std::to_string(i));
            const auto ms = median(gpu_ms);
            std::cout << name << ": GPU " << ms << " ms, host " << median(wall_ms)
                      << " ms, " << double(bytes) / (ms * 1e6) << " GB/s payload\n";
        };
        measure("Copy upload -> device", upload, b, memory::device, false);
        measure("Copy device -> readback", a, readback, memory::readback, false);
        measure("Copy device -> device", a, b, memory::device, false);
        measure("Copy host-visible -> host-visible", x, y, memory::host_visible, false);
        measure("Copy host-visible -> device", x, b, memory::device, false);
        measure("Copy device -> host-visible", a, y, memory::host_visible, false);
        measure("Shader device -> device", a, b, memory::device, true);
        measure("Shader host-visible -> host-visible", x, y, memory::host_visible, true);
        measure("Shader host-visible -> device", x, b, memory::device, true);
        measure("Shader device -> host-visible", a, y, memory::host_visible, true);
    }
}
}
