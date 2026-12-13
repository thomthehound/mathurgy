#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <memory>
#include <span>

namespace mathurgy::vulkan {

class gemm_device;

// Buffers belong to one device and must outlive every recorded use.
class buffer {
    struct implementation;
    std::unique_ptr<implementation> impl;
    explicit buffer(std::unique_ptr<implementation>);
    friend class gemm_device;
public:
    ~buffer();
    buffer(buffer&&) noexcept;
    buffer& operator=(buffer&&) noexcept;
    void write(std::span<const float> data);
    void read(std::span<float> data) const;
};

// One recording at a time; submit completes it before returning.
// The device must outlive its buffers. Host writes precede begin; reads follow submit.
// A failed recording or submission is not reusable.
class gemm_device {
    struct implementation;
    std::unique_ptr<implementation> impl;
public:
    gemm_device(unsigned adapter, std::span<const char> shader, unsigned dispatch_capacity);
    ~gemm_device();
    gemm_device(const gemm_device&) = delete;
    gemm_device& operator=(const gemm_device&) = delete;
    buffer allocate(std::size_t bytes, gpu::memory kind);
    void begin();
    void copy(buffer& source, buffer& destination);
    void dispatch(gpu::dimensions d, buffer& a, buffer& b, buffer& c);
    void submit();
};

void list_adapters();
}
