#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <memory>
#include <span>

namespace mathurgy::vulkan {

class device;
enum class matrix_arithmetic { none, fp16, int8 };

// The device must outlive its resources; resources must outlive recorded uses.
class buffer {
    struct implementation;
    std::unique_ptr<implementation> impl;
    explicit buffer(std::unique_ptr<implementation>);
    friend class device;
public:
    ~buffer();
    buffer(buffer&&) noexcept;
    buffer& operator=(buffer&&) noexcept;
    std::size_t size() const noexcept;
    void write(std::span<const std::byte> data);
    void read(std::span<std::byte> data) const;
};

class pipeline {
    struct implementation;
    std::unique_ptr<implementation> impl;
    explicit pipeline(std::unique_ptr<implementation>);
    friend class device;
public:
    ~pipeline();
    pipeline(pipeline&&) noexcept;
    pipeline& operator=(pipeline&&) noexcept;
};

// Single recording; submit waits for completion. Host writes precede begin,
// reads follow submit. A failed recording or submission is not reusable.
class device {
    struct implementation;
    std::unique_ptr<implementation> impl;
public:
    static constexpr unsigned gemm_tile = 16;
    explicit device(unsigned adapter, unsigned dispatch_capacity, unsigned storage_descriptor_capacity,
                    matrix_arithmetic matrix = matrix_arithmetic::none);
    ~device();
    device(const device&) = delete;
    device& operator=(const device&) = delete;
    buffer allocate(std::size_t bytes, gpu::memory kind);
    pipeline create_pipeline(std::span<const char> shader, gpu::bindings layout, unsigned subgroup_size = 0);
    // Timed batches measure the native queue interval; results are valid after submit.
    void begin(bool timed = false);
    double elapsed_ms() const;
    void copy(buffer& source, buffer& destination);
    // Read-only buffers may repeat; writable buffers may not alias other bindings.
    void dispatch(pipeline& kernel, gpu::groups groups, std::span<buffer* const> reads,
                  std::span<buffer* const> writes, const gpu::constants& constants);
    void submit();
};

void list_adapters();
void report_capabilities(unsigned adapter);
}
