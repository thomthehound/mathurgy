#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <span>
#include <type_traits>

namespace mathurgy::gpu {

// A scoped CPU access to device storage. No staging allocation or copy.
// The buffer must remain alive and unmoved; CPU access ends before recording.
// All access following GPU writes requires publication and completion.
// A write-only mapping must not read old contents. The span expires with the scope.
template<class Buffer, host_access Access>
class host_mapping {
    using byte_type = std::conditional_t<Access == host_access::read, const std::byte, std::byte>;
    Buffer& owner;
    std::size_t offset;
    std::span<byte_type> data;

public:
    host_mapping(Buffer& buffer, std::size_t start, std::size_t length)
        : owner(buffer), offset(start), data(buffer.map_host(start, length, Access), length) {}
    ~host_mapping() { owner.unmap_host(offset, data.size(), Access); }
    host_mapping(const host_mapping&) = delete;
    host_mapping& operator=(const host_mapping&) = delete;

    std::span<byte_type> bytes() const noexcept { return data; }
};
}
