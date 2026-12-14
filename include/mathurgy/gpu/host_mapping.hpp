#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <span>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace mathurgy::gpu {

// A scoped CPU access to device storage. No staging allocation or copy.
// The buffer must remain alive and unmoved; CPU access ends before recording.
// All access following GPU writes requires publication and completion.
// A write-only mapping must not read old contents. The span expires with the scope.
template<class Buffer, host_access Access, class T = std::byte>
class host_mapping {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_const_v<T> && !std::is_volatile_v<T>);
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

    // Transfer representations without treating native mapped memory as
    // a C++ array of live T objects.
    void write(std::span<const T> values) requires (Access != host_access::read) {
        if (values.size_bytes() != data.size())
            throw std::invalid_argument("mapped write extent mismatch");
        std::memcpy(data.data(), values.data(), data.size());
    }

    void read(std::span<T> values) const requires (Access != host_access::write) {
        if (values.size_bytes() != data.size())
            throw std::invalid_argument("mapped read extent mismatch");
        std::memcpy(values.data(), data.data(), data.size());
    }
};
}
