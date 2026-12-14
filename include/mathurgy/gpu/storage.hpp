#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <mathurgy/gpu/host_mapping.hpp>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace mathurgy::gpu {

// Owns native storage in units of its stored element representation.
// Views borrow the native allocation; retain it unmoved through completion.
template<class T, class Buffer>
class typed_buffer {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_const_v<T> && !std::is_volatile_v<T>);
    std::optional<Buffer> storage;

    static std::size_t byte_count(std::size_t count) {
        if (count > (std::numeric_limits<std::size_t>::max)() / sizeof(T))
            throw std::length_error("typed allocation exceeds byte extent");
        return count * sizeof(T);
    }

public:
    template<class Device, class... Args>
    explicit typed_buffer(Device& device, std::size_t count, memory kind, Args&&... args) {
        if (count) storage.emplace(device.allocate(byte_count(count), kind, std::forward<Args>(args)...));
    }

    std::size_t size() const noexcept { return storage ? storage->size() / sizeof(T) : 0; }
    Buffer& native() { return storage.value(); }

    buffer_view<T, Buffer> view(std::size_t first, std::size_t count) {
        if (storage) return {*storage, first, count};
        if (first || count) throw std::out_of_range("typed view exceeds allocation");
        return {};
    }
    buffer_view<T, Buffer> view() { return view(0, size()); }

    matrix_view<T, Buffer> matrix(row_major_layout layout, std::size_t first = 0) {
        if (storage) return {*storage, layout, first};
        if (first) throw std::out_of_range("matrix offset exceeds allocation");
        return matrix_view<T, Buffer>(layout);
    }

    template<host_access Access>
    auto map(std::size_t first, std::size_t count) {
        return host_mapping<Buffer, Access, T>(native(), byte_count(first), byte_count(count));
    }

    template<host_access Access>
    auto map() { return map<Access>(0, size()); }

    void write(std::span<const T> values) {
        if (storage) storage->write(std::as_bytes(values));
        else if (!values.empty()) throw std::invalid_argument("upload size mismatch");
    }
    void read(std::span<T> values) const {
        if (storage) storage->read(std::as_writable_bytes(values));
        else if (!values.empty()) throw std::invalid_argument("readback size mismatch");
    }
};

template<class T, class Device, class... Args>
auto allocate(Device& device, std::size_t count, memory kind, Args&&... args) {
    using Buffer = decltype(device.allocate(std::size_t{}, kind, std::forward<Args>(args)...));
    return typed_buffer<T, Buffer>(device, count, kind, std::forward<Args>(args)...);
}

// Both views describe the same stored representation; native copy enforces
// equal byte extents, placement, alignment and recording requirements.
template<class Device, class T, class Buffer>
void copy(Device& device, buffer_view<T, Buffer> source, buffer_view<T, Buffer> destination) {
    device.copy(source.bytes(), destination.bytes());
}
}
