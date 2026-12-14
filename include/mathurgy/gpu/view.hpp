#pragma once
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace mathurgy::gpu {

// A borrowed contiguous byte range. The allocation must remain alive and
// unmoved through completion of every recorded use. No allocation or copy.
template<class Buffer>
class buffer_range {
    Buffer* owner = nullptr;
    std::size_t start = 0, length = 0;

public:
    buffer_range() = default;

    explicit buffer_range(Buffer& allocation)
        : owner(&allocation), start(0), length(allocation.size()) {}

    buffer_range(Buffer& allocation, std::size_t offset, std::size_t bytes)
        : owner(&allocation), start(offset), length(bytes) {
        if (offset > allocation.size() || bytes > allocation.size() - offset)
            throw std::out_of_range("buffer range exceeds allocation");
    }

    Buffer* allocation_ptr() const noexcept { return owner; }
    Buffer& allocation() const {
        if (!owner) throw std::invalid_argument("empty range has no allocation");
        return *owner;
    }
    std::size_t offset() const noexcept { return start; }
    std::size_t size() const noexcept { return length; }
};

// Logical element extent, independent of the containing allocation's capacity.
// The element type describes the stored representation, not its arithmetic.
template<class T, class Buffer>
class buffer_view {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_const_v<T> && !std::is_volatile_v<T>);
    buffer_range<Buffer> storage;

    static buffer_range<Buffer> make_range(Buffer& allocation, std::size_t first,
                                          std::size_t count) {
        if (first > allocation.size() / sizeof(T) ||
            count > allocation.size() / sizeof(T) - first)
            throw std::out_of_range("typed view exceeds allocation");
        return {allocation, first * sizeof(T), count * sizeof(T)};
    }

public:
    using value_type = T;

    buffer_view() = default;

    buffer_view(Buffer& allocation, std::size_t first, std::size_t count)
        : storage(make_range(allocation, first, count)) {}

    std::size_t size() const noexcept { return storage.size() / sizeof(T); }
    buffer_range<Buffer> bytes() const noexcept { return storage; }

    buffer_view subview(std::size_t first, std::size_t count) const {
        if (first > size() || count > size() - first)
            throw std::out_of_range("typed subview exceeds view");
        if (!size()) return *this;
        return {storage.allocation(), storage.offset() / sizeof(T) + first, count};
    }
};

template<class T, class Buffer>
buffer_view<T, Buffer> view(Buffer& allocation, std::size_t first, std::size_t count) {
    return {allocation, first, count};
}
}
