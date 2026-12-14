#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace mathurgy::gpu {

// Fixed-capacity ownership of reusable workspaces on one ordered queue.
// The factory constructs each workspace once. No implicit waits, growth or
// allocations on acquisition/retirement. The pool and its workspaces must
// outlive all recorded uses. Access is externally serialized.
template<class Device, class Workspace>
class workspace_pool {
    struct entry {
        Workspace storage;
        std::uint64_t completion = 0;
        bool leased = false;
    };
    Device& device;
    std::vector<entry> entries;

public:
    template<class Factory>
    workspace_pool(Device& d, std::size_t capacity, Factory&& factory) : device(d) {
        if (!capacity) throw std::invalid_argument("zero workspace capacity");
        entries.reserve(capacity);
        for (std::size_t i = 0; i < capacity; ++i)
            entries.push_back({factory(), 0, false});
    }

    workspace_pool(const workspace_pool&) = delete;
    workspace_pool& operator=(const workspace_pool&) = delete;

    // Prefer unused storage, then the oldest retired workspace. Queue order
    // makes one completion query sufficient even if multiple slots are pending.
    Workspace* try_acquire() {
        entry* oldest = nullptr;
        for (auto& e : entries) {
            if (e.leased) continue;
            if (!e.completion) {
                e.leased = true;
                return &e.storage;
            }
            if (!oldest || e.completion < oldest->completion) oldest = &e;
        }
        if (!oldest || !device.ready(oldest->completion)) return nullptr;
        oldest->completion = 0;
        oldest->leased = true;
        return &oldest->storage;
    }

    // Relinquish all borrowed access to this workspace. Supply the submission
    // number of its final recorded use on this queue, after submission.
    // Zero is permitted only when there are no outstanding or recorded uses.
    void retire(Workspace& storage, std::uint64_t submission) {
        for (auto& e : entries) {
            if (&e.storage != &storage) continue;
            if (!e.leased) throw std::logic_error("workspace is not acquired");
            e.completion = submission;
            e.leased = false;
            return;
        }
        throw std::invalid_argument("workspace belongs to another pool");
    }
};

template<class Device, class Factory>
workspace_pool(Device&, std::size_t, Factory&&) -> workspace_pool<Device, std::invoke_result_t<Factory&>>;
}
