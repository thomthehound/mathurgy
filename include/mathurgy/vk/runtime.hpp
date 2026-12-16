#pragma once
#include <mathurgy/gpu/kernels.hpp>
#include <mathurgy/gpu/view.hpp>
#include <mathurgy/gpu/host_mapping.hpp>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace mathurgy::vk {

class device;
enum class matrix_arithmetic { none, fp16, int8 };
struct wide_arithmetic { bool int64 = false; bool fp64 = false; };
enum class shader_memory { ordinary, device_scope };
enum class clock_policy { default_mode, profiling, peak };

// The device must outlive its resources; resources must outlive recorded uses.
class buffer {
    struct implementation;
    std::unique_ptr<implementation> impl;
    explicit buffer(std::unique_ptr<implementation>);
    friend class device;
    template<class, gpu::host_access, class> friend class gpu::host_mapping;
    std::byte* map_host(std::size_t offset, std::size_t bytes, gpu::host_access access);
    void unmap_host(std::size_t offset, std::size_t bytes, gpu::host_access access) noexcept;
public:
    ~buffer();
    buffer(buffer&&) noexcept;
    buffer& operator=(buffer&&) noexcept;
    std::size_t size() const noexcept;
    // Native Vulkan memory-type index, as reported by the adapter capability query.
    unsigned memory_type_index() const noexcept;
    // Only host_visible allocations support scoped CPU access.
    template<gpu::host_access Access>
    auto map(std::size_t offset, std::size_t bytes) {
        return gpu::host_mapping<buffer, Access>(*this, offset, bytes);
    }
    void write(std::span<const std::byte> data);
    void read(std::span<std::byte> data) const;
};

// Owns a native executable; immutable binding layouts belong to the device.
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

// One recording at a time, with independently reusable submission contexts.
// Destruction drains the device's own outstanding command storage.
// Keep resources alive until their last submission completes. Host access
// requires completion of all conflicting uses and publication of device writes.
// Recording and submission are externally serialized; failed recordings or
// submissions are not reusable.
class device {
    struct implementation;
    std::unique_ptr<implementation> impl;
    bool try_begin_timestamps(unsigned count);
    template<class Binding>
    void bind_dispatch(pipeline& kernel, std::span<const Binding> reads,
                       std::span<const Binding> writes, gpu::constants constants, buffer* arguments = nullptr);
    template<class Binding>
    void dispatch_indirect_impl(pipeline& kernel, buffer& arguments, std::span<const Binding> reads,
                                std::span<const Binding> writes, gpu::constants constants);
public:
    static constexpr unsigned gemm_tile = gpu::specification(gpu::kernel::gemm).spirv_tile;
    // Default selection prefers timestamp-capable compute families, then graphics-free compute.
    // An explicit family selects that native compute-capable family directly.
    explicit device(unsigned adapter, unsigned in_flight = 1,
                    matrix_arithmetic matrix = matrix_arithmetic::none, wide_arithmetic wide = {},
                    shader_memory memory_model = shader_memory::ordinary,
                    std::optional<unsigned> queue_family = std::nullopt,
                    bool clock_control = false);
    ~device();
    // Diagnostic only. Requires explicit clock-control feature enablement and completed work.
    void set_clock_policy(clock_policy policy);
    device(const device&) = delete;
    device& operator=(const device&) = delete;
    // An explicit native index must satisfy the buffer's memory requirements.
    buffer allocate(std::size_t bytes, gpu::memory kind,
                    gpu::buffer_usage usage = gpu::buffer_usage::storage,
                    std::optional<unsigned> memory_type = std::nullopt);
    // Allocate nonoverlapping device storage buffers in a single native heap.
    // Each returned buffer owns its share of the heap lifetime; no aliasing or growth.
    std::vector<buffer> allocate_group(std::span<const std::size_t> sizes,
                                       std::optional<unsigned> memory_type = std::nullopt);
    // SPIR-V uses contiguous storage bindings at set zero and the declared number of push-constant words.
    pipeline create_pipeline(std::span<const char> shader, gpu::bindings layout, unsigned subgroup_size = 0);
    // Load a library kernel from the selected backend's shader artifact directory.
    pipeline create_pipeline(gpu::kernel id, const std::filesystem::path& shaders);
    // Timed batches use ALL_COMMANDS completion-stage timestamps at both endpoints.
    // Results are valid after completion and before the next recording.
    // Never waits for an occupied context. try_begin returns false if all are busy.
    bool try_begin(bool timed = false);
    void begin(bool timed = false);
    double elapsed_ms() const;
    // Opt-in intermediate queue timestamps. Record exactly checkpoints marks.
    void begin_trace(unsigned checkpoints);
    void mark_timestamp();
    // Consecutive intervals from batch start through the marks to batch end.
    std::vector<double> trace_intervals_ms() const;
    std::size_t storage_alignment() const noexcept;
    bool supports_subgroup_arithmetic() const noexcept;
    bool supports_subgroup_size(unsigned size) const noexcept;
    void copy(buffer& source, buffer& destination);
    // Byte ranges need four-byte aligned offsets and lengths. Empty copies do no work.
    void copy(gpu::buffer_range<buffer> source, gpu::buffer_range<buffer> destination);
    // Batch the dependencies for a population of upcoming compute reads.
    // Allocations remain live through submission completion; dispatch still binds them normally.
    void prepare_reads(std::span<buffer* const> reads);
    // Batch source visibility before independent upcoming copies.
    // Allocations remain live through submission completion; copies retain their destination dependencies.
    void prepare_copy_sources(std::span<buffer* const> sources);
    // Read-only buffers may repeat; writable buffers may not alias other bindings.
    void dispatch(pipeline& kernel, gpu::groups groups, std::span<buffer* const> reads,
                  std::span<buffer* const> writes, gpu::constants constants);
    // Range offsets satisfy storage_alignment() and the shader's element alignment.
    // Empty ranges cannot be bound. Writable allocations remain exclusive.
    void dispatch(pipeline& kernel, gpu::groups groups,
                  std::span<const gpu::buffer_range<buffer>> reads,
                  std::span<const gpu::buffer_range<buffer>> writes, gpu::constants constants);
    // A device-generated packet contains three uint32 group counts (zero is permitted).
    // Its producer guarantees each count is <= 65535. The packet may not alias bindings.
    void dispatch_indirect(pipeline& kernel, buffer& arguments, std::span<buffer* const> reads,
                           std::span<buffer* const> writes, gpu::constants constants);
    void dispatch_indirect(pipeline& kernel, buffer& arguments,
                           std::span<const gpu::buffer_range<buffer>> reads,
                           std::span<const gpu::buffer_range<buffer>> writes, gpu::constants constants);
    // Publish device writes to host-visible storage after its last recorded write.
    // CPU access begins only after the publishing submission completes.
    void publish_host(buffer& storage);
    // Submission numbers belong to this device's queue and remain valid after
    // a recording context is reused. ready never waits; wait is explicit.
    std::uint64_t submit_async();
    bool ready(std::uint64_t submission) const;
    void wait(std::uint64_t submission);
    void submit();
};

void list_adapters();
void report_capabilities(unsigned adapter);
}
