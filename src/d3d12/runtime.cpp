#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstring>
#include <algorithm>
#include <array>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <mathurgy/d3d12/runtime.hpp>
#include "../gpu/shader_file.hpp"
#include "../gpu/heap_layout.hpp"
#include <type_traits>

using Microsoft::WRL::ComPtr;
namespace mathurgy::d3d12 {
namespace {
void check(HRESULT result, const char* operation) {
    if (FAILED(result))
        throw std::runtime_error(std::string(operation) + ": HRESULT " +
                                 std::to_string(static_cast<unsigned>(result)));
}

ComPtr<IDXGIFactory4> factory() {
    ComPtr<IDXGIFactory4> result;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&result)), "CreateDXGIFactory1");
    return result;
}

D3D12_RESOURCE_DESC buffer_description(UINT64 bytes, D3D12_RESOURCE_FLAGS flags) {
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    return desc;
}

ComPtr<ID3D12Resource> make_resource(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap,
                             D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
                             D3D12_CPU_PAGE_PROPERTY cpu_page = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK) {
    D3D12_HEAP_PROPERTIES properties{};
    properties.Type = heap;
    if (heap == D3D12_HEAP_TYPE_CUSTOM) {
        properties.CPUPageProperty = cpu_page;
        properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    }
    properties.CreationNodeMask = properties.VisibleNodeMask = 1;
    const auto desc = buffer_description(bytes, flags);
    ComPtr<ID3D12Resource> result;
    check(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state,
                                          nullptr, IID_PPV_ARGS(&result)), "CreateCommittedResource");
    return result;
}

void write_resource(ID3D12Resource* resource, std::span<const std::byte> data) {
    const D3D12_RANGE empty{0, 0};
    void* mapped{};
    check(resource->Map(0, &empty, &mapped), "Map upload");
    std::memcpy(mapped, data.data(), data.size_bytes());
    resource->Unmap(0, nullptr);
}


}

struct buffer::implementation {
    ID3D12Device* owner;
    ComPtr<ID3D12Heap> heap;
    ComPtr<ID3D12Resource> resource;
    std::size_t bytes;
    gpu::memory kind;
    gpu::buffer_usage usage;
    D3D12_RESOURCE_STATES state;
    const D3D12_GPU_VIRTUAL_ADDRESS address = resource->GetGPUVirtualAddress();
    UINT64 epoch = 0;
    bool host_mapped = false;

    void transition(D3D12_RESOURCE_BARRIER* barriers, unsigned& count, UINT64 recording_epoch, D3D12_RESOURCE_STATES next) {
        // Buffer states decay to COMMON after ExecuteCommandLists completes.
        if (epoch != recording_epoch) {
            state = D3D12_RESOURCE_STATE_COMMON;
            epoch = recording_epoch;
        }
        if ((state & next) == next) {
            if (next == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                auto& barrier = barriers[count++];
                barrier = {};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                barrier.UAV.pResource = resource.Get();
            }
            return;
        }
        constexpr auto read_states = static_cast<D3D12_RESOURCE_STATES>(
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
            D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        // Read promotions accumulate until the next write. Explicit read
        // transitions already include every supported read state.
        if ((state & read_states) == state && (next & read_states) == next) {
            state = static_cast<D3D12_RESOURCE_STATES>(state | next);
            return;
        }
        if (state != D3D12_RESOURCE_STATE_COMMON) {
            if (next & read_states) next = read_states;
            auto& barrier = barriers[count++];
            barrier = {};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {resource.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, next};
        }
        state = next;
    }
};

buffer::buffer(std::unique_ptr<implementation> value) : impl(std::move(value)) {}
buffer::~buffer() = default;
buffer::buffer(buffer&&) noexcept = default;
buffer& buffer::operator=(buffer&&) noexcept = default;

void buffer::write(std::span<const std::byte> data) {
    if (impl->kind != gpu::memory::upload || data.size_bytes() != impl->bytes)
        throw std::invalid_argument("upload size or memory kind");
    write_resource(impl->resource.Get(), data);
}
void buffer::read(std::span<std::byte> data) const {
    if (impl->kind != gpu::memory::readback || data.size_bytes() != impl->bytes)
        throw std::invalid_argument("readback size or memory kind");
    const D3D12_RANGE range{0, data.size_bytes()}, empty{0, 0};
    void* mapped{};
    check(impl->resource->Map(0, &range, &mapped), "Map readback");
    std::memcpy(data.data(), mapped, data.size_bytes());
    impl->resource->Unmap(0, &empty);
}

std::byte* buffer::map_host(std::size_t offset, std::size_t bytes, gpu::host_access access) {
    if (impl->kind != gpu::memory::host_visible || impl->host_mapped || !bytes ||
        offset > impl->bytes || bytes > impl->bytes - offset)
        throw std::invalid_argument("invalid host mapping");
    const D3D12_RANGE read_range = access == gpu::host_access::write ?
        D3D12_RANGE{0, 0} : D3D12_RANGE{offset, offset + bytes};
    void* mapped{};
    check(impl->resource->Map(0, &read_range, &mapped), "Map host-visible storage");
    impl->host_mapped = true;
    return static_cast<std::byte*>(mapped) + offset;
}

void buffer::unmap_host(std::size_t offset, std::size_t bytes, gpu::host_access access) noexcept {
    const D3D12_RANGE written = access == gpu::host_access::read ?
        D3D12_RANGE{0, 0} : D3D12_RANGE{offset, offset + bytes};
    impl->resource->Unmap(0, &written);
    impl->host_mapped = false;
}

std::size_t buffer::size() const noexcept { return impl->bytes; }

struct pipeline::implementation {
    ID3D12Device* owner;
    gpu::bindings layout;
    ID3D12RootSignature* root;
    ComPtr<ID3D12PipelineState> state;
};
pipeline::pipeline(std::unique_ptr<implementation> value) : impl(std::move(value)) {}
pipeline::~pipeline() = default;
pipeline::pipeline(pipeline&&) noexcept = default;
pipeline& pipeline::operator=(pipeline&&) noexcept = default;

struct device::implementation {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    struct context {
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> commands;
        ComPtr<ID3D12QueryHeap> timestamps;
        ComPtr<ID3D12Resource> timestamp_readback;
        UINT64 submission = 0;
        unsigned timestamp_capacity = 0;
        unsigned timestamp_count = 0;
        unsigned next_timestamp = 2;
    };
    std::vector<context> contexts;
    context* active = nullptr;
    ComPtr<ID3D12CommandSignature> dispatch_signature;
    UINT64 timestamp_frequency = 0;
    mutable UINT64 completed = 0;
    UINT64 fence_value = 0;
    bool recording = false;
    bool subgroup_arithmetic = false;
    unsigned subgroup_min = 0, subgroup_max = 0;
    struct root_layout {
        gpu::bindings shape;
        ComPtr<ID3D12RootSignature> root;
    };
    std::vector<root_layout> layouts;
    ID3D12PipelineState* bound_pipeline = nullptr;
    ID3D12RootSignature* bound_root = nullptr;
    std::array<D3D12_GPU_VIRTUAL_ADDRESS,31> bound_addresses{};
    std::vector<D3D12_RESOURCE_BARRIER> read_barriers;

    void validate_compute_buffer(const buffer* b) const {
        if (!b || b->impl->owner != device.Get() ||
            (b->impl->kind != gpu::memory::device &&
             (b->impl->kind != gpu::memory::host_visible || b->impl->host_mapped)))
            throw std::invalid_argument("invalid compute buffer");
    }

    void validate_copy_source(const buffer* b) const {
        if (!b || b->impl->owner != device.Get() ||
            b->impl->kind == gpu::memory::readback || b->impl->host_mapped)
            throw std::invalid_argument("invalid copy source");
    }

    implementation(IDXGIAdapter1* adapter, unsigned in_flight) : contexts(in_flight) {
        if (!in_flight) throw std::invalid_argument("zero recording contexts");
        check(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
        check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves)), "Wave capabilities");
        subgroup_arithmetic = waves.WaveOps != FALSE;
        if (subgroup_arithmetic) {
            D3D12_FEATURE_DATA_SHADER_MODEL model{D3D_SHADER_MODEL_6_6};
            const HRESULT status = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model));
            if (status != E_INVALIDARG) {
                check(status, "Shader model capabilities");
                if (model.HighestShaderModel >= D3D_SHADER_MODEL_6_6) {
                    subgroup_min = waves.WaveLaneCountMin;
                    subgroup_max = waves.WaveLaneCountMax;
                }
            }
        }
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        check(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        for (auto& ctx : contexts) {
            check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&ctx.allocator)),
                  "CreateCommandAllocator");
            check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, ctx.allocator.Get(), nullptr,
                                            IID_PPV_ARGS(&ctx.commands)), "CreateCommandList");
            check(ctx.commands->Close(), "Close initial command list");
        }
        static_assert(sizeof(D3D12_DISPATCH_ARGUMENTS) == sizeof(gpu::groups));
        D3D12_INDIRECT_ARGUMENT_DESC argument{};
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC signature{};
        signature.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
        signature.NumArgumentDescs = 1;
        signature.pArgumentDescs = &argument;
        check(device->CreateCommandSignature(&signature, nullptr, IID_PPV_ARGS(&dispatch_signature)),
              "CreateCommandSignature");
    }
    ~implementation() {
        if (fence_value > completed)
            fence->SetEventOnCompletion(fence_value, nullptr);
    }
    void require_recording() const {
        if (!recording) throw std::logic_error("no active recording");
    }
};

void list_adapters() {
    const auto dxgi = factory();
    for (unsigned i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        const auto status = dxgi->EnumAdapters1(i, &adapter);
        if (status == DXGI_ERROR_NOT_FOUND) break;
        check(status, "EnumAdapters1");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc), "GetDesc1");
        std::wcout << i << L": " << desc.Description
                   << ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ? L" (software)" : L"") << L'\n';
    }
}

void report_capabilities(unsigned index) {
    const auto dxgi = factory();
    ComPtr<IDXGIAdapter1> adapter;
    check(dxgi->EnumAdapters1(index, &adapter), "EnumAdapters1");
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc), "GetDesc1");
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("physical adapter required");
    std::cout << "D3D12 capabilities: adapter " << index << ", vendor " << desc.VendorId
              << ", device " << desc.DeviceId << '\n';
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
    D3D12_FEATURE_DATA_D3D12_OPTIONS arithmetic{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 narrow{};
    D3D12_FEATURE_DATA_ARCHITECTURE1 architecture{};
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &arithmetic, sizeof(arithmetic)), "D3D12_OPTIONS");
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves)), "D3D12_OPTIONS1");
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &narrow, sizeof(narrow)), "D3D12_OPTIONS4");
    check(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &architecture, sizeof(architecture)), "D3D12_ARCHITECTURE1");
    std::cout << "FP64: " << arithmetic.DoublePrecisionFloatShaderOps
              << ", int64: " << waves.Int64ShaderOps
              << ", native 16-bit arithmetic: " << narrow.Native16BitShaderOpsSupported << '\n'
              << "Wave ops: " << waves.WaveOps << ", lanes: " << waves.WaveLaneCountMin
              << "-" << waves.WaveLaneCountMax << ", total lanes: " << waves.TotalLaneCount << '\n'
              << "UMA: " << architecture.UMA << ", cache-coherent UMA: " << architecture.CacheCoherentUMA
              << ", isolated MMU: " << architecture.IsolatedMMU << '\n';

    // E_INVALIDARG identifies a query version unknown to the active runtime.
    // Query only older defined shader models in that case; propagate all other errors.
    for (unsigned requested = 0x6a; ; --requested) {
        D3D12_FEATURE_DATA_SHADER_MODEL model{static_cast<D3D_SHADER_MODEL>(requested)};
        const HRESULT status = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model));
        if (status == E_INVALIDARG && requested > 0x60) continue;
        check(status, "D3D12_FEATURE_SHADER_MODEL");
        const auto value = static_cast<unsigned>(model.HighestShaderModel);
        std::cout << "Shader model (capped at 6.10): " << (value >> 4) << "." << (value & 15) << '\n';
        break;
    }
    std::cout << "LinAlg matrix operation support requires a separate operation query; not probed\n";
}

device::device(unsigned index, unsigned in_flight) {
    const auto dxgi = factory();
    ComPtr<IDXGIAdapter1> adapter;
    check(dxgi->EnumAdapters1(index, &adapter), "EnumAdapters1");
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc), "GetDesc1");
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("physical adapter required");
    std::cout << "D3D12 adapter " << index << ", vendor " << desc.VendorId
              << ", device " << desc.DeviceId << '\n';
    impl = std::make_unique<implementation>(adapter.Get(), in_flight);
}
device::~device() = default;

buffer device::allocate(std::size_t bytes, gpu::memory kind, gpu::buffer_usage usage) {
    if (usage == gpu::buffer_usage::indirect && (kind != gpu::memory::device || bytes != sizeof(gpu::groups)))
        throw std::invalid_argument("invalid indirect argument allocation");
    if (kind == gpu::memory::host_visible) return allocate_host_visible(bytes, host_cache::write_back);
    if (!bytes || bytes % 4) throw std::invalid_argument("invalid buffer size");
    auto heap = D3D12_HEAP_TYPE_DEFAULT;
    auto state = D3D12_RESOURCE_STATE_COMMON;
    auto flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (kind == gpu::memory::upload) {
        heap = D3D12_HEAP_TYPE_UPLOAD;
        state = D3D12_RESOURCE_STATE_GENERIC_READ;
        flags = D3D12_RESOURCE_FLAG_NONE;
    } else if (kind == gpu::memory::readback) {
        heap = D3D12_HEAP_TYPE_READBACK;
        state = D3D12_RESOURCE_STATE_COPY_DEST;
        flags = D3D12_RESOURCE_FLAG_NONE;
    }
    return buffer(std::make_unique<buffer::implementation>(buffer::implementation{
        impl->device.Get(), {}, make_resource(impl->device.Get(), bytes, heap, state, flags), bytes, kind, usage, state}));
}

buffer device::allocate_host_visible(std::size_t bytes, host_cache cache) {
    if (!bytes || bytes % 4) throw std::invalid_argument("invalid buffer size");
    const auto page = cache == host_cache::write_back ?
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK : D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
    constexpr auto state = D3D12_RESOURCE_STATE_COMMON;
    return buffer(std::make_unique<buffer::implementation>(buffer::implementation{
        impl->device.Get(), {}, make_resource(impl->device.Get(), bytes, D3D12_HEAP_TYPE_CUSTOM,
            state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, page),
        bytes, gpu::memory::host_visible, gpu::buffer_usage::storage, state}));
}

std::vector<buffer> device::allocate_group(std::span<const std::size_t> sizes) {
    struct placement { D3D12_RESOURCE_DESC desc; UINT64 offset; };
    std::vector<placement> placements;
    placements.reserve(sizes.size());
    if (sizes.empty()) return {};
    std::uint64_t end = 0;
    for (const auto bytes : sizes) {
        if (!bytes || bytes % 4) throw std::invalid_argument("invalid buffer size");
        const auto desc = buffer_description(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        const auto requirements = impl->device->GetResourceAllocationInfo(0, 1, &desc);
        if (requirements.SizeInBytes == UINT64_MAX)
            throw std::length_error("invalid native buffer requirements");
        placements.push_back({desc, gpu::detail::place_resource(end, requirements.SizeInBytes,
                                                                 requirements.Alignment)});
    }
    D3D12_HEAP_DESC desc{};
    desc.SizeInBytes = end;
    desc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    desc.Properties.CreationNodeMask = desc.Properties.VisibleNodeMask = 1;
    desc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    ComPtr<ID3D12Heap> heap;
    check(impl->device->CreateHeap(&desc, IID_PPV_ARGS(&heap)), "CreateHeap");
    std::vector<buffer> result;
    result.reserve(sizes.size());
    for (const auto& place : placements) {
        ComPtr<ID3D12Resource> resource;
        constexpr auto state = D3D12_RESOURCE_STATE_COMMON;
        // Advanced placed-resource usage: disjoint ranges require no aliasing barriers.
        check(impl->device->CreatePlacedResource(heap.Get(), place.offset, &place.desc, state,
              nullptr, IID_PPV_ARGS(&resource)), "CreatePlacedResource");
        result.push_back(buffer(std::make_unique<buffer::implementation>(buffer::implementation{
            impl->device.Get(), heap, std::move(resource), static_cast<std::size_t>(place.desc.Width),
            gpu::memory::device, gpu::buffer_usage::storage, state})));
    }
    return result;
}

pipeline device::create_pipeline(std::span<const char> shader, gpu::bindings layout) {
    if (!layout.parameter_words || layout.parameter_words > 64)
        throw std::invalid_argument("invalid root constant count");
    const auto binding_limit = (64 - layout.parameter_words) / 2;
    if (!layout.writes || layout.reads > binding_limit || layout.writes > binding_limit - layout.reads)
        throw std::invalid_argument("root signature binding count exceeds limit");
    auto result = std::make_unique<pipeline::implementation>();
    result->owner = impl->device.Get();
    result->layout = layout;
    auto found = std::find_if(impl->layouts.begin(),impl->layouts.end(),[&](const auto& entry) {
        return entry.shape.reads == layout.reads && entry.shape.writes == layout.writes &&
               entry.shape.parameter_words == layout.parameter_words;
    });
    if (found == impl->layouts.end()) {
        implementation::root_layout entry{layout, {}};
        std::vector<D3D12_ROOT_PARAMETER> parameters(layout.reads + layout.writes + 1);
        for (unsigned i = 0; i < layout.reads; ++i) {
            parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            parameters[i].Descriptor.ShaderRegister = i;
        }
        for (unsigned i = 0; i < layout.writes; ++i) {
            auto& parameter = parameters[layout.reads + i];
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            parameter.Descriptor.ShaderRegister = i;
        }
        parameters.back().ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters.back().Constants.Num32BitValues = layout.parameter_words;
        D3D12_ROOT_SIGNATURE_DESC root_desc{};
        root_desc.NumParameters = static_cast<UINT>(parameters.size());
        root_desc.pParameters = parameters.data();
        ComPtr<ID3DBlob> serialized, errors;
        check(D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                          &serialized, &errors), "D3D12SerializeRootSignature");
        check(impl->device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(),
                                              IID_PPV_ARGS(&entry.root)), "CreateRootSignature");
        impl->layouts.push_back(std::move(entry));
        result->root = impl->layouts.back().root.Get();
    } else result->root = found->root.Get();
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = result->root;
    desc.CS = {shader.data(), shader.size()};
    check(impl->device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&result->state)),
          "CreateComputePipelineState");
    return pipeline(std::move(result));
}

pipeline device::create_pipeline(gpu::kernel id, const std::filesystem::path& shaders) {
    const auto spec = gpu::specification(id);
    if (spec.family == gpu::kernel_family::subgroup &&
        (!supports_subgroup_arithmetic() || (spec.subgroup_size && !supports_subgroup_size(spec.subgroup_size))))
        throw std::invalid_argument("kernel requires unsupported subgroup arithmetic or size");
    if (spec.family == gpu::kernel_family::matrix)
        throw std::invalid_argument("kernel unavailable on D3D12");
    if (id == gpu::kernel::gemm_fp64 || id == gpu::kernel::complex_gemm_fp64 ||
        id == gpu::kernel::gemm_significand_fp64 || id == gpu::kernel::spd_residual_fp64 ||
        id == gpu::kernel::refinement_update_fp64) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS arithmetic{};
        check(impl->device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS,&arithmetic,sizeof(arithmetic)),
              "D3D12_OPTIONS");
        if (!arithmetic.DoublePrecisionFloatShaderOps)
            throw std::invalid_argument("kernel requires FP64 shader arithmetic");
    }
    const auto code = gpu::detail::read_shader(shaders / (std::string(spec.name) + ".dxil"));
    return create_pipeline(code, spec.layout);
}

bool device::try_begin(bool timed) {
    return try_begin_timestamps(timed ? 2u : 0u);
}

bool device::try_begin_timestamps(unsigned count) {
    if (impl->recording) throw std::logic_error("recording already active");
    // Submission order assigns contexts cyclically; the next context is the oldest.
    auto& ctx = impl->contexts[impl->fence_value % impl->contexts.size()];
    if (ctx.submission && !ready(ctx.submission)) return false;
    impl->active = &ctx;
    if (count > ctx.timestamp_capacity) {
        if (!impl->timestamp_frequency) {
            check(impl->queue->GetTimestampFrequency(&impl->timestamp_frequency), "GetTimestampFrequency");
            if (!impl->timestamp_frequency) throw std::runtime_error("queue timestamps unavailable");
        }
        D3D12_QUERY_HEAP_DESC desc{};
        desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        desc.Count = count;
        ctx.timestamps.Reset();
        check(impl->device->CreateQueryHeap(&desc, IID_PPV_ARGS(&ctx.timestamps)), "CreateQueryHeap");
        ctx.timestamp_readback = make_resource(impl->device.Get(), UINT64(count) * sizeof(UINT64),
                                              D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        ctx.timestamp_capacity = count;
    }
    check(impl->active->allocator->Reset(), "Reset command allocator");
    check(impl->active->commands->Reset(impl->active->allocator.Get(), nullptr), "Reset command list");
    impl->bound_pipeline = nullptr;
    impl->bound_root = nullptr;
    impl->recording = true;
    ctx.timestamp_count = count;
    ctx.next_timestamp = 2;
    if (count) ctx.commands->EndQuery(ctx.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    return true;
}

void device::begin(bool timed) {
    if (!try_begin(timed)) throw std::logic_error("all recording contexts are in flight");
}

double device::elapsed_ms() const {
    if (impl->recording || !impl->active || !impl->active->timestamp_count || !ready(impl->active->submission))
        throw std::logic_error("no completed timed batch");
    const D3D12_RANGE range{0, 2 * sizeof(UINT64)}, empty{0, 0};
    void* mapped{};
    check(impl->active->timestamp_readback->Map(0, &range, &mapped), "Map timestamps");
    UINT64 values[2];
    std::memcpy(values, mapped, sizeof(values));
    impl->active->timestamp_readback->Unmap(0, &empty);
    return double(values[1] - values[0]) * 1000.0 / double(impl->timestamp_frequency);
}

void device::begin_trace(unsigned checkpoints) {
    if (!checkpoints || checkpoints > UINT32_MAX - 2u)
        throw std::invalid_argument("invalid timestamp checkpoint count");
    if (!try_begin_timestamps(checkpoints + 2u))
        throw std::logic_error("all recording contexts are in flight");
}

void device::mark_timestamp() {
    impl->require_recording();
    auto& ctx = *impl->active;
    if (ctx.next_timestamp >= ctx.timestamp_count)
        throw std::logic_error("timestamp checkpoint capacity exhausted");
    ctx.commands->EndQuery(ctx.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ctx.next_timestamp++);
}

std::vector<double> device::trace_intervals_ms() const {
    if (impl->recording || !impl->active || impl->active->timestamp_count <= 2 ||
        !ready(impl->active->submission))
        throw std::logic_error("no completed timestamp trace");
    const auto& ctx = *impl->active;
    std::vector<UINT64> values(ctx.timestamp_count);
    const D3D12_RANGE range{0, values.size() * sizeof(UINT64)}, empty{0, 0};
    void* mapped{};
    check(ctx.timestamp_readback->Map(0, &range, &mapped), "Map timestamp trace");
    std::memcpy(values.data(), mapped, range.End);
    ctx.timestamp_readback->Unmap(0, &empty);
    // Slots zero and one retain the ordinary batch endpoints.
    std::vector<double> intervals;
    intervals.reserve(values.size() - 1);
    auto previous = values[0];
    for (std::size_t i = 2; i <= values.size(); ++i) {
        const auto next = values[i == values.size() ? 1u : i];
        auto ticks = next - previous;
        intervals.push_back(double(ticks) * 1000.0 / double(impl->timestamp_frequency));
        previous = next;
    }
    return intervals;
}

bool device::supports_subgroup_arithmetic() const noexcept { return impl->subgroup_arithmetic; }
bool device::supports_subgroup_size(unsigned size) const noexcept {
    return size && !(size & (size - 1)) && size >= impl->subgroup_min && size <= impl->subgroup_max;
}

std::size_t device::storage_alignment() const noexcept {
    return 4;
}

void device::copy(buffer& source, buffer& destination) {
    copy(gpu::buffer_range(source), gpu::buffer_range(destination));
}

void device::copy(gpu::buffer_range<buffer> source, gpu::buffer_range<buffer> destination) {
    impl->require_recording();
    if (source.size() != destination.size()) throw std::invalid_argument("copy size mismatch");
    if (!source.size()) return;
    auto& s = *source.allocation().impl;
    auto& d = *destination.allocation().impl;
    impl->validate_copy_source(&source.allocation());
    if (d.owner != impl->device.Get() || &s == &d ||
        source.offset() % 4 || destination.offset() % 4 ||
        source.size() % 4 || d.kind == gpu::memory::upload || d.host_mapped)
        throw std::invalid_argument("invalid copy");
    D3D12_RESOURCE_BARRIER barriers[2];
    unsigned count = 0;
    if (s.kind != gpu::memory::upload) s.transition(barriers, count, impl->fence_value + 1, D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (d.kind != gpu::memory::readback) d.transition(barriers, count, impl->fence_value + 1, D3D12_RESOURCE_STATE_COPY_DEST);
    if (count) impl->active->commands->ResourceBarrier(count, barriers);
    impl->active->commands->CopyBufferRegion(d.resource.Get(), destination.offset(), s.resource.Get(), source.offset(), source.size());
}

void device::prepare_reads(std::span<buffer* const> reads) {
    impl->require_recording();
    if (reads.size() > UINT32_MAX) throw std::length_error("compute read frontier limit");
    impl->read_barriers.resize(reads.size());
    unsigned count = 0;
    for (auto* b : reads) {
        impl->validate_compute_buffer(b);
        b->impl->transition(impl->read_barriers.data(), count, impl->fence_value + 1,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    if (count) impl->active->commands->ResourceBarrier(count, impl->read_barriers.data());
}

void device::prepare_copy_sources(std::span<buffer* const> sources) {
    impl->require_recording();
    if (sources.size() > UINT32_MAX) throw std::length_error("copy source frontier limit");
    impl->read_barriers.resize(sources.size());
    unsigned count = 0;
    for (auto* b : sources) {
        impl->validate_copy_source(b);
        if (b->impl->kind != gpu::memory::upload)
            b->impl->transition(impl->read_barriers.data(), count, impl->fence_value + 1,
                                D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    if (count) impl->active->commands->ResourceBarrier(count, impl->read_barriers.data());
}

template<class Binding>
void device::bind_dispatch(pipeline& kernel, std::span<const Binding> reads,
                           std::span<const Binding> writes, gpu::constants constants, buffer* arguments) {
    impl->require_recording();
    if (kernel.impl->owner != impl->device.Get() ||
        reads.size() != kernel.impl->layout.reads || writes.size() != kernel.impl->layout.writes ||
        constants.size() != kernel.impl->layout.parameter_words)
        throw std::invalid_argument("pipeline binding mismatch");
    const auto allocation = [](const Binding& b) -> buffer* {
        if constexpr (std::is_same_v<Binding, buffer*>) return b;
        else return b.allocation_ptr();
    };
    const auto range_offset = [](const Binding& b) -> std::size_t {
        if constexpr (std::is_same_v<Binding, buffer*>) return 0;
        else return b.offset();
    };
    const auto validate = [&](const Binding& binding) {
        const auto* b = allocation(binding);
        impl->validate_compute_buffer(b);
        if constexpr (!std::is_same_v<Binding, buffer*>) {
            if (!binding.size() || binding.size() % 4 || binding.offset() % storage_alignment())
                throw std::invalid_argument("invalid dispatch range");
        }
    };
    for (const auto& b : reads) validate(b);
    for (std::size_t i = 0; i < writes.size(); ++i) {
        validate(writes[i]);
        const auto* owner = allocation(writes[i]);
        const auto aliases = [&](const Binding& b) { return allocation(b) == owner; };
        if (std::any_of(reads.begin(), reads.end(), aliases) ||
            std::any_of(writes.begin(), writes.begin() + i, aliases))
            throw std::invalid_argument("aliased writable allocation");
    }
    auto* cmd = impl->active->commands.Get();
    auto& p = *kernel.impl;
    if (impl->bound_pipeline != p.state.Get()) {
        cmd->SetPipelineState(p.state.Get());
        impl->bound_pipeline = p.state.Get();
    }
    const bool new_root = impl->bound_root != p.root;
    if (new_root) {
        cmd->SetComputeRootSignature(p.root);
        impl->bound_root = p.root;
    }
    // At most 31 root buffer bindings and one indirect argument resource.
    D3D12_RESOURCE_BARRIER barriers[32];
    unsigned count = 0, slot = 0;
    for (const auto& b : reads) {
        auto& x = *allocation(b)->impl;
        x.transition(barriers, count, impl->fence_value + 1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        const auto address = x.address + range_offset(b);
        if (new_root || impl->bound_addresses[slot] != address) {
            cmd->SetComputeRootShaderResourceView(slot, address);
            impl->bound_addresses[slot] = address;
        }
        ++slot;
    }
    for (const auto& b : writes) {
        auto& x = *allocation(b)->impl;
        x.transition(barriers, count, impl->fence_value + 1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const auto address = x.address + range_offset(b);
        if (new_root || impl->bound_addresses[slot] != address) {
            cmd->SetComputeRootUnorderedAccessView(slot, address);
            impl->bound_addresses[slot] = address;
        }
        ++slot;
    }
    if (arguments) arguments->impl->transition(barriers, count, impl->fence_value + 1, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    if (count) cmd->ResourceBarrier(count, barriers);
    cmd->SetComputeRoot32BitConstants(slot, static_cast<UINT>(constants.size()), constants.begin(), 0);
}

void device::dispatch(pipeline& kernel, gpu::groups groups, std::span<buffer* const> reads,
                      std::span<buffer* const> writes, gpu::constants constants) {
    if (!groups.x || !groups.y || !groups.z || groups.x > 65535 || groups.y > 65535 || groups.z > 65535)
        throw std::invalid_argument("invalid dispatch groups");
    bind_dispatch(kernel, reads, writes, constants);
    impl->active->commands->Dispatch(groups.x, groups.y, groups.z);
}

void device::dispatch(pipeline& kernel, gpu::groups groups,
                      std::span<const gpu::buffer_range<buffer>> reads,
                      std::span<const gpu::buffer_range<buffer>> writes, gpu::constants constants) {
    if (!groups.x || !groups.y || !groups.z || groups.x > 65535 || groups.y > 65535 || groups.z > 65535)
        throw std::invalid_argument("invalid dispatch groups");
    bind_dispatch(kernel, reads, writes, constants);
    impl->active->commands->Dispatch(groups.x, groups.y, groups.z);
}

template<class Binding>
void device::dispatch_indirect_impl(pipeline& kernel, buffer& arguments, std::span<const Binding> reads,
                                    std::span<const Binding> writes, gpu::constants constants) {
    const auto aliases = [&](const Binding& b) {
        if constexpr (std::is_same_v<Binding, buffer*>) return b == &arguments;
        else return b.allocation_ptr() == &arguments;
    };
    auto& packet = *arguments.impl;
    if (packet.owner != impl->device.Get() || packet.usage != gpu::buffer_usage::indirect ||
        std::any_of(reads.begin(), reads.end(), aliases) ||
        std::any_of(writes.begin(), writes.end(), aliases))
        throw std::invalid_argument("invalid indirect dispatch arguments");
    bind_dispatch(kernel, reads, writes, constants, &arguments);
    impl->active->commands->ExecuteIndirect(impl->dispatch_signature.Get(), 1, packet.resource.Get(), 0, nullptr, 0);
}

void device::dispatch_indirect(pipeline& kernel, buffer& arguments, std::span<buffer* const> reads,
                               std::span<buffer* const> writes, gpu::constants constants) {
    dispatch_indirect_impl(kernel, arguments, reads, writes, constants);
}

void device::dispatch_indirect(pipeline& kernel, buffer& arguments,
                               std::span<const gpu::buffer_range<buffer>> reads,
                               std::span<const gpu::buffer_range<buffer>> writes, gpu::constants constants) {
    dispatch_indirect_impl(kernel, arguments, reads, writes, constants);
}

void device::publish_host(buffer& storage) {
    impl->require_recording();
    auto& x = *storage.impl;
    if (x.owner != impl->device.Get() || x.kind != gpu::memory::host_visible || x.host_mapped)
        throw std::invalid_argument("invalid host publication");
    // Fence completion followed by Map establishes CPU access to the custom heap.
}

std::uint64_t device::submit_async() {
    impl->require_recording();
    if (impl->active->timestamp_count) {
        auto& ctx = *impl->active;
        if (ctx.next_timestamp != ctx.timestamp_count) throw std::logic_error("missing timestamp marks");
        ctx.commands->EndQuery(ctx.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        ctx.commands->ResolveQueryData(ctx.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                       0, ctx.timestamp_count, ctx.timestamp_readback.Get(), 0);
    }
    check(impl->active->commands->Close(), "Close command list");
    ID3D12CommandList* lists[]{impl->active->commands.Get()};
    impl->queue->ExecuteCommandLists(1, lists);
    check(impl->queue->Signal(impl->fence.Get(), ++impl->fence_value), "Signal");
    impl->active->submission = impl->fence_value;
    impl->recording = false;
    return impl->fence_value;
}

bool device::ready(std::uint64_t submission) const {
    if (!submission || submission > impl->fence_value)
        throw std::invalid_argument("invalid submission number");
    if (submission <= impl->completed) return true;
    const auto value = impl->fence->GetCompletedValue();
    if (value == UINT64_MAX) {
        check(impl->device->GetDeviceRemovedReason(), "Device status");
        throw std::runtime_error("invalid fence completion value");
    }
    impl->completed = value;
    return submission <= value;
}

void device::wait(std::uint64_t submission) {
    if (ready(submission)) return;
    check(impl->fence->SetEventOnCompletion(submission, nullptr), "Wait for fence");
    check(impl->device->GetDeviceRemovedReason(), "Device status");
    impl->completed = submission;
}

void device::submit() { wait(submit_async()); }
}
