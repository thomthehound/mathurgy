#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <mathurgy/d3d12/gemm.hpp>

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

ComPtr<ID3D12Resource> make_resource(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap,
                             D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES properties{};
    properties.Type = heap;
    properties.CreationNodeMask = properties.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ComPtr<ID3D12Resource> result;
    check(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state,
                                          nullptr, IID_PPV_ARGS(&result)), "CreateCommittedResource");
    return result;
}

void write_resource(ID3D12Resource* resource, std::span<const float> data) {
    const D3D12_RANGE empty{0, 0};
    void* mapped{};
    check(resource->Map(0, &empty, &mapped), "Map upload");
    std::memcpy(mapped, data.data(), data.size_bytes());
    resource->Unmap(0, nullptr);
}


}

struct buffer::implementation {
    ID3D12Device* owner;
    ComPtr<ID3D12Resource> resource;
    std::size_t bytes;
    gpu::memory kind;
    D3D12_RESOURCE_STATES state;
    UINT64 epoch = 0;

    void transition(ID3D12GraphicsCommandList* commands, UINT64 recording_epoch, D3D12_RESOURCE_STATES next) {
        // Buffer states decay to COMMON after ExecuteCommandLists completes.
        if (epoch != recording_epoch) {
            state = D3D12_RESOURCE_STATE_COMMON;
            epoch = recording_epoch;
        }
        if (state == next) return;
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {resource.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, next};
        commands->ResourceBarrier(1, &barrier);
        state = next;
    }
};

buffer::buffer(std::unique_ptr<implementation> value) : impl(std::move(value)) {}
buffer::~buffer() = default;
buffer::buffer(buffer&&) noexcept = default;
buffer& buffer::operator=(buffer&&) noexcept = default;

void buffer::write(std::span<const float> data) {
    if (impl->kind != gpu::memory::upload || data.size_bytes() != impl->bytes)
        throw std::invalid_argument("upload size or memory kind");
    write_resource(impl->resource.Get(), data);
}
void buffer::read(std::span<float> data) const {
    if (impl->kind != gpu::memory::readback || data.size_bytes() != impl->bytes)
        throw std::invalid_argument("readback size or memory kind");
    const D3D12_RANGE range{0, data.size_bytes()}, empty{0, 0};
    void* mapped{};
    check(impl->resource->Map(0, &range, &mapped), "Map readback");
    std::memcpy(data.data(), mapped, data.size_bytes());
    impl->resource->Unmap(0, &empty);
}

struct gemm_device::implementation {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> commands;
    UINT64 fence_value = 0;
    bool recording = false;

    implementation(IDXGIAdapter1* adapter, std::span<const char> shader) {
        check(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        check(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        D3D12_ROOT_PARAMETER parameters[4]{};
        for (unsigned i = 0; i < 2; ++i) {
            parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            parameters[i].Descriptor.ShaderRegister = i;
        }
        parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        parameters[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters[3].Constants.Num32BitValues = 4;
        D3D12_ROOT_SIGNATURE_DESC root_desc{};
        root_desc.NumParameters = 4;
        root_desc.pParameters = parameters;
        ComPtr<ID3DBlob> serialized, errors;
        check(D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                          &serialized, &errors), "D3D12SerializeRootSignature");
        check(device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(),
                                          IID_PPV_ARGS(&root)), "CreateRootSignature");
        D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc{};
        pipeline_desc.pRootSignature = root.Get();
        pipeline_desc.CS = {shader.data(), shader.size()};
        check(device->CreateComputePipelineState(&pipeline_desc, IID_PPV_ARGS(&pipeline)),
              "CreateComputePipelineState");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator)),
              "CreateCommandAllocator");
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(), pipeline.Get(),
                                        IID_PPV_ARGS(&commands)), "CreateCommandList");
        check(commands->Close(), "Close initial command list");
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

gemm_device::gemm_device(unsigned index, std::span<const char> shader) {
    const auto dxgi = factory();
    ComPtr<IDXGIAdapter1> adapter;
    check(dxgi->EnumAdapters1(index, &adapter), "EnumAdapters1");
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc), "GetDesc1");
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("physical adapter required");
    std::cout << "D3D12 adapter " << index << ", vendor " << desc.VendorId
              << ", device " << desc.DeviceId << '\n';
    impl = std::make_unique<implementation>(adapter.Get(), shader);
}
gemm_device::~gemm_device() = default;

buffer gemm_device::allocate(std::size_t bytes, gpu::memory kind) {
    if (!bytes || bytes % sizeof(float)) throw std::invalid_argument("invalid FP32 buffer size");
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
        impl->device.Get(), make_resource(impl->device.Get(), bytes, heap, state, flags), bytes, kind, state}));
}

void gemm_device::begin() {
    if (impl->recording) throw std::logic_error("recording already active");
    check(impl->allocator->Reset(), "Reset command allocator");
    check(impl->commands->Reset(impl->allocator.Get(), impl->pipeline.Get()), "Reset command list");
    impl->commands->SetComputeRootSignature(impl->root.Get());
    impl->recording = true;
}

void gemm_device::copy(buffer& source, buffer& destination) {
    impl->require_recording();
    auto& s = *source.impl;
    auto& d = *destination.impl;
    if (s.owner != impl->device.Get() || d.owner != s.owner || &s == &d ||
        s.bytes != d.bytes || s.kind == gpu::memory::readback || d.kind == gpu::memory::upload)
        throw std::invalid_argument("invalid copy");
    if (s.kind == gpu::memory::device) s.transition(impl->commands.Get(), impl->fence_value + 1, D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (d.kind == gpu::memory::device) d.transition(impl->commands.Get(), impl->fence_value + 1, D3D12_RESOURCE_STATE_COPY_DEST);
    impl->commands->CopyBufferRegion(d.resource.Get(), 0, s.resource.Get(), 0, s.bytes);
}

void gemm_device::dispatch(gpu::dimensions d, buffer& a, buffer& b, buffer& c) {
    impl->require_recording();
    auto& x = *a.impl;
    auto& y = *b.impl;
    auto& z = *c.impl;
    if (!gpu::valid_dispatch(d) || &x == &z || &y == &z ||
        x.owner != impl->device.Get() || y.owner != x.owner || z.owner != x.owner ||
        x.kind != gpu::memory::device || y.kind != x.kind || z.kind != x.kind ||
        x.bytes != gpu::matrix_bytes(d.rows, d.inner) || y.bytes != gpu::matrix_bytes(d.inner, d.cols) ||
        z.bytes != gpu::matrix_bytes(d.rows, d.cols))
        throw std::invalid_argument("invalid contraction buffers");
    auto* cmd = impl->commands.Get();
    x.transition(cmd, impl->fence_value + 1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    y.transition(cmd, impl->fence_value + 1, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (z.epoch == impl->fence_value + 1 && z.state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = z.resource.Get();
        cmd->ResourceBarrier(1, &barrier);
    }
    z.transition(cmd, impl->fence_value + 1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetComputeRootShaderResourceView(0, x.resource->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(1, y.resource->GetGPUVirtualAddress());
    cmd->SetComputeRootUnorderedAccessView(2, z.resource->GetGPUVirtualAddress());
    cmd->SetComputeRoot32BitConstants(3, 4, &d, 0);
    cmd->Dispatch((d.cols + 15) / 16, (d.rows + 15) / 16, 1);
}

void gemm_device::submit() {
    impl->require_recording();
    check(impl->commands->Close(), "Close command list");
    ID3D12CommandList* lists[]{impl->commands.Get()};
    impl->queue->ExecuteCommandLists(1, lists);
    check(impl->queue->Signal(impl->fence.Get(), ++impl->fence_value), "Signal");
    check(impl->fence->SetEventOnCompletion(impl->fence_value, nullptr), "Wait for fence");
    check(impl->device->GetDeviceRemovedReason(), "Device status");
    impl->recording = false;
}
}
