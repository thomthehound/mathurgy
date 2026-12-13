#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstring>
#include "gemm_cases.hpp"

using Microsoft::WRL::ComPtr;
using namespace mathurgy::qualification;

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

ComPtr<ID3D12Resource> buffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap,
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

void upload(ID3D12Resource* resource, std::span<const float> data) {
    const D3D12_RANGE empty{0, 0};
    void* mapped{};
    check(resource->Map(0, &empty, &mapped), "Map upload");
    std::memcpy(mapped, data.data(), data.size_bytes());
    resource->Unmap(0, nullptr);
}

class gpu {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
    ComPtr<ID3D12Fence> fence;
    UINT64 fence_value = 0;

public:
    gpu(IDXGIAdapter1* adapter, std::span<const char> shader) {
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
    }

    void execute(dimensions d, std::span<const float> a, std::span<const float> b, std::span<float> c) {
        const auto input_a = buffer(device.Get(), a.size_bytes(), D3D12_HEAP_TYPE_UPLOAD,
                                    D3D12_RESOURCE_STATE_GENERIC_READ);
        const auto input_b = buffer(device.Get(), b.size_bytes(), D3D12_HEAP_TYPE_UPLOAD,
                                    D3D12_RESOURCE_STATE_GENERIC_READ);
        const auto seed = buffer(device.Get(), c.size_bytes(), D3D12_HEAP_TYPE_UPLOAD,
                                 D3D12_RESOURCE_STATE_GENERIC_READ);
        const auto output = buffer(device.Get(), c.size_bytes(), D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_STATE_COPY_DEST,
                                   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        const auto readback = buffer(device.Get(), c.size_bytes(), D3D12_HEAP_TYPE_READBACK,
                                     D3D12_RESOURCE_STATE_COPY_DEST);
        upload(input_a.Get(), a);
        upload(input_b.Get(), b);
        upload(seed.Get(), c);

        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> commands;
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator)),
              "CreateCommandAllocator");
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(), pipeline.Get(),
                                        IID_PPV_ARGS(&commands)), "CreateCommandList");
        commands->CopyBufferRegion(output.Get(), 0, seed.Get(), 0, c.size_bytes());
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {output.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        commands->ResourceBarrier(1, &barrier);
        commands->SetComputeRootSignature(root.Get());
        commands->SetComputeRootShaderResourceView(0, input_a->GetGPUVirtualAddress());
        commands->SetComputeRootShaderResourceView(1, input_b->GetGPUVirtualAddress());
        commands->SetComputeRootUnorderedAccessView(2, output->GetGPUVirtualAddress());
        commands->SetComputeRoot32BitConstants(3, 4, &d, 0);
        commands->Dispatch((d.cols + 15) / 16, (d.rows + 15) / 16, 1);
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        commands->ResourceBarrier(1, &barrier);
        commands->CopyBufferRegion(readback.Get(), 0, output.Get(), 0, c.size_bytes());
        check(commands->Close(), "Close command list");
        ID3D12CommandList* lists[]{commands.Get()};
        queue->ExecuteCommandLists(1, lists);
        check(queue->Signal(fence.Get(), ++fence_value), "Signal");
        check(fence->SetEventOnCompletion(fence_value, nullptr), "Wait for fence");
        check(device->GetDeviceRemovedReason(), "Device status");

        const D3D12_RANGE read{0, c.size_bytes()}, empty{0, 0};
        void* mapped{};
        check(readback->Map(0, &read, &mapped), "Map readback");
        std::memcpy(c.data(), mapped, c.size_bytes());
        readback->Unmap(0, &empty);
    }
};
}

int main(int argc, char** argv) {
    try {
        const auto dxgi = factory();
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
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
            return 0;
        }
        if (argc != 3) throw std::invalid_argument("usage: mathurgy-qualify-d3d12 <gemm.dxil> <adapter-index> | --list");
        ComPtr<IDXGIAdapter1> adapter;
        check(dxgi->EnumAdapters1(adapter_index(argv[2]), &adapter), "EnumAdapters1");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc), "GetDesc1");
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("physical adapter required");
        std::cout << "D3D12 adapter " << argv[2] << ", vendor " << desc.VendorId
                  << ", device " << desc.DeviceId << '\n';
        const auto shader = read_shader(argv[1]);
        gpu device(adapter.Get(), shader);
        qualify_gemm([&](auto d, auto a, auto b, auto c) { device.execute(d, a, b, c); });
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
