#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>
#include <string>

using Microsoft::WRL::ComPtr;

namespace {
void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) throw std::runtime_error(std::string(operation)+" HRESULT "+std::to_string(static_cast<unsigned>(hr)));
}
ComPtr<ID3D12Resource> buffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap,
                              D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES properties{};
    properties.Type=heap;
    properties.CreationNodeMask=properties.VisibleNodeMask=1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width=bytes; desc.Height=1; desc.DepthOrArraySize=1; desc.MipLevels=1;
    desc.SampleDesc.Count=1; desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR; desc.Flags=flags;
    ComPtr<ID3D12Resource> result;
    check(device->CreateCommittedResource(&properties,D3D12_HEAP_FLAG_NONE,&desc,state,nullptr,
                                          IID_PPV_ARGS(&result)),"CreateCommittedResource");
    return result;
}
void transition(ID3D12GraphicsCommandList* commands, ID3D12Resource* resource,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition={resource,D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,before,after};
    commands->ResourceBarrier(1,&barrier);
}
}

int main(int argc, char** argv) {
    try {
        if (argc!=3) throw std::invalid_argument("usage: mathurgy-work-graph shader.dxil adapter-index");
        std::ifstream input(std::filesystem::path(argv[1]),std::ios::binary);
        if (!input) throw std::runtime_error("cannot open work-graph library");
        const std::vector<char> dxil((std::istreambuf_iterator<char>(input)),{});
        if (dxil.empty()) throw std::runtime_error("empty work-graph library");
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        check(factory->EnumAdapters1(static_cast<UINT>(std::stoul(argv[2])),&adapter),"EnumAdapters1");
        DXGI_ADAPTER_DESC1 adapter_desc{};
        check(adapter->GetDesc1(&adapter_desc),"GetDesc1");
        if (adapter_desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("physical adapter required");
        ComPtr<ID3D12Device> device;
        check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&device)),"D3D12CreateDevice");
        D3D12_FEATURE_DATA_D3D12_OPTIONS21 options{};
        check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS21,&options,sizeof(options)),"Work-graph capabilities");
        if (options.WorkGraphsTier < D3D12_WORK_GRAPHS_TIER_1_0)
            throw std::runtime_error("work graphs unsupported");
        ComPtr<ID3D12Device5> state_device;
        check(device.As(&state_device),"ID3D12Device5");

        D3D12_ROOT_PARAMETER parameter{};
        parameter.ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
        D3D12_ROOT_SIGNATURE_DESC root_desc{};
        root_desc.NumParameters=1; root_desc.pParameters=&parameter;
        ComPtr<ID3DBlob> serialized,errors;
        check(D3D12SerializeRootSignature(&root_desc,D3D_ROOT_SIGNATURE_VERSION_1,&serialized,&errors),"Serialize root signature");
        ComPtr<ID3D12RootSignature> root;
        check(device->CreateRootSignature(0,serialized->GetBufferPointer(),serialized->GetBufferSize(),
                                          IID_PPV_ARGS(&root)),"CreateRootSignature");
        D3D12_DXIL_LIBRARY_DESC library{};
        library.DXILLibrary={dxil.data(),dxil.size()};
        D3D12_GLOBAL_ROOT_SIGNATURE global{root.Get()};
        D3D12_WORK_GRAPH_DESC graph{};
        graph.ProgramName=L"NumericalRecurrence";
        graph.Flags=D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES;
        const D3D12_STATE_SUBOBJECT subobjects[]{
            {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,&library},
            {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,&global},
            {D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH,&graph}};
        const D3D12_STATE_OBJECT_DESC desc{D3D12_STATE_OBJECT_TYPE_EXECUTABLE,
                                           static_cast<UINT>(std::size(subobjects)),subobjects};
        ComPtr<ID3D12StateObject> state;
        check(state_device->CreateStateObject(&desc,IID_PPV_ARGS(&state)),"Create work graph");
        ComPtr<ID3D12StateObjectProperties1> programs;
        ComPtr<ID3D12WorkGraphProperties> properties;
        check(state.As(&programs),"ID3D12StateObjectProperties1");
        check(state.As(&properties),"ID3D12WorkGraphProperties");
        const auto graph_index=properties->GetWorkGraphIndex(graph.ProgramName);
        if (graph_index==UINT32_MAX) throw std::runtime_error("missing graph program");
        const auto entry=properties->GetEntrypointIndex(graph_index,{L"Start",0});
        if (entry==UINT32_MAX || properties->GetEntrypointRecordSizeInBytes(graph_index,entry)!=8)
            throw std::runtime_error("invalid graph entry contract");
        D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS memory{};
        properties->GetWorkGraphMemoryRequirements(graph_index,&memory);
        ComPtr<ID3D12Resource> backing;
        if (memory.MinSizeInBytes)
            backing=buffer(device.Get(),memory.MinSizeInBytes,D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        D3D12_SET_PROGRAM_DESC program{};
        program.Type=D3D12_PROGRAM_TYPE_WORK_GRAPH;
        program.WorkGraph.ProgramIdentifier=programs->GetProgramIdentifier(graph.ProgramName);
        program.WorkGraph.Flags=D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE;
        if (backing) program.WorkGraph.BackingMemory={backing->GetGPUVirtualAddress(),memory.MinSizeInBytes};

        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type=D3D12_COMMAND_LIST_TYPE_COMPUTE;
        ComPtr<ID3D12CommandQueue> queue;
        check(device->CreateCommandQueue(&queue_desc,IID_PPV_ARGS(&queue)),"CreateCommandQueue");
        ComPtr<ID3D12CommandAllocator> allocator;
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE,IID_PPV_ARGS(&allocator)),"CreateCommandAllocator");
        ComPtr<ID3D12GraphicsCommandList> base;
        check(device->CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_COMPUTE,allocator.Get(),nullptr,
                                         IID_PPV_ARGS(&base)),"CreateCommandList");
        ComPtr<ID3D12GraphicsCommandList10> commands;
        check(base.As(&commands),"ID3D12GraphicsCommandList10");
        check(commands->Close(),"Close initial command list");
        ComPtr<ID3D12Fence> fence;
        check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"CreateFence");
        UINT64 submission=0;
        std::cout<<"Adapter vendor "<<adapter_desc.VendorId<<", device "<<adapter_desc.DeviceId
                 <<", work-graph tier "<<options.WorkGraphsTier<<", backing bytes "<<memory.MinSizeInBytes
                 <<" (maximum "<<memory.MaxSizeInBytes<<")"<<'\n';
        struct fixture { std::uint32_t count,budget,max_value; };
        constexpr fixture cases[]{{1,0,31},{127,8,0},{129,8,7},{8193,2,63},
                                  {32768,8,255},{32768,1,127},{129,8,7}};
        constexpr std::uint32_t guard=0xdeadbeefu;
        for (const auto test:cases) {
            const auto n=test.count;
            std::vector<std::uint32_t> seed(n+11,guard);
            for (unsigned i=0;i<n;++i) seed[i]=(i*17u+test.max_value)%(test.max_value+1);
            auto expected=seed;
            unsigned completed=0, residual=0, shift=1;
            for (;completed<test.budget;) {
                residual=0;
                for (unsigned i=0;i<n;++i) { expected[i]>>=shift; residual+=expected[i]; }
                expected[n+2+completed]=residual;
                ++completed;
                if (!residual) break;
                shift=1+(residual&1u);
            }
            expected[n]=completed; expected[n+1]=residual;
            const auto bytes=seed.size()*sizeof(std::uint32_t);
            auto upload=buffer(device.Get(),bytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
            auto data=buffer(device.Get(),bytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            auto readback=buffer(device.Get(),bytes,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
            const D3D12_RANGE empty{0,0}, full{0,bytes};
            void* mapped=nullptr;
            check(upload->Map(0,&empty,&mapped),"Map upload");
            std::memcpy(mapped,seed.data(),bytes); upload->Unmap(0,&full);
            check(allocator->Reset(),"Reset allocator");
            check(commands->Reset(allocator.Get(),nullptr),"Reset command list");
            commands->CopyBufferRegion(data.Get(),0,upload.Get(),0,bytes);
            transition(commands.Get(),data.Get(),D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->SetProgram(&program);
            commands->SetComputeRootSignature(root.Get());
            commands->SetComputeRootUnorderedAccessView(0,data->GetGPUVirtualAddress());
            const std::array<std::uint32_t,2> record{n,test.budget};
            D3D12_DISPATCH_GRAPH_DESC dispatch{};
            dispatch.Mode=D3D12_DISPATCH_MODE_NODE_CPU_INPUT;
            dispatch.NodeCPUInput={entry,1,record.data(),sizeof(record)};
            commands->DispatchGraph(&dispatch);
            transition(commands.Get(),data.Get(),D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE);
            commands->CopyBufferRegion(readback.Get(),0,data.Get(),0,bytes);
            check(commands->Close(),"Close graph commands");
            ID3D12CommandList* lists[]{commands.Get()};
            queue->ExecuteCommandLists(1,lists);
            check(queue->Signal(fence.Get(),++submission),"Signal fence");
            check(fence->SetEventOnCompletion(submission,nullptr),"Wait graph fence");
            check(device->GetDeviceRemovedReason(),"Graph execution");
            check(readback->Map(0,&full,&mapped),"Map readback");
            std::vector<std::uint32_t> actual(seed.size());
            std::memcpy(actual.data(),mapped,bytes); readback->Unmap(0,&empty);
            if (actual!=expected) throw std::runtime_error("graph recurrence, round trace or guard mismatch");
            program.WorkGraph.Flags=D3D12_SET_WORK_GRAPH_FLAG_NONE;
            std::cout<<n<<" values, budget "<<test.budget<<", completed "<<completed
                     <<", residual "<<residual<<": passed\n";
        }
        std::cout<<"Native graph recurrence qualified\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
