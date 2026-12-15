#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include "../../tools/gpu/spatial_clock.hpp"

namespace {
using Microsoft::WRL::ComPtr;
using mathurgy::qualification::qpc_now;
using mathurgy::qualification::qpc_frequency;

HANDLE stop_event=nullptr;

BOOL WINAPI stop(DWORD type) {
    if (type==CTRL_C_EVENT || type==CTRL_BREAK_EVENT)
        return SetEvent(stop_event);
    return FALSE;
}

unsigned number(std::string_view arg) {
    unsigned value{};
    const auto [end,ec]=std::from_chars(arg.data(),arg.data()+arg.size(),value);
    if (ec!=std::errc{} || end!=arg.data()+arg.size())
        throw std::invalid_argument("expected unsigned integer");
    return value;
}

void check(long result,const char* operation) {
    if (result<0)
        throw std::runtime_error(std::string(operation)+": status "+
                                 std::to_string(static_cast<unsigned>(result)));
}

struct adapter_handle {
    D3DKMT_HANDLE value{};
    ~adapter_handle() {
        if (value) {
            D3DKMT_CLOSEADAPTER close{};
            close.hAdapter=value;
            D3DKMTCloseAdapter(&close);
        }
    }
};

template<class Data>
void query(D3DKMT_HANDLE adapter,KMTQUERYADAPTERINFOTYPE type,Data& data) {
    D3DKMT_QUERYADAPTERINFO info{};
    info.hAdapter=adapter;
    info.Type=type;
    info.pPrivateDriverData=&data;
    info.PrivateDriverDataSize=static_cast<UINT>(sizeof(data));
    check(D3DKMTQueryAdapterInfo(&info),"D3DKMTQueryAdapterInfo");
}
}

int main(int argc,char** argv) {
    try {
        if (argc!=5)
            throw std::invalid_argument("usage: mathurgy-gpu-telemetry <adapter-index> <node-ordinal> <idle-ms> <trace.csv>");
        const auto index=number(argv[1]),node=number(argv[2]),interval=number(argv[3]);
        if (node>0xffff || !interval || interval==INFINITE)
            throw std::invalid_argument("invalid node ordinal or idle interval");
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        check(factory->EnumAdapters1(index,&adapter),"EnumAdapters1");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc),"GetDesc1");
        if (desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)
            throw std::invalid_argument("physical adapter required");

        D3DKMT_OPENADAPTERFROMLUID open{};
        open.AdapterLuid=desc.AdapterLuid;
        check(D3DKMTOpenAdapterFromLuid(&open),"D3DKMTOpenAdapterFromLuid");
        adapter_handle native{open.hAdapter};
        D3DKMT_NODEMETADATA metadata{};
        metadata.NodeOrdinalAndAdapterIndex=node;
        query(native.value,KMTQAITYPE_NODEMETADATA,metadata);
        std::wcout << L"Adapter " << index << L": " << desc.Description
                   << L" (vendor " << desc.VendorId << L", device " << desc.DeviceId << L")\n"
                   << L"Node " << node << L", engine type " << static_cast<unsigned>(metadata.NodeData.EngineType)
                   << L" " << metadata.NodeData.FriendlyName << L"; idle interval " << interval
                   << L" ms. Ctrl+C to stop.\n" << std::flush;

        std::ofstream trace;
        trace.exceptions(std::ios::failbit|std::ios::badbit);
        trace.open(argv[4]);
        trace << "qpc_hz,node,engine_type,begin_qpc,end_qpc,frequency_hz,max_frequency_hz,voltage_mv,"
                 "adapter_begin_qpc,adapter_end_qpc,memory_frequency_hz,max_memory_frequency_hz,"
                 "memory_transfer_bytes,power_tenths_percent,temperature_tenths_c,power_state_override\n";
        const auto frequency=qpc_frequency();
        stop_event=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if (!stop_event || !SetConsoleCtrlHandler(stop,TRUE))
            throw std::runtime_error("console stop event initialization failed");
        for (;;) {
            D3DKMT_NODE_PERFDATA data{};
            data.NodeOrdinal=node;
            data.PhysicalAdapterIndex=0;
            const auto begin=qpc_now();
            query(native.value,KMTQAITYPE_NODEPERFDATA,data);
            const auto end=qpc_now();
            D3DKMT_ADAPTER_PERFDATA perf{};
            perf.PhysicalAdapterIndex=0;
            const auto adapter_begin=qpc_now();
            query(native.value,KMTQAITYPE_ADAPTERPERFDATA,perf);
            const auto adapter_end=qpc_now();
            trace << frequency << ',' << node << ',' << static_cast<unsigned>(metadata.NodeData.EngineType)
                  << ',' << begin << ',' << end << ',' << data.Frequency << ','
                  << data.MaxFrequency << ',' << data.Voltage << ','
                  << adapter_begin << ',' << adapter_end << ',' << perf.MemoryFrequency << ','
                  << perf.MaxMemoryFrequency << ',' << perf.MemoryBandwidth << ','
                  << perf.Power << ',' << perf.Temperature << ','
                  << static_cast<unsigned>(perf.PowerStateOverride) << '\n';
            const auto result=WaitForSingleObject(stop_event,interval);
            if (result==WAIT_OBJECT_0) break;
            if (result!=WAIT_TIMEOUT)
                throw std::runtime_error("console stop wait failed");
        }
        trace.close();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
