#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <fstream>
#include "../../tools/gpu/spatial_clock.hpp"

namespace {
using Microsoft::WRL::ComPtr;
using clock_type=std::chrono::steady_clock;

HANDLE stop_event=nullptr;

BOOL WINAPI stop(DWORD type) {
    if (type==CTRL_C_EVENT || type==CTRL_BREAK_EVENT)
        return SetEvent(stop_event);
    return FALSE;
}

void check(HRESULT result,const char* operation) {
    if (FAILED(result))
        throw std::runtime_error(std::string(operation)+": HRESULT "+
                                 std::to_string(static_cast<unsigned>(result)));
}

unsigned number(std::string_view arg) {
    unsigned value{};
    const auto [end,ec]=std::from_chars(arg.data(),arg.data()+arg.size(),value);
    if (ec!=std::errc{} || end!=arg.data()+arg.size())
        throw std::invalid_argument("expected unsigned integer");
    return value;
}

struct timings {
    std::uint64_t count{};
    double total{}, minimum=std::numeric_limits<double>::infinity(), maximum{};
    void add(clock_type::duration elapsed) {
        const auto us=std::chrono::duration<double,std::micro>(elapsed).count();
        ++count;
        total+=us;
        minimum=std::min(minimum,us);
        maximum=std::max(maximum,us);
    }
    void print(const wchar_t* name) const {
        if (count)
            std::wcout << name << L": " << count << L" operations; min/mean/max "
                       << minimum << L'/' << total/count << L'/' << maximum << L" us\n";
    }
};
}

int main(int argc,char** argv) {
    try {
        const bool asymmetric=argc>=2 && std::string_view(argv[1])=="--asymmetric";
        const bool list=argc==2 && std::string_view(argv[1])=="--list";
        const int required=asymmetric?5:3;
        if (!list && argc!=required && argc!=required+1)
            throw std::invalid_argument("usage: mathurgy-queue-pulse <adapter-index> <idle-ms> [trace.csv] | --asymmetric <adapter-index> <held-ms> <released-ms> [trace.csv] | --list");
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"CreateDXGIFactory1");
        if (list) {
            for (unsigned i=0;;++i) {
                ComPtr<IDXGIAdapter1> adapter;
                const auto result=factory->EnumAdapters1(i,&adapter);
                if (result==DXGI_ERROR_NOT_FOUND) break;
                check(result,"EnumAdapters1");
                DXGI_ADAPTER_DESC1 desc{};
                check(adapter->GetDesc1(&desc),"GetDesc1");
                if (!(desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE))
                    std::wcout << i << L": " << desc.Description << L'\n';
            }
            return 0;
        }
        const auto index=number(argv[asymmetric?2:1]);
        const auto held=number(argv[asymmetric?3:2]);
        const auto released=asymmetric?number(argv[4]):held;
        if (!held || held==INFINITE || !released || released==INFINITE)
            throw std::invalid_argument("idle intervals must be positive and finite");
        ComPtr<IDXGIAdapter1> adapter;
        check(factory->EnumAdapters1(index,&adapter),"EnumAdapters1");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc),"GetDesc1");
        if (desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)
            throw std::invalid_argument("physical adapter required");
        ComPtr<ID3D12Device> device;
        check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&device)),"D3D12CreateDevice");

        stop_event=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if (!stop_event || !SetConsoleCtrlHandler(stop,TRUE))
            throw std::runtime_error("console stop event initialization failed");
        std::wcout << L"Adapter " << index << L": " << desc.Description
                   << L" (vendor " << desc.VendorId << L", device " << desc.DeviceId << L")\n"
                   << L"Compute queue transitions; held " << held << L" ms, released "
                   << released << L" ms. No submissions. Ctrl+C to stop.\n" << std::flush;

        using mathurgy::qualification::qpc_now;
        using mathurgy::qualification::qpc_frequency;
        std::ofstream trace;
        const bool tracing=argc==required+1;
        const auto frequency=tracing?qpc_frequency():0;
        if (tracing) {
            trace.exceptions(std::ios::failbit|std::ios::badbit);
            trace.open(argv[required]);
            trace << "qpc_hz,operation,begin_qpc,end_qpc\n";
        }
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type=D3D12_COMMAND_LIST_TYPE_COMPUTE;
        ComPtr<ID3D12CommandQueue> queue;
        timings creation,release;
        const auto started=clock_type::now();
        for (;;) {
            const bool creating=!queue;
            const auto tick_begin=frequency?qpc_now():0;
            const auto begin=clock_type::now();
            if (creating)
                check(device->CreateCommandQueue(&queue_desc,IID_PPV_ARGS(&queue)),"CreateCommandQueue");
            else
                queue.Reset();
            const auto end=clock_type::now();
            const auto tick_end=frequency?qpc_now():0;
            (creating?creation:release).add(end-begin);
            if (frequency)
                trace << frequency << ',' << (creating?"create":"release") << ','
                      << tick_begin << ',' << tick_end << '\n';
            const auto result=WaitForSingleObject(stop_event,creating?held:released);
            if (result==WAIT_OBJECT_0) break;
            if (result!=WAIT_TIMEOUT)
                throw std::runtime_error("console stop wait failed");
        }
        const auto elapsed=std::chrono::duration<double>(clock_type::now()-started).count();
        if (queue) {
            const auto tick_begin=frequency?qpc_now():0;
            queue.Reset();
            if (frequency)
                trace << frequency << ",cleanup-release," << tick_begin << ',' << qpc_now() << '\n';
        }
        if (frequency) trace.close();
        creation.print(L"Create");
        release.print(L"Release");
        std::wcout << L"Elapsed " << elapsed << L" s\n" << std::flush;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
