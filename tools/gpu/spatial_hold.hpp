#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace mathurgy::qualification {

struct spatial_handle {
    void operator()(void* handle) const noexcept { CloseHandle(handle); }
};
using spatial_owned_handle=std::unique_ptr<void,spatial_handle>;
inline constexpr DWORD spatial_hold_timeout=60000;

inline void wait_spatial_release(const char* token) {
    const std::string prefix=std::string("Local\\mathurgy-spatial-")+token;
    spatial_owned_handle ready(OpenEventA(EVENT_MODIFY_STATE,FALSE,(prefix+"-ready").c_str()));
    spatial_owned_handle release(OpenEventA(SYNCHRONIZE,FALSE,(prefix+"-release").c_str()));
    if (!ready || !release || !SetEvent(ready.get()))
        throw std::runtime_error("spatial hold readiness failed");
    if (WaitForSingleObject(release.get(),spatial_hold_timeout)!=WAIT_OBJECT_0)
        throw std::runtime_error("spatial hold release failed");
}

struct spatial_hold {
    const std::wstring token=std::to_wstring(GetCurrentProcessId());
    const std::wstring prefix=L"Local\\mathurgy-spatial-"+token;
    spatial_owned_handle ready{CreateEventW(nullptr,FALSE,FALSE,(prefix+L"-ready").c_str())};
    spatial_owned_handle release{CreateEventW(nullptr,FALSE,FALSE,(prefix+L"-release").c_str())};
    spatial_owned_handle child;

    spatial_hold() {
        if (!ready || !release) throw std::runtime_error("spatial hold event creation failed");
    }
    ~spatial_hold() {
        if (child) SetEvent(release.get());
    }
    void start(const std::filesystem::path& executable,const wchar_t* const* args) {
        const auto process=_wspawnv(_P_NOWAIT,executable.c_str(),args);
        if (process==-1) throw std::runtime_error("spatial hold process creation failed");
        child.reset(reinterpret_cast<HANDLE>(process));
        wait_ready();
    }
    void advance() {
        if (!SetEvent(release.get()))
            throw std::runtime_error("spatial hold advance failed");
        wait_ready();
    }
    void wait_ready() {
        const HANDLE handles[]{ready.get(),child.get()};
        if (WaitForMultipleObjects(2,handles,FALSE,spatial_hold_timeout)!=WAIT_OBJECT_0)
            throw std::runtime_error("spatial hold child readiness failed");
    }
    void finish() {
        if (!SetEvent(release.get()) ||
            WaitForSingleObject(child.get(),spatial_hold_timeout)!=WAIT_OBJECT_0)
            throw std::runtime_error("spatial hold child release failed");
        DWORD status{};
        if (!GetExitCodeProcess(child.get(),&status) || status!=0)
            throw std::runtime_error("spatial hold child failed");
        child.reset();
    }
};
}
