#pragma once

#include "runtime_diag.hpp"
#include <exception>
#include <memory>
#include <type_traits>

#if defined(_WIN32) && defined(_MSC_VER)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rt {
#if defined(_WIN32) && defined(_MSC_VER)
// C++ exceptions retain normal unwinding. Native faults terminate immediately;
// continuing after an access violation would expose corrupted engine state.
inline int native_fault_filter(unsigned long code, EXCEPTION_POINTERS* exception) noexcept {
    if (code == 0xe06d7363UL) return EXCEPTION_CONTINUE_SEARCH;
    capture_native_fault(exception);
    TerminateProcess(GetCurrentProcess(), code);
    return EXCEPTION_EXECUTE_HANDLER;
}
inline void native_fault_boundary(void (*entry)(void*), void* context) {
    __try { entry(context); }
    __except(native_fault_filter(GetExceptionCode(), GetExceptionInformation())) { std::terminate(); }
}
#endif

template<class F> void guard_native_faults(F&& entry) {
#if defined(_WIN32) && defined(_MSC_VER)
    native_fault_boundary([](void* context) {
        (*static_cast<std::remove_reference_t<F>*>(context))();
    }, std::addressof(entry));
#else
    entry();
#endif
}
} // namespace rt
