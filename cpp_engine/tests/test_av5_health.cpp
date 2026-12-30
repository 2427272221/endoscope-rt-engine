#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "embedded_ws_server.hpp"
#include "native_fault_guard.hpp"
#include "rt_c_api.h"
#include "runtime_health.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace {
void require_health(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void test_fault_boundary() {
    bool caught = false;
    try { rt::guard_native_faults([] { throw std::runtime_error("ordinary C++ error"); }); }
    catch (const std::runtime_error&) { caught = true; }
    require_health(caught, "C++ exceptions must retain normal unwinding");
    std::array<char, 32768> executable{};
    require_health(GetModuleFileNameA(nullptr, executable.data(), static_cast<DWORD>(executable.size())) > 0,
                   "test executable path unavailable");
    std::string command = "\"" + std::string(executable.data()) + "\" --av5-native-fault";
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    require_health(CreateProcessA(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                                 nullptr, nullptr, &startup, &process) != 0, "fault child creation failed");
    const auto waited = WaitForSingleObject(process.hProcess, 3000);
    if (waited != WAIT_OBJECT_0) TerminateProcess(process.hProcess, 1);
    DWORD exit_code = 0;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    require_health(waited == WAIT_OBJECT_0 && exit_code == EXCEPTION_ACCESS_VIOLATION,
                   "native access violation must terminate child, never resume corrupted state");
}

void test_native_health_http() {
    WSADATA data{};
    require_health(WSAStartup(MAKEWORD(2, 2), &data) == 0, "Winsock startup failed");
    SOCKET socket_handle = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    require_health(socket_handle != INVALID_SOCKET, "health socket creation failed");
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const auto cleanup = [&] { closesocket(socket_handle); WSACleanup(); };
    if (bind(socket_handle, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        cleanup();
        throw std::runtime_error("health port allocation failed");
    }
    int length = sizeof(address);
    getsockname(socket_handle, reinterpret_cast<sockaddr*>(&address), &length);
    closesocket(socket_handle);
    socket_handle = INVALID_SOCKET;
    rt::EmbeddedWsServerConfig config;
    config.port = ntohs(address.sin_port);
    rt::EmbeddedWsServer server(config);
    std::string error;
    if (!server.start(&error)) { cleanup(); throw std::runtime_error(error); }
    socket_handle = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    DWORD timeout = 2000;
    setsockopt(socket_handle, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
    setsockopt(socket_handle, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
    if (connect(socket_handle, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        cleanup(); server.stop(); throw std::runtime_error("health HTTP connect failed");
    }
    const std::string request = "GET /api/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    send(socket_handle, request.data(), static_cast<int>(request.size()), 0);
    std::string response;
    std::array<char, 4096> buffer{};
    int received;
    while ((received = recv(socket_handle, buffer.data(), static_cast<int>(buffer.size()), 0)) > 0)
        response.append(buffer.data(), received);
    cleanup();
    server.stop();
    require_health(response.starts_with("HTTP/1.1 200"), "native health HTTP did not return 200");
    require_health(response.find("\"state\":\"idle\"") != std::string::npos &&
                   response.find("\"schema_version\":15") != std::string::npos &&
                   response.find("Cache-Control: no-store") != std::string::npos,
                   "native idle health HTTP snapshot missing state/version/cache policy");
}
} // namespace

void run_av5_health_tests() {
    static_assert(sizeof(RtTelemetryP9) == 832 && sizeof(RtTelemetryP10) == 936 &&
                  sizeof(RtTelemetryP11) == 952 && sizeof(RtTelemetryP12) == 1080);
    static_assert(offsetof(RtTelemetryP12, working_set_mb) == sizeof(RtTelemetryP11));
    require_health(rt::process_working_set_mb() > 0, "Windows working set must be observed");
    RtTelemetryP12 snapshot{};
    snapshot.rtp_bytes_sent = 345;
    snapshot.p11.p10.p9.rtp_packets_sent = 3;
    snapshot.worker_queue_depth = 2;
    snapshot.worker_queue_high_water = 4;
    const auto error = rt::health_json(snapshot, "error");
    require_health(error.find("\"healthy\":false") != std::string::npos &&
                   error.find("\"packets_sent\":3,\"bytes_sent\":345") != std::string::npos &&
                   error.find("\"current\":2,\"high_water\":4") != std::string::npos,
                   "health must retain actual error/counter/queue observations");
    test_native_health_http();
    test_fault_boundary();
}
