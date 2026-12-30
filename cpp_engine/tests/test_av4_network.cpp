#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "ffmpeg_media_io.hpp"

#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

void require_network(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct WinsockSession {
    WinsockSession() {
        WSADATA data{};
        require_network(WSAStartup(MAKEWORD(2, 2), &data) == 0, "network fixture WSAStartup failed");
    }
    ~WinsockSession() { WSACleanup(); }
};

struct Socket {
    SOCKET value = INVALID_SOCKET;
    explicit Socket(int type) : value(socket(AF_INET, type, 0)) {
        require_network(value != INVALID_SOCKET, "network fixture socket failed");
    }
    ~Socket() { if (value != INVALID_SOCKET) closesocket(value); }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;

    sockaddr_in bind_loopback() {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        require_network(bind(value, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0,
                        "network fixture bind failed");
        int size = sizeof(address);
        require_network(getsockname(value, reinterpret_cast<sockaddr*>(&address), &size) == 0,
                        "network fixture getsockname failed");
        return address;
    }
};

sockaddr_in free_udp_address() {
    Socket reservation(SOCK_DGRAM);
    return reservation.bind_loopback();
}

std::string udp_url(const sockaddr_in& address) {
    // Explicit numeric loopback avoids DNS, default multicast, and public routes.
    return "udp://127.0.0.1:" + std::to_string(ntohs(address.sin_port)) +
           "?fifo_size=128&overrun_nonfatal=1";
}

struct TransportFixture {
    std::filesystem::path path;
    std::vector<char> bytes;

    TransportFixture() {
        path = std::filesystem::temp_directory_path() /
            ("rt_av4_network_" + std::to_string(Clock::now().time_since_epoch().count()) + ".ts");
        try {
            cv::VideoWriter writer(path.string(), cv::CAP_FFMPEG,
                cv::VideoWriter::fourcc('M', 'P', 'G', '2'), 25.0, cv::Size(64, 48));
            require_network(writer.isOpened(), "network fixture MPEG-2 writer unavailable");
            for (int index = 0; index < 150; ++index) {
                cv::Mat frame(48, 64, CV_8UC3, cv::Scalar(index % 255, 80, 160));
                writer.write(frame);
            }
            writer.release();
            std::ifstream input(path, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
            require_network(bytes.size() >= 188 && bytes.size() % 188 == 0,
                            "network fixture is not a complete MPEG transport stream");
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
            throw;
        }
    }
    ~TransportFixture() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};

// Repeats a locally generated MPEG-TS source, then remains bound but silent.
// Sending only to a numeric loopback address makes this independent of LAN/RTSP.
struct UdpSource {
    Socket socket{SOCK_DGRAM};
    std::atomic<bool> silent{false};
    std::atomic<bool> send_failed{false};
    std::jthread sender;

    UdpSource(const sockaddr_in& destination, const std::vector<char>& bytes) {
        socket.bind_loopback();
        const DWORD timeout_ms = 100;
        require_network(setsockopt(socket.value, SOL_SOCKET, SO_SNDTIMEO,
                        reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms)) == 0,
                        "network fixture send timeout failed");
        sender = std::jthread([&, destination](std::stop_token stop) {
            std::size_t offset = 0;
            while (!stop.stop_requested()) {
                if (!silent.load()) {
                    const int count = static_cast<int>(std::min<std::size_t>(1316, bytes.size() - offset));
                    const int sent = sendto(socket.value, bytes.data() + offset, count, 0,
                        reinterpret_cast<const sockaddr*>(&destination), sizeof(destination));
                    if (sent == count) {
                        offset += static_cast<std::size_t>(count);
                        if (offset == bytes.size()) offset = 0;
                    } else {
                        const int error = WSAGetLastError();
                        // The receiver deliberately closes/rebinds between
                        // sessions; Windows can surface that ICMP refusal here.
                        if (error != WSAECONNRESET && error != WSAECONNREFUSED) {
                            send_failed = true;
                            return;
                        }
                    }
                }
                std::this_thread::sleep_for(2ms);
            }
        });
    }
};

void test_udp_open_timeout_and_limits() {
    const auto path = udp_url(free_udp_address());
    rt::FFmpegVideoReader reader;
    const auto start = Clock::now();
    bool timed_out = false;
    try {
        reader.open(path, false, 200);
    } catch (const rt::MediaInputError& error) {
        timed_out = error.kind() == rt::MediaInputErrorKind::Timeout;
    }
    require_network(timed_out, "silent local UDP open did not report Timeout");
    require_network(Clock::now() - start < 1500ms, "silent local UDP exceeded its operation deadline");
    reader.close();
    for (const int timeout : {0, -1, 60001}) {
        bool rejected = false;
        try { reader.open(path, false, timeout); }
        catch (const std::invalid_argument&) { rejected = true; }
        require_network(rejected, "reader accepted an unbounded I/O timeout");
    }
}

void test_rtsp_fast_failure() {
    // Bound but not listening; Windows may retry the refused connect until our
    // interrupt deadline. Neither path needs a server, DNS, or external request.
    Socket refused(SOCK_STREAM);
    const auto address = refused.bind_loopback();
    const auto path = "rtsp://127.0.0.1:" + std::to_string(ntohs(address.sin_port)) + "/missing";
    rt::FFmpegVideoReader reader;
    const auto start = Clock::now();
    bool bounded_failure = false;
    try { reader.open(path, false, 500); }
    catch (const rt::MediaInputError& error) {
        bounded_failure = error.kind() == rt::MediaInputErrorKind::Disconnected ||
                          error.kind() == rt::MediaInputErrorKind::Timeout;
    }
    require_network(bounded_failure, "unreachable local RTSP must report disconnection or timeout");
    require_network(Clock::now() - start < 1500ms, "refused local RTSP input did not fail promptly");
}

void test_cancel_open_and_close() {
    rt::FFmpegVideoReader reader;
    const auto path = udp_url(free_udp_address());
    auto opening = std::async(std::launch::async, [&] {
        try { reader.open(path, false, 5000); }
        catch (const rt::MediaInputError& error) { return error.kind(); }
        return rt::MediaInputErrorKind::Other;
    });
    const auto start = Clock::now();
    // Cancellation may precede publication if the async thread has not started;
    // keep issuing the idempotent nonblocking request until it observes a session.
    while (opening.wait_for(10ms) != std::future_status::ready && Clock::now() - start < 1000ms) {
        reader.request_interrupt();
    }
    reader.close();
    const auto outcome = opening.get();
    require_network(outcome == rt::MediaInputErrorKind::Cancelled,
                    "cancelled UDP open did not report Cancelled");
    require_network(Clock::now() - start < 1500ms, "close could not interrupt synchronous UDP open");
    rt::MediaFrame frame;
    require_network(!reader.read(frame), "cancelled session returned a queued frame");
}

void test_udp_demux_timeout_and_cancel(const TransportFixture& fixture) {
    const auto address = free_udp_address();
    UdpSource source(address, fixture.bytes);
    rt::FFmpegVideoReader reader;
    reader.open(udp_url(address), false, 700);
    rt::MediaFrame frame;
    require_network(reader.read(frame) && !frame.bgr.empty(), "local UDP video was not decoded");
    source.silent = true;
    const auto start = Clock::now();
    bool timed_out = false;
    try {
        while (Clock::now() - start < 2000ms && reader.read(frame)) {}
    } catch (const rt::MediaInputError& error) {
        timed_out = error.kind() == rt::MediaInputErrorKind::Timeout;
    }
    require_network(timed_out, "silent established UDP demux did not report Timeout");
    require_network(Clock::now() - start < 2500ms, "established UDP timeout did not bound read");
    reader.close();

    // Fresh open after terminal timeout must not inherit cancellation/deadline.
    source.silent = false;
    reader.open(udp_url(address), false, 5000);
    require_network(reader.read(frame), "reader could not reopen after UDP timeout");
    source.silent = true;
    auto consuming = std::async(std::launch::async, [&] {
        rt::MediaFrame next;
        while (reader.read(next)) {}
    });
    std::this_thread::sleep_for(40ms);
    const auto close_start = Clock::now();
    reader.close();
    consuming.get();
    require_network(Clock::now() - close_start < 1500ms,
                    "close did not unblock UDP producer and waiting consumer");
    require_network(!source.send_failed, "local UDP fixture send failed");

    // Exercise the other queue wait: do not consume from an active producer.
    source.silent = false;
    reader.open(udp_url(address), false, 5000);
    std::this_thread::sleep_for(80ms);
    const auto full_close_start = Clock::now();
    reader.close();
    require_network(Clock::now() - full_close_start < 1500ms,
                    "close deadlocked a backpressured video producer");
}

void test_local_eof_and_cancel(const TransportFixture& fixture) {
    rt::FFmpegVideoReader reader;
    reader.open(fixture.path.string(), false);
    rt::MediaFrame frame;
    bool received = false;
    while (reader.read(frame)) received = true;
    require_network(received, "local file compatibility lost all video frames");
    require_network(!reader.read(frame), "local EOF changed into a reconnect/error");
    reader.close();
    reader.open(fixture.path.string(), false);
    reader.request_interrupt();
    require_network(!reader.read(frame), "request_interrupt delivered stale local video");
    reader.close();
}
} // namespace

void run_av4_network_tests() {
    WinsockSession winsock;
    test_udp_open_timeout_and_limits();
    test_rtsp_fast_failure();
    test_cancel_open_and_close();
    TransportFixture fixture;
    test_udp_demux_timeout_and_cancel(fixture);
    test_local_eof_and_cancel(fixture);
}
