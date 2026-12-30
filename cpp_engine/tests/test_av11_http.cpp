#include "clip_sei_reader.hpp"
#include "embedded_ws_server.hpp"
#include "ffmpeg_media_io.hpp"
#include "h264_sei_codec.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
void require_av11_http(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
struct ClipFiles {
    std::filesystem::path root = std::filesystem::temp_directory_path() /
        ("rt_av11_http_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ClipFiles() { std::filesystem::create_directories(root / "clips"); }
    ~ClipFiles() { std::error_code ignored; std::filesystem::remove_all(root, ignored); }
};
std::string recorded_observation(int index) {
    return "{\"frame_index\":" + std::to_string(200 + index) + ",\"pts_us\":" +
        std::to_string(9000000 + index * 200000) +
        R"(,"telemetry":{"primary_track_id":7,"physical_diameter_mm":6.25,"nice_type":2,"contour":[[0.1,0.2],[0.3,0.2],[0.2,0.4]]},"tracks":[{"id":7,"observed":true,"box":[6,9,30,32]}]})";
}
void make_av11_clip(const std::filesystem::path& path, bool observations) {
    rt::H264StreamEncoder encoder;
    encoder.open(64, 48, 5);
    rt::FMP4EncodedMuxer muxer;
    for (int index = 0; index < 3; ++index) {
        cv::Mat image(48, 64, CV_8UC3, cv::Scalar(30 + index, 60, 90));
        auto packet = encoder.encode(image, 9000000LL + index * 200000LL);
        const auto sei = rt::H264SeiCodec::encode(observations ? recorded_observation(index) : "not JSON");
        packet.annexb.insert(packet.annexb.begin(), sei.begin(), sei.end());
        if (!index) muxer.open(path.string(), 64, 48, 5, packet, false);
        muxer.append_video(packet);
    }
    muxer.finish();
}
#ifdef _WIN32
struct Av11Socket {
    SOCKET value = INVALID_SOCKET;
    ~Av11Socket() { if (value != INVALID_SOCKET) closesocket(value); }
};
int av11_port() {
    Av11Socket socket{::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)};
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    require_av11_http(bind(socket.value, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "AV11 HTTP bind failed");
    int size = sizeof(address);
    require_av11_http(getsockname(socket.value, reinterpret_cast<sockaddr*>(&address), &size) == 0, "AV11 HTTP port failed");
    return ntohs(address.sin_port);
}
std::string av11_fetch(int port, const std::string& path) {
    Av11Socket socket{::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)};
    const DWORD timeout = 3000;
    setsockopt(socket.value, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<u_short>(port));
    require_av11_http(connect(socket.value, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "AV11 HTTP connect failed");
    std::string request = "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    std::string_view remaining(request);
    while (!remaining.empty()) {
        const int count = send(socket.value, remaining.data(), static_cast<int>(remaining.size()), 0);
        require_av11_http(count > 0, "AV11 HTTP send failed");
        remaining.remove_prefix(count);
    }
    std::string response;
    std::array<char, 4096> buffer{};
    for (;;) {
        const int count = recv(socket.value, buffer.data(), static_cast<int>(buffer.size()), 0);
        require_av11_http(count != SOCKET_ERROR, "AV11 HTTP response stalled");
        if (!count) break;
        response.append(buffer.data(), count);
    }
    return response;
}
#endif
}

void test_av11_http() {
    ClipFiles files;
    const auto clips = files.root / "clips";
    const auto source = clips / "recorded frame.mp4";
    make_av11_clip(source, true);
    const auto timeline = rt::read_clip_sei(source);
    require_av11_http(timeline.width == 64 && timeline.height == 48, "Clip metadata dimensions changed");
    require_av11_http(timeline.frames.size() == 3, "Clip SEI observations lost");
    for (int index = 0; index < 3; ++index) {
        require_av11_http(std::abs(timeline.frames[index].pts_sec - index * 0.2) < 0.00001,
            "Clip packet PTS must be rebased, not recorded source PTS");
        require_av11_http(timeline.frames[index].metadata_json == recorded_observation(index),
            "Recorded tracks, polygon, millimeters or NICE were modified");
    }
    const auto json = rt::clip_sei_timeline_json(timeline, "recorded frame.mp4");
    require_av11_http(json.find("\"pts_sec\":0,") != std::string::npos &&
        json.find("\"metadata\":" + recorded_observation(0)) != std::string::npos,
        "Timeline response must contain structured original observations");
    make_av11_clip(clips / "no observations.mp4", false);
    require_av11_http(rt::read_clip_sei(clips / "no observations.mp4").frames.empty(), "Malformed JSON must not become observations");
    std::ofstream(clips / "bad.mp4") << "not an MP4";
    bool rejected = false;
    try { rt::read_clip_sei(clips / "bad.mp4"); }
    catch (const std::invalid_argument&) { rejected = true; }
    require_av11_http(rejected, "Unreadable clip must not claim a successful timeline");
#ifdef _WIN32
    WSADATA winsock{};
    require_av11_http(WSAStartup(MAKEWORD(2, 2), &winsock) == 0, "AV11 Winsock startup failed");
    struct Cleanup { ~Cleanup() { WSACleanup(); } } cleanup;
    std::ofstream(files.root / "outside.mp4") << "outside";
    std::filesystem::create_directory(clips / "directory.mp4");
    std::error_code symlink_error;
    std::filesystem::create_symlink(files.root / "outside.mp4", clips / "linked.mp4", symlink_error);
    rt::EmbeddedWsServerConfig config;
    config.port = av11_port();
    config.clip_dir = clips.string();
    config.web_dir = files.root.string();
    rt::EmbeddedWsServer server(config);
    std::string error;
    require_av11_http(server.start(&error), "AV11 native HTTP server failed");
    const auto response = av11_fetch(config.port, "/api/clips/recorded%20frame.mp4/sei");
    require_av11_http(response.starts_with("HTTP/1.1 200 ") && response.find("Cache-Control: no-store\r\n") != std::string::npos &&
        response.substr(response.find("\r\n\r\n") + 4) == json, "Native SEI endpoint changed packet timeline");
    for (const auto* name : {"%2e%2e%2foutside.mp4", "%252e%252e%252foutside.mp4", "..%5coutside.mp4", "bad.mp4%00",
             "C%3aoutside.mp4", "directory.mp4", "recorded%20frame.mp4/other.mp4", "%00recorded.mp4"})
        require_av11_http(av11_fetch(config.port, std::string("/api/clips/") + name + "/sei").starts_with("HTTP/1.1 404 "),
            "Unsafe SEI request escaped the single clip filename safeguard");
    if (!symlink_error)
        require_av11_http(av11_fetch(config.port, "/api/clips/linked.mp4/sei").starts_with("HTTP/1.1 404 "), "Symlink SEI must be rejected");
    require_av11_http(av11_fetch(config.port, "/api/clips/bad.mp4/sei").starts_with("HTTP/1.1 422 "), "Bad MP4 needs explicit metadata failure");
    require_av11_http(av11_fetch(config.port, "/api/clips/no%20observations.mp4/sei").find("\"frames\":[]") != std::string::npos,
        "Clip without valid observations must return an empty timeline");
    for (const auto* name : {"master.m3u8", "high/stream.m3u8", "low/stream.m3u8", "high/init.mp4", "low/seg_0.m4s", "stream.m3u8"})
        require_av11_http(av11_fetch(config.port, std::string("/live/") + name).starts_with("HTTP/1.1 503 "), "Valid idle HLS variant must be unavailable, not invalid");
    for (const auto* name : {"high/../init.mp4", "mid/stream.m3u8", "high/low/init.mp4", "low/seg_bad.m4s", "high/%2e%2e/init.mp4"})
        require_av11_http(av11_fetch(config.port, std::string("/live/") + name).starts_with("HTTP/1.1 404 "), "Invalid HLS resource was forwarded");
    server.stop();
#endif
}
