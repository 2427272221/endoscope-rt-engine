#include "embedded_ws_server.hpp"
#include "ffmpeg_media_io.hpp"
#include "h264_sei_codec.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
void require_http(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
struct HttpSocket {
    SOCKET value = INVALID_SOCKET;
    ~HttpSocket() { if (value != INVALID_SOCKET) closesocket(value); }
};
struct HttpFiles {
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("rt_av10_http_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    HttpFiles() { std::filesystem::create_directories(directory / "clips"); }
    ~HttpFiles() { std::error_code ignored; std::filesystem::remove_all(directory, ignored); }
};
struct HttpReply {
    int status = 0;
    std::map<std::string, std::string> headers;
    std::string body;
};
int unused_http_port() {
    HttpSocket socket{::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)};
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    require_http(bind(socket.value, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "HTTP test bind failed");
    int length = sizeof(address);
    require_http(getsockname(socket.value, reinterpret_cast<sockaddr*>(&address), &length) == 0, "HTTP test port query failed");
    return ntohs(address.sin_port);
}
void connect_http(HttpSocket& socket, int port) {
    socket.value = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    const DWORD timeout = 3000;
    setsockopt(socket.value, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<u_short>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    require_http(connect(socket.value, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "HTTP test connection failed");
}
void send_request(SOCKET socket, std::string_view request) {
    while (!request.empty()) {
        const int count = send(socket, request.data(), static_cast<int>(request.size()), 0);
        require_http(count > 0, "HTTP test request send failed");
        request.remove_prefix(count);
    }
}
HttpReply fetch_http(int port, const std::string& path, const std::string& range = {}, bool head = false,
                     const std::string& body = {}) {
    HttpSocket socket;
    connect_http(socket, port);
    send_request(socket.value, std::string(!body.empty() ? "POST " : head ? "HEAD " : "GET ") + path + " HTTP/1.1\r\nHost: localhost\r\n" +
        (range.empty() ? "" : "Range: " + range + "\r\n") +
        (body.empty() ? "" : "Content-Length: " + std::to_string(body.size()) + "\r\n") + "Connection: close\r\n\r\n" + body);
    std::string response;
    std::array<char, 4096> buffer{};
    for (;;) {
        const int count = recv(socket.value, buffer.data(), static_cast<int>(buffer.size()), 0);
        require_http(count != SOCKET_ERROR, "HTTP response stalled");
        if (!count) break;
        response.append(buffer.data(), count);
        require_http(response.size() < 1024 * 1024, "HTTP fixture returned an unexpectedly large body");
    }
    const auto end = response.find("\r\n\r\n");
    require_http(end != std::string::npos, "HTTP response headers missing");
    HttpReply reply;
    reply.status = std::stoi(response.substr(9, 3));
    std::size_t at = response.find("\r\n") + 2;
    while (at < end) {
        const auto next = response.find("\r\n", at);
        const auto colon = response.find(':', at);
        require_http(colon < next, "HTTP response header malformed");
        reply.headers.emplace(response.substr(at, colon - at), response.substr(colon + 2, next - colon - 2));
        at = next + 2;
    }
    reply.body = response.substr(end + 4);
    return reply;
}
void make_http_clip(const std::filesystem::path& path) {
    rt::H264StreamEncoder encoder;
    encoder.open(64, 48, 5);
    rt::FMP4EncodedMuxer muxer;
    for (int index = 0; index < 3; ++index) {
        cv::Mat image(48, 64, CV_8UC3, cv::Scalar(40 + index, 80, 120));
        auto packet = encoder.encode(image, index * 200000LL);
        const auto sei = rt::H264SeiCodec::encode(
            R"({"telemetry":{"physical_diameter_mm":6,"physical_area_mm2":28},"tracks":[{"id":7,"observed":true}]})");
        packet.annexb.insert(packet.annexb.begin(), sei.begin(), sei.end());
        if (index == 0) muxer.open(path.string(), 64, 48, 5, packet, false);
        muxer.append_video(packet);
    }
    muxer.finish();
}
}

void test_av10_http() {
    WSADATA winsock{};
    require_http(WSAStartup(MAKEWORD(2, 2), &winsock) == 0, "HTTP fixture Winsock startup failed");
    struct Cleanup { ~Cleanup() { WSACleanup(); } } cleanup;
    HttpFiles files;
    const auto clips = files.directory / "clips";
    make_http_clip(clips / "event fixture.mp4");
    std::ofstream(clips / "private.txt", std::ios::binary) << "never expose this";
    std::ofstream(files.directory / "outside.mp4", std::ios::binary) << "outside clip root";
    std::filesystem::create_directory(clips / "directory.mp4");
    {
        std::ofstream file(clips / "large.mp4", std::ios::binary);
        file << "0123456789";
    }
    std::filesystem::resize_file(clips / "large.mp4", 64 * 1024 * 1024);
    std::error_code symlink_error;
    std::filesystem::create_symlink(files.directory / "outside.mp4", clips / "linked.mp4", symlink_error);
    rt::EmbeddedWsServerConfig config;
    config.port = unused_http_port();
    config.clip_dir = clips.string();
    config.web_dir = files.directory.string();
    rt::EmbeddedWsServer server(config);
    std::string error;
    require_http(server.start(&error), "HTTP fixture server failed to start");
    const auto list = fetch_http(config.port, "/api/clips");
    require_http(list.status == 200 && list.headers.at("Cache-Control") == "no-store", "clip catalog unavailable or cacheable");
    require_http(list.body.find("event fixture.mp4") != std::string::npos &&
        list.body.find("/api/clips/event%20fixture.mp4") != std::string::npos &&
        list.body.find("\"sei_frames\":3") != std::string::npos &&
        list.body.find("\"lesion_frames\":3") != std::string::npos &&
        list.body.find("\"track_ids\":[7]") != std::string::npos &&
        list.body.find("\"max_diameter_mm\":6") != std::string::npos,
        "clip catalog did not report the real project SEI observations");
    require_http(list.body.find("private.txt") == std::string::npos && list.body.find("linked.mp4") == std::string::npos &&
        list.body.find("directory.mp4") == std::string::npos && list.body.find(files.directory.string()) == std::string::npos,
        "clip catalog exposed an unsafe file or a local path");
    std::ifstream input(clips / "event fixture.mp4", std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    auto reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4");
    require_http(reply.status == 200 && reply.body == bytes && reply.headers.at("Content-Type") == "video/mp4", "clip download bytes changed");
    reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4", "bytes=3-11");
    require_http(reply.status == 206 && reply.body == bytes.substr(3, 9) && reply.headers.at("Content-Length") == "9" &&
        reply.headers.at("Content-Range") == "bytes 3-11/" + std::to_string(bytes.size()) &&
        reply.headers.at("Accept-Ranges") == "bytes", "closed Range response incorrect");
    reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4", "bytes=-7");
    require_http(reply.status == 206 && reply.body == bytes.substr(bytes.size() - 7), "suffix Range response incorrect");
    reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4", "bytes=7-");
    require_http(reply.status == 206 && reply.body == bytes.substr(7), "open Range response incorrect");
    reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4", "bytes=999999999-");
    require_http(reply.status == 416 && reply.headers.at("Content-Range") == "bytes */" + std::to_string(bytes.size()), "unsatisfiable Range lacks size");
    for (const auto* range : {"bytes=oops", "bytes=9-2", "bytes=--1", "bytes=-", "bytes=0-x", "bytes=-0"}) {
        reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4", range);
        require_http(reply.status == 416 && reply.body.empty() &&
            reply.headers.at("Content-Range") == "bytes */" + std::to_string(bytes.size()), "invalid single Range sent clip data");
    }
    for (const auto* range : {"bytes=0-1,3-4", "items=3-4"}) {
        reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4", range);
        require_http(reply.status == 200 && reply.body == bytes, "unsupported Range must be ignored, not fabricated multipart");
    }
    reply = fetch_http(config.port, "/api/clips/event%20fixture.mp4", "bytes=1-2", true);
    require_http(reply.status == 200 && reply.body.empty() && reply.headers.at("Content-Length") == std::to_string(bytes.size()), "HEAD must return GET size and no body, ignoring Range");
    reply = fetch_http(config.port, "/api/clips/large.mp4", "bytes=1-3");
    require_http(reply.status == 206 && reply.body == "123", "tiny Range over large clip is incorrect");
    for (const auto* path : {"/api/clips/../outside.mp4", "/api/clips/%2e%2e%2foutside.mp4", "/api/clips/%252e%252e%252foutside.mp4",
             "/api/clips/%5coutside.mp4", "/api/clips/C%3aoutside.mp4", "/api/clips/private.txt", "/api/clips/directory.mp4"})
        require_http(fetch_http(config.port, path).status == 404, "unsafe clip request escaped the configured directory");
    if (!symlink_error) require_http(fetch_http(config.port, "/api/clips/linked.mp4").status == 404, "symlink clip must be rejected");
    for (const auto* path : {"/live/stream.m3u8", "/live/init.mp4", "/live/seg_0.m4s"}) {
        reply = fetch_http(config.port, path);
        require_http(reply.status == 503 && reply.headers.at("Cache-Control") == "no-store", "idle HLS must explicitly report unavailable");
    }
    require_http(fetch_http(config.port, "/live/seg_bad.m4s").status == 404, "invalid HLS name must not be forwarded");
    // Leave a download unread: an unrelated health request must still complete.
    HttpSocket slow;
    connect_http(slow, config.port);
    const int receive_size = 1024;
    setsockopt(slow.value, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&receive_size), sizeof(receive_size));
    send_request(slow.value, "GET /api/clips/large.mp4 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    reply = fetch_http(config.port, "/api/health");
    require_http(reply.status == 200, "slow clip download blocked the server event loop");
    require_http(reply.body.find(R"("unique_lesion_count":0)") != std::string::npos &&
                 reply.body.find(R"("reid_recall_count":0)") != std::string::npos &&
                 reply.body.find(R"("bbps_score":null)") != std::string::npos &&
                 reply.body.find(R"("ghost_anchors":[])") != std::string::npos, "idle P32 events");
    require_http(reply.body.find(R"("schema_version":41)") != std::string::npos &&
                 reply.body.find(R"("clinical_interlock_active":false)") != std::string::npos &&
                 reply.body.find(R"("audit_chain_length":0)") != std::string::npos &&
                 reply.body.find(R"("lesion_diameter_mm":0)") != std::string::npos &&
                 reply.body.find(R"("lesion_area_mm2":0)") != std::string::npos &&
                 reply.body.find(R"("lesion_irregularity_index":0)") != std::string::npos &&
                 reply.body.find(R"("watchdog_state":0)") != std::string::npos &&
                 reply.body.find(R"("bypass_active":false)") != std::string::npos &&
                 reply.body.find(R"("hotpath_alloc_count":0)") != std::string::npos &&
                 reply.body.find(R"("sweep_depth_mm":0)") != std::string::npos &&
                 reply.body.find(R"("sweep_arc_length_px":0)") != std::string::npos &&
                 reply.body.find(R"("uncovered_quadrant_mask":15)") != std::string::npos &&
                 reply.body.find(R"("sweep_dx_px":0)") != std::string::npos &&
                 reply.body.find(R"("sweep_dy_px":0)") != std::string::npos &&
                 reply.body.find(R"("kalman_cov_rx":0)") != std::string::npos &&
                 reply.body.find(R"("kalman_cov_ry":0)") != std::string::npos &&
                 reply.body.find(R"("kalman_cov_angle_rad":0)") != std::string::npos &&
                 reply.body.find(R"("last_frame_infer_ms":0)") != std::string::npos &&
                 reply.body.find(R"("last_frame_track_ms":0)") != std::string::npos &&
                 reply.body.find(R"("frame_infer_skipped":false)") != std::string::npos &&
                 reply.body.find(R"("hud_trail_active":1)") != std::string::npos &&
                 reply.body.find(R"("hud_radar_active":1)") != std::string::npos &&
                 reply.body.find(R"("active_track_trail_len":0)") != std::string::npos &&
                 reply.body.find(R"("privacy_mask_mode":0)") != std::string::npos &&
                 reply.body.find(R"("hud_style_mode":0)") != std::string::npos &&
                 reply.body.find(R"("privacy_masked_ratio":0)") != std::string::npos &&
                 reply.body.find(R"("fused_frontend_active":true)") != std::string::npos &&
                 reply.body.find(R"("gray_plane_reused_frames":0)") != std::string::npos &&
                 reply.body.find(R"("blur_suppressed_frames":0)") != std::string::npos &&
                 reply.body.find(R"("glare_ratio":0)") != std::string::npos &&
                 reply.body.find(R"("artifact_suppressed_frames":0)") != std::string::npos &&
                 reply.body.find(R"("fec_recovered_packets":0)") != std::string::npos &&
                 reply.body.find(R"("current_target_bitrate_kbps":0)") != std::string::npos &&
                 reply.body.find(R"("detect_interval":1)") != std::string::npos &&
                 reply.body.find(R"("ort_spinning_enabled":false)") != std::string::npos &&
                 reply.body.find(R"("queue_wait_p95_ms":0)") != std::string::npos &&
                 reply.body.find(R"("frames_processed":0)") != std::string::npos,
                 "idle embedded health lacks P30 defaults");
    for (const auto* route : {"/api/export/dicom-sr-dcm", "/api/export/fhir", "/api/export/bundle", "/api/audit/verify"})
        require_http(fetch_http(config.port, route).status == 409, "idle clinical endpoint requires a session");
    const auto chrome = fetch_http(config.port, "/api/trace/chrome");
    require_http(chrome.status == 200 && chrome.body == R"({"traceEvents":[]})",
                 "idle Chrome trace must be an empty trace document");
    require_http(fetch_http(config.port, "/api/config", {}, false,
                 R"({"privacy_mode":"frosted","hud_style":"classic"})").status == 409,
                 "valid visual patch must reach the inactive session check");
    for (const auto* body : {R"({"privacy_mode":"auto"})", R"({"hud_style":""})", R"({"hud_style":0})",
                             R"({"privacy_mode":"off","privacy_mode":"solid"})", R"({"privacy_mode":null})"})
        require_http(fetch_http(config.port, "/api/config", {}, false, body).status == 422,
                     "invalid visual configuration must be rejected before session state");
    for (const auto* body : {R"({"detect_interval":"auto"})", R"({"detect_interval":2})",
                             R"({"detect_interval":"3","enhance_vascular":"on","burn_osd":false})"})
        require_http(fetch_http(config.port, "/api/config", {}, false, body).status == 409,
                     "valid idle detector configuration must report inactive engine");
    for (const auto* body : {R"({"detect_interval":0})", R"({"detect_interval":true})", R"({"detect_interval":1.0})",
                             R"({"detect_interval":"4"})", R"({"detect_interval":1,"detect_interval":2})"})
        require_http(fetch_http(config.port, "/api/config", {}, false, body).status == 422,
                     "invalid detector interval must be rejected before checking session state");
    require_http(fetch_http(config.port, "/api/config", {}, false, R"({"burn_osd":true})").status == 409,
                 "valid idle configuration must report inactive engine");
    require_http(fetch_http(config.port, "/api/config", {}, false, R"({"conf_threshold":-1})").status == 422,
                 "invalid configuration must be rejected before checking session state");
    server.stop();
    server.stop();
    require_http(server.start(&error) && fetch_http(config.port, "/api/health").status == 200, "HTTP restart failed");
    server.stop();
}
#else
void test_av10_http() {}
#endif
