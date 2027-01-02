#pragma once

#include "rt_c_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rt {

enum class WebSocketFrameDecodeResult {
    Incomplete,
    Complete,
    Invalid,
};

struct WebSocketFrame {
    bool fin = false;
    std::uint8_t opcode = 0;
    std::vector<std::uint8_t> payload;
};

std::string websocket_accept_key(const std::string& client_key);
WebSocketFrameDecodeResult decode_client_websocket_frame(
    const std::uint8_t* data, std::size_t size, WebSocketFrame& frame,
    std::size_t& consumed, std::string* error = nullptr);
std::vector<std::uint8_t> encode_server_websocket_frame(
    std::uint8_t opcode, const std::uint8_t* payload, std::size_t size);

struct EmbeddedWsServerConfig {
    int port = 2002;
    std::string web_dir = "web";
    std::string video_dir = "data/test_videos";
    std::string model = "models/polyp_best.onnx";
    std::string seg_model;
    std::string depth_model;
    std::string demuxer = "ffmpeg";
    std::string stream_codec = "h264";
    std::string audio_source = "auto";
    bool audio_mute = false;
    std::string clock_domain = "auto";
    bool burn_osd = false;
    bool osd_simd = true;
    bool async_media = true;
    int pip_zoom = -1;
    int rtcp_port = 0;
    int rtsp_port = 0;
    bool optics_enabled = false;
    float optics_strength = 0.7f;
    int igtl_port = 0;
    int rtsp_timeout_sec = 15;
    std::string shm_sink;
    std::string rtsp_auth;
    std::string srtp_key;
    std::string clip_dir;
    std::string enhance_vascular = "auto";
    bool specular_restore = true;
    bool safety_first = true;
    std::string gpu_preprocess = "auto";
    bool yuv_simd = true;
    std::string aux_video;
    std::string log_file;
    std::string rtp_dst;
    std::string sdp_out;
    bool live_loop = false;
    int io_timeout_ms = 2000;
    std::string record_mp4_path;
    std::string phi_mask = "auto";
    std::string mine_dir;
    std::string ep = "auto";
    int gpu_id = 0;
    bool io_binding = true;
    int threads = 0;
    bool ort_spin = false;
    bool kalman_track = true;
    int fec_group = 0;
    float forceps_span_mm = 7.0f;
    double camera_fx = 0;
    double camera_fy = 0;
    double camera_cx = 0;
    double camera_cy = 0;
    double camera_dist_k1 = 0;
    double camera_dist_k2 = 0;
    double working_dist_mm = 0;
    bool polyp_memory = true;
    int memory_lost_frames = 8;
    int watchdog_timeout_ms = 150;
    int watchdog_test_stall_frames = 0;
    double latency_target_ms = 120.0;
    std::string case_store = "data/cases_catalog.jsonl";
    bool gpu_async = true;
    int detect_interval = 1;
    bool fused_frontend = true;
    int privacy_mode = RT_PRIVACY_VIGNETTE;
    int hud_style = RT_HUD_PRECISION;
    bool hud_trail = true;
    bool hud_radar = true;
};

class EmbeddedWsServer {
public:
    explicit EmbeddedWsServer(EmbeddedWsServerConfig config = {});
    ~EmbeddedWsServer();

    EmbeddedWsServer(const EmbeddedWsServer&) = delete;
    EmbeddedWsServer& operator=(const EmbeddedWsServer&) = delete;

    bool start(std::string* error = nullptr);
    void wait();
    void stop() noexcept;
    bool running() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
