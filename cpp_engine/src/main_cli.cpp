#include "pipeline_engine.hpp"
#include "mucosal_enhancer.hpp"
#include "phi_masker.hpp"
#include "runtime_config.hpp"
#include "embedded_ws_server.hpp"
#include "av_sync_controller.hpp"
#include "native_fault_guard.hpp"
#include "srtp_cipher.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <cstdlib>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int to_int(const std::string& value, const char* flag) {
    try {
        std::size_t consumed = 0;
        const int parsed = std::stoi(value, &consumed);
        if (consumed != value.size()) {
            throw std::invalid_argument("trailing characters");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid value for ") + flag + ": " + value);
    }
}

double to_double(const std::string& value, const char* flag) {
    try {
        std::size_t consumed = 0;
        const double parsed = std::stod(value, &consumed);
        if (consumed != value.size() || !std::isfinite(parsed)) {
            throw std::invalid_argument("invalid number");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid value for ") + flag + ": " + value);
    }
}

rt::PipelineConfig parse_args(int argc, char** argv) {
    rt::PipelineConfig config;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::cout
                << "Usage: rt_engine_cli [--model path] [--video path] [--mode ring|fifo]\n"
                << "  [--capacity N] [--warmup N] [--threads N] [--ort-spin 0|1] [--ep auto|cpu|openvino|dml]\n"
                << "  [--list-eps] [--gpu-id N (DirectML)] [--depth-model path]\n"
                << "  [--pin-cores] [--no-io-binding] [--metrics path] [--trace path] [--no-flow]\n"
                << "  [--no-stage2] [--seg-model path] [--no-governor] [--latency-target-ms N]\n"
                << "  [--forceps-span-mm 7.0] [--forceps-replay frame_index_span_px.csv]\n"
                << "  [--camera-fx N] [--camera-fy N] [--camera-cx N] [--camera-cy N]\n"
                << "  [--camera-dist-k1 N] [--camera-dist-k2 N] [--working-dist-mm N]\n"
                << "  [--polyp-memory on|off] [--memory-lost-frames 8]\n"
                << "  [--watchdog-timeout-ms 150] [--watchdog-test-stall-frames N]\n"
        << "  [--chrome-trace path] [--no-frame-arena]\n"
        << "  [--inject-infer-ms N]  Add delay to inference calls 4 through 8.\n"
                << "  [--record path.rtrec] [--replay path.rtrec] [--replay-speed 0.25|1.0]\n"
                << "  [--demuxer ffmpeg|opencv] [--record-mp4 out.mp4] [--stream-codec h264|mjpeg]\n"
                << "  [--audio-source auto|wasapi|synthetic|off] [--audio-mute]\n"
                << "  [--clock-domain auto|file|live] [--live] [--live-loop] [--io-timeout-ms 2000]\n"
                << "  [--burn-osd [on|off]] [--pip-zoom [on|off]] [--osd-simd on|off]\n"
                << "  [--async-media on|off] [--rtp-dst host:port] [--sdp-out path.sdp] [--rtcp-port N]\n"
                << "  [--optics on|off] [--optics-strength 0..1] [--igtl-port N|auto] [--rtsp-port N] [--yuv-simd on|off] [--aux-video path|url] [--log-file path]\n"
                << "  [--rtsp-auth user:pass] [--clip-dir path]\n"
                << "  [--srtp-key hex_or_base64_master_key_and_salt]\n"
                << "  [--rtsp-timeout-sec 15] [--shm-sink mapping_name]\n"
                << "  [--enhance-vascular auto|on|off] [--specular-restore on|off] [--safety-first on|off]\n"
                << "  [--gpu-preprocess auto|d3d11|cpu] [--gpu-async on|off] [--case-store path]\n"
                << "  [--detect-interval auto|1|2|3] [--flow-scale 0.5|1] [--flow-reuse on|off] [--hsv-stride 1|2]\n"
                << "  [--kalman-track 0|1] [--fec-group 0|2..32] [--fused-frontend 0|1]\n"
                << "  [--phi-mask auto|corners|off] [--mine-dir path]\n"
                << "  [--privacy-mode vignette|frosted|solid|off] [--hud-style precision|classic]\n"
                << "  [--hud-trail on|off] [--hud-radar on|off] (both default on)\n"
                << "  [--serve --port 2002 --web-dir web]\n";
            std::exit(0);
        }
        if (flag == "--list-eps") {
            std::cout << "ORT " << Ort::GetVersionString() << ':';
            for (const auto& ep : Ort::GetAvailableProviders()) std::cout << ' ' << ep;
            std::cout << '\n';
            std::exit(0);
        }
        if (flag == "--pin-cores") {
            config.pin_cores = true;
            continue;
        }
        if (flag == "--live") {
            config.clock_domain = "live";
            continue;
        }
        if (flag == "--live-loop") {
            config.live_loop = true;
            continue;
        }
        if (flag == "--burn-osd") {
            config.burn_osd = true;
            if (i + 1 < argc && std::string(argv[i + 1]).starts_with("--") == false) {
                const std::string value = argv[++i];
                if (value != "on" && value != "off")
                    throw std::invalid_argument("--burn-osd must be on or off");
                config.burn_osd = value == "on";
            }
            continue;
        }
        if (flag == "--pip-zoom") {
            config.pip_zoom = 1;
            if (i + 1 < argc && !std::string(argv[i + 1]).starts_with("--")) {
                const std::string value = argv[++i];
                if (value != "on" && value != "off")
                    throw std::invalid_argument("--pip-zoom must be on or off");
                config.pip_zoom = value == "on";
            }
            continue;
        }
        if (flag == "--audio-mute") {
            config.audio_mute = true;
            continue;
        }
        if (flag == "--serve") {
            config.serve = true;
            continue;
        }
        if (flag == "--no-governor") {
            config.governor = false;
            continue;
        }
        if (flag == "--no-stage2") {
            config.stage2 = false;
            continue;
        }
        if (flag == "--no-frame-arena") {
            config.frame_arena = false;
            continue;
        }
        if (flag == "--no-flow") {
            config.optical_flow = false;
            continue;
        }
        if (flag == "--no-io-binding") {
            config.io_binding = false;
            continue;
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + flag);
        }
        const std::string value = argv[++i];
        if (flag == "--clock-domain") {
            rt::AvSyncController::resolve(value, false);
            config.clock_domain = value;
        } else if (flag == "--enhance-vascular") {
            rt::parse_vascular_enhancement_mode(value.c_str());
            config.enhance_vascular = value;
        } else if (flag == "--kalman-track") {
            if (value != "0" && value != "1") throw std::invalid_argument("--kalman-track must be 0 or 1");
            config.kalman_track = value == "1";
        } else if (flag == "--fused-frontend") {
            if (value != "0" && value != "1") throw std::invalid_argument("--fused-frontend must be 0 or 1");
            config.fused_frontend = value == "1";
        } else if (flag == "--fec-group") {
            config.fec_group = to_int(value, "--fec-group");
            if (config.fec_group != 0 && (config.fec_group < 2 || config.fec_group > 32))
                throw std::invalid_argument("--fec-group must be 0 or 2..32");
        } else if (flag == "--ort-spin") {
            if (value != "0" && value != "1") throw std::invalid_argument("--ort-spin must be 0 or 1");
            config.ort_spin = value == "1";
        } else if (flag == "--detect-interval") {
            if (value != "auto" && value != "1" && value != "2" && value != "3")
                throw std::invalid_argument("--detect-interval must be auto, 1, 2 or 3");
            config.detect_interval = value == "auto" ? 0 : value[0] - '0';
        } else if (flag == "--flow-scale") {
            if (value != "0.5" && value != "1") throw std::invalid_argument("--flow-scale must be 0.5 or 1");
            config.flow_scale = value == "1" ? 1.0f : 0.5f;
        } else if (flag == "--flow-reuse") {
            if (value != "on" && value != "off") throw std::invalid_argument("--flow-reuse must be on or off");
            config.reuse_features = value == "on";
        } else if (flag == "--hsv-stride") {
            if (value != "1" && value != "2") throw std::invalid_argument("--hsv-stride must be 1 or 2");
            config.hsv_stride = value[0] - '0';
        } else if (flag == "--gpu-preprocess") {
            if (value != "auto" && value != "d3d11" && value != "cpu")
                throw std::invalid_argument("--gpu-preprocess must be auto, d3d11 or cpu");
            config.gpu_preprocess = value;
        } else if (flag == "--case-store") {
            if (value.empty()) throw std::invalid_argument("empty case store path");
            config.case_store = value;
        } else if (flag == "--aux-video") {
            config.aux_video = value;
        } else if (flag == "--log-file") {
            config.log_file = value;
        } else if (flag == "--rtsp-auth") {
            const auto colon = value.find(':');
            if (colon == 0 || colon == std::string::npos || colon + 1 == value.size() ||
                value.find_first_of("\r\n") != std::string::npos)
                throw std::invalid_argument("--rtsp-auth requires nonempty user:password");
            config.rtsp_auth = value;
        } else if (flag == "--clip-dir") {
            if (value.empty()) throw std::invalid_argument("empty clip directory");
            config.clip_dir = value;
        } else if (flag == "--shm-sink") {
            if (value.empty()) throw std::invalid_argument("empty shared-memory mapping name");
            config.shm_sink = value;
        } else if (flag == "--rtsp-timeout-sec") {
            config.rtsp_timeout_sec = to_int(value, "--rtsp-timeout-sec");
            if (config.rtsp_timeout_sec < 1 || config.rtsp_timeout_sec > 86400)
                throw std::invalid_argument("--rtsp-timeout-sec must be in [1, 86400]");
        } else if (flag == "--safety-first") {
            if (value != "on" && value != "off") throw std::invalid_argument("--safety-first must be on or off");
            config.safety_first = value == "on";
        } else if (flag == "--specular-restore") {
            if (value != "on" && value != "off") throw std::invalid_argument("--specular-restore must be on or off");
            config.specular_restore = value == "on";
        } else if (flag == "--optics") {
            if (value != "on" && value != "off") throw std::invalid_argument("--optics must be on or off");
            config.optics_enabled = value == "on";
        } else if (flag == "--optics-strength") {
            const double strength = to_double(value, "--optics-strength");
            if (strength < 0 || strength > 1) throw std::invalid_argument("--optics-strength must be in [0, 1]");
            config.optics_strength = static_cast<float>(strength);
        } else if (flag == "--igtl-port") {
            config.igtl_port = value == "auto" ? -1 : to_int(value, "--igtl-port");
            if ((config.igtl_port < 0 && value != "auto") || config.igtl_port > 65535)
                throw std::invalid_argument("--igtl-port must be in [0, 65535] or auto");
        } else if (flag == "--rtsp-port") {
            config.rtsp_port = to_int(value, "--rtsp-port");
            if (config.rtsp_port < 0 || config.rtsp_port > 65535)
                throw std::invalid_argument("--rtsp-port must be in [0, 65535]");
        } else if (flag == "--yuv-simd") {
            if (value != "on" && value != "off")
                throw std::invalid_argument("--yuv-simd must be on or off");
            config.yuv_simd = value == "on";
        } else if (flag == "--osd-simd" || flag == "--async-media" || flag == "--gpu-async" ||
                   flag == "--hud-trail" || flag == "--hud-radar" || flag == "--polyp-memory") {
            if (value != "on" && value != "off")
                throw std::invalid_argument(flag + " must be on or off");
            if (flag == "--osd-simd") config.osd_simd = value == "on";
            else if (flag == "--hud-trail") config.hud_trail = value == "on";
            else if (flag == "--polyp-memory") config.polyp_memory = value == "on";
            else if (flag == "--hud-radar") config.hud_radar = value == "on";
            else if (flag == "--gpu-async") config.gpu_async = value == "on";
            else config.async_media = value == "on";
        } else if (flag == "--rtcp-port") {
            config.rtcp_port = to_int(value, "--rtcp-port");
            if (config.rtcp_port < 0 || config.rtcp_port > 65535)
                throw std::invalid_argument("--rtcp-port must be in [0, 65535]");
        } else if (flag == "--rtp-dst") {
            config.rtp_dst = value;
        } else if (flag == "--srtp-key") {
            rt::SrtpCipher validation(value);
            config.srtp_key = value;
        } else if (flag == "--sdp-out") {
            config.sdp_out = value;
        } else if (flag == "--io-timeout-ms") {
            config.io_timeout_ms = to_int(value, "--io-timeout-ms");
            if (config.io_timeout_ms < 1 || config.io_timeout_ms > 60000)
                throw std::invalid_argument("--io-timeout-ms must be in [1, 60000]");
        } else if (flag == "--model") {
            config.model = value;
        } else if (flag == "--privacy-mode") {
            config.privacy_mode = rt::parse_privacy_mode(value);
        } else if (flag == "--hud-style") {
            config.hud_style = rt::parse_hud_style(value);
        } else if (flag == "--phi-mask") {
            rt::parse_phi_mode(value);
            config.phi_mask = value;
        } else if (flag == "--audio-source") {
            if (value != "auto" && value != "wasapi" && value != "synthetic" && value != "off") {
                throw std::invalid_argument("--audio-source must be auto, wasapi, synthetic or off");
            }
            config.audio_source = value;
        } else if (flag == "--mine-dir") {
            if (value.empty()) throw std::invalid_argument("empty mining directory");
            config.mine_dir = value;
        } else if (flag == "--gpu-id") {
            config.gpu_id = to_int(value, "--gpu-id");
            if (config.gpu_id < 0) throw std::invalid_argument("--gpu-id must be non-negative");
        } else if (flag == "--depth-model") {
            config.depth_model = value;
        } else if (flag == "--seg-model") {
            config.seg_model = value;
        } else if (flag == "--forceps-span-mm") {
            config.forceps_span_mm = static_cast<float>(to_double(value, "--forceps-span-mm"));
            if (!std::isfinite(config.forceps_span_mm) || config.forceps_span_mm <= 0) {
                throw std::invalid_argument("--forceps-span-mm must be positive");
            }
        } else if (flag == "--camera-fx") {
            config.camera_fx = to_double(value, "--camera-fx");
        } else if (flag == "--camera-fy") {
            config.camera_fy = to_double(value, "--camera-fy");
        } else if (flag == "--camera-cx") {
            config.camera_cx = to_double(value, "--camera-cx");
        } else if (flag == "--camera-cy") {
            config.camera_cy = to_double(value, "--camera-cy");
        } else if (flag == "--camera-dist-k1") {
            config.camera_dist_k1 = to_double(value, "--camera-dist-k1");
        } else if (flag == "--camera-dist-k2") {
            config.camera_dist_k2 = to_double(value, "--camera-dist-k2");
        } else if (flag == "--working-dist-mm") {
            config.working_dist_mm = to_double(value, "--working-dist-mm");
        } else if (flag == "--forceps-replay") {
            config.forceps_replay = value;
        } else if (flag == "--latency-target-ms") {
            config.latency_target_ms = to_int(value, "--latency-target-ms");
        } else if (flag == "--memory-lost-frames") {
            config.memory_lost_frames = to_int(value, "--memory-lost-frames");
            if (config.memory_lost_frames < 1) throw std::invalid_argument("--memory-lost-frames must be positive");
        } else if (flag == "--watchdog-timeout-ms") {
            config.watchdog_timeout_ms = to_int(value, "--watchdog-timeout-ms");
            if (config.watchdog_timeout_ms < 1 || config.watchdog_timeout_ms > 60000)
                throw std::invalid_argument("watchdog timeout must be in [1,60000]");
        } else if (flag == "--watchdog-test-stall-frames") {
            config.watchdog_test_stall_frames = to_int(value, "--watchdog-test-stall-frames");
            if (config.watchdog_test_stall_frames < 0) throw std::invalid_argument("negative stall window");
        } else if (flag == "--chrome-trace") {
            config.chrome_path = value;
        } else if (flag == "--inject-infer-ms") {
            config.inject_infer_ms = to_int(value, "--inject-infer-ms");
            if (config.inject_infer_ms < 0) throw std::invalid_argument("negative inference delay");
        } else if (flag == "--video") {
            config.video = value;
        } else if (flag == "--mode") {
            config.mode = value;
        } else if (flag == "--capacity") {
            config.capacity = to_int(value, "--capacity");
        } else if (flag == "--warmup") {
            config.warmup = to_int(value, "--warmup");
        } else if (flag == "--threads") {
            config.threads = to_int(value, "--threads");
        } else if (flag == "--metrics") {
            config.metrics_path = value;
        } else if (flag == "--trace") {
            config.trace_path = value;
        } else if (flag == "--demuxer") {
            if (value != "ffmpeg" && value != "opencv") {
                throw std::invalid_argument("--demuxer must be ffmpeg or opencv");
            }
            config.demuxer = value;
        } else if (flag == "--stream-codec") {
            if (value != "h264" && value != "mjpeg") {
                throw std::invalid_argument("--stream-codec must be h264 or mjpeg");
            }
            config.stream_codec = value;
        } else if (flag == "--record-mp4") {
            if (value.empty()) throw std::invalid_argument("empty MP4 output path");
            config.record_mp4_path = value;
        } else if (flag == "--record") {
            config.record_path = value;
        } else if (flag == "--replay") {
            config.replay_path = value;
        } else if (flag == "--replay-speed") {
            config.replay_speed = to_double(value, "--replay-speed");
        } else if (flag == "--port") {
            config.serve_port = to_int(value, "--port");
        } else if (flag == "--web-dir") {
            config.web_dir = value;
        } else if (flag == "--ep") {
            config.execution_provider = rt::parse_execution_provider_preference(value);
        } else {
            throw std::invalid_argument("Unknown option: " + flag);
        }
    }
    if (config.mode != "ring" && config.mode != "fifo") {
        throw std::invalid_argument("--mode must be ring or fifo");
    }
    if (config.mode == "ring" && config.capacity != 4) {
        throw std::invalid_argument("--mode ring uses fixed capacity 4");
    }
    if (config.capacity <= 0) {
        throw std::invalid_argument("--capacity must be positive");
    }
    if (config.warmup < 0) {
        throw std::invalid_argument("--warmup must be non-negative");
    }
    if (config.threads < 0) {
        throw std::invalid_argument("--threads must be non-negative");
    }
    if (!std::isfinite(config.camera_fx) || !std::isfinite(config.camera_fy) ||
        !std::isfinite(config.camera_cx) || !std::isfinite(config.camera_cy) ||
        !std::isfinite(config.camera_dist_k1) || !std::isfinite(config.camera_dist_k2) ||
        !std::isfinite(config.working_dist_mm) || config.camera_fx < 0 || config.camera_fy < 0 ||
        config.working_dist_mm < 0 ||
        ((config.camera_fx == 0 || config.camera_fy == 0 || config.working_dist_mm == 0) &&
             (config.camera_fx != 0 || config.camera_fy != 0 || config.camera_cx != 0 || config.camera_cy != 0 ||
              config.camera_dist_k1 != 0 || config.camera_dist_k2 != 0 || config.working_dist_mm != 0))) {
        throw std::invalid_argument("camera intrinsics require positive fx, fy and working distance");
    }
    if (config.serve && !config.forceps_replay.empty()) {
        throw std::invalid_argument("--forceps-replay is an offline option");
    }
    if (config.serve && (!config.record_path.empty() || !config.replay_path.empty())) {
        throw std::invalid_argument("--record and --replay are offline options");
    }
    if (config.replay_speed != 1.0 && config.replay_speed != 0.25) {
        throw std::invalid_argument("--replay-speed must be 1.0 or 0.25");
    }
    if (!config.replay_path.empty()) {
        config.mode = "fifo";
        config.governor = false;
    }
    if (config.serve_port < 1 || config.serve_port > 65535) {
        throw std::invalid_argument("--port must be in [1, 65535]");
    }
    return config;
}

}  // namespace

int main_impl(int argc, char** argv);
int main(int argc, char** argv) {
    rt::CrashDumpGuard crash_guard;
    int result = 1;
    rt::guard_native_faults([&] { result = main_impl(argc, argv); });
    return result;
}

int main_impl(int argc, char** argv) {
    try {
        const rt::PipelineConfig config = parse_args(argc, argv);
        // ORT owns the compute pool; LK and image transforms run on their calling threads.
        cv::setNumThreads(1);
        if (config.serve) {
            rt::EmbeddedWsServerConfig server_config;
            server_config.phi_mask = config.phi_mask;
            server_config.privacy_mode = config.privacy_mode;
            server_config.hud_style = config.hud_style;
            server_config.hud_trail = config.hud_trail;
            server_config.hud_radar = config.hud_radar;
            server_config.mine_dir = config.mine_dir;
            server_config.port = config.serve_port;
            server_config.web_dir = config.web_dir;
            server_config.model = config.model;
            server_config.seg_model = config.seg_model;
            server_config.depth_model = config.depth_model;
            server_config.demuxer = config.demuxer;
            server_config.stream_codec = config.stream_codec;
            server_config.enhance_vascular = config.enhance_vascular;
            server_config.specular_restore = config.specular_restore;
            server_config.safety_first = config.safety_first;
            server_config.gpu_preprocess = config.gpu_preprocess;
            server_config.gpu_async = config.gpu_async;
            server_config.detect_interval = config.detect_interval;
            server_config.case_store = config.case_store;
            server_config.srtp_key = config.srtp_key;
            server_config.audio_source = config.audio_source;
            server_config.audio_mute = config.audio_mute;
            server_config.clock_domain = config.clock_domain;
            server_config.burn_osd = config.burn_osd;
            server_config.osd_simd = config.osd_simd;
            server_config.async_media = config.async_media;
            server_config.rtcp_port = config.rtcp_port;
            server_config.rtsp_port = config.rtsp_port;
            server_config.optics_enabled = config.optics_enabled;
            server_config.optics_strength = config.optics_strength;
            server_config.igtl_port = config.igtl_port;
            server_config.rtsp_timeout_sec = config.rtsp_timeout_sec;
            server_config.shm_sink = config.shm_sink;
            server_config.rtsp_auth = config.rtsp_auth;
            server_config.clip_dir = config.clip_dir;
            server_config.yuv_simd = config.yuv_simd;
            server_config.aux_video = config.aux_video;
            server_config.log_file = config.log_file;
            server_config.pip_zoom = config.pip_zoom;
            server_config.rtp_dst = config.rtp_dst;
            server_config.sdp_out = config.sdp_out;
            server_config.live_loop = config.live_loop;
            server_config.io_timeout_ms = config.io_timeout_ms;
            server_config.record_mp4_path = config.record_mp4_path;
            server_config.ep = rt::execution_provider_preference_name(config.execution_provider);
            server_config.gpu_id = config.gpu_id;
            server_config.io_binding = config.io_binding;
            server_config.threads = config.threads;
            server_config.ort_spin = config.ort_spin;
            server_config.kalman_track = config.kalman_track;
            server_config.fused_frontend = config.fused_frontend;
            server_config.fec_group = config.fec_group;
            server_config.forceps_span_mm = config.forceps_span_mm;
            server_config.camera_fx = config.camera_fx;
            server_config.camera_fy = config.camera_fy;
            server_config.camera_cx = config.camera_cx;
            server_config.camera_cy = config.camera_cy;
            server_config.camera_dist_k1 = config.camera_dist_k1;
            server_config.camera_dist_k2 = config.camera_dist_k2;
            server_config.working_dist_mm = config.working_dist_mm;
            server_config.polyp_memory = config.polyp_memory;
            server_config.memory_lost_frames = config.memory_lost_frames;
            server_config.watchdog_timeout_ms = config.watchdog_timeout_ms;
            server_config.watchdog_test_stall_frames = config.watchdog_test_stall_frames;
            server_config.latency_target_ms = config.latency_target_ms;
            rt::EmbeddedWsServer server(server_config);
            std::string error;
            if (!server.start(&error)) {
                throw std::runtime_error("embedded server: " + error);
            }
            std::cout << "embedded_ws_server port=" << config.serve_port
                      << " web_dir=" << config.web_dir << '\n';
            server.wait();
            return 0;
        }
        const rt::PipelineSummary summary = rt::run_pipeline(config);
        const std::string metrics_path = config.metrics_path.empty()
            ? "experiments/cpp_" + config.mode + "_metrics.csv"
            : config.metrics_path;
        const std::string trace_path = config.trace_path.empty()
            ? (config.mode == "ring" ? "experiments/cpp_trace.json"
                                     : "experiments/cpp_fifo_trace.json")
            : config.trace_path;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "rt_engine_cli mode=" << config.mode
                  << " model=" << config.model
                  << " video=" << (config.replay_path.empty() ? config.video : config.replay_path)
                  << " capacity=" << config.capacity
                  << " warmup=" << config.warmup
                  << " ep_requested="
                  << rt::execution_provider_preference_name(config.execution_provider)
                  << " optical_flow=" << config.optical_flow
                  << " pin_cores=" << (config.pin_cores ? 1 : 0) << '\n';
        std::cout << "demuxer_backend=" << summary.demuxer_backend
                  << " hw_decode_active=" << summary.hw_decode_active
                  << " pts_us=" << summary.pts_us
                  << " video_encoder_backend=" << summary.video_encoder_backend
                  << " video_record_encoded=" << summary.video_record_encoded
                  << " video_record_dropped=" << summary.video_record_dropped
                  << " video_encode_ms=" << summary.video_encode_ms << '\n';
        std::cout << "clock_domain=" << summary.clock_domain
                  << " osd_enabled=" << summary.osd_enabled
                  << " osd_compose_ms=" << summary.osd_compose_ms << '\n';
        std::cout << "rtp_packets_sent=" << summary.rtp_packets_sent
                  << " rtp_bytes_sent=" << summary.rtp_bytes_sent
                  << " rtp_packets_dropped=" << summary.rtp_packets_dropped
                  << " rtp_send_errors=" << summary.rtp_send_errors << '\n';
        std::cout << "osd_simd_active=" << summary.osd_simd_active
                  << " abr_target_bitrate_kbps=" << summary.abr_target_bitrate_kbps
                  << " rtcp_fraction_lost=" << summary.rtcp_fraction_lost
                  << " rtcp_jitter_ms=" << summary.rtcp_jitter_ms
                  << " rtcp_rr_received=" << summary.rtcp_rr_received
                  << " encode_queue_depth=" << summary.encode_queue_depth
                  << " encode_dropped_frames=" << summary.encode_dropped_frames
                  << " async_encode_ms=" << summary.async_encode_ms << '\n';
        std::cout << "audio_backend_label=" << summary.audio_backend_label
                  << " av_sync_offset_ms=" << summary.av_sync_offset_ms
                  << " av_sync_state=" << summary.av_sync_state
                  << " audio_rms_dbfs=" << summary.audio_rms_dbfs
                  << " acoustic_alerts_played=" << summary.acoustic_alerts_played
                  << " voice_markers_count=" << summary.voice_markers_count << '\n';
        std::cout << "gpu_preprocess_active=" << summary.gpu_preprocess_active
                  << " gpu_adapter_name=" << summary.gpu_adapter_name
                  << " srtcp_protected_packets=" << summary.srtcp_protected_packets
                  << " srtcp_auth_failures=" << summary.srtcp_auth_failures
                  << " eqi_score=" << summary.eqi_score << '\n';
        std::cout << "active_ep=" << summary.active_ep
                  << " ep_device_label=" << summary.ep_device_label
                  << " ep_fallback=" << summary.ep_fallback
                  << " depth_backend=" << (config.depth_model.empty() ? "PROXY" : "ONNX")
                  << " model_variant=" << summary.model_variant
                  << " io_binding=" << (summary.io_binding_enabled ? 1 : 0)
                  << " io_binding_fallback="
                  << (summary.io_binding_fallback ? 1 : 0) << '\n';
        std::cout << "captured=" << summary.captured
                  << " inferred=" << summary.inferred
                  << " overwritten=" << summary.overwritten
                  << " skipped=" << summary.skipped
                  << " result_overwritten=" << summary.result_overwritten
                  << " result_skipped=" << summary.result_skipped << '\n';
        std::cout << "avg_e2e_ms=" << summary.avg_e2e_ms
                  << " p95_e2e_ms=" << summary.p95_e2e_ms
                  << " p99_e2e_ms=" << summary.p99_e2e_ms
                  << " max_e2e_ms=" << summary.max_e2e_ms
                  << " effective_fps=" << summary.effective_fps << '\n';
        std::cout << "avg_preprocess_ms=" << summary.avg_preprocess_ms
                  << " avg_infer_ms=" << summary.avg_infer_ms
                  << " avg_decode_ms=" << summary.avg_decode_ms
                  << " avg_quality_ms=" << summary.avg_quality_ms
                  << " avg_postprocess_ms=" << summary.avg_postprocess_ms
                  << " avg_tracker_ms=" << summary.avg_tracker_ms
                  << " avg_e2e_result_ms=" << summary.avg_e2e_result_ms
                  << " pipeline_wall_s=" << summary.pipeline_wall_s << '\n';
        std::cout << "confirmed_tracks=" << summary.confirmed_tracks
                  << " max_confirmed_tracks=" << summary.max_confirmed_tracks
                  << " id_switches=" << summary.id_switches
                  << " filtered_noise=" << summary.filtered_noise
                  << " coasting_frames=" << summary.coasting_frames
                  << " degraded_frames=" << summary.degraded_frames
                  << " is_degraded=" << summary.last_is_degraded << '\n';
        std::cout << "avg_norm_area_pct=" << summary.avg_norm_area_pct
                  << " avg_eq_diameter_pct=" << summary.avg_eq_diameter_pct << '\n';
        std::cout << "governor_level=" << summary.governor_level
                  << " stage2_runs=" << summary.stage2_runs << '\n';
        std::cout << std::setprecision(6) << "phi_p50_ms=" << summary.phi_p50_ms
                  << " phi_p95_ms=" << summary.phi_p95_ms << " phi_p99_ms=" << summary.phi_p99_ms
                  << " phi_max_ms=" << summary.phi_max_ms << " phi_over_budget=" << summary.phi_over_budget
                  << " hard_cases_mined=" << summary.hard_cases_mined
                  << " hard_cases_dropped=" << summary.hard_cases_dropped
                  << " hard_case_errors=" << summary.hard_case_errors << '\n';
        std::cout << "metrics_csv=" << metrics_path << '\n';
        std::cout << "trace_json=" << trace_path << '\n';
        if (!config.record_path.empty()) {
            std::cout << "record_path=" << config.record_path << '\n';
        }
        if (!config.replay_path.empty()) {
            std::cout << "replay_path=" << config.replay_path
                      << " replay_speed=" << config.replay_speed << '\n';
        }
        std::cout << "AV13 " << summary.av13_json << '\n';
        std::cout << "AV14 " << summary.av14_json << '\n';
        std::cout << "AV15 " << summary.av15_json << '\n';
        std::cout << "AV16 " << summary.av16_json << '\n';
        std::cout << "AV17 " << summary.av17_json << '\n';
        std::cout << "AV18 " << summary.av18_json << '\n';
        std::cout << "AV19 " << summary.av19_json << '\n';
        std::cout << "AV22 " << summary.av22_json << '\n';
        std::cout << "AV27 " << summary.av27_json << '\n';
        std::cout << "AV28 " << summary.av28_json << '\n';
        std::cout << "AV29 " << summary.av29_json << '\n';
        std::cout << "AV30 " << summary.av30_json << '\n';
        std::cout << "AV31 " << summary.av31_json << '\n';
        std::cout << "AV32 " << summary.av32_json << '\n';
        std::cout << "AV34 " << summary.av34_json << '\n';
        std::cout << "AV33 " << summary.av33_json << '\n';
        std::cout << "AV26 " << summary.av26_json << '\n';
        std::cout << "AV25 " << summary.av25_json << '\n';
        std::cout << "AV24 " << summary.av24_json << '\n';
        std::cout << "AV23 " << summary.av23_json << '\n';
        std::cout << "AV21 " << summary.av21_json << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "rt_engine_cli error: " << error.what() << '\n';
        return 1;
    }
}
