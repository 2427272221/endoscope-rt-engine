#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(RT_CORE_BUILD)
#define RT_CORE_API __declspec(dllexport)
#else
#define RT_CORE_API __declspec(dllimport)
#endif
#define RT_CORE_CALL __cdecl
#else
#define RT_CORE_API __attribute__((visibility("default")))
#define RT_CORE_CALL
#endif

#define RT_CORE_API_VERSION 1
#define RT_MAX_TRACKS 64
#define RT_MAX_FLOW_VECTORS 80
#define RT_MAX_TRAIL_POINTS 30

#define RT_RC_OK 0
#define RT_RC_NEW_FRAME 1
#define RT_RC_ENDED 2
#define RT_RC_ERR_ARGUMENT (-1)
#define RT_RC_ERR_STATE (-2)
#define RT_RC_ERR_RUNTIME (-3)

typedef struct RtTrackInfo {
    int32_t id;
    int32_t state;
    float x1;
    float y1;
    float x2;
    float y2;
    float predicted_x1;
    float predicted_y1;
    float predicted_x2;
    float predicted_y2;
    float confidence;
    int32_t observed;
    int32_t low_conf;
    int32_t hits;
    int32_t missed;
    int32_t age;
    double duration_sec;
    float norm_area_pct;
    float eq_diameter_pct;
    float aspect_ratio;
    float velocity_px_s;
    int32_t trail_count;
    float trail_x[RT_MAX_TRAIL_POINTS];
    float trail_y[RT_MAX_TRAIL_POINTS];
} RtTrackInfo;

typedef struct RtFlowVec {
    float x;
    float y;
    float dx;
    float dy;
} RtFlowVec;

typedef struct RtFrameView {
    const uint8_t* data;
    int32_t stride_bytes;
    int32_t size_bytes;
} RtFrameView;

typedef struct RtPacketView {
    const uint8_t* data;
    int32_t size_bytes;
    int32_t header_bytes;
    int32_t jpeg_bytes;
} RtPacketView;

typedef struct RtTelemetry {
    int32_t api_version;
    int32_t frame_index;
    int32_t frame_gap;
    int32_t frame_width;
    int32_t frame_height;
    int32_t frame_channels;
    int32_t has_frame;
    int32_t is_degraded;
    int32_t tentative_tracks;
    int32_t active_tracks;
    int32_t confirmed_tracks;
    int32_t coasting_tracks;
    int32_t id_switches;
    int32_t filtered_noise;
    int32_t primary_track_id;
    int32_t primary_track_measured;
    int32_t primary_low_conf;
    int32_t track_count;
    int32_t flow_count;
    int32_t capacity;
    int32_t render_annotations;
    int32_t reserved;
    double norm_area_pct;
    double eq_diameter_pct;
    double aspect_ratio;
    double velocity_px_s;
    float blur_score;
    float glare_ratio;
    float fov_x;
    float fov_y;
    float fov_width;
    float fov_height;
    float fov_area;
    float cam_dx;
    float cam_dy;
    int32_t reserved_padding;
    double last_preprocess_ms;
    double last_quality_ms;
    double last_infer_ms;
    double last_decode_ms;
    double last_postprocess_ms;
    double last_tracker_ms;
    double last_total_ms;
} RtTelemetry;

/* Optional full-precision extension. The v1 polls write only RtTelemetry. */
typedef struct RtTelemetryEx {
    RtTelemetry base;
    float cam_scale;
    float camera_sweep_px_s;
    int32_t withdrawal_status;  /* 0 normal, 1 caution, 2 rapid */
    int32_t reid_recoveries;
    int32_t caution_frames;
    int32_t rapid_frames;
    int32_t rapid_events;
    int32_t optical_modality;   /* 0 WLI, 1 NBI */
    int32_t nice_type;           /* 0 N/A, 1 Type 1, 2 Type 2 */
    float nice_confidence;
    double jpeg_encode_ms;
} RtTelemetryEx;

#define RT_MAX_CONTOUR_POINTS 24

typedef struct RtRefinement {
    int32_t governor_level;
    int32_t stage2_runs;
    int32_t mask_track_id;
    int32_t mask_frame_index;
    float mask_area_pct;
    float mask_eq_diameter_pct;
    float circularity;
    float bbox_overestimation_pct;
    float mask_bbox_area_pct;
    float mask_raw_area_pct;
    int32_t contour_count;  /* zero means no valid measurement */
    float contour_x[RT_MAX_CONTOUR_POINTS];  /* frame-normalized */
    float contour_y[RT_MAX_CONTOUR_POINTS];
    int32_t nice_type;       /* 0 N/A, 1 Type 1, 2 Type 2 */
    float nice_confidence;
} RtRefinement;

/* A separate poll keeps both earlier caller-allocated buffers ABI stable. */
typedef struct RtTelemetryP2 {
    RtTelemetryEx qc;
    RtRefinement refinement;
} RtTelemetryP2;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p2(
    void* engine, RtTelemetryP2* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);

typedef struct RtRadar {
    float quadrant_coverage[4];  /* Superior, inferior, left, right, in percent. */
    int32_t blind_spot_mask;
} RtRadar;

typedef struct RtTelemetryP4 {
    RtTelemetryP2 p2;
    RtRadar radar;
} RtTelemetryP4;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p4(
    void* engine, RtTelemetryP4* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);

/* P5 is append-only: never enlarge the caller-owned v1, Ex, P2 or P4 buffers. */
#define RT_SEG_HEURISTIC_ROI 0
#define RT_SEG_ONNX 1
#define RT_SEG_DISABLED 2

typedef struct RtPhysicalSize {
    int32_t seg_backend;
    int32_t scale_calibrated;
    float forceps_span_mm;
    float scale_mm_per_px;
    float physical_diameter_mm;  /* zero when no valid paired mask */
    float physical_area_mm2;
} RtPhysicalSize;

typedef struct RtTelemetryP5 {
    RtTelemetryP4 p4;
    RtPhysicalSize physical;
} RtTelemetryP5;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p5(
    void* engine, RtTelemetryP5* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);

/* P6 shares the BGR cursor, but only the P6 entry point writes this tail. */
typedef struct RtTelemetryP6 {
    RtTelemetryP5 p5;
    char ep_device_label[32];  /* NUL-terminated ASCII, detector session */
    float relative_depth;  /* dimensionless [0.45, 2.20], not a metric depth */
    float calibrated_sweep_speed;  /* px/s times relative_depth */
    float axial_motion_score;  /* [-1, 1], positive for contraction */
    int32_t depth_model_active;
    int32_t ep_fallback;
    int32_t io_binding_fallback;
} RtTelemetryP6;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p6(
    void* engine, RtTelemetryP6* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);

/* P7: shared BGR cursor. Only this poll writes beyond the 616-byte P6 prefix.
 * Counters reset at start. Writes can trail the event; query after stop for final totals. */
typedef struct RtTelemetryP7 {
    RtTelemetryP6 p6;
    int32_t phi_masked_regions; /* this frame, 0..4 */
    int32_t hard_cases_mined;   /* cumulative, successfully published directories */
    int32_t hard_cases_dropped;
    int32_t hard_case_errors;
    int32_t gallery_recoveries; /* cumulative HSV recoveries after max_age */
    int32_t phi_mode;            /* 0 auto, 1 corners, 2 off */
    double phi_mask_ms;
} RtTelemetryP7;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p7(
    void* engine, RtTelemetryP7* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P8 is a separate extension. All BGR polls consume the same cursor.
 * A terminal P8 poll copies finalized counters even without a new frame;
 * older polls retain their no-update OK behavior. */
typedef struct RtTelemetryP8 {
    RtTelemetryP7 p7;
    char demuxer_backend[24]; /* actual frame: D3D11VA, FFmpeg-CPU or OpenCV */
    char video_encoder_backend[32]; /* actual opened encoder, empty if disabled */
    int32_t hw_decode_active;
    int32_t media_reserved;
    int64_t pts_us;
    double demux_ms;
    double media_decode_ms;
    double sws_ms;
    uint64_t video_record_dropped;
    uint64_t video_record_encoded;
    double video_encode_ms; /* cumulative encoding time */
} RtTelemetryP8;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p8(
    void* engine, RtTelemetryP8* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P9 is append-only. Older caller-owned telemetry buffers retain their sizes.
 * Bitrate is the completed RTAV envelope bytes * source fps * 8 / 1000.
 * WebSocket packets are not RTP: this counter is zero without a UDP transport. */
typedef struct RtTelemetryP9 {
    RtTelemetryP8 p8;
    char stream_codec_label[32];
    double stream_bitrate_kbps;
    uint64_t sei_packets_injected;
    uint64_t rtp_packets_sent;
    int32_t stream_keyframe;
    int32_t stream_reserved;
} RtTelemetryP9;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p9(
    void* engine, RtTelemetryP9* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P10 preserves every preceding caller-owned buffer. Source replay uses the
 * media timeline; WASAPI capture is timestamped against the monotonic epoch. */
typedef struct RtTelemetryP10 {
    RtTelemetryP9 p9;
    char audio_backend_label[32];
    double av_sync_offset_ms; /* video - audio; positive means audio lags */
    int32_t av_sync_state; /* 0 VIDEO_ONLY, 1 IN_SYNC, 2 AUDIO_LEAD, 3 AUDIO_LAG */
    float audio_rms_dbfs;
    uint64_t acoustic_alerts_played;
    uint64_t voice_markers_count;
    int32_t audio_sample_rate;
    int32_t audio_muted;
    int32_t voice_activity_active;
    int32_t audio_reserved;
    int64_t audio_pts_us;
    uint64_t av_sync_corrections;
    double cue_response_latency_ms; /* synthesis onset, not speaker latency */
} RtTelemetryP10;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p10(
    void* engine, RtTelemetryP10* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P11 is append-only: no earlier caller-owned structure changes size. */
typedef struct RtTelemetryP11 {
    RtTelemetryP10 p10;
    int32_t clock_domain; /* 0 FILE_PTS, 1 LIVE_MASTER */
    int32_t osd_enabled;
    double osd_compose_ms;
} RtTelemetryP11;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p11(
    void* engine, RtTelemetryP11* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. clock_domain: auto|file|live. Flags: 0 or 1; timeout > 0. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p11(
    void* engine, const char* clock_domain, int32_t burn_osd,
    int32_t live_loop, int32_t io_timeout_ms);
/* P12 is separate: all earlier buffers retain their original sizes. */
typedef struct RtTelemetryP12 {
    RtTelemetryP11 p11;
    double working_set_mb;
    uint64_t rtp_bytes_sent;
    uint64_t rtp_packets_dropped;
    uint64_t rtp_send_errors;
    uint64_t vad_noise_suppressed;
    float bandpass_rms_dbfs;
    float zero_crossing_rate;
    int32_t pip_enabled;
    int32_t worker_busy;
    uint64_t worker_queue_depth;
    uint64_t worker_queue_high_water;
    uint64_t audio_capture_depth;
    uint64_t audio_capture_high_water;
    uint64_t audio_cue_depth;
    uint64_t audio_cue_high_water;
    uint64_t audio_marker_depth;
    uint64_t audio_marker_high_water;
    double stream_encode_ms;
} RtTelemetryP12;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p12(
    void* engine, RtTelemetryP12* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. pip_zoom: -1 follows burn_osd, 0 disables, 1 enables. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p12(
    void* engine, int32_t pip_zoom, const char* rtp_dst, const char* sdp_out);
/* Thread-local JSON borrowed until the next health query on this thread. */
RT_CORE_API const char* RT_CORE_CALL rt_engine_get_health_json(void* engine);

/* Snapshot export is safe concurrently with frame publication. Requires a frame. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_export_dicom_sc(void* engine, const char* path);
/* Binary DICOM SR TID 1500 export, requires a published frame. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_export_dicom_sr(void* engine, const char* path);
/* Borrowed Part 10 bytes, valid until the next SR call on this thread. */
RT_CORE_API const uint8_t* RT_CORE_CALL rt_engine_get_dicom_sr(void* engine, uint32_t* length);
/* Borrowed UTF-8 JSON, valid until the next call on the same thread. */
RT_CORE_API const char* RT_CORE_CALL rt_engine_get_fhir_bundle_json(void* engine);
RT_CORE_API const char* RT_CORE_CALL rt_engine_get_audit_verify_json(void* engine);

/* Stopped only; auto falls back to synthetic, explicit wasapi reports failure. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_audio(
    void* engine, const char* source, int32_t muted);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_audio_muted(void* engine, int32_t muted);

/* Thread-safe while running; applied at the next frame boundary. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_stream_codec(void* engine, const char* codec);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_request_keyframe(void* engine);

/* Stopped only. demuxer is ffmpeg (default) or opencv; empty recording disables it.
 * Recorder drain failures are returned by stop and terminal polls via last_error. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_media(
    void* engine, const char* demuxer, const char* record_mp4_path);

/* Stopped only. Default auto; an empty UTF-8 directory disables mining. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p7(
    void* engine, const char* phi_mode, const char* mine_dir);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_mining_stats(
    void* engine, int32_t* mined, int32_t* dropped, int32_t* errors);

/* Empty depth_model selects the photometric proxy; threads=0 selects the native default.
 * render_annotations and io_binding are boolean flags (0 or 1). */
RT_CORE_API void* RT_CORE_CALL rt_engine_create_p6(
    const char* model_path, int32_t width, int32_t height, int32_t capacity,
    int32_t render_annotations, const char* ep, int32_t gpu_id, int32_t io_binding,
    int32_t threads, const char* depth_model);
/* Borrowed until the next label query on the same thread. */
RT_CORE_API const char* RT_CORE_CALL rt_engine_ep_device_label(void* engine);

/* Configure before start. Inject one measured tip distance before a paused step. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_forceps_span_mm(void* engine, float span_mm);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_camera_intrinsics(
    void* engine, double fx, double fy, double cx, double cy, double k1, double k2,
    double nominal_working_distance_mm);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_inject_forceps_span_px(void* engine, float span_px);

/* Configure before start or replace while paused. Empty path selects the built-in segmenter. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_stage2(
    void* engine, const char* path, double latency_target_ms);

RT_CORE_API void* RT_CORE_CALL rt_engine_create(const char* model_path,
                                                int32_t width,
                                                int32_t height,
                                                int32_t capacity,
                                                int32_t render_annotations);

RT_CORE_API void RT_CORE_CALL rt_engine_destroy(void* engine);

RT_CORE_API const char* RT_CORE_CALL rt_engine_last_error(void* engine);

/* Start paused. Step waits for one frame; resume enables continuous playback. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_start(void* engine,
                                                 const char* video_path);

RT_CORE_API int32_t RT_CORE_CALL rt_engine_pause(void* engine);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_resume(void* engine);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_step(void* engine);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_stop(void* engine);

/* Replace the model while stopped or paused. Preserve decoder and tracker. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_model(void* engine, const char* model_path);
RT_CORE_API const char* RT_CORE_CALL rt_engine_active_ep(void* engine);
/* Quality 1..100, default 75. Takes effect at the next encode. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_jpeg_quality(void* engine, int32_t quality);
/* Set automatic or forced WLI/NBI routing. May be changed while paused or running. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_optical_modality_mode(
    void* engine, const char* mode);

/* RTAV | uint32 LE JSON byte count | UTF-8 JSON | Annex-B H264 | cue PCM16LE.
 * RTFR uses JPEG instead of H264. JSON video_bytes/audio_bytes split the payload;
 * payload_bytes always includes both video and audio. PCM is mono 48 kHz and
 * never contains microphone capture. The packet has its own cursor.
 * NEW_FRAME borrows data until the next successful packet poll,
 * restart or destroy. OK means no update; ENDED means drained at EOF.
 * Serialize packet consumers; never free the returned buffer. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_packet(
    void* engine, RtPacketView* packet);

/* Export the completed fixed-capacity event ring as Chrome Trace JSON. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_export_perfetto_trace(
    void* engine, const char* path);
RT_CORE_API const char* RT_CORE_CALL rt_engine_get_perfetto_trace_json(void* engine);

/* Both BGR polls share one cursor per engine. Only RT_RC_NEW_FRAME consumes a
 * snapshot. Pass NULL and zero to omit a buffer. Counts return entries written;
 * telemetry reports the available totals. This variant copies packed BGR. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest(
    void* engine,
    RtTelemetry* telemetry,
    RtTrackInfo* tracks,
    int32_t track_capacity,
    int32_t* track_count,
    RtFlowVec* flow_vectors,
    int32_t flow_capacity,
    int32_t* flow_count,
    uint8_t* bgr_frame,
    int32_t bgr_bytes);

/* Borrow packed BGR, without copying. The pointer remains valid until the next
 * successful view poll, restart or destroy on this engine. Do not free it.
 * Serialize view consumers and finish all calls before destroying the engine. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view(
    void* engine,
    RtTelemetry* telemetry,
    RtTrackInfo* tracks,
    int32_t track_capacity,
    int32_t* track_count,
    RtFlowVec* flow_vectors,
    int32_t flow_capacity,
    int32_t* flow_count,
    RtFrameView* view);

/* Same cursor and borrowing rules as rt_engine_poll_latest_view. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_ex(
    void* engine,
    RtTelemetryEx* telemetry,
    RtTrackInfo* tracks,
    int32_t track_capacity,
    int32_t* track_count,
    RtFlowVec* flow_vectors,
    int32_t flow_capacity,
    int32_t* flow_count,
    RtFrameView* view);

/* Paused step waiting for inference publication only, not media completion. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_step_async(void* engine);

/* P13 is append-only; legacy caller-owned buffers retain their original sizes. */
typedef struct RtTelemetryP13 {
    RtTelemetryP12 p12;
    int32_t osd_simd_active;
    int32_t abr_target_bitrate_kbps;
    double rtcp_fraction_lost; /* receiver-reported fraction, normalized to [0, 1] */
    double rtcp_jitter_ms;
    uint64_t rtcp_rr_received;
    uint64_t encode_queue_depth;
    uint64_t encode_dropped_frames;
    double async_encode_ms;
} RtTelemetryP13;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p13(
    void* engine, RtTelemetryP13* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. Flags are 0 or 1; rtcp_port=0 disables feedback reception. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p13(
    void* engine, int32_t simd_enabled, int32_t async_media, int32_t rtcp_port);

/* P14 is append-only. All preceding caller-owned buffers stay unchanged. */
typedef struct RtTelemetryP14 {
    RtTelemetryP13 p13;
    int32_t rtsp_active_sessions;
    int32_t rtsp_port;
    int32_t yuv_simd_active;
    int32_t aux_stream_active;
    uint64_t log_dropped_entries;
    uint64_t log_queue_depth;
    uint64_t log_queue_high_water;
} RtTelemetryP14;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p14(
    void* engine, RtTelemetryP14* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. rtsp_port=0 disables; yuv_simd is 0 or 1. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p14(
    void* engine, int32_t rtsp_port, int32_t yuv_simd,
    const char* aux_video, const char* log_file);

/* P15 is append-only and naturally aligned (sizeof 1720 on the supported ABI).
 * P14 prefix 0; TCP 1176; UDP 1180; AAC packets 1184; clips 1192;
 * confidence 1200; UTF-8 NUL-terminated path 1204; four bytes tail padding. */
typedef struct RtTelemetryP15 {
    RtTelemetryP14 p14;
    int32_t rtsp_tcp_sessions;
    int32_t rtsp_udp_sessions;
    uint64_t rtsp_audio_packets_sent;
    uint64_t clips_saved_count;
    float active_conf_threshold;
    char latest_clip_path[512];
} RtTelemetryP15;

/* P16 appends to the unchanged 1720-byte P15 prefix. Codec is RFC 6381,
 * NUL terminated; empty until an SPS has been observed. sizeof 1768. */
typedef struct RtTelemetryP16 {
    RtTelemetryP15 p15;
    char avc_codec_string[16];
    uint64_t rtsp_sessions_reaped;
    uint64_t rtcp_nack_received;
    uint64_t rtp_retransmitted_packets;
    uint64_t shm_frames_published;
} RtTelemetryP16;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p16(
    void* engine, RtTelemetryP16* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. Timeout 1..86400 seconds; empty mapping disables output. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p16(
    void* engine, int32_t rtsp_timeout_sec, const char* shm_sink);

/* P17 appends to the unchanged 1768-byte P16 prefix. sizeof 1800. */
typedef struct RtTelemetryP17 {
    RtTelemetryP16 p16;
    uint64_t hls_active_segments;
    uint64_t hls_sequence;
    int32_t vascular_enhance_active;
    int32_t p17_reserved;
    double cold_start_first_frame_ms; /* first media admission to produced packet */
} RtTelemetryP17;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p17(
    void* engine, RtTelemetryP17* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P18 preserves the complete 1800-byte P17 prefix; sizeof 1824. */
typedef struct RtTelemetryP18 {
    RtTelemetryP17 p17;
    int32_t srtp_active;
    int32_t hls_variant_count;
    uint64_t srtp_protected_packets;
    uint64_t srtp_auth_failures;
} RtTelemetryP18;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p18(
    void* engine, RtTelemetryP18* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P19 appends to the unchanged 1824-byte P18 prefix. Natural padding before
 * eqi_score; sizeof 2032. EQI is a heuristic research score, not a validated
 * clinical index. No-lesion measurement score is neutral, not lesion evidence. */
typedef struct RtTelemetryP19 {
    RtTelemetryP18 p18;
    uint64_t srtcp_protected_packets;
    uint64_t srtcp_auth_failures;
    int32_t gpu_preprocess_active;
    char gpu_adapter_name[128];
    double eqi_score;
    double eqi_stability_score;
    double eqi_coverage_score;
    double eqi_duration_score;
    double eqi_modality_score;
    double eqi_measurement_score;
    double eqi_effective_seconds;
} RtTelemetryP19;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p19(
    void* engine, RtTelemetryP19* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P20 appends to the complete 2032-byte P19 prefix. Nearest-rank P50/P95/P99
 * per row: decode, preprocess, infer, track, osd, encode, e2e (last 256 samples).
 * Empty stages report zero. Both labels are NUL terminated. sizeof 2272. */
typedef struct RtTelemetryP20 {
    RtTelemetryP19 p19;
    double latency_ms[7][3];
    char active_case_id[32];
    uint64_t total_cases_count;
    char gpu_transfer_mode[32];
} RtTelemetryP20;

/* P21, 2296 bytes. Session counters refer to published frames, including
 * predictions. detect_interval: 0 = motion-aware, 1..3 = fixed cadence. */
typedef struct RtTelemetryP21 {
    RtTelemetryP20 p20;
    uint64_t infer_skipped_frames;
    uint64_t track_feature_reused_frames;
    int32_t yuv_direct_preprocess_active;
    int32_t detect_interval;
} RtTelemetryP21;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p21(
    void* engine, RtTelemetryP21* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_detect_interval(void* engine, int32_t interval);

/* P22, 2328 bytes. Post-capture queue dwell is separate from the seven P20 rows. */
typedef struct RtTelemetryP22 {
    RtTelemetryP21 p21;
    double queue_wait_p50_ms;
    double queue_wait_p95_ms;
    uint64_t extrapolation_aborted_frames;
    int32_t ort_spinning_enabled;
} RtTelemetryP22;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p22(
    void* engine, RtTelemetryP22* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Same arguments as P6 plus the immutable ORT intra-op spin flag (0 or 1). */
RT_CORE_API void* RT_CORE_CALL rt_engine_create_p22(
    const char* model_path, int32_t width, int32_t height, int32_t capacity,
    int32_t render_annotations, const char* ep, int32_t gpu_id, int32_t io_binding,
    int32_t threads, const char* depth_model, int32_t ort_spin);

/* P23, 2360 bytes. The prefix retains the legacy float glare metric. */
typedef struct RtTelemetryP23 {
    RtTelemetryP22 p22;
    double glare_ratio;
    uint64_t artifact_suppressed_frames;
    uint64_t fec_recovered_packets;
    int32_t current_target_bitrate_kbps;
} RtTelemetryP23;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p23(
    void* engine, RtTelemetryP23* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. Kalman: 0 or 1 (default); FEC: 0 (default) or 2..32. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p23(
    void* engine, int32_t kalman_track, int32_t fec_group);

/* P24, 2384 bytes. Session counts reset on start. Blur is a subset of
 * P23 artifact suppressions; the remainder are glare-dominant frames. */
typedef struct RtTelemetryP24 {
    RtTelemetryP23 p23;
    int32_t fused_frontend_active;
    uint64_t gray_plane_reused_frames;
    uint64_t blur_suppressed_frames;
} RtTelemetryP24;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p24(
    void* engine, RtTelemetryP24* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. Select the fused (1, default) or legacy (0) front end. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p24(
    void* engine, int32_t fused_frontend);

/* P25, 2400 bytes. Output masks never modify the diagnostic inference view. */
enum { RT_PRIVACY_VIGNETTE, RT_PRIVACY_FROSTED, RT_PRIVACY_SOLID, RT_PRIVACY_OFF };
enum { RT_HUD_PRECISION, RT_HUD_CLASSIC };
typedef struct RtTelemetryP25 {
    RtTelemetryP24 p24;
    int32_t privacy_mask_mode;
    int32_t hud_style_mode;
    double privacy_masked_ratio; /* fraction of frame covered, including feather */
} RtTelemetryP25;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p25(
    void* engine, RtTelemetryP25* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Live update at the next frame boundary. -1 leaves that mode unchanged. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p25(
    void* engine, int32_t privacy_mode, int32_t hud_style);

/* P26, 2416 bytes. Layer flags are independent of server-side OSD burning. */
typedef struct RtTelemetryP26 {
    RtTelemetryP25 p25;
    int32_t hud_trail_active;
    int32_t hud_radar_active;
    int32_t active_track_trail_len;
} RtTelemetryP26;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p26(
    void* engine, RtTelemetryP26* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Next frame: -1 unchanged, 0 off, 1 on (default for both). */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p26(
    void* engine, int32_t hud_trail, int32_t hud_radar);

/* P27, 2456 bytes. Covariance describes the primary center before correction. */
typedef struct RtTelemetryP27 {
    RtTelemetryP26 p26;
    double kalman_cov_rx; /* major 1-sigma semiaxis in frame pixels, zero without a prediction */
    double kalman_cov_ry; /* minor 1-sigma semiaxis in frame pixels, zero without a prediction */
    double last_frame_infer_ms;
    double last_frame_track_ms;
    float kalman_cov_angle_rad; /* major-axis angle from +x in image coordinates */
    int32_t frame_infer_skipped; /* 1 when the detector was deliberately skipped */
} RtTelemetryP27;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p27(
    void* engine, RtTelemetryP27* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);

/* P28, 2488 bytes. Relative research trajectory, not a physical reconstruction. */
typedef struct RtTelemetryP28 {
    RtTelemetryP27 p27;
    double sweep_depth_mm; /* integrated speed estimate, nominal 50 mm FOV diagonal */
    double sweep_arc_length_px; /* sum of accepted, smoothed 2D step lengths */
    uint32_t uncovered_quadrant_mask; /* bits 0..3: superior, inferior, left, right below 35% session peak */
    float sweep_dx_px; /* current smoothed image-space step, zero without valid flow */
    float sweep_dy_px;
} RtTelemetryP28;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p28(
    void* engine, RtTelemetryP28* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);

/* P29, 2528 bytes. watchdog_state: 0 closed, 1 bypass, 2 half-open. */
typedef struct RtTelemetryP29 {
    RtTelemetryP28 p28;
    uint64_t hotpath_alloc_count;
    double peak_working_set_mb;
    int32_t watchdog_state;
    int32_t bypass_active;
    uint64_t watchdog_trip_count;
    uint64_t bypass_frames;
} RtTelemetryP29;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p29(
    void* engine, RtTelemetryP29* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_watchdog(void* engine, int32_t timeout_ms, int32_t stall_frames);

/* P30, 2560 bytes. Clinical safety and morphology are append-only P30 fields. */
typedef struct RtTelemetryP30 {
    RtTelemetryP29 p29;
    int32_t clinical_interlock_active;
    uint32_t audit_chain_length;
    double lesion_area_mm2;
    double lesion_irregularity_index;
    double lesion_diameter_mm;
} RtTelemetryP30;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p30(
    void* engine, RtTelemetryP30* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P31, 2576 bytes. VDI is a fraction in [0,1]. Missing ROI: -1 and 0 ms. */
typedef struct RtTelemetryP31 {
    RtTelemetryP30 p30;
    double vascular_density_index;
    double frangi_roi_ms;
} RtTelemetryP31;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p31(
    void* engine, RtTelemetryP31* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);

/* P32, 4032 bytes. Source pixels, px/s and source seconds since last observation.
 * IDs are local to the current case. Missing diameter = 0, VDI and BBPS = -1. */
#define RT_MAX_GHOSTS 16
typedef struct RtGhostAnchor {
    uint32_t unique_lesion_id;
    int32_t track_id;
    float x1, y1, x2, y2, vx, vy;
    double seconds_away, diameter_mm, vascular_density_index;
} RtGhostAnchor;

typedef struct RtLesionLink {
    int32_t track_id;
    uint32_t unique_lesion_id;
} RtLesionLink;

typedef struct RtLesionMemory {
    uint32_t ghost_count, link_count;
    RtGhostAnchor ghosts[RT_MAX_GHOSTS];
    RtLesionLink links[RT_MAX_TRACKS];
} RtLesionMemory;

typedef struct RtTelemetryP32 {
    RtTelemetryP31 p31;
    uint32_t unique_lesion_count, reid_recall_count;
    double bbps_score;
    uint32_t unique_lesion_id, low_cleanliness;
    double mucosa_visible_ratio, obscured_ratio;
    RtLesionMemory memory;
} RtTelemetryP32;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p32(
    void* engine, RtTelemetryP32* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P33, 4056 bytes. Live loopback listener and per-session TCP totals. */
typedef struct RtTelemetryP33 {
    RtTelemetryP32 p32;
    uint32_t igtl_connected_clients, igtl_port;
    uint64_t igtl_packets_sent, igtl_bytes_sent;
} RtTelemetryP33;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p33(
    void* engine, RtTelemetryP33* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P34, 4072 bytes. Normalized frame coordinates, top-left origin. */
typedef struct RtTelemetryP34 {
    RtTelemetryP33 p33;
    float lumen_center_x, lumen_center_y, lumen_confidence, optics_comp_ms;
} RtTelemetryP34;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p34(
    void* engine, RtTelemetryP34* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P35, 4088 bytes. Causal research phase, current gallery size, net source seconds. */
typedef struct RtTelemetryP35 {
    RtTelemetryP34 p34;
    int32_t workflow_phase;
    uint32_t autodoc_captured_count;
    double effective_withdrawal_sec;
} RtTelemetryP35;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p35(
    void* engine, RtTelemetryP35* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P36, 4112 bytes. Normalized tip and nominal plane distance use -1 for missing. */
typedef struct RtTelemetryP36 {
    RtTelemetryP35 p35;
    int32_t tool_present, tool_interaction_active;
    float tool_tip_x, tool_tip_y;
    double tool_lesion_distance_mm;
} RtTelemetryP36;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p36(
    void* engine, RtTelemetryP36* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P37, 4128 bytes. Research proxies. Class 0 means absent.
   Paris 1 = 0-Ip/Is, 2 = 0-IIa. NICE 1/2/3. */
typedef struct RtTelemetryP37 {
    RtTelemetryP36 p36;
    float lumen_coverage_pct;
    uint32_t lumen_keyframes_count;
    int32_t paris_class_code, nice_class_code;
} RtTelemetryP37;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p37(
    void* engine, RtTelemetryP37* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P38, 4144 bytes. Active and duration describe the published frame.
   A disabled or bypassed frame has zero modified pixels and zero cost. */
typedef struct RtTelemetryP38 {
    RtTelemetryP37 p37;
    int32_t specular_restore_active;
    uint32_t specular_restored_pixels;
    double specular_restore_ms;
} RtTelemetryP38;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p38(
    void* engine, RtTelemetryP38* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P39. Scores and half-widths use -1 for unavailable. Size tier 0 is missing. */
typedef struct RtTelemetryP39 {
    RtTelemetryP38 p38;
    float boundary_uncertainty_score;
    float contour_uncertainty_mm;
    int32_t size_risk_tier;
    int32_t boundary_reserved;
} RtTelemetryP39;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p39(
    void* engine, RtTelemetryP39* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P40, 4176 bytes. Frame-local gain, nominal transverse distance, cumulative counters. */
typedef struct RtTelemetryP40 {
    RtTelemetryP39 p39;
    float odom_lcc_gain;
    float odom_radial_offset_mm;
    uint32_t odom_damped_steps;
    uint32_t clinical_bundle_exports;
} RtTelemetryP40;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p40(
    void* engine, RtTelemetryP40* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* P41, 4192 bytes. Counts are observed targets and cumulative rescued target-frames. */
typedef struct RtTelemetryP41 {
    RtTelemetryP40 p40;
    int32_t safety_first_active;
    int32_t active_lesion_count;
    uint32_t small_lesion_rescued_count;
    uint32_t tracker_reserved;
} RtTelemetryP41;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p41(
    void* engine, RtTelemetryP41* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_safety_first(void* engine, int32_t enabled);

/* Paired control, configure before start. Both arms use photometric calibration. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_odom_damping(void* engine, int32_t enabled);
/* Owned by calling thread until its next bundle request. */
RT_CORE_API const uint8_t* RT_CORE_CALL rt_engine_get_clinical_bundle(void* engine, uint32_t* length);
/* Paired control. Default enabled, change only before start. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_boundary_adaptation(void* engine, int32_t enabled);
/* Default on. Frame-boundary update, accepts 0 or 1. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_specular_restore(void* engine, int32_t enabled);
/* Mt defaults on. Disable before start for a paired mosaic control. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_lumen_mt(void* engine, int32_t enabled);
/* Enabled by default. Stopped engines only, for paired replay. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_instrument_guard(void* engine, int32_t enabled);
/* JSON is borrowed until the next call on this thread. Reset preserves the phase clock. */
RT_CORE_API const char* RT_CORE_CALL rt_engine_get_photodoc_json(void* engine);
RT_CORE_API int32_t RT_CORE_CALL rt_engine_reset_photodoc(void* engine);
/* Frame-boundary update. Default off. Strength is finite in [0, 1]. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_optics(void* engine, int32_t enabled, float strength);
/* Before start. Library default 0 (off), -1 for an ephemeral port. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_igtl(void* engine, int32_t port);
/* Stopped only. Disabling recall preserves the same lock episode boundaries. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_polyp_memory(
    void* engine, int32_t enabled, int32_t lost_frames);

RT_CORE_API const char* RT_CORE_CALL rt_engine_get_chrome_trace_json(void* engine);

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p20(
    void* engine, RtTelemetryP20* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. Null path selects data/cases_catalog.jsonl; gpu_async is 0 or 1. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p20(
    void* engine, const char* case_store, int32_t gpu_async);
/* list/create/select, with empty value/note/case ID. HTTP status and UTF-8
 * JSON borrowed until the next call on this thread. */
RT_CORE_API const char* RT_CORE_CALL rt_cases_json(
    const char* case_store, const char* action, const char* value, int32_t* status);

/* Stopped only. auto can overlap planar GPU input with host inference;
 * masked/non-planar host input and unsupported hardware use CPU. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_gpu_preprocess(
    void* engine, const char* mode);

/* Stopped only. Empty disables SRTP; otherwise 30-byte hex or base64 key+salt.
 * Key provisioning and SDP confidentiality are the caller's responsibility. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_srtp(void* engine, const char* key);

/* Thread-safe, applied at the next frame boundary; mode auto|on|off. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_vascular_enhancement(
    void* engine, const char* mode);
/* master.m3u8, or [high/|low/]stream.m3u8, init.mp4, seg_<decimal>.m4s.
 * OK: available; ERR_STATE: not ready; ERR_ARGUMENT: invalid/missing segment.
 * Borrowed until the next HLS resource call (any name), restart or destroy.
 * Serialize resource retrieval and immediate copying across all consumers. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_get_hls_resource(
    void* engine, const char* name, RtPacketView* view);

#define RT_CONFIG_CONF_THRESHOLD 1u
#define RT_CONFIG_ABR_MIN_KBPS 2u
#define RT_CONFIG_ABR_MAX_KBPS 4u
#define RT_CONFIG_BURN_OSD 8u
#define RT_CONFIG_PIP_ENABLED 16u
/* Exact layout: uint32 mask @0, float confidence @4, four int32 @8/12/16/20;
 * sizeof 24. Unknown mask bits are rejected. Unselected fields are ignored.
 * ABR bounds: 64 <= min <= max <= 100000 kbps; confidence finite [0,1];
 * burn/PiP flags 0 or 1. Validation merges old values atomically before commit. */
typedef struct RtRuntimeConfig {
    uint32_t mask;
    float conf_threshold;
    int32_t abr_min_kbps;
    int32_t abr_max_kbps;
    int32_t burn_osd;
    int32_t pip_enabled;
} RtRuntimeConfig;

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p15(
    void* engine, RtTelemetryP15* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view);
/* Stopped only. Empty auth disables authentication; otherwise user:password.
 * Empty directory disables the bounded five-second-pre/two-second-post DVR. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p15(
    void* engine, const char* rtsp_auth, const char* clip_dir);
/* Thread-safe, all-or-nothing; snapshots are applied at frame boundaries. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_update_runtime_config(
    void* engine, const RtRuntimeConfig* config);
/* Queues a media-worker trigger, including while paused. Requires enabled DVR
 * and a started, nonterminal engine. Stop/EOF finalizes a partial post window. */
RT_CORE_API int32_t RT_CORE_CALL rt_engine_trigger_event_clip(void* engine);

#ifdef __cplusplus
}
#endif
