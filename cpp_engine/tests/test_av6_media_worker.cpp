#include "media_output_worker.hpp"
#include "lockfree_ring.hpp"
#include "rt_c_api.h"
#include "../src/frame_packet.hpp"
#include <cstddef>

#include <atomic>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
void test_av6_media_worker() {
    static_assert(sizeof(RtTelemetryP12) == 1080 && sizeof(RtTelemetryP13) == 1136);
    static_assert(offsetof(RtTelemetryP13, osd_simd_active) == sizeof(RtTelemetryP12));
    require(rt_engine_configure_p13(nullptr, 1, 1, 0) == RT_RC_ERR_ARGUMENT, "P13 configuration rejects null engine");
    require(rt_engine_poll_latest_view_p13(nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr) == RT_RC_ERR_ARGUMENT,
            "P13 polling rejects null buffers");
    RtTelemetryP13 state{};
    state.osd_simd_active = 1;
    state.abr_target_bitrate_kbps = 750;
    state.rtcp_fraction_lost = 0.15;
    state.rtcp_jitter_ms = 12.5;
    state.rtcp_rr_received = 7;
    state.encode_queue_depth = 2;
    state.encode_dropped_frames = 9;
    state.async_encode_ms = 3.25;
    rt::FramePacket packet;
    packet.pack(state, {}, {}, "CPU", false, 0, {}, 0);
    const auto metadata = packet.metadata_json();
    require(metadata.find("\"abr_target_bitrate_kbps\":750") != std::string::npos &&
            metadata.find("\"encode_dropped_frames\":9") != std::string::npos &&
            metadata.find("\"rtcp_rr_received\":7") != std::string::npos,
            "P13 packet must carry actual congestion and queue observations");
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    std::vector<int> seen;
    const auto producer = std::this_thread::get_id();
    std::thread::id consumer;
    rt::MediaOutputWorker worker;
    worker.submit([&] { consumer = std::this_thread::get_id(); entered.set_value(); released.wait(); seen.push_back(0); });
    entered.get_future().wait();
    for (int i = 1; i <= 20; ++i) worker.submit([&, i] { seen.push_back(i); });
    const auto pending = worker.stats();
    release.set_value();
    worker.close();
    require(pending.queue_depth == rt::MediaOutputWorker::capacity, "media queue must stay bounded while encoder stalls");
    require(pending.dropped_frames == 16, "media overload must replace oldest pending frames");
    worker.rethrow_if_failed();
    require(consumer != producer, "encoding must execute independently of producer");
    require(seen == std::vector<int>({0, 17, 18, 19, 20}), "close must drain retained frames in order, preserving newest under overload");
    const auto final = worker.stats();
    require(final.queue_depth == 0 && final.completed == 5, "media shutdown must finish admitted retained work");
    require(!worker.submit([] {}), "closed worker rejects admission");
    rt::MediaOutputWorker errors;
    errors.submit([] { throw std::runtime_error("injected encoder failure"); });
    bool raised = false;
    try { errors.drain(); } catch (const std::runtime_error&) { raised = true; }
    require(raised, "encoder errors must be observable by producer");
    errors.close();
    rt::LockFreeSpscRing<int, 2> ring;
    ring.publish(1);
    ring.publish(2);
    ring.close();
    require(ring.publish(3) == 3, "closed frame ring must return unadmitted storage");
    const auto tail = ring.wait_acquire_latest();
    require(tail.value == 2 && tail.skipped_count == 1 && tail.skipped[0] == 1,
            "close must retain the final frame and return skipped storage");
    ring.release();
    require(!ring.wait_acquire_latest().value && ring.published_count() == 2 && ring.acquired_count() == 1,
            "skipped frames must not be counted as acquired frames");

    std::promise<void> started, resume;
    auto proceed = resume.get_future();
    rt::MediaOutputWorker stopping;
    bool finalized = false;
    stopping.submit([&] { started.set_value(); proceed.wait(); stopping.close(); });
    started.get_future().wait();
    stopping.submit([&] { finalized = true; });
    resume.set_value();
    stopping.close();
    stopping.rethrow_if_failed();
    require(finalized && stopping.stats().completed == 2, "callback stop must not self-join or abandon retained work");

    std::promise<void> idle_started, fail_idle;
    auto fail = fail_idle.get_future();
    rt::MediaOutputWorker polling([&] {
        idle_started.set_value();
        fail.wait();
        throw std::runtime_error("poll failed");
    });
    idle_started.get_future().wait();
    bool delivered_after_error = false;
    polling.submit([&] { delivered_after_error = true; });
    fail_idle.set_value();
    polling.close();
    raised = false;
    try { polling.rethrow_if_failed(); } catch (const std::runtime_error&) { raised = true; }
    require(raised && delivered_after_error, "idle failure must remain observable without discarding admitted work");
    rt::MediaOutputWorker ordered;
    int completed = 0;
    for (int i = 0; i < 12; ++i) { ordered.submit([&] { ++completed; }); ordered.drain(); }
    require(completed == 12 && ordered.stats().dropped_frames == 0, "synchronous compatibility must not drop frames");
    rt::MediaOutputWorker concurrent;
    std::vector<int> delivered;
    for (int i = 0; i < 1000; ++i) concurrent.submit([&, i] { delivered.push_back(i); });
    concurrent.close();
    concurrent.rethrow_if_failed();
    const auto counted = concurrent.stats();
    require(counted.completed + counted.dropped_frames == 1000 && counted.queue_depth == 0,
            "concurrent replacement must account for every admission exactly once");
    require(!delivered.empty() && delivered.back() == 999,
            "overload must retain the newest submitted frame through shutdown");
    for (std::size_t i = 1; i < delivered.size(); ++i)
        require(delivered[i] > delivered[i - 1], "media output must preserve frame ordering");
}
