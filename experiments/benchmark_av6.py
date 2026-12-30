"""AV-6 paired native OSD, actual inference throughput, and UDP RTCP/ABR.

The default is the single formal 242-frame 102.mp4 experiment. --frames N scales
all three workloads down for targeted checks; short runs cannot establish full
ABR recovery. No browser, mock network, fabricated timings or historical timing
ratios are used. Temporary JSON/SDP, UDP sockets and receiver threads are owned
and cleaned by this invocation. Only objective JSON is archived.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import select
import socket
from statistics import fmean
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from engine.cpp_bridge import CppCoreEngine, RT_RC_ENDED
from experiments.run_ablation import percentile

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
PROBE = ROOT / "cpp_engine/build/av6_probe.exe"


def video_properties(video):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open local benchmark source")
        return (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        capture.release()


def native_probe(video, frames, path, extra=()):
    completed = subprocess.run(
        [str(PROBE), "--video", str(video), "--frames", str(frames), "--json", str(path), *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=max(30, frames * 2),
    )
    if completed.returncode:
        raise RuntimeError("av6_probe failed: " + completed.stderr[-3000:])
    return json.loads(path.read_text(encoding="utf-8"))


def inference_pass(video, model, frames, asynchronous):
    width, height, _ = video_properties(video)
    samples = []
    with CppCoreEngine(model, width, height, render_annotations=False, ep="cpu", threads=2,
                       burn_osd=True, pip_zoom=True, audio_source="synthetic", clock_domain="file",
                       stream_codec="h264", latency_target_ms=1000000.0) as core:
        core.configure_p13(simd_enabled=True, async_media=asynchronous, rtcp_port=0)
        core.start(video)
        started = time.perf_counter()
        step = core.step_async if asynchronous else core.step
        for index in range(frames):
            tick = time.perf_counter()
            if step() == RT_RC_ENDED:
                raise AssertionError("Inference source ended before requested frame count")
            step_ms = (time.perf_counter() - tick) * 1000
            frame = core.poll_latest_view()
            if frame is None or frame.frame_index != index:
                raise AssertionError("Every inference publication must be observed in source order")
            telemetry = core.telemetry()
            samples.append({"frame_index": index, "pts_us": int(telemetry.pts_us),
                            "step_ms": step_ms, "infer_ms": float(telemetry.last_infer_ms),
                            "osd_ms": float(telemetry.osd_compose_ms),
                            **core.av6_telemetry()})
        publication_ms = (time.perf_counter() - started) * 1000
        drain_started = time.perf_counter()
        core.stop()
        drain_ms = (time.perf_counter() - drain_started) * 1000
        core.poll_latest_view()  # Terminal poll refreshes finalized output counters.
        final = core.av6_telemetry()
        stream = core.stream_telemetry()
        if final["encode_queue_depth"] != 0:
            raise AssertionError("Stopped media worker did not drain its bounded pending queue")
        if stream["stream_codec_label"] not in {"h264_qsv", "libx264"}:
            raise AssertionError("Throughput comparison requires real H264, not JPEG fallback")
    step_times = [sample["step_ms"] for sample in samples]
    return {"async_media": asynchronous, "frames_inferred": frames, "publication_wall_ms": publication_ms,
            "drain_wall_ms": drain_ms, "drained_wall_ms": publication_ms + drain_ms,
            "inference_publication_fps": frames * 1000 / publication_ms,
            "drained_input_fps": frames * 1000 / (publication_ms + drain_ms),
            "step_mean_ms": fmean(step_times), "step_p95_ms": percentile(step_times, 95),
            "infer_mean_ms": fmean(sample["infer_ms"] for sample in samples),
            "queue_depth_peak_observed": max(sample["encode_queue_depth"] for sample in samples),
            "final_p13": final, "final_stream": stream, "samples": samples,
            "boundary": "Start/model construction excluded; actual decode, inference, tracking, output submission and Python polling included. Async publication excludes output drain, reported separately. Step times include observer scheduling."}


def receiver_report(sender_ssrc, highest, cumulative_lost, fraction, jitter, lsr, dlsr):
    """RFC3550 RR + SDES/CNAME, one actual receiver report block."""
    receiver_ssrc = 0x41563652
    block = (struct.pack("!I", sender_ssrc) + bytes([fraction]) +
             int(cumulative_lost).to_bytes(3, "big", signed=True) +
             struct.pack("!IIII", highest & 0xffffffff, jitter, lsr, dlsr))
    rr = struct.pack("!BBHI", 0x81, 201, 7, receiver_ssrc) + block
    cname = b"av6-local-receiver"
    chunk = struct.pack("!I", receiver_ssrc) + bytes([1, len(cname)]) + cname + b"\0"
    chunk += b"\0" * (-len(chunk) % 4)
    return rr + struct.pack("!BBH", 0x81, 202, len(chunk) // 4) + chunk


class RtcpReceiver:
    """Real UDP receiver with deterministic application-level packet impairment.

    Every twentieth packet group discards its first three packets during the
    first eight completed source AUs. RR loss is computed from actual accepted
    versus discarded packets, not injected telemetry. Later AUs accept all UDP
    packets. The distinction from physical network loss is retained in results.
    """
    def __enter__(self):
        self.sockets = []
        try:
            for _ in range(32):
                rtp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                rtp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                rtp.bind(("127.0.0.1", 0))
                port = rtp.getsockname()[1]
                rtcp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    rtcp.bind(("127.0.0.1", port + 1))
                except (OSError, OverflowError):
                    rtp.close()
                    rtcp.close()
                    continue
                self.sockets = [rtp, rtcp]
                break
            if not self.sockets:
                raise RuntimeError("Cannot reserve localhost RTP/RTCP pair")
            self.rtp, self.rtcp = self.sockets
            self.port = port
            self.stop_event = threading.Event()
            self.error = None
            self.sr, self.reports = [], []
            self.packets = self.discarded = self.bytes_received = self.au_count = 0
            self.first_sequence = self.highest = None
            self.unique = set()
            self.sender = None
            self.last_sr = self.last_sr_arrival = 0
            self.interval_expected = self.interval_lost = 0
            self.pending_report = False
            self.transit = None
            self.jitter = 0.0
            self.started = time.perf_counter()
            self.thread = threading.Thread(target=self._run, name="av6-rtcp-receiver", daemon=True)
            self.thread.start()
            return self
        except BaseException:
            for sock in self.sockets:
                sock.close()
            raise

    def __exit__(self, kind, value, traceback):
        self.stop_event.set()
        self.thread.join(timeout=3)
        for sock in self.sockets:
            sock.close()
        if self.thread.is_alive():
            raise RuntimeError("RTCP receiver failed to stop")
        if self.error is not None and kind is None:
            raise RuntimeError("RTCP receiver failed") from self.error

    def _send_report(self, now):
        if self.sender is None or not self.pending_report or not self.interval_expected:
            return
        fraction = min(255, self.interval_lost * 256 // self.interval_expected)
        dlsr = min(0xffffffff, int((now - self.last_sr_arrival) * 65536))
        packet = receiver_report(self.sender_ssrc, self.highest, self.discarded,
                                 fraction, round(self.jitter), self.last_sr, dlsr)
        self.rtcp.sendto(packet, self.sender)
        self.reports.append({"report_index": len(self.reports), "after_au": self.au_count,
                             "elapsed_ms": (now - self.started) * 1000,
                             "phase": "discard_15pct" if self.au_count <= 8 else "accept_all",
                             "expected_packets": self.interval_expected,
                             "discarded_packets": self.interval_lost,
                             "actual_loss_fraction": self.interval_lost / self.interval_expected,
                             "rr_fraction_lost_byte": fraction, "rr_fraction_lost": fraction / 256,
                             "rr_jitter_ms": round(self.jitter) / 90,
                             "extended_highest_sequence": self.highest, "cumulative_lost": self.discarded,
                             "lsr": self.last_sr, "dlsr": dlsr})
        self.interval_expected = self.interval_lost = 0
        self.pending_report = False

    def _rtp_packet(self, packet, now):
        if len(packet) < 12 or packet[0] != 0x80 or packet[1] & 127 != 96:
            raise AssertionError("Unexpected production RTP header")
        sequence, timestamp, ssrc = struct.unpack_from("!HII", packet, 2)
        if self.highest is None:
            extended = sequence
            self.first_sequence = sequence
            self.sender_ssrc = ssrc
        else:
            extended = self.highest + ((sequence - (self.highest & 65535) + 32768) % 65536 - 32768)
            if ssrc != self.sender_ssrc:
                raise AssertionError("Unexpected RTP SSRC change")
        if extended in self.unique:
            raise AssertionError("Duplicate local RTP datagram")
        self.unique.add(extended)
        self.highest = extended if self.highest is None else max(extended, self.highest)
        self.packets += 1
        self.bytes_received += len(packet)
        self.interval_expected += 1
        discard = self.au_count < 8 and (self.packets - 1) % 20 < 3
        if discard:
            self.discarded += 1
            self.interval_lost += 1
        else:
            # RFC3550 A.8 interarrival jitter, in the actual 90kHz RTP clock.
            transit = now * 90000 - timestamp
            if self.transit is not None:
                self.jitter += (abs(transit - self.transit) - self.jitter) / 16
            self.transit = transit
        if packet[1] & 128:
            self.au_count += 1
            self.pending_report = True
            self._send_report(now)

    def _rtcp_packet(self, packet, endpoint, now):
        offset = 0
        found_sr = None
        cname = False
        while offset < len(packet):
            if offset + 4 > len(packet):
                raise AssertionError("Truncated RTCP header")
            flags, kind, words = struct.unpack_from("!BBH", packet, offset)
            size = (words + 1) * 4
            if flags >> 6 != 2 or offset + size > len(packet):
                raise AssertionError("Invalid RTCP compound length/version")
            if kind == 200:
                if size != 28 or flags & 31:
                    raise AssertionError("Unexpected sender report block layout")
                ssrc, ntp_hi, ntp_lo, timestamp, count, octets = struct.unpack_from("!IIIIII", packet, offset + 4)
                if not count or not octets or not ntp_hi:
                    raise AssertionError("SR omitted real RTP counters/NTP mapping")
                found_sr = {"ssrc": ssrc, "ntp_seconds": ntp_hi, "ntp_fraction": ntp_lo,
                            "rtp_timestamp": timestamp, "packet_count": count,
                            "payload_octet_count": octets, "elapsed_ms": (now - self.started) * 1000}
                self.last_sr = ((ntp_hi & 65535) << 16) | (ntp_lo >> 16)
            elif kind == 202:
                cname = size >= 12 and packet[offset + 8] == 1 and packet[offset + 9] > 0
            offset += size
        if found_sr is None or not cname:
            raise AssertionError("Expected compound SR + SDES/CNAME")
        self.sender = endpoint
        self.last_sr_arrival = now
        self.sr.append(found_sr)
        if self.pending_report:
            self._send_report(now)

    def _run(self):
        try:
            while not self.stop_event.is_set():
                readable, _, _ = select.select(self.sockets, [], [], .02)
                for sock in readable:
                    packet, endpoint = sock.recvfrom(65536)
                    now = time.perf_counter()
                    if sock is self.rtp:
                        self._rtp_packet(packet, now)
                    else:
                        self._rtcp_packet(packet, endpoint, now)
        except BaseException as error:
            self.error = error


@contextmanager
def reserve_local_udp_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", 0))
        yield sock
    finally:
        sock.close()


def rtcp_pass(video, frames, directory):
    with RtcpReceiver() as receiver:
        with reserve_local_udp_port() as reservation:
            port = reservation.getsockname()[1]
            reservation.close()  # Native sender owns this distinct local bind.
            native = native_probe(video, frames, directory / "rtcp.json",
                                  ("--rtp-dst", f"127.0.0.1:{receiver.port}", "--rtcp-port", str(port)))
    timeline = native["timeline"]
    targets = [sample["abr_target_bitrate_kbps"] for sample in timeline]
    minimum = min(targets)
    minimum_index = targets.index(minimum)
    recovered = minimum < 1200 and any(target > minimum for target in targets[minimum_index + 1:])
    fully_recovered = minimum < 1200 and targets[-1] == 1200
    last = timeline[-1]
    actual_missing = last["rtp_packets_sent"] - receiver.packets
    high = [report for report in receiver.reports if report["phase"] == "discard_15pct"]
    high_expected = sum(report["expected_packets"] for report in high)
    high_discarded = sum(report["discarded_packets"] for report in high)
    return {**native, "sender_reports_received": len(receiver.sr), "sender_reports": receiver.sr,
            "receiver_reports_sent": len(receiver.reports), "receiver_reports": receiver.reports,
            "udp_packets_received": receiver.packets, "udp_bytes_received": receiver.bytes_received,
            "physical_udp_missing_packets": actual_missing,
            "application_discarded_packets": receiver.discarded,
            "impaired_phase_loss_pct": 100 * high_discarded / high_expected if high_expected else None,
            "minimum_target_kbps": minimum, "loss_triggered_down": minimum < 1200,
            "zero_loss_triggered_up": recovered, "fully_recovered_to_1200": fully_recovered,
            "all_sent_rr_consumed": last["rtcp_rr_received"] == len(receiver.reports),
            "boundary": "Actual localhost UDP SR/RR and production ABR/encoder. First eight AUs intentionally discard three of each twenty arriving RTP datagrams at receiver; all subsequent datagrams accepted. RR reports observed fraction and interarrival jitter. This is application-level controlled impairment, not physical network loss or remote capacity."}


def checks(result):
    osd, inference, rtcp = result["osd"], result["inference"], result["rtcp"]
    complete = result["requested_frames"] == 242
    return {"osd_exact_pixels": osd["different_pixels"] == 0,
            "osd_max_channel_error_at_most_1": osd["max_channel_error"] <= 1,
            "osd_mean_under_1ms": osd["simd_mean_ms"] < 1 if complete else None,
            "osd_simd_active": bool(osd["simd_active"]),
            "osd_pip_visible_every_frame": osd["pip_visible_frames"] == result["requested_frames"],
            "inference_all_frames_both_modes": all(run["frames_inferred"] == result["requested_frames"] for run in inference.values()),
            "actual_sr_rr_exchange": rtcp["sender_reports_received"] > 0 and rtcp["timeline"][-1]["rtcp_rr_received"] > 0,
            "udp_no_unintentional_loss": rtcp["physical_udp_missing_packets"] == 0,
            "all_receiver_reports_consumed": rtcp["all_sent_rr_consumed"],
            "full_down_up_timeline": (rtcp["loss_triggered_down"] and rtcp["zero_loss_triggered_up"] and rtcp["fully_recovered_to_1200"]) if complete else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--frames", type=int, default=242, help="1..242; short targeted measurement, not full acceptance")
    parser.add_argument("--publish", action="store_true", help="Merge this completed formal archive into CSV/README/report")
    args = parser.parse_args()
    _, _, available = video_properties(args.video)
    if not 1 <= args.frames <= min(242, available):
        parser.error("--frames must be 1..min(242, source frame count)")
    if not PROBE.is_file():
        parser.error("Build the Release av6_probe target first")
    if args.publish and (args.frames != 242 or args.video.resolve() != VIDEO.resolve()):
        parser.error("--publish requires the formal 242-frame default source")
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="av6_") as temporary:
        directory = Path(temporary)
        osd = native_probe(args.video, args.frames, directory / "osd.json")
        sync = inference_pass(args.video, args.model, args.frames, False)
        asynchronous = inference_pass(args.video, args.model, args.frames, True)
        rtcp = rtcp_pass(args.video, args.frames, directory)
        result = {"schema_version": 1, "experiment": "av6", "utc": datetime.now(timezone.utc).isoformat(),
                  "source_clip": "102" if args.video.resolve() == VIDEO.resolve() else "custom local source",
                  "requested_frames": args.frames, "osd": osd,
                  "inference": {"sync": sync, "async": asynchronous}, "rtcp": rtcp,
                  "inference_publication_speedup": asynchronous["inference_publication_fps"] / sync["inference_publication_fps"],
                  "drained_input_speedup": asynchronous["drained_input_fps"] / sync["drained_input_fps"],
                  "limitations": [
                      "One alternating scalar/SIMD paired OSD pass on real decoded BGR with explicit diagnostic tracks/telemetry, not detector prediction quality. Full HUD, contour, radar, output clone and actual visible PiP included; cache construction included, no warmup subtraction.",
                      "Sync then async real CPU QDQ inference, two ORT threads, HUD/PiP and H264; one sequential pass each, not repeated controlled statistical evidence. Engine startup/model load excluded.",
                      "Inference publication FPS is not delivered encode FPS; async bounded queue can overwrite media. Drain wall, queue depth, discarded frames and final stream telemetry are retained separately.",
                      "RTCP pass uses actual production H264 encoder/UDP streamer, independent from inference throughput. Receiver application discard is intentional, physical UDP loss is counted separately; RR fractions quantized to 1/256.",
                      "Local workstation experiment only, no WAN congestion-control, hospital network, clinical validity or real-time deadline guarantee.",
                  ]}
        result["checks"] = checks(result)
    # Existing AV1-AV5 convention stores timestamped objective archives directly
    # in experiments/. Honor a results/ convention if one already exists.
    archive_dir = ROOT / "experiments/results"
    if not archive_dir.is_dir():
        archive_dir = ROOT / "experiments"
    archive = archive_dir / ("av6_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with archive.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    failed = [name for name, ok in result["checks"].items() if ok is False]
    if args.publish and not failed:
        from experiments.run_ablation import refresh_av6
        refresh_av6(archive)
    brief = {"archive": archive.relative_to(ROOT).as_posix(), "checks": result["checks"],
             "osd": {key: value for key, value in osd.items() if key != "samples"},
             "inference": {name: {key: value for key, value in run.items() if key != "samples"}
                           for name, run in result["inference"].items()},
             "inference_publication_speedup": result["inference_publication_speedup"],
             "drained_input_speedup": result["drained_input_speedup"],
             "rtcp": {key: value for key, value in rtcp.items() if key not in {"timeline", "receiver_reports", "sender_reports"}}}
    print(json.dumps(brief, indent=2, allow_nan=False))
    if failed:
        raise SystemExit("AV6 observations failed acceptance (archive retained): " + ", ".join(failed))


if __name__ == "__main__":
    main()
