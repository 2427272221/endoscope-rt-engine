"""Paired AV-3 H.264/SEI versus H.264/SEI/AAC replay benchmark.

The native probe decodes each source frame once and uses identical BGR/metadata
and diagnostic mono PCM in both runs. Offsets are source-media/sample-clock
observations, not wall-clock or hardware-drift evidence. Temporary media and
native output are removed; the timestamped archive contains whitelisted fields.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "cpp_engine/build"
PROBE = BUILD / "av3_probe.exe"
VIDEO = ROOT / "data/test_videos/102.mp4"
VIDEO_BACKENDS = frozenset(("h264_nvenc", "h264_qsv", "h264_amf", "libx264"))
AUDIO_BACKENDS = frozenset(("aac",))


def native_probe(directory, video=VIDEO, limit=242, *, probe=PROBE,
                 gap_frame=None, empty_pcm=False, audio_delay_us=0, overlap_frame=None):
    directory = Path(directory)
    output = directory / "av3.json"
    baseline = directory / "video_only.mp4"
    dual = directory / "dual.mp4"
    command = [probe, "--video", video, "--video-only", baseline, "--dual", dual,
               "--json", output, "--limit", limit]
    if gap_frame is not None:
        command += ["--gap-frame", gap_frame]
    if empty_pcm:
        command += ["--empty-pcm"]
    if audio_delay_us:
        command += ["--audio-delay-us", audio_delay_us]
    if overlap_frame is not None:
        command += ["--overlap-frame", overlap_frame]
    result = subprocess.run(list(map(str, command)), cwd=ROOT, capture_output=True,
                            timeout=180)
    if result.returncode:
        # Never archive native diagnostics, absolute input paths or device logs.
        raise RuntimeError(f"AV-3 native probe failed (exit {result.returncode})")
    return json.loads(output.read_text(encoding="utf8")), baseline, dual


def _number(value, *, minimum=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Probe supplied a nonfinite or nonnumeric observation")
    if integer and (not isinstance(value, int) or value < 0):
        raise ValueError("Probe supplied an invalid count")
    if minimum is not None and value < minimum:
        raise ValueError("Probe supplied an out-of-range observation")
    return value


def _percentile(values, quantile=.95):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot summarize an empty observation set")
    at = (len(ordered) - 1) * quantile
    lower = math.floor(at)
    upper = math.ceil(at)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (at - lower)


def _timing(values):
    return {"mean_ms": fmean(values), "p95_abs_ms": _percentile([abs(v) for v in values]),
            "max_abs_ms": max(abs(v) for v in values)}


def analyze(raw, expected_frames, *, expect_silence=False):
    """Validate the native observations and discard all unapproved input keys."""
    frames = _number(raw["frames"], integer=True)
    if raw["schema_version"] != 1 or frames != expected_frames or not 1 <= frames <= 242:
        raise AssertionError("Probe frame count/schema does not match the bounded request")
    if raw["sample_rate"] != 48000:
        raise AssertionError("Probe audio is not 48 kHz")
    result = {"schema_version": 1, "frames": frames,
              "width": _number(raw["width"], minimum=2, integer=True),
              "height": _number(raw["height"], minimum=2, integer=True),
              "fps": _number(raw["fps"], minimum=.001), "sample_rate": 48000}
    count_fields = ("bytes", "video_frames", "audio_packets", "pcm_samples", "padding_samples",
                    "decoded_audio_samples", "timeline_audio_samples", "sei_matches", "gap_samples", "overlap_samples")
    for label in ("video_only", "dual"):
        source = raw[label]
        entry = {key: _number(source[key], integer=True) for key in count_fields}
        entry.update({key: _number(source[key], minimum=0)
                      for key in ("wall_ms", "video_encode_ms", "audio_encode_ms", "cue_energy")})
        entry["first_audio_pts_us"] = _number(source["first_audio_pts_us"])
        if source["video_backend"] not in VIDEO_BACKENDS:
            raise ValueError("Unknown video backend label")
        entry["video_backend"] = source["video_backend"]
        if source["audio_backend"] not in (AUDIO_BACKENDS if label == "dual" else ("",)):
            raise ValueError("Unexpected audio backend label")
        entry["audio_backend"] = source["audio_backend"]
        if entry["bytes"] <= 0 or entry["video_frames"] != frames or entry["sei_matches"] != frames:
            raise AssertionError("Incomplete video/SEI round trip")
        result[label] = entry
    baseline, dual = result["video_only"], result["dual"]
    if any(baseline[key] for key in ("audio_packets", "pcm_samples", "decoded_audio_samples",
                                     "timeline_audio_samples", "padding_samples")):
        raise AssertionError("Explicit video-only mode produced audio")
    if dual["audio_packets"] <= 0 or dual["pcm_samples"] <= 0:
        raise AssertionError("Dual mode produced no audio")
    if dual["timeline_audio_samples"] != dual["pcm_samples"]:
        raise AssertionError("AAC decode does not cover the admitted PCM timeline")
    if not dual["pcm_samples"] <= dual["decoded_audio_samples"] <= dual["pcm_samples"] + 3072:
        raise AssertionError("AAC decoded count exceeds priming/padding allowance")
    if dual["padding_samples"] >= 1024 or (dual["pcm_samples"] + dual["padding_samples"]) % 1024:
        raise AssertionError("Partial AAC tail was not accounted for")
    source_energy = _number(raw["source_pcm_energy"], minimum=0)
    result["source_pcm_energy"] = source_energy
    result["gap_silence_energy"] = _number(raw["gap_silence_energy"], minimum=0)
    if result["gap_silence_energy"] >= .01:
        raise AssertionError("Discontinuity gap contains unexpected decoded audio")
    if expect_silence:
        if source_energy > 1e-6 or dual["cue_energy"] > 1e-6:
            raise AssertionError("Compatibility silence contains unexpected signal")
    elif source_energy <= .1 or dual["cue_energy"] <= .1:
        raise AssertionError("PCM/AAC diagnostic cue energy disappeared")
    samples = []
    previous = -1
    for index, sample in enumerate(raw["samples"]):
        frame_index = _number(sample["frame_index"], integer=True)
        video_pts = _number(sample["video_pts_us"], integer=True)
        audio_pts = _number(sample["audio_pts_us"], integer=True)
        offset = _number(sample["offset_ms"])
        if frame_index != index or video_pts <= previous or abs(offset - (video_pts - audio_pts) / 1000) > 1e-8:
            raise AssertionError("Sample-clock offset observation does not match its source timestamps")
        state = _number(sample["av_sync_state"], integer=True)
        expected_state = 3 if offset > 20 else 2 if offset < -20 else 1
        if state != expected_state:
            raise AssertionError("Observed sync state does not match production controller thresholds")
        if samples and audio_pts <= samples[-1]["audio_pts_us"]:
            raise AssertionError("Observed production audio sample clock is not increasing")
        previous = video_pts
        samples.append({"frame_index": frame_index, "video_pts_us": video_pts,
                        "audio_pts_us": audio_pts, "offset_ms": offset, "av_sync_state": state,
                        "sync_corrections": _number(sample["sync_corrections"], integer=True),
                        "audio_rms_dbfs": _number(sample["audio_rms_dbfs"]),
                        "acoustic_alerts_played": _number(sample["acoustic_alerts_played"], integer=True),
                        "voice_markers_count": _number(sample["voice_markers_count"], integer=True)})
    if len(samples) != frames:
        raise AssertionError("Missing sample-clock observations")
    result["samples"] = samples
    result["offset"] = _timing([sample["offset_ms"] for sample in samples])
    responses = [_number(value) for value in raw["cue_response_ms"]]
    if not expect_silence and (not responses or max(abs(v) for v in responses) > 90):
        raise AssertionError("Decoded AAC cue response is missing or outside its media-time window")
    if expect_silence and responses:
        raise AssertionError("Silence must not report diagnostic cues")
    result["cue_response_ms"] = responses
    result["cue_response"] = _timing(responses) if responses else None
    aac_responses = [_number(value) for value in raw["aac_cue_response_ms"]]
    if len(aac_responses) != len(responses) or any(abs(value) > 90 for value in aac_responses):
        raise AssertionError("AAC cue response observations are missing or outside their media-time window")
    result["aac_cue_response_ms"] = aac_responses
    result["aac_cue_response"] = _timing(aac_responses) if aac_responses else None
    result["tail_cut"] = {key: _number(raw["tail_cut"][key], minimum=1, integer=True)
                          for key in ("removed_bytes", "video_frames", "decoded_audio_samples")}
    if result["tail_cut"]["video_frames"] > frames:
        raise AssertionError("Tail-cut decode unexpectedly gained video frames")
    result["size_overhead_bytes"] = dual["bytes"] - baseline["bytes"]
    result["size_overhead_pct"] = 100 * (dual["bytes"] / baseline["bytes"] - 1)
    result["wall_overhead_ms"] = dual["wall_ms"] - baseline["wall_ms"]
    result["wall_overhead_pct"] = 100 * (dual["wall_ms"] / baseline["wall_ms"] - 1) if baseline["wall_ms"] else 0
    result.update({"audio_backend_label": "synthetic", "audio_encoder_backend": dual["audio_backend"],
                   "audio_sample_rate": 48000, "audio_samples": dual["pcm_samples"],
                   "audio_padding_samples": dual["padding_samples"], "audio_packets": dual["audio_packets"],
                   "audio_decoded_samples": dual["decoded_audio_samples"],
                   "audio_encode_ms": dual["audio_encode_ms"],
                   "av_sync_offset_mean_ms": result["offset"]["mean_ms"],
                   "av_sync_abs_p95_ms": result["offset"]["p95_abs_ms"],
                   "av_sync_abs_max_ms": result["offset"]["max_abs_ms"],
                   "cue_response_latency_ms": fmean(responses) if responses else 0,
                   "acoustic_alerts_played": samples[-1]["acoustic_alerts_played"],
                   "voice_markers_count": samples[-1]["voice_markers_count"],
                   "record_size_delta_bytes": result["size_overhead_bytes"],
                   "record_size_delta_pct": result["size_overhead_pct"], "mux_wall_ms": dual["wall_ms"]})
    result["timing_boundary"] = "sequential paired recorder open/admission/encode/mux/flush/close; excludes source decode and cue generation"
    result["offset_boundary"] = "AvSyncController video-minus-audio offset from AudioEngine synthetic 48k sample clock versus source-media PTS; not wall-clock pacing or hardware drift"
    result["metadata_boundary"] = "deterministic diagnostic frame IDs/PTS/boxes, byte-exact through SEI; not detector or lesion output"
    result["cue_boundary"] = "production AudioEngine cue first generated nonzero sample minus event PTS; muted twin cancels synthetic capture; separate AAC onset includes pre-echo"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--probe", type=Path, default=PROBE)
    parser.add_argument("--limit", type=int, default=242, choices=range(1, 243), metavar="1..242")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="av3_") as temporary:
        raw, _, _ = native_probe(Path(temporary), args.video, args.limit, probe=args.probe)
        result = analyze(raw, args.limit)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "experiments" / f"av3_{timestamp}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"archive": output.name,
                      **{key: value for key, value in result.items() if key not in ("samples", "cue_response_ms", "aac_cue_response_ms")}},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
