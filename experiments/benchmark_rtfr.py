"""Compare right-frame serialization on the same decoded 102.mp4 frames."""

import base64
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from statistics import fmean, median

import cv2
import numpy as np
from websockets.sync.client import connect
from websockets.sync.server import serve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import CppCoreEngine, RT_RC_ENDED

RUNS = 3
WARMUP = 10
QUALITY = 75


class MeteredSocket(socket.socket):
    received = 0

    def recv(self, *args):
        data = super().recv(*args)
        self.received += len(data)
        return data


def websocket_bytes(pairs):
    """Count server-to-client bytes including WS framing, after the handshake."""
    def echo(ws):
        for message in ws:
            ws.send(message)

    totals = [0, 0]
    with serve(echo, "127.0.0.1", 0, compression=None) as server, MeteredSocket() as sock:
        address = server.socket.getsockname()
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        sock.connect(address)
        with connect(f"ws://127.0.0.1:{address[1]}", sock=sock, compression=None) as ws:
            for pair in pairs:
                for i, message in enumerate(pair):
                    before = sock.received
                    ws.send(message)
                    if ws.recv(timeout=5) != message:
                        raise RuntimeError("WebSocket message mismatch")
                    totals[i] += sock.received - before
    thread.join()
    return [total / len(pairs) for total in totals]


def measure_run(video, model):
    samples = []
    pairs = []
    with CppCoreEngine(model, 560, 480, render_annotations=False, jpeg_quality=QUALITY) as core:
        core.start(video)
        while core.step() != RT_RC_ENDED:
            packet = core.poll_latest_packet()
            view = core.poll_latest_view()
            magic, length = struct.unpack_from("<4sI", packet)
            header = json.loads(bytes(packet[8 : 8 + length]))
            jpeg = packet[8 + length :]
            if magic != b"RTFR" or header["frame_index"] != view.frame_index:
                raise RuntimeError("unpaired packet and frame")
            if len(jpeg) != header["payload_bytes"]:
                raise RuntimeError("invalid JPEG length")
            frame = np.frombuffer(view.readonly_bytes(), dtype=np.uint8).reshape(480, 560, 3)
            start = time.perf_counter_ns()
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            jpeg_ms = (time.perf_counter_ns() - start) / 1e6
            if not ok:
                raise RuntimeError("Python JPEG encode failed")
            text = base64.b64encode(encoded.tobytes()).decode("ascii")
            message = json.dumps(
                {**header, "jpeg_base64": text}, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if view.frame_index >= WARMUP:
                samples.append((elapsed, header["pack_ms"], jpeg_ms, header["telemetry"]["jpeg_ms"],
                                len(encoded), len(jpeg), encoded.tobytes() == jpeg))
                # Replay separately; the next poll may reuse this native buffer.
                pairs.append((message.decode("utf-8"), bytes(packet)))
        print(f"{core.active_ep} samples={len(samples)} "
              f"Python={fmean(s[0] for s in samples):.3f} ms C++={fmean(s[1] for s in samples):.3f} ms")
    return samples, pairs


def measure():
    video = ROOT / "data/test_videos/102.mp4"
    model = ROOT / "models/polyp_best_int8_qdq.onnx"
    if not model.is_file():
        model = ROOT / "models/polyp_best.onnx"
    cv2.setNumThreads(1)
    print(video.name, model.name, f"Q={QUALITY} warmup={WARMUP} runs={RUNS}")
    samples, pairs = [], []
    for _ in range(RUNS):
        run, messages = measure_run(video, model)
        samples.extend(run)
        pairs.extend(messages)
    py, cpp, py_encode, cpp_encode, py_jpeg, cpp_jpeg, identical = zip(*samples)
    py_ws, cpp_ws = websocket_bytes(pairs)
    py_size = fmean(len(text.encode("utf-8")) for text, _ in pairs)
    cpp_size = fmean(len(packet) for _, packet in pairs)
    print(f"samples={len(samples)} identical_jpeg={sum(identical)} Python OpenCV={cv2.__version__}")
    print("Method                     Mean ms  Median ms  JPEG ms  Other ms    JPEG B  Message B      WS B    WS KB")
    for name, times, encode, images, size, wire in (
        ("Python JPEG + Base64 JSON", py, py_encode, py_jpeg, py_size, py_ws),
        ("C++ JPEG + RTFR", cpp, cpp_encode, cpp_jpeg, cpp_size, cpp_ws),
    ):
        print(f"{name:<25} {fmean(times):8.3f} {median(times):10.3f} {fmean(encode):8.3f} "
              f"{fmean(times) - fmean(encode):9.3f} {fmean(images):9.1f} {size:10.1f} "
              f"{wire:9.1f} {wire / 1000:8.3f}")
    print(f"time change={(fmean(cpp) / fmean(py) - 1) * 100:+.2f}% "
          f"message change={(cpp_size / py_size - 1) * 100:+.2f}% "
          f"WS change={(cpp_ws / py_ws - 1) * 100:+.2f}%")


if __name__ == "__main__":
    measure()
