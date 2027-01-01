"""AV-22：同一输入分别测量强制回退、常规内存池和受控推理阻塞。"""
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from websockets.sync.client import connect
from experiments.benchmark_av1 import CLI, VIDEO, child, free_port, wait_http

BASE = '7bf437e6f4dce55bc250e06c7ba8d90e6bdce228'
MODEL = ROOT / 'models/polyp_best_int8_qdq.onnx'
FRAMES = 242
STEADY_TIMEOUT_MS = 5000
FAULT_TIMEOUT_MS = 150
STALL_FRAME = 4
ARMS = ('heap-control', 'arena', 'stall')
STAGES = ('Decode', 'Preprocess', 'Infer', 'Track', 'OSD', 'Encode')


def measure_reuse(folder):
    # Measure the original slot's allocator, not a simulated heap-per-frame baseline.
    header = subprocess.check_output(['git', 'show', BASE + ':cpp_engine/include/aligned_arena.hpp'], cwd=ROOT)
    (folder / 'aligned_arena.hpp').write_bytes(header)
    vswhere = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    vs = subprocess.check_output([vswhere, '-latest', '-products', '*', '-requires',
                                  'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property',
                                  'installationPath', '-utf8']).decode('utf-8').strip()
    vcvars = Path(vs) / 'VC/Auxiliary/Build/vcvars64.bat'
    source = ROOT / 'experiments/av22_reuse_probe.cpp'
    command = (f'call "{vcvars}" >nul && cl /nologo /std:c++20 /O2 /EHsc /utf-8 /W4 /WX /I. '
               f'"{source}" /Fe:reuse.exe')
    subprocess.run(command, shell=True, cwd=folder, check=True, timeout=90)
    result = json.loads(subprocess.check_output([folder / 'reuse.exe'], cwd=folder, timeout=20))
    return dict(commit=BASE, **result)


def check_endpoint(folder):
    port = free_port()
    origin = f'http://127.0.0.1:{port}'
    args = [CLI, '--serve', '--port', port, '--web-dir', 'web', '--model', MODEL, '--ep', 'cpu',
            '--threads', 2, '--burn-osd', 'on', '--case-store', folder / 'cases.jsonl',
            '--clip-dir', folder / 'clips', '--watchdog-timeout-ms', 1000]
    with child(args) as service:
        path = origin + '/api/trace/chrome'
        if json.loads(wait_http(path, service)) != {'traceEvents': []}:
            raise ValueError('空闲追踪格式不正确')
        with connect(f'ws://127.0.0.1:{port}/ws/compare', compression=None, close_timeout=2) as ws:
            ws.send(json.dumps(dict(type='start', video=VIDEO.name)))
            for _ in range(20):
                message = ws.recv(timeout=20)
                if isinstance(message, bytes):
                    break
                if json.loads(message).get('type') == 'error':
                    raise ValueError(message)
            else:
                raise ValueError('未收到原生帧包')
            events = json.loads(wait_http(path, service))['traceEvents']
    spans = [e for e in events if e['ph'] == 'X']
    if not all(e['ts'] > 0 and e['pid'] > 0 and e['tid'] > 0 and e['dur'] >= 0 for e in spans):
        raise ValueError('HTTP 追踪元数据无效')
    return dict(events=len(events), stages=sorted({e['name'] for e in spans}))


def check_cycles(changes):
    # 同一帧可能先探测再重新开路，导出顺序按阶段编号而非时间排列。
    state = 'CLOSED'
    opened = None
    trips = 0
    for event in changes:
        name, ts = event['name'], event['ts']
        if name == 'OPEN_BYPASS' and state in ('CLOSED', 'HALF_OPEN'):
            opened = ts
            trips += 1
        elif name == 'HALF_OPEN' and state == 'OPEN_BYPASS':
            if ts - opened < 499999:
                raise ValueError('未达到冷却时间就开始探测')
        elif name != 'CLOSED' or state != 'HALF_OPEN':
            raise ValueError(f'非法状态转移: {state} → {name}')
        state = name
    if state != 'CLOSED':
        raise ValueError('视频结束时看门狗尚未闭环')
    return trips


def analyze(trace, fault):
    events = trace['traceEvents']
    spans = [e for e in events if e['ph'] == 'X']
    if any(e['tid'] <= 0 or e['pid'] <= 0 or e['ts'] <= 0 or
           not 0 <= e['args']['frame'] < FRAMES for e in events):
        raise ValueError('时间轴元数据无效')
    if any(e['dur'] < 0 or e['name'] not in STAGES for e in spans):
        raise ValueError('流水线事件无效')
    stages = {name: [e for e in spans if e['name'] == name] for name in STAGES}
    if not all(stages.values()) or any({e['args']['frame'] for e in stages[name]} != set(range(FRAMES))
                                       for name in ('Decode', 'Encode')):
        raise ValueError('解码或编码帧不完整')
    overlaps = 0
    active = []
    for event in sorted(spans, key=lambda e: e['ts']):
        active = [e for e in active if e['ts'] + e['dur'] > event['ts']]
        if event['dur']:
            overlaps += sum(e['tid'] != event['tid'] for e in active)
            active.append(event)
    result = dict(trace_events=len(events), stage_events=len(spans), thread_count=len({e['tid'] for e in spans}),
                  overlap_pairs=overlaps, encoded_frames=len(stages['Encode']), inference_calls=len(stages['Infer']))
    if fault:
        changes = sorted((e for e in events if e['ph'] == 'i' and e['name'] != 'Bypass'), key=lambda e: e['ts'])
        trips = check_cycles(changes)
        if [e['name'] for e in changes[:3]] != ['OPEN_BYPASS', 'HALF_OPEN', 'CLOSED']:
            raise ValueError(f'注入后首次探测未直接闭环: {changes[:3]}')
        opened, probe, closed = (e['ts'] for e in changes[:3])
        probe_frame = changes[1]['args']['frame']
        stall = next((e for e in stages['Infer'] if e['args']['frame'] == STALL_FRAME), None)
        if not stall or stall['dur'] < FAULT_TIMEOUT_MS * 4000:
            raise ValueError('第 4 帧未实际执行指定阻塞')
        released = stall['ts'] + stall['dur']
        direct = {e['args']['frame'] for e in events if e['name'] == 'Bypass'}
        kept = [e for e in stages['Encode'] if e['args']['frame'] in direct]
        if len(kept) != len(direct) or not stall['ts'] < opened < released <= probe <= closed:
            raise ValueError('未在实际阻塞期间熔断或编码直通帧丢失')
        if any(e['args']['frame'] in direct for name in ('Track', 'OSD') for e in stages[name]):
            raise ValueError('旁路期间出现追踪或叠加')
        injected = set(range(STALL_FRAME, probe_frame))
        if (not injected or {i for i in direct if i <= probe_frame} != injected or
                changes[0]['args']['frame'] not in injected or changes[2]['args']['frame'] != probe_frame or
                not any(e['args']['frame'] == probe_frame and e['ts'] >= closed for e in stages['Track'])):
            raise ValueError('注入窗口旁路不连续或探测帧没有恢复跟踪')
        if any(e['name'] == 'OPEN_BYPASS' and e['args']['frame'] not in direct for e in changes):
            raise ValueError('熔断帧未直通')
        result.update(probe_frame=probe_frame, injected_bypass_frames=len(injected),
                      additional_bypass_frames=len(direct - injected), additional_trips=trips - 1)
        result.update(first_bypass_ms=(min(e['ts'] for e in events if e['name'] == 'Bypass') - stall['ts']) / 1000,
                      trip_latency_ms=(opened - stall['ts']) / 1000, recovery_ms=(closed - released) / 1000,
                      open_window_ms=(probe - opened) / 1000, probe_ms=(closed - probe) / 1000,
                      stall_duration_ms=stall['dur'] / 1000, direct_encoded=len(kept),
                      encoded_during_stall=sum(e['ts'] + e['dur'] <= released for e in kept))
    return result


def capture(folder, variant):
    fault = variant == 'stall'
    timeout_ms = FAULT_TIMEOUT_MS if fault else STEADY_TIMEOUT_MS
    args = [CLI, '--video', VIDEO, '--model', MODEL, '--mode', 'fifo', '--capacity', '1',
            '--warmup', '3', '--ep', 'cpu', '--threads', '2', '--demuxer', 'ffmpeg',
            '--clock-domain', 'file', '--gpu-preprocess', 'cpu', '--detect-interval', '1',
            '--no-stage2', '--no-governor', '--audio-source', 'off', '--async-media', 'off',
            '--burn-osd', 'on', '--clip-dir', folder / 'clips', '--case-store', folder / 'cases.jsonl',
            '--metrics', folder / 'metrics.csv', '--trace', folder / 'legacy.json',
            '--chrome-trace', folder / 'trace_event.json', '--watchdog-timeout-ms', str(timeout_ms)]
    if variant == 'heap-control':
        args += ['--no-frame-arena']
    if fault:
        args += ['--watchdog-test-stall-frames', '3']
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-900:] or proc.stdout[-900:])
    stats = json.loads(next(line[5:] for line in proc.stdout.splitlines() if line.startswith('AV22 ')))
    with (folder / 'metrics.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if [int(r['frame_index']) for r in rows] != list(range(FRAMES)):
        raise ValueError('源帧索引不连续')
    trace = json.loads((folder / 'trace_event.json').read_text(encoding='utf-8'))
    return dict(variant=variant, timeout_ms=timeout_ms, frames_captured=len(rows), **stats,
                blackbox_us_per_frame=stats['blackbox_write_ns'] / (1000 * FRAMES), **analyze(trace, fault))


def validate(data):
    if data['reuse_probe'] != dict(commit=BASE, slots=16, acquisitions=FRAMES,
                                   startup_allocations=80, steady_allocations=0):
        raise ValueError('原始帧槽复用验证失败')
    if data['http_trace']['stages'] != sorted(STAGES) or data['http_trace']['events'] < len(STAGES):
        raise ValueError('HTTP 追踪缺少流水线阶段')
    if (data['experiment'] != 'av22' or data['video'] != VIDEO.name or data['model'] != MODEL.name or
            [r['variant'] for r in data['runs']] != list(ARMS)):
        raise ValueError('配置不匹配')
    for row in data['runs']:
        fault = row['variant'] == 'stall'
        if (row['schema_version'] != 29 or row['frames_captured'] != FRAMES or row['encoded_frames'] != FRAMES or
                row['watchdog_state'] != 0 or row['bypass_active'] or
                row['timeout_ms'] != (FAULT_TIMEOUT_MS if fault else STEADY_TIMEOUT_MS) or
                row['overlap_pairs'] < 1 or row['thread_count'] < 3 or
                row['hotpath_alloc_count'] != (4 * FRAMES if row['variant'] == 'heap-control' else 0) or
                not math.isfinite(row['peak_working_set_mb']) or row['peak_working_set_mb'] <= 0 or
                row['blackbox_write_ns'] <= 0 or row['blackbox_us_per_frame'] != row['blackbox_write_ns'] / (1000 * FRAMES)):
            raise ValueError(f'无效的 AV22 数据: {row}')
        if fault:
            elapsed = row['trip_latency_ms'] + row['open_window_ms'] + row['probe_ms']
            if (not math.isclose(elapsed, row['stall_duration_ms'] + row['recovery_ms'], abs_tol=.001) or
                    row['stall_duration_ms'] < FAULT_TIMEOUT_MS * 4 or
                    not 0 <= row['additional_trips'] <= row['additional_bypass_frames'] or
                    row['watchdog_trip_count'] != 1 + row['additional_trips'] or
                    not 0 <= row['additional_bypass_frames'] <= FRAMES - row['probe_frame'] - 1 or
                    row['injected_bypass_frames'] != row['probe_frame'] - STALL_FRAME or
                    row['bypass_frames'] != row['injected_bypass_frames'] + row['additional_bypass_frames'] or
                    row['direct_encoded'] != row['bypass_frames'] or
                    not 1 <= row['encoded_during_stall'] <= row['injected_bypass_frames'] or
                    not 0 < row['first_bypass_ms'] <= row['trip_latency_ms'] < row['stall_duration_ms'] or
                    row['recovery_ms'] < 0 or
                    row['open_window_ms'] < 499.999 or row['probe_ms'] < 0):
                raise ValueError('故障未恢复或无直通帧')
        elif (row['watchdog_trip_count'] or row['bypass_frames'] or row['inference_calls'] != FRAMES or
              row['stage_events'] != FRAMES * 6 or row['trace_events'] != row['stage_events']):
            raise ValueError('稳态存在跳帧或旁路')


def main():
    data = dict(experiment='av22', video=VIDEO.name, model=MODEL.name, runs=[])
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='av22-check-') as folder:
        data['reuse_probe'] = measure_reuse(Path(folder))
        data['http_trace'] = check_endpoint(Path(folder))
    for variant in ARMS:
        with tempfile.TemporaryDirectory(dir=ROOT, prefix='av22-') as folder:
            row = capture(Path(folder), variant)
            data['runs'].append(row)
            print(json.dumps(row), flush=True)
    validate(data)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'experiments' / f'av22_{stamp}.json'
    with destination.open('x', encoding='utf-8') as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')
    print(destination.relative_to(ROOT))


if __name__ == '__main__':
    main()
