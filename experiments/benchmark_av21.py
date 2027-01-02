"""AV-21 paired cockpit measurements on a single local Chromium instance."""
import base64
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av1 import CDP, CLI, VIDEO, browser_directory, child, chrome_executable, free_port, wait_http

MODEL = ROOT / 'models/polyp_best_int8_qdq.onnx'
LAYERS = ('ellipsePaints', 'contourPaints', 'loupeSamples', 'waterfallPaints', 'lumenPaints',
          'gpuLoupePaints', 'gpuContourPaints', 'anchorPaints')
STATS = 'window.av1Performance()'
FINISHED = "document.querySelector('#statePill').textContent.includes('FINISHED')"


@contextmanager
def cockpit(directory, fallback=False, server_args=()):
    port, debug = free_port(), free_port()
    origin = f'http://127.0.0.1:{port}'
    server = [CLI, '--serve', '--port', port, '--web-dir', 'web', '--model', MODEL, '--igtl-port', 'auto',
              '--ep', 'cpu', '--threads', '2', '--detect-interval', '2', '--clip-dir', directory / 'clips',
              '--case-store', directory / 'cases.jsonl', *server_args]
    browser = [chrome_executable(), '--headless=new', '--no-first-run', '--disable-background-networking',
               '--disable-component-update', '--disable-sync', '--disable-extensions', '--disable-default-apps',
               '--no-default-browser-check', f'--remote-debugging-port={debug}',
               '--user-data-dir=' + str(directory / 'profile')]
    if fallback:
        browser.append('--disable-webgl')
    with child(server) as service, child(browser + ['about:blank'], process_tree=True) as process:
        health = json.loads(wait_http(origin + '/api/health', service))
        if (health['schema_version'] != 40 or health['unique_lesion_count'] or health['reid_recall_count']
                or any(health[key] != 0 for key in ('igtl_port', 'igtl_connected_clients',
                                                    'igtl_packets_sent', 'igtl_bytes_sent'))
                or health['bbps_score'] is not None or health['ghost_anchors'] or health['lesion_links']
                or health['vascular_density_index'] is not None
                or health['frangi_roi_ms'] is not None or health['uncovered_quadrant_mask'] != 15
                or health['clinical_interlock_active'] or health['lesion_area_mm2'] != 0
                or health['watchdog_state'] != 0 or health['bypass_frames'] != 0):
            raise AssertionError('原生 P35 空闲状态或 P28 覆盖掩码不正确')
        pages = json.loads(wait_http(f'http://127.0.0.1:{debug}/json/list', process))
        cdp = CDP(next(p['webSocketDebuggerUrl'] for p in pages if p['type'] == 'page'))
        try:
            for domain in ('Runtime', 'Log', 'Network', 'Page'):
                cdp.call(domain + '.enable')
            cdp.call('Emulation.setDeviceMetricsOverride', {'width': 1440, 'height': 960,
                                                            'deviceScaleFactor': 1, 'mobile': False})
            yield cdp, origin
        finally:
            # 先让 Chromium 释放缓存文件。超时后仍由 child 回收整个进程树。
            with suppress(OSError, RuntimeError, ConnectionClosed):
                cdp.call('Browser.close')
            cdp.close()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)


def audit(cdp, offline=None):
    counts = dict(external_requests=0, console_errors=0, offline_requests=0)
    for i, event in enumerate(cdp.events):
        method, params = event['method'], event['params']
        if method in ('Network.requestWillBeSent', 'Network.webSocketCreated'):
            url = urlsplit(params.get('request', params)['url'])
            if url.scheme in ('http', 'https', 'ws', 'wss'):
                counts['external_requests'] += url.hostname not in ('127.0.0.1', 'localhost')
                counts['offline_requests'] += offline is not None and i >= offline
        if (method == 'Runtime.exceptionThrown' or method == 'Runtime.consoleAPICalled' and params['type'] == 'error'
                or method == 'Log.entryAdded' and params['entry']['level'] == 'error'):
            counts['console_errors'] += 1
    if any(counts.values()):
        raise AssertionError(counts)
    return counts


def center(cdp, selector):
    return cdp.evaluate(f'''(() => {{const r=document.querySelector('{selector}').getBoundingClientRect();
        return {{x:r.x+r.width/2,y:r.y+r.height/2}}}})()''')


def start(cdp, origin, enabled):
    cdp.call('Page.navigate', {'url': origin})
    cdp.until("document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
    cdp.evaluate('''(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';
        if(s.value!=='102.mp4')throw Error('Missing clip');s.dispatchEvent(new Event('change',{bubbles:true}));
        for(const id of ['theaterModeBtn','spatialHeatmapToggle','kalmanToggle','flowToggle'])
          document.getElementById(id).click();})()''')
    if not enabled:
        cdp.evaluate("document.querySelector('#effectsToggle').click()")
    cdp.evaluate("document.querySelector('#startBtn').click()")
    cdp.until(STATS + '.renderedVideoFrames>=3', timeout=35)
    # Both passes keep the same theater layout, the right feed and both panels in view.
    cdp.evaluate("document.querySelector('.spatial-grid').scrollIntoView({block:'end'})")
    pos = center(cdp, '#rightViewport')
    cdp.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', **pos})
    return pos


def capture(cdp):
    data = cdp.call('Page.captureScreenshot', {'format': 'png'})['data']
    return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)


def exercise_view(cdp):
    camera = "document.querySelector('#lumenCanvas').dataset.camera"
    initial = cdp.until(camera)
    pos = center(cdp, '#lumenCanvas')
    for kind, dx in [('mousePressed', 0), ('mouseMoved', 68), ('mouseReleased', 68)]:
        cdp.call('Input.dispatchMouseEvent', {'type': kind, 'button': 'left', 'clickCount': 1,
                 'buttons': int(kind != 'mouseReleased'), 'x': pos['x'] + dx, 'y': pos['y']})
    rotated = cdp.until(f'{camera}!=={json.dumps(initial)} && {camera}')
    cdp.call('Input.dispatchMouseEvent', {'type': 'mouseWheel', **pos, 'deltaX': 0, 'deltaY': -120})
    cdp.until(f'{camera}!=={json.dumps(rotated)}')
    cdp.evaluate("document.querySelector('#lumenResetBtn').click()")
    cdp.until(f'{camera}==={json.dumps(initial)}')
    bounds = cdp.evaluate("document.querySelector('#lumenCanvas').getBoundingClientRect().toJSON()")
    x, y, w, h = (round(bounds[key]) for key in ('x', 'y', 'width', 'height'))
    images = []
    for mode in ('sweep', 'relief', 'both'):
        previous = cdp.evaluate(STATS + '.lumenPaints')
        cdp.evaluate(f'''(() => {{const el=document.querySelector('#lumenMode');el.value='{mode}';
            el.dispatchEvent(new Event('change',{{bubbles:true}}));}})()''')
        cdp.until(f'{STATS}.lumenPaints>{previous}')
        image = capture(cdp)[y:y+h, x:x+w]
        if image.size == 0 or np.count_nonzero(image.max(axis=2) > 90) < 100:
            raise AssertionError('Empty lumen surface: ' + mode)
        images.append(image)
    if any(cv2.absdiff(a, b).max() < 30 for a, b in zip(images, images[1:])):
        raise AssertionError('Mode switch did not change the surface')
    for hidden in (True, False):
        cdp.evaluate("document.querySelector('#lumenToggle').click()")
        cdp.until("document.querySelector('#lumenPanel').hidden===" + json.dumps(hidden))
    return True


def paired_pass(cdp, origin, enabled):
    pos = start(cdp, origin, enabled)
    # Delivery can skip frames. Keep observations, then align both boundaries by source index.
    observations = {}
    state = cdp.until(f'{STATS}.frameIndex>=16 && {STATS}', timeout=30)
    while state['frameIndex'] <= 220:
        index = state['frameIndex']
        observations[index] = state
        state = cdp.until(f'({STATS}.frameIndex>{index} || {FINISHED}) && {STATS}', timeout=30)
        if state['frameIndex'] == index:
            break
    sample = dict(variant='Effects On' if enabled else 'Effects Off', pointer=pos)
    cdp.until(FINISHED, timeout=45)
    final = cdp.evaluate(STATS)
    sample.update(received_total=final['videoFrames'], rendered_total=final['renderedVideoFrames'],
                  source_frames=final['totalFrames'], backend=final['lumenBackend'],
                  last_received=final['frameIndex'], sweep_samples=final['sweepSamples'])
    if enabled:
        sample['controls_verified'] = exercise_view(cdp)
    else:
        cdp.evaluate("document.querySelector('#resetBtn').click()")
        cdp.until("document.querySelector('#statePill').textContent.includes('IDLE') && !window.av1Performance().sweepSamples")
        cdp.call('Page.navigate', {'url': 'about:blank'})
        cdp.until("location.href==='about:blank'")
    return sample, observations


def align_pair(off, on):
    common = off[1].keys() & on[1].keys()
    if len(common) < 2 or max(common) - min(common) < 160:
        raise ValueError('Too little common source coverage')
    first, last = min(common), max(common)
    for sample, observations in (off, on):
        begin, end = observations[first], observations[last]
        seconds = (end['now'] - begin['now']) / 1000
        sample.update(first_frame=first, last_frame=last, observation_seconds=seconds)
        for label, key in [('received', 'videoFrames'), ('rendered', 'renderedVideoFrames'), ('raf', 'rafFrames')]:
            frames = end[key] - begin[key]
            sample[label + '_frames'] = frames
            sample[label + '_fps'] = frames / seconds
        sample['draw_ms'] = end['drawMs'] - begin['drawMs']
        sample['draw_ms_per_frame'] = sample['draw_ms'] / sample['rendered_frames']
        for key in LAYERS:
            sample[key] = end[key] - begin[key]
    return [off[0], on[0]]


def exports(cdp, directory):
    cdp.call('Browser.setDownloadBehavior', {'behavior': 'allow', 'downloadPath': str(directory)})
    for button, name in [('dicomSrBtn', 'research-dicom-sr.json'), ('exportBtn', 'endoscope-summary.html')]:
        cdp.evaluate(f"document.querySelector('#{button}').click()")
        deadline = time.monotonic() + 15
        while not (directory / name).is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(.05)
    sr = json.loads((directory / 'research-dicom-sr.json').read_text(encoding='utf-8'))
    html = directory / 'endoscope-summary.html'
    if not sr['sweep_projection_svg'] or sr['sweep_projection_svg'] not in html.read_text(encoding='utf-8'):
        raise AssertionError('Missing matching SVG projections')
    for field in ('sweep_depth_mm', 'sweep_arc_length_px', 'uncovered_quadrant_mask'):
        if sr[field] != cdp.evaluate(STATS + '.' + field):
            raise AssertionError(field)
    cdp.call('Page.navigate', {'url': 'about:blank'})
    cdp.until("location.href==='about:blank'")
    offline = len(cdp.events)
    cdp.call('Network.setBlockedURLs', {'urls': ['http://*', 'https://*', 'ws://*', 'wss://*']})
    cdp.call('Page.navigate', {'url': html.as_uri()})
    cdp.until("document.querySelector('#sweepReport polyline') && document.readyState==='complete'")
    cdp.until("[...document.querySelectorAll('.split-view')].some(v=>v.children[0].src!==v.children[1].src)")
    return audit(cdp, offline)


def lossless_sweep(directory):
    # Latest-frame WS delivery is not a lossless counter. Step the same clip independently for P28.
    transitions = []
    arc = depth = 0.0
    mask = 15
    with CppCoreEngine.create(MODEL, 560, 480, ep='cpu', threads=2, detect_interval=2, render_annotations=False,
                              audio_source='off', stream_codec='mjpeg', async_media=False,
                              case_store=directory / 'motion.jsonl') as engine:
        engine.start(VIDEO)
        for i in range(242):
            if engine.step() != RT_RC_OK or engine.poll_latest_view().frame_index != i:
                raise AssertionError(f'Missing source frame {i}')
            v = engine.telemetry()
            arc += math.hypot(v.sweep_dx_px, v.sweep_dy_px)
            if not math.isclose(arc, v.sweep_arc_length_px, abs_tol=.001) or v.sweep_depth_mm < depth:
                raise AssertionError(f'Invalid accumulated motion at {i}')
            depth = v.sweep_depth_mm
            if v.uncovered_quadrant_mask & ~mask:
                raise AssertionError(f'Coverage regressed at {i}')
            mask = v.uncovered_quadrant_mask
            if not transitions or transitions[-1][1] != mask:
                transitions.append([i, mask])
        return dict(frames_processed=i+1, sweep_arc_length_px=v.sweep_arc_length_px, sweep_depth_mm=depth,
                    uncovered_quadrant_mask=mask, mask_transitions=transitions)


def validate(result):
    off, on = result['pair']
    if (result['schema_version'] != 28 or result['video'] != '102.mp4' or result['frames_processed'] != 242
            or result['sweep_arc_length_px'] <= 0 or result['sweep_depth_mm'] <= 0
            or result['mask_transitions'][0] != [0, 15] or result['uncovered_quadrant_mask'] >= 15
            or result['mask_transitions'][-1][1] != result['uncovered_quadrant_mask']
            or any(result[k] for k in ('external_requests', 'offline_requests', 'console_errors'))):
        raise ValueError('Expected verified P28 sweep and offline acceptance')
    if (off['variant'] != 'Effects Off' or on['variant'] != 'Effects On' or on['backend'] != 'webgl2'
            or any(off[k] != on[k] for k in ('pointer', 'first_frame', 'last_frame')) or not on['controls_verified']
            or any(off[key] or on[key] <= 0 for key in LAYERS)):
        raise ValueError(f'Unpaired visual layers: {result["pair"]}')
    for run in result['pair']:
        if (run['source_frames'] != 242 or run['sweep_samples'] != run['received_total'] or
                not math.isclose(run['draw_ms_per_frame'], run['draw_ms'] / run['rendered_frames'])):
            raise ValueError('Incomplete replay or inconsistent draw time')
        for metric in ('raf', 'received', 'rendered'):
            if not math.isclose(run[metric + '_fps'], run[metric + '_frames'] / run['observation_seconds']):
                raise ValueError(metric)


def main():
    with browser_directory('av21-') as directory:
        with cockpit(directory) as (cdp, origin):
            result = dict(video=VIDEO.name, schema_version=28, browser=cdp.call('Browser.getVersion')['product'])
            result['pair'] = align_pair(paired_pass(cdp, origin, False), paired_pass(cdp, origin, True))
            result.update(exports(cdp, directory))
        result.update(lossless_sweep(directory))
    validate(result)
    path = ROOT / 'experiments' / datetime.now(timezone.utc).strftime('av21_%Y%m%dT%H%M%S%fZ.json')
    with path.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(path.relative_to(ROOT).as_posix(), json.dumps(result))


if __name__ == '__main__':
    main()
