"""AV-20 local Chromium acceptance, using the repository's native CDP harness."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.benchmark_av1 import CDP, CLI, child, chrome_executable, free_port, wait_http


def drag(cdp, selector):
    box = cdp.evaluate(f'''(() => {{const el=document.querySelector('{selector}');
        el.scrollIntoView({{block:'center'}});const r=el.getBoundingClientRect();
        return [r.left,r.width,r.top+r.height/2]}})()''')
    left, width, y = box
    for kind, position in [('mousePressed', .5), ('mouseMoved', .78), ('mouseReleased', .78)]:
        cdp.call('Input.dispatchMouseEvent', {'type': kind, 'button': 'left', 'clickCount': 1,
                 'buttons': 0 if kind == 'mouseReleased' else 1, 'x': left + position * width, 'y': y})
    return cdp.until(f'''(() => {{const el=document.querySelector('{selector}');
        const v=parseFloat(getComputedStyle(el.parentElement).getPropertyValue('--split'));
        return v>70 && v<85 && v}})()''', timeout=3)


def acceptance(cdp, origin, directory):
    for name in ('Runtime', 'Log', 'Network', 'Page'):
        cdp.call(name + '.enable')
    cdp.call('Emulation.setDeviceMetricsOverride', {'width': 1440, 'height': 960, 'deviceScaleFactor': 1, 'mobile': False})
    cdp.call('Page.navigate', {'url': origin})
    cdp.until("document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
    run = cdp.evaluate
    run("document.querySelector('#theaterModeBtn').click()")
    focused = "document.body.classList.contains('theater-focus')"
    cdp.until(focused)
    for action in ('keyDown', 'keyUp'):
        cdp.call('Input.dispatchKeyEvent', {'type': action, 'key': 'f', 'code': 'KeyF', 'windowsVirtualKeyCode': 70})
    cdp.until('!' + focused)
    run("""(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';
        if(s.value!=='102.mp4')throw Error('Missing clip');s.dispatchEvent(new Event('change',{bubbles:true}));
        document.querySelector('#theaterModeBtn').click();document.querySelector('#spatialHeatmapToggle').click();
        document.querySelector('#startBtn').click()})()""")
    cdp.until('window.av1Performance().renderedVideoFrames>=3', timeout=30)
    initial = run('window.av1Performance()')
    pos = run("""(() => {const r=document.querySelector('#rightViewport').getBoundingClientRect();
        return {x:r.x+r.width/2,y:r.y+r.height/2}})()""")
    cdp.call('Input.dispatchMouseEvent', {'type': 'mouseMoved', **pos})
    cdp.until(f"window.av1Performance().loupeSamples>{initial['loupeSamples']}")
    pixels = """(id=>{const c=document.getElementById(id);const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
        let n=0;for(let i=3;i<a.length;i+=4)if(a[i])n++;return n})"""
    result = {'theater_button_and_f': True, 'loupe_pixels': run(pixels + "('opticalOverlayCanvas')")}
    cdp.until('window.av1Performance().ellipsePaints && window.av1Performance().contourPaints', timeout=20)
    run("document.querySelector('#pipelineWaterfallCanvas').scrollIntoView({block:'end'})")
    cdp.until('window.av1Performance().waterfallPaints>0')
    start = run('window.av1Performance()')
    cdp.until(f"window.av1Performance().elapsedMs>={start['elapsedMs']+4000}")
    end = run('window.av1Performance()')
    seconds = (end['elapsedMs'] - start['elapsedMs']) / 1000
    result['observation_seconds'] = seconds
    for name, field in [('rendered', 'renderedVideoFrames'), ('received', 'videoFrames'), ('raf', 'rafFrames')]:
        result[name + '_frames'] = end[field] - start[field]
        result[name + '_fps'] = result[name + '_frames'] / seconds
    for key in ('waterfallPaints', 'ellipsePaints', 'contourPaints', 'loupeSamples'):
        if end[key] <= start[key]:
            raise AssertionError(f'No {key} during sample')
        result['sample_' + key] = end[key] - start[key]
    result['waterfall_pixels'] = run(pixels + "('pipelineWaterfallCanvas')")
    cdp.until("document.querySelector('#statePill').textContent.includes('FINISHED')", timeout=45)
    final = run('window.av1Performance()')
    for name in ('videoFrames', 'renderedVideoFrames', 'ellipsePaints', 'contourPaints', 'loupeSamples',
                 'waterfallPaints', 'extrapolatedRows'):
        result[name] = final[name]
    result['keyframes'] = cdp.until("document.querySelectorAll('#keyframeFilmstrip button').length", timeout=4)
    run("document.querySelector('#keyframeFilmstrip button').scrollIntoView({block:'center'})")
    run("document.querySelector('#keyframeFilmstrip button').click()")
    cdp.until("document.querySelector('#wipeComparator').open && ['wipeBeforeImage','wipeAfterImage'].every(id=>document.getElementById(id).naturalWidth>0)")
    result['live_split_pct'] = drag(cdp, '#wipeSlider')
    run("document.querySelector('#wipeComparator button').click()")
    cdp.call('Browser.setDownloadBehavior', {'behavior': 'allow', 'downloadPath': str(directory)})
    run("document.querySelector('#exportBtn').click()")
    report = directory / 'endoscope-summary.html'
    deadline = time.monotonic() + 15
    while not report.exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Report was not downloaded')
        time.sleep(.05)
    cdp.call('Page.navigate', {'url': 'about:blank'})
    cdp.until("location.href==='about:blank' && document.readyState==='complete'")
    offline = len(cdp.events)
    cdp.call('Network.setBlockedURLs', {'urls': ['http://*', 'https://*', 'ws://*', 'wss://*']})
    cdp.call('Page.navigate', {'url': report.as_uri()})
    cdp.until("document.querySelector('.optical-review summary') && document.readyState==='complete'")
    run("document.querySelector('.optical-review summary').click()")
    cdp.until("[...document.querySelectorAll('.split-view img')].every(i=>i.naturalWidth>0)")
    result['offline_split_pct'] = drag(cdp, '.split-view input')
    result['offline_events'] = run("document.querySelectorAll('.split-view').length")
    result['external_requests'] = result['offline_requests'] = result['console_errors'] = 0
    for index, event in enumerate(cdp.events):
        method, params = event['method'], event['params']
        if method in ('Network.requestWillBeSent', 'Network.webSocketCreated'):
            url = urlsplit(params.get('request', params)['url'])
            if url.scheme in ('http', 'https', 'ws', 'wss'):
                result['external_requests'] += url.hostname not in ('127.0.0.1', 'localhost')
                result['offline_requests'] += index >= offline
        if (method == 'Runtime.exceptionThrown' or method == 'Runtime.consoleAPICalled' and params['type'] == 'error'
                or method == 'Log.entryAdded' and params['entry']['level'] == 'error'):
            result['console_errors'] += 1
    if (result['console_errors'] or result['external_requests'] or result['offline_requests']
            or result['offline_events'] != result['keyframes'] or not result['extrapolatedRows']
            or min(result['loupe_pixels'], result['waterfall_pixels']) < 1000 or not result['rendered_frames']):
        raise AssertionError(result)
    return result


def main():
    port, debug = free_port(), free_port()
    origin = f'http://127.0.0.1:{port}'
    with tempfile.TemporaryDirectory(prefix='av20-') as temp:
        directory = Path(temp)
        server = [CLI, '--serve', '--port', port, '--web-dir', 'web', '--model', 'models/polyp_best_int8_qdq.onnx',
                  '--ep', 'cpu', '--threads', '2', '--detect-interval', '2', '--clip-dir', directory / 'clips',
                  '--case-store', directory / 'cases.jsonl']
        browser = [chrome_executable(), '--headless=new', '--no-first-run', '--disable-background-networking',
                   '--disable-component-update', '--disable-sync', '--disable-extensions', '--disable-default-apps',
                   '--no-default-browser-check', f'--remote-debugging-port={debug}',
                   '--user-data-dir=' + str(directory / 'profile'), 'about:blank']
        with child(server) as service:
            health = json.loads(wait_http(origin + '/api/health', service))
            if health['schema_version'] != 27:
                raise AssertionError('Expected native health schema 27')
            with child(browser, process_tree=True) as process:
                pages = json.loads(wait_http(f'http://127.0.0.1:{debug}/json/list', process))
                cdp = CDP(next(page['webSocketDebuggerUrl'] for page in pages if page['type'] == 'page'))
                try:
                    result = acceptance(cdp, origin, directory)
                    result.update(video='102.mp4', schema_version=27, browser=cdp.call('Browser.getVersion')['product'])
                finally:
                    cdp.close()
    path = ROOT / 'experiments' / datetime.now(timezone.utc).strftime('av20_%Y%m%dT%H%M%S%fZ.json')
    with path.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(path.relative_to(ROOT).as_posix(), json.dumps(result))


if __name__ == '__main__':
    main()
