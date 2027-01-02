"""AV-21 packet, export and real browser checks including disabled WebGL."""
import unittest

import test_av4_web
from test_av20_web import CockpitMarkup, WEB
from experiments.benchmark_av1 import browser_directory
from experiments.benchmark_av21 import STATS, audit, cockpit, exercise_view, start


class SpatialTests(unittest.TestCase):
    def test_spatial_panel_controls_and_local_assets(self):
        page = CockpitMarkup()
        page.feed((WEB / 'index.html').read_text(encoding='utf-8'))
        self.assertFalse(set('lumenCanvas lumenToggle lumenPanel lumenMode lumenResetBtn effectsToggle '
                             'opticalFilterCanvas sweepMetrics'.split()).difference(page.ids))
        for resource in page.resources:
            if not resource.startswith('data:'):
                self.assertTrue(resource.startswith('/') and not resource.startswith('//'))
                self.assertTrue((WEB / resource[1:]).is_file(), resource)

    def test_received_sweep_deduplication_projection_and_reset(self):
        test_av4_web.Av4JavascriptTests.run_app(r'''
rightView={update(){},updatePacket(){},reset(){}}; socketConnected=true;appState='paused';
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
function frame(frame_index,dx,dy,mask) {
 const telemetry={sweep_depth_mm:frame_index*1.5,sweep_arc_length_px:frame_index*5,
  sweep_dx_px:dx,sweep_dy_px:dy,uncovered_quadrant_mask:mask,quadrant_coverage:[18,43,25,80]};
 handlePacket(envelope({protocol:'RTFR',legacy:true,patch:{frame_index,telemetry}}));
}
frame(0,0,0,15);frame(1,3,4,13);frame(1,3,4,13);frame(2,-3,4,5);
assert.deepEqual(sweepPath.map(p=>[p.x,p.y,p.z,p.mask]),[[0,0,0,15],[3,4,1.5,13],[0,8,3,5]]);
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
assert.equal(sr.sweep_depth_mm,3);assert.equal(sr.sweep_arc_length_px,10);assert.equal(sr.uncovered_quadrant_mask,5);
assert.ok(html.includes('Superior / Left'));assert.ok(html.includes(sr.sweep_projection_svg));
assert.match(sr.sweep_projection_svg,/polyline points="213.75,20.00 266.25,90.00 213.75,160.00"/);
assert.deepEqual(sr.ContentSequence[1].ContentSequence.find(g=>g.ConceptName==='Sweep geometry proxy')
 .ContentSequence.map(i=>[i.NumericValue,i.Unit]),[[3,'mm'],[10,'px'],[5,'1']]);
clearTelemetry();assert.equal(sweepPath.length,0);assert.equal(buildDicomSr({},[]).sweep_projection_svg,null);
const bad={sweep_depth_mm:NaN,sweep_arc_length_px:-4,uncovered_quadrant_mask:16};
assert.deepEqual(Object.values(sweepSnapshot(bad)),[null,null,null]);assert.equal(sweepReport(bad),'');
for(let i=0;i<1200;i++)recordSweep({sweep_dx_px:1,sweep_dy_px:-1,sweep_depth_mm:i,sweep_arc_length_px:i*1.414,uncovered_quadrant_mask:0});
assert.ok(sweepPath.length<=512);assert.equal(sweepPath[0].x,1);assert.equal(sweepPath.at(-1).y,-1200);
''')

    def test_real_chromium_gpu_and_isometric_surfaces(self):
        # Software WebGL shares the CPU with inference. Keep real tracks available
        # for the contour checks without changing the production watchdog.
        server_args = ('--optics', 'on', '--watchdog-timeout-ms', '2000')
        for fallback in (False, True):
            with self.subTest(fallback=fallback), browser_directory('p28-') as directory:
                with cockpit(directory, fallback, server_args) as (cdp, origin):
                    start(cdp, origin, True)
                    cdp.until(f'{STATS}.lumenPaints && {STATS}.loupeSamples && {STATS}.contourPaints', timeout=35)
                    cdp.until("document.querySelector('#bbpsScore').textContent.includes(' / 3')")
                    cdp.until("document.querySelector('#igtlState').dataset.state === 'listening'")
                    self.assertRegex(cdp.evaluate("document.querySelector('#igtlEndpoint').textContent"),
                                     r"^:[1-9]\d* · 0 clients$")
                    for selector in ("#uniqueLesionCount", "#reidRecallCount"):
                        self.assertRegex(cdp.evaluate(f"document.querySelector('{selector}').textContent"), r"^\d+$")
                    cdp.until("document.querySelector('#opticsToggle').checked && "
                              "parseFloat(document.querySelector('#opticsCost').textContent) > 0")
                    self.assertRegex(cdp.evaluate("document.querySelector('#lumenPosition').textContent"),
                                     r"0\.\d{3} / 0\.\d{3}")
                    stats = cdp.evaluate(STATS)
                    self.assertEqual(stats['lumenBackend'], 'canvas2d' if fallback else 'webgl2')
                    self.assertEqual(stats['gpuLoupePaints'] > 0, not fallback)
                    self.assertEqual(stats['gpuContourPaints'] > 0, not fallback)
                    # Render a known sRGB patch on an isolated test surface; read one pixel outside the hot path.
                    rgb = cdp.evaluate('''(() => {
                      const make=()=>{const c=document.createElement('canvas');c.width=c.height=16;return c};
                      const image=make(), context=image.getContext('2d'), canvas=make();
                      context.fillStyle='rgb(180,125,86)';context.fillRect(0,0,16,16);
                      const filters=new window.OpticalFilters(canvas,()=>{});
                      const source={image,canvas,width:16,height:16,x:0,y:0,frame:{},scale:1,dpr:1};
                      if(filters.begin(source)) {
                        filters.loupe(source,8,8,8,8,8,16);
                        const gl=filters.gl, pixel=new Uint8Array(4);
                        gl.readPixels(8,8,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);return [...pixel];
                      }
                      const ctx=canvas.getContext('2d');ctx.filter='url(#nbiContrast)';ctx.drawImage(image,0,0);
                      return [...ctx.getImageData(8,8,1,1).data];
                    })()''')
                    for value, expected in zip(rgb, [71, 151, 115, 255], strict=True):
                        self.assertAlmostEqual(value, expected, delta=2)
                    self.assertTrue(exercise_view(cdp))
                    # The final frame can lack a measured ROI. Exercise the wider
                    # readouts independently of which frames the browser received.
                    for width in (320, 390, 1024):
                        cdp.call('Emulation.setDeviceMetricsOverride', {
                            'width': width, 'height': 900, 'deviceScaleFactor': 1, 'mobile': False})
                        overflow = cdp.evaluate('''(() => {
                          const values = {loupeVessels:'ROI VDI 100.00% · Frangi 123.456 ms',
                            opticsCost:'123.456 ms', opticsValue:'100%', radarHudVal:'TRACKING'};
                          const saved = Object.keys(values).map(id => document.getElementById(id).textContent);
                          for (const [id, text] of Object.entries(values)) document.getElementById(id).textContent = text;
                          const nodes = [document.documentElement, document.querySelector('.optics-readout'),
                            document.getElementById('loupeVessels'), document.getElementById('opticsValue')];
                          const bad = nodes.filter(el => el.scrollWidth > el.clientWidth)
                            .map(el => [el.id || el.className || el.tagName, el.scrollWidth, el.clientWidth]);
                          Object.keys(values).forEach((id, i) => document.getElementById(id).textContent = saved[i]);
                          return bad;
                        })()''')
                        self.assertEqual(overflow, [], (width, overflow))
                    audit(cdp)
