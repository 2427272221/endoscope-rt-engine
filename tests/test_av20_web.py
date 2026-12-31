"""AV-20 controls, local resources and same-frame optical evidence."""
from html.parser import HTMLParser
from pathlib import Path
import re
import unittest

import test_av4_web


WEB = Path(__file__).resolve().parents[1] / "web"


class CockpitMarkup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.resources = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == 'id':
                self.ids.append(value)
            if key in ('src', 'href', 'poster', 'srcset'):
                self.resources.append(value)


class Av20WebTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_unique_controls_and_only_local_resources(self):
        page = CockpitMarkup()
        page.feed((WEB / 'index.html').read_text(encoding='utf-8'))
        self.assertEqual(len(set(page.ids)), len(page.ids))
        self.assertFalse(set('theaterModeBtn ambientStatus nbiLoupeToggle opticalOverlayCanvas '
                             'confidenceEllipseToggle spatialHeatmapToggle pipelineWaterfallCanvas '
                             'keyframeFilmstrip keyframeTimeline wipeComparator wipeBeforeImage '
                             'wipeAfterImage wipeSlider'.split()).difference(page.ids))
        for url in page.resources:
            self.assertTrue(url.startswith('data:') or re.match(r'^/(?!/)', url), url)
        css = (WEB / 'style.css').read_text(encoding='utf-8')
        self.assertNotRegex(css, r'(?i)@import|url\(\s*[\'\"]?(?:https?:)?//')

    def test_stage_snapshot_signal_and_rgb_transform(self):
        self.run_app(r'''
const frame={decode_ms:1,quality_ms:2,preprocess_ms:3,last_frame_infer_ms:0,infer_ms:100,
 postprocess_ms:4,last_frame_track_ms:5,tracker_ms:101,stream_encode_ms:6,frame_infer_skipped:true,
 primary_track_id:1,tracks:[{id:1,state:1,box:[10,20,30,40],observed:true}]};
assert.deepEqual(stageSnapshot(frame),{costs:[1,2,3,0,4,5,6],total:21,skipped:true});
assert.equal(stageSnapshot({}),null);
assert.equal(stageSnapshot({infer_ms:0}).skipped,false);
const target=primaryTarget(frame);
assert.equal(target.x,20);assert.equal(target.y,30);
assert.equal(opticalSignal(frame,target)[0],'lock');
assert.equal(opticalSignal({...frame,withdrawal_status:2},target)[0],'warning');
assert.equal(opticalSignal({...frame,glare_ratio:.35},null)[0],'warning');
assert.equal(opticalSignal(frame,null)[0],'scan');
const data=new Uint8ClampedArray([200,0,0,255,180,125,86,255,242,245,242,210]);
let pixels;applySpectralContrast({getImageData:()=>({data}),putImageData:image=>pixels=image.data},3,1);
assert.deepEqual([...pixels.slice(0,4)],[0,0,0,255]);
assert.ok(pixels[5]>125 && pixels[6]>86 && pixels[4]<180);
assert.deepEqual([...pixels.slice(9)],[255,255,210]);
''')

    def test_offline_comparison_and_keyboard_split(self):
        self.run_app(r'''
const frame={frame:8,label:'Track lock',before:'data:image/jpeg;base64,AA',after:'data:image/jpeg;base64,BB'};
const html=opticalReport([frame],String);
assert.ok(html.includes(frame.before)&&html.includes(frame.after));
assert.equal(opticalReport([],String),'');
assert.doesNotMatch(html,/https?:|fetch\(/);
const control=new Element();let split;control.style.setProperty=(key,value)=>split=value;
control.value='80';bindWipe(control)();assert.equal(split,'80%');
control.value='20';control.listeners.input();assert.equal(split,'20%');
assert.equal(control.attributes['aria-valuetext'],'20% before');
''')
