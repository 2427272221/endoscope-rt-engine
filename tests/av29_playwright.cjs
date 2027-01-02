// AV-29 through AV-34 integration. Run with Node, Playwright and a local Chromium installation.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const { spawn, execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { once } = require("node:events");

const root = path.resolve(__dirname, "..");
const fixture = String.raw`
from experiments.benchmark_av1 import chrome_executable, free_port
from experiments.benchmark_av29 import *
folder = Path(sys.argv[1])
videos = folder / "data/test_videos"
videos.mkdir(parents=True)
src = folder / "injection.avi"
synthetic(src)
cap = cv2.VideoCapture(str(src))
out = cv2.VideoWriter(str(videos/"injection.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
try:
    require(out.isOpened(), "mp4v")
    # End on first contact while a measured contour is still paired.
    for _ in range(50):
        ok, frame = cap.read()
        require(ok, "source video")
        cv2.ellipse(frame, (180, 150), (8, 5), 20, 0, 360, (252, 254, 255), -1)
        out.write(frame)
finally:
    cap.release()
    out.release()
print(json.dumps([free_port(), str(chrome_executable()), str(MODEL)]))
`;

async function check(browser, origin, folder, mode) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 980 }, acceptDownloads: true });
  const errors = [], external = [];
  const page = await context.newPage();
  page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
  page.on("pageerror", err => errors.push(err.message));
  page.on("websocket", ws => { if (new URL(ws.url()).host !== new URL(origin).host) external.push("websocket"); });
  let offline = false;
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (["http:", "https:"].includes(url.protocol) && (offline || url.origin !== origin)) {
      external.push(url.hostname);
      return route.abort();
    }
    return route.continue();
  });
  // 只改测试浏览器收到的中间 RTFR 帧，末帧、报告和服务器读数均来自原生引擎。
  await page.addInitScript(() => {
    window.av34Labels = [];
    window.av34Frames = 0;
    const fill = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function(value, ...args) {
      if (value === "L9001 LOW" || value === "L9002")
        window.av34Labels.push([value, this.getLineDash().join(","), this.fillStyle]);
      return fill.call(this, value, ...args);
    };
    window.WebSocket = class extends WebSocket {
      constructor(...args) {
        super(...args);
        this.addEventListener("message", event => {
          if (!(event.data instanceof ArrayBuffer)) return;
          const view = new DataView(event.data);
          if (view.getUint32(0) !== 0x52544652) return;
          const length = view.getUint32(4, true);
          const header = JSON.parse(new TextDecoder().decode(new Uint8Array(event.data, 8, length)));
          if (header.frame_index < 10 || header.frame_index > 35) return;
          window.av34Frames++;
          header.active_lesions = [
            {id:9001, box:[120,110,138,128], conf:.32, primary:false, rescued:true},
            {id:9002, box:[210,210,275,275], conf:.78, primary:true, rescued:false},
          ];
          header.active_lesion_count = 2;
          const bytes = new TextEncoder().encode(JSON.stringify(header));
          const result = new Uint8Array(event.data.byteLength - length + bytes.length);
          result.set(new Uint8Array(event.data, 0, 4));
          new DataView(result.buffer).setUint32(4, bytes.length, true);
          result.set(bytes, 8);
          result.set(new Uint8Array(event.data, length + 8), bytes.length + 8);
          Object.defineProperty(event, "data", {value: result.buffer});
        });
      }
    };
  });
  if (mode === "canvas2d") await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function(type, ...args) {
      return type.startsWith("webgl") ? null : original.call(this, type, ...args);
    };
  });
  try {
    await page.goto(origin);
    await page.waitForFunction(() => !document.getElementById("startBtn").disabled);
    await page.locator("#videoSelect").selectOption("injection.mp4");
    await page.locator("#streamCodecSelect").selectOption("mjpeg");
    await page.locator("#startBtn").click();
    await page.waitForFunction(() => !document.getElementById("confidenceInput").disabled);
    await page.evaluate(() => {
      const field = document.getElementById("confidenceInput");
      field.value = "0.15";
      field.dispatchEvent(new Event("input", {bubbles: true}));
    });
    await page.waitForFunction(() => !document.querySelector("#specularRestoreToggle").disabled);
    await page.locator("#pauseBtn").click();
    await page.waitForFunction(() => !document.querySelector("#stepBtn").disabled);
    const safety = page.locator("#safetyFirstToggle");
    assert.ok(await safety.isChecked());
    const changeSafety = async enabled => {
      const response = page.waitForResponse(r => r.url().endsWith("/api/config") &&
        r.request().postDataJSON()?.safety_first === enabled);
      await safety.setChecked(enabled);
      const ack = await (await response).json();
      assert.equal(ack.status, "applied");
      assert.equal(ack.health.safety_first, enabled);
      await page.waitForFunction(() => !document.querySelector("#safetyFirstToggle").disabled);
    };
    const invalid = await page.request.post(origin + "/api/config", {data: {safety_first: 1}});
    assert.equal(invalid.status(), 422);
    await changeSafety(false);
    const toggle = page.locator("#specularRestoreToggle");
    assert.ok(await toggle.isChecked());
    const change = async enabled => {
      const response = page.waitForResponse(r => r.url().endsWith("/api/config") &&
        r.request().postDataJSON()?.specular_restore === enabled);
      await toggle.setChecked(enabled);
      const ack = await (await response).json();
      assert.equal(ack.status, "applied");
      assert.equal(ack.health.specular_restore, enabled);
      await page.waitForFunction(() => !document.querySelector("#specularRestoreToggle").disabled);
    };
    await change(false);
    await page.locator("#stepBtn").click();
    await page.waitForFunction(() => document.querySelector("#specularHint").textContent.includes("已关闭"));
    assert.equal(await page.locator("#specularRestoredPixels").textContent(), "0");
    assert.equal(await page.locator("#specularRestoreMs").textContent(), "0.000 ms");
    await page.waitForFunction(() => document.querySelector("#safetyFirstHint").textContent.includes("已关闭"));
    await changeSafety(true);
    await change(true);
    await page.locator("#pauseBtn").click();
    await page.waitForFunction(() => document.getElementById("statePill").textContent.includes("FINISHED"),
      undefined, { timeout: 120000 });
    await page.locator("#lumenCanvas").scrollIntoViewIfNeeded();
    await page.waitForFunction(m => window.av1Performance().lumenBackend === m, mode);
    const health = await (await page.request.get(origin + "/api/health")).json();
    assert.equal(health.schema_version, 41);
    const score = health.boundary_uncertainty_score, half = health.contour_uncertainty_mm;
    assert.ok(score > 0 && score <= 1 && half > 0);
    const diameter = health.lesion_diameter_mm.toFixed(2) + " ± " + half.toFixed(2) + " mm";
    const tier = ["--", "Diminutive", "Small", "Large"][health.size_risk_tier];
    assert.ok(tier && tier !== "--");
    assert.equal(await page.locator("#boundaryScore").textContent(), score.toFixed(3));
    assert.equal(await page.locator("#lesionDiameter").textContent(), diameter);
    assert.equal(await page.locator("#sizeRiskTier").textContent(), tier);
    assert.match(await page.locator("#boundaryNote").textContent(), /器械交互冻结/);
    assert.ok(await page.evaluate(() => window.av1Performance().boundaryPaints > 0), "contour halo");
    assert.equal(health.specular_restore_active, true);
    assert.ok(health.specular_restored_pixels > 0 && health.specular_restore_ms > 0);
    const restored = String(health.specular_restored_pixels);
    const time = health.specular_restore_ms.toFixed(3) + " ms";
    assert.equal(await page.locator("#specularRestoredPixels").textContent(), restored);
    assert.equal(await page.locator("#specularRestoreMs").textContent(), time);
    assert.equal(health.bypass_active, false);
    assert.equal(health.tool_present, 1);
    assert.equal(health.tool_interaction_active, 1);
    assert.equal(health.workflow_phase, 4);
    assert.ok(Number.isFinite(health.tool_lesion_distance_mm));
    const distance = health.tool_lesion_distance_mm.toFixed(2) + " mm";
    assert.equal(await page.locator("#toolDistance").textContent(), distance);
    assert.ok(await page.locator("#toolFreeze").isVisible());
    const paris = ["--", "0-Ip/Is", "0-IIa"][health.paris_class_code];
    const nice = "NICE-" + health.nice_class_code;
    assert.ok(paris && [1, 2, 3].includes(health.nice_class_code), "frozen paired phenotype");
    assert.equal(await page.locator("#parisClassCode").textContent(), paris);
    assert.equal(await page.locator("#niceClassCode").textContent(), nice);
    assert.equal(await page.locator("#parisClassCode").getAttribute("data-frozen"), "true");
    const pct = health.lumen_coverage_pct.toFixed(2) + "%";
    assert.equal(await page.locator("#lumenCoveragePct").textContent(), pct);
    assert.equal(await page.locator("#lumenKeyframesCount").textContent(), String(health.lumen_keyframes_count));
    assert.equal(health.lumen_grid.length, 24);
    const covered = health.lumen_grid.reduce((n, row) => n + row.toString(2).replaceAll("0", "").length, 0);
    assert.ok(covered > 0 && covered < 864);
    assert.equal((100 * covered / 864).toFixed(2) + "%", pct);
    await page.locator("#lumenMode").selectOption("mosaic");
    const ids = await page.locator("[id]").evaluateAll(all => all.map(e => e.id));
    assert.equal(new Set(ids).size, ids.length);
    assert.equal(ids.length, 347);
    const labels = await page.evaluate(() => window.av34Labels);
    assert.ok(await page.evaluate(() => window.av34Frames > 0), "test RTFR frames received");
    assert.ok(labels.length && labels.every(([label, dash, color]) =>
      label === "L9001 LOW" && dash === "6,4" && color === "#ffcf8b"), "secondary dash and ID");
    assert.equal(health.safety_first_active, true);
    assert.equal(await page.locator("#activeLesionCount").textContent(), String(health.active_lesion_count));
    assert.equal(await page.locator("#smallLesionRescuedCount").textContent(), String(health.small_lesion_rescued_count));
    const gain = health.odom_lcc_gain.toFixed(4) + "×";
    const radius = health.odom_radial_offset_mm.toFixed(3) + " mm";
    assert.equal(await page.locator("#odomLccGain").textContent(), gain);
    assert.equal(await page.locator("#odomRadialOffset").textContent(), radius);
    assert.equal(await page.locator("#odomDampedSteps").textContent(), String(health.odom_damped_steps));
    const summary = path.join(folder, mode + "-summary.html");
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 920 });
      const fits = await page.locator(".lesion-control").evaluate(e =>
        e.clientWidth > 0 && e.scrollWidth <= e.clientWidth + 1 && e.getBoundingClientRect().right <= innerWidth + 1);
      assert.ok(fits, "Safety-First controls fit viewport");
      await page.locator("#lumenCanvas").scrollIntoViewIfNeeded();
      await page.waitForFunction(() => {
        const c = document.querySelector("#lumenCanvas");
        if (c.width !== c.clientWidth) return false;
        const pixels = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
        let teal = 0, amber = 0;
        for (let i = 0; i < pixels.length; i += 4) {
          if (pixels[i] < 65 && pixels[i+1] > 95 && pixels[i+2] > 83) ++teal;
          if (pixels[i] > 90 && pixels[i+1] > 58 && pixels[i+2] < 75) ++amber;
        }
        return teal > 100 && amber > 200;
      });
      const overflow = await page.locator(".clinical-actions, #clinicalBundleBtn, .odom-readout, .boundary-readout, .boundary-row, .boundary-readout .safety-line, .phenotype-codes, .mosaic-readout, #lumenPanel, .specular-control, .specular-metrics")
        .evaluateAll(elements => elements.some(e => e.scrollWidth > e.clientWidth + 1));
      assert.equal(overflow, false);
      await page.locator("#opticalOverlayCanvas").scrollIntoViewIfNeeded();
      await page.waitForFunction(() => document.documentElement.scrollWidth <= innerWidth);
      // Check the actual rendered amber reticle around the same-frame normalized tip.
      await page.waitForFunction(([u, v]) => {
        const canvas = document.querySelector("#opticalOverlayCanvas");
        const w = canvas.width, h = canvas.height, scale = Math.min(w / 560, h / 480);
        const x = Math.round(w / 2 + (u - .5) * 560 * scale);
        const y = Math.round(h / 2 + (v - .5) * 480 * scale);
        const data = canvas.getContext("2d").getImageData(x - 17, y - 17, 35, 35).data;
        let amber = 0;
        for (let i = 0; i < data.length; i += 4)
          if (data[i] > 235 && data[i+1] > 145 && data[i+1] < 200 && data[i+2] < 135 && data[i+3] > 125) amber++;
        return amber > 25;
      }, [health.tool_tip_x, health.tool_tip_y]);
      const zipDownload = page.waitForEvent("download");
      await page.getByRole("button", {name: "Export Clinical Bundle (.ZIP)", exact: true}).click();
      const zip = await zipDownload;
      assert.equal(zip.suggestedFilename(), "clinical_bundle.zip");
      const target = path.join(folder, mode + "-" + width + ".zip");
      await zip.saveAs(target);
      execFileSync(process.env.PYTHON || "python", ["-c", String.raw`
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from experiments.benchmark_av33 import verify_bundle
raw = Path(sys.argv[1]).read_bytes()
verify_bundle(raw)
with ZipFile(BytesIO(raw)) as archive:
    Path(sys.argv[2]).write_bytes(archive.read("clinical_summary.html"))
`, target, summary], {cwd:root, windowsHide:true});
    }
    const exported = await (await page.request.get(origin + "/api/health")).json();
    assert.equal(exported.clinical_bundle_exports, health.clinical_bundle_exports + 2);
    const download = page.waitForEvent("download");
    await page.locator("#exportBtn").click();
    const file = path.join(folder, mode + ".html");
    await (await download).saveAs(file);
    await page.goto("about:blank");
    offline = true;
    await page.goto(pathToFileURL(file).href);
    const text = await page.locator("#instrumentReport").textContent();
    assert.ok(text.includes(distance) && text.includes("器械遮挡保护：形态学读数已冻结"));
    const multi = await page.locator("#multiLesionReport").textContent();
    for (const label of ["Safety-First ON", "活跃病灶 " + health.active_lesion_count,
                         "微小目标挽救 " + health.small_lesion_rescued_count]) assert.ok(multi.includes(label), label);
    const odometry = await page.locator("#odometryReport").textContent();
    assert.ok(odometry.includes(gain) && odometry.includes(radius));
    const boundary = await page.locator("#boundaryReport").textContent();
    for (const value of [diameter, score.toFixed(3), tier, "器械交互冻结"]) assert.ok(boundary.includes(value), value);
    const specular = await page.locator("#specularReport").textContent();
    for (const label of ["Specular Restore", "ON", "修复像素 " + restored, time])
      assert.ok(specular.includes(label), label);
    const report = await page.locator("#mosaicReport").textContent();
    for (const label of [paris, nice, pct, "空间关键帧 " + health.lumen_keyframes_count, "器械交互冻结"])
      assert.ok(report.includes(label), label);
    const heat = await page.locator("#mosaicReport svg path").evaluateAll(paths =>
      paths.map(p => p.getAttribute("d").split("M").length - 1));
    assert.deepEqual(heat, [864 - covered, covered]);
    await page.goto(pathToFileURL(summary).href);
    assert.ok((await page.locator("body").textContent()).includes("安全优先 开 · 活跃病灶 " + health.active_lesion_count));
    const panel = page.locator("details").first();
    assert.ok((await panel.textContent()).includes(radius));
    await panel.locator("summary").click();
    assert.equal(await panel.evaluate(el => el.open), false);
    assert.deepEqual(errors, []);
    assert.deepEqual(external, []);
    console.log(mode, "390/1280 px, P41 Safety-First OFF/ON, secondary dashed ID, ZIP and offline readback, boundary band, size tier, interval, reticle, mm, frozen Paris/NICE, mosaic pixels, specular OFF/ON and readout, offline HTML, 0 errors, 0 external requests");
  } catch (error) {
    console.error(mode, errors, external, await page.evaluate(() => ["notice", "statePill", "lumenBackend",
      "toolState", "toolDistance", "workflowPhase"].map(id => document.getElementById(id)?.textContent)));
    throw error;
  } finally {
    await context.close();
  }
}

async function main() {
  const folder = fs.mkdtempSync(path.join(root, "tmp-av29-browser-"));
  let browser, server;
  try {
    const [port, exe, model] = JSON.parse(execFileSync(process.env.PYTHON || "python", ["-c", fixture, folder],
      { cwd: root, encoding: "utf8" }));
    const origin = "http://127.0.0.1:" + port;
    server = spawn(path.join(root, "cpp_engine/build/rt_engine_cli.exe"), [
      "--serve", "--port", String(port), "--web-dir", path.join(root, "web"), "--model", model,
      "--stream-codec", "mjpeg", "--audio-source", "off", "--ep", "cpu", "--threads", "2",
      "--gpu-preprocess", "cpu", "--detect-interval", "1", "--latency-target-ms", "5000", "--watchdog-timeout-ms", "5000", "--igtl-port", "0",
      "--camera-fx", "500", "--camera-fy", "500", "--camera-cx", "280", "--camera-cy", "240",
      "--working-dist-mm", "30"], { cwd: folder, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
    server.stderr.on("data", () => {});
    server.stdout.resume();
    const deadline = Date.now() + 20000;
    while (true) {
      if (server.exitCode !== null || Date.now() >= deadline) throw Error("CLI startup");
      const health = await fetch(origin + "/api/health", {signal: AbortSignal.timeout(1200)}).catch(() => null);
      if (health?.ok && (await health.json()).schema_version === 41) break;
      await new Promise(resolve => setTimeout(resolve, 150));
    }
    browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || exe, headless: true,
      args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu-shader-disk-cache"] });
    for (const mode of ["webgl2", "canvas2d"]) await check(browser, origin, folder, mode);
  } finally {
    if (browser) await browser.close();
    if (server && server.exitCode === null && !server.signalCode) {
      const exit = once(server, "exit");
      server.kill();
      await exit;
    }
    fs.rmSync(folder, {recursive: true, force: true, maxRetries: 8});
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
