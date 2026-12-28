(() => {
  "use strict";

  const WINDOW_LIMIT = 120;
  const API_ORIGIN =
    window.location.port === "2001"
      ? ""
      : `${window.location.protocol}//${window.location.hostname || "127.0.0.1"}:2001`;
  const WS_URL = (() => {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    if (window.location.port === "2001") {
      return `${protocol}//${window.location.host}/ws/compare`;
    }
    return `${protocol}//${window.location.hostname || "127.0.0.1"}:2001/ws/compare`;
  })();

  const STATE_LABELS = {
    idle: "IDLE",
    starting: "STARTING",
    running: "RUNNING",
    paused: "PAUSED",
    finished: "FINISHED",
    error: "ERROR",
  };

  const COLOR = {
    plotBg: "#14191D",
    grid: "rgba(255, 255, 255, 0.055)",
    axis: "#2C333A",
    tick: "#7C8893",
    caption: "#66727D",
    baseline: "#E5484D",
    optimized: "#2FBF9F",
    warn: "#D9A441",
  };

  const dom = {
    connection: document.getElementById("connection"),
    connectionText: document.getElementById("connectionText"),
    videoSelect: document.getElementById("videoSelect"),
    engineSelect: document.getElementById("engineSelect"),
    precisionSelect: document.getElementById("precisionSelect"),
    backendBadge: document.getElementById("backendBadge"),
    packetSize: document.getElementById("packetSize"),
    base64Saving: document.getElementById("base64Saving"),
    scanStatus: document.getElementById("scanStatus"),
    scanSpeed: document.getElementById("scanSpeed"),
    contourToggle: document.getElementById("contourToggle"),
    maskShape: document.getElementById("maskShape"),
    maskDiameter: document.getElementById("maskDiameter"),
    maskFrame: document.getElementById("maskFrame"),
    bboxExcess: document.getElementById("bboxExcess"),
    governorLevel: document.getElementById("governorLevel"),
    stage2Runs: document.getElementById("stage2Runs"),
    reidCount: document.getElementById("reidCount"),
    startBtn: document.getElementById("startBtn"),
    startBtnText: document.getElementById("startBtnText"),
    pauseBtn: document.getElementById("pauseBtn"),
    stepBtn: document.getElementById("stepBtn"),
    resetBtn: document.getElementById("resetBtn"),
    statePill: document.getElementById("statePill"),
    captureReadout: document.getElementById("captureReadout"),
    notice: document.getElementById("notice"),
    leftLatencyVal: document.getElementById("leftLatencyVal"),
    leftBacklogVal: document.getElementById("leftBacklogVal"),
    leftFrameVal: document.getElementById("leftFrameVal"),
    leftFooter: document.getElementById("leftFooter"),
    rightLatencyVal: document.getElementById("rightLatencyVal"),
    rightTrackVal: document.getElementById("rightTrackVal"),
    rightAreaVal: document.getElementById("rightAreaVal"),
    rightDroppedVal: document.getElementById("rightDroppedVal"),
    rightFrameVal: document.getElementById("rightFrameVal"),
    rightDwellVal: document.getElementById("rightDwellVal"),
    rightFooter: document.getElementById("rightFooter"),
    legendBaselineVal: document.getElementById("legendBaselineVal"),
    legendOptimizedVal: document.getElementById("legendOptimizedVal"),
    legendAreaVal: document.getElementById("legendAreaVal"),
    latencyChart: document.getElementById("latencyChart"),
    areaChart: document.getElementById("areaChart"),
    pipelineStatus: document.getElementById("pipelineStatus"),
    transportStatus: document.getElementById("transportStatus"),
    eventStatus: document.getElementById("eventStatus"),
    fovToggle: document.getElementById("fovToggle"),
    flowToggle: document.getElementById("flowToggle"),
    kalmanToggle: document.getElementById("kalmanToggle"),
    waterfall: document.getElementById("waterfall"),
    e2eDetailVal: document.getElementById("e2eDetailVal"),
    eventStream: document.getElementById("eventStream"),
    engineReadout: document.getElementById("engineReadout"),
    exportBtn: document.getElementById("exportBtn"),
  };

  let socket = null;
  let socketConnected = false;
  let reconnectTimer = null;
  let reconnectDelay = 800;
  let commandPending = false;
  let commandTimer = null;
  let appState = "idle";
  let videos = [];
  let videosLoaded = false;
  let latencySamples = [];
  let areaSamples = [];
  let sessionTelemetry = [];
  let lastLatencyLeftFrame = null;
  let lastLatencyRightFrame = null;
  let lastAreaFrame = null;
  let lastObservedId = null;
  let lastDegraded = null;
  let eventLog = [];
  let latestLeftFrame = null;
  let latestRightFrame = null;
  let latest = { left: null, right: null, totalFrames: 0, capturedFrames: 0, video: "" };
  let chartFrameRequested = false;
  let leftView = null;
  let rightView = null;
  let actualEngine = null;
  let modelPrecision = null;
  let rightDone = false;
  const headerDecoder = new TextDecoder("utf-8", { fatal: true });

  function showBackend(ep, binding, protocol) {
    const name = (ep || "--").replace(/ExecutionProvider$/, "");
    const io = typeof binding === "boolean" ? (binding ? "IoBinding | " : "Run | ") : "";
    dom.backendBadge.textContent = `EP: ${name} | ${io}${protocol}`;
  }

  const GOVERNOR = ["FULL", "BALANCED", "DEGRADED"];
  const overlayState = {
    contour: dom.contourToggle.checked,
    fov: true,
    flow: false,
    kalman: true,
  };

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function formatFixed(value, digits) {
    return isFiniteNumber(value) ? value.toFixed(digits) : "--";
  }

  function formatInteger(value) {
    return isFiniteNumber(value) ? String(Math.round(value)) : "--";
  }

  function padFrame(value) {
    return isFiniteNumber(value) ? String(Math.max(0, Math.round(value))).padStart(4, "0") : "--";
  }

  function formatMs(value) {
    return isFiniteNumber(value) ? `${value.toFixed(1)} ms` : "-- ms";
  }

  function formatPct(value) {
    return isFiniteNumber(value) ? `${value.toFixed(2)} %` : "-- %";
  }

  function formatTrackId(value) {
    return isFiniteNumber(value) ? `ID ${String(Math.round(value)).padStart(2, "0")}` : "--";
  }

  class VideoView {
    constructor(canvas, placeholder) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.placeholder = placeholder;
      this.image = null;
      this.loadToken = 0;
      this.pending = null;
      this.decoding = false;
      this.backing = document.createElement("canvas");
      this.cssWidth = 0;
      this.cssHeight = 0;
      this.dpr = 1;
      this.overlay = null;

      if (window.ResizeObserver) {
        this.observer = new ResizeObserver(() => this.resize());
        this.observer.observe(canvas);
      } else {
        window.addEventListener("resize", () => this.resize());
      }
      this.resize();
    }

    resize() {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width < 2 || rect.height < 2) {
        return;
      }
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const pixelWidth = Math.max(1, Math.round(rect.width * dpr));
      const pixelHeight = Math.max(1, Math.round(rect.height * dpr));
      if (this.canvas.width !== pixelWidth || this.canvas.height !== pixelHeight) {
        this.canvas.width = pixelWidth;
        this.canvas.height = pixelHeight;
      }
      this.cssWidth = rect.width;
      this.cssHeight = rect.height;
      this.dpr = dpr;
      this.draw();
    }

    reset() {
      this.loadToken += 1;
      this.pending = null;
      this.image = null;
      this.overlay = null;
      this.draw();
    }

    async updatePacket(blob, overlay) {
      this.pending = { blob, overlay, token: this.loadToken };
      if (this.decoding) return;
      this.decoding = true;
      while (this.pending) {
        const next = this.pending;
        this.pending = null;
        let bitmap;
        try {
          bitmap = await createImageBitmap(next.blob);
          if (next.token !== this.loadToken) continue;
          // Keep only a redraw surface for resize and debug layer toggles.
          const surface = this.backing;
          if (surface.width !== bitmap.width) surface.width = bitmap.width;
          if (surface.height !== bitmap.height) surface.height = bitmap.height;
          surface.getContext("2d").drawImage(bitmap, 0, 0);
          this.image = surface;
          this.overlay = next.overlay;
          this.draw();
        } catch (error) {
          if (next.token === this.loadToken) addEvent("Unable to render RTFR image.", "warn");
        } finally {
          if (bitmap) bitmap.close();
        }
      }
      this.decoding = false;
    }

    update(base64Jpeg, overlay = null) {
      if (!base64Jpeg) {
        return;
      }
      const token = ++this.loadToken;
      const image = new Image();
      image.onload = () => {
        if (token !== this.loadToken) {
          return;
        }
        this.image = image;
        this.overlay = overlay;
        this.draw();
      };
      image.onerror = () => {
        /* keep the previous frame if a single JPEG fails to decode */
      };
      image.src = `data:image/jpeg;base64,${base64Jpeg}`;
    }

    drawTracks(ctx, tracks, point, scale) {
      ctx.save();
      ctx.font = '12px ui-monospace, Consolas, monospace';
      for (const track of tracks) {
        const [x1, y1, x2, y2] = track.box;
        const [x, y] = point(x1, y1);
        const tag = !track.observed ? " PRED" : track.low_conf ? " LOW" : "";
        ctx.strokeStyle = !track.observed ? "#B8C2CC" : track.low_conf ? COLOR.warn : "#55D6B7";
        ctx.setLineDash([]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (const [tx, ty] of track.trajectory) ctx.lineTo(...point(tx, ty));
        ctx.stroke();
        ctx.lineWidth = 2;
        if (!track.observed) ctx.setLineDash([6, 3]);
        ctx.strokeRect(x, y, (x2 - x1) * scale, (y2 - y1) * scale);
        const label = `${formatTrackId(track.id)}${tag}`;
        const top = Math.max(0, y - 18);
        ctx.fillStyle = "#0F1316";
        ctx.fillRect(x, top, ctx.measureText(label).width + 8, 17);
        ctx.fillStyle = "#E6EBEF";
        ctx.fillText(label, x + 4, top + 13);
      }
      ctx.restore();
    }

    draw() {
      if (!this.ctx || this.cssWidth < 2 || this.cssHeight < 2) {
        return;
      }
      const ctx = this.ctx;
      const width = this.cssWidth;
      const height = this.cssHeight;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#0F1316";
      ctx.fillRect(0, 0, width, height);

      if (!this.image) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(width / 2 + 0.5, 0);
        ctx.lineTo(width / 2 + 0.5, height);
        ctx.moveTo(0, height / 2 + 0.5);
        ctx.lineTo(width, height / 2 + 0.5);
        ctx.stroke();
        ctx.fillStyle = "#6E7B86";
        ctx.font = '11px ui-monospace, "Cascadia Mono", Consolas, monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(this.placeholder, width / 2, height / 2);
        return;
      }

      const imageWidth = this.image.naturalWidth || this.image.width;
      const imageHeight = this.image.naturalHeight || this.image.height;
      if (imageWidth <= 0 || imageHeight <= 0) {
        return;
      }
      const scale = Math.min(width / imageWidth, height / imageHeight);
      const drawWidth = imageWidth * scale;
      const drawHeight = imageHeight * scale;
      const offsetX = (width - drawWidth) / 2;
      const offsetY = (height - drawHeight) / 2;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(this.image, offsetX, offsetY, drawWidth, drawHeight);
      this.drawOverlay(ctx, offsetX, offsetY, scale, imageWidth, imageHeight);
    }

    drawOverlay(ctx, offsetX, offsetY, scale, imageWidth, imageHeight) {
      const overlay = this.overlay;
      if (!overlay) {
        return;
      }
      const point = (x, y) => [offsetX + x * scale, offsetY + y * scale];
      const polygon = overlay.contour;
      if (overlayState.contour && overlay.primary_track_measured &&
          overlay.mask_track_id === overlay.primary_track_id && Array.isArray(polygon) &&
          polygon.length >= 3 && polygon.length <= 24 && polygon.every((xy) =>
            Array.isArray(xy) && xy.length === 2 && xy.every((v) => isFiniteNumber(v) && v >= 0 && v <= 1))) {
        ctx.save();
        ctx.beginPath();
        for (const [x, y] of polygon) ctx.lineTo(...point(x * imageWidth, y * imageHeight));
        ctx.closePath();
        ctx.fillStyle = "rgba(32, 174, 141, 0.25)";
        ctx.fill();
        ctx.strokeStyle = "#20AE8D";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.restore();
      }
      if (overlay.packet_bytes) this.drawTracks(ctx, overlay.tracks, point, scale);
      if (overlayState.fov && overlay.fov) {
        const fov = overlay.fov;
        ctx.save();
        ctx.strokeStyle = "rgba(108, 173, 211, 0.9)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(offsetX + fov.x * scale, offsetY + fov.y * scale, fov.width * scale, fov.height * scale);
        ctx.restore();
      }
      if (overlayState.flow && Array.isArray(overlay.flow_vectors)) {
        ctx.save();
        ctx.strokeStyle = "rgba(98, 221, 224, 0.72)";
        ctx.fillStyle = "rgba(98, 221, 224, 0.82)";
        ctx.lineWidth = 1;
        for (const vector of overlay.flow_vectors) {
          const [x1, y1] = point(vector.x, vector.y);
          const [x2, y2] = point(vector.x + vector.dx, vector.y + vector.dy);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          const angle = Math.atan2(y2 - y1, x2 - x1);
          const size = 4;
          ctx.beginPath();
          ctx.moveTo(x2, y2);
          ctx.lineTo(x2 - size * Math.cos(angle - 0.45), y2 - size * Math.sin(angle - 0.45));
          ctx.lineTo(x2 - size * Math.cos(angle + 0.45), y2 - size * Math.sin(angle + 0.45));
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      }
      if (overlayState.kalman && Array.isArray(overlay.tracks)) {
        ctx.save();
        ctx.strokeStyle = "rgba(217, 164, 65, 0.95)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([6, 3]);
        for (const track of overlay.tracks) {
          const box = track.predicted_bbox;
          if (!Array.isArray(box) || box.length < 4) {
            continue;
          }
          ctx.strokeRect(offsetX + box[0] * scale, offsetY + box[1] * scale, (box[2] - box[0]) * scale, (box[3] - box[1]) * scale);
        }
        ctx.restore();
      }
    }
  }

  function setNotice(text, level = "info") {
    dom.notice.textContent = text;
    dom.notice.dataset.level = level;
    dom.eventStatus.textContent = text;
  }

  function addEvent(text, level = "info") {
    const timestamp = new Date().toLocaleTimeString([], { hour12: false });
    eventLog.push({ timestamp, text: String(text), level });
    if (eventLog.length > 200) {
      eventLog.shift();
    }
    if (!dom.eventStream) {
      return;
    }
    const item = document.createElement("div");
    item.className = "event-item";
    item.dataset.level = level;
    const time = document.createElement("span");
    time.className = "event-time mono";
    time.textContent = timestamp;
    const content = document.createElement("span");
    content.className = "event-text";
    content.textContent = text;
    item.append(time, content);
    dom.eventStream.appendChild(item);
    while (dom.eventStream.children.length > 200) {
      dom.eventStream.removeChild(dom.eventStream.firstChild);
    }
    dom.eventStream.scrollTop = dom.eventStream.scrollHeight;
  }

  function updateWaterfall(right) {
    const stages = ["decode", "quality", "preprocess", "infer", "postprocess", "tracker", "pack"];
    const values = stages.map((stage) => right && right[`${stage}_ms`]);
    const max = Math.max(1, ...values.filter(isFiniteNumber));
    stages.forEach((stage, index) => {
      const row = dom.waterfall && dom.waterfall.querySelector(`[data-stage="${stage}"]`);
      if (!row) {
        return;
      }
      const value = values[index];
      row.querySelector("b").textContent = formatMs(value);
      row.title = isFiniteNumber(value) ? `${row.firstElementChild.textContent}: ${value.toFixed(3)} ms` : "";
      row.querySelector("i").style.width = isFiniteNumber(value) ? `${clamp(value / max, 0, 1) * 100}%` : "0%";
    });
    dom.e2eDetailVal.textContent = right && isFiniteNumber(right.e2e_latency_ms)
      ? `${right.e2e_latency_ms.toFixed(1)} ms E2E`
      : "-- ms E2E";
  }

  function setConnection(state, text) {
    dom.connection.dataset.state = state;
    dom.connectionText.textContent = text;
    dom.transportStatus.textContent = text.toUpperCase();
  }

  function updateSessionReadout() {
    if (latest.totalFrames > 0) {
      dom.captureReadout.textContent = `${padFrame(latest.capturedFrames)} / ${padFrame(latest.totalFrames)}`;
    } else {
      dom.captureReadout.textContent = "-- / --";
    }
  }

  function updatePipelineStatus() {
    const label = latest.video ? `${latest.video} · ` : "";
    if (appState === "starting") {
      dom.pipelineStatus.textContent = "Loading model and opening video";
    } else if (appState === "running") {
      if (latest.totalFrames > 0 && latest.capturedFrames >= latest.totalFrames) {
        dom.pipelineStatus.textContent = `${label}capture complete · baseline queue draining`;
      } else {
        dom.pipelineStatus.textContent = `${label}capture active · queue draining`;
      }
    } else if (appState === "paused") {
      const counts =
        latest.totalFrames > 0 ? ` · ${latest.capturedFrames}/${latest.totalFrames}` : "";
      dom.pipelineStatus.textContent = `${label}paused${counts} · step available`;
    } else if (appState === "finished") {
      dom.pipelineStatus.textContent = `${label}complete · ${latest.totalFrames} source frames`;
    } else if (appState === "error") {
      dom.pipelineStatus.textContent = "Pipeline error";
    } else {
      dom.pipelineStatus.textContent = "No active session";
    }
  }

  function updateButtons() {
    const connected = socketConnected;
    const settled =
      appState === "idle" || appState === "finished" || appState === "error";
    const startEnabled =
      connected && !commandPending && videos.length > 0 && settled;
    dom.startBtn.disabled = !startEnabled;
    dom.startBtnText.textContent = appState === "starting" ? "Starting..." : "Start";
    dom.videoSelect.disabled = !(connected && videos.length > 0 && settled);
    dom.engineSelect.disabled = !(connected && settled);
    dom.precisionSelect.disabled = !connected || commandPending || appState === "starting" ||
      (!settled && rightDone) || !modelPrecision;
    dom.pauseBtn.disabled =
      !connected ||
      commandPending ||
      !(appState === "running" || appState === "paused");
    dom.pauseBtn.textContent = appState === "paused" ? "Resume" : "Pause";
    dom.stepBtn.disabled =
      !connected || commandPending || appState !== "paused";
    dom.resetBtn.disabled = !connected || commandPending || appState === "starting";
    dom.exportBtn.disabled = sessionTelemetry.length === 0;
  }

  function applyState(state, errorText) {
    if (!STATE_LABELS[state]) {
      state = "idle";
    }
    appState = state;
    dom.statePill.textContent = STATE_LABELS[state];
    dom.statePill.dataset.state = state;
    if (errorText) {
      setNotice(errorText, "error");
    }
    updateButtons();
    updatePipelineStatus();
  }

  function updateScanQc(right) {
    const status = ["NORMAL", "CAUTION", "RAPID"][right?.withdrawal_status];
    dom.scanStatus.textContent = status || "--";
    if (status) dom.scanStatus.dataset.level = status;
    else delete dom.scanStatus.dataset.level;
    dom.scanSpeed.textContent = `${formatFixed(right?.camera_sweep_px_s, 1)} px/s`;
    dom.reidCount.textContent = formatInteger(right?.reid_recoveries);
    dom.maskShape.textContent = `${formatPct(right?.mask_area_pct)} / ${formatFixed(right?.circularity, 3)}`;
    dom.maskDiameter.textContent = formatPct(right?.mask_eq_diameter_pct);
    dom.maskFrame.textContent = padFrame(right?.mask_frame_index);
    dom.bboxExcess.textContent = formatPct(right?.bbox_overestimation_pct);
    dom.stage2Runs.textContent = formatInteger(right?.stage2_runs);
    const level = GOVERNOR[right?.governor_level];
    dom.governorLevel.textContent = level || "--";
    if (level) dom.governorLevel.dataset.level = level;
    else delete dom.governorLevel.dataset.level;
  }

  function recordScanEvents(right, previous) {
    const enteredRapid = right.withdrawal_status === 2 && previous?.withdrawal_status !== 2;
    const alarms = (right.rapid_events ?? 0) - (previous?.rapid_events ?? 0);
    if (enteredRapid || alarms > 0) {
      const detail = right.withdrawal_status === 2
        ? `${formatFixed(right.camera_sweep_px_s, 1)} px/s with blur`
        : "between received frames";
      addEvent(`Scan Speed QC: RAPID (${detail}). Total alerts: ${formatInteger(right.rapid_events)}.`, "warn");
    }
    const recovered = (right.reid_recoveries ?? 0) - (previous?.reid_recoveries ?? 0);
    if (recovered > 0) {
      addEvent(`Re-ID recovered ${recovered} after occlusion. Total: ${right.reid_recoveries}.`, "good");
    }
  }

  function updateHud(left, right) {
    updateScanQc(right);
    dom.leftLatencyVal.textContent = formatFixed(left && left.e2e_latency_ms, 1);
    dom.leftBacklogVal.textContent = formatInteger(left && left.backlog_frames);
    dom.leftFrameVal.textContent = padFrame(left && left.frame_index);
    if (left) {
      const detections = formatInteger(left.detections);
      dom.leftFooter.textContent = `FIFO QUEUE · FRAME ${padFrame(left.frame_index)} · DETECTIONS ${detections}`;
    }

    dom.rightLatencyVal.textContent = formatFixed(right && right.e2e_latency_ms, 1);
    dom.rightTrackVal.textContent = formatTrackId(right && right.primary_track_id);
    dom.rightAreaVal.textContent = formatFixed(right && right.norm_area_pct, 2);
    dom.rightDroppedVal.textContent = formatInteger(right && right.dropped_frames);
    dom.rightFrameVal.textContent = padFrame(right && right.frame_index);
    dom.rightDwellVal.textContent = isFiniteNumber(right && right.dwell_sec)
      ? `${right.dwell_sec.toFixed(1)} s`
      : "--";
    if (right && right.packet_bytes) {
      const base64Bytes = 4 * Math.ceil(right.payload_bytes / 3);
      dom.packetSize.textContent = `${(right.packet_bytes / 1000).toFixed(2)} KB`;
      dom.base64Saving.textContent = `${((1 - right.payload_bytes / base64Bytes) * 100).toFixed(1)} %`;
      showBackend(right.active_ep, right.io_binding, "BIN");
    }
    if (right) {
      let tracking = "NO ACTIVE TRACK";
      if (isFiniteNumber(right.primary_track_id)) {
        if (!right.primary_track_measured) {
          tracking = "PREDICTED";
        } else if (right.primary_low_conf) {
          tracking = "LOW-CONF MATCH";
        } else {
          tracking = "MEASURED";
        }
      }
      const engineLabel = actualEngine === "cpp" ? "C++20 RTFR" : "PYTHON RING";
      dom.rightFooter.textContent = `${engineLabel} · ${tracking} · SWITCHES ${formatInteger(right.id_switches)}`;
    }
    updateWaterfall(right);
  }

  function clearHud() {
    updateScanQc(null);
    dom.leftLatencyVal.textContent = "--";
    dom.leftBacklogVal.textContent = "--";
    dom.leftFrameVal.textContent = "--";
    dom.leftFooter.textContent = "FIFO QUEUE · WAITING";
    dom.rightLatencyVal.textContent = "--";
    dom.rightTrackVal.textContent = "--";
    dom.rightAreaVal.textContent = "--";
    dom.rightDroppedVal.textContent = "--";
    dom.rightFrameVal.textContent = "--";
    dom.rightDwellVal.textContent = "--";
    dom.rightFooter.textContent = "RIGHT ENGINE · WAITING";
    dom.packetSize.textContent = "-- KB";
    dom.base64Saving.textContent = "-- %";
    showBackend(null, null, "--");
    rightDone = false;
    updateWaterfall(null);
  }

  function updateLegends() {
    const lastLatency = latencySamples[latencySamples.length - 1];
    dom.legendBaselineVal.textContent = formatMs(lastLatency && lastLatency.baseline);
    dom.legendOptimizedVal.textContent = formatMs(lastLatency && lastLatency.optimized);
    let lastArea = null;
    for (let i = areaSamples.length - 1; i >= 0; i -= 1) {
      if (isFiniteNumber(areaSamples[i].value)) {
        lastArea = areaSamples[i];
        break;
      }
    }
    dom.legendAreaVal.textContent = formatPct(lastArea && lastArea.value);
  }

  function clearTelemetry() {
    latencySamples = [];
    areaSamples = [];
    sessionTelemetry = [];
    lastLatencyLeftFrame = null;
    lastLatencyRightFrame = null;
    lastAreaFrame = null;
    lastObservedId = null;
    lastDegraded = null;
    eventLog = [];
    if (dom.eventStream) {
      dom.eventStream.textContent = "";
    }
    actualEngine = null;
    dom.engineReadout.textContent = `Requested ${dom.engineSelect.value === "cpp" ? "C++20" : "Python Ring"} · waiting for session`;
    latestLeftFrame = null;
    latestRightFrame = null;
    latest = { left: null, right: null, totalFrames: 0, capturedFrames: 0, video: dom.videoSelect.value || "" };
    clearHud();
    updateLegends();
    updateSessionReadout();
    updatePipelineStatus();
    if (leftView) {
      leftView.reset();
    }
    if (rightView) {
      rightView.reset();
    }
    scheduleChartRender();
  }

  function niceCeil(value) {
    if (!(value > 0)) {
      return 1;
    }
    const exponent = Math.floor(Math.log10(value));
    const base = Math.pow(10, exponent);
    const fraction = value / base;
    let nice;
    if (fraction <= 1) {
      nice = 1;
    } else if (fraction <= 2) {
      nice = 2;
    } else if (fraction <= 2.5) {
      nice = 2.5;
    } else if (fraction <= 5) {
      nice = 5;
    } else {
      nice = 10;
    }
    return nice * base;
  }

  function prepareChart(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) {
      return null;
    }
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.max(1, Math.round(rect.width * dpr));
    const pixelHeight = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    ctx.fillStyle = COLOR.plotBg;
    ctx.fillRect(0, 0, rect.width, rect.height);
    return { ctx, width: rect.width, height: rect.height };
  }

  function chartGeometry(width, height) {
    const left = 46;
    const right = width - 12;
    const top = 14;
    const bottom = height - 24;
    return {
      left,
      right,
      top,
      bottom,
      plotWidth: Math.max(1, right - left),
      plotHeight: Math.max(1, bottom - top),
    };
  }

  function formatAxisValue(value, yMax) {
    if (value === 0) {
      return "0";
    }
    if (yMax >= 5000) {
      return `${Number((value / 1000).toFixed(2))}k`;
    }
    if (yMax <= 25) {
      return String(Number(value.toFixed(1)));
    }
    return String(Number(value.toFixed(0)));
  }

  function drawAxes(ctx, geo, yMax, width, height) {
    ctx.strokeStyle = COLOR.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 6; i += 1) {
      const x = Math.round(geo.left + (geo.plotWidth * i) / 6) + 0.5;
      ctx.moveTo(x, geo.top);
      ctx.lineTo(x, geo.bottom);
    }
    for (let i = 0; i <= 4; i += 1) {
      const y = Math.round(geo.top + (geo.plotHeight * i) / 4) + 0.5;
      ctx.moveTo(geo.left, y);
      ctx.lineTo(geo.right, y);
    }
    ctx.stroke();

    ctx.strokeStyle = COLOR.axis;
    ctx.strokeRect(geo.left + 0.5, geo.top + 0.5, geo.plotWidth, geo.plotHeight);

    ctx.fillStyle = COLOR.tick;
    ctx.font = '10px ui-monospace, "Cascadia Mono", Consolas, monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i += 1) {
      const value = yMax * (1 - i / 4);
      const y = geo.top + (geo.plotHeight * i) / 4;
      ctx.fillText(formatAxisValue(value, yMax), geo.left - 7, y);
    }

    ctx.fillStyle = COLOR.caption;
    ctx.font = '9px ui-monospace, "Cascadia Mono", Consolas, monospace';
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.fillText("120-SAMPLE WINDOW", geo.left, height - 6);
    ctx.textAlign = "right";
    ctx.fillText("LATEST", geo.right, height - 6);
  }

  function xForSlot(slot, geo) {
    return geo.left + (geo.plotWidth * clamp(slot, 0, WINDOW_LIMIT - 1)) / (WINDOW_LIMIT - 1);
  }

  function drawSeries(ctx, points, getter, geo, yMax, color, lineWidth) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    let started = false;
    let lastPoint = null;
    const offset = WINDOW_LIMIT - points.length;
    for (let i = 0; i < points.length; i += 1) {
      const value = getter(points[i]);
      if (!isFiniteNumber(value)) {
        started = false;
        continue;
      }
      const x = xForSlot(offset + i, geo);
      const ratio = clamp(value / yMax, 0, 1);
      const y = geo.bottom - ratio * geo.plotHeight;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastPoint = { x, y };
    }
    ctx.stroke();
    if (lastPoint) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(lastPoint.x, lastPoint.y, lineWidth + 0.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawNoData(ctx, geo, message) {
    ctx.fillStyle = COLOR.caption;
    ctx.font = '10px ui-monospace, "Cascadia Mono", Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(message, geo.left + geo.plotWidth / 2, geo.top + geo.plotHeight / 2);
  }

  function drawLatencyChart() {
    const prepared = prepareChart(dom.latencyChart);
    if (!prepared) {
      return;
    }
    const { ctx, width, height } = prepared;
    const geo = chartGeometry(width, height);
    let maxValue = 0;
    for (const sample of latencySamples) {
      if (isFiniteNumber(sample.baseline)) {
        maxValue = Math.max(maxValue, sample.baseline);
      }
      if (isFiniteNumber(sample.optimized)) {
        maxValue = Math.max(maxValue, sample.optimized);
      }
    }
    const yMax = niceCeil(Math.max(maxValue * 1.08, 200));
    drawAxes(ctx, geo, yMax, width, height);

    if (150 <= yMax) {
      const targetY = geo.bottom - (150 / yMax) * geo.plotHeight;
      ctx.save();
      ctx.strokeStyle = "rgba(217, 164, 65, 0.55)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(geo.left, targetY);
      ctx.lineTo(geo.right, targetY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = COLOR.warn;
      ctx.font = '9px ui-monospace, "Cascadia Mono", Consolas, monospace';
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText("150 ms target", geo.right - 4, targetY - 3);
      ctx.restore();
    }

    if (latencySamples.length === 0) {
      drawNoData(ctx, geo, "No samples yet");
      return;
    }
    drawSeries(ctx, latencySamples, (sample) => sample.baseline, geo, yMax, COLOR.baseline, 1.7);
    drawSeries(ctx, latencySamples, (sample) => sample.optimized, geo, yMax, COLOR.optimized, 2.1);
  }

  function drawAreaChart() {
    const prepared = prepareChart(dom.areaChart);
    if (!prepared) {
      return;
    }
    const { ctx, width, height } = prepared;
    const geo = chartGeometry(width, height);
    let maxValue = 0;
    let hasValue = false;
    for (const sample of areaSamples) {
      if (isFiniteNumber(sample.value)) {
        hasValue = true;
        maxValue = Math.max(maxValue, sample.value);
      }
    }
    const yMax = maxValue <= 16 ? 16 : niceCeil(maxValue * 1.08);
    drawAxes(ctx, geo, yMax, width, height);

    if (areaSamples.length === 0) {
      drawNoData(ctx, geo, "No area samples yet");
      return;
    }

    const offset = WINDOW_LIMIT - areaSamples.length;
    let observedId = null;
    for (let i = 0; i < areaSamples.length; i += 1) {
      const sample = areaSamples[i];
      if (!isFiniteNumber(sample.id)) {
        continue;
      }
      if (observedId === null) {
        observedId = sample.id;
        continue;
      }
      if (sample.id !== observedId) {
        const x = xForSlot(offset + i, geo);
        ctx.save();
        ctx.strokeStyle = "rgba(217, 164, 65, 0.6)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(x, geo.top);
        ctx.lineTo(x, geo.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = COLOR.warn;
        ctx.font = '10px ui-monospace, "Cascadia Mono", Consolas, monospace';
        ctx.textBaseline = "top";
        ctx.textAlign = x > geo.right - 38 ? "right" : "left";
        ctx.fillText(`ID ${String(Math.round(sample.id)).padStart(2, "0")}`, x > geo.right - 38 ? x - 4 : x + 4, geo.top + 3);
        ctx.restore();
        observedId = sample.id;
      }
    }

    if (!hasValue) {
      drawNoData(ctx, geo, "No lesion area while no confirmed track");
      return;
    }
    drawSeries(ctx, areaSamples, (sample) => sample.value, geo, yMax, COLOR.optimized, 2.1);
  }

  function renderCharts() {
    drawLatencyChart();
    drawAreaChart();
  }

  function scheduleChartRender() {
    if (chartFrameRequested) {
      return;
    }
    chartFrameRequested = true;
    window.requestAnimationFrame(() => {
      chartFrameRequested = false;
      renderCharts();
    });
  }

  function handleHello(message) {
    clearTelemetry();
    commandPending = false;
    latest.video = dom.videoSelect.value || "";
    applyState("idle");
    if (videos.length > 0) {
      setNotice("Backend connected. Select a video and press Start.", "info");
    } else if (videosLoaded) {
      if (dom.notice.dataset.level !== "error") {
        setNotice("Backend connected, but no test videos are available.", "error");
      }
    } else {
      setNotice("Backend connected. Loading video list.", "info");
    }
    updateSessionReadout();
    addEvent("WebSocket connected; waiting for a comparison session.");
  }

  function handleAck(message) {
    commandPending = false;
    if (commandTimer) {
      window.clearTimeout(commandTimer);
      commandTimer = null;
    }
    const action = message.action;
    const state = STATE_LABELS[message.state] ? message.state : null;
    if (action === "reset") {
      clearTelemetry();
      applyState("idle");
      setNotice("Session reset. Ready for a new comparison.", "info");
    } else if (action === "start") {
      applyState("starting");
      setNotice(`Starting ${dom.videoSelect.value} · opening ${dom.engineSelect.options[dom.engineSelect.selectedIndex].text}.`, "info");
      addEvent(`Start requested: ${dom.engineSelect.value === "cpp" ? "C++20 RTFR" : "Python Ring"}.`);
    } else if (action === "config") {
      dom.precisionSelect.value = message.model_precision;
      const label = dom.precisionSelect.selectedOptions[0].text;
      setNotice(`Right model: ${label}. Takes effect on the next frame.`);
      addEvent(`Right model changed to ${label}.`);
      updateButtons();
    } else if (action === "pause") {
      applyState(state || "paused");
      setNotice("Paused. Step advances each active engine by one frame.", "info");
    } else if (action === "resume") {
      applyState(state || "running");
      setNotice("Capture clock resumed at 25 FPS.", "info");
    } else if (action === "step") {
      applyState(state || "paused");
      setNotice("Stepped. Baseline takes the next queued frame.", "info");
    } else {
      updateButtons();
    }
  }

  function handleStatus(message) {
    const previous = appState;
    rightDone = Boolean(message.right_done);
    if (Array.isArray(message.available_models)) {
      for (const option of dom.precisionSelect.options) {
        option.disabled = !message.available_models.includes(option.value);
      }
    }
    const changed = modelPrecision !== message.model_precision;
    modelPrecision = message.model_precision;
    if (modelPrecision) dom.precisionSelect.value = modelPrecision;
    if (message.active_ep && (changed || actualEngine !== message.active_engine)) {
      showBackend(message.active_ep, null, message.active_engine === "cpp" ? "BIN" : "JSON");
    }
    if (message.video) {
      latest.video = message.video;
    }
    if (isFiniteNumber(message.total_frames) && message.total_frames > 0) {
      latest.totalFrames = message.total_frames;
    }
    if (isFiniteNumber(message.captured_frames)) {
      latest.capturedFrames = message.captured_frames;
    }
    updateSessionReadout();
    if (message.state === "error") {
      applyState("error", message.error || "Pipeline error");
      return;
    }
    if (message.active_engine) {
      actualEngine = message.active_engine;
      const requested = message.requested_engine === "cpp" ? "C++20" : "Python Ring";
      const active = actualEngine === "cpp" ? "C++20 RTFR" : "Python Ring";
      dom.engineReadout.textContent = `Requested ${requested} · active ${active}`;
      if (message.fallback_reason) {
        dom.engineReadout.textContent += ` · fallback: ${message.fallback_reason}`;
        setNotice(`C++ unavailable; using Python Ring (${message.fallback_reason}).`, "warn");
        addEvent(`Engine fallback: ${message.fallback_reason}.`, "warn");
      }
    }
    if (STATE_LABELS[message.state]) {
      applyState(message.state);
    }
    if (message.state === "running" && previous === "starting") {
      const active = actualEngine === "cpp" ? "C++20 RTFR" : "Python Ring";
      setNotice(`Baseline capture at 25 FPS. Right side uses ${active}.`, "info");
      addEvent(`Session running with ${active}.`);
    } else if (message.state === "finished" && previous !== "finished") {
      setNotice("Capture complete and both pipelines drained. Reset or Start to run again.", "good");
      addEvent("Session finished; both pipelines drained.", "good");
    } else if (message.state === "error") {
      setNotice(message.error || "Pipeline error", "error");
    }
  }

  function handlePacket(buffer) {
    const view = new DataView(buffer);
    if (buffer.byteLength < 12 || view.getUint32(0) !== 0x52544652) {
      throw new Error("Invalid RTFR magic");
    }
    const length = view.getUint32(4, true);
    const offset = 8 + length;
    if (length < 2 || offset > buffer.byteLength - 4) throw new Error("Invalid RTFR length");
    const header = JSON.parse(headerDecoder.decode(new Uint8Array(buffer, 8, length)));
    const jpegSlice = new Uint8Array(buffer, offset);
    if (!Number.isInteger(header.frame_index) || !header.telemetry ||
        !Array.isArray(header.tracks) || !Array.isArray(header.flow_vectors) ||
        header.payload_bytes !== jpegSlice.byteLength || view.getUint16(offset) !== 0xffd8 ||
        view.getUint16(buffer.byteLength - 2) !== 0xffd9) {
      throw new Error("Invalid RTFR payload");
    }
    const { telemetry, ...frame } = header;
    const right = { ...telemetry, ...frame, packet_bytes: buffer.byteLength };
    const blob = new Blob([jpegSlice], { type: "image/jpeg" });
    handleFrame({ right }, blob);
  }

  function handleFrame(message, blob = null) {
    if (!message || (!message.left && !message.right)) {
      return;
    }
    const left = message.left;
    const right = message.right;
    if (left) {
      latest.left = left;
    }
    if (right) {
      if (right.frame_index !== latestRightFrame) recordScanEvents(right, latest.right);
      latest.right = right;
    }
    if (message.video) {
      latest.video = message.video;
    }
    if (isFiniteNumber(message.total_frames)) {
      latest.totalFrames = message.total_frames;
    }
    if (isFiniteNumber(message.captured_frames)) {
      latest.capturedFrames = message.captured_frames;
    }
    if (message.state && STATE_LABELS[message.state] && message.state !== appState) {
      applyState(message.state);
    }
    updateSessionReadout();
    updatePipelineStatus();

    if (left && left.frame_index !== latestLeftFrame) {
      latestLeftFrame = left.frame_index;
      if (leftView) {
        leftView.update(left.jpeg_base64);
      }
    }
    if (right && right.frame_index !== latestRightFrame) {
      latestRightFrame = right.frame_index;
      if (blob) {
        rightView.updatePacket(blob, right);
      } else {
        rightView.update(right.jpeg_base64, right);
      }
    }

    updateHud(latest.left, latest.right);

    const newLeft = left && left.frame_index !== lastLatencyLeftFrame;
    const newRight = right && right.frame_index !== lastLatencyRightFrame;
    if (newLeft || newRight) {
      if (newLeft) {
        lastLatencyLeftFrame = left.frame_index;
      }
      if (newRight) {
        lastLatencyRightFrame = right.frame_index;
      }
      latencySamples.push({
        baseline: isFiniteNumber(latest.left && latest.left.e2e_latency_ms) ? latest.left.e2e_latency_ms : null,
        optimized: isFiniteNumber(latest.right && latest.right.e2e_latency_ms) ? latest.right.e2e_latency_ms : null,
      });
      if (latencySamples.length > WINDOW_LIMIT) {
        latencySamples.shift();
      }
    }

    if (right && right.frame_index !== lastAreaFrame) {
      lastAreaFrame = right.frame_index;
      areaSamples.push({
        frame: right.frame_index,
        value: isFiniteNumber(right.norm_area_pct) ? right.norm_area_pct : null,
        id: isFiniteNumber(right.primary_track_id) ? right.primary_track_id : null,
      });
      if (areaSamples.length > WINDOW_LIMIT) {
        areaSamples.shift();
      }
      if (isFiniteNumber(right.primary_track_id)) {
        if (lastObservedId !== null && right.primary_track_id !== lastObservedId) {
          addEvent(`Primary track switched from ID ${lastObservedId} to ID ${right.primary_track_id}.`, "warn");
        }
        lastObservedId = right.primary_track_id;
      }
      if (isFiniteNumber(right.is_degraded) || typeof right.is_degraded === "boolean") {
        if (lastDegraded !== null && Boolean(right.is_degraded) !== lastDegraded) {
          addEvent(Boolean(right.is_degraded) ? "Image quality degraded." : "Image quality recovered.", Boolean(right.is_degraded) ? "warn" : "good");
        }
        lastDegraded = Boolean(right.is_degraded);
      }
    }

    if (right && newRight) {
      dom.exportBtn.disabled = false;
      sessionTelemetry.push({
        frame: right.frame_index,
        latency: right.e2e_latency_ms,
        area: right.norm_area_pct,
        maskFrame: right.mask_frame_index,
        maskArea: right.mask_area_pct,
        diameter: right.mask_eq_diameter_pct,
        circularity: right.circularity,
        excess: right.bbox_overestimation_pct,
        level: right.governor_level,
        runs: right.stage2_runs,
        stages: {
          decode: right.decode_ms,
          quality: right.quality_ms,
          preprocess: right.preprocess_ms,
          infer: right.infer_ms,
          postprocess: right.postprocess_ms,
          tracker: right.tracker_ms,
          pack: right.pack_ms,
        },
      });
    }

    updateLegends();
    scheduleChartRender();
  }

  function handleError(message) {
    commandPending = false;
    if (commandTimer) {
      window.clearTimeout(commandTimer);
      commandTimer = null;
    }
    const text = message.message || "Request failed";
    if (message.action === "config") dom.precisionSelect.value = modelPrecision;
    addEvent(text, "error");
    if (message.action === "start") {
      applyState("error");
      setNotice(`Start failed: ${text}`, "error");
    } else {
      updateButtons();
      setNotice(text, "error");
    }
  }

  function handleMessage(raw) {
    let message;
    try {
      if (raw instanceof ArrayBuffer) {
        handlePacket(raw);
        return;
      }
      message = JSON.parse(raw);
    } catch (error) {
      setNotice("Received malformed telemetry message.", "error");
      return;
    }
    if (!message || typeof message.type !== "string") {
      return;
    }
    if (message.type === "hello") {
      handleHello(message);
    } else if (message.type === "ack") {
      handleAck(message);
    } else if (message.type === "status") {
      handleStatus(message);
    } else if (message.type === "frame") {
      handleFrame(message);
    } else if (message.type === "error") {
      handleError(message);
    }
  }

  function sendControl(payload) {
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setNotice("Backend is not connected.", "error");
      return false;
    }
    try {
      socket.send(JSON.stringify(payload));
      commandPending = true;
      if (commandTimer) {
        window.clearTimeout(commandTimer);
      }
      commandTimer = window.setTimeout(() => {
        commandPending = false;
        commandTimer = null;
        updateButtons();
      }, 1800);
      updateButtons();
      return true;
    } catch (error) {
      setNotice(`Unable to send command: ${error.message}`, "error");
      return false;
    }
  }

  function requestStart() {
    if (!socketConnected || appState === "starting" || !dom.videoSelect.value) {
      return;
    }
    clearTelemetry();
    latest.video = dom.videoSelect.value;
    if (sendControl({
      type: "start", video: dom.videoSelect.value, right_engine: dom.engineSelect.value,
      model_precision: dom.precisionSelect.value,
    })) {
      applyState("starting");
      setNotice(`Starting ${dom.videoSelect.value} · loading ${dom.engineSelect.options[dom.engineSelect.selectedIndex].text}.`, "info");
    }
  }

  function requestPauseToggle() {
    if (!socketConnected || commandPending) {
      return;
    }
    if (appState === "running") {
      if (sendControl({ type: "pause" })) {
        setNotice("Pause requested. Waiting for the in-flight frame to settle.", "info");
      }
    } else if (appState === "paused") {
      if (sendControl({ type: "resume" })) {
        setNotice("Resume requested.", "info");
      }
    }
  }

  function requestStep() {
    if (!socketConnected || commandPending || appState !== "paused") {
      return;
    }
    sendControl({ type: "step" });
  }

  function requestReset() {
    if (!socketConnected || commandPending || appState === "starting") {
      return;
    }
    if (sendControl({ type: "reset" })) {
      clearTelemetry();
      setNotice("Reset requested.", "info");
    }
  }

  function exportSummary() {
    const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[char]));
    const valid = sessionTelemetry.filter((item) => isFiniteNumber(item.latency));
    const average = valid.length ? valid.reduce((sum, item) => sum + item.latency, 0) / valid.length : null;
    const sorted = valid.map((item) => item.latency).sort((a, b) => a - b);
    const p95 = sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] : null;
    const rows = valid.slice(-200).map((item) => {
      const values = [item.frame, formatMs(item.latency), formatPct(item.area), padFrame(item.maskFrame),
        `${formatPct(item.maskArea)} / ${formatFixed(item.circularity, 3)}`, formatPct(item.diameter),
        formatPct(item.excess), GOVERNOR[item.level] || "--", formatInteger(item.runs),
        Object.values(item.stages).map(formatMs).join(" / ")];
      return `<tr>${values.map((value) => `<td>${escapeHtml(value)}</td>`).join("")}</tr>`;
    }).join("");
    const lastMask = valid.filter((item) => isFiniteNumber(item.maskArea)).at(-1);
    const qc = latest.right;
    const normal = qc ? qc.frame_index + 1 - qc.caution_frames - qc.rapid_frames : null;
    const summary = `<h2>Scan Speed QC</h2>
      <p>Native frames: NORMAL ${formatInteger(normal)} · CAUTION ${formatInteger(qc?.caution_frames)} · RAPID ${formatInteger(qc?.rapid_frames)}</p>
      <p>Rapid alerts: ${formatInteger(qc?.rapid_events)} · Re-ID Recoveries: ${formatInteger(qc?.reid_recoveries)}</p>
      <p>Image motion only. Not a physical withdrawal speed. Missing native metrics are shown as --.</p>
      <h2>Mask Area / Circularity</h2>
      <p>Last mask source: ${padFrame(lastMask?.maskFrame)} · Area EMA: ${formatPct(lastMask?.maskArea)} · Circularity: ${formatFixed(lastMask?.circularity, 3)} · Diameter: ${formatPct(lastMask?.diameter)} · BBox overestimate: ${formatPct(lastMask?.excess)}</p>
      <p>Mask estimates may repeat across frames. Area uses FOV area; diameter uses the FOV diagonal.</p>
      <h2>Load Governor</h2>
      <p>Last level: ${escapeHtml(GOVERNOR[qc?.governor_level] || "--")} · Stage 2 runs: ${formatInteger(qc?.stage2_runs)}</p>`;
    const html = `<!doctype html><html lang="en"><meta charset="utf-8"><title>Endoscope Summary</title><style>body{background:#181c20;color:#e6ebef;font:14px Segoe UI,Arial;padding:28px}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #38424b;padding:8px;text-align:left}code{color:#55d6b7}</style><h1>Endoscope RT Engine Summary</h1><p>Video: <code>${escapeHtml(latest.video || "--")}</code> · Active engine: <code>${escapeHtml(actualEngine || "--")}</code> · Samples: <code>${valid.length}</code></p><p>Average E2E: <code>${escapeHtml(formatMs(average))}</code> · P95: <code>${escapeHtml(formatMs(p95))}</code></p>${summary}<table><thead><tr><th>Frame</th><th>E2E</th><th>BBox area</th><th>Mask source</th><th>Mask Area / Circularity</th><th>Mask diameter</th><th>BBox overestimate</th><th>Load Governor</th><th>Stage 2 runs</th><th>Decode / Quality / Preprocess / Infer / Postprocess / Tracker / JPEG + RTFR</th></tr></thead><tbody>${rows}</tbody></table><h2>Events</h2><ul>${eventLog.map((item) => `<li><code>${escapeHtml(item.timestamp)}</code> ${escapeHtml(item.text)}</li>`).join("")}</ul></html>`;
    const blob = new Blob([html], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `endoscope-summary-${latest.video || "session"}.html`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
    addEvent("Offline HTML summary exported.", "good");
  }

  function scheduleReconnect() {
    if (reconnectTimer) {
      return;
    }
    reconnectTimer = window.setTimeout(() => {
      reconnectTimer = null;
      connectSocket();
    }, reconnectDelay);
    reconnectDelay = Math.min(5000, Math.round(reconnectDelay * 1.7));
  }

  function connectSocket() {
    if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
      return;
    }
    setConnection("connecting", "Connecting :2001");
    let current;
    try {
      current = new WebSocket(WS_URL);
      current.binaryType = "arraybuffer";
    } catch (error) {
      setConnection("error", "Connection failed");
      scheduleReconnect();
      return;
    }
    socket = current;

    current.onopen = () => {
      if (socket !== current) {
        return;
      }
      socketConnected = true;
      reconnectDelay = 800;
      commandPending = false;
      setConnection("connected", "Connected :2001");
      updateButtons();
    };

    current.onmessage = (event) => {
      if (socket !== current) {
        return;
      }
      handleMessage(event.data);
    };

    current.onerror = () => {
      if (socket !== current) {
        return;
      }
      setConnection("error", "Connection error");
    };

    current.onclose = () => {
      if (socket !== current) {
        return;
      }
      socket = null;
      socketConnected = false;
      commandPending = false;
      if (commandTimer) {
        window.clearTimeout(commandTimer);
        commandTimer = null;
      }
      setConnection("disconnected", "Disconnected · retrying");
      applyState("error");
      setNotice("Backend connection closed. Reconnecting to port 2001.", "error");
      scheduleReconnect();
    };
  }

  async function loadVideos() {
    try {
      const response = await fetch(`${API_ORIGIN}/api/videos`, { cache: "no-store" });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const payload = await response.json();
      videos = Array.isArray(payload.videos)
        ? payload.videos.filter((name) => typeof name === "string" && name.length > 0)
        : [];
    } catch (error) {
      videos = [];
      videosLoaded = true;
      dom.videoSelect.innerHTML = "";
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "Video list unavailable";
      dom.videoSelect.appendChild(option);
      dom.videoSelect.disabled = true;
      updateButtons();
      setNotice(`Unable to load videos: ${error.message}`, "error");
      return;
    }

    videosLoaded = true;
    dom.videoSelect.innerHTML = "";
    if (videos.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No videos found";
      dom.videoSelect.appendChild(option);
      dom.videoSelect.disabled = true;
      updateButtons();
      setNotice("No .mp4 test videos found in data/test_videos.", "error");
      return;
    }
    for (const name of videos) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      dom.videoSelect.appendChild(option);
    }
    dom.videoSelect.value = videos.includes("102.mp4") ? "102.mp4" : videos[0];
    if (socketConnected && appState === "idle") {
      setNotice("Backend connected. Select a video and press Start.", "info");
    }
    updateButtons();
  }

  function bindEvents() {
    dom.startBtn.addEventListener("click", requestStart);
    dom.pauseBtn.addEventListener("click", requestPauseToggle);
    dom.stepBtn.addEventListener("click", requestStep);
    dom.resetBtn.addEventListener("click", requestReset);
    dom.exportBtn.addEventListener("click", exportSummary);
    dom.contourToggle.addEventListener("change", () => {
      overlayState.contour = dom.contourToggle.checked;
      if (rightView) rightView.draw();
    });
    dom.fovToggle.addEventListener("change", () => {
      overlayState.fov = dom.fovToggle.checked;
      if (rightView) rightView.draw();
    });
    dom.flowToggle.addEventListener("change", () => {
      overlayState.flow = dom.flowToggle.checked;
      if (rightView) rightView.draw();
    });
    dom.kalmanToggle.addEventListener("change", () => {
      overlayState.kalman = dom.kalmanToggle.checked;
      if (rightView) rightView.draw();
    });
    dom.precisionSelect.addEventListener("change", () => {
      if (appState === "running" || appState === "paused") {
        if (!sendControl({ type: "config", model_precision: dom.precisionSelect.value })) {
          dom.precisionSelect.value = modelPrecision;
        }
      }
    });
    dom.videoSelect.addEventListener("change", () => {
      if (!["running", "paused", "starting"].includes(appState)) {
        clearTelemetry();
        latest.video = dom.videoSelect.value;
        updatePipelineStatus();
        setNotice(`Selected ${dom.videoSelect.value}. Press Start to run the comparison.`, "info");
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) {
        return;
      }
      const target = event.target;
      const tag = target && target.tagName ? target.tagName.toLowerCase() : "";
      if (tag === "select" || tag === "input" || tag === "textarea" || (target && target.isContentEditable)) {
        return;
      }
      if (event.code === "Space") {
        if (tag === "button") {
          return;
        }
        event.preventDefault();
        if (!dom.pauseBtn.disabled) {
          dom.pauseBtn.click();
        }
      } else if (event.code === "ArrowRight") {
        if (!dom.stepBtn.disabled) {
          event.preventDefault();
          dom.stepBtn.click();
        }
      } else if (event.key === "r" || event.key === "R") {
        if (!dom.resetBtn.disabled) {
          dom.resetBtn.click();
        }
      }
    });
  }

  function initChartsResize() {
    if (window.ResizeObserver) {
      const observer = new ResizeObserver(() => scheduleChartRender());
      observer.observe(dom.latencyChart.parentElement);
      observer.observe(dom.areaChart.parentElement);
    }
    window.addEventListener("resize", scheduleChartRender);
  }

  function init() {
    leftView = new VideoView(document.getElementById("leftFrameCanvas"), "BASELINE FEED · STANDBY");
    rightView = new VideoView(document.getElementById("rightFrameCanvas"), "OPTIMIZED FEED · STANDBY");
    // Assign the declared frame trackers after views are ready.
    latestLeftFrame = null;
    latestRightFrame = null;
    bindEvents();
    initChartsResize();
    clearTelemetry();
    applyState("idle");
    updateLegends();
    updateSessionReadout();
    scheduleChartRender();
    loadVideos();
    connectSocket();
  }

  init();
})();
