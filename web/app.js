(() => {
  "use strict";

  // These transport helpers are also exercised directly by the local Node tests.
  const AV2_UUID = new TextEncoder().encode("ENSC-RT-AV2-SEI0");
  const AV2_TEXT = new TextDecoder("utf-8", { fatal: true });
  const AV2_FRAME_LIMIT = 64;

  function parseStreamEnvelope(buffer) {
    if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 12) throw new Error("Truncated stream packet");
    const view = new DataView(buffer);
    const magic = view.getUint32(0);
    const protocol = magic === 0x52544156 ? "RTAV" : magic === 0x52544652 ? "RTFR" : null;
    if (!protocol) throw new Error("Invalid stream magic");
    const length = view.getUint32(4, true);
    const offset = 8 + length;
    if (length < 2 || offset > buffer.byteLength - 4) throw new Error("Invalid stream header length");
    const header = JSON.parse(AV2_TEXT.decode(new Uint8Array(buffer, 8, length)));
    const payload = new Uint8Array(buffer, offset);
    if (!header || !Number.isSafeInteger(header.frame_index) || header.frame_index < 0 ||
        !header.telemetry || typeof header.telemetry !== "object" || Array.isArray(header.telemetry) ||
        !Array.isArray(header.tracks) || !Array.isArray(header.flow_vectors) ||
        header.payload_bytes !== payload.byteLength) throw new Error("Invalid stream frame schema");
    const extended = ["video_bytes", "audio_bytes", "audio_sample_rate"].some(key => key in header);
    const videoBytes = extended ? header.video_bytes : payload.byteLength;
    const audioBytes = extended ? header.audio_bytes : 0;
    const rate = extended ? header.audio_sample_rate : 0;
    if (!Number.isSafeInteger(videoBytes) || videoBytes < 4 ||
        !Number.isSafeInteger(audioBytes) || audioBytes < 0 || audioBytes % 2 !== 0 ||
        videoBytes + audioBytes !== payload.byteLength ||
        (extended && (!Number.isSafeInteger(rate) || (audioBytes ? rate < 8000 || rate > 192000 : rate !== 0 && (rate < 8000 || rate > 192000)))) ||
        (audioBytes > 0 && (!Number.isSafeInteger(header.audio_pts_us ?? header.pts_us) || (header.audio_pts_us ?? header.pts_us) < 0)) ||
        (protocol === "RTFR" && audioBytes !== 0)) throw new Error("Invalid video/audio payload lengths or PCM format");
    const video = payload.subarray(0, videoBytes);
    const audio = payload.subarray(videoBytes);
    if (protocol === "RTFR" && (view.getUint16(offset) !== 0xffd8 ||
        view.getUint16(offset + videoBytes - 2) !== 0xffd9)) throw new Error("Invalid RTFR JPEG");
    return { protocol, header, payload, video, audio, packetBytes: buffer.byteLength };
  }

  function splitAnnexB(bytes) {
    const starts = [];
    for (let i = 0; i + 2 < bytes.length; i += 1) {
      if (bytes[i] === 0 && bytes[i + 1] === 0) {
        if (bytes[i + 2] === 1) { starts.push([i, i + 3]); i += 2; }
        else if (bytes[i + 2] === 0 && bytes[i + 3] === 1) { starts.push([i, i + 4]); i += 3; }
      }
    }
    if (!starts.length || bytes.subarray(0, starts[0][0]).some(value => value !== 0)) {
      throw new Error("Invalid Annex-B access unit");
    }
    return starts.map(([start, offset], index) => {
      let end = index + 1 < starts.length ? starts[index + 1][0] : bytes.length;
      while (end > offset && bytes[end - 1] === 0) end -= 1;
      if (end <= offset || (bytes[offset] & 0x80)) throw new Error("Invalid H.264 NAL");
      return bytes.subarray(offset, end);
    });
  }

  function removeEmulationPrevention(bytes) {
    let result = null;
    let size = 0;
    let zeros = 0;
    for (let i = 0; i < bytes.length; i += 1) {
      const value = bytes[i];
      if (zeros >= 2) {
        if (value === 3) {
          if (i + 1 === bytes.length || bytes[i + 1] > 3) throw new Error("Invalid H.264 EPB");
          if (!result) {
            result = new Uint8Array(bytes.length - 1);
            result.set(bytes.subarray(0, i));
            size = i;
          }
          zeros = 0;
          continue;
        }
        if (value < 3) throw new Error("Missing H.264 EPB");
      }
      if (result) result[size++] = value;
      zeros = value === 0 ? zeros + 1 : 0;
    }
    return result ? result.subarray(0, size) : bytes;
  }

  function extractAv2Sei(nals) {
    const metadata = [];
    for (const nal of nals) {
      if ((nal[0] & 31) !== 6) continue;
      const rbsp = removeEmulationPrevention(nal.subarray(1));
      let offset = 0;
      let terminated = false;
      while (offset < rbsp.length) {
        if (rbsp[offset] === 0x80 && offset === rbsp.length - 1) { terminated = true; break; }
        let type = 0;
        let size = 0;
        let value;
        do {
          if (offset >= rbsp.length) throw new Error("Truncated SEI type");
          value = rbsp[offset++]; type += value;
        } while (value === 255);
        do {
          if (offset >= rbsp.length) throw new Error("Truncated SEI length");
          value = rbsp[offset++]; size += value;
        } while (value === 255);
        if (size > rbsp.length - offset) throw new Error("Truncated SEI payload");
        const payload = rbsp.subarray(offset, offset + size);
        if (type === 5 && size >= AV2_UUID.length && AV2_UUID.every((byte, index) => byte === payload[index])) {
          metadata.push(JSON.parse(AV2_TEXT.decode(payload.subarray(AV2_UUID.length))));
        }
        offset += size;
      }
      if (!terminated) throw new Error("Missing SEI trailing bits");
    }
    return metadata;
  }

  function parseAv2AccessUnit(header, payload) {
    const nals = splitAnnexB(payload);
    const sps = nals.find(nal => (nal[0] & 31) === 7);
    if (sps && sps.length < 4) throw new Error("Truncated SPS");
    const hex = bytes => Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
    const codecString = value => typeof value === "string" && /^avc1\.[0-9a-f]{6}$/i.test(value) ? value : null;
    // Native RTAV declares the encoder configuration; older packets derive it
    // from the SPS before consulting the legacy, sometimes stale codec hint.
    const codec = codecString(header.avc_codec_string) ||
      (sps ? `avc1.${hex(sps.subarray(1, 4))}` : codecString(header.codec));
    const keyframe = nals.some(nal => (nal[0] & 31) === 5);
    const declaredKeyframe = header.is_keyframe ?? header.keyframe;
    if (!nals.some(nal => [1, 5].includes(nal[0] & 31))) throw new Error("Missing H.264 picture");
    const records = extractAv2Sei(nals);
    if (records.length !== 1) throw new Error("Expected one AV2 SEI record");
    const metadata = records[0];
    if (!metadata || !Number.isSafeInteger(header.pts_us) || !Number.isSafeInteger(metadata.pts_us) ||
        metadata.pts_us !== header.pts_us || metadata.frame_index !== header.frame_index ||
        !metadata.telemetry || !Array.isArray(metadata.tracks) || !Array.isArray(metadata.flow_vectors) ||
        (metadata.telemetry.pts_us !== undefined && metadata.telemetry.pts_us !== metadata.pts_us) ||
        (declaredKeyframe !== undefined &&
          (![true, false, 0, 1].includes(declaredKeyframe) || Boolean(declaredKeyframe) !== keyframe))) {
      throw new Error("SEI/frame timestamp alignment failed");
    }
    const parameters = nals.filter(nal => [7, 8].includes(nal[0] & 31));
    return { metadata, codec, keyframe, parameters: parameters.length ?
      Object.fromEntries(parameters.map(nal => [nal[0] & 31, hex(nal)])) : null };
  }

  class Av2StreamDecoder {
    constructor({ onFrame, onFallback, onKeyframe = () => {}, onUpdate = () => {},
      Decoder = globalThis.VideoDecoder, Chunk = globalThis.EncodedVideoChunk }) {
      Object.assign(this, { onFrame, onFallback, onKeyframe, onUpdate, Decoder, Chunk });
      this.frames = new Map();
      this.generation = 0;
      this.fallback = false;
      this.reset(true);
    }

    reset(newConnection = false) {
      this.close();
      this.codec = null;
      this.parameters = null;
      this.lastFrame = null;
      this.waitingForKeyframe = true;
      this.recoveryErrors = 0;
      this.stats = { protocol: "--", codec: "--", activePath: "--", bitrateKbps: null, keyframe: false,
        seiMatched: 0, seiErrors: 0, decoded: 0, dropped: 0, decoderErrors: 0, recoveries: 0,
        configured: 0, submitted: 0, firstSubmittedFrame: null, firstDecodedFrame: null,
        firstFrameOutputMs: null, firstFourOutputMaxMs: null,
        keyframes: 0, fallbackCount: newConnection ? 0 : this.stats?.fallbackCount || 0 };
      if (newConnection) this.fallback = false;
      this.publish();
    }

    close() {
      this.generation += 1;
      if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
      this.decoder = null;
      this.frames.clear();
      this.waitingForKeyframe = true;
    }

    publish() { this.onUpdate(this.snapshot()); }
    snapshot() { return { ...this.stats, pendingFrames: this.frames.size,
      decodeQueueSize: this.decoder?.decodeQueueSize || 0,
      waitingForKeyframe: this.waitingForKeyframe, fallback: this.fallback }; }

    useMjpeg(reason) {
      if (this.fallback) return;
      this.fallback = true;
      this.stats.fallbackCount += 1;
      this.close();
      this.onFallback(reason);
      this.publish();
    }

    recover() {
      this.stats.dropped += this.frames.size;
      this.close();
      this.stats.recoveries += 1;
      this.onKeyframe();
      this.publish();
    }

    accept(packet) {
      if (this.fallback) return;
      if (!this.Decoder || !this.Chunk) { this.useMjpeg("WebCodecs VideoDecoder is unavailable"); return; }
      const submittedAt = performance.now();
      let unit;
      try {
        unit = parseAv2AccessUnit(packet.header, packet.payload);
      } catch (_) {
        this.stats.seiErrors += 1;
        this.stats.dropped += 1;
        this.recover();
        return;
      }
      this.stats.protocol = "RTAV";
      // This is current envelope/source-rate bitrate; overlays always use embedded SEI telemetry.
      this.stats.bitrateKbps = packet.header.telemetry.stream_bitrate_kbps ?? null;
      this.stats.keyframe = unit.keyframe;
      if (unit.keyframe) this.stats.keyframes += 1;
      if (this.lastFrame !== null && packet.header.frame_index !== this.lastFrame + 1 && !unit.keyframe) this.recover();
      this.lastFrame = packet.header.frame_index;
      if (this.frames.has(packet.header.pts_us)) {
        this.stats.seiErrors += 1;
        this.recover();
      }
      // QSV may repeat PPS without SPS on P frames. Compare only parameter
      // sets actually present; an omitted SPS is not a configuration change.
      if (unit.parameters && this.parameters && Object.entries(unit.parameters).some(
        ([type, value]) => this.parameters[type] && this.parameters[type] !== value)) this.recover();
      if (this.decoder && unit.codec && unit.codec !== this.codec &&
          (unit.parameters?.[7] || packet.header.avc_codec_string === unit.codec)) this.recover();
      if (unit.parameters && this.decoder) Object.assign(this.parameters, unit.parameters);
      if (this.decoder && (this.decoder.decodeQueueSize >= 8 || this.frames.size >= AV2_FRAME_LIMIT)) this.recover();
      if (this.waitingForKeyframe && (!unit.keyframe || !unit.codec ||
          !unit.parameters?.[7] || !unit.parameters?.[8])) {
        this.stats.dropped += 1;
        this.onKeyframe();
        this.publish();
        return;
      }
      try {
        if (!this.decoder) {
          this.codec = unit.codec;
          this.parameters = unit.parameters;
          const generation = this.generation;
          this.decoder = new this.Decoder({
            output: frame => {
              try {
                if (generation !== this.generation) return;
                this.stats.decoded += 1;
                const pending = this.frames.get(frame.timestamp);
                if (!pending) { this.stats.seiErrors += 1; this.recover(); return; }
                this.frames.delete(frame.timestamp);
                this.stats.seiMatched += 1;
                this.stats.activePath = "WebCodecs H264+SEI";
                const outputMs = performance.now() - pending.submittedAt;
                if (this.stats.firstDecodedFrame === null) {
                  this.stats.firstDecodedFrame = pending.unit.metadata.frame_index;
                  this.stats.firstFrameOutputMs = outputMs;
                }
                if (this.stats.decoded <= 4) this.stats.firstFourOutputMaxMs = Math.max(this.stats.firstFourOutputMaxMs ?? 0, outputMs);
                this.recoveryErrors = 0;
                this.onFrame(frame, pending.unit.metadata, pending.packet);
                this.publish();
              } finally { frame.close(); }
            },
            error: error => {
              if (generation !== this.generation) return;
              this.stats.decoderErrors += 1;
              this.recover();
              if (++this.recoveryErrors >= 3) this.useMjpeg(error.message || "H.264 decoder failed");
            },
          });
          this.decoder.configure({ codec: this.codec, optimizeForLatency: true, hardwareAcceleration: "no-preference" });
          this.stats.configured += 1;
          this.waitingForKeyframe = false;
          this.stats.codec = this.codec;
          this.lastFrame = packet.header.frame_index;
        }
        this.frames.set(packet.header.pts_us, { unit, packet, submittedAt });
        this.decoder.decode(new this.Chunk({ type: unit.keyframe ? "key" : "delta",
          timestamp: packet.header.pts_us, data: packet.payload }));
        this.stats.submitted += 1;
        if (this.stats.firstSubmittedFrame === null) this.stats.firstSubmittedFrame = packet.header.frame_index;
        this.publish();
      } catch (error) {
        this.stats.decoderErrors += 1;
        this.recover();
        if (++this.recoveryErrors >= 3) {
          this.useMjpeg(error.message || "H.264 decoder configuration failed");
        }
      }
    }
  }

  Object.defineProperty(window, "av2", { value: Object.freeze({ parseStreamEnvelope, splitAnnexB,
    removeEmulationPrevention, extractAv2Sei, parseAv2AccessUnit, Av2StreamDecoder }) });

  // RTAV carries cue-only PCM16LE mono, never microphone/source-media audio.
  // Keep only bounded scheduled sources; never accumulate packets while muted or blocked.
  class Av4CuePlayer {
    constructor({ Context = window.AudioContext || window.webkitAudioContext,
      maxSources = 12, maxAhead = 0.35, onChange = () => {} } = {}) {
      Object.assign(this, { Context, maxSources, maxAhead, onChange });
      this.sources = new Set();
      this.muted = true;
      this.paused = false;
      this.pending = false;
      this.generation = 0;
      this.reason = "gesture-required";
      this.stats = { scheduled: 0, scheduledSamples: 0, resets: 0, dropped: 0 };
      this.nextTime = null;
      this.lastPts = null;
    }

    snapshot() {
      return Object.freeze({ ...this.stats, muted: this.muted, paused: this.paused,
        enabled: !this.muted && !this.pending && this.context?.state === "running",
        pending: this.pending, supported: Boolean(this.Context), reason: this.reason,
        contextState: this.context?.state || "uninitialized", queued: this.sources.size, queuedSources: this.sources.size,
        aheadSeconds: Math.max(0, (this.nextTime || 0) - (this.context?.currentTime || 0)) });
    }

    publish() { this.onChange(this.snapshot()); }

    reset(reason = "reset") {
      for (const entry of this.sources) {
        entry.source.onended = null;
        try { entry.source.stop(); } catch (_) { /* It may already have ended. */ }
        entry.source.disconnect();
      }
      this.sources.clear();
      this.clockPts = null;
      this.clockTime = null;
      this.nextTime = null;
      this.lastPts = null;
      this.stats.resets += 1;
      this.reason = reason;
      this.publish();
    }

    mute() {
      this.generation += 1;
      this.muted = true;
      this.pending = false;
      this.reset("muted");
    }

    async activate() {
      const generation = ++this.generation;
      this.reset("activating");
      this.muted = false;
      this.pending = true;
      this.publish();
      try {
        if (!this.Context) throw new Error("unsupported");
        if (!this.context || this.context.state === "closed") this.context = new this.Context();
        // This call stays in the button's user-gesture stack, before any await.
        if (this.context.state !== "running") await this.context.resume();
        if (generation !== this.generation) return false;
        if (this.context.state !== "running") throw new Error("blocked");
        this.pending = false;
        this.reason = "ready";
        this.publish();
        return true;
      } catch (_) {
        if (generation === this.generation) {
          this.muted = true;
          this.pending = false;
          this.reset(this.Context ? "blocked" : "unsupported");
        }
        return false;
      }
    }

    setPaused(paused) {
      this.paused = paused;
      this.reset(paused ? "paused" : "resumed");
    }

    accept(packet) {
      if (this.muted || this.pending || this.paused || this.context?.state !== "running") return false;
      const { header, audio } = packet;
      const rate = header.audio_sample_rate;
      const pts = header.audio_pts_us ?? header.pts_us;
      if (!Number.isSafeInteger(pts) || pts < 0) { this.reset("invalid-timestamp"); return false; }
      const now = this.context.currentTime;
      for (const entry of this.sources) {
        if (entry.end <= now) {
          entry.source.onended = null;
          entry.source.disconnect();
          this.sources.delete(entry);
        }
      }
      if (this.lastPts !== null && (pts <= this.lastPts || pts - this.lastPts > 250000)) this.reset("discontinuity");
      this.lastPts = pts;
      if (!audio.byteLength) return false;
      const duration = audio.byteLength / 2 / rate;
      if (!Number.isFinite(duration) || duration <= 0 || duration > this.maxAhead) {
        this.stats.dropped += 1;
        this.reset("overflow");
        return false;
      }
      if (this.sources.size >= this.maxSources || (this.nextTime !== null && this.nextTime + duration - now > this.maxAhead)) {
        this.stats.dropped += 1;
        this.reset("overflow");
        this.lastPts = pts;
      }
      if (this.clockPts == null) { this.clockPts = pts; this.clockTime = now + 0.04; }
      let start = Math.max(now + 0.02, this.nextTime ?? now, this.clockTime + (pts - this.clockPts) / 1000000);
      if (start + duration - now > this.maxAhead) {
        this.stats.dropped += 1;
        this.reset("overflow");
        this.lastPts = this.clockPts = pts;
        this.clockTime = start = now + 0.02;
        if (start + duration - now > this.maxAhead) return false;
      }
      this.nextTime = start + duration;
      const pcm = new DataView(audio.buffer, audio.byteOffset, audio.byteLength);
      let nonzero = false;
      for (let i = 0; i < pcm.byteLength; i += 2) {
        if (pcm.getInt16(i, true) !== 0) { nonzero = true; break; }
      }
      if (!nonzero) { this.publish(); return false; }
      try {
        const buffer = this.context.createBuffer(1, audio.byteLength / 2, rate);
        const samples = buffer.getChannelData(0);
        for (let i = 0; i < samples.length; i += 1) samples[i] = pcm.getInt16(i * 2, true) / 32768;
        const source = this.context.createBufferSource();
        const entry = { source, end: this.nextTime };
        source.buffer = buffer;
        source.connect(this.context.destination);
        source.onended = () => { source.disconnect(); this.sources.delete(entry); this.publish(); };
        this.sources.add(entry);
        source.start(start);
        this.stats.scheduled += 1;
        this.stats.scheduledSamples += samples.length;
        this.reason = "playing";
        this.publish();
        return true;
      } catch (_) {
        this.mute();
        this.reason = "blocked";
        this.publish();
        return false;
      }
    }
  }

  Object.defineProperty(window, "av4", { value: Object.freeze({ parseStreamEnvelope, Av4CuePlayer }) });

  const WINDOW_LIMIT = 120;
  const CHART_INTERVAL_MS = 200;
  const performanceStartedAt = performance.now();
  const observedPerformance = {
    rafFrames: 0, videoFrames: 0, leftVideoFrames: 0,
    renderedVideoFrames: 0, leftRenderedVideoFrames: 0, chartRefreshes: 0,
    loupeSamples: 0, ellipsePaints: 0, contourPaints: 0, boundaryPaints: 0, waterfallPaints: 0, extrapolatedRows: 0,
    drawMs: 0, lumenPaints: 0, gpuLoupePaints: 0, gpuContourPaints: 0, anchorPaints: 0,
  };
  Object.defineProperty(window, "av1Performance", {
    value: () => Object.freeze({
      ...observedPerformance,
      frameIndex: latestRightFrame, totalFrames: latest.totalFrames,
      ...sweepSnapshot(latest.right),
      lumenBackend: opticalCockpit?.backend, sweepSamples: sweepPath.length,
      timeOrigin: performance.timeOrigin,
      startedAt: performanceStartedAt,
      now: performance.now(),
      elapsedMs: performance.now() - performanceStartedAt,
      chartIntervalMs: CHART_INTERVAL_MS,
      chartRenderer: clinicalCharts ? "ECharts" : "Canvas",
    }),
    writable: false, configurable: false,
  });

  const backend = new URL(window.location.origin);
  if (backend.port === "1001") backend.port = "2001";
  const API_ORIGIN = backend.origin;
  const WS_URL = `${backend.protocol === "https:" ? "wss" : "ws"}://${backend.host}/ws/compare`;

  const STATE_LABELS = {
    idle: "IDLE",
    starting: "STARTING",
    running: "RUNNING",
    paused: "PAUSED",
    finished: "FINISHED",
    error: "ERROR",
  };

  const COLOR = {
    plotBg: "#0D1119",
    grid: "rgba(148, 163, 184, 0.10)",
    axis: "rgba(148, 163, 184, 0.22)",
    tick: "#94A5BB",
    caption: "#94A5BB",
    baseline: "#F43F5E",
    chartOptimized: "#0D9488",
    chartMask: "#9070ED",
    optimizedBright: "#2DD4BF",
    warn: "#F59E0B",
    kalman: "#A78BFA",
    surface: "#0B0E14",
    text: "#E7EDF4",
  };

  const dom = {
    connection: document.getElementById("connection"),
    connectionText: document.getElementById("connectionText"),
    videoSelect: document.getElementById("videoSelect"),
    engineSelect: document.getElementById("engineSelect"),
    precisionSelect: document.getElementById("precisionSelect"),
    modalitySelect: document.getElementById("modalitySelect"),
    backendBadge: document.getElementById("backendBadge"),
    mediaBackendBadge: document.getElementById("mediaBackendBadge"),
    audioMuteBtn: document.getElementById("audioMuteBtn"),
    audioCueState: document.getElementById("audioCueState"),
    audioRmsMeter: document.getElementById("audioRmsMeter"),
    audioRmsValue: document.getElementById("audioRmsValue"),
    avSyncState: document.getElementById("avSyncState"),
    avSyncOffset: document.getElementById("avSyncOffset"),
    audioBackend: document.getElementById("audioBackend"),
    audioFormat: document.getElementById("audioFormat"),
    audioAlerts: document.getElementById("audioAlerts"),
    audioMarkers: document.getElementById("audioMarkers"),
    audioCorrections: document.getElementById("audioCorrections"),
    browserAudioState: document.getElementById("browserAudioState"),
    clockDomain: document.getElementById("clockDomain"),
    nativeOsd: document.getElementById("nativeOsd"),
    rtpSent: document.getElementById("rtpSent"),
    rtpLoss: document.getElementById("rtpLoss"),
    vadBandpass: document.getElementById("vadBandpass"),
    vadSuppressed: document.getElementById("vadSuppressed"),
    pipState: document.getElementById("pipState"),
    workingSet: document.getElementById("workingSet"),
    workerState: document.getElementById("workerState"),
    workerQueue: document.getElementById("workerQueue"),
    captureQueue: document.getElementById("captureQueue"),
    cueQueue: document.getElementById("cueQueue"),
    markerQueue: document.getElementById("markerQueue"),
    streamEncode: document.getElementById("streamEncode"),
    streamCodecSelect: document.getElementById("streamCodecSelect"),
    streamProtocol: document.getElementById("streamProtocol"),
    streamBitrate: document.getElementById("streamBitrate"),
    streamAbr: document.getElementById("streamAbr"),
    rtcpLink: document.getElementById("rtcpLink"),
    rtcpJitter: document.getElementById("rtcpJitter"),
    rtcpReports: document.getElementById("rtcpReports"),
    osdSimd: document.getElementById("osdSimd"),
    encodeQueue: document.getElementById("encodeQueue"),
    encodeDropped: document.getElementById("encodeDropped"),
    asyncEncode: document.getElementById("asyncEncode"),
    rtspState: document.getElementById("rtspState"),
    rtspSessions: document.getElementById("rtspSessions"),
    saveClipBtn: document.getElementById("saveClipBtn"),
    clipsSavedCount: document.getElementById("clipsSavedCount"),
    confidenceRange: document.getElementById("confidenceRange"),
    confidenceInput: document.getElementById("confidenceInput"),
    activeConfidence: document.getElementById("activeConfidence"),
    detectIntervalSelect: document.getElementById("detectIntervalSelect"),
    detectIntervalStatus: document.getElementById("detectIntervalStatus"),
    activeDetectInterval: document.getElementById("activeDetectInterval"),
    framesProcessed: document.getElementById("framesProcessed"),
    inferSkippedFrames: document.getElementById("inferSkippedFrames"),
    trackFeatureReusedFrames: document.getElementById("trackFeatureReusedFrames"),
    trackFeatureReuseRate: document.getElementById("trackFeatureReuseRate"),
    yuvDirectPreprocess: document.getElementById("yuvDirectPreprocess"),
    extrapolationAbortedFrames: document.getElementById("extrapolationAbortedFrames"),
    ortSpinningEnabled: document.getElementById("ortSpinningEnabled"),
    glareRatio: document.getElementById("glareRatio"),
    artifactSuppressedFrames: document.getElementById("artifactSuppressedFrames"),
    fusedFrontendActive: document.getElementById("fusedFrontendActive"),
    grayPlaneReusedFrames: document.getElementById("grayPlaneReusedFrames"),
    blurSuppressedFrames: document.getElementById("blurSuppressedFrames"),
    fecRecoveredPackets: document.getElementById("fecRecoveredPackets"),
    currentTargetBitrateKbps: document.getElementById("currentTargetBitrateKbps"),
    runtimeConfigStatus: document.getElementById("runtimeConfigStatus"),
    rtspTransportSessions: document.getElementById("rtspTransportSessions"),
    rtspAudioPackets: document.getElementById("rtspAudioPackets"),
    avcCodecString: document.getElementById("avcCodecString"),
    rtspSessionsReaped: document.getElementById("rtspSessionsReaped"),
    rtcpNackReceived: document.getElementById("rtcpNackReceived"),
    rtpRetransmittedPackets: document.getElementById("rtpRetransmittedPackets"),
    shmFramesPublished: document.getElementById("shmFramesPublished"),
    latestClipPath: document.getElementById("latestClipPath"),
    clipReviewBtn: document.getElementById("clipReviewBtn"),
    clipReviewDrawer: document.getElementById("clipReviewDrawer"),
    clipReviewList: document.getElementById("clipReviewList"),
    clipReviewVideo: document.getElementById("clipReviewVideo"),
    clipReviewOverlay: document.getElementById("clipReviewOverlay"),
    clipReviewMetadata: document.getElementById("clipReviewMetadata"),
    clipReviewStatus: document.getElementById("clipReviewStatus"),
    clipReviewRefresh: document.getElementById("clipReviewRefresh"),
    clipReviewClose: document.getElementById("clipReviewClose"),
    vascularEnhanceSelect: document.getElementById("vascularEnhanceSelect"),
    privacyModeSelect: document.getElementById("privacyModeSelect"),
    hudStyleSelect: document.getElementById("hudStyleSelect"),
    hudTrailSelect: document.getElementById("hudTrailSelect"),
    hudRadarSelect: document.getElementById("hudRadarSelect"),
    hudTrailActive: document.getElementById("hudTrailActive"),
    hudRadarActive: document.getElementById("hudRadarActive"),
    activeTrackTrailLen: document.getElementById("activeTrackTrailLen"),
    privacyMaskMode: document.getElementById("privacyMaskMode"),
    hudStyleMode: document.getElementById("hudStyleMode"),
    privacyMaskedRatio: document.getElementById("privacyMaskedRatio"),
    hlsSegments: document.getElementById("hlsSegments"),
    hlsVariantCount: document.getElementById("hlsVariantCount"),
    qualityHealthBadge: document.getElementById("qualityHealthBadge"),
    gpuPreprocess: document.getElementById("gpuPreprocess"),
    gpuAdapterName: document.getElementById("gpuAdapterName"),
    srtcpStatus: document.getElementById("srtcpStatus"),
    srtcpProtectedPackets: document.getElementById("srtcpProtectedPackets"),
    srtcpAuthFailures: document.getElementById("srtcpAuthFailures"),
    eqiScore: document.getElementById("eqiScore"),
    eqiStabilityScore: document.getElementById("eqiStabilityScore"),
    eqiCoverageScore: document.getElementById("eqiCoverageScore"),
    eqiDurationScore: document.getElementById("eqiDurationScore"),
    eqiModalityScore: document.getElementById("eqiModalityScore"),
    eqiMeasurementScore: document.getElementById("eqiMeasurementScore"),
    eqiEffectiveSeconds: document.getElementById("eqiEffectiveSeconds"),
    srtpActive: document.getElementById("srtpActive"),
    srtpProtectedPackets: document.getElementById("srtpProtectedPackets"),
    srtpAuthFailures: document.getElementById("srtpAuthFailures"),
    vascularEnhanceActive: document.getElementById("vascularEnhanceActive"),
    coldStartFirstFrame: document.getElementById("coldStartFirstFrame"),
    yuvSimd: document.getElementById("yuvSimd"),
    auxStream: document.getElementById("auxStream"),
    logDropped: document.getElementById("logDropped"),
    logQueue: document.getElementById("logQueue"),
    streamKeyframe: document.getElementById("streamKeyframe"),
    seiMatched: document.getElementById("seiMatched"),
    seiErrors: document.getElementById("seiErrors"),
    streamDecoder: document.getElementById("streamDecoder"),
    streamRecovery: document.getElementById("streamRecovery"),
    chartRendererState: document.getElementById("chartRendererState"),
    trendMetric: document.getElementById("trendMetric"),
    latencyChartEcharts: document.getElementById("latencyChartEcharts"),
    areaChartEcharts: document.getElementById("areaChartEcharts"),
    mucosalRadarEcharts: document.getElementById("mucosalRadarEcharts"),
    packetSize: document.getElementById("packetSize"),
    base64Saving: document.getElementById("base64Saving"),
    scanStatus: document.getElementById("scanStatus"),
    scanSpeed: document.getElementById("scanSpeed"),
    scanDepth: document.getElementById("scanDepth"),
    contourToggle: document.getElementById("contourToggle"),
    maskShape: document.getElementById("maskShape"),
    maskDiameter: document.getElementById("maskDiameter"),
    maskFrame: document.getElementById("maskFrame"),
    bboxExcess: document.getElementById("bboxExcess"),
    governorLevel: document.getElementById("governorLevel"),
    stage2Runs: document.getElementById("stage2Runs"),
    physicalSize: document.getElementById("physicalSize"),
    scaleValue: document.getElementById("scaleValue"),
    scaleStatus: document.getElementById("scaleStatus"),
    segBackend: document.getElementById("segBackend"),
    opticalModalityVal: document.getElementById("opticalModalityVal"),
    niceTypeVal: document.getElementById("niceTypeVal"),
    niceConfidenceVal: document.getElementById("niceConfidenceVal"),
    jpegEncodeVal: document.getElementById("jpegEncodeVal"),
    reidCount: document.getElementById("reidCount"),
    radarHudVal: document.getElementById("radarHudVal"),
    mucosalRadar: document.getElementById("mucosalRadar"),
    mucosalRadarArea: document.getElementById("mucosalRadarArea"),
    mucosalRadarOutline: document.getElementById("mucosalRadarOutline"),
    blindSpotStatus: document.getElementById("blindSpotStatus"),
    blindSpotReadout: document.getElementById("blindSpotReadout"),
    coverageSuperior: document.getElementById("coverageSuperior"),
    coverageInferior: document.getElementById("coverageInferior"),
    coverageLeft: document.getElementById("coverageLeft"),
    coverageRight: document.getElementById("coverageRight"),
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
    sessionTimeline: document.getElementById("sessionTimeline"),
    timelineTooltip: document.getElementById("timelineTooltip"),
    pipelineStatus: document.getElementById("pipelineStatus"),
    transportStatus: document.getElementById("transportStatus"),
    eventStatus: document.getElementById("eventStatus"),
    fovToggle: document.getElementById("fovToggle"),
    flowToggle: document.getElementById("flowToggle"),
    kalmanToggle: document.getElementById("kalmanToggle"),
    activeCaseSelect: document.getElementById("activeCaseSelect"),
    caseCatalogCount: document.getElementById("caseCatalogCount"),
    refreshCasesBtn: document.getElementById("refreshCasesBtn"),
    activeCaseNote: document.getElementById("activeCaseNote"),
    createCaseForm: document.getElementById("createCaseForm"),
    createCaseBtn: document.getElementById("createCaseBtn"),
    caseNote: document.getElementById("caseNote"),
    caseStatus: document.getElementById("caseStatus"),
    caseHistory: document.getElementById("caseHistory"),
    caseHistoryCounts: document.getElementById("caseHistoryCounts"),
    caseClips: document.getElementById("caseClips"),
    caseDicoms: document.getElementById("caseDicoms"),
    caseEqiScore: document.getElementById("caseEqiScore"),
    activeCaseId: document.getElementById("activeCaseId"),
    totalCasesCount: document.getElementById("totalCasesCount"),
    gpuTransferMode: document.getElementById("gpuTransferMode"),
    latencyRows: document.querySelectorAll("#latencyMatrixBody tr"),
    queueWaitP50: document.getElementById("queueWaitP50"),
    queueWaitP95: document.getElementById("queueWaitP95"),
    waterfall: document.getElementById("waterfall"),
    e2eDetailVal: document.getElementById("e2eDetailVal"),
    eventStream: document.getElementById("eventStream"),
    engineReadout: document.getElementById("engineReadout"),
    dicomSrBtn: document.getElementById("dicomSrBtn"),
    dicomExportBtn: document.getElementById("dicomExportBtn"),
    phiMaskedRegions: document.getElementById("phiMaskedRegions"),
    hardCasesMined: document.getElementById("hardCasesMined"),
    exportBtn: document.getElementById("exportBtn"),
    traceExportBtn: document.getElementById("traceExportBtn"),
    chromeTraceBtn: document.getElementById("chromeTraceBtn"),
    watchdogBadge: document.getElementById("watchdogBadge"),
    interlockAlert: document.getElementById("interlockAlert"),
    interlockState: document.getElementById("interlockState"),
    lesionDiameter: document.getElementById("lesionDiameter"),
    boundaryScore: document.getElementById("boundaryScore"),
    odomLccGain: document.getElementById("odomLccGain"),
    odomRadialOffset: document.getElementById("odomRadialOffset"),
    odomDampedSteps: document.getElementById("odomDampedSteps"),
    clinicalBundleBtn: document.getElementById("clinicalBundleBtn"),
    boundaryGauge: document.getElementById("boundaryGauge"),
    sizeRiskTier: document.getElementById("sizeRiskTier"),
    sizeRiskRange: document.getElementById("sizeRiskRange"),
    boundaryNote: document.getElementById("boundaryNote"),
    toolState: document.getElementById("toolState"),
    lumenCoveragePct: document.getElementById("lumenCoveragePct"),
    lumenKeyframesCount: document.getElementById("lumenKeyframesCount"),
    parisClassCode: document.getElementById("parisClassCode"),
    niceClassCode: document.getElementById("niceClassCode"),
    toolDistance: document.getElementById("toolDistance"),
    toolFreeze: document.getElementById("toolFreeze"),
    lesionArea: document.getElementById("lesionArea"),
    lesionIrregularity: document.getElementById("lesionIrregularity"),
    opticsToggle: document.getElementById("opticsToggle"),
    safetyFirstToggle: document.getElementById("safetyFirstToggle"),
    activeLesionCount: document.getElementById("activeLesionCount"),
    smallLesionRescuedCount: document.getElementById("smallLesionRescuedCount"),
    multiTrackerIou: document.getElementById("multiTrackerIou"),
    safetyFirstHint: document.getElementById("safetyFirstHint"),
    specularRestoreToggle: document.getElementById("specularRestoreToggle"),
    specularRestoredPixels: document.getElementById("specularRestoredPixels"),
    specularRestoreMs: document.getElementById("specularRestoreMs"),
    specularHint: document.getElementById("specularHint"),
    opticsCost: document.getElementById("opticsCost"),
    opticsStrength: document.getElementById("opticsStrength"),
    opticsValue: document.getElementById("opticsValue"),
    workflowPhase: document.getElementById("workflowPhase"),
    withdrawalTimer: document.getElementById("withdrawalTimer"),
    autodocCount: document.getElementById("autodocCount"),
    photodocGallery: document.getElementById("photodocGallery"),
    photodocReset: document.getElementById("photodocReset"),
    photodocStatus: document.getElementById("photodocStatus"),
    photodocPreview: document.getElementById("photodocPreview"),
    photodocCaption: document.getElementById("photodocCaption"),
    photodocImage: document.getElementById("photodocImage"),
    photodocDetail: document.getElementById("photodocDetail"),
    lumenPosition: document.getElementById("lumenPosition"),
    lumenConfidence: document.getElementById("lumenConfidence"),
    igtlState: document.getElementById("igtlState"),
    igtlDetail: document.getElementById("igtlDetail"),
    igtlEndpoint: document.getElementById("igtlEndpoint"),
    igtlSent: document.getElementById("igtlSent"),
    uniqueLesionCount: document.getElementById("uniqueLesionCount"),
    reidRecallCount: document.getElementById("reidRecallCount"),
    bbpsScore: document.getElementById("bbpsScore"),
    cleanlinessAlert: document.getElementById("cleanlinessAlert"),
    vascularDensityIndex: document.getElementById("vascularDensityIndex"),
    frangiRoiMs: document.getElementById("frangiRoiMs"),
    loupeVessels: document.getElementById("loupeVessels"),
    auditLength: document.getElementById("auditLength"),
    auditResult: document.getElementById("auditResult"),
    auditVerifyBtn: document.getElementById("auditVerifyBtn"),
    dicomBinaryBtn: document.getElementById("dicomBinaryBtn"),
    fhirBtn: document.getElementById("fhirBtn"),
    hotpathAllocCount: document.getElementById("hotpathAllocCount"),
    peakWorkingSet: document.getElementById("peakWorkingSet"),
    watchdogTrips: document.getElementById("watchdogTrips"),
    watchdogBypass: document.getElementById("watchdogBypass"),
    eventCount: document.getElementById("eventCount"),
    leftFpsVal: document.getElementById("leftFpsVal"),
    rightFpsVal: document.getElementById("rightFpsVal"),
    e2eFreshnessVal: document.getElementById("e2eFreshnessVal"),
    legendMaskVal: document.getElementById("legendMaskVal"),
    effectiveFpsVal: document.getElementById("effectiveFpsVal"),
    staleDropVal: document.getElementById("staleDropVal"),
    switchesVal: document.getElementById("switchesVal"),
    pipelineSegments: document.querySelectorAll(".pipeline-bar i"),
    latencyTableBody: document.getElementById("latencyTableBody"),
    areaTableBody: document.getElementById("areaTableBody"),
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
  const lesionGroups = new Map();
  let latencyUpdate = 0;
  let lastObservedId = null;
  let lastDegraded = null;
  let rightOnly = false;
  let eventLog = [];
  let latestLeftFrame = null;
  let latestRightFrame = null;
  let latest = { left: null, right: null, totalFrames: 0, capturedFrames: 0, video: "" };
  let chartFrameRequested = false;
  let lastChartRefresh = -Infinity;
  let chartsNeedResize = true;
  let clinicalCharts = null;
  let echartsSourceReady = null;
  let exportInProgress = false;
  let leftView = null;
  let rightView = null;
  let opticalCockpit = null;
  let actualEngine = null;
  let modelPrecision = null;
  let opticalModalityMode = "auto";
  let audioMuted = false;
  let dicomExportInProgress = false;
  let browserInitialized = false;
  const cuePlayer = new Av4CuePlayer({ onChange: updateBrowserAudioReadout });
  const browserAudioSnapshot = () => Object.freeze({
    ...cuePlayer.snapshot(), initialized: Boolean(cuePlayer.context), appInitialized: browserInitialized,
    nativeMuted: audioMuted,
  });
  Object.defineProperty(window, "av4PlaybackState", { value: browserAudioSnapshot });
  Object.defineProperty(window, "av4AudioState", { value: browserAudioSnapshot });
  let rightDone = false;
  const fpsWindow = { left: [], right: [] };
  let elapsedMs = 0;
  let runningSince = null;
  const av2Stream = new Av2StreamDecoder({
    onFrame: (videoFrame, metadata, packet) => {
      const { telemetry, ...frame } = metadata;
      const right = { ...telemetry, ...frame, packet_bytes: packet.packetBytes,
        payload_bytes: packet.header.payload_bytes, protocol: "RTAV" };
      if (rightOnly) latest.capturedFrames = right.frame_index + 1;
      handleFrame({ right }, videoFrame);
    },
    onFallback: reason => {
      if (dom.streamCodecSelect) dom.streamCodecSelect.value = "mjpeg";
      sendControl({ type: "stream_codec", stream_codec: "mjpeg" });
      setNotice(`H.264 unavailable; requested MJPEG fallback: ${reason}.`, "warn");
      addEvent(`Requested RTFR/MJPEG fallback: ${reason}.`, "warn");
    },
    onKeyframe: () => {
      if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "keyframe" }));
    },
    onUpdate: updateStreamReadout,
  });
  Object.defineProperty(window, "av2StreamState", { value: () => Object.freeze(av2Stream.snapshot()) });
  Object.defineProperty(window, "av2Performance", { value: () => {
    const state = av2Stream.snapshot();
    return Object.freeze({ ...state, decodedFrames: state.decoded, seiVerified: state.seiMatched });
  } });

  function updateStreamReadout(stats) {
    if (!dom.streamProtocol) return;
    dom.streamProtocol.textContent = stats.protocol;
    dom.streamBitrate.textContent = Number.isFinite(stats.bitrateKbps) ? `${stats.bitrateKbps.toFixed(1)} kbps` : "-- kbps";
    dom.streamKeyframe.textContent = stats.protocol === "RTAV" ? (stats.keyframe ? "IDR" : "P") : "--";
    dom.seiMatched.textContent = String(stats.seiMatched);
    dom.seiErrors.textContent = String(stats.seiErrors);
    dom.streamDecoder.textContent = stats.activePath;
    dom.streamDecoder.title = `Configured codec: ${stats.codec}; acceleration: no-preference. Path reflects received/decoded video, not the requested codec.`;
    dom.streamRecovery.textContent = `${stats.recoveries} / ${stats.dropped}`;
    dom.streamProtocol.title = stats.protocol === "RTAV" ? "H.264 Annex-B over WebSocket, not RTP/WebRTC" : "MJPEG over WebSocket";
  }

  function updateBrowserAudioReadout(state) {
    const silent = state.muted;
    dom.audioCueState.textContent = silent ? "Mute" : state.pending ? "Enabling" : "On";
    dom.audioMuteBtn.setAttribute("aria-pressed", String(silent));
    dom.audioMuteBtn.setAttribute("aria-label", `${silent ? "Enable" : "Mute"} browser and native audio cues`);
    dom.browserAudioState.textContent = state.reason === "unsupported" ? "UNSUPPORTED" :
      state.reason === "blocked" ? "BLOCKED · SILENT" : silent ? "MUTED · CLICK TO ENABLE" :
      state.pending ? "ACTIVATING" : state.paused ? "PAUSED" : `${state.contextState.toUpperCase()} · ${state.queued} queued`;
    dom.audioMuteBtn.title = `Browser cue-only PCM · native cues ${audioMuted ? "muted" : "enabled"}`;
  }

  function setAudioMuted(muted) {
    if (typeof muted !== "boolean") return;
    audioMuted = muted;
    // Status/acks may silence playback, but can never grant browser activation.
    if (muted) cuePlayer.mute();
    else updateBrowserAudioReadout(cuePlayer.snapshot());
  }

  function updateAudioReadout(right) {
    const backend = ["off", "synthetic", "wasapi"].includes(right?.audio_backend_label)
      ? right.audio_backend_label : null;
    const available = backend !== null && Number.isInteger(right?.av_sync_state) &&
      right.av_sync_state >= 0 && right.av_sync_state <= 3;
    const state = available ? ["VIDEO_ONLY", "IN_SYNC", "AUDIO_LEAD", "AUDIO_LAG"][right.av_sync_state] : "UNAVAILABLE";
    dom.avSyncState.textContent = state;
    dom.avSyncState.dataset.level = state === "IN_SYNC" ? "good" :
      state === "AUDIO_LEAD" || state === "AUDIO_LAG" ? "warn" : "unknown";
    dom.avSyncOffset.textContent = available && right.av_sync_state !== 0 ? formatMs(right.av_sync_offset_ms) : "-- ms";
    dom.audioBackend.textContent = backend || "--";
    const rate = Number.isSafeInteger(right?.audio_sample_rate) && right.audio_sample_rate > 0
      ? right.audio_sample_rate : null;
    const recording = ["h264_nvenc", "h264_qsv", "h264_amf", "libx264"].includes(right?.video_encoder_backend);
    dom.audioFormat.textContent = backend && backend !== "off" && rate
      ? `PCM ${rate / 1000} kHz mono${recording && rate === 48000 ? " / AAC 48 kHz MP4" : ""}` : "--";
    dom.audioAlerts.textContent = available ? formatInteger(right.acoustic_alerts_played) : "--";
    const vad = right?.voice_activity_active;
    dom.audioMarkers.textContent = available ? `${formatInteger(right.voice_markers_count)} / ${vad === true || vad === 1 ? "ACTIVE" : vad === false || vad === 0 ? "quiet" : "--"}` : "--";
    dom.audioCorrections.textContent = available ? `${formatInteger(right.av_sync_corrections)} / ${formatMs(right.cue_response_latency_ms)}` : "--";
    const rms = backend && backend !== "off" && isFiniteNumber(right?.audio_rms_dbfs)
      ? right.audio_rms_dbfs : null;
    dom.audioRmsMeter.value = rms === null ? -96 : clamp(rms, -96, 0);
    dom.audioRmsMeter.title = rms === null ? "Native audio RMS unavailable" : `${rms.toFixed(1)} dBFS`;
    dom.audioRmsValue.textContent = rms === null ? "-- dBFS" : `${rms.toFixed(1)} dBFS`;
  }

  function showBackend(ep, binding, protocol, device, stream = {}) {
    const name = device || (ep || "--").replace(/ExecutionProvider$/, "");
    const io = typeof binding === "boolean" ? (binding ? "IoBinding | " : "Run | ") : "";
    const rate = Number.isFinite(stream.bitrateKbps) ? ` · ${stream.bitrateKbps.toFixed(0)} kbps` : "";
    const transport = protocol === "RTAV" ? `H264+SEI${rate}` : `${protocol}${rate}`;
    dom.backendBadge.textContent = `EP: ${name} | ${io}${transport}`;
    dom.backendBadge.title = `${ep || "--"} · ${name}`;
  }

  function mediaBackendLabel(right) {
    if (right?.demuxer_backend === "OpenCV") return "OpenCV";
    if (right?.demuxer_backend === "D3D11VA" &&
        (right.hw_decode_active === true || right.hw_decode_active === 1)) return "FFmpeg:D3D11VA";
    if (right?.demuxer_backend === "FFmpeg-CPU" &&
        (right.hw_decode_active === false || right.hw_decode_active === 0)) return "FFmpeg:CPU";
    return "Decoder: --";
  }

  function updateMediaBackend(right) {
    dom.mediaBackendBadge.textContent = mediaBackendLabel(right);
    const encoder = ["h264_nvenc", "h264_qsv", "h264_amf", "libx264"].includes(right?.video_encoder_backend)
      ? right.video_encoder_backend : "--";
    dom.mediaBackendBadge.title = `Actual per-frame decoder · PTS ${formatInteger(right?.pts_us)} us · H.264 ${encoder}`;
  }

  const GOVERNOR = ["FULL", "BALANCED", "DEGRADED"];
  const overlayState = {
    contour: dom.contourToggle.checked,
    fov: true,
    flow: false,
    kalman: dom.kalmanToggle.checked,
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

  // Packet trajectories are raw detections. Keep the filtered centers with the frame
  // that owns them so a delayed MJPEG decode or resize never paints future points.
  function captureTrails(right) {
    const previous = latest.trails;
    latest.trails = null;
    if (right.hud_trail_active !== 1 || nativeFlag(right.osd_enabled) || !right.tracks?.length) return;
    latest.trails = new Map();
    for (const track of right.tracks) {
      const box = track.box;
      if (!(nativeCount(track.id) > 0) || !Array.isArray(box) || box.length !== 4 || !box.every(isFiniteNumber) ||
          box[2] <= box[0] || box[3] <= box[1]) continue;
      const length = track.id === right.primary_track_id ? nativeCount(right.active_track_trail_len) : null;
      const keep = length > 0 && length <= 16 ? length - 1 : 15;
      const points = keep ? previous?.get(track.id)?.slice(-keep) ?? [] : [];
      points.push([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]);
      latest.trails.set(track.id, points);
      track.hudTrail = points;
    }
  }

  const PIPELINE_STAGES = [
    ["decode_ms", "#60a5fa"], ["quality_ms", "#22d3ee"], ["preprocess_ms", "#2dd4bf"],
    ["last_frame_infer_ms", "#a78bfa", "infer_ms"], ["postprocess_ms", "#ec82b4"],
    ["last_frame_track_ms", "#f7bd65", "tracker_ms"], ["stream_encode_ms", "#b0d788", "jpeg_encode_ms"],
  ];
  const WATERFALL_ROWS = 36;
  const LOUPE_ZOOM = 2.5;
  const CONFIDENCE_95 = Math.sqrt(5.991465);

  function stageSnapshot(frame) {
    let present = false;
    const costs = PIPELINE_STAGES.map(([key, , fallback]) => {
      const value = frame[key] ?? frame[fallback];
      if (!isFiniteNumber(value) || value < 0) return 0;
      present = true;
      return value;
    });
    return present ? { costs, total: costs.reduce((a, b) => a + b, 0), skipped: nativeFlag(frame.frame_infer_skipped) === true } : null;
  }

  function primaryTarget(frame) {
    const track = frame.tracks?.find(item => item.id === frame.primary_track_id);
    const box = track?.box;
    if (!Array.isArray(box) || box.length !== 4 || !box.every(isFiniteNumber) || box[2] <= box[0] || box[3] <= box[1]) return null;
    return { track, box, x: (box[0] + box[2]) / 2, y: (box[1] + box[3]) / 2 };
  }

  function opticalSignal(frame, target) {
    if (!frame) return ["scan", "STANDBY"];
    if (frame.withdrawal_status > 0 || frame.glare_ratio >= .15) return ["warning", "SCAN CAUTION"];
    if (target?.track.state === 1 && nativeFlag(target.track.observed) && !nativeFlag(target.track.low_conf)) {
      return ["lock", "CONFIRMED TRACK"];
    }
    return ["scan", "LIVE SCAN"];
  }

  // The fallback and event stills use the same sRGB matrix without JS pixel readback.
  function drawSpectral(ctx, image, ...rect) {
    ctx.save();
    ctx.filter = "url(#nbiContrast)";
    ctx.drawImage(image, ...rect);
    ctx.restore();
  }

  const sweepPath = [];
  const clinicalPending = new Set();
  function instrumentReadout(frame) {
    const present = nativeFlag(frame?.bypass_active) ? null : nativeFlag(frame?.tool_present);
    const frozen = present === true && nativeFlag(frame?.tool_interaction_active) === true;
    const x = frame?.tool_tip_x, y = frame?.tool_tip_y, mm = frame?.tool_lesion_distance_mm;
    const tip = present && [x, y].every(v => Number.isFinite(v) && v >= 0 && v <= 1);
    return {
      present, frozen, tip, x, y,
      label: present === null ? "等待遥测" : !present ? "未检出" : tip ?
        (100 * x).toFixed(1) + "% / " + (100 * y).toFixed(1) + "%" : "已检出",
      distance: tip && Number.isFinite(mm) && mm >= 0 ? mm.toFixed(2) + " mm" : "--",
    };
  }

  function mosaicReadout(frame) {
    const pct = frame?.lumen_coverage_pct, count = frame?.lumen_keyframes_count;
    const a = frame?.paris_class_code, b = frame?.nice_class_code;
    const paired = !nativeFlag(frame?.bypass_active) && [1, 2].includes(a) && [1, 2, 3].includes(b);
    return {
      coverage: Number.isFinite(pct) && pct >= 0 && pct <= 100 ? pct.toFixed(2) + "%" : "--",
      count: Number.isSafeInteger(count) && count >= 0 ? String(count) : "--",
      paris: paired ? (a === 1 ? "0-Ip/Is" : "0-IIa") : "--",
      nice: paired ? "NICE-" + b : "--",
    };
  }

  function mosaicGrid(frame) {
    const grid = frame?.lumen_grid;
    return Array.isArray(grid) && grid.length === 24 &&
      grid.every(row => Number.isSafeInteger(row) && row >= 0 && row < 2 ** 36) ? grid : null;
  }

  function mosaicReport(frame) {
    const s = mosaicReadout(frame), grid = mosaicGrid(frame);
    const cells = ["", ""];
    // A flat map keeps every sector visible on an offline page, including the far side.
    grid?.forEach((bits, layer) => {
      for (let i = 0; i < 36; ++i)
        cells[Math.floor(bits / 2 ** i) % 2] += "M" + (layer * 14) + " " + (i * 5) + "h13v4h-13Z";
    });
    const map = !grid ? "" : '<svg viewBox="0 0 336 180" role="img" aria-label="36 扇区 × 24 深度层" style="width:100%;max-width:580px">' +
      '<path fill="#b3783e" d="' + cells[0] + '"/><path fill="#32ccb9" d="' + cells[1] + '"/></svg>' +
      '<p>横轴为相对深度，纵轴为顺时针扇区。青色已覆盖，琥珀色未覆盖。</p>';
    return '<section id="mosaicReport" class="report-card"><h2>管腔覆盖拼图与联合研究表型</h2>' +
      '<p>累计覆盖 ' + s.coverage + ' · 空间关键帧 ' + s.count + ' · Paris ' + s.paris + ' · NICE ' + s.nice +
      (instrumentReadout(frame).frozen ? ' · 器械交互冻结' : '') + '</p>' + map +
      '<p>基于亮度梯度、色度及 Frangi VDI 的二维研究代理。未经病理金标准或双目几何标定验证。</p></section>';
  }

  function instrumentReport(frame) {
    const t = instrumentReadout(frame), s = clinicalSnapshot(frame);
    return '<section class="report-card" id="instrumentReport"><h2>器械与病灶边距</h2><p>尖端 X / Y ' +
      t.label + ' · 至轮廓边界 ' + t.distance + '</p><p>' +
      (t.frozen ? "器械遮挡保护：形态学读数已冻结" : t.present === null ? "等待遥测" : "未冻结") +
      ' · 投影面积 ' + (s.lesion_area_mm2?.toFixed(2) ?? "--") + ' mm² · 不规则度 ' +
      (s.lesion_irregularity_index?.toFixed(3) ?? "--") + ' · VDI ' + vesselReadout(s).density +
      '</p><p>几何高光启发式检测。距离基于名义工作平面，仅供研究。</p></section>';
  }

  function drawInstrument(ctx, frame, left, top, width, height) {
    const t = instrumentReadout(frame);
    if (!t.tip) return;
    const x = left + t.x * width, y = top + t.y * height;
    const color = t.frozen ? "#ffb461" : "#79f6e4";
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, width, height); ctx.clip();
    ctx.strokeStyle = color;
    ctx.shadowColor = "#031017";
    ctx.shadowBlur = 3;
    ctx.lineWidth = 1.7;
    if (t.distance !== "--" && pairedMask(frame) && validContour(frame.contour)) {
      // The engine measures in the calibrated plane. Older packets only have the screen polygon.
      let best = Infinity, bx, by;
      const polygon = frame.contour;
      if ([frame.tool_boundary_x, frame.tool_boundary_y].every(v => Number.isFinite(v) && v >= 0 && v <= 1)) {
        bx = left + frame.tool_boundary_x * width;
        by = top + frame.tool_boundary_y * height;
      } else {
        for (let i = 0; i < polygon.length; i++) {
          const [ax, ay] = polygon[i], [ex, ey] = polygon[(i + 1) % polygon.length];
          const u = left + ax * width, v = top + ay * height;
          const dx = (ex - ax) * width, dy = (ey - ay) * height;
          const k = Math.max(0, Math.min(1, ((x - u) * dx + (y - v) * dy) / (dx * dx + dy * dy || 1)));
          const px = u + k * dx, py = v + k * dy, d = (x - px) ** 2 + (y - py) ** 2;
          if (d < best) { best = d; bx = px; by = py; }
        }
      }
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(bx, by); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(bx, by, 3, 0, Math.PI * 2); ctx.fill();
      ctx.font = "bold 12px ui-monospace, Consolas, monospace";
      const w = ctx.measureText(t.distance).width + 14;
      const tx = Math.max(left, Math.min(left + width - w, (x + bx - w) / 2));
      const ty = Math.max(top, Math.min(top + height - 21, y < top + 39 ? y + 15 : y - 36));
      ctx.fillStyle = "rgba(4, 18, 26, .92)"; ctx.fillRect(tx, ty, w, 21);
      ctx.fillStyle = color; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText(t.distance, tx + 7, ty + 11);
    }
    ctx.beginPath(); ctx.arc(x, y, 8, 0, Math.PI * 2);
    for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      ctx.moveTo(x + 5 * dx, y + 5 * dy); ctx.lineTo(x + 13 * dx, y + 13 * dy);
    }
    ctx.stroke();
    ctx.restore();
  }

  function clinicalSnapshot(frame) {
    const diameter = frame?.lesion_diameter_mm, area = frame?.lesion_area_mm2;
    const index = frame?.lesion_irregularity_index;
    const vdi = frame?.vascular_density_index, ms = frame?.frangi_roi_ms;
    const vessels = Number.isFinite(vdi) && vdi >= 0 && vdi <= 1 && Number.isFinite(ms) &&
      (ms > 0 || (ms === 0 && instrumentReadout(frame).frozen));
    const measured = Number.isFinite(diameter) && diameter > 0 && Number.isFinite(area) && area > 0;
    return {
      clinical_interlock_active: nativeFlag(frame?.clinical_interlock_active),
      audit_chain_length: nativeCount(frame?.audit_chain_length),
      lesion_diameter_mm: measured ? diameter : null,
      lesion_area_mm2: measured ? area : null,
      vascular_density_index: vessels ? vdi : null,
      frangi_roi_ms: vessels ? ms : null,
      lesion_irregularity_index: measured && Number.isFinite(index) && index >= 0 && index <= 1 ? index : null,
    };
  }

  function boundaryReadout(frame) {
    const raw = frame?.boundary_uncertainty_score, u = frame?.contour_uncertainty_mm;
    const d = clinicalSnapshot(frame).lesion_diameter_mm;
    const score = Number.isFinite(raw) && raw >= 0 && raw <= 1 ? raw : null;
    const tier = frame?.size_risk_tier;
    const valid = score !== null && d !== null && Number.isFinite(u) && u > 0 &&
      tier === (d < 5 ? 1 : d < 10 ? 2 : 3);
    const crossing = valid ? [5, 10].filter(t => d - u < t && d + u >= t) : [];
    const label = valid ? ["", "Diminutive", "Small", "Large"][tier] : "--";
    const range = valid ? ["", "< 5 mm", "5 – < 10 mm", "≥ 10 mm"][tier] : "";
    const diameter = d === null ? "--" : d.toFixed(2) + (valid ? " ± " + u.toFixed(2) : "") + " mm";
    const note = crossing.length ? "区间跨 " + crossing.join(" / ") + " mm，按中心值分档" :
      valid ? "尺寸区间在同一档内" : score === null ? "无有效配对轮廓" : "物理尺度缺测";
    return { score, diameter, tier: valid ? tier : 0, label, range,
      note: (instrumentReadout(frame).frozen && score !== null ? "器械交互冻结 · " : "") + note };
  }

  function odometryReadout(frame) {
    const gain = frame?.odom_lcc_gain, radius = frame?.odom_radial_offset_mm;
    return {
      gain: Number.isFinite(gain) && gain > 0 ? gain.toFixed(4) + "×" : "--",
      radius: Number.isFinite(radius) && radius >= 0 ? radius.toFixed(3) + " mm" : "--",
      steps: nativeCount(frame?.odom_damped_steps) ?? "--",
    };
  }

  function odometryReport(frame) {
    const o = odometryReadout(frame);
    return '<section class="report-card" id="odometryReport"><h2>管腔约束里程计</h2>' +
      '<p>光度增益 ' + o.gain + ' · 径向偏心距 ' + o.radius + ' · 阻尼次数 ' + o.steps + '</p>' +
      '<p>名义管腔几何约束代理，未经真实电磁或光学空间定位仪标定。</p></section>';
  }

  function showBoundary(frame) {
    const b = boundaryReadout(frame);
    dom.lesionDiameter.textContent = b.diameter;
    dom.boundaryScore.textContent = b.score?.toFixed(3) ?? "--";
    dom.boundaryGauge.style.setProperty("--amount", ((b.score ?? 0) * 100).toFixed(2) + "%");
    dom.sizeRiskTier.textContent = b.label;
    dom.sizeRiskTier.dataset.tier = String(b.tier);
    dom.sizeRiskRange.textContent = b.range;
    dom.boundaryNote.textContent = b.note;
  }

  function boundaryReport(frame) {
    const b = boundaryReadout(frame);
    return '<section class="report-card" id="boundaryReport"><h2>边界不确定性与尺寸分档</h2>' +
      '<p>等效直径 ' + b.diameter + ' · 边界不确定性 ' + (b.score?.toFixed(3) ?? "--") + '</p>' +
      '<p>尺寸分档 ' + b.label + ' ' + b.range.replace("<", "&lt;") + ' · ' + b.note + '</p>' +
      '<p>半宽来自二维图像梯度与投影尺度。尺寸仅为研究代理，未经实体标定尺或离体病理测量验证。</p></section>';
  }

  function hasBoundaryBand(frame) {
    const score = frame.boundary_uncertainty_score;
    return Number.isFinite(score) && score > 0 && score <= 1 && !nativeFlag(frame.bypass_active);
  }

  function drawBoundaryBand(ctx, frame, width) {
    if (!hasBoundaryBand(frame)) return;
    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineWidth = frame.boundary_uncertainty_score * Math.min(32, Math.max(12, width * .035));
    ctx.strokeStyle = "rgba(167, 154, 255, 0.36)";
    ctx.stroke();
    ctx.restore();
    observedPerformance.boundaryPaints += 1;
  }

  function vesselReadout(snapshot) {
    const vdi = snapshot.vascular_density_index, ms = snapshot.frangi_roi_ms;
    return {
      density: vdi === null ? "--" : (vdi * 100).toFixed(2) + "%",
      timing: ms === null ? "--" : ms === 0 ? "已冻结" : ms.toFixed(3) + " ms",
    };
  }

  function vesselReport(frame) {
    const v = vesselReadout(clinicalSnapshot(frame));
    return `<section class="report-card" id="vesselReport"><h2>Frangi vesselness</h2>
      <p>Latest lesion ROI · VDI <strong>${v.density}</strong> · Frangi <strong>${v.timing}</strong></p>
      <p>VDI measures the fraction of dark ridge responses above threshold inside the contour.
      Missing measurements appear as --. This texture proxy has no validated clinical interpretation.</p></section>`;
  }

  function eventReadout(frame) {
    const bbps = frame?.bbps_score;
    const valid = Number.isFinite(bbps) && bbps >= 0 && bbps <= 3;
    return {
      unique: nativeCount(frame?.unique_lesion_count) ?? "--",
      recalls: nativeCount(frame?.reid_recall_count) ?? "--",
      score: valid ? bbps.toFixed(2) + " / 3" : "--",
      low: valid && bbps < 1.5,
    };
  }

  function lumenSnapshot(frame) {
    const u = frame?.lumen_center_x, v = frame?.lumen_center_y;
    const confidence = frame?.lumen_confidence, ms = frame?.optics_comp_ms;
    const strength = frame?.optics_strength;
    if (typeof frame?.optics_enabled !== "boolean" || !isFiniteNumber(ms) || ms < 0 ||
        ![u, v, confidence, strength].every(t => isFiniteNumber(t) && t >= 0 && t <= 1)) return null;
    return { u, v, confidence, ms, strength, enabled: frame.optics_enabled, tracking: confidence >= .45 };
  }

  function opticalPosition(s) {
    return s?.enabled ? [s.u, s.v].map(v => v.toFixed(3)).join(" / ") : "--";
  }

  function syncOpticsControls(s) {
    dom.opticsToggle.checked = Boolean(s?.enabled);
    dom.opticsStrength.value = String(s?.strength ?? .7);
    dom.opticsValue.textContent = Math.round((s?.strength ?? .7) * 100) + "%";
  }

  function multiSnapshot(frame) {
    const active = nativeFlag(frame?.safety_first_active);
    const count = nativeCount(frame?.active_lesion_count);
    const rescued = nativeCount(frame?.small_lesion_rescued_count);
    if (active === null || count === null || count > 8 || rescued === null) return null;
    const overlap = frame.multi_tracker_mean_iou;
    const iou = frame.multi_tracker_matches > 0 && Number.isFinite(overlap) && overlap >= 0 && overlap <= 1
      ? overlap.toFixed(3) : "--";
    return {active, count, rescued, iou};
  }

  function showMulti(frame) {
    const s = multiSnapshot(frame);
    dom.activeLesionCount.textContent = String(s?.count ?? "--");
    dom.smallLesionRescuedCount.textContent = String(s?.rescued ?? "--");
    dom.multiTrackerIou.textContent = s?.iou ?? "--";
    if (s && !safetyPending && safetyRequested === s.active) safetyRequested = null;
    if (!safetyPending) dom.safetyFirstToggle.checked = safetyRequested ?? s?.active ?? true;
    dom.safetyFirstHint.textContent = !s ? "等待追踪遥测。" :
      safetyRequested !== null ? "已切换，等候下一帧。读数对应当前画面。" :
      s.active ? "虚线为次级轨迹。琥珀色表示低分续接，按目标帧累计，含短时模糊。" :
        "虚线为次级轨迹。低分续接已关闭，累计值保留。";
  }

  function multiReport(frame) {
    const s = multiSnapshot(frame);
    if (!s) return "";
    return '<section class="report-card" id="multiLesionReport"><h2>安全优先防漏检 · Safety-First ' +
      (s.active ? "ON" : "OFF") + '</h2><p>活跃病灶 ' + s.count + ' · 微小目标挽救 ' + s.rescued +
      ' 目标帧 · 平均 IoU ' + s.iou + '</p><p>累计值包含短时模糊续接。低置信度候选可能波动，请结合时间持续性滤波判读。</p></section>';
  }

  function drawSecondaryLesions(ctx, frame, point, width, height) {
    if (!Array.isArray(frame?.active_lesions) || nativeFlag(frame.bypass_active)) return;
    const [left, top] = point(0, 0), [right, bottom] = point(width, height);
    for (const track of frame.active_lesions.slice(0, 8)) {
      const box = track?.box;
      if (track?.primary !== false || !(nativeCount(track.id) > 0) ||
          !Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) continue;
      const [a, b] = point(box[0], box[1]), [c, d] = point(box[2], box[3]);
      const x = Math.max(left, a), y = Math.max(top, b);
      const w = Math.min(right, c) - x, h = Math.min(bottom, d) - y;
      if (w <= 0 || h <= 0) continue;
      const color = track.rescued ? "#ffcf8b" : "#90d3ff";
      const label = "L" + track.id + (track.rescued ? " LOW" : "");
      ctx.save();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = color;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x, y, w, h);
      ctx.font = "600 12px monospace";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      const size = Math.min(right - left, ctx.measureText(label).width + 10);
      const tx = Math.min(x, right - size), ty = y - top >= 19 ? y - 19 : Math.min(y + h + 1, bottom - 18);
      ctx.fillStyle = "rgba(5, 15, 26, .92)";
      ctx.fillRect(tx, ty, size, 18);
      ctx.fillStyle = color;
      ctx.fillText(label, tx + 5, ty + 9, Math.max(1, size - 10));
      ctx.restore();
    }
  }

  function specularSnapshot(frame) {
    const active = frame?.specular_restore_active;
    const pixels = frame?.specular_restored_pixels, ms = frame?.specular_restore_ms;
    if (typeof active !== "boolean" || !Number.isSafeInteger(pixels) || pixels < 0 ||
        !isFiniteNumber(ms) || ms < 0 || (!active && (pixels || ms))) return null;
    return { active, pixels, cost: ms.toFixed(3) + " ms" };
  }

  function showSpecular(frame) {
    const s = specularSnapshot(frame);
    dom.specularRestoredPixels.textContent = s ? String(s.pixels) : "--";
    dom.specularRestoreMs.textContent = s?.cost ?? "-- ms";
    const bypass = Boolean(frame?.bypass_active);
    if (s && !bypass && !specularPending && specularRequested === s.active) specularRequested = null;
    if (!specularPending && !bypass) dom.specularRestoreToggle.checked = specularRequested ?? s?.active ?? true;
    dom.specularHint.textContent = !s ? "等待遥测。邻域插值仅供研究。" :
      bypass ? "本帧处于旁路，未执行插值。" :
      specularRequested !== null && specularRequested !== s.active ? "等待下一帧，读数仍对应当前画面。" :
      s.active ? "已开启。关闭可对比原图，高光下的真实纹理无法还原。" :
        "已关闭。当前显示未修复画面。";
  }

  function specularReport(frame) {
    const s = specularSnapshot(frame);
    if (!s) return "";
    const state = frame.bypass_active ? "BYPASS" : s.active ? "ON" : "OFF";
    return '<section class="report-card" id="specularReport"><h2>镜面高光漫反射修复 · Specular Restore</h2>' +
      '<p>当前帧 ' + state + ' · 修复像素 ' + s.pixels + ' · 耗时 ' + s.cost + '</p>' +
      '<p>邻域插值仅供研究，无法还原饱和区域下的真实纹理。</p></section>';
  }

  function updateLumen(frame) {
    const s = lumenSnapshot(frame);
    dom.opticsCost.textContent = s ? s.ms.toFixed(3) + " ms" : "-- ms";
    dom.lumenPosition.textContent = opticalPosition(s);
    dom.lumenConfidence.dataset.tracking = String(Boolean(s?.enabled && s.tracking));
    dom.lumenConfidence.textContent = !s ? "等待遥测" : !s.enabled ? "已关闭" :
      (s.tracking ? "跟踪" : "回退至中心") + " · 置信度 " + (s.confidence * 100).toFixed(1) + "%";
    if (!opticsPending && document.activeElement !== dom.opticsStrength) syncOpticsControls(s);
  }

  function lumenReport(frame) {
    const s = lumenSnapshot(frame);
    if (!s) return "";
    const mode = !s.enabled ? "OFF" : s.tracking ? "ON · tracking" : "ON · center fallback";
    return '<section class="report-card"><h2>Lumen · 2D optical proxy</h2>' +
      `<p>Point-light compensation: ${mode} · Strength ${Math.round(s.strength * 100)}% · ${s.ms.toFixed(3)} ms</p>` +
      `<p>Normalized X / Y: ${opticalPosition(s)} · Confidence: ${s.enabled ? s.confidence.toFixed(3) : "--"}</p>` +
      '<p>Image gradients only. No stereo or depth calibration.</p></section>';
  }

  function drawLumenCross(ctx, point, x, y, width, height) {
    if (!point?.enabled) return;
    const cx = x + point.u * width, cy = y + point.v * height;
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, 8, 0, Math.PI * 2);
    for (const d of [-1, 1]) {
      ctx.moveTo(cx + d * 4, cy); ctx.lineTo(cx + d * 15, cy);
      ctx.moveTo(cx, cy + d * 4); ctx.lineTo(cx, cy + d * 15);
    }
    ctx.lineWidth = 3.5; ctx.strokeStyle = "#00151dcc"; ctx.stroke();
    ctx.lineWidth = 1.5; ctx.strokeStyle = point.tracking ? "#72ffed" : "#a6b5c0"; ctx.stroke();
    ctx.restore();
  }

  function navigationSnapshot(frame) {
    const port = nativeCount(frame?.igtl_port);
    return {
      igtl_port: port > 65535 ? null : port,
      igtl_connected_clients: nativeCount(frame?.igtl_connected_clients),
      igtl_packets_sent: nativeCount(frame?.igtl_packets_sent),
      igtl_bytes_sent: nativeCount(frame?.igtl_bytes_sent),
    };
  }

  function navigationReadout(frame) {
    const { igtl_port: port, igtl_connected_clients: clients,
      igtl_packets_sent: packets, igtl_bytes_sent: bytes } = navigationSnapshot(frame);
    const state = port == null || clients == null ? "unavailable" : !port ? "off"
      : clients > 0 ? "connected" : "listening";
    return { state, port: port ?? "--", clients: clients ?? "--", packets: packets ?? "--", bytes: bytes ?? "--" };
  }

  function updateNavigation(frame) {
    const n = navigationReadout(frame);
    dom.igtlState.dataset.state = n.state;
    dom.igtlState.textContent = { unavailable: "等待遥测", off: "已关闭", listening: "监听中", connected: "已连接" }[n.state];
    dom.igtlDetail.textContent = `端口 ${n.port} · 客户端 ${n.clients} · 报文 ${n.packets}`;
    dom.igtlEndpoint.textContent = n.state === "unavailable" ? "--" : n.state === "off" ? "OFF"
      : `:${n.port} · ${n.clients} clients`;
    dom.igtlSent.textContent = `${n.packets} / ${n.bytes}`;
  }

  function navigationReport(frame) {
    const n = navigationReadout(frame);
    return `<section class="report-card"><h2>OpenIGTLink v3</h2>
      <p>Last snapshot <strong>${n.state}</strong> · Port ${n.port} · Clients ${n.clients}
      · Packets ${n.packets} · Bytes ${n.bytes}</p>
      <p>IMAGE, TRANSFORM and POINT. Probe pose uses visual flow and nominal withdrawal depth.
      Ghosts retain the last observed position. Research approximation only.</p></section>`;
  }

  function eventReport(frame) {
    const e = eventReadout(frame);
    return `<section class="report-card" id="eventReport"><h2>Polyp Memory</h2>
      <p>Unique Lesions <strong>${e.unique}</strong> · Re-ID Recalls <strong>${e.recalls}</strong>
      · BBPS Proxy <strong>${e.score}</strong>${e.low ? " · Low cleanliness" : ""}</p>
      <p>Session counts and latest frame cleanliness. The proxy uses color and local contrast.
      Research only. Ghosts mark past observations and do not indicate current detections.</p></section>`;
  }

  function drawGhosts(ctx, anchors, point, imageWidth, imageHeight) {
    if (!Array.isArray(anchors) || !anchors.length) return;
    ctx.save();
    ctx.font = "600 12px ui-monospace, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.strokeStyle = "#c7bcff";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    const [left, top] = point(0, 0), [right, bottom] = point(imageWidth, imageHeight);
    for (const g of anchors.slice(0, 16)) {
      if (g?.state !== "GHOST_MEMORY" || !nativeCount(g.unique_lesion_id) ||
          !Number.isFinite(g.seconds_away) || g.seconds_away < 0 || g.seconds_away > 15 ||
          !Array.isArray(g.box) || g.box.length !== 4 || !g.box.every(Number.isFinite)) continue;
      const [x1, y1, x2, y2] = g.box;
      if (x1 < 0 || y1 < 0 || x2 <= x1 || y2 <= y1 || x2 > imageWidth || y2 > imageHeight) continue;
      const [x, y] = point(x1, y1), [r, b] = point(x2, y2);
      ctx.strokeRect(x, y, r - x, b - y);
      const label = `#${g.unique_lesion_id} GHOST · ${g.seconds_away.toFixed(1)} s`;
      const width = Math.min(right - left, ctx.measureText(label).width + 10);
      const lx = Math.max(left, Math.min(x, right - width));
      const ly = Math.max(top, Math.min(bottom - 19, y >= top + 19 ? y - 19 : y));
      ctx.fillStyle = "rgba(31, 22, 57, .92)";
      ctx.fillRect(lx, ly, width, 19);
      ctx.fillStyle = "#e1daff";
      ctx.fillText(label, lx + 5, ly + 10, Math.max(1, width - 10));
    }
    ctx.restore();
  }

  const phaseLabels = ["进镜推进", "退镜筛查", "近距血管精查", "黏膜冲洗", "器械干预"];
  let photoSnapshot = null, photoRequest = null, photoRevision = 0, photoCase = null;

  function workflowValid(frame) {
    return Number.isInteger(frame?.workflow_phase) && Boolean(phaseLabels[frame.workflow_phase]) &&
      Number.isFinite(frame.effective_withdrawal_sec) && frame.effective_withdrawal_sec >= 0 &&
      Number.isInteger(frame.autodoc_captured_count) && frame.autodoc_captured_count >= 0 &&
      frame.autodoc_captured_count <= 24;
  }

  function workflowTime(value) {
    const ticks = Math.round(value * 100);
    const pad = n => String(n).padStart(2, "0");
    return pad(Math.floor(ticks / 6000)) + ":" + pad(Math.floor(ticks / 100) % 60) + "." + pad(ticks % 100);
  }

  function clearPhotos() {
    photoRevision++;
    photoRequest = photoSnapshot = photoCase = null;
    dom.photodocGallery.replaceChildren();
    if (dom.photodocPreview.open) dom.photodocPreview.close();
    dom.photodocImage.removeAttribute?.("src");
    dom.photodocReset.disabled = true;
    dom.photodocStatus.textContent = "等待原生视频";
  }

  function updateWorkflow(frame) {
    const ok = workflowValid(frame);
    if ((!ok && (photoSnapshot || photoRequest || photoCase !== null)) ||
        (ok && photoCase !== null && frame.active_case_id !== photoCase)) clearPhotos();
    if (ok) photoCase = frame.active_case_id ?? null;
    dom.workflowPhase.textContent = ok ? phaseLabels[frame.workflow_phase] : "等待遥测";
    dom.workflowPhase.dataset.phase = ok ? String(frame.workflow_phase) : "";
    dom.withdrawalTimer.textContent = ok ? workflowTime(frame.effective_withdrawal_sec) : "--:--.--";
    dom.autodocCount.textContent = (ok ? frame.autodoc_captured_count : "--") + " / 24";
  }

  function photoData(data) {
    const validStart = p => Number.isSafeInteger(p?.frame_index) && p.frame_index >= 0 &&
      Number.isSafeInteger(p.pts_us) && Number.isInteger(p.workflow_phase) && Boolean(phaseLabels[p.workflow_phase]);
    if (!workflowValid(data) || !Array.isArray(data.photos) || data.photos.length !== data.autodoc_captured_count ||
        !Array.isArray(data.timeline) || !data.timeline.every(validStart)) throw new Error("Invalid workflow");
    const photos = data.photos.map(p => {
      const png = p?.thumbnail_png_base64;
      if (!validStart(p) || !Number.isFinite(p.quality_score) || p.quality_score < 0 || p.quality_score > 1 ||
          typeof png !== "string" || png.length > 300000 || !/^iVBORw0KGgo[A-Za-z0-9+/]*={0,2}$/.test(png) ||
          !Array.isArray(p.lesions) || !p.lesions.every(t => Number.isSafeInteger(t?.unique_lesion_id) &&
            t.unique_lesion_id > 0)) throw new Error("Invalid photo");
      const ids = p.lesions.map(t => "#" + t.unique_lesion_id);
      const label = [phaseLabels[p.workflow_phase], ...ids, "F" + p.frame_index].join(" · ");
      return { src: "data:image/png;base64," + png, label, frame: p.frame_index,
        detail: (p.pts_us / 1e6).toFixed(2) + " s · 质量 " + (p.quality_score * 100).toFixed(1) + " / 100" };
    });
    return { ...data, photos };
  }

  function renderPhotos(data) {
    const changed = !photoSnapshot || data.photos.length !== photoSnapshot.photos.length ||
      data.photos.some((p, i) => p.label !== photoSnapshot.photos[i].label || p.src !== photoSnapshot.photos[i].src);
    photoSnapshot = data;
    dom.autodocCount.textContent = data.photos.length + " / 24";
    dom.photodocReset.disabled = !data.photos.length;
    dom.photodocStatus.textContent = data.photos.length ? "点击缩略图预览" : "暂无留图";
    if (!changed) return;
    dom.photodocGallery.replaceChildren(...data.photos.map(p => {
      const button = document.createElement("button"), img = document.createElement("img");
      button.type = "button";
      button.title = p.label;
      button.setAttribute("aria-haspopup", "dialog");
      img.alt = p.label;
      img.src = p.src;
      button.append(img, "F" + p.frame);
      button.addEventListener("click", () => {
        dom.photodocCaption.textContent = p.label;
        dom.photodocImage.src = p.src;
        dom.photodocDetail.textContent = p.detail;
        dom.photodocPreview.showModal();
      });
      return button;
    }));
  }

  function refreshPhotos(reset = false) {
    if (!socketConnected || !workflowValid(latest.right)) return Promise.resolve();
    if (!reset && photoRequest) return photoRequest;
    const revision = ++photoRevision, session = av8HealthRevision, finished = appState === "finished";
    if (reset) dom.photodocReset.disabled = true;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 3000);
    photoRequest = (async () => {
      try {
        const response = await fetch(API_ORIGIN + "/api/photodoc" + (reset ? "/reset" : ""), {
          method: reset ? "POST" : "GET", cache: "no-store", signal: controller.signal,
        });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const data = photoData(await response.json());
        if (revision !== photoRevision || session !== av8HealthRevision) return;
        if (reset) {
          dom.photodocPreview.close?.();
          dom.photodocImage.removeAttribute?.("src");
          latest.right.autodoc_captured_count = data.autodoc_captured_count;
        }
        renderPhotos({ ...data, finished });
      } catch {
        if (revision !== photoRevision || session !== av8HealthRevision) return;
        dom.photodocStatus.textContent = reset ? "重置失败，请重试" : "留图暂不可用";
        dom.photodocReset.disabled = !photoSnapshot?.photos.length;
      } finally {
        window.clearTimeout(timer);
        if (revision === photoRevision) photoRequest = null;
      }
    })();
    return photoRequest;
  }

  function workflowReport(frame) {
    if (!workflowValid(frame)) return "";
    const data = photoSnapshot || frame;
    const phases = (data.timeline || []).map(t =>
      (t.pts_us / 1e6).toFixed(2) + " s · F" + t.frame_index + " " + phaseLabels[t.workflow_phase]);
    const gallery = (data.photos || []).map(p =>
      '<figure><img src="' + p.src + '" alt="' + p.label + '"><figcaption>' + p.label +
      '<br>' + p.detail + '</figcaption></figure>').join("");
    return '<section class="report-card"><h2>Workflow · 检查阶段与自动留图</h2><p>' +
      phaseLabels[data.workflow_phase] + " · 有效退镜净时长 " + workflowTime(data.effective_withdrawal_sec) +
      " · 留图 " + data.autodoc_captured_count + ' / 24</p><p>' + phases.join(" → ") +
      '</p><div class="photo-grid">' + gallery + '</div><p>基于运动与光学特征的时序代理，未经完整解剖部位标注验证。' +
      '导出包含遮蔽四角的缩略图，分享前请检查图像。</p></section>';
  }

  function updateClinical(frame) {
    updateWorkflow(frame);
    const tool = instrumentReadout(frame);
    dom.toolState.textContent = tool.label;
    dom.toolState.dataset.present = String(tool.present);
    dom.toolDistance.textContent = tool.distance;
    dom.toolFreeze.hidden = !tool.frozen;
    const mosaic = mosaicReadout(frame);
    dom.lumenCoveragePct.textContent = mosaic.coverage;
    dom.lumenKeyframesCount.textContent = mosaic.count;
    dom.parisClassCode.textContent = mosaic.paris;
    dom.niceClassCode.textContent = mosaic.nice;
    dom.parisClassCode.dataset.frozen = dom.niceClassCode.dataset.frozen = String(tool.frozen);
    updateNavigation(frame);
    updateLumen(frame);
    showSpecular(frame);
    showMulti(frame);
    const events = eventReadout(frame);
    dom.uniqueLesionCount.textContent = String(events.unique);
    dom.reidRecallCount.textContent = String(events.recalls);
    dom.bbpsScore.textContent = events.score;
    dom.bbpsScore.dataset.low = String(events.low);
    dom.cleanlinessAlert.hidden = !events.low;
    const s = clinicalSnapshot(frame), limited = s.clinical_interlock_active;
    dom.interlockAlert.hidden = limited !== true;
    dom.interlockState.dataset.limited = String(limited);
    dom.interlockState.textContent = limited === null ? "等待遥测" : limited ? "AI 受限" : "未触发";
    showBoundary(frame);
    const odom = odometryReadout(frame);
    dom.odomLccGain.textContent = odom.gain;
    dom.odomRadialOffset.textContent = odom.radius;
    dom.odomDampedSteps.textContent = odom.steps;
    dom.clinicalBundleBtn.disabled = !(s.audit_chain_length > 0) || odom.gain === "--" ||
      clinicalPending.has(dom.clinicalBundleBtn);
    dom.lesionArea.textContent = s.lesion_area_mm2 === null ? "--" : s.lesion_area_mm2.toFixed(2) + " mm²";
    dom.lesionIrregularity.textContent = s.lesion_irregularity_index?.toFixed(3) ?? "--";
    const v = vesselReadout(s);
    dom.vascularDensityIndex.textContent = v.density;
    dom.frangiRoiMs.textContent = v.timing;
    dom.loupeVessels.textContent = "ROI VDI " + v.density + " · Frangi " + v.timing;
    dom.auditLength.textContent = s.audit_chain_length ?? "--";
    for (const btn of [dom.dicomBinaryBtn, dom.fhirBtn, dom.auditVerifyBtn])
      btn.disabled = !(s.audit_chain_length > 0) || clinicalPending.has(btn);
  }

  async function clinicalRequest(btn, path, mime, filename) {
    if (btn.disabled || clinicalPending.has(btn)) return;
    const revision = av8HealthRevision;
    clinicalPending.add(btn);
    btn.disabled = true;
    try {
      const response = await fetch(API_ORIGIN + path, { cache: "no-store" });
      if (!response.ok) throw new Error("HTTP " + response.status);
      if (response.headers.get("content-type")?.split(";")[0].trim().toLowerCase() !== mime)
        throw new Error("响应格式异常");
      if (!filename) {
        const data = await response.json();
        if (revision !== av8HealthRevision) return;
        if (typeof data.valid !== "boolean" || nativeCount(data.chain_length) === null ||
            !/^[0-9a-f]{64}$/.test(data.head_hash)) throw new Error("审计响应无效");
        dom.auditResult.dataset.valid = String(data.valid);
        dom.auditResult.textContent = "SHA-256 · " + (data.valid ? "校验通过" : "校验失败") +
          " · " + data.chain_length + " 条 · " + data.head_hash.slice(0, 12);
        dom.auditResult.title = data.head_hash;
        return;
      }
      const blob = await response.blob();
      if (revision !== av8HealthRevision) return;
      if (!blob.size) throw new Error("导出为空");
      const anchor = document.createElement("a");
      const url = URL.createObjectURL(blob);
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 60000);
      setNotice("已下载研究快照，分享前请检查可识别信息。", "info");
    } catch (error) {
      if (revision !== av8HealthRevision) return;
      if (!filename) {
        dom.auditResult.dataset.valid = "false";
        dom.auditResult.textContent = "SHA-256 · 无法校验";
        dom.auditResult.title = "";
      }
      setNotice("无法读取研究快照 · " + error.message, "error");
    } finally {
      clinicalPending.delete(btn);
      updateClinical(latest.right);
    }
  }

  function safetySnapshot(frame) {
    const state = nativeCount(frame?.watchdog_state);
    return {
      watchdog_state: state !== null && state <= 2 ? state : null,
      watchdog_trip_count: nativeCount(frame?.watchdog_trip_count),
      bypass_active: nativeFlag(frame?.bypass_active),
      bypass_frames: nativeCount(frame?.bypass_frames),
      hotpath_alloc_count: nativeCount(frame?.hotpath_alloc_count),
      peak_working_set_mb: latencyValue(frame?.peak_working_set_mb),
    };
  }

  function safetyReadout(frame) {
    const s = safetySnapshot(frame);
    const bypass = s.watchdog_state === 1 || s.bypass_active === true;
    const label = bypass ? "安全直通旁路" : ["正常闭环", "安全直通旁路", "半开探测"][s.watchdog_state];
    return {
      label: label ?? "等待遥测",
      level: bypass ? "bypass" : s.watchdog_state === 2 ? "warn" : s.watchdog_state === 0 ? "good" : "info",
      peak: s.peak_working_set_mb === null ? "--" : `${s.peak_working_set_mb.toFixed(1)} MB`,
      allocations: s.hotpath_alloc_count ?? "--", trips: s.watchdog_trip_count ?? "--", frames: s.bypass_frames ?? "--",
    };
  }

  function safetyReport(frame) {
    const v = safetyReadout(frame);
    return `<section class="report-card"><h2>AI 看门狗 · ${v.label}</h2>
      <p>热路径堆回退 ${v.allocations} 次 · 峰值工作集 ${v.peak} · 熔断 ${v.trips} 次 · 直通 ${v.frames} 帧</p>
      <p>仅统计受管工作区的堆回退，不代表进程全局分配。旁路帧不含 AI 检测结论。</p></section>`;
  }

  function sweepSnapshot(frame) {
    const mask = nativeCount(frame?.uncovered_quadrant_mask);
    return {
      sweep_depth_mm: latencyValue(frame?.sweep_depth_mm),
      sweep_arc_length_px: latencyValue(frame?.sweep_arc_length_px),
      uncovered_quadrant_mask: mask <= 15 ? mask : null,
    };
  }

  function recordSweep(frame) {
    const { sweep_depth_mm: z, sweep_arc_length_px: arc, uncovered_quadrant_mask: mask } = sweepSnapshot(frame);
    if (z === null || arc === null || mask === null || !isFiniteNumber(frame.sweep_dx_px) || !isFiniteNumber(frame.sweep_dy_px)) return;
    const last = sweepPath.at(-1);
    // Bound long sessions, retaining the start and integrating every received delta exactly once.
    if (sweepPath.length === 512) {
      for (let i = 1; i < 256; ++i) sweepPath[i] = sweepPath[2 * i];
      sweepPath.length = 256;
    }
    // Absolute RAS samples remain aligned when a viewer misses intermediate frames.
    const ras = isFiniteNumber(frame.odom_x_mm) && isFiniteNumber(frame.odom_y_mm);
    sweepPath.push({ x: ras ? frame.odom_x_mm : (last?.x ?? 0) + frame.sweep_dx_px,
      y: ras ? frame.odom_y_mm : (last?.y ?? 0) + frame.sweep_dy_px,
      z, arc, mask, coverage: radarCoverage(frame) ?? [0, 0, 0, 0] });
  }

  function bindWipe(input) {
    const set = () => {
      input.parentElement.style.setProperty("--split", `${input.value}%`);
      input.setAttribute("aria-valuetext", `${input.value}% before`);
    };
    input.addEventListener("input", set);
    return set;
  }

  class OpticalCockpit {
    constructor() {
      const get = id => document.getElementById(id);
      this.panel = get("optimizedPanel");
      this.status = get("ambientStatus");
      this.button = get("theaterModeBtn");
      this.overlay = get("opticalOverlayCanvas");
      this.optics = this.overlay.getContext("2d");
      this.loupeToggle = get("nbiLoupeToggle");
      this.ellipseToggle = get("confidenceEllipseToggle");
      this.heatToggle = get("spatialHeatmapToggle");
      this.waterfall = get("pipelineWaterfallCanvas");
      this.trace = this.waterfall.getContext("2d");
      this.film = get("keyframeFilmstrip");
      this.timeline = get("keyframeTimeline");
      this.empty = get("keyframeEmpty");
      this.dialog = get("wipeComparator");
      this.slider = get("wipeSlider");
      this.before = get("wipeBeforeImage");
      this.after = get("wipeAfterImage");
      this.caption = get("wipeFrameInfo");
      this.applyWipe = bindWipe(this.slider);
      this.motion = window.matchMedia("(prefers-reduced-motion: reduce)");
      this.effects = get("effectsToggle");
      this.lumenToggle = get("lumenToggle");
      this.mode = get("lumenMode");
      this.lumenCanvas = get("lumenCanvas");
      this.metrics = get("sweepMetrics");
      this.hint = get("lumenHint");
      this.backendLabel = get("lumenBackend");
      const invalidate = () => { this.lumenDirty = true; this.schedule(); };
      this.lumen = new window.LumenRenderer(this.lumenCanvas, get("lumenResetBtn"), invalidate);
      this.filters = new window.OpticalFilters(get("opticalFilterCanvas"), () => this.schedule());
      this.lumenVisible = true;
      this.effects.addEventListener("change", () => {
        document.body.classList.toggle("effects-off", !this.effects.checked);
        this.overlay.hidden = !this.effects.checked;
        if (!this.effects.checked) this.filters.begin(null);
        rightView.draw();
        this.refreshWaterfall();
        invalidate();
      });
      this.lumenToggle.addEventListener("change", () => {
        get("lumenPanel").hidden = !this.lumenToggle.checked;
        invalidate();
      });
      this.mode.addEventListener("change", invalidate);
      if (window.ResizeObserver) new ResizeObserver(invalidate).observe(this.lumenCanvas);
      else window.addEventListener("resize", invalidate);
      this.capture = document.createElement("canvas");
      this.captureContext = this.capture.getContext("2d");
      const hatch = document.createElement("canvas");
      hatch.width = hatch.height = 6;
      const hatchContext = hatch.getContext("2d");
      hatchContext.strokeStyle = "#e3f2ff9c";
      hatchContext.beginPath();
      hatchContext.moveTo(-1, 5); hatchContext.lineTo(5, -1);
      hatchContext.moveTo(1, 7); hatchContext.lineTo(7, 1); hatchContext.stroke();
      this.hatch = this.trace.createPattern(hatch, "repeat");
      this.paint = now => {
        this.raf = 0;
        if (!this.effects.checked) return;
        const start = performance.now();
        const animate = this.opticsVisible && this.drawOptics(now);
        const scroll = this.waterfallDirty && this.drawWaterfall(now);
        this.waterfallDirty = scroll;
        if (this.lumenDirty && this.lumenVisible && this.lumenToggle.checked && this.source) this.drawLumen();
        observedPerformance.drawMs += performance.now() - start;
        if (animate || scroll) this.schedule();
      };
      this.button.addEventListener("click", () => this.toggleTheater());
      for (const control of [this.loupeToggle, this.ellipseToggle, this.heatToggle]) {
        control.addEventListener("change", () => this.schedule());
      }
      const viewport = get("rightViewport");
      viewport.addEventListener("pointermove", event => {
        const bounds = this.overlay.getBoundingClientRect();
        this.pointer = [event.clientX - bounds.left, event.clientY - bounds.top];
        this.schedule();
      });
      viewport.addEventListener("pointerleave", () => { this.pointer = null; this.schedule(); });
      if (window.ResizeObserver) new ResizeObserver(() => this.refreshWaterfall()).observe(this.waterfall);
      else window.addEventListener("resize", () => this.refreshWaterfall());
      if (window.IntersectionObserver) {
        this.traceVisible = false;
        new IntersectionObserver(([entry]) => {
          this.lumenVisible = entry.isIntersecting;
          if (this.lumenVisible) invalidate();
        }).observe(this.lumenCanvas);
        new IntersectionObserver(([entry]) => {
          this.opticsVisible = entry.isIntersecting;
          if (this.opticsVisible) this.schedule();
        }).observe(this.overlay);
        new IntersectionObserver(([entry]) => {
          this.traceVisible = entry.isIntersecting;
          if (this.traceVisible) this.refreshWaterfall();
        }).observe(this.waterfall);
      } else this.traceVisible = this.opticsVisible = true;
      this.reset();
    }

    toggleTheater() {
      const enabled = document.body.classList.toggle("theater-focus");
      this.button.setAttribute("aria-pressed", String(enabled));
      this.refreshWaterfall();
    }

    reset() {
      this.samples = [];
      this.keyframes = [];
      this.pendingEvents = new Map();
      this.source = this.pointer = this.target = this.sampled = null;
      this.lumen.clear();
      this.filters.begin(null);
      this.backend = null;
      this.backendLabel.textContent = "STANDBY";
      this.metrics.textContent = "Depth -- mm · Arc -- px · Uncovered --";
      this.hint.hidden = false;
      this.lastUpdate = 0;
      this.panel.dataset.rim = "scan";
      this.status.textContent = "STANDBY";
      this.renderFilm();
      if (this.dialog.open) this.dialog.close();
      this.before.removeAttribute("src");
      this.after.removeAttribute("src");
      this.refreshWaterfall();
    }

    schedule() {
      if (!this.raf) this.raf = window.requestAnimationFrame(this.paint);
    }

    refreshWaterfall() {
      this.waterfallDirty = true;
      this.schedule();
    }

    accept(frame, events) {
      if (!this.effects.checked) return;
      const stages = stageSnapshot(frame);
      if (stages) {
        this.samples.push(stages);
        if (stages.skipped) observedPerformance.extrapolatedRows += 1;
        if (this.samples.length > WATERFALL_ROWS) this.samples.shift();
        this.lastUpdate = performance.now();
        if (this.traceVisible) this.refreshWaterfall();
      }
      if (events & (TRACK_LOCK | ARTIFACT)) {
        this.pendingEvents.set(frame.frame_index, events);
        if (this.pendingEvents.size > 16) this.pendingEvents.delete(this.pendingEvents.keys().next().value);
      }
    }

    setView(view, x, y, scale, width, height) {
      const frame = view.overlay;
      if (!frame) return;
      if (this.source?.frame !== frame) {
        this.sampled = null;
        this.target = primaryTarget(frame);
        const [rim, label] = opticalSignal(frame, this.target);
        if (this.panel.dataset.rim !== rim) this.panel.dataset.rim = rim;
        if (this.status.textContent !== label) this.status.textContent = label;
      }
      this.source = { image: view.image, frame, lumen: lumenSnapshot(frame), grid: mosaicGrid(frame), x, y, scale, width, height, canvas: view.canvas, dpr: view.dpr };
      if (!this.effects.checked) return;
      this.lumenDirty = true;
      const events = this.pendingEvents.get(frame.frame_index);
      if (events) {
        this.pendingEvents.delete(frame.frame_index);
        this.captureKeyframe(view.image, width, height, frame.frame_index, events);
      }
      this.schedule();
    }

    drawLumen() {
      const point = sweepPath.at(-1);
      const track = this.target?.track;
      const anchor = track?.state === 1 && nativeFlag(track.observed) && !nativeFlag(track.low_conf) ? this.target : null;
      this.backend = this.lumen.draw(this.source, anchor, sweepPath, this.mode.value);
      this.hint.hidden = true;
      if (this.backendLabel.textContent !== this.backend.toUpperCase()) this.backendLabel.textContent = this.backend.toUpperCase();
      if (point) this.metrics.textContent = `Depth ${point.z.toFixed(1)} mm · Arc ${point.arc.toFixed(1)} px · Uncovered ${blindSpotNames(point.mask).join("/") || "none"}`;
      this.lumenDirty = false;
      observedPerformance.lumenPaints += 1;
      if (anchor && this.mode.value !== "sweep" && this.mode.value !== "mosaic") observedPerformance.anchorPaints += 1;
    }

    drawOptics(now) {
      const ctx = this.optics;
      const source = this.source;
      if (source && (this.overlay.width !== source.canvas.width || this.overlay.height !== source.canvas.height)) {
        this.overlay.width = source.canvas.width;
        this.overlay.height = source.canvas.height;
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, this.overlay.width, this.overlay.height);
      if (!source) return false;
      const { x, y, scale, width, height, dpr, frame } = source;
      const target = this.target;
      const motion = appState === "running" && !this.motion.matches;
      const ellipse = this.ellipseToggle.checked && target && frame.kalman_cov_rx > 0 && frame.kalman_cov_ry > 0;
      const heat = this.heatToggle.checked && target;
      this.gpu = this.filters.begin(heat || this.loupeToggle.checked ? source : null);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.save();
      ctx.beginPath(); ctx.rect(x, y, width * scale, height * scale); ctx.clip();
      if (heat) this.drawContours(source, target, motion ? now : 0);
      if (ellipse) {
        const prediction = target.track.predicted_bbox;
        if (Array.isArray(prediction) && prediction.length === 4 && prediction.every(isFiniteNumber)) {
          ctx.strokeStyle = "#c6b4ff";
          ctx.globalAlpha = motion ? .66 + .24 * Math.sin(now / 360) : .88;
          ctx.lineWidth = 1.25; ctx.setLineDash([4, 4]); ctx.beginPath();
          ctx.ellipse(x + (prediction[0] + prediction[2]) * scale / 2, y + (prediction[1] + prediction[3]) * scale / 2,
            frame.kalman_cov_rx * scale * CONFIDENCE_95, frame.kalman_cov_ry * scale * CONFIDENCE_95,
            frame.kalman_cov_angle_rad || 0, 0, 2 * Math.PI);
          ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
          observedPerformance.ellipsePaints += 1;
        }
      }
      drawLumenCross(ctx, source.lumen, x, y, width * scale, height * scale);
      if (this.loupeToggle.checked) {
        const px = this.pointer && (this.pointer[0] - x) / scale;
        const py = this.pointer && (this.pointer[1] - y) / scale;
        if (this.pointer && px >= 0 && px < width && py >= 0 && py < height) this.drawLoupe(source, px, py);
        else if (target?.track.state === 1 && nativeFlag(target.track.observed)) this.drawLoupe(source, target.x, target.y);
      }
      drawInstrument(ctx, frame, x, y, width * scale, height * scale);
      ctx.restore();
      return Boolean(motion && (ellipse || heat));
    }

    drawContours(source, target, time) {
      observedPerformance.contourPaints += 1;
      const ctx = this.optics;
      const { x, y, scale, frame } = source;
      const cx = x + target.x * scale, cy = y + target.y * scale;
      const rx = Math.max(10, (target.box[2] - target.box[0]) * scale / 2);
      const ry = Math.max(10, (target.box[3] - target.box[1]) * scale / 2);
      const angle = frame.kalman_cov_angle_rad || 0;
      if (this.gpu) {
        this.filters.contours(cx, cy, rx, ry, angle, time, source.dpr);
        observedPerformance.gpuContourPaints += 1;
      } else {
        ctx.save(); ctx.translate(cx, cy); ctx.rotate(angle); ctx.scale(rx, ry);
        const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, 2.45);
        glow.addColorStop(0, "#ffa55a34"); glow.addColorStop(.48, "#42dfbf2a"); glow.addColorStop(1, "#08a6cd00");
        ctx.fillStyle = glow; ctx.fillRect(-2.45, -2.45, 4.9, 4.9);
        ctx.restore();
        ctx.lineWidth = 1;
        ["#ffcc867d", "#aafbd46e", "#59f4d15e", "#5ce8ff4c", "#4ed1ff38"].forEach((color, i) => {
          ctx.strokeStyle = color;
          const r = 1 + i * .29 + Math.sin(time / 490 + i * .5) * .035;
          ctx.beginPath(); ctx.ellipse(cx, cy, rx * r, ry * r, angle, 0, 2 * Math.PI); ctx.stroke();
        });
      }
      ctx.fillStyle = "#b8ffdc9c";
      const vectors = frame.flow_vectors;
      for (let i = 0; i < Math.min(36, vectors?.length ?? 0); ++i) {
        const v = vectors[i];
        const phase = (time / 680 + i * .38196) % 1;
        ctx.fillRect(x + (v.x + v.dx * phase) * scale, y + (v.y + v.dy * phase) * scale, 1.8, 1.8);
      }
    }

    drawLoupe(source, px, py) {
      const ctx = this.optics;
      const { x, y, scale, width, height, frame } = source;
      const radius = Math.min(78, Math.min(width, height) * scale * .21);
      if (radius < 14) return;
      const diameter = radius * 2, sourceSide = diameter / (scale * LOUPE_ZOOM);
      const sx = clamp(px, 0, width), sy = clamp(py, 0, height);
      if (this.sampled?.x !== sx || this.sampled?.y !== sy || this.sampled?.side !== sourceSide) {
        observedPerformance.loupeSamples += 1;
        this.sampled = { x: sx, y: sy, side: sourceSide };
      }
      const tx = x + sx * scale, ty = y + sy * scale;
      const gap = radius + 19;
      const lx = clamp(tx + (sx * scale + gap + radius < width * scale ? gap : -gap), x + radius + 5, x + width * scale - radius - 5);
      const ly = clamp(ty, y + radius + 5, y + height * scale - radius - 5);
      ctx.lineWidth = 1; ctx.strokeStyle = "#b5fffbc0";
      ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(lx, ly); ctx.stroke();
      ctx.save();
      ctx.beginPath(); ctx.arc(lx, ly, radius, 0, 2 * Math.PI); ctx.clip();
      if (this.gpu) {
        this.filters.loupe(source, sx, sy, sourceSide, lx, ly, diameter);
        observedPerformance.gpuLoupePaints += 1;
        ctx.clearRect(lx - radius, ly - radius, diameter, diameter);
      } else {
        ctx.fillStyle = "#06131b"; ctx.fillRect(lx - radius, ly - radius, diameter, diameter);
        drawSpectral(ctx, source.image, sx - sourceSide / 2, sy - sourceSide / 2, sourceSide, sourceSide,
          lx - radius, ly - radius, diameter, diameter);
      }
      ctx.restore();
      ctx.lineWidth = 1.5; ctx.stroke();
      ctx.beginPath(); ctx.arc(lx, ly, radius - 5, 0, 2 * Math.PI); ctx.stroke();
      ctx.lineWidth = .8; ctx.beginPath();
      for (let i = 0; i < 48; ++i) {
        const a = i * Math.PI / 24, dx = Math.cos(a), dy = Math.sin(a);
        const outer = radius - 2, inner = radius - (i % 6 === 0 ? 10 : 5);
        ctx.moveTo(lx + dx * outer, ly + dy * outer); ctx.lineTo(lx + dx * inner, ly + dy * inner);
      }
      ctx.moveTo(lx - 10, ly + .5); ctx.lineTo(lx + 10, ly + .5);
      ctx.moveTo(lx + .5, ly - 10); ctx.lineTo(lx + .5, ly + 10); ctx.stroke();
      const millimeter = hasPhysicalScale(frame) ? scale * LOUPE_ZOOM / frame.scale_mm_per_px : 0;
      const labelY = ly + radius * .58;
      ctx.font = "bold 9px monospace"; ctx.textAlign = "center";
      ctx.fillStyle = "#07131dea"; ctx.fillRect(lx - 34, labelY - 11, 68, 15);
      ctx.fillStyle = "#d7fffb"; ctx.fillText("2.5× NBI SIM", lx, labelY);
      if (millimeter >= 3 && millimeter <= radius) {
        ctx.beginPath(); ctx.moveTo(lx - millimeter / 2, labelY + 8); ctx.lineTo(lx + millimeter / 2, labelY + 8); ctx.stroke();
        ctx.fillText("1 mm", lx, labelY + 19);
      }
    }

    drawWaterfall(now) {
      if (!this.traceVisible) return false;
      const canvas = this.waterfall, ctx = this.trace;
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (width < 2 || height < 2) return false;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(width * dpr), h = Math.round(height * dpr);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const plotWidth = width - 24, top = 17, bottom = height - 8, left = 12;
      observedPerformance.waterfallPaints += 1;
      const rowHeight = (bottom - top) / WATERFALL_ROWS;
      const max = Math.max(60, Math.ceil(this.samples.reduce((n, row) => Math.max(n, row.total), 0) / 20) * 20);
      const step = plotWidth / max;
      for (let i = 0; i <= 3; ++i) {
        ctx.fillStyle = "#b3d5ee1a";
        ctx.fillRect(left + (plotWidth - 1) * i / 3, top, 1, bottom - top);
      }
      const progress = this.motion.matches ? 1 : clamp((now - this.lastUpdate) / 34, 0, 1);
      ctx.save(); ctx.beginPath(); ctx.rect(left, top, plotWidth, bottom - top); ctx.clip();
      for (let i = 0; i < this.samples.length; ++i) {
        const row = this.samples[i], y = bottom - (this.samples.length - i - 1 + progress) * rowHeight;
        let x = left;
        ctx.globalAlpha = row.skipped ? .47 : .91;
        for (let j = 0; j < PIPELINE_STAGES.length; ++j) {
          const span = row.costs[j] * step;
          ctx.fillStyle = PIPELINE_STAGES[j][1]; ctx.fillRect(x, y, span, rowHeight - 1); x += span;
        }
        if (row.skipped) { ctx.globalAlpha = .75; ctx.fillStyle = this.hatch; ctx.fillRect(left, y, Math.max(4, x - left), rowHeight - 1); }
      }
      ctx.restore();
      const budget = left + 40 * step;
      ctx.fillStyle = "#ff5e79"; ctx.fillRect(budget, top, 1, bottom - top);
      ctx.font = "10px monospace"; ctx.fillText("40 ms", budget + 4, 12);
      ctx.fillStyle = "#a9bed0"; ctx.fillText("0", left, 12);
      ctx.textAlign = "right"; ctx.fillText(`${max} ms`, width - 10, 12); ctx.textAlign = "left";
      if (!this.samples.length) ctx.fillText("Waiting for stage timings", left + 7, top + 20);
      return this.samples.length > 0 && progress < 1;
    }

    captureKeyframe(image, width, height, frame, events) {
      const scale = Math.min(1, 640 / Math.max(width, height));
      const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale));
      this.capture.width = w; this.capture.height = h;
      this.captureContext.drawImage(image, 0, 0, w, h);
      const before = this.capture.toDataURL("image/jpeg", .84);
      drawSpectral(this.captureContext, image, 0, 0, w, h);
      const after = this.capture.toDataURL("image/jpeg", .84);
      const label = (events & TRACK_LOCK) && (events & ARTIFACT) ? "Lock / Artifact" : events & TRACK_LOCK ? "Track lock" : "Artifact suppression";
      this.keyframes.push({ frame, label, before, after, aspect: w / h, artifact: Boolean(events & ARTIFACT) });
      if (this.keyframes.length > 16) this.keyframes.shift();
      this.renderFilm();
    }

    renderFilm() {
      this.empty.hidden = this.keyframes.length > 0;
      this.film.replaceChildren(); this.timeline.replaceChildren();
      const marker = (name, attributes) => {
        const node = document.createElementNS("http://www.w3.org/2000/svg", name);
        for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
        this.timeline.appendChild(node);
      };
      marker("path", { d: "M8 9H392", stroke: "currentColor", opacity: .5 });
      const first = this.keyframes[0]?.frame, last = this.keyframes.at(-1)?.frame;
      for (const frame of this.keyframes) {
        const x = first === last ? 8 : 8 + (frame.frame - first) * 384 / (last - first);
        marker("path", { d: `M${x} 4v10`, stroke: frame.artifact ? "#f7bd65" : "#58f0e0", "stroke-width": 2 });
        const button = document.createElement("button");
        button.className = "keyframe"; button.type = "button";
        const image = document.createElement("img");
        image.alt = ""; image.src = frame.before;
        const label = document.createElement("span");
        label.textContent = `${frame.label} · ${padFrame(frame.frame)}`;
        button.append(image, label);
        button.addEventListener("click", () => this.openWipe(frame));
        this.film.appendChild(button);
      }
    }

    openWipe(frame) {
      this.caption.textContent = `${frame.label} · Frame ${padFrame(frame.frame)}`;
      this.before.src = frame.before; this.after.src = frame.after;
      this.slider.parentElement.style.setProperty("--wipe-width", `${62 * frame.aspect}vh`);
      this.slider.value = 50; this.applyWipe(); this.dialog.showModal();
      this.slider.focus();
    }
  }

  class VideoView {
    constructor(canvas, placeholder, side) {
      this.canvas = canvas;
      this.side = side;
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

    updateVideoFrame(frame, overlay) {
      this.loadToken += 1;
      this.pending = null;
      const surface = this.backing;
      if (surface.width !== frame.displayWidth) surface.width = frame.displayWidth;
      if (surface.height !== frame.displayHeight) surface.height = frame.displayHeight;
      surface.getContext("2d").drawImage(frame, 0, 0);
      this.image = surface;
      this.overlay = overlay;
      if (this.draw()) observedPerformance.renderedVideoFrames += 1;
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
          if (this.draw()) observedPerformance[this.side === "right" ? "renderedVideoFrames" : "leftRenderedVideoFrames"] += 1;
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
        if (this.draw()) observedPerformance[this.side === "right" ? "renderedVideoFrames" : "leftRenderedVideoFrames"] += 1;
      };
      image.onerror = () => {
        /* keep the previous frame if a single JPEG fails to decode */
      };
      image.src = `data:image/jpeg;base64,${base64Jpeg}`;
    }

    drawTrail(ctx, points, point, color) {
      if (!points || points.length < 2) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineCap = "round";
      ctx.lineWidth = 1.6;
      let [x, y] = point(...points[0]);
      let dx, dy;
      for (let i = 1; i < points.length; ++i) {
        const [nextX, nextY] = point(...points[i]);
        ctx.globalAlpha = 0.12 + 0.78 * i / (points.length - 1);
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(nextX, nextY);
        ctx.stroke();
        dx = nextX - x; dy = nextY - y;
        x = nextX; y = nextY;
      }
      const speed = Math.hypot(dx, dy);
      if (speed > 0.25) {
        const length = clamp(speed * 3, 9, 30);
        const ux = dx / speed, uy = dy / speed;
        const tx = x + length * ux, ty = y + length * uy;
        ctx.beginPath();
        ctx.moveTo(x, y); ctx.lineTo(tx, ty);
        ctx.lineTo(tx - 5 * ux - 3 * uy, ty - 5 * uy + 3 * ux);
        ctx.moveTo(tx, ty); ctx.lineTo(tx - 5 * ux + 3 * uy, ty - 5 * uy - 3 * ux);
        ctx.stroke();
      }
      ctx.restore();
    }

    drawTracks(ctx, overlay, point, scale, left, top, width, height) {
      const precision = overlay.hud_style_mode === 0;
      const right = left + width, bottom = top + height;
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, top, width, height);
      ctx.clip();
      const drawCornerBrackets = (x, y, width, height, color, lineWidth = 1.4) => {
        const armX = Math.min(width / 3, Math.max(6, width * 0.22));
        const armY = Math.min(height / 3, Math.max(6, height * 0.22));
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.lineCap = "square";
        ctx.beginPath();
        ctx.moveTo(x, y + armY); ctx.lineTo(x, y); ctx.lineTo(x + armX, y);
        ctx.moveTo(x + width - armX, y); ctx.lineTo(x + width, y); ctx.lineTo(x + width, y + armY);
        ctx.moveTo(x, y + height - armY); ctx.lineTo(x, y + height); ctx.lineTo(x + armX, y + height);
        ctx.moveTo(x + width - armX, y + height); ctx.lineTo(x + width, y + height); ctx.lineTo(x + width, y + height - armY);
        ctx.stroke();
        ctx.restore();
      };

      const drawLabel = (x, y, boxHeight, text, color) => {
        if (width < 42 || height < 22) return;
        ctx.save();
        ctx.font = '11px "Cascadia Code", Consolas, monospace';
        const paddingX = precision ? 10 : 6;
        const labelHeight = 18;
        const labelWidth = Math.min(width - 4, ctx.measureText(text).width + paddingX * 2);
        const lx = clamp(x, left + 2, right - labelWidth - 2);
        const above = y - labelHeight - 4;
        const ly = clamp(above < top + 2 ? y + boxHeight + 4 : above, top + 2, bottom - labelHeight - 2);
        ctx.fillStyle = "rgba(11, 14, 20, 0.82)";
        ctx.strokeStyle = color;
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") {
          ctx.roundRect(lx, ly, labelWidth, labelHeight, precision ? 8 : 4);
        } else {
          ctx.rect(lx, ly, labelWidth, labelHeight);
        }
        ctx.fill();
        if (precision) {
          ctx.fillStyle = color;
          ctx.fillRect(lx + 4, ly + 4, 3, labelHeight - 8);
        } else ctx.stroke();
        ctx.fillStyle = COLOR.text;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(text, lx + paddingX, ly + labelHeight / 2 + 0.5, labelWidth - paddingX * 2);
        ctx.restore();
      };

      for (const track of overlay.tracks) {
        if (Array.isArray(overlay.active_lesions) && track.id !== overlay.primary_track_id) continue;
        if (!track.observed && Array.isArray(overlay.ghost_anchors) &&
            overlay.ghost_anchors.some(g => g?.track_id === track.id)) continue;
        const link = Array.isArray(overlay.lesion_links) && overlay.lesion_links.find(t => t?.track_id === track.id);
        const displayId = nativeCount(link?.unique_lesion_id) || track.id;
        const box = track.state === 2 ? track.predicted_bbox : track.box;
        if (!Array.isArray(box) || box.length !== 4 || !box.every(isFiniteNumber)) continue;
        const [x1, y1, x2, y2] = box;
        const [px, py] = point(x1, y1);
        const x = Math.max(px, left), y = Math.max(py, top);
        const boxWidth = Math.min(left + x2 * scale, right) - x;
        const boxHeight = Math.min(top + y2 * scale, bottom) - y;
        if (boxWidth <= 0 || boxHeight <= 0) continue;
        const confidence = isFiniteNumber(track.conf) ? track.conf : track.confidence;
        const confidenceLabel = isFiniteNumber(confidence) ? ` ${(confidence * 100).toFixed(0)}%` : "";
        const tag = !track.observed ? " PRED" : track.low_conf ? " LOW" : "";
        const color = !track.observed ? COLOR.kalman : track.low_conf ? COLOR.warn : COLOR.optimizedBright;

        if (overlay.hud_trail_active === 1) {
          this.drawTrail(ctx, track.hudTrail, point, color);
        } else if (overlay.hud_trail_active == null && Array.isArray(track.trajectory) && track.trajectory.length > 1) {
          ctx.save();
          ctx.strokeStyle = `${color}99`;
          ctx.lineWidth = 0.9;
          ctx.lineCap = "round";
          ctx.beginPath();
          track.trajectory.forEach(([tx, ty], index) => {
            const [px, py] = point(tx, ty);
            if (index === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          });
          ctx.stroke();
          ctx.restore();
        }

        let label;
        if (precision) {
          ctx.fillStyle = color;
          ctx.globalAlpha = 0.08;
          ctx.fillRect(x, y, boxWidth, boxHeight);
          ctx.globalAlpha = 1;
          // LDPolypVideo has one detection class. NICE and size belong only to the primary track.
          const primary = track.id === overlay.primary_track_id && track.observed;
          const nice = primary && [1, 2].includes(overlay.nice_type) ? ` NICE ${overlay.nice_type}` : "";
          const diameter = primary && hasPhysicalScale(overlay) && overlay.physical_diameter_mm > 0
            ? overlay.physical_diameter_mm : null;
          label = `${formatTrackId(displayId)} POLYP${nice} ${formatFixed(diameter, 1)} mm`;
        } else label = `#${String(Math.round(displayId)).padStart(2, "0")}`;
        if (overlay.hud_style_mode === 1) {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.strokeRect(x, y, boxWidth, boxHeight);
        } else drawCornerBrackets(x, y, boxWidth, boxHeight, color, track.observed ? 1.6 : 1.2);
        drawLabel(x, y, boxHeight, `${label}${confidenceLabel}${tag}`, color);
      }
      ctx.restore();
    }

    drawQuadrantRadar(ctx, overlay, right, bottom, radius) {
      const coverage = radarCoverage(overlay);
      if (!coverage || radius < 25) return;
      const x = right - radius - 6, y = bottom - radius - 6;
      const north = -Math.PI / 2, turn = 2 * Math.PI;
      const ring = (r, start, extent, color, thickness) => {
        ctx.beginPath();
        ctx.arc(x, y, r, start, start + extent);
        ctx.strokeStyle = color;
        ctx.lineWidth = thickness;
        ctx.stroke();
      };
      ctx.save();
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, turn);
      ctx.fillStyle = "rgba(11,14,20,0.80)";
      ctx.fill();
      const base = "rgba(148,163,184,0.28)";
      // Native order is superior, inferior, left, right.
      const angles = [north, -north, Math.PI, 0], sector = Math.PI / 2 - 0.1;
      for (let i = 0; i < 4; ++i) {
        const start = angles[i] - Math.PI / 4 + 0.05;
        ring(radius * 0.51, start, sector, base, radius * 0.2);
        if (coverage[i] > 0) ring(radius * 0.51, start, sector * coverage[i] / 100,
          overlay.blind_spot_mask & (1 << i) ? COLOR.warn : COLOR.optimizedBright, radius * 0.2);
      }
      const score = value => isFiniteNumber(value) && value >= 0 && value <= 100 ? value : null;
      const eqi = score(overlay.eqi_score), stability = score(overlay.eqi_stability_score);
      ring(radius * 0.73, north, turn, base, 2);
      if (stability > 0) ring(radius * 0.73, north, turn * stability / 100,
        overlay.withdrawal_status === 2 ? COLOR.baseline : overlay.withdrawal_status === 1 ? COLOR.warn : COLOR.kalman, 2);
      ring(radius * 0.88, north, turn, base, 2.5);
      if (eqi > 0) ring(radius * 0.88, north, turn * eqi / 100, COLOR.optimizedBright, 2.5);
      ctx.fillStyle = COLOR.tick;
      for (const angle of angles) {
        ctx.fillRect(x + Math.cos(angle) * radius * 0.96 - 1, y + Math.sin(angle) * radius * 0.96 - 1, 2, 2);
      }
      ctx.fillStyle = COLOR.text;
      ctx.font = 'bold 11px "Segoe UI", sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(formatInteger(eqi), x, y);
      ctx.restore();
    }

    drawStatusArcs(ctx, overlay, left, bottom) {
      ctx.save();
      ctx.font = 'bold 9px "Segoe UI", sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineCap = "round";
      const gauge = (x, label, value, maximum, color) => {
        if (!isFiniteNumber(value) || value < 0) return;
        const y = bottom - 23;
        ctx.fillStyle = "rgba(11, 14, 20, 0.78)";
        ctx.beginPath();
        ctx.arc(x, y, 17, 0, 2 * Math.PI);
        ctx.fill();
        ctx.fillStyle = COLOR.text;
        ctx.fillText(label, x, y);
        const arc = (fraction, stroke) => {
          const start = 0.75 * Math.PI;
          ctx.beginPath();
          ctx.arc(x, y, 14, start, start + fraction * 1.5 * Math.PI);
          ctx.strokeStyle = stroke;
          ctx.lineWidth = 2;
          ctx.stroke();
        };
        arc(1, "rgba(148, 163, 184, 0.35)");
        if (value > 0) arc(Math.min(value / maximum, 1), color);
      };
      const speed = overlay.calibrated_sweep_speed ?? overlay.camera_sweep_px_s;
      gauge(left + 24, "SWP", speed, 450, overlay.withdrawal_status === 2 ? COLOR.baseline :
        overlay.withdrawal_status === 1 ? COLOR.warn : COLOR.optimizedBright);
      // The native artifact detector uses Laplacian variance 40 as its clear-frame threshold.
      gauge(left + 62, "CLR", overlay.blur_score, 40, overlay.blur_score < 40 ? COLOR.warn : COLOR.optimizedBright);
      ctx.restore();
    }

    draw() {
      if (!this.ctx || this.cssWidth < 2 || this.cssHeight < 2) {
        return;
      }
      const start = performance.now();
      const ctx = this.ctx;
      const width = this.cssWidth;
      const height = this.cssHeight;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = COLOR.surface;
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
        ctx.fillStyle = COLOR.tick;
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
      if (!opticalCockpit || opticalCockpit.effects.checked) this.drawOverlay(ctx, offsetX, offsetY, scale, imageWidth, imageHeight);
      if (this.side === "right") {
        if (!opticalCockpit || !opticalCockpit.effects.checked)
          drawInstrument(ctx, this.overlay, offsetX, offsetY, drawWidth, drawHeight);
        opticalCockpit?.setView(this, offsetX, offsetY, scale, imageWidth, imageHeight);
        observedPerformance.drawMs += performance.now() - start;
      }
      return true;
    }

    drawOverlay(ctx, offsetX, offsetY, scale, imageWidth, imageHeight) {
      const overlay = this.overlay;
      if (!overlay) {
        return;
      }
      const point = (x, y) => [offsetX + x * scale, offsetY + y * scale];
      const polygon = overlay.contour;
      const burned = nativeFlag(overlay.osd_enabled) === true;
      if (overlayState.contour && (!burned || hasBoundaryBand(overlay)) &&
          pairedMask(overlay) && validContour(polygon)) {
        ctx.save();
        ctx.beginPath();
        polygon.forEach(([x, y], index) => {
          const position = point(x * imageWidth, y * imageHeight);
          if (index === 0) ctx.moveTo(position[0], position[1]); else ctx.lineTo(position[0], position[1]);
        });
        ctx.closePath();
        drawBoundaryBand(ctx, overlay, imageWidth * scale);
        if (!burned && overlay.hud_style_mode !== 0) {
          ctx.fillStyle = "rgba(20, 184, 166, 0.16)";
          ctx.fill();
        }
        if (!burned) {
          ctx.strokeStyle = COLOR.optimizedBright;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        ctx.restore();
      }
      // Native media already carries privacy masking; only the unburned HUD belongs on canvas.
      if (!burned && (overlay.packet_bytes || overlay.hud_style_mode != null || hasHudTelemetry(overlay))) {
        const width = imageWidth * scale, height = imageHeight * scale;
        if (overlay.tracks?.length) this.drawTracks(ctx, overlay, point, scale, offsetX, offsetY, width, height);
        if (overlay.hud_style_mode === 0 && width >= 96 && height >= 60) {
          this.drawStatusArcs(ctx, overlay, offsetX, offsetY + height);
        }
        if (overlay.hud_radar_active === 1) {
          this.drawQuadrantRadar(ctx, overlay, offsetX + width, offsetY + height, Math.min(39, width / 6, height / 5));
        }
      }
      if (this.side === "right") drawSecondaryLesions(ctx, overlay, point, imageWidth, imageHeight);
      if (!nativeFlag(overlay.bypass_active)) drawGhosts(ctx, overlay.ghost_anchors, point, imageWidth, imageHeight);
      if (overlayState.fov && overlay.fov) {
        const fov = overlay.fov;
        ctx.save();
        ctx.strokeStyle = "rgba(181, 200, 228, 0.85)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(offsetX + fov.x * scale, offsetY + fov.y * scale, fov.width * scale, fov.height * scale);
        ctx.restore();
      }
      if (overlayState.flow && Array.isArray(overlay.flow_vectors)) {
        ctx.save();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.78)";
        ctx.fillStyle = "rgba(56, 189, 248, 0.9)";
        ctx.lineWidth = 0.8;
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
        ctx.strokeStyle = COLOR.kalman;
        ctx.lineWidth = 1;
        ctx.lineCap = "round";
        ctx.setLineDash([5, 4]);
        for (const track of overlay.tracks) {
          const box = track.predicted_bbox;
          if (!Array.isArray(box) || box.length < 4) {
            continue;
          }
          const predicted = point(box[0], box[1]);
          const predictedWidth = (box[2] - box[0]) * scale;
          const predictedHeight = (box[3] - box[1]) * scale;
          ctx.strokeRect(predicted[0], predicted[1], predictedWidth, predictedHeight);
          if (Array.isArray(track.box) && track.box.length >= 4) {
            const observed = point((track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2);
            const target = point((box[0] + box[2]) / 2, (box[1] + box[3]) / 2);
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.moveTo(observed[0], observed[1]);
            ctx.lineTo(target[0], target[1]);
            ctx.stroke();
            ctx.setLineDash([5, 4]);
          }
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
    dom.eventCount.textContent = eventLog.length;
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
    // Only the five core stages form the proportional bar. Keep the extra timings below.
    const rows = dom.waterfall.querySelectorAll("[data-stage]");
    const values = Array.from(rows, row => right?.[`${row.dataset.stage}_ms`]);
    const max = Math.max(1, ...values.filter(isFiniteNumber));
    rows.forEach((row, index) => {
      const value = values[index];
      const available = isFiniteNumber(value);
      row.querySelector("b").textContent = formatMs(value);
      row.title = available ? `${row.firstElementChild.textContent}: ${value.toFixed(3)} ms` : "";
      row.querySelector("i").style.width = available ? `${clamp(value / max, 0, 1) * 100}%` : "0%";
      const segment = dom.pipelineSegments[index];
      if (segment) {
        segment.hidden = !available || value <= 0;
        segment.style.flexGrow = available ? value : 0;
        segment.title = row.title;
      }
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
      if (rightOnly) {
        dom.pipelineStatus.textContent = `${label}streaming ${av2Stream.stats.protocol}`;
      } else if (latest.totalFrames > 0 && latest.capturedFrames >= latest.totalFrames) {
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
    dom.engineSelect.disabled = rightOnly || !(connected && settled);
    dom.precisionSelect.disabled = !connected || commandPending || appState === "starting" ||
      (!settled && rightDone) || !modelPrecision;
    dom.modalitySelect.disabled = !connected || commandPending || appState === "starting";
    dom.pauseBtn.disabled =
      !connected ||
      commandPending ||
      !(appState === "running" || appState === "paused");
    dom.pauseBtn.textContent = appState === "paused" ? "Resume" : "Pause";
    dom.stepBtn.disabled =
      !connected || commandPending || appState !== "paused";
    dom.resetBtn.disabled = !connected || commandPending || appState === "starting";
    dom.exportBtn.disabled = exportInProgress || sessionTelemetry.length === 0;
    dom.traceExportBtn.disabled = !connected;
    dom.chromeTraceBtn.disabled = !connected && !latest.right;
    dom.dicomExportBtn.disabled = dicomExportInProgress || !connected || !latest.right;
    // Mute must remain immediate even while a native command is in flight.
    dom.audioMuteBtn.disabled = false;
    const liveNative = connected && ["running", "paused"].includes(appState) && !rightDone &&
      av8Snapshot(latest.right).active_conf_threshold !== null;
    dom.confidenceRange.disabled = !liveNative;
    dom.confidenceInput.disabled = !liveNative;
    dom.saveClipBtn.disabled = !liveNative || clipTriggerPending;
    dom.safetyFirstToggle.disabled = !liveNative || safetyPending || !multiSnapshot(latest.right);
    dom.specularRestoreToggle.disabled = !liveNative || specularPending || !specularSnapshot(latest.right);
    dom.opticsToggle.disabled = dom.opticsStrength.disabled =
      !liveNative || opticsPending || !lumenSnapshot(latest.right);
    dom.vascularEnhanceSelect.disabled = !liveNative || vascularPending ||
      av10Snapshot(latest.right).vascular_enhance_active === null;
    updateIntervalControl(av14Snapshot(latest.right).detect_interval);
    updateVisualControls(av18Snapshot(latest.right));
  }

  function applyState(state, errorText) {
    if (!STATE_LABELS[state]) {
      state = "idle";
    }
    if (state !== appState) {
      if (state !== "running") cuePlayer.setPaused(true);
      else cuePlayer.setPaused(false);
      elapsedMs = activeTime();
      runningSince = state === "running" ? performance.now() : null;
    }
    appState = state;
    opticalCockpit?.schedule();
    dom.statePill.textContent = STATE_LABELS[state];
    dom.statePill.dataset.state = state;
    if (errorText) {
      setNotice(errorText, "error");
    }
    updateButtons();
    updatePipelineStatus();
  }

  function setModalityMode(mode) {
    if (!["auto", "wli", "nbi"].includes(mode)) return;
    opticalModalityMode = mode;
    dom.modalitySelect.value = mode;
  }

  function updateOpticalRouting(right) {
    const modality = right?.optical_modality === 1 ? "NBI" : right ? "WLI" : "--";
    dom.opticalModalityVal.textContent = modality;
    if (modality === "WLI" || modality === "NBI") dom.opticalModalityVal.dataset.level = modality;
    else delete dom.opticalModalityVal.dataset.level;
    const niceType = ["N/A", "NICE Type 1", "NICE Type 2"][right?.nice_type] || "N/A";
    dom.niceTypeVal.textContent = niceType;
    dom.niceConfidenceVal.textContent = isFiniteNumber(right?.nice_confidence)
      && right.nice_type > 0 ? `${(right.nice_confidence * 100).toFixed(1)} %` : "--";
    dom.jpegEncodeVal.textContent = formatMs(right?.jpeg_encode_ms);
  }

  function hasPhysicalScale(right) {
    return nativeFlag(right?.scale_calibrated) === true && isFiniteNumber(right.scale_mm_per_px) && right.scale_mm_per_px > 0
      && isFiniteNumber(right.forceps_span_mm) && right.forceps_span_mm > 0;
  }

  function physicalReadout(right) {
    const mm = right?.forceps_span_mm;
    const scale = right?.scale_mm_per_px;
    const calibrated = hasPhysicalScale(right);
    const d = right?.physical_diameter_mm;
    const area = right?.physical_area_mm2;
    const measured = calibrated && isFiniteNumber(d) && d > 0 && isFiniteNumber(area) && area > 0;
    return {
      backend: right?.seg_backend === "HEURISTIC_ROI" ? "HEURISTIC" :
        right?.seg_backend === "ONNX_SEG" || right?.seg_backend === "DISABLED" || right?.seg_backend === "UNKNOWN"
          ? right.seg_backend : "--",
      calibrated,
      status: calibrated ? `CALIBRATED ${mm.toFixed(1)}mm Forceps` : "UNCALIBRATED",
      scale: calibrated ? `${scale.toFixed(4)} mm/px` : "-- mm/px",
      size: measured ? `Est. Ø ${d.toFixed(1)} mm · ${area.toFixed(1)} mm²` : "--",
    };
  }

  function sweepReadout(right) {
    const calibrated = isFiniteNumber(right?.calibrated_sweep_speed);
    const raw = right?.camera_sweep_px_s;
    const value = calibrated ? right.calibrated_sweep_speed : raw;
    const depth = isFiniteNumber(right?.relative_depth) ? `${right.relative_depth.toFixed(2)}x` : "--";
    return {
      speed: `${formatFixed(value, 1)} px/s${!calibrated && isFiniteNumber(raw) ? " raw" : ""}`,
      depth: `Depth ${depth}`,
      axial: formatFixed(right?.axial_motion_score, 2),
      source: right?.depth_backend === "PROXY" || right?.depth_backend === "ONNX" ? right.depth_backend : "--",
    };
  }

  function updateScanQc(right) {
    const physical = physicalReadout(right);
    dom.physicalSize.textContent = physical.size;
    dom.segBackend.textContent = physical.backend;
    dom.scaleValue.textContent = physical.scale;
    dom.scaleStatus.textContent = physical.status;
    dom.scaleStatus.dataset.calibrated = String(physical.calibrated);
    const status = ["NORMAL", "CAUTION", "RAPID"][right?.withdrawal_status];
    dom.scanStatus.textContent = status || "--";
    if (status) dom.scanStatus.dataset.level = status;
    else delete dom.scanStatus.dataset.level;
    const sweep = sweepReadout(right);
    dom.scanSpeed.textContent = sweep.speed;
    dom.scanSpeed.title = `Raw image motion: ${formatFixed(right?.camera_sweep_px_s, 1)} px/s`;
    dom.scanDepth.textContent = sweep.depth;
    dom.scanDepth.title = `${sweep.source} · Axial ${sweep.axial} (positive: contraction)`;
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
        ? `${sweepReadout(right).speed} with blur`
        : "between received frames";
      addEvent(`Scan Speed QC: RAPID (${detail}). Total alerts: ${formatInteger(right.rapid_events)}.`, "warn");
    }
    const recovered = (right.reid_recoveries ?? 0) - (previous?.reid_recoveries ?? 0);
    if (recovered > 0) {
      addEvent(`Re-ID recovered ${recovered} after occlusion. Total: ${right.reid_recoveries}.`, "good");
    }
  }

  function activeTime() {
    return elapsedMs + (runningSince === null ? 0 : performance.now() - runningSince);
  }

  function updateFps() {
    if (runningSince === null) return;
    const now = activeTime();
    const windowMs = Math.min(now, 2000);
    for (const side of ["left", "right"]) {
      const times = fpsWindow[side];
      while (times.length && times[0] <= now - 2000) times.shift();
      const fps = windowMs < 250 ? null : times.length * 1000 / windowMs;
      dom[`${side}FpsVal`].textContent = formatFixed(fps, 1);
    }
    dom.effectiveFpsVal.textContent = dom.rightFpsVal.textContent;
  }

  let confidenceTimer = null;
  let confidenceRevision = 0;
  let confidencePending = false;
  let confidenceQueue = Promise.resolve();
  let clipTriggerPending = false;
  let av8HealthRevision = 0;
  let av8HealthRequest = null;

  let clipReviewRequest = null;
  let clipReviewGeneration = 0;
  let clipTimelineRequest = null;
  let clipTimelineGeneration = 0;
  let clipTimeline = null;
  let clipOverlayAnimation = null;
  let clipOverlayObserver = null;

  function reviewTimeline(data) {
    if (!data || !Number.isSafeInteger(data.width) || data.width <= 0 ||
        !Number.isSafeInteger(data.height) || data.height <= 0 || !Array.isArray(data.frames)) {
      throw new Error("Invalid recorded metadata timeline");
    }
    const frames = data.frames.filter(frame => frame && isFiniteNumber(frame.pts_sec) && frame.pts_sec >= 0 &&
      frame.metadata && typeof frame.metadata === "object" && !Array.isArray(frame.metadata) &&
      frame.metadata.telemetry && typeof frame.metadata.telemetry === "object" &&
      !Array.isArray(frame.metadata.telemetry));
    frames.sort((a, b) => a.pts_sec - b.pts_sec);
    return { width: data.width, height: data.height, frames };
  }

  function nearestReviewFrame(frames, time) {
    if (!frames.length || !isFiniteNumber(time)) return null;
    let low = 0, high = frames.length;
    while (low < high) {
      const middle = low + Math.floor((high - low) / 2);
      if (frames[middle].pts_sec < time) low = middle + 1; else high = middle;
    }
    if (!low) return frames[0];
    if (low === frames.length) return frames[low - 1];
    return time - frames[low - 1].pts_sec <= frames[low].pts_sec - time ? frames[low - 1] : frames[low];
  }

  function stopReviewAnimation() {
    if (clipOverlayAnimation !== null) window.cancelAnimationFrame?.(clipOverlayAnimation);
    clipOverlayAnimation = null;
  }

  function clearReviewOverlay() {
    const canvas = dom.clipReviewOverlay;
    const context = canvas.getContext?.("2d");
    if (context) {
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, canvas.width, canvas.height);
    }
    delete canvas.dataset.framePts;
    delete canvas.dataset.frameIndex;
  }

  function drawReviewOverlay() {
    clearReviewOverlay();
    const video = dom.clipReviewVideo, canvas = dom.clipReviewOverlay;
    const context = canvas.getContext?.("2d");
    const frame = clipTimeline && nearestReviewFrame(clipTimeline.frames, video.currentTime);
    const width = video.clientWidth, height = video.clientHeight;
    if (!context || !frame || !(width > 0 && height > 0) || !(video.videoWidth > 0 && video.videoHeight > 0)) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const pixelWidth = Math.round(width * dpr), pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
    const imageWidth = video.videoWidth * scale, imageHeight = video.videoHeight * scale;
    const left = (width - imageWidth) / 2, top = (height - imageHeight) / 2;
    const sx = imageWidth / clipTimeline.width, sy = imageHeight / clipTimeline.height;
    const record = frame.metadata, telemetry = record.telemetry;
    context.save();
    context.beginPath(); context.rect(left, top, imageWidth, imageHeight); context.clip();
    context.strokeStyle = COLOR.optimizedBright;
    context.lineWidth = 1.5;
    context.font = '12px "Cascadia Code", Consolas, monospace';
    context.textBaseline = "top";
    const tracks = Array.isArray(record.tracks) ? record.tracks : [];
    for (const track of tracks) {
      if (!track || !Array.isArray(track.box) || track.box.length !== 4 ||
          !track.box.every(isFiniteNumber)) continue;
      const [x1, y1, x2, y2] = track.box;
      if (x2 <= x1 || y2 <= y1) continue;
      context.strokeStyle = track.observed === false || track.observed === 0 ? COLOR.kalman : COLOR.optimizedBright;
      context.strokeRect(left + x1 * sx, top + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      const labels = [];
      if (Number.isSafeInteger(track.id) && track.id > 0) labels.push(`#${track.id}`);
      // Global physical/NICE fields describe the primary track only.
      if (track.id === telemetry.primary_track_id) {
        if (isFiniteNumber(telemetry.physical_diameter_mm) && telemetry.physical_diameter_mm > 0)
          labels.push(`${telemetry.physical_diameter_mm.toFixed(1)} mm`);
        if ([1, 2, 3].includes(telemetry.nice_type)) labels.push(`NICE ${telemetry.nice_type}`);
      }
      if (labels.length) {
        const text = labels.join(" / ");
        const textWidth = context.measureText(text).width;
        const x = clamp(left + x1 * sx, left, Math.max(left, left + imageWidth - textWidth - 8));
        const y = clamp(top + y1 * sy - 20, top, Math.max(top, top + imageHeight - 20));
        context.fillStyle = "rgba(11, 14, 20, .82)";
        context.fillRect(x, y, textWidth + 8, 19);
        context.fillStyle = COLOR.optimizedBright;
        context.fillText(text, x + 4, y + 2);
      }
    }
    const polygon = record.contour ?? telemetry.contour;
    if (validContour(polygon)) {
      context.beginPath();
      polygon.forEach(([x, y], index) => {
        if (!index) context.moveTo(left + x * imageWidth, top + y * imageHeight);
        else context.lineTo(left + x * imageWidth, top + y * imageHeight);
      });
      context.closePath();
      context.strokeStyle = COLOR.optimizedBright;
      context.fillStyle = "rgba(20, 184, 166, .16)";
      context.fill(); context.stroke();
    }
    context.restore();
    canvas.dataset.framePts = String(frame.pts_sec);
    if (Number.isSafeInteger(record.frame_index)) canvas.dataset.frameIndex = String(record.frame_index);
  }

  function animateReviewOverlay() {
    stopReviewAnimation();
    drawReviewOverlay();
    if (clipTimeline?.frames.length && !dom.clipReviewVideo.paused && !dom.clipReviewVideo.ended)
      clipOverlayAnimation = window.requestAnimationFrame(animateReviewOverlay);
  }

  function resetReviewTimeline() {
    clipTimelineRequest?.abort();
    clipTimelineRequest = null;
    clipTimelineGeneration += 1;
    clipTimeline = null;
    stopReviewAnimation();
    clearReviewOverlay();
    clipOverlayObserver?.disconnect();
    clipOverlayObserver = null;
  }

  async function loadReviewTimeline(filename) {
    resetReviewTimeline();
    const generation = clipTimelineGeneration;
    const controller = new AbortController();
    clipTimelineRequest = controller;
    if (window.ResizeObserver) {
      clipOverlayObserver = new window.ResizeObserver(drawReviewOverlay);
      clipOverlayObserver.observe(dom.clipReviewVideo);
    }
    const timer = window.setTimeout(() => controller.abort(), 30000);
    try {
      const response = await fetch(`${API_ORIGIN}/api/clips/${encodeURIComponent(filename)}/sei`,
        { cache: "no-store", signal: controller.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const timeline = reviewTimeline(await response.json());
      if (generation !== clipTimelineGeneration) return;
      clipTimeline = timeline;
      dom.clipReviewStatus.textContent = timeline.frames.length
        ? `${filename}: ${timeline.frames.length} recorded metadata frames. Research playback only.`
        : `${filename}: no recorded SEI observations. Video playback remains available.`;
      animateReviewOverlay();
    } catch (error) {
      if (generation !== clipTimelineGeneration) return;
      dom.clipReviewStatus.textContent = `Recorded overlays unavailable: ${error.message}. Video playback remains available.`;
    } finally {
      window.clearTimeout(timer);
      if (generation === clipTimelineGeneration) clipTimelineRequest = null;
    }
  }
  let vascularMode = "auto";
  let vascularPending = false;
  let opticsPending = false;
  let safetyPending = false, safetyRequested = null;
  let specularPending = false, specularRequested = null;

  function nativeCount(value) {
    return Number.isSafeInteger(value) && value >= 0 ? value : null;
  }

  function nativeFlag(value) {
    return typeof value === "boolean" ? value : value === 0 ? false : value === 1 ? true : null;
  }

  function latencyValue(value) {
    return Number.isFinite(value) && value >= 0 ? value : null;
  }

  const PRIVACY_MODES = ["vignette", "frosted", "solid", "off"];
  const HUD_STYLES = ["precision", "classic"];
  const HUD_SWITCH = ["off", "on"];
  const visualControls = [
    { select: dom.privacyModeSelect, key: "privacy_mode", field: "privacy_mask_mode", names: PRIVACY_MODES },
    { select: dom.hudStyleSelect, key: "hud_style", field: "hud_style_mode", names: HUD_STYLES },
    { select: dom.hudTrailSelect, key: "hud_trail", field: "hud_trail_active", names: HUD_SWITCH },
    { select: dom.hudRadarSelect, key: "hud_radar", field: "hud_radar_active", names: HUD_SWITCH },
  ];

  function hasAv18Telemetry(data) {
    return data.privacy_mask_mode != null || data.hud_style_mode != null || data.privacy_masked_ratio != null;
  }

  function hasHudTelemetry(data) {
    return data.hud_trail_active != null || data.hud_radar_active != null || data.active_track_trail_len != null;
  }

  function av18Snapshot(right) {
    const privacy = right?.privacy_mask_mode, hud = right?.hud_style_mode, ratio = right?.privacy_masked_ratio;
    const flag = value => value === 0 || value === 1 ? value : null;
    const trail = flag(right?.hud_trail_active), points = nativeCount(right?.active_track_trail_len);
    return {
      privacy_mask_mode: Number.isInteger(privacy) && PRIVACY_MODES[privacy] ? privacy : null,
      hud_style_mode: Number.isInteger(hud) && HUD_STYLES[hud] ? hud : null,
      privacy_masked_ratio: isFiniteNumber(ratio) && ratio >= 0 && ratio <= 1 ? ratio : null,
      hud_trail_active: trail,
      hud_radar_active: flag(right?.hud_radar_active),
      active_track_trail_len: points <= 16 && (trail !== 0 || points === 0) ? points : null,
    };
  }

  function av18Readout(data) {
    return {
      privacyMaskMode: PRIVACY_MODES[data.privacy_mask_mode] ?? "--",
      hudStyleMode: HUD_STYLES[data.hud_style_mode] ?? "--",
      privacyMaskedRatio: formatPct(data.privacy_masked_ratio === null ? null : 100 * data.privacy_masked_ratio),
      hudTrailActive: HUD_SWITCH[data.hud_trail_active] ?? "--",
      hudRadarActive: HUD_SWITCH[data.hud_radar_active] ?? "--",
      activeTrackTrailLen: formatInteger(data.active_track_trail_len),
    };
  }

  function updateVisualControls(data) {
    const live = socketConnected && !rightDone && (appState === "running" || appState === "paused");
    for (const control of visualControls) {
      const { select, field, names } = control;
      const active = names[data[field]];
      select.disabled = !live || !active || !!control.request;
      if (control.request) continue;
      if (!live || !active || control.requested === active || control.frame !== latestRightFrame) control.requested = null;
      const value = control.requested ?? active ?? "";
      if (select.value !== value) select.value = value;
    }
  }

  function cancelVisualUpdates() {
    for (const control of visualControls) {
      control.request?.abort();
      control.request = control.requested = null;
    }
  }

  async function updateVisualMode(control) {
    const { select, names, key } = control;
    const value = select.value;
    if (select.disabled || !names.includes(value)) return;
    const controller = new AbortController();
    control.request = controller;
    select.disabled = true;
    const timer = window.setTimeout(() => controller.abort(), 5000);
    try {
      const result = await postNativeControl("/api/config", { [key]: value }, controller.signal);
      if (control.request !== controller) return;
      if (result.status !== "applied") throw new Error("Native update was not applied");
      // A paused frame still describes the old output. Never relabel it with an accepted request.
      control.requested = value;
      control.frame = latestRightFrame;
      runtimeNotice(`${key}: ${value} accepted. Active output follows native telemetry.`, "good");
    } catch (error) {
      if (control.request === controller) runtimeNotice(`${key} update failed: ${error.message}`, "error");
    } finally {
      window.clearTimeout(timer);
      if (control.request === controller) {
        control.request = null;
        updateVisualControls(av18Snapshot(latest.right));
      }
    }
  }

  function hasAv17Telemetry(data) {
    return data.fused_frontend_active != null || data.gray_plane_reused_frames != null ||
      data.blur_suppressed_frames != null;
  }

  function av17Snapshot(right) {
    return {
      fused_frontend_active: nativeFlag(right?.fused_frontend_active),
      gray_plane_reused_frames: nativeCount(right?.gray_plane_reused_frames),
      blur_suppressed_frames: nativeCount(right?.blur_suppressed_frames),
    };
  }

  function av17Readout(data) {
    return {
      fusedFrontendActive: data.fused_frontend_active === null ? "--" : data.fused_frontend_active ? "ON" : "OFF",
      grayPlaneReusedFrames: formatInteger(data.gray_plane_reused_frames),
      blurSuppressedFrames: formatInteger(data.blur_suppressed_frames),
    };
  }

  function hasAv16Telemetry(data) {
    // Earlier packets include a different glare estimate in the base telemetry.
    return data?.artifact_suppressed_frames != null || data?.fec_recovered_packets != null ||
      data?.current_target_bitrate_kbps != null;
  }

  function av16Snapshot(right) {
    const glare = right?.glare_ratio;
    const target = nativeCount(right?.current_target_bitrate_kbps);
    return {
      glare_ratio: hasAv16Telemetry(right) && Number.isFinite(glare) && glare >= 0 && glare <= 1 ? glare : null,
      artifact_suppressed_frames: nativeCount(right?.artifact_suppressed_frames),
      fec_recovered_packets: nativeCount(right?.fec_recovered_packets),
      current_target_bitrate_kbps: target <= 0x7fffffff ? target : null,
    };
  }

  function av16Readout(right) {
    const data = av16Snapshot(right);
    return {
      glareRatio: formatPct(data.glare_ratio === null ? null : 100 * data.glare_ratio),
      artifactSuppressedFrames: formatInteger(data.artifact_suppressed_frames),
      fecRecoveredPackets: formatInteger(data.fec_recovered_packets),
      currentTargetBitrateKbps: `${formatInteger(data.current_target_bitrate_kbps)} kbps`,
    };
  }

  function hasAv15Telemetry(data) {
    return data.queue_wait_p50_ms != null || data.queue_wait_p95_ms != null ||
      data.extrapolation_aborted_frames != null || data.ort_spinning_enabled != null;
  }

  function av15Snapshot(right) {
    return {
      queue_wait_p50_ms: latencyValue(right?.queue_wait_p50_ms),
      queue_wait_p95_ms: latencyValue(right?.queue_wait_p95_ms),
      extrapolation_aborted_frames: nativeCount(right?.extrapolation_aborted_frames),
      ort_spinning_enabled: nativeFlag(right?.ort_spinning_enabled),
    };
  }

  function av15Readout(right) {
    const data = av15Snapshot(right);
    return {
      queueWaitP50: formatFixed(data.queue_wait_p50_ms, 3),
      queueWaitP95: formatFixed(data.queue_wait_p95_ms, 3),
      extrapolationAbortedFrames: formatInteger(data.extrapolation_aborted_frames),
      ortSpinningEnabled: data.ort_spinning_enabled === null ? "--" : data.ort_spinning_enabled ? "ON" : "OFF",
    };
  }

  function av14Snapshot(right) {
    const processed = nativeCount(right?.frames_processed);
    const reused = nativeCount(right?.track_feature_reused_frames);
    const interval = right?.detect_interval;
    return {
      frames_processed: processed,
      infer_skipped_frames: nativeCount(right?.infer_skipped_frames),
      track_feature_reused_frames: reused,
      // Source indices include dropped frames; browser samples can omit processed ones.
      track_feature_reuse_rate_pct: processed > 0 && reused !== null && reused <= processed
        ? 100 * reused / processed : null,
      yuv_direct_preprocess_active: nativeFlag(right?.yuv_direct_preprocess_active),
      detect_interval: interval === "auto" || (Number.isInteger(interval) && interval >= 1 && interval <= 3) ? interval : null,
    };
  }

  function av14Readout(data) {
    return {
      activeDetectInterval: data.detect_interval === "auto" ? "Auto" : formatInteger(data.detect_interval),
      framesProcessed: formatInteger(data.frames_processed),
      inferSkippedFrames: formatInteger(data.infer_skipped_frames),
      trackFeatureReusedFrames: formatInteger(data.track_feature_reused_frames),
      trackFeatureReuseRate: formatPct(data.track_feature_reuse_rate_pct),
      yuvDirectPreprocess: data.yuv_direct_preprocess_active === null ? "--" : data.yuv_direct_preprocess_active ? "ON" : "OFF",
    };
  }

  let intervalRequest = null;
  let requestedInterval = null;

  function updateIntervalControl(interval) {
    const select = dom.detectIntervalSelect;
    select.disabled = !!intervalRequest || interval === null || !socketConnected || rightDone ||
      !(appState === "running" || appState === "paused");
    if (interval === requestedInterval || interval === null) requestedInterval = null;
    const value = String(requestedInterval ?? interval ?? "");
    if (!intervalRequest && select.value !== value) select.value = value;
  }

  function cancelIntervalUpdate() {
    intervalRequest?.abort();
    intervalRequest = null;
    requestedInterval = null;
    dom.detectIntervalStatus.textContent = "";
  }

  async function updateDetectInterval() {
    const select = dom.detectIntervalSelect;
    if (select.disabled || !["auto", "1", "2", "3"].includes(select.value)) return;
    const value = select.value === "auto" ? "auto" : Number(select.value);
    const controller = new AbortController();
    intervalRequest = controller;
    select.disabled = true;
    const status = dom.detectIntervalStatus;
    status.dataset.level = "info";
    status.textContent = "Updating detection interval...";
    const timer = window.setTimeout(() => controller.abort(), 5000);
    try {
      const result = await postNativeControl("/api/config", { detect_interval: value }, controller.signal);
      if (intervalRequest !== controller) return;
      if (result.status !== "applied") throw new Error("Native update was not applied");
      // While paused the frame's active interval may lag an accepted configuration.
      requestedInterval = value;
      status.dataset.level = "good";
      status.textContent = `Interval ${value} accepted. Active interval follows native telemetry.`;
    } catch (error) {
      if (intervalRequest !== controller) return;
      status.dataset.level = "error";
      status.textContent = `Interval update failed: ${error.message}`;
    } finally {
      window.clearTimeout(timer);
      if (intervalRequest === controller) {
        intervalRequest = null;
        updateIntervalControl(av14Snapshot(latest.right).detect_interval);
      }
    }
  }

  const LATENCY_STAGES = ["decode", "preprocess", "infer", "track", "osd", "encode", "e2e"];
  const LATENCY_PERCENTILES = ["p50", "p95", "p99"];

  function av13Snapshot(right) {
    const latency_ms = {};
    for (const stage of LATENCY_STAGES) {
      const row = latency_ms[stage] = {};
      for (const key of LATENCY_PERCENTILES) {
        row[key] = latencyValue(right?.latency_ms?.[stage]?.[key]);
      }
    }
    const id = right?.active_case_id, count = right?.total_cases_count, mode = right?.gpu_transfer_mode;
    return {
      active_case_id: typeof id === "string" && /^(?:CASE-\d{8}-[0-9A-F]{4})?$/.test(id) ? id : null,
      total_cases_count: Number.isSafeInteger(count) && count >= 0 ? count : null,
      gpu_transfer_mode: typeof mode === "string" && /^[A-Za-z0-9][A-Za-z0-9_.:+-]{0,30}$/.test(mode) ? mode : null,
      latency_ms,
    };
  }

  function updateLatencyMatrix(right) {
    const data = av13Snapshot(right);
    const id = right ? data.active_case_id : catalogId;
    dom.activeCaseId.textContent = id === "" ? "None" : id ?? "--";
    dom.totalCasesCount.textContent = formatInteger(right ? data.total_cases_count : catalogCount);
    dom.gpuTransferMode.textContent = data.gpu_transfer_mode ?? "--";
    dom.latencyRows.forEach((row, i) => {
      const values = data.latency_ms[LATENCY_STAGES[i]];
      LATENCY_PERCENTILES.forEach((key, j) => {
        const text = formatFixed(values[key], 3);
        const cell = row.cells[j + 1];
        if (cell.textContent !== text) cell.textContent = text;
      });
    });
  }

  const EQI_COMPONENTS = ["stability", "coverage", "duration", "modality", "measurement"];

  function av12Snapshot(right) {
    const data = {};
    for (const key of ["srtcp_protected_packets", "srtcp_auth_failures"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    const active = right?.gpu_preprocess_active;
    data.gpu_preprocess_active = typeof active === "boolean" ? active : active === 0 ? false : active === 1 ? true : null;
    data.gpu_adapter_name = typeof right?.gpu_adapter_name === "string" && right.gpu_adapter_name.length <= 128
      ? right.gpu_adapter_name : null;
    for (const key of ["eqi_score", ...EQI_COMPONENTS.map(name => `eqi_${name}_score`), "eqi_effective_seconds"]) {
      const value = right?.[key];
      data[key] = isFiniteNumber(value) && value >= 0 && (key === "eqi_effective_seconds" || value <= 100) ? value : null;
    }
    return data;
  }

  function av12Readout(right) {
    const data = av12Snapshot(right);
    const active = av11Snapshot(right).srtp_active;
    return {
      gpuPreprocess: data.gpu_preprocess_active === null ? "--" : data.gpu_preprocess_active ? "D3D11" : "CPU",
      gpuAdapterName: data.gpu_adapter_name || "--",
      srtcpStatus: data.srtcp_protected_packets === null || data.srtcp_auth_failures === null || active === null ? "--" : active ? "ON" : "OFF",
      srtcpProtectedPackets: formatInteger(data.srtcp_protected_packets),
      srtcpAuthFailures: formatInteger(data.srtcp_auth_failures),
      eqiScore: formatFixed(data.eqi_score, 1),
      ...Object.fromEntries(EQI_COMPONENTS.map(name => [
        `eqi${name[0].toUpperCase()}${name.slice(1)}Score`, formatFixed(data[`eqi_${name}_score`], 1)])),
      eqiEffectiveSeconds: `${formatFixed(data.eqi_effective_seconds, 1)} s`,
    };
  }

  function eqiDecomposition(data) {
    return { score: data.eqi_score,
      ...Object.fromEntries(EQI_COMPONENTS.map(name => [`${name}_score`, data[`eqi_${name}_score`]])),
      effective_seconds: data.eqi_effective_seconds, heuristic: true, validated_clinical_index: false,
      measurement_note: "No-lesion measurement is neutral and excluded from the weighted denominator.",
      disclaimer: "Research heuristic only; not a validated clinical index or procedure adequacy assessment." };
  }

  function av11Snapshot(right) {
    const data = {};
    for (const key of ["srtp_protected_packets", "srtp_auth_failures", "hls_variant_count"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    const active = right?.srtp_active;
    data.srtp_active = typeof active === "boolean" ? active : active === 0 ? false : active === 1 ? true : null;
    return data;
  }

  function av11Readout(right) {
    const data = av11Snapshot(right);
    return {
      srtpActive: data.srtp_active === null ? "--" : data.srtp_active ? "ON" : "OFF",
      srtpProtectedPackets: formatInteger(data.srtp_protected_packets),
      srtpAuthFailures: formatInteger(data.srtp_auth_failures),
      hlsVariantCount: formatInteger(data.hls_variant_count),
    };
  }

  function av10Snapshot(right) {
    const data = {};
    for (const key of ["hls_active_segments", "hls_sequence"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    const active = right?.vascular_enhance_active;
    data.vascular_enhance_active = typeof active === "boolean" ? active : active === 0 ? false : active === 1 ? true : null;
    const cold = right?.cold_start_first_frame_ms;
    data.cold_start_first_frame_ms = isFiniteNumber(cold) && cold >= 0 ? cold : null;
    return data;
  }

  function av10Readout(right) {
    const data = av10Snapshot(right);
    return {
      hlsSegments: `${formatInteger(data.hls_active_segments)} / ${formatInteger(data.hls_sequence)}`,
      vascularEnhanceActive: data.vascular_enhance_active === null ? "--" : data.vascular_enhance_active ? "ON" : "OFF",
      coldStartFirstFrame: formatMs(data.cold_start_first_frame_ms),
    };
  }

  function selectReviewClip(clip, button) {
    for (const item of dom.clipReviewList.children) item.setAttribute("aria-pressed", String(item === button));
    const timeline = loadReviewTimeline(clip.filename);
    dom.clipReviewVideo.src = `${API_ORIGIN}/api/clips/${encodeURIComponent(clip.filename)}`;
    dom.clipReviewVideo.load();
    dom.clipReviewMetadata.textContent = JSON.stringify({
      filename: clip.filename, size_bytes: clip.size_bytes, created_at: clip.created_at,
      duration_seconds: clip.duration_seconds, metadata: clip.metadata ?? null,
    }, null, 2);
    dom.clipReviewStatus.textContent = `Selected ${clip.filename}. Loading recorded overlays; playback is available.`;
    return timeline;
  }

  async function loadReviewClips() {
    clipReviewRequest?.abort();
    const controller = new AbortController();
    clipReviewRequest = controller;
    const generation = ++clipReviewGeneration;
    const timer = window.setTimeout(() => controller.abort(), 10000);
    dom.clipReviewStatus.textContent = "Loading saved clips...";
    dom.clipReviewRefresh.disabled = true;
    try {
      const response = await fetch(`${API_ORIGIN}/api/clips`, { cache: "no-store", signal: controller.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const result = await response.json();
      if (!Array.isArray(result.clips)) throw new Error("Invalid clip list");
      if (generation !== clipReviewGeneration) return;
      dom.clipReviewList.replaceChildren();
      let count = 0;
      for (const clip of result.clips) {
        if (!clip || typeof clip.filename !== "string" || clip.filename.length > 240 ||
            !/\.mp4$/i.test(clip.filename) || /[\\/:%?\x00-\x1f\x7f]/.test(clip.filename) || clip.filename.includes("..") ||
            !Number.isSafeInteger(clip.size_bytes) || clip.size_bytes < 0) continue;
        const button = document.createElement("button");
        button.type = "button";
        button.className = "clip-review-item";
        button.setAttribute("aria-pressed", "false");
        button.textContent = `${clip.filename} · ${formatInteger(clip.size_bytes)} bytes · ${formatFixed(clip.duration_seconds, 2)} s`;
        button.addEventListener("click", () => selectReviewClip(clip, button));
        dom.clipReviewList.appendChild(button);
        count += 1;
      }
      dom.clipReviewStatus.textContent = count ? `${count} saved clips. Select a clip to review.` : "No completed event clips saved.";
    } catch (error) {
      if (generation === clipReviewGeneration) {
        dom.clipReviewList.replaceChildren();
        dom.clipReviewStatus.textContent = `Unable to load saved clips: ${error.message}`;
      }
    } finally {
      window.clearTimeout(timer);
      if (generation === clipReviewGeneration) {
        dom.clipReviewRefresh.disabled = false;
        clipReviewRequest = null;
      }
    }
  }

  function closeClipReview() {
    resetReviewTimeline();
    clipReviewRequest?.abort();
    clipReviewRequest = null;
    clipReviewGeneration += 1;
    dom.clipReviewRefresh.disabled = false;
    dom.clipReviewVideo.pause();
    dom.clipReviewVideo.removeAttribute("src");
    dom.clipReviewVideo.load();
    dom.clipReviewMetadata.textContent = "Select a clip to view its saved SEI lesion metadata.";
  }

  async function updateSafetyFirst() {
    if (safetyPending) return;
    const revision = av8HealthRevision;
    const enabled = dom.safetyFirstToggle.checked;
    safetyPending = true;
    updateButtons();
    try {
      const result = await postNativeControl("/api/config", { safety_first: enabled });
      if (revision !== av8HealthRevision) return;
      if (result.status !== "applied" || result.health?.safety_first !== enabled)
        throw new Error("Native update was not applied");
      safetyRequested = enabled;
    } catch (error) {
      if (revision === av8HealthRevision) runtimeNotice("安全优先切换失败 " + error.message, "error");
    } finally {
      if (revision === av8HealthRevision) {
        safetyPending = false;
        showMulti(latest.right);
        updateButtons();
      }
    }
  }

  async function updateSpecular() {
    if (specularPending) return;
    const revision = av8HealthRevision;
    const enabled = dom.specularRestoreToggle.checked;
    specularPending = true;
    updateButtons();
    try {
      const result = await postNativeControl("/api/config", { specular_restore: enabled });
      if (revision !== av8HealthRevision) return;
      if (result.status !== "applied") throw new Error("Native update was not applied");
      specularRequested = enabled;
    } catch (error) {
      if (revision === av8HealthRevision) runtimeNotice("高光修复切换失败 " + error.message, "error");
    } finally {
      if (revision === av8HealthRevision) {
        specularPending = false;
        showSpecular(latest.right);
        updateButtons();
      }
    }
  }

  async function updateOptics() {
    if (opticsPending) return;
    const revision = av8HealthRevision;
    const patch = { optics_enabled: dom.opticsToggle.checked, optics_strength: Number(dom.opticsStrength.value) };
    opticsPending = true;
    updateButtons();
    try {
      const result = await postNativeControl("/api/config", patch);
      if (revision !== av8HealthRevision) return;
      if (result.status !== "applied") throw new Error("Native update was not applied");
      runtimeNotice("Optical settings apply on the next frame.", "good");
    } catch (error) {
      if (revision === av8HealthRevision) {
        syncOpticsControls(lumenSnapshot(latest.right));
        runtimeNotice("Optical settings failed: " + error.message, "error");
      }
    } finally {
      opticsPending = false;
      updateButtons();
    }
  }

  async function updateVascularEnhancement() {
    const value = dom.vascularEnhanceSelect.value;
    if (vascularPending || !["auto", "on", "off"].includes(value)) return;
    const revision = av8HealthRevision;
    vascularPending = true;
    updateButtons();
    try {
      const result = await postNativeControl("/api/config", { enhance_vascular: value });
      if (revision !== av8HealthRevision) return;
      if (result.status !== "applied") throw new Error("Native update was not applied");
      vascularMode = value;
      runtimeNotice(`Vascular enhancement: ${value}. Applies at the next frame boundary.`, "good");
    } catch (error) {
      if (revision === av8HealthRevision) {
        dom.vascularEnhanceSelect.value = vascularMode;
        runtimeNotice(`Vascular enhancement update failed: ${error.message}`, "error");
      }
    } finally {
      vascularPending = false;
      updateButtons();
    }
  }

  function av9Snapshot(right) {
    const data = {};
    const codec = right?.avc_codec_string;
    data.avc_codec_string = typeof codec === "string" && /^avc1\.[0-9a-f]{6}$/i.test(codec) ? codec : null;
    for (const key of ["rtsp_sessions_reaped", "rtcp_nack_received", "rtp_retransmitted_packets", "shm_frames_published"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    return data;
  }

  function av9Readout(right) {
    const data = av9Snapshot(right);
    return {
      avcCodecString: data.avc_codec_string || "--",
      rtspSessionsReaped: formatInteger(data.rtsp_sessions_reaped),
      rtcpNackReceived: formatInteger(data.rtcp_nack_received),
      rtpRetransmittedPackets: formatInteger(data.rtp_retransmitted_packets),
      shmFramesPublished: formatInteger(data.shm_frames_published),
    };
  }

  function av8Snapshot(right) {
    const data = {};
    for (const key of ["rtsp_tcp_sessions", "rtsp_udp_sessions", "rtsp_audio_packets_sent", "clips_saved_count"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    for (const key of ["rtsp_tcp_sessions", "rtsp_udp_sessions"]) {
      if (data[key] > 2147483647) data[key] = null;
    }
    const threshold = right?.active_conf_threshold;
    data.active_conf_threshold = isFiniteNumber(threshold) && threshold >= 0 && threshold <= 1 ? threshold : null;
    const path = right?.latest_clip_path;
    data.latest_clip_path = typeof path === "string" && path.length <= 511 && !/[\x00-\x1f\x7f]/.test(path) ? path : null;
    return data;
  }

  function av8Readout(right) {
    const data = av8Snapshot(right);
    return {
      rtspTransportSessions: `${formatInteger(data.rtsp_tcp_sessions)} / ${formatInteger(data.rtsp_udp_sessions)}`,
      rtspAudioPackets: formatInteger(data.rtsp_audio_packets_sent),
      clipsSavedCount: formatInteger(data.clips_saved_count),
      activeConfidence: formatFixed(data.active_conf_threshold, 2),
      latestClipPath: data.latest_clip_path || "--",
    };
  }

  async function postNativeControl(path, values, signal) {
    const response = await fetch(`${API_ORIGIN}${path}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, cache: "no-store", signal,
      ...(values === undefined ? {} : { body: JSON.stringify(values) }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : `HTTP ${response.status}`);
    return payload;
  }

  let caseRequest = null;
  let caseWritePending = false;
  let catalogId = null;
  let catalogCount = null;
  let lastClipCount = null;

  function renderCases({ active_case_id: id, cases }) {
    if (!Array.isArray(cases) || !cases.every(entry => typeof entry?.id === "string" && entry.id)) {
      throw new Error("Invalid case list");
    }
    const active = cases.find(entry => entry.id === id);
    if ((!active && (cases.length || id !== "")) || (active && (typeof active.note !== "string" ||
        !Array.isArray(active.clips) || !Array.isArray(active.dicoms)))) throw new Error("Invalid active case");
    const select = dom.activeCaseSelect;
    // Leave the native picker undisturbed during background catalog refreshes.
    if (!cases.length) {
      if (catalogId !== "") select.replaceChildren(new Option("No active case", ""));
    } else if (cases.length !== select.options.length || cases.some((entry, i) => select.options[i].value !== entry.id)) {
      select.replaceChildren(...cases.map(entry => new Option(entry.id, entry.id)));
    }
    if (select.value !== id) select.value = id;
    if (catalogId !== null && catalogId !== id) clearPhotos();
    const changed = catalogId !== id || catalogCount !== cases.length;
    catalogId = id;
    catalogCount = cases.length;
    if (changed && !latest.right) updateLatencyMatrix(null);
    const count = (n, label) => `${formatInteger(n)} ${label}${n === 1 ? "" : "s"}`;
    dom.caseCatalogCount.textContent = count(cases.length, "case");
    dom.activeCaseNote.textContent = active?.note ?? "";
    dom.activeCaseNote.hidden = !active?.note;
    dom.caseHistoryCounts.textContent = active
      ? `${count(active.clips.length, "clip")} · ${count(active.keyframe_count, "keyframe")}` : "No active case";
    dom.caseEqiScore.textContent = formatFixed(active?.eqi_score, 1);
    dom.caseClips.textContent = active?.clips.join("\n") || "No saved clips";
    dom.caseDicoms.textContent = active?.dicoms.join("\n") || "No saved keyframes";
  }

  async function syncCases(change) {
    if (caseWritePending) return;
    caseRequest?.abort();
    const controller = new AbortController();
    caseRequest = controller;
    const timer = window.setTimeout(() => controller.abort(), 5000);
    dom.refreshCasesBtn.disabled = true;
    if (change) {
      caseWritePending = true;
      dom.activeCaseSelect.disabled = dom.caseNote.disabled = dom.createCaseBtn.disabled = true;
      dom.caseStatus.dataset.level = "info";
      dom.caseStatus.textContent = "Updating active case…";
    }
    try {
      let payload;
      if (change) {
        payload = await postNativeControl(change.id ? "/api/cases/select" : "/api/cases", change, controller.signal);
      } else {
        const response = await fetch(`${API_ORIGIN}/api/cases`, { cache: "no-store", signal: controller.signal });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        payload = await response.json();
      }
      if (caseRequest !== controller) return;
      renderCases(payload);
      if (change?.note !== undefined) dom.caseNote.value = "";
      dom.caseStatus.textContent = "";
      dom.caseStatus.dataset.level = "good";
    } catch (error) {
      if (caseRequest !== controller) return;
      if (catalogId === null) dom.activeCaseSelect.replaceChildren(new Option("Cases unavailable", ""));
      else dom.activeCaseSelect.value = catalogId;
      dom.caseStatus.dataset.level = "error";
      dom.caseStatus.textContent = `Case ${change ? "update" : "refresh"} failed: ${error.message}. Refresh to check the active case.`;
    } finally {
      window.clearTimeout(timer);
      if (caseRequest === controller) {
        caseRequest = null;
        caseWritePending = false;
        dom.refreshCasesBtn.disabled = false;
        dom.activeCaseSelect.disabled = !catalogId;
        dom.caseNote.disabled = dom.createCaseBtn.disabled = catalogId === null;
      }
    }
  }

  function refreshAv8Health() {
    if (!socketConnected || !latest.right || !["running", "paused", "finished"].includes(appState)) return Promise.resolve();
    if (av8HealthRequest) return av8HealthRequest;
    const revision = av8HealthRevision;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 2000);
    const request = (async () => {
      try {
        const response = await fetch(`${API_ORIGIN}/api/health`, { cache: "no-store", signal: controller.signal });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const health = await response.json();
        if (revision !== av8HealthRevision || !latest.right || !health.available || !health.native) return;
        if (workflowValid(health) && health.active_case_id === latest.right.active_case_id) {
          if (health.frame_index === latest.right.frame_index || appState === "finished") {
            latest.right.autodoc_captured_count = health.autodoc_captured_count;
            updateWorkflow(latest.right);
          }
          if (appState !== "finished" || !photoSnapshot?.finished ||
              photoSnapshot.autodoc_captured_count !== health.autodoc_captured_count)
            void refreshPhotos();
        }
        if (health.igtl_port != null) {
          Object.assign(latest.right, navigationSnapshot(health));
          updateNavigation(latest.right);
        }
        const data = av8Snapshot(health);
        const quality = av12Snapshot(health);
        // A delayed poll must not put another frame's EQI on the displayed radar.
        const frameQuality = sessionTelemetry.at(-1)?.av12;
        if (frameQuality?.eqi_score != null) {
          for (const key in quality) if (key.startsWith("eqi_")) quality[key] = frameQuality[key];
        }
        Object.assign(latest.right, data, av9Snapshot(health), av10Snapshot(health), av11Snapshot(health), quality);
        // Health-only transports need one coherent snapshot; never divide counters from different polls.
        if (health.detect_interval != null) {
          const acceleration = av14Snapshot(health);
          const processed = latest.right.frames_processed;
          if (acceleration.detect_interval !== null && (processed == null ||
              (acceleration.frames_processed !== null && acceleration.frames_processed >= processed))) {
            latest.nativeAcceleration = acceleration;
            Object.assign(latest.right, acceleration);
          }
        }
        // Prefer same-frame scheduling data, even when a pending poll finishes later.
        if (latest.nativeScheduling || (!hasAv15Telemetry(latest.right) && hasAv15Telemetry(health))) {
          latest.nativeScheduling = av15Snapshot(health);
          Object.assign(latest.right, latest.nativeScheduling);
        }
        if (latest.nativeResilience || (!hasAv16Telemetry(latest.right) && hasAv16Telemetry(health))) {
          latest.nativeResilience = av16Snapshot(health);
          Object.assign(latest.right, latest.nativeResilience);
        }
        if (latest.nativeFrontend || (!hasAv17Telemetry(latest.right) && hasAv17Telemetry(health))) {
          latest.nativeFrontend = av17Snapshot(health);
          Object.assign(latest.right, latest.nativeFrontend);
        }
        if (health.watchdog_state != null && (latest.right.watchdog_state == null ||
            health.frame_index === latest.right.frame_index)) Object.assign(latest.right, safetySnapshot(health));
        if (health.clinical_interlock_active != null && health.frame_index === latest.right.frame_index)
          Object.assign(latest.right, clinicalSnapshot(health));
        // P25 output modes and P26 layers may arrive on different transports.
        const { hud_trail_active, hud_radar_active, active_track_trail_len, ...modes } = av18Snapshot(health);
        const right = latest.right;
        const style = right.hud_style_mode, trail = right.hud_trail_active, radar = right.hud_radar_active;
        if (latest.nativeVisuals || (!hasAv18Telemetry(right) && hasAv18Telemetry(health))) {
          latest.nativeVisuals = modes;
          Object.assign(right, modes);
        }
        if (latest.nativeHud || (!hasHudTelemetry(right) && hasHudTelemetry(health))) {
          latest.nativeHud = { hud_trail_active, hud_radar_active, active_track_trail_len };
          Object.assign(right, latest.nativeHud);
        }
        if (rightView?.overlay === right && (style !== right.hud_style_mode || trail !== right.hud_trail_active ||
            radar !== right.hud_radar_active)) rightView.draw();
        // A selection made while paused must not relabel the previous case's frame.
        if (health.latency_ms) {
          latest.nativeTiming = av13Snapshot(health);
          if (latest.right.active_case_id == null || health.active_case_id === latest.right.active_case_id) {
            Object.assign(latest.right, latest.nativeTiming);
          }
        }
        const sample = sessionTelemetry.at(-1);
        if (sample) markTimeline(sample, counterEvents(right));
        if (data.clips_saved_count !== lastClipCount) {
          lastClipCount = data.clips_saved_count;
          if (lastClipCount > 0) syncCases();
        }
        const rtsp = av7Snapshot(health);
        for (const key of ["rtsp_active_sessions", "rtsp_port"]) {
          if (rtsp[key] !== null) latest.right[key] = rtsp[key];
        }
        updateInspectorMetrics(latest.right);
        updateButtons();
      } catch (error) {
        if (revision === av8HealthRevision && socketConnected) {
          runtimeNotice(`Live clip / confidence health refresh failed: ${error.message}`, "error");
        }
      } finally {
        window.clearTimeout(timer);
      }
    })();
    av8HealthRequest = request;
    request.finally(() => { if (av8HealthRequest === request) av8HealthRequest = null; });
    return request;
  }

  function runtimeNotice(text, level) {
    dom.runtimeConfigStatus.textContent = text;
    dom.runtimeConfigStatus.dataset.level = level;
    if (level === "error") setNotice(text, level);
  }

  function queueConfidenceUpdate(source) {
    const value = source.value === "" ? NaN : Number(source.value);
    confidenceRevision += 1;
    if (confidenceTimer !== null) window.clearTimeout(confidenceTimer);
    confidenceTimer = null;
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      confidencePending = false;
      runtimeNotice("Confidence must be a finite number from 0 to 1.", "error");
      return;
    }
    dom.confidenceRange.value = String(value);
    dom.confidenceInput.value = String(value);
    confidencePending = true;
    runtimeNotice("Confidence update pending...", "info");
    const revision = confidenceRevision;
    confidenceTimer = window.setTimeout(() => {
      confidenceTimer = null;
      confidenceQueue = confidenceQueue.then(async () => {
        if (revision !== confidenceRevision) return;
        try {
          const result = await postNativeControl("/api/config", { conf_threshold: value });
          if (revision !== confidenceRevision) return;
          if (result.status !== "applied") throw new Error("Native update was not applied");
          const active = av8Snapshot(result.health).active_conf_threshold;
          dom.activeConfidence.textContent = formatFixed(active, 2);
          runtimeNotice(`Confidence accepted: ${formatFixed(value, 2)}. Applies at the next frame boundary.`, "good");
        } catch (error) {
          if (revision === confidenceRevision) runtimeNotice(`Confidence update failed: ${error.message}`, "error");
        } finally {
          if (revision === confidenceRevision) confidencePending = false;
        }
      });
    }, 250);
  }

  async function requestEventClip() {
    if (dom.saveClipBtn.disabled || clipTriggerPending) return;
    const revision = av8HealthRevision;
    const sample = sessionTelemetry.at(-1);
    clipTriggerPending = true;
    updateButtons();
    try {
      const result = await postNativeControl("/api/clip/trigger");
      if (revision !== av8HealthRevision) return;
      if (result.accepted !== true || result.status !== "queued") throw new Error("Native clip request was not accepted");
      markTimeline(sample, CLIP_TRIGGER);
      runtimeNotice("Event clip queued. Saved count and path update only after the file is complete.", "good");
      addEvent("Event clip queued; waiting for post-event video.", "info");
    } catch (error) {
      if (revision === av8HealthRevision) {
        runtimeNotice(`Save Event Clip failed: ${error.message}`, "error");
        addEvent("Event clip request failed.", "error");
      }
    } finally {
      if (revision === av8HealthRevision) clipTriggerPending = false;
      updateButtons();
    }
  }

  function av7Snapshot(right) {
    const data = {};
    for (const key of ["rtsp_active_sessions", "rtsp_port", "log_dropped_entries", "log_queue_depth", "log_queue_high_water"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    if (data.rtsp_port > 65535) data.rtsp_port = null;
    if (data.rtsp_active_sessions > 2147483647) data.rtsp_active_sessions = null;
    for (const key of ["yuv_simd_active", "aux_stream_active"]) {
      const value = right?.[key];
      data[key] = typeof value === "boolean" ? value : value === 0 || value === 1 ? Boolean(value) : null;
    }
    return data;
  }

  function av7Readout(right) {
    const data = av7Snapshot(right);
    return {
      rtspState: data.rtsp_port === null ? "UNAVAILABLE" : data.rtsp_port === 0 ? "RTSP OFF"
        : `RTSP :${data.rtsp_port} (${formatInteger(data.rtsp_active_sessions)} clients)`,
      rtspSessions: formatInteger(data.rtsp_active_sessions),
      yuvSimd: data.yuv_simd_active === null ? "--" : data.yuv_simd_active ? "SIMD ACTIVE" : "SCALAR / INACTIVE",
      auxStream: data.aux_stream_active === null ? "--" : data.aux_stream_active ? "AUX ACTIVE" : "AUX OFF / INACTIVE",
      logDropped: formatInteger(data.log_dropped_entries),
      logQueue: `${formatInteger(data.log_queue_depth)} / ${formatInteger(data.log_queue_high_water)}`,
    };
  }

  function av6Snapshot(right) {
    const data = {};
    for (const key of ["abr_target_bitrate_kbps", "rtcp_rr_received", "encode_queue_depth", "encode_dropped_frames"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    for (const key of ["rtcp_jitter_ms", "async_encode_ms"]) {
      data[key] = isFiniteNumber(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    const loss = right?.rtcp_fraction_lost;
    data.rtcp_fraction_lost = isFiniteNumber(loss) && loss >= 0 && loss <= 1 ? loss : null;
    const simd = right?.osd_simd_active;
    data.osd_simd_active = typeof simd === "boolean" ? simd : simd === 0 || simd === 1 ? Boolean(simd) : null;
    return data;
  }

  function av6Readout(right) {
    const data = av6Snapshot(right);
    const received = data.rtcp_rr_received > 0;
    return {
      streamAbr: `${formatInteger(data.abr_target_bitrate_kbps)} kbps / ${received && data.rtcp_fraction_lost !== null ? formatPct(data.rtcp_fraction_lost * 100) : "--"}`,
      rtcpLink: data.rtcp_rr_received === null ? "UNAVAILABLE" : received ? "RR RECEIVED" : "NO RR",
      rtcpJitter: formatMs(received ? data.rtcp_jitter_ms : null),
      rtcpReports: formatInteger(data.rtcp_rr_received),
      osdSimd: data.osd_simd_active === null ? "--" : data.osd_simd_active ? "SIMD ACTIVE" : "SCALAR / INACTIVE",
      encodeQueue: formatInteger(data.encode_queue_depth),
      encodeDropped: formatInteger(data.encode_dropped_frames),
      asyncEncode: formatMs(data.async_encode_ms),
    };
  }

  function av5Snapshot(right) {
    const data = {};
    for (const key of ["rtp_packets_sent", "rtp_bytes_sent", "rtp_packets_dropped", "rtp_send_errors",
      "vad_noise_suppressed", "worker_queue_depth", "worker_queue_high_water", "audio_capture_depth",
      "audio_capture_high_water", "audio_cue_depth", "audio_cue_high_water", "audio_marker_depth",
      "audio_marker_high_water"]) {
      data[key] = Number.isSafeInteger(right?.[key]) && right[key] >= 0 ? right[key] : null;
    }
    for (const key of ["working_set_mb", "bandpass_rms_dbfs", "zero_crossing_rate", "stream_encode_ms"]) {
      data[key] = isFiniteNumber(right?.[key]) ? right[key] : null;
    }
    for (const key of ["pip_enabled", "worker_busy"]) {
      const value = right?.[key];
      data[key] = typeof value === "boolean" ? value : value === 0 || value === 1 ? Boolean(value) : null;
    }
    return data;
  }

  function av5Readout(right) {
    const data = av5Snapshot(right);
    const pair = (current, high) => `${formatInteger(data[current])} / ${formatInteger(data[high])}`;
    return {
      rtpSent: pair("rtp_packets_sent", "rtp_bytes_sent"),
      rtpLoss: pair("rtp_packets_dropped", "rtp_send_errors"),
      vadBandpass: `${formatFixed(data.bandpass_rms_dbfs, 1)} dBFS / ${formatFixed(data.zero_crossing_rate, 4)}`,
      vadSuppressed: formatInteger(data.vad_noise_suppressed),
      pipState: data.pip_enabled === null ? "--" : data.pip_enabled ? "PiP ON" : "PiP OFF",
      workingSet: `${formatFixed(data.working_set_mb, 1)} MB`,
      workerState: data.worker_busy === null ? "--" : data.worker_busy ? "BUSY" : "IDLE",
      workerQueue: pair("worker_queue_depth", "worker_queue_high_water"),
      captureQueue: pair("audio_capture_depth", "audio_capture_high_water"),
      cueQueue: pair("audio_cue_depth", "audio_cue_high_water"),
      markerQueue: pair("audio_marker_depth", "audio_marker_high_water"),
      streamEncode: formatMs(data.stream_encode_ms),
    };
  }

  function updateInspectorMetrics(right) {
    for (const [key, value] of Object.entries(av5Readout(right))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av6Readout(right))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av7Readout(right))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av8Readout(right))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av9Readout(right))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av10Readout(right))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av11Readout(right))) dom[key].textContent = value;
    const health = av12Readout(right);
    for (const [key, value] of Object.entries(health)) dom[key].textContent = value;
    updateLatencyMatrix(right);
    const acceleration = av14Snapshot(right);
    for (const [key, value] of Object.entries(av14Readout(acceleration))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av15Readout(right))) dom[key].textContent = value;
    for (const [key, value] of Object.entries(av16Readout(right))) dom[key].textContent = value;
    const safety = safetyReadout(right);
    updateClinical(right);
    dom.watchdogBadge.textContent = safety.label;
    dom.watchdogBadge.dataset.level = safety.level;
    dom.hotpathAllocCount.textContent = safety.allocations;
    dom.peakWorkingSet.textContent = safety.peak;
    dom.watchdogTrips.textContent = safety.trips;
    dom.watchdogBypass.textContent = safety.frames;
    const frontend = av17Snapshot(right);
    for (const [key, value] of Object.entries(av17Readout(frontend))) dom[key].textContent = value;
    dom.fusedFrontendActive.dataset.level = frontend.fused_frontend_active ? "good" : "info";
    const visuals = av18Snapshot(right);
    for (const [key, value] of Object.entries(av18Readout(visuals))) dom[key].textContent = value;
    dom.privacyMaskMode.dataset.level = visuals.privacy_mask_mode === 3 ? "warn" : "info";
    updateVisualControls(visuals);
    dom.yuvDirectPreprocess.dataset.level = acceleration.yuv_direct_preprocess_active ? "good" : "info";
    updateIntervalControl(acceleration.detect_interval);
    dom.qualityHealthBadge.textContent = `EQI ${health.eqiScore} | ${health.gpuPreprocess === "D3D11" ? "D3D11 Compute" : `Prep ${health.gpuPreprocess}`} | SRTCP ${health.srtcpStatus}`;
    const confidence = av8Snapshot(right).active_conf_threshold;
    const liveNative = socketConnected && ["running", "paused"].includes(appState) && !rightDone && confidence !== null;
    dom.safetyFirstToggle.disabled = !liveNative || safetyPending || !multiSnapshot(latest.right);
    dom.specularRestoreToggle.disabled = !liveNative || specularPending || !specularSnapshot(latest.right);
    dom.opticsToggle.disabled = dom.opticsStrength.disabled =
      !liveNative || opticsPending || !lumenSnapshot(latest.right);
    dom.vascularEnhanceSelect.disabled = !liveNative || vascularPending || av10Snapshot(right).vascular_enhance_active === null;
    dom.confidenceRange.disabled = !liveNative;
    dom.confidenceInput.disabled = !liveNative;
    dom.saveClipBtn.disabled = !liveNative || clipTriggerPending;
    if (confidence !== null && !confidencePending) {
      dom.confidenceRange.value = String(confidence);
      dom.confidenceInput.value = String(confidence);
    }
    const diagnostics = av7Snapshot(right);
    dom.logDropped.dataset.level = diagnostics.log_dropped_entries === null ? "unavailable"
      : diagnostics.log_dropped_entries > 0 ? "warn" : "good";
    const feedback = av6Snapshot(right);
    dom.rtcpLink.dataset.level = !(feedback.rtcp_rr_received > 0) ? "unavailable"
      : feedback.rtcp_fraction_lost === null ? "unavailable"
      : feedback.rtcp_fraction_lost >= 0.1 ? "error" : feedback.rtcp_fraction_lost >= 0.03 ? "warn" : "good";
    dom.clockDomain.textContent = ["FILE_PTS", "LIVE_MASTER"].includes(right?.clock_domain) ? right.clock_domain : "--";
    const osd = right?.osd_enabled;
    dom.nativeOsd.textContent = typeof osd === "boolean" || osd === 0 || osd === 1
      ? `${osd ? "ON" : "OFF"} / ${formatMs(right.osd_compose_ms)}` : "--";
    dom.phiMaskedRegions.textContent = right?.phi_mode === 2 ? "OFF" : formatInteger(right?.phi_masked_regions);
    dom.hardCasesMined.textContent = formatInteger(right?.hard_cases_mined);
    dom.e2eFreshnessVal.textContent = right ? formatMs(right.e2e_latency_ms) : "--";
    dom.switchesVal.textContent = formatInteger(right?.id_switches);
    const captured = right?.packet_bytes ? right.frame_index + 1 : latest.capturedFrames;
    const dropped = right?.dropped_frames;
    const dropRate = isFiniteNumber(dropped) && captured > 0 ? (dropped / captured) * 100 : null;
    dom.staleDropVal.textContent = formatPct(dropRate);
  }

  function radarCoverage(right) {
    const values = right?.quadrant_coverage;
    return Array.isArray(values) && values.length === 4 &&
      values.every(value => isFiniteNumber(value) && value >= 0 && value <= 100) ? values : null;
  }

  function blindSpotNames(mask) {
    const names = ["Superior", "Inferior", "Left", "Right"];
    return names.filter((_, index) => (mask & (1 << index)) !== 0);
  }

  function updateMucosalRadar(right) {
    const coverage = radarCoverage(right);
    const mask = coverage ? Number(right.blind_spot_mask) & 15 : 0;
    const [top, bottom, left, rightPct] = coverage || [0, 0, 0, 0];
    const points = `90,${90 - top * 0.58} ${90 + rightPct * 0.58},90 90,${90 + bottom * 0.58} ${90 - left * 0.58},90`;
    dom.mucosalRadarArea.setAttribute("points", points);
    dom.mucosalRadarOutline.setAttribute("points", points);
    dom.mucosalRadar.dataset.alert = mask !== 0;
    const valueNodes = [dom.coverageSuperior, dom.coverageInferior, dom.coverageLeft, dom.coverageRight];
    valueNodes.forEach((node, index) => {
      node.textContent = coverage ? formatPct(coverage[index]) : "-- %";
      node.parentElement.dataset.alert = (mask & (1 << index)) !== 0;
    });
    const names = blindSpotNames(mask);
    dom.mucosalRadar.querySelector("title").textContent = valueNodes.map((node) =>
      node.previousElementSibling.textContent + ": " + node.textContent).join(" / ");
    if (!coverage) {
      dom.blindSpotStatus.textContent = "NO DATA";
      dom.blindSpotReadout.textContent = "Awaiting background flow coverage.";
      dom.blindSpotReadout.dataset.level = "";
      dom.radarHudVal.textContent = "--";
    } else if (names.length) {
      dom.blindSpotStatus.textContent = "BLIND SPOT";
      dom.blindSpotReadout.textContent = `Rapid withdrawal; low coverage: ${names.join(" / ")}.`;
      dom.blindSpotReadout.dataset.level = "warn";
      dom.radarHudVal.textContent = `${names.length} ALERT`;
    } else {
      dom.blindSpotStatus.textContent = "COVERAGE TRACKING";
      dom.blindSpotReadout.textContent = "Alert: RAPID with quadrant coverage below 35%.";
      dom.blindSpotReadout.dataset.level = "good";
      dom.radarHudVal.textContent = "TRACKING";
    }
  }

  function updateScanEventsForRadar(right, previous) {
    const mask = Number(right?.blind_spot_mask) || 0;
    const previousMask = Number(previous?.blind_spot_mask) || 0;
    if (mask && mask !== previousMask) {
      addEvent(`Mucosal radar blind spot: ${blindSpotNames(mask).join(" / ")} during rapid withdrawal.`, "warn");
    } else if (!mask && previousMask) {
      addEvent("Mucosal radar alert cleared.", "good");
    }
  }

  function updateHud(left, right) {
    updateMediaBackend(right);
    updateScanQc(right);
    updateMucosalRadar(right);
    updateOpticalRouting(right);
    dom.leftLatencyVal.textContent = formatFixed(left && left.e2e_latency_ms, 1);
    dom.leftBacklogVal.textContent = formatInteger(left && left.backlog_frames);
    dom.leftBacklogVal.toggleAttribute("data-empty", !left?.backlog_frames);
    dom.leftFrameVal.textContent = padFrame(left && left.frame_index);
    if (left) {
      const detections = formatInteger(left.detections);
      dom.leftFooter.textContent = `FIFO QUEUE · DETECTIONS ${detections}`;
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
      showBackend(right.active_ep, right.io_binding, right.protocol || "BIN", right.ep_device_label, av2Stream.snapshot());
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
      const engineLabel = actualEngine === "cpp" ? `C++20 ${right.protocol || av2Stream.stats.protocol}` : "PYTHON RING";
      dom.rightFooter.textContent = `${engineLabel} · ${tracking}`;
    }
    updateWaterfall(right);
    updateInspectorMetrics(right);
  }

  function clearHud() {
    updateMediaBackend(null);
    updateScanQc(null);
    updateMucosalRadar(null);
    updateOpticalRouting(null);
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
    dom.leftBacklogVal.toggleAttribute("data-empty", true);
    dom.leftFpsVal.textContent = "--";
    dom.rightFpsVal.textContent = "--";
    dom.effectiveFpsVal.textContent = "--";
    updateInspectorMetrics(null);
    rightDone = false;
    updateWaterfall(null);
  }

  function updateLegends() {
    const lastLatency = latencySamples[latencySamples.length - 1];
    dom.legendBaselineVal.textContent = formatMs(lastLatency && lastLatency.baseline);
    dom.legendOptimizedVal.textContent = formatMs(lastLatency && lastLatency.optimized);
    const lastArea = areaSamples.at(-1);
    const diameter = clinicalCharts && dom.trendMetric.value === "diameter";
    dom.legendAreaVal.previousElementSibling.textContent = diameter ? "Est. diameter" : "BBox";
    dom.legendAreaVal.textContent = diameter
      ? `${formatFixed(sessionTelemetry.at(-1)?.physicalDiameter, 1)} mm` : formatPct(lastArea?.value);
    dom.legendMaskVal.parentElement.hidden = Boolean(diameter);
    dom.legendMaskVal.textContent = formatPct(lastArea?.mask);
  }

  function clearTelemetry() {
    cancelIntervalUpdate();
    cancelVisualUpdates();
    av8HealthRevision += 1;
    safetyPending = false;
    safetyRequested = null;
    specularPending = false;
    specularRequested = null;
    av8HealthRequest = null;
    clipTriggerPending = false;
    confidenceRevision += 1;
    confidencePending = false;
    if (confidenceTimer !== null) window.clearTimeout(confidenceTimer);
    confidenceTimer = null;
    runtimeNotice("Live controls require an active P15 native session.", "info");
    cuePlayer.reset("reset");
    av2Stream.reset();
    latencySamples = [];
    areaSamples = [];
    sessionTelemetry = [];
    timelinePlot = null;
    inspectTimeline(null);
    lesionGroups.clear();
    lastClipCount = null;
    dom.dicomSrBtn.disabled = true;
    updateClinical(null);
    dom.auditResult.textContent = "SHA-256 · 尚未校验";
    dom.auditResult.title = "";
    dom.auditResult.dataset.valid = "";
    latencyUpdate = 0;
    lastObservedId = null;
    lastDegraded = null;
    eventLog = [];
    elapsedMs = 0;
    runningSince = null;
    fpsWindow.left.length = fpsWindow.right.length = 0;
    dom.eventStream.textContent = "";
    dom.eventCount.textContent = "0";
    actualEngine = null;
    dom.engineReadout.textContent = `Requested ${dom.engineSelect.value === "cpp" ? "C++20" : "Python Ring"} · waiting for session`;
    latestLeftFrame = null;
    latestRightFrame = null;
    latest = { left: null, right: null, totalFrames: 0, capturedFrames: 0, video: dom.videoSelect.value || "" };
    clearHud();
    sweepPath.length = 0;
    opticalCockpit?.reset();
    dom.dicomExportBtn.disabled = true;
    updateAudioReadout(null);
    updateBrowserAudioReadout(cuePlayer.snapshot());
    updateLegends();
    dom.latencyTableBody.replaceChildren();
    dom.areaTableBody.replaceChildren();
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

  function drawSeries(ctx, points, getter, geo, yMax, color, dashed = false) {
    ctx.save();
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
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
      if (!started || points[i].id !== points[i - 1]?.id) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastPoint = { x, y };
    }
    ctx.stroke();
    ctx.restore();
    if (lastPoint) {
      ctx.fillStyle = COLOR.surface;
      ctx.beginPath();
      ctx.arc(lastPoint.x, lastPoint.y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(lastPoint.x, lastPoint.y, 4, 0, Math.PI * 2);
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
      ctx.fillText("150 ms reference", geo.right - 4, targetY - 3);
      ctx.restore();
    }

    if (latencySamples.length === 0) {
      drawNoData(ctx, geo, "No samples yet");
      return;
    }
    drawSeries(ctx, latencySamples, (sample) => sample.baseline, geo, yMax, COLOR.baseline, true);
    drawSeries(ctx, latencySamples, (sample) => sample.optimized, geo, yMax, COLOR.chartOptimized);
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
      for (const value of [sample.value, sample.mask]) {
        if (isFiniteNumber(value)) {
          hasValue = true;
          maxValue = Math.max(maxValue, value);
        }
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
    drawSeries(ctx, areaSamples, sample => sample.value, geo, yMax, COLOR.chartOptimized);
    drawSeries(ctx, areaSamples, sample => sample.mask, geo, yMax, COLOR.chartMask, true);
  }

  function appendSample(samples, sample, tableBody, cells) {
    samples.push(sample);
    const row = tableBody.insertRow();
    for (const value of cells) row.insertCell().textContent = value;
    if (samples.length > WINDOW_LIMIT) {
      samples.shift();
      tableBody.deleteRow(0);
    }
  }

  function bindChart(canvas, getSamples, describe) {
    const wrap = canvas.parentElement;
    const tooltip = wrap.querySelector(".chart-tooltip");
    let slot = null;
    const inspect = (next) => {
      slot = next;
      scheduleChartRender();
    };
    canvas.addEventListener("pointermove", (event) => {
      const rect = canvas.getBoundingClientRect();
      const geo = chartGeometry(rect.width, rect.height);
      const ratio = (event.clientX - rect.left - geo.left) / geo.plotWidth;
      inspect(Math.round(clamp(ratio, 0, 1) * (WINDOW_LIMIT - 1)));
    });
    canvas.addEventListener("pointerleave", () => inspect(null));
    canvas.addEventListener("focus", () => inspect(WINDOW_LIMIT - 1));
    canvas.addEventListener("blur", () => inspect(null));
    canvas.addEventListener("keydown", (event) => {
      if (event.key === "Escape") return inspect(null);
      if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
      event.stopPropagation();
      event.preventDefault();
      const delta = event.key === "ArrowLeft" ? -1 : 1;
      inspect(clamp((slot ?? WINDOW_LIMIT - 1) + delta, WINDOW_LIMIT - getSamples().length, WINDOW_LIMIT - 1));
    });
    return () => {
      const samples = getSamples();
      const sample = slot === null ? null : samples[slot - WINDOW_LIMIT + samples.length];
      tooltip.hidden = !sample;
      if (!sample) return;
      const { width, height } = canvas.getBoundingClientRect();
      const x = xForSlot(slot, chartGeometry(width, height));
      wrap.style.setProperty("--cursor-x", `${x}px`);
      tooltip.style.left = x > width / 2 ? "8px" : "auto";
      tooltip.style.right = x > width / 2 ? "auto" : "8px";
      tooltip.textContent = describe(sample);
    };
  }

  const inspectLatency = bindChart(dom.latencyChart, () => latencySamples, sample =>
    `Update ${sample.update}\nFIFO ${formatMs(sample.baseline)}\nRing ${formatMs(sample.optimized)}`);
  const inspectArea = bindChart(dom.areaChart, () => areaSamples, sample =>
    `Frame ${padFrame(sample.frame)} · ${formatTrackId(sample.id)}\nBBox ${formatPct(sample.value)}\nMask ${formatPct(sample.mask)} · ${padFrame(sample.source)}`);

  const TRACK_LOCK = 1, ARTIFACT = 2, CLIP_TRIGGER = 4, SNAPSHOT = 8, CLIP_SAVED = 16;
  const timelineEvents = [
    [TRACK_LOCK, "Tracking lock", "#38BDF8"], [ARTIFACT, "Artifact suppression", COLOR.warn],
    [CLIP_TRIGGER, "Event clip trigger", COLOR.kalman], [SNAPSHOT, "Manual snapshot", COLOR.baseline],
    [CLIP_SAVED, "Clip saved (legacy)", COLOR.kalman],
  ];
  let timelinePlot = null, timelineCursor = null;

  function markTimeline(sample, events) {
    if (!sample || !events) return;
    sample.events |= events;
    scheduleChartRender();
  }

  function counterEvents(right) {
    // Counters indicate the first received sample showing a change, not an
    // interpolated frame. A legacy save is completion, not the trigger time.
    let events = 0;
    const suppressed = nativeCount(right.artifact_suppressed_frames);
    if (suppressed !== null) {
      if (suppressed > (latest.suppressed ?? 0)) events |= ARTIFACT;
      latest.suppressed = suppressed;
    }
    const saved = nativeCount(right.clips_saved_count);
    if (saved !== null) {
      if (right.clip_triggered == null && saved > (latest.saved ?? saved)) events |= CLIP_SAVED;
      latest.saved = saved;
    }
    return events;
  }

  function frameEvents(right) {
    const previous = sessionTelemetry.at(-1);
    if (nativeCount(right.pts_us) === null || (previous && right.pts_us <= previous.pts)) latest.sampleAxis = true;
    let events = counterEvents(right);
    const confirmed = nativeCount(right.confirmed_tracks);
    const measured = nativeFlag(right.primary_track_measured) && nativeCount(right.primary_track_id) > 0
      ? right.primary_track_id : null;
    if (confirmed !== null) {
      if (confirmed > (latest.confirmed ?? 0)) events |= TRACK_LOCK;
      latest.confirmed = confirmed;
    } else if (measured && measured !== latest.measured) events |= TRACK_LOCK;
    latest.measured = measured;
    if (nativeFlag(right.clip_triggered)) events |= CLIP_TRIGGER;
    return events;
  }

  function inspectTimeline(index) {
    timelineCursor = index;
    const sample = index === null ? null : sessionTelemetry[index];
    const tooltip = dom.timelineTooltip;
    tooltip.hidden = !sample;
    if (!sample) return;
    const x = timelinePlot.x(index);
    dom.sessionTimeline.parentElement.style.setProperty("--cursor-x", `${x}px`);
    tooltip.style.left = x > timelinePlot.width / 2 ? "8px" : "auto";
    tooltip.style.right = x > timelinePlot.width / 2 ? "auto" : "8px";
    const labels = timelineEvents.filter(([flag]) => sample.events & flag).map(([, label]) => label);
    const time = nativeCount(sample.pts) === null ? "--" : (sample.pts / 1e6).toFixed(3);
    tooltip.textContent = `Frame ${padFrame(sample.frame)} · PTS ${time} s\nEQI ${formatFixed(sample.av12.eqi_score, 1)} / 100\n${labels.join(" · ") || "No events"}`;
  }

  function bindTimeline() {
    const canvas = dom.sessionTimeline;
    const hover = event => {
      if (!timelinePlot) return;
      const { x, last } = timelinePlot;
      const rect = canvas.getBoundingClientRect();
      const target = event.clientX - rect.left;
      let lo = 0, hi = last;
      while (lo < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (x(mid) < target) lo = mid + 1; else hi = mid;
      }
      let nearest = lo && target - x(lo - 1) < x(lo) - target ? lo - 1 : lo;
      // Even in a dense session the marker lanes can be inspected independently.
      const lane = Math.floor((event.clientY - rect.top - (rect.height - 32)) / 4);
      if (lane >= 0 && lane < 4) {
        const mask = lane === 2 ? CLIP_TRIGGER | CLIP_SAVED : timelineEvents[lane][0];
        let distance = 4;
        for (let i = lo - 1; i >= 0 && target - x(i) <= distance; --i) {
          if (sessionTelemetry[i].events & mask) { nearest = i; distance = target - x(i); break; }
        }
        for (let i = lo; i <= last && Math.abs(x(i) - target) < distance; ++i) {
          if (sessionTelemetry[i].events & mask) { nearest = i; break; }
        }
      }
      inspectTimeline(nearest);
    };
    canvas.addEventListener("pointermove", hover);
    canvas.addEventListener("pointerdown", hover);
    canvas.addEventListener("pointerleave", () => inspectTimeline(null));
    canvas.addEventListener("focus", () => {
      if (timelineCursor === null && timelinePlot) inspectTimeline(timelinePlot.last);
    });
    canvas.addEventListener("blur", () => inspectTimeline(null));
    canvas.addEventListener("keydown", event => {
      if (event.key === "Escape") return inspectTimeline(null);
      if (!timelinePlot || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
      event.stopPropagation();
      event.preventDefault();
      const delta = event.key === "ArrowLeft" ? -1 : 1;
      inspectTimeline(clamp((timelineCursor ?? timelinePlot.last) + delta, 0, timelinePlot.last));
    });
  }

  function drawTimeline() {
    const chart = prepareChart(dom.sessionTimeline);
    if (!chart) return;
    const { ctx, width, height } = chart;
    const last = sessionTelemetry.length - 1;
    if (last < 0) return drawNoData(ctx, chartGeometry(width, height), "Awaiting session frames");
    const left = 28, span = width - left - 8, bottom = height - 36;
    const firstPts = sessionTelemetry[0].pts;
    const duration = sessionTelemetry[last].pts - firstPts;
    const timed = !latest.sampleAxis;
    const x = i => left + span * (last === 0 ? 0 : timed ? (sessionTelemetry[i].pts - firstPts) / duration : i / last);
    timelinePlot = { x, last, width };
    ctx.font = '10px "Cascadia Mono", Consolas, monospace';
    ctx.fillStyle = COLOR.tick;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const score of [0, 50, 100]) {
      const y = bottom - (bottom - 7) * score / 100;
      ctx.fillText(String(score), left - 6, y);
      ctx.fillStyle = COLOR.grid;
      ctx.fillRect(left, y, span, 1);
      ctx.fillStyle = COLOR.tick;
    }
    const ticks = Math.max(1, Math.min(last, Math.floor(span / 140)));
    for (let tick = 0; tick <= ticks; ++tick) {
      const i = Math.round(last * tick / ticks);
      ctx.textAlign = tick === 0 ? "left" : tick === ticks ? "right" : "center";
      const label = timed ? `${((firstPts + duration * tick / ticks) / 1e6).toFixed(2)} s` : `F ${padFrame(sessionTelemetry[i].frame)}`;
      ctx.fillText(label, timed ? left + span * tick / ticks : x(i), height - 8);
      if (!last) break;
    }
    ctx.beginPath();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = COLOR.optimizedBright;
    let connected = false;
    for (let i = 0; i <= last; ++i) {
      const sample = sessionTelemetry[i], px = x(i), score = sample.av12.eqi_score;
      if (sample.events) {
        for (const [flag, , color] of timelineEvents) {
          if (!(sample.events & flag)) continue;
          ctx.fillStyle = color;
          const lane = flag === CLIP_SAVED ? 2 : Math.log2(flag);
          ctx.fillRect(px - 2, height - 32 + lane * 4, 5, 3);
        }
      }
      if (score === null) { connected = false; continue; }
      const y = bottom - (bottom - 7) * score / 100;
      if (connected) ctx.lineTo(px, y);
      else {
        ctx.moveTo(px, y);
        ctx.fillStyle = COLOR.optimizedBright;
        ctx.fillRect(px - 1, y - 1, 3, 3);
        connected = true;
      }
    }
    ctx.stroke();
    if (timelineCursor !== null) inspectTimeline(timelineCursor);
  }

  // Both live and exported charts consume this numeric-only allowlist.
  function numericTrendSamples(samples) {
    const number = value => isFiniteNumber(value) ? value : null;
    return samples.map(sample => ({
      update: number(sample.update), frame: number(sample.frame), track: number(sample.track),
      baseline: number(sample.baseline), latency: number(sample.latency),
      area: number(sample.area), maskArea: number(sample.maskArea),
      physicalDiameter: number(sample.physicalDiameter), pts: number(sample.pts),
      rapid: sample.rapid === 1 ? 1 : 0, degraded: sample.degraded === 1 ? 1 : 0,
    })).filter(sample => sample.update !== null || sample.frame !== null);
  }

  function continuousIntervals(samples) {
    const intervals = [];
    for (const [key, label, color, position] of [
      ["rapid", "RAPID", "rgba(245,158,11,.13)", "insideTopLeft"],
      ["degraded", "DEGRADED", "rgba(244,63,94,.12)", "insideBottomLeft"],
    ]) {
      let start = null;
      for (let index = 0; index <= samples.length; index += 1) {
        const sample = samples[index];
        if (sample?.[key] === 1 && start === null) start = sample.update ?? sample.frame;
        if (start !== null && sample?.[key] !== 1) {
          const previous = samples[index - 1];
          const end = sample ? sample.update ?? sample.frame : (previous.update ?? previous.frame) + 1;
          intervals.push([
            { name: label, xAxis: start, itemStyle: { color }, label: { position } },
            { xAxis: end },
          ]);
          start = null;
        }
      }
    }
    return intervals;
  }

  function createTrendOption(samples, metric, comparison) {
    const colors = { text: "#94A5BB", grid: "rgba(148,163,184,.10)", teal: "#2DD4BF", purple: "#A78BFA", red: "#FB7185" };
    const diameter = metric === "diameter";
    const x = sample => sample.update ?? sample.frame;
    const line = (id, name, key, yAxisIndex, color, dashed = false) => {
      const data = [];
      const lesion = ["area", "maskArea", "physicalDiameter"].includes(key);
      samples.forEach((sample, index) => {
        // Never join measurements belonging to different session tracks.
        if (lesion && index > 0 && sample.track !== samples[index - 1].track) data.push([x(sample), null]);
        data.push([x(sample), sample[key]]);
      });
      return {
        id, name, type: "line", yAxisIndex, showSymbol: false, connectNulls: false,
        animation: false, lineStyle: { width: 1.5, color, type: dashed ? "dashed" : "solid" },
        itemStyle: { color }, data, emphasis: { disabled: true },
      };
    };
    const series = comparison ? [
      line("fifo", "FIFO E2E (ms)", "baseline", 0, colors.red, true),
      line("ring", "Ring E2E (ms)", "latency", 0, colors.teal),
      line("area", "BBox area (%)", "area", 1, colors.purple, true),
    ] : [
      ...(diameter ? [line("diameter", "Estimated diameter (mm)", "physicalDiameter", 0, colors.teal)] : [
        line("bbox", "BBox area (%)", "area", 0, colors.teal),
        line("mask", "Mask area (%)", "maskArea", 0, colors.purple, true),
      ]),
      line("e2e", "Ring E2E (ms)", "latency", 1, colors.red),
    ];
    series[0].markArea = {
      silent: true, animation: false, label: { color: colors.text, fontSize: 9 },
      data: continuousIntervals(samples),
    };
    return {
      animation: false, backgroundColor: "transparent", textStyle: { color: colors.text, fontFamily: "Consolas, monospace", fontSize: 10 },
      aria: { enabled: true },
      grid: { top: 28, bottom: 48, left: 48, right: 48 },
      tooltip: { trigger: "axis", confine: true, backgroundColor: "#111620", borderColor: "#344258", textStyle: { color: "#E7EDF4", fontSize: 11 }, axisPointer: { type: "line", animation: false } },
      xAxis: {
        type: "value", name: "Update · latest result", nameLocation: "middle", nameGap: 20, minInterval: 1,
        min: samples.length ? x(samples[0]) : 0,
        max: samples.length ? Math.max(x(samples[0]) + 1, x(samples.at(-1))) : 1,
        axisLabel: { color: colors.text, hideOverlap: true }, axisLine: { lineStyle: { color: "#344258" } }, splitLine: { show: false },
      },
      yAxis: [
        { type: "value", name: comparison ? "E2E ms" : diameter ? "Est. mm" : "Area %", min: 0, splitNumber: 3, axisLabel: { color: colors.text }, splitLine: { lineStyle: { color: colors.grid } } },
        { type: "value", name: comparison ? "Area %" : "E2E ms", min: 0, splitNumber: 3, axisLabel: { color: colors.text }, splitLine: { show: false } },
      ],
      dataZoom: [
        { id: "inside", type: "inside", xAxisIndex: 0, filterMode: "none", throttle: 200 },
        { id: "slider", type: "slider", xAxisIndex: 0, filterMode: "none", height: 13, bottom: 3, showDetail: false, borderColor: "#344258", fillerColor: "rgba(45,212,191,.13)", dataBackground: { lineStyle: { color: colors.teal }, areaStyle: { color: "#1B3740" } }, throttle: 200 },
      ],
      series,
    };
  }

  function createRadarOption(coverage, mask) {
    const values = coverage ? [coverage[0], coverage[2], coverage[1], coverage[3]] : [0, 0, 0, 0];
    const color = mask ? "#FBBF24" : "#2DD4BF";
    return {
      animation: false, backgroundColor: "transparent", aria: { enabled: true },
      tooltip: { trigger: "item", confine: true, backgroundColor: "#111620", borderColor: "#344258", textStyle: { color: "#E7EDF4", fontSize: 10 } },
      radar: {
        center: ["50%", "50%"], radius: "58%", shape: "circle", splitNumber: 3, startAngle: 90,
        indicator: ["Superior", "Left", "Inferior", "Right"].map(name => ({ name, max: 100 })),
        axisName: { color: "#94A5BB", fontSize: 8 }, axisNameGap: 5,
        axisLine: { lineStyle: { color: "rgba(148,163,184,.25)" } },
        splitLine: { lineStyle: { color: "rgba(148,163,184,.25)" } }, splitArea: { show: false },
      },
      series: [{ type: "radar", symbolSize: 3, lineStyle: { width: 1.5, color }, itemStyle: { color }, areaStyle: { color, opacity: .15 },
        data: [{ name: coverage ? "Image-motion coverage (%)" : "No coverage data", value: values }] }],
    };
  }

  function initClinicalCharts() {
    const hosts = [dom.latencyChartEcharts, dom.areaChartEcharts, dom.mucosalRadarEcharts];
    const fallbacks = [dom.latencyChart, dom.areaChart, dom.mucosalRadar];
    const instances = [];
    if (window.echarts) {
      try {
        hosts.forEach((host, index) => {
          host.hidden = false;
          fallbacks[index].hidden = true;
          instances.push(window.echarts.init(host, null, { renderer: "canvas", devicePixelRatio: Math.min(window.devicePixelRatio || 1, 2) }));
        });
        clinicalCharts = instances;
        instances[0].group = instances[1].group = "av1-live-trends";
        window.echarts.connect("av1-live-trends");
      } catch (error) {
        instances.forEach(chart => chart.dispose());
        clinicalCharts = null;
        hosts.forEach((host, index) => { host.hidden = true; fallbacks[index].hidden = false; });
      }
    }
    document.body.classList.toggle("echarts-active", Boolean(clinicalCharts));
    dom.chartRendererState.textContent = clinicalCharts ? "ECharts · 5 Hz" : "Canvas · 5 Hz";
    dom.trendMetric.disabled = !clinicalCharts;
    dom.trendMetric.title = clinicalCharts ? "Physical diameter requires a calibrated forceps reference." : "Canvas fallback shows normalized area.";
  }

  function scheduleChartRender() {
    if (chartFrameRequested) return;
    chartFrameRequested = true;
    const delay = Math.max(0, Math.ceil(CHART_INTERVAL_MS - (performance.now() - lastChartRefresh)));
    window.setTimeout(() => window.requestAnimationFrame(() => {
      chartFrameRequested = false;
      lastChartRefresh = performance.now();
      if (clinicalCharts) {
        if (chartsNeedResize) {
          clinicalCharts.forEach(chart => {
            const host = chart.getDom();
            if (host.clientWidth > 0 && host.clientHeight > 0) chart.resize({ silent: true });
          });
          chartsNeedResize = false;
        }
        const samples = numericTrendSamples(latencySamples);
        clinicalCharts[0].setOption(createTrendOption(samples, "area", true), { replaceMerge: ["series"], silent: true });
        clinicalCharts[1].setOption(createTrendOption(samples, dom.trendMetric.value, false), { replaceMerge: ["series"], silent: true });
        clinicalCharts[2].setOption(createRadarOption(radarCoverage(latest.right), Number(latest.right?.blind_spot_mask) & 15), { silent: true });
      } else {
        drawLatencyChart();
        drawAreaChart();
        inspectLatency();
        inspectArea();
      }
      drawTimeline();
      observedPerformance.chartRefreshes += 1;
    }), delay);
  }

  async function loadEchartsSource() {
    if (!window.echarts) return "";
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 8000);
    try {
      const response = await fetch("/vendor/echarts.min.js", { signal: controller.signal, cache: "force-cache" });
      return response.ok ? await response.text() : "";
    } catch (error) {
      return "";
    } finally {
      window.clearTimeout(timeout);
    }
  }

  function handleHello(message) {
    rightOnly = message.right_only === true;
    document.body.classList.toggle("right-only", rightOnly);
    if (rightOnly) dom.engineSelect.value = "cpp";
    clearTelemetry();
    setModalityMode("auto");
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
    if (!globalThis.VideoDecoder || !globalThis.EncodedVideoChunk) av2Stream.useMjpeg("WebCodecs VideoDecoder is unavailable");
  }

  function handleAck(message) {
    commandPending = false;
    if (commandTimer) {
      window.clearTimeout(commandTimer);
      commandTimer = null;
    }
    if (typeof message.audio_muted === "boolean") setAudioMuted(message.audio_muted);
    const action = message.action;
    const state = STATE_LABELS[message.state] ? message.state : null;
    if (action === "reset") {
      clearTelemetry();
      setModalityMode("auto");
      applyState("idle");
      setNotice("Session reset. Ready for a new comparison.", "info");
    } else if (action === "start") {
      applyState("starting");
      setNotice(`Starting ${dom.videoSelect.value} · opening ${dom.engineSelect.options[dom.engineSelect.selectedIndex].text}.`, "info");
      addEvent(`Start requested: ${dom.engineSelect.value === "cpp" ? "C++20 WebSocket" : "Python Ring"}.`);
    } else if (action === "modality") {
      const mode = typeof message.optical_modality === "string"
        ? message.optical_modality.toLowerCase() : opticalModalityMode;
      setModalityMode(mode);
      setNotice(`Optical modality set to ${mode.toUpperCase()}.`, "info");
      addEvent(`Optical modality routing changed to ${mode.toUpperCase()}.`);
    } else if (action === "audio_mute") {
      setNotice(`Native cues ${audioMuted ? "muted" : "enabled"}; browser cues ${cuePlayer.muted ? "silent (click Audio Cue to enable)" : "gesture-enabled"}. Cue-only audio; not for clinical assessment.`, "info");
      updateButtons();
    } else if (action === "stream_codec") {
      if (message.stream_codec === "h264" && av2Stream.fallback) av2Stream.reset(true);
      dom.streamCodecSelect.value = message.stream_codec;
      setNotice(`Requested ${message.stream_codec === "h264" ? "H.264 RTAV" : "MJPEG RTFR"}; waiting for actual packets.`, "info");
    } else if (action === "config" && message.model_precision) {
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
      setNotice("Advanced one frame.", "info");
    } else {
      updateButtons();
    }
  }

  function handleStatus(message) {
    const previous = appState;
    if (typeof message.audio_muted === "boolean") setAudioMuted(message.audio_muted);
    rightDone = Boolean(message.right_done);
    if (typeof message.optical_modality_mode === "string") {
      setModalityMode(message.optical_modality_mode.toLowerCase());
    }
    if (Array.isArray(message.available_models)) {
      for (const option of dom.precisionSelect.options) {
        option.disabled = !message.available_models.includes(option.value);
      }
    }
    const changed = modelPrecision !== message.model_precision;
    modelPrecision = message.model_precision;
    if (modelPrecision) dom.precisionSelect.value = modelPrecision;
    if (message.active_ep && (changed || actualEngine !== message.active_engine)) {
      showBackend(message.active_ep, null, message.active_engine === "cpp" ? "BIN" : "JSON", message.ep_device_label);
    }
    if (message.video) {
      latest.video = message.video;
    }
    if (isFiniteNumber(message.total_frames) && message.total_frames > 0) {
      latest.totalFrames = message.total_frames;
    }
    if (!rightOnly && isFiniteNumber(message.captured_frames)) {
      latest.capturedFrames = message.captured_frames;
    }
    updateSessionReadout();
    if (message.state === "error") {
      addEvent(message.error || "Pipeline error", "error");
      applyState("error", message.error || "Pipeline error");
      return;
    }
    if (message.active_engine) {
      actualEngine = message.active_engine;
      const requested = message.requested_engine === "cpp" ? "C++20" : "Python Ring";
      const active = actualEngine === "cpp" ? "C++20 WebSocket" : "Python Ring";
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
      const active = actualEngine === "cpp" ? "C++20 WebSocket" : "Python Ring";
      setNotice(`Streaming ${active}.`, "info");
      addEvent(`Session running with ${active}.`);
    } else if (message.state === "finished" && previous !== "finished") {
      setNotice("Playback complete. Reset or Start to run again.", "good");
      addEvent("Session finished.", "good");
    }
  }

  function handlePacket(buffer) {
    const packet = parseStreamEnvelope(buffer);
    if (packet.protocol === "RTAV") {
      cuePlayer.accept(packet);
      av2Stream.accept({ protocol: packet.protocol, header: packet.header,
        payload: packet.video, packetBytes: packet.packetBytes });
      return;
    }
    cuePlayer.reset("video-only");
    av2Stream.close();
    Object.assign(av2Stream.stats, { protocol: "RTFR", codec: "mjpeg", activePath: "MJPEG Fallback", keyframe: false,
      bitrateKbps: packet.header.telemetry.stream_bitrate_kbps ?? null });
    av2Stream.publish();
    const { telemetry, ...frame } = packet.header;
    const right = { ...telemetry, ...frame, packet_bytes: buffer.byteLength, protocol: "RTFR" };
    const blob = new Blob([packet.video], { type: "image/jpeg" });
    if (rightOnly) latest.capturedFrames = right.frame_index + 1;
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
      // Some transports carry P20 only in /api/health. Keep that snapshot until the next poll.
      if (!right.latency_ms && right.active_case_id == null && latest.nativeTiming) Object.assign(right, latest.nativeTiming);
      if (right.detect_interval == null && right.infer_skipped_frames == null && latest.nativeAcceleration) {
        Object.assign(right, latest.nativeAcceleration);
      }
      if (latest.nativeScheduling) {
        if (hasAv15Telemetry(right)) latest.nativeScheduling = null;
        else Object.assign(right, latest.nativeScheduling);
      }
      if (latest.nativeResilience) {
        if (hasAv16Telemetry(right)) latest.nativeResilience = null;
        else Object.assign(right, latest.nativeResilience);
      }
      if (latest.nativeFrontend) {
        if (hasAv17Telemetry(right)) latest.nativeFrontend = null;
        else Object.assign(right, latest.nativeFrontend);
      }
      if (latest.nativeVisuals) {
        if (hasAv18Telemetry(right)) latest.nativeVisuals = null;
        else Object.assign(right, latest.nativeVisuals);
      }
      if (latest.nativeHud) {
        if (hasHudTelemetry(right)) latest.nativeHud = null;
        else Object.assign(right, latest.nativeHud);
      }
      if (latest.right && right.active_case_id !== latest.right.active_case_id) lesionGroups.clear();
      if (right.frame_index !== latestRightFrame) {
        recordScanEvents(right, latest.right);
        updateScanEventsForRadar(right, latest.right);
      }
      latest.right = right;
    }
    if (message.video) {
      latest.video = message.video;
    }
    if (typeof message.optical_modality_mode === "string") {
      setModalityMode(message.optical_modality_mode.toLowerCase());
    }
    if (isFiniteNumber(message.total_frames)) {
      latest.totalFrames = message.total_frames;
    }
    if (!rightOnly && isFiniteNumber(message.captured_frames)) {
      latest.capturedFrames = message.captured_frames;
    }
    if (message.state && STATE_LABELS[message.state] && message.state !== appState) {
      applyState(message.state);
    }
    updateSessionReadout();
    updatePipelineStatus();

    const newLeft = left && left.frame_index !== latestLeftFrame;
    const newRight = right && right.frame_index !== latestRightFrame;
    if (newLeft) {
      observedPerformance.leftVideoFrames += 1;
      latestLeftFrame = left.frame_index;
      if (appState === "running") fpsWindow.left.push(activeTime());
      if (leftView) {
        leftView.update(left.jpeg_base64);
      }
    }
    const events = newRight ? frameEvents(right) : 0;
    if (newRight) {
      recordSweep(right);
      opticalCockpit?.accept(right, events);
      observedPerformance.videoFrames += 1;
      latestRightFrame = right.frame_index;
      captureTrails(right);
      if (appState === "running") fpsWindow.right.push(activeTime());
      if (blob && right.protocol === "RTAV") {
        rightView.updateVideoFrame(blob, right);
      } else if (blob) {
        rightView.updatePacket(blob, right);
      } else {
        rightView.update(right.jpeg_base64, right);
      }
    }

    updateHud(latest.left, latest.right);
    updateAudioReadout(latest.right);

    if (newLeft || newRight) {
      const current = latest.right;
      const sample = {
        update: ++latencyUpdate,
        baseline: latest.left?.e2e_latency_ms,
        optimized: current?.e2e_latency_ms,
        frame: current?.frame_index,
        track: current?.primary_track_id,
        latency: current?.e2e_latency_ms,
        area: current?.norm_area_pct,
        maskArea: current?.mask_area_pct,
        physicalDiameter: physicalReadout(current).calibrated && current.physical_diameter_mm > 0
          ? current.physical_diameter_mm : null,
        pts: current?.pts_us,
        rapid: current?.withdrawal_status === 2 ? 1 : 0,
        degraded: current?.governor_level === 2 || current?.is_degraded === true || current?.is_degraded === 1 ? 1 : 0,
      };
      appendSample(latencySamples, sample, dom.latencyTableBody, [
        sample.update, formatMs(sample.baseline), formatMs(sample.optimized),
      ]);
    }

    if (newRight) {
      const sample = {
        frame: right.frame_index,
        value: right.norm_area_pct,
        mask: right.mask_area_pct,
        source: right.mask_frame_index,
        id: right.primary_track_id,
      };
      appendSample(areaSamples, sample, dom.areaTableBody, [
        padFrame(sample.frame), formatTrackId(sample.id), formatPct(sample.value),
        formatPct(sample.mask), padFrame(sample.source),
      ]);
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

      dom.exportBtn.disabled = exportInProgress;
      dom.dicomSrBtn.disabled = false;
      dom.dicomExportBtn.disabled = dicomExportInProgress || !socketConnected;
      const measurement = lesionMeasurement(right);
      if (measurement) {
        // Keep one paired observation per track; prefer a calibrated one over later unscaled masks.
        const previous = lesionGroups.get(measurement.track);
        if (!previous?.area || measurement.area) lesionGroups.set(measurement.track, measurement);
      }
      const number = value => isFiniteNumber(value) ? value : null;
      sessionTelemetry.push({
        update: latencyUpdate,
        events,
        frame: number(right.frame_index),
        track: number(right.primary_track_id),
        baseline: number(latest.left?.e2e_latency_ms),
        latency: number(right.e2e_latency_ms),
        area: number(right.norm_area_pct),
        maskFrame: number(right.mask_frame_index),
        maskArea: number(right.mask_area_pct),
        diameter: number(right.mask_eq_diameter_pct),
        physicalDiameter: physicalReadout(right).calibrated && right.physical_diameter_mm > 0 ? number(right.physical_diameter_mm) : null,
        pts: number(right.pts_us),
        rapid: right.withdrawal_status === 2 ? 1 : 0,
        degraded: right.governor_level === 2 || right.is_degraded === true || right.is_degraded === 1 ? 1 : 0,
        circularity: number(right.circularity),
        excess: number(right.bbox_overestimation_pct),
        opticalModality: number(right.optical_modality),
        niceType: number(right.nice_type),
        niceConfidence: number(right.nice_confidence),
        jpegEncode: number(right.jpeg_encode_ms),
        coverage: radarCoverage(right),
        blindSpotMask: Number(right.blind_spot_mask) || 0,
        level: number(right.governor_level),
        runs: number(right.stage2_runs),
        physical: physicalReadout(right),
        device: safeDeviceLabel(right) || "--",
        av5: av5Snapshot(right),
        av6: av6Snapshot(right),
        av7: av7Snapshot(right),
        av8: av8Snapshot(right),
        av9: av9Snapshot(right),
        av10: av10Snapshot(right),
        av11: av11Snapshot(right),
        av12: av12Snapshot(right),
        audio: { offset_ms: ["synthetic", "wasapi"].includes(right.audio_backend_label) &&
          Number.isInteger(right.av_sync_state) && right.av_sync_state > 0 && right.av_sync_state <= 3
          ? number(right.av_sync_offset_ms) : null },
        sweep: sweepReadout(right),
        stages: {
          decode: number(right.decode_ms),
          quality: number(right.quality_ms),
          preprocess: number(right.preprocess_ms),
          infer: number(right.infer_ms),
          postprocess: number(right.postprocess_ms),
          tracker: number(right.tracker_ms),
          pack: number(right.pack_ms),
          demux: number(right.demux_ms),
          mediaDecode: number(right.media_decode_ms),
          sws: number(right.sws_ms),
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
    if (message.action === "modality") dom.modalitySelect.value = opticalModalityMode;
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
      optical_modality: dom.modalitySelect.value,
      stream_codec: av2Stream.fallback ? "mjpeg" : dom.streamCodecSelect.value,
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
      cuePlayer.setPaused(true);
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
    cuePlayer.reset("reset");
    if (sendControl({ type: "reset" })) {
      clearTelemetry();
      setNotice("Reset requested.", "info");
    }
  }

  async function exportPerfettoTrace(event) {
    const chrome = event?.currentTarget === dom.chromeTraceBtn;
    if (!socketConnected && !chrome) return;
    try {
      const response = await fetch(chrome ? `${API_ORIGIN}/api/trace/chrome` : `${API_ORIGIN}/api/trace/perfetto`, { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = chrome ? "trace_event.json" : "endoscope_perfetto_trace.json";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 60000);
      addEvent("Perfetto trace exported.", "good");
    } catch (error) {
      addEvent(`Perfetto trace export failed: ${error.message}`, "error");
      setNotice(`Unable to export Perfetto trace: ${error.message}`, "error");
    }
  }

  function pairedMask(overlay) {
    return (overlay.primary_track_measured === true || overlay.primary_track_measured === 1) &&
      overlay.mask_track_id === overlay.primary_track_id &&
      Number.isSafeInteger(overlay.mask_track_id) && overlay.mask_track_id > 0 &&
      Number.isSafeInteger(overlay.mask_frame_index) && overlay.mask_frame_index >= 0 &&
      Number.isSafeInteger(overlay.frame_index) && overlay.frame_index >= overlay.mask_frame_index;
  }

  function validContour(points) {
    return Array.isArray(points) && points.length >= 3 && points.length <= 24 &&
      points.every(p => Array.isArray(p) && p.length === 2 &&
        p.every(v => isFiniteNumber(v) && v >= 0 && v <= 1));
  }

  // Only retain numeric, track-paired measurements, never packet strings or image payloads.
  function lesionMeasurement(r) {
    if (!pairedMask(r)) return null;
    const positive = v => isFiniteNumber(v) && v > 0 ? v : null;
    // Native RTFR uses integer flags; legacy JSON uses booleans.
    const calibrated = (r.scale_calibrated === true || r.scale_calibrated === 1) &&
      positive(r.scale_mm_per_px) && positive(r.forceps_span_mm);
    return {
      track: r.mask_track_id, frame: r.frame_index, source: r.mask_frame_index,
      width: Number.isSafeInteger(r.frame_width) ? positive(r.frame_width) : null,
      height: Number.isSafeInteger(r.frame_height) ? positive(r.frame_height) : null,
      points: validContour(r.contour) ? r.contour.map(([x, y]) => [x, y]) : null,
      scale: calibrated ? r.scale_mm_per_px : null,
      forceps: calibrated ? r.forceps_span_mm : null,
      diameter: calibrated ? positive(r.physical_diameter_mm) : null,
      area: calibrated ? positive(r.physical_area_mm2) : null,
    };
  }

  function safeDeviceLabel(r) {
    const label = r?.ep_device_label;
    return typeof label === "string" &&
      /^(CPU(?::AVX2|:generic)?|DML:GPU\d{1,3}|OpenVINO:(CPU|GPU))$/.test(label) ? label : null;
  }

  function sweepProjection(points) {
    if (!points.length) return null;
    const xs = points.map(p => p.x), ys = points.map(p => p.y);
    const left = Math.min(...xs), top = Math.min(...ys);
    const w = Math.max(...xs) - left, h = Math.max(...ys) - top;
    const scale = Math.min(440 / Math.max(w, 1), 140 / Math.max(h, 1));
    const xy = p => `${(240 + (p.x - left - w / 2) * scale).toFixed(2)},${(90 + (p.y - top - h / 2) * scale).toFixed(2)}`;
    const end = points.at(-1);
    const ticks = points.filter((_, i) => i % Math.ceil(points.length / 20) === 0).map(p =>
      `<circle transform="translate(${xy(p)})" r="2.5" fill="${p.mask ? "#ffbf60" : "#64e5d2"}"><title>${p.z.toFixed(2)} mm · mask ${p.mask}</title></circle>`);
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 180" role="img" aria-label="Sweep XY projection with estimated depth samples">
      <rect width="480" height="180" rx="8" fill="#06131b"/><path d="M240 0V180M0 90H480" stroke="#284050"/>
      <polyline points="${points.map(xy).join(" ")}" stroke="#56bdd1" stroke-width="1.6" fill="none"/>${ticks.join("")}
      <circle transform="translate(${xy(points[0])})" r="6" fill="none" stroke="#fff"/>
      <circle transform="translate(${xy(end)})" r="4" fill="#ff668b"><title>${end.z.toFixed(2)} mm</title></circle></svg>`;
  }

  function sweepReport(frame) {
    const s = sweepSnapshot(frame);
    if (s.uncovered_quadrant_mask === null || s.sweep_depth_mm === null || s.sweep_arc_length_px === null) return "";
    return `<section id="sweepReport" class="report-card"><h2>3D Lumen · Sweep XY projection</h2>
      <p>Estimated depth: ${s.sweep_depth_mm.toFixed(2)} mm · Arc length: ${s.sweep_arc_length_px.toFixed(2)} px · Uncovered mask: ${s.uncovered_quadrant_mask} (${blindSpotNames(s.uncovered_quadrant_mask).join(" / ") || "none"})</p>
      ${sweepProjection(sweepPath) ?? ""}
      <p>White: start · Pink: latest · Amber: uncovered quadrants remain. Hover samples for depth. Received motion and image gradients are geometric proxies, not physical 3D reconstruction.</p></section>`;
  }

  function buildDicomSr(r, measurements, projection = null) {
    // TID 1500 semantic hierarchy, not a DICOM data-set encoding. Local concepts
    // carry explicit units. Missing values stay null (not zero measurements).
    const group = (name, children, code) => ({
      ValueType: "CONTAINER", ConceptName: name, Code: code, ContentSequence: children,
    });
    const num = (name, value, unit) => ({
      ValueType: "NUM", ConceptName: name, NumericValue: Number.isFinite(value) ? value : null, Unit: unit,
    });
    const count = n => Number.isSafeInteger(n) && n >= 0 ? n : null;
    const frames = count(r.frame_index) === null ? null : count(r.frame_index + 1);
    const caution = count(r.caution_frames), rapid = count(r.rapid_frames);
    const score = frames && caution !== null && rapid !== null && caution + rapid <= frames
      ? 100 * (frames - caution - rapid) / frames : null;
    const device = safeDeviceLabel(r);
    const coverage = radarCoverage(r);
    const media = av6Snapshot(r);
    const diagnostics = av7Snapshot(r);
    const reliability = av9Snapshot(r);
    const quality = av12Snapshot(r);
    const timing = av13Snapshot(r);
    const acceleration = av14Snapshot(r);
    const scheduling = av15Snapshot(r);
    const resilience = av16Snapshot(r);
    const frontend = av17Snapshot(r);
    const visuals = av18Snapshot(r);
    const spatial = sweepSnapshot(r);
    const safety = safetySnapshot(r);
    const lesions = measurements.map(m => group("Measurement Group", [
      num("Session track", m.track, "1"), num("Display frame", m.frame, "1"),
      num("Mask source frame", m.source, "1"), num("Calibrated scale", m.scale, "mm/px"),
      num("Estimated equivalent diameter", m.diameter, "mm"), num("Estimated area", m.area, "mm2"),
      num("Forceps reference span", m.forceps, "mm"),
      num("Display frame width", m.width, "px"), num("Display frame height", m.height, "px"),
      { ValueType: "SCOORD", ConceptName: "Lesion contour", GraphicType: "POLYLINE",
        CoordinateSystem: "Normalized display frame XY [0,1]", GraphicData: m.points },
    ], "DCM:125007"));
    return {
      TemplateIdentifier: "1500", MappingResource: "DCMR", Modality: "SR",
      Disclaimer: "TID 1500-inspired semantic research JSON only; not a conformant DICOM dataset, DICOM binary SR or clinical assessment.",
      AudioSynchronization: {
        backend: ["off", "synthetic", "wasapi"].includes(r.audio_backend_label) ? r.audio_backend_label : null,
        state: ["off", "synthetic", "wasapi"].includes(r.audio_backend_label) && Number.isInteger(r.av_sync_state)
          ? ["VIDEO_ONLY", "IN_SYNC", "AUDIO_LEAD", "AUDIO_LAG"][r.av_sync_state] ?? "UNAVAILABLE" : "UNAVAILABLE",
        offset_ms: r.av_sync_state > 0 && r.av_sync_state <= 3 &&
          ["synthetic", "wasapi"].includes(r.audio_backend_label) && Number.isFinite(r.av_sync_offset_ms) ? r.av_sync_offset_ms : null,
        sample_rate_hz: Number.isSafeInteger(r.audio_sample_rate) && r.audio_sample_rate > 0 ? r.audio_sample_rate : null,
        muted: typeof r.audio_muted === "boolean" ? r.audio_muted : r.audio_muted === 0 ? false : r.audio_muted === 1 ? true : null,
        voice_activity_active: typeof r.voice_activity_active === "boolean" ? r.voice_activity_active :
          r.voice_activity_active === 0 ? false : r.voice_activity_active === 1 ? true : null,
        rms_dbfs: Number.isFinite(r.audio_rms_dbfs) && r.audio_rms_dbfs >= -120 && r.audio_rms_dbfs <= 0 ? r.audio_rms_dbfs : null,
        recording_format: ["h264_nvenc", "h264_qsv", "h264_amf", "libx264"].includes(r.video_encoder_backend) &&
          ["synthetic", "wasapi"].includes(r.audio_backend_label) && r.audio_sample_rate === 48000 ? "AAC 48 kHz mono MP4" : null,
        acoustic_alerts_played: count(r.acoustic_alerts_played), voice_markers_count: count(r.voice_markers_count),
        corrections: count(r.av_sync_corrections), audio_pts_us: count(r.audio_pts_us),
        cue_response_latency_ms: Number.isFinite(r.cue_response_latency_ms) && r.cue_response_latency_ms >= 0 ? r.cue_response_latency_ms : null,
        bounds: { in_sync_offset_ms: [-20, 20], rms_dbfs: [-120, 0], rms_meter_dbfs: [-96, 0] },
        timing_boundary: "Replay uses source-media PTS; live capture uses inspection steady-clock t0. Synthetic replay does not establish hardware drift.",
        transport: "RTAV carries video, telemetry and cue-only PCM16LE mono. Browser playback requires an explicit gesture; RTFR is video-only. Microphone/source-media audio is not transported.",
      },
      NativeMedia: media,
      NativeDiagnostics: diagnostics,
      NativeEventClips: av8Snapshot(r),
      NativeTransportReliability: reliability,
      NativeLiveReviewEnhancement: av10Snapshot(r),
      NativeSecureTransport: av11Snapshot(r),
      ...timing,
      ...acceleration,
      ...scheduling,
      ...resilience,
      ...frontend,
      ...visuals,
      ...spatial,
      ...safety,
      sweep_projection_svg: spatial.sweep_depth_mm === null ? null : projection,
      ...quality,
      EQI: eqiDecomposition(quality),
      Limitations: [
        "Withdrawal QC and quadrant coverage are image-motion proxies, not physical withdrawal speed or anatomical coverage.",
        "Physical estimates assume fully open forceps jaws in the lesion plane; retained scale and masks may originate from earlier frames.",
        "Corner masking is a heuristic, not guaranteed de-identification; masked-region count is per latest frame, mining counts are per session.",
      ],
      ...group("Imaging Measurement Report", [
        group("Observer Context", [
          { ValueType: "TEXT", ConceptName: "Device", TextValue: device },
          { ValueType: "TEXT", ConceptName: "Active case ID", TextValue: timing.active_case_id },
          num("Total cases", timing.total_cases_count, "1"),
          { ValueType: "TEXT", ConceptName: "GPU transfer mode", TextValue: timing.gpu_transfer_mode },
          num("Frame width", count(r.frame_width) > 0 ? r.frame_width : null, "px"),
          num("Frame height", count(r.frame_height) > 0 ? r.frame_height : null, "px"),
        ]),
        group("Imaging Measurements", [
          group("Withdrawal QC", [num("Score: NORMAL frames / all frames", score, "%"),
            num("CAUTION frames", caution, "1"), num("RAPID frames", rapid, "1"),
            num("Rapid events", count(r.rapid_events), "1")]),
          group("Mucosal coverage", ["Superior", "Inferior", "Left", "Right"].map((name, i) =>
            num(name, coverage?.[i], "%"))),
          group("AI 看门狗与内存", [
            num("熔断状态码", safety.watchdog_state, "1"),
            num("累计熔断", safety.watchdog_trip_count, "1"),
            num("旁路帧数", safety.bypass_frames, "1"),
            num("热路径堆回退", safety.hotpath_alloc_count, "1"),
            num("峰值工作集", safety.peak_working_set_mb, "MB"),
          ]),
          group("Sweep geometry proxy", [
            num("Estimated sweep depth", spatial.sweep_depth_mm, "mm"),
            num("Sweep arc length", spatial.sweep_arc_length_px, "px"),
            num("Uncovered quadrant mask", spatial.uncovered_quadrant_mask, "1"),
          ]),
          group("Privacy at latest snapshot", [
            { ValueType: "TEXT", ConceptName: "Corner masking", TextValue:
              Number.isInteger(r.phi_mode) ? ["auto", "corners", "off"][r.phi_mode] ?? null : null },
            num("Masked regions this frame", count(r.phi_masked_regions), "1"),
            num("Cases saved this session", count(r.hard_cases_mined), "1"),
            num("Cases dropped", count(r.hard_cases_dropped), "1"),
            num("Write errors", count(r.hard_case_errors), "1"),
          ]),
          group("Native media transport and encoding", [
            num("OSD SIMD active", media.osd_simd_active === null ? null : Number(media.osd_simd_active), "1"),
            num("ABR target bitrate", media.abr_target_bitrate_kbps, "kbit/s"),
            num("RTCP receiver-reported loss", media.rtcp_fraction_lost, "1"),
            num("RTCP interarrival jitter", media.rtcp_jitter_ms, "ms"),
            num("RTCP receiver reports", media.rtcp_rr_received, "1"),
            num("Async encode queue depth", media.encode_queue_depth, "1"),
            num("Encode dropped frames", media.encode_dropped_frames, "1"),
            num("Async encode duration", media.async_encode_ms, "ms"),
          ]),
          group("Native RTSP, auxiliary video and logging", [
            num("RTSP server port", diagnostics.rtsp_port, "1"),
            num("RTSP active sessions", diagnostics.rtsp_active_sessions, "1"),
            num("YUV SIMD active", diagnostics.yuv_simd_active === null ? null : Number(diagnostics.yuv_simd_active), "1"),
            num("Auxiliary stream active", diagnostics.aux_stream_active === null ? null : Number(diagnostics.aux_stream_active), "1"),
            num("Log dropped entries", diagnostics.log_dropped_entries, "1"),
            num("Log queue depth", diagnostics.log_queue_depth, "1"),
            num("Log queue high-water", diagnostics.log_queue_high_water, "1"),
          ]),
          group("Native codec and transport reliability", [
            { ValueType: "TEXT", ConceptName: "AVC codec string", TextValue: reliability.avc_codec_string },
            num("RTSP sessions reaped", reliability.rtsp_sessions_reaped, "1"),
            num("RTCP NACK received", reliability.rtcp_nack_received, "1"),
            num("RTP retransmitted packets", reliability.rtp_retransmitted_packets, "1"),
            num("Shared-memory frames published", reliability.shm_frames_published, "1"),
          ]),
          group("Native HLS and output enhancement", [
            num("HLS active segments", av10Snapshot(r).hls_active_segments, "1"),
            num("HLS media sequence", av10Snapshot(r).hls_sequence, "1"),
            num("Vascular enhancement active", av10Snapshot(r).vascular_enhance_active === null ? null : Number(av10Snapshot(r).vascular_enhance_active), "1"),
            num("Native first codec-produced packet", av10Snapshot(r).cold_start_first_frame_ms, "ms"),
          ]),
          group("Detection and tracking acceleration", [
            { ValueType: "TEXT", ConceptName: "Detection interval", TextValue: acceleration.detect_interval?.toString() ?? null },
            num("Frames processed", acceleration.frames_processed, "1"),
            num("Inference skipped frames", acceleration.infer_skipped_frames, "1"),
            num("Track feature reused frames", acceleration.track_feature_reused_frames, "1"),
            num("Feature reuse rate per processed frame", acceleration.track_feature_reuse_rate_pct, "%"),
            num("YUV direct preprocessing active", acceleration.yuv_direct_preprocess_active === null
              ? null : Number(acceleration.yuv_direct_preprocess_active), "1"),
          ]),
          group("Native scheduling", [
            num("Queue Wait P50", scheduling.queue_wait_p50_ms, "ms"),
            num("Queue Wait P95", scheduling.queue_wait_p95_ms, "ms"),
            num("Extrapolation aborted frames", scheduling.extrapolation_aborted_frames, "1"),
            num("ORT spinning enabled", scheduling.ort_spinning_enabled === null
              ? null : Number(scheduling.ort_spinning_enabled), "1"),
          ]),
          group("Image artifacts and RTP recovery", [
            num("Specular glare ratio", resilience.glare_ratio, "1"),
            num("Artifact-suppressed frames", resilience.artifact_suppressed_frames, "1"),
            num("FEC recovered packets", resilience.fec_recovered_packets, "1"),
            num("Current ABR target", resilience.current_target_bitrate_kbps, "kbit/s"),
          ]),
          group("Native frame front end", [
            num("Fused front end active", frontend.fused_frontend_active === null
              ? null : Number(frontend.fused_frontend_active), "1"),
            num("Gray plane reused frames", frontend.gray_plane_reused_frames, "1"),
            num("Blur-suppressed frames", frontend.blur_suppressed_frames, "1"),
          ]),
          group("Optical privacy and HUD", [
            { ValueType: "TEXT", ConceptName: "Privacy Mask", TextValue: PRIVACY_MODES[visuals.privacy_mask_mode] ?? null },
            { ValueType: "TEXT", ConceptName: "HUD Style", TextValue: HUD_STYLES[visuals.hud_style_mode] ?? null },
            num("Masked frame area ratio", visuals.privacy_masked_ratio, "1"),
            num("Trajectory Trail", visuals.hud_trail_active, "1"),
            num("Quadrant Radar", visuals.hud_radar_active, "1"),
            num("Active track trail length", visuals.active_track_trail_len, "1"),
          ]),
          group("Rolling native latency percentiles", LATENCY_STAGES.map(stage =>
            group(stage, LATENCY_PERCENTILES.map(key => num(key.toUpperCase(), timing.latency_ms[stage][key], "ms"))))),
          group("Endoscopic Quality Index (unvalidated research heuristic)", [
            num("EQI", quality.eqi_score, "1"),
            ...EQI_COMPONENTS.map(name => num(`EQI ${name}`, quality[`eqi_${name}_score`], "1")),
            num("EQI effective duration", quality.eqi_effective_seconds, "s"),
          ]), ...lesions,
        ], "DCM:126010"),
      ], "DCM:126000"),
    };
  }

  async function exportDicom() {
    if (dicomExportInProgress || !socketConnected || !latest.right) return;
    const revision = av8HealthRevision, sample = sessionTelemetry.at(-1);
    dicomExportInProgress = true;
    updateButtons();
    try {
      const response = await fetch(`${API_ORIGIN}/api/export/dicom`, { method: "GET", cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      if (response.headers.get("content-type")?.split(";")[0].trim().toLowerCase() !== "application/dicom") {
        throw new Error("Expected application/dicom response");
      }
      const blob = await response.blob();
      if (!blob.size) throw new Error("Empty DICOM response");
      if (revision !== av8HealthRevision) return;
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "endoscope_keyframe_sc.dcm";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 60000);
      syncCases();
      markTimeline(sample, SNAPSHOT);
      addEvent("Research secondary-capture .DCM exported; masking does not guarantee de-identification.", "good");
      setNotice("Research .DCM downloaded. Review for identifying information before sharing; not for clinical assessment.", "info");
    } catch (error) {
      const text = `Unable to export .DCM: ${error.message}`;
      addEvent(text, "error");
      setNotice(text, "error");
    } finally {
      dicomExportInProgress = false;
      updateButtons();
    }
  }

  function exportDicomSr() {
    if (!latest.right) return;
    const report = buildDicomSr(latest.right, [...lesionGroups.values()], sweepProjection(sweepPath));
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "research-dicom-sr.json";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 60000);
  }

  function buildAudioReport(audio, samples) {
    const count = value => Number.isSafeInteger(value) && value >= 0 ? String(value) : "--";
    const fixed = value => Number.isFinite(value) ? value.toFixed(1) : "--";
    let min = null, max = null;
    for (const sample of samples) {
      const offset = sample.audio?.offset_ms;
      if (Number.isFinite(offset)) {
        min = min === null ? offset : Math.min(min, offset);
        max = max === null ? offset : Math.max(max, offset);
      }
    }
    const backend = ["off", "synthetic", "wasapi"].includes(audio.backend) ? audio.backend : "--";
    const state = ["VIDEO_ONLY", "IN_SYNC", "AUDIO_LEAD", "AUDIO_LAG"].includes(audio.state) ? audio.state : "UNAVAILABLE";
    return `<h2>A/V Sync &amp; Audio</h2>
      <p>Backend: ${backend} · State: ${state} · Offset (video minus audio): ${fixed(audio.offset_ms)} ms · Observed offset bounds: ${fixed(min)} to ${fixed(max)} ms (received samples only).</p>
      <p>PCM sample rate: ${count(audio.sample_rate_hz)} Hz mono · Recording: ${audio.recording_format === "AAC 48 kHz mono MP4" ? audio.recording_format : "--"} · Muted: ${audio.muted === true ? "yes" : audio.muted === false ? "no" : "--"} · VAD: ${audio.voice_activity_active === true ? "active" : audio.voice_activity_active === false ? "quiet" : "--"} · RMS: ${fixed(audio.rms_dbfs)} dBFS.</p>
      <p>Acoustic cues played: ${count(audio.acoustic_alerts_played)} · Voice markers: ${count(audio.voice_markers_count)} · Sync corrections: ${count(audio.corrections)} · Cue response: ${fixed(audio.cue_response_latency_ms)} ms · Audio PTS: ${count(audio.audio_pts_us)} us.</p>
      <p>IN_SYNC tolerance: ±20 ms; RMS display bounds: -96 to 0 dBFS. RTAV transports cue-only PCM16LE mono for gesture-enabled browser playback; RTFR remains video-only. Microphone/source-media audio is not transported. Replay uses source-media PTS; live capture uses inspection steady-clock t0. Synthetic replay does not establish hardware drift. VAD marks energy activity, not speech recognition. Research only, not for clinical assessment.</p>`;
  }

  function buildAv5Report(right) {
    const view = av5Readout(right);
    return `<h2>Native Resources / PiP / VAD</h2>
      <p>RTP packets / bytes: ${view.rtpSent} · RTP drops / send errors: ${view.rtpLoss}. Native RTP/UDP output is independent of browser WebSocket video; sender counters do not establish receiver delivery.</p>
      <p>300–3400 Hz RMS / ZCR: ${view.vadBandpass} · Noise windows suppressed: ${view.vadSuppressed}. Band-limited VAD is an energy/noise heuristic, not speech recognition.</p>
      <p>Working set: ${view.workingSet} · Worker: ${view.workerState} · Worker queue: ${view.workerQueue} · Audio capture queue: ${view.captureQueue} · Audio cue queue: ${view.cueQueue} · Audio marker queue: ${view.markerQueue} (current / high-water).</p>
      <p>${view.pipState} · Stream encode: ${view.streamEncode}. PiP is output-only zoom, not a second inference. Missing native measurements remain --; resource snapshots are received frame samples, not continuous process monitoring. Research only, not for clinical assessment.</p>`;
  }

  function buildAv6Report(right) {
    const view = av6Readout(right);
    return `<h2>ABR / RTCP / Async Media</h2>
      <p>ABR target / receiver loss: ${view.streamAbr} · RTCP feedback: ${view.rtcpLink} · Receiver reports: ${view.rtcpReports} · Jitter: ${view.rtcpJitter}.</p>
      <p>OSD composition: ${view.osdSimd} · Async encode queue: ${view.encodeQueue} · Encode frames dropped: ${view.encodeDropped} · Async encode duration: ${view.asyncEncode}.</p>
      <p>RTCP reports are cumulative for this session, not proof of current connectivity. Loss is a receiver-reported fraction; jitter is converted from the RTP clock to milliseconds. With no receiver report, loss and jitter remain --. Native RTP feedback is independent of browser WebSocket delivery. Missing legacy measurements remain --.</p>`;
  }

  function buildAv7Report(right) {
    const view = av7Readout(right);
    return `<h2>RTSP / Auxiliary Video / Log Diagnostics</h2>
      <p>${view.rtspState} · RTSP active sessions: ${view.rtspSessions} · YUV conversion: ${view.yuvSimd}.</p>
      <p>Auxiliary video: ${view.auxStream}. Auxiliary video is output-only PiP, not a second inference.</p>
      <p>Log entries dropped: ${view.logDropped} · Log queue: ${view.logQueue} (current / high-water).</p>
      <p>Native RTSP sessions are independent of browser WebSocket delivery. These are received frame snapshots, not a live connectivity check. Missing legacy measurements remain --; unavailable RTSP status is UNAVAILABLE. Local auxiliary and log paths are omitted for privacy.</p>`;
  }

  function buildAv8Report(right) {
    const view = av8Readout(right);
    const path = view.latestClipPath.replace(/[&<>"']/g, char => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[char]);
    return `<h2>Event Clips / Live Confidence / RTSP Audio</h2>
      <p>RTSP TCP / UDP sessions: ${view.rtspTransportSessions} · AAC RTP packets sent: ${view.rtspAudioPackets}.</p>
      <p>Event clips saved: ${view.clipsSavedCount} · Active confidence threshold: ${view.activeConfidence}.</p>
      <p>Latest saved clip: ${path}.</p>
      <p>Clip requests are asynchronous; the count and path identify completed local files, not queued requests. Paths are included explicitly for local retrieval; inspect them before sharing this report. Transport counters do not establish receiver delivery. Missing legacy measurements remain --.</p>`;
  }

  function buildAv9Report(right) {
    const view = av9Readout(right);
    return `<h2>Native Codec / Transport Reliability / Shared Memory</h2>
      <p>AVC codec string: ${view.avcCodecString} · RTSP sessions reaped: ${view.rtspSessionsReaped}.</p>
      <p>RTCP NACK received: ${view.rtcpNackReceived} · RTP retransmitted packets: ${view.rtpRetransmittedPackets} · Shared-memory frames published: ${view.shmFramesPublished}.</p>
      <p>Cumulative native counters are independent of browser WebSocket delivery. Retransmission and publication do not establish receiver consumption. Missing or unsafe legacy measurements remain --.</p>`;
  }

  function buildAv10Report(right) {
    const view = av10Readout(right);
    const secure = av11Readout(right);
    return `<h2>HLS / Clip Review / Vascular Enhancement</h2>
      <p>HLS active segments / sequence: ${view.hlsSegments} · Vascular enhancement: ${view.vascularEnhanceActive} · Native first output: ${view.coldStartFirstFrame}.</p>
      <p>First output measures native job submission through the first codec-produced packet, not browser decoder startup. Enhancement is an output-only research visualization, not validated IPCL classification. Saved clips require the local service; this offline report makes no network requests.</p>
      <h2>Native Secure Transport / Adaptive HLS</h2>
      <p>srtp_active: ${secure.srtpActive} · srtp_protected_packets: ${secure.srtpProtectedPackets} · srtp_auth_failures: ${secure.srtpAuthFailures} · hls_variant_count: ${secure.hlsVariantCount}.</p>
      <p>Native SRTP counters do not establish receiver consumption. No transport key is included in this report.</p>`;
  }

  function buildAv12Report(right, samples) {
    const data = av12Snapshot(right), view = av12Readout(right);
    const escape = value => String(value ?? "--").replace(/[&<>"']/g, char => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[char]);
    const points = samples.filter(sample => isFiniteNumber(sample.pts) && sample.pts >= 0 &&
      av12Snapshot(sample.av12).eqi_score !== null);
    let curve = "<p>EQI time curve unavailable: no received native EQI and media PTS pairs.</p>";
    if (points.length) {
      let first = Infinity, last = -Infinity;
      for (const point of points) { first = Math.min(first, point.pts); last = Math.max(last, point.pts); }
      const span = last - first;
      // Received points only: never interpolate unavailable snapshots or invent timestamps.
      const segments = [];
      let segment = [];
      for (const sample of samples) {
        const score = av12Snapshot(sample.av12).eqi_score;
        if (!isFiniteNumber(sample.pts) || sample.pts < 0 || score === null) {
          if (segment.length) segments.push(segment.join(" "));
          segment = [];
        } else {
          const x = 36 + (span ? (sample.pts - first) / span * 628 : 0);
          const y = 154 - score * 1.32;
          segment.push(`${x.toFixed(2)},${y.toFixed(2)}`);
        }
      }
      if (segment.length) segments.push(segment.join(" "));
      curve = `<svg viewBox="0 0 700 190" role="img" aria-label="EQI time curve from received media PTS and native scores" style="width:100%;height:auto;max-height:260px;background:var(--inset);stroke:none;fill:var(--muted)">
        <path d="M36 22V154H664" stroke="currentColor" fill="none"/>
        <text x="0" y="26" font-size="11">100</text><text x="18" y="158" font-size="11">0</text>
        ${segments.map(line => {
          const [x, y] = line.split(",");
          return line.includes(" ") ? `<polyline points="${line}" fill="none" stroke="#2DD4BF" stroke-width="2" stroke-linecap="round"/>`
            : `<circle cx="${x}" cy="${y}" r="3" fill="#2DD4BF"/>`;
        }).join("")}
        <text x="36" y="180" font-size="11">${(first / 1e6).toFixed(3)} s</text>
        <text x="590" y="180" font-size="11">${(last / 1e6).toFixed(3)} s</text></svg>`;
    }
    const rows = points.map(sample => {
      const snapshot = av12Snapshot(sample.av12);
      return `<tr>${[sample.pts / 1e6, snapshot.eqi_score, ...EQI_COMPONENTS.map(name => snapshot[`eqi_${name}_score`]), snapshot.eqi_effective_seconds]
        .map(value => `<td>${isFiniteNumber(value) ? String(value) : "--"}</td>`).join("")}</tr>`;
    }).join("");
    return `<h2>Endoscopic Quality Index / GPU / SRTCP</h2>
      <p>eqi_score: ${view.eqiScore} / 100 · ${EQI_COMPONENTS.map(name => `eqi_${name}_score: ${formatFixed(data[`eqi_${name}_score`], 1)}`).join(" · ")} · eqi_effective_seconds: ${formatFixed(data.eqi_effective_seconds, 1)} s.</p>
      <p>gpu_preprocess_active: ${data.gpu_preprocess_active === null ? "--" : String(data.gpu_preprocess_active)} (${view.gpuPreprocess}) · gpu_adapter_name: ${escape(data.gpu_adapter_name)} · SRTCP status: ${view.srtcpStatus} · srtcp_protected_packets: ${view.srtcpProtectedPackets} · srtcp_auth_failures: ${view.srtcpAuthFailures}.</p>
      <p>Research heuristic only. EQI is unvalidated, not a validated clinical index, diagnostic result or procedure adequacy assessment. No-lesion measurement is neutral and excluded from the weighted denominator. Missing values remain unavailable; no transport key is exported.</p>
      <h3>EQI time curve (actual media PTS, seconds)</h3>${curve}
      <p>Received native telemetry only; gaps are not interpolated. Effective duration is reported by the native engine, not inferred from browser wall time.</p>
      ${rows ? `<div class="table-wrap"><table><thead><tr><th>Media PTS (s)</th><th>EQI</th>${EQI_COMPONENTS.map(name => `<th>${name}</th>`).join("")}<th>Effective seconds</th></tr></thead><tbody>${rows}</tbody></table></div>` : ""}`;
  }

  function buildAv18Report(right) {
    const view = av18Readout(av18Snapshot(right));
    return `<section class="report-card"><h2>Optical privacy and HUD</h2>
      <p>Privacy Mask: ${view.privacyMaskMode} · HUD Style: ${view.hudStyleMode} · Masked frame area: ${view.privacyMaskedRatio}</p>
      <p>Trajectory Trail: ${view.hudTrailActive} · Quadrant Radar: ${view.hudRadarActive} · Active track trail length: ${view.activeTrackTrailLen}</p>
      <p>Latest native output only. Edge masking is independent of upstream PHI masking and does not guarantee de-identification.</p></section>`;
  }

  function buildAv16Report(right) {
    const view = av16Readout(right);
    const frontend = av17Readout(av17Snapshot(right));
    return `<section class="report-card"><h2>Image artifacts and RTP recovery</h2>
      <p>Fused front end: ${frontend.fusedFrontendActive} · Gray plane reused frames: ${frontend.grayPlaneReusedFrames}</p>
      <p>Specular glare: ${view.glareRatio} · Artifact-suppressed frames: ${view.artifactSuppressedFrames} · Blur-suppressed frames: ${frontend.blurSuppressedFrames}</p>
      <p>Gray reuse counts frames tracked with the fused planes. The suppression total includes blur; the remaining frames are glare-only.</p>
      <p>FEC recovered packets: ${view.fecRecoveredPackets} · Current ABR target: ${view.currentTargetBitrateKbps}</p>
      <p>Glare is the latest frame's bright, low-saturation pixel share. FEC counts packets recovered without a round trip, not parity transmissions or retransmissions. The ABR target is not measured throughput.</p></section>`;
  }

  function buildAv14Report(right, scheduling = av15Readout(right)) {
    const view = av14Readout(av14Snapshot(right));
    return `<section class="report-card"><h2>Detection and tracking acceleration</h2>
      <p>Detection interval: ${view.activeDetectInterval} · YUV direct to NCHW: ${view.yuvDirectPreprocess}</p>
      <p>Frames processed: ${view.framesProcessed} · Inference skipped: ${view.inferSkippedFrames} · Feature reuse frames: ${view.trackFeatureReusedFrames} · Feature reuse rate: ${view.trackFeatureReuseRate}</p>
      <p>Extrapolation aborted frames: ${scheduling.extrapolationAbortedFrames} · ORT spinning: ${scheduling.ortSpinningEnabled}</p>
      <p>Latest native snapshot. Skipped frames use flow prediction. An aborted extrapolation triggers full inference on that frame. Feature reuse is measured across all processed frames, not source frames or browser samples.</p></section>`;
  }

  function buildAv13Report(right, scheduling = av15Readout(right)) {
    const data = av13Snapshot(right);
    const rows = LATENCY_STAGES.map(stage => `<tr><th scope="row">${stage}</th>${LATENCY_PERCENTILES.map(key =>
      `<td>${formatFixed(data.latency_ms[stage][key], 3)}</td>`).join("")}</tr>`).join("");
    return `<section class="report-card"><h2>Active Case / Latency Percentiles</h2>
      <p>active_case_id: <code>${data.active_case_id === "" ? "None" : data.active_case_id ?? "--"}</code> · total_cases_count: ${formatInteger(data.total_cases_count)} · gpu_transfer_mode: <code>${data.gpu_transfer_mode ?? "--"}</code></p>
      <p>Latest native snapshot · Rolling latency by stage (latency_ms), not browser timing. Session trends can span case changes. Case notes and catalog file lists are omitted.</p>
      <div class="table-wrap"><table class="latency-matrix"><thead><tr><th scope="col">Stage (ms)</th><th scope="col">P50</th><th scope="col">P95</th><th scope="col">P99</th></tr></thead>
      <tbody>${rows}</tbody>
      <tfoot><tr><th scope="row">Queue Wait</th><td>${scheduling.queueWaitP50}</td><td>${scheduling.queueWaitP95}</td><td aria-label="Not collected">--</td></tr></tfoot></table></div>
      <p>Queue Wait includes input and output queue time and blocked enqueue time, separate from operator execution. Only P50 and P95 are measured.</p></section>`;
  }

  function buildOfflineCharts(source, samples, coverage, mask) {
    if (!source.trim()) return `<section class="report-card"><h2>Trend charts</h2><p id="offlineChartStatus">Static report: the local chart library was unavailable. Numeric measurements and the summary remain available below; no network request is needed.</p></section>`;
    const scriptTag = code => `<script>${code.replace(/<\/script/gi, "<\\/script")}</script>`;
    const data = JSON.stringify({ samples: numericTrendSamples(samples), coverage, blindSpotMask: mask & 15 });
    function initOfflineReport() {
      const data = JSON.parse(document.getElementById("offlineTelemetry").textContent);
      const status = document.getElementById("offlineChartStatus");
      if (!window.echarts) {
        status.textContent = "Static report: the embedded chart library could not initialize. Numeric tables remain available below.";
        return;
      }
      const comparison = window.echarts.init(document.getElementById("offlineLatency"));
      const lesion = window.echarts.init(document.getElementById("offlineArea"));
      const radar = window.echarts.init(document.getElementById("offlineRadar"));
      comparison.group = lesion.group = "av1-offline-trends";
      window.echarts.connect("av1-offline-trends");
      const metric = document.getElementById("offlineMetric");
      const renderLesion = () => lesion.setOption(createTrendOption(data.samples, metric.value, false), { replaceMerge: ["series"] });
      comparison.setOption(createTrendOption(data.samples, "area", true));
      renderLesion();
      radar.setOption(createRadarOption(data.coverage, data.blindSpotMask));
      metric.addEventListener("change", renderLesion);
      const resize = () => [comparison, lesion, radar].forEach(chart => chart.resize({ silent: true }));
      if (window.ResizeObserver) {
        const observer = new ResizeObserver(resize);
        ["offlineLatency", "offlineArea", "offlineRadar"].forEach(id => observer.observe(document.getElementById(id)));
      } else {
        window.addEventListener("resize", resize);
      }
      status.textContent = "Embedded ECharts: hover for values; scroll, pinch or drag the sliders to zoom linked trends. No network connection required.";
    }
    return `<section class="report-card"><h2>Interactive frame trends</h2>
      <p id="offlineChartStatus">Static summary and numeric tables are available even when scripting is disabled.</p>
      <p>RAPID: withdrawal QC alert. DEGRADED: image degradation or load-governor level 2. Shading spans continuous received alert samples. Updates may hold the latest right result while FIFO drains. Physical diameter is omitted when uncalibrated; lines break at track changes.</p>
      <div class="report-trends"><div><h3>E2E freshness / normalized area</h3><div class="report-chart" id="offlineLatency" role="img" aria-label="Linked latency and normalized area chart"></div></div>
      <div><h3>Lesion trend / E2E freshness</h3><label for="offlineMetric">Measure <select id="offlineMetric"><option value="area">Area (%)</option><option value="diameter">Diameter (mm)</option></select></label><div class="report-chart" id="offlineArea" role="img" aria-label="Linked lesion and end-to-end latency chart"></div></div></div>
      <h3>Four-quadrant image-motion coverage</h3><div class="report-radar" id="offlineRadar" role="img" aria-label="Motion coverage radar"></div>
      <noscript><p>JavaScript is disabled; use the static summary and numeric telemetry table.</p></noscript></section>
      <script type="application/json" id="offlineTelemetry">${data}</script>
      ${scriptTag(source)}
      ${scriptTag(`${continuousIntervals.toString()}\n${createTrendOption.toString()}\n${createRadarOption.toString()}\n(${initOfflineReport.toString()})();`)}`;
  }

  function opticalReport(frames, escape) {
    if (!frames?.length) return "";
    const wipes = frames.map(({ frame, label, before, after }) => `<details class="optical-review">
      <summary>${escape(label)} · Frame ${escape(padFrame(frame))}</summary>
      <div class="split-view"><img src="${after}" alt="After simulated enhancement"><img src="${before}" alt="Before enhancement">
        <input type="range" min="0" max="100" value="50" aria-label="Compare before and after frame ${escape(frame)}"></div></details>`).join("");
    return `<section class="report-card"><h2>Optical Wipe Comparator</h2>
      <p>Left: decoded stream. Right: simulated NBI. Drag the split or use arrow keys. Event images may contain identifying details. Research only.</p>
      ${wipes}</section><script>document.querySelectorAll('.split-view input').forEach(${bindWipe.toString()});</script>`;
  }

  async function exportSummary() {
    if (!sessionTelemetry.length || exportInProgress) return;
    exportInProgress = true;
    dom.exportBtn.disabled = true;
    const chartSource = await echartsSourceReady;
    if (browserInitialized) await refreshAv8Health();
    if (browserInitialized) await refreshPhotos();
    // Reset may run while the one-time source request is completing.
    if (!sessionTelemetry.length) {
      exportInProgress = false;
      updateButtons();
      return;
    }
    const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[char]));
    const valid = sessionTelemetry.filter((item) => isFiniteNumber(item.latency));
    const average = valid.length ? valid.reduce((sum, item) => sum + item.latency, 0) / valid.length : null;
    const sorted = valid.map((item) => item.latency).sort((a, b) => a - b);
    const p95 = sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] : null;
    const jpegSamples = sessionTelemetry.filter((item) => isFiniteNumber(item.jpegEncode));
    const averageJpeg = jpegSamples.length
      ? jpegSamples.reduce((sum, item) => sum + item.jpegEncode, 0) / jpegSamples.length
      : null;
    const latestRouting = latest.right;
    const modality = latestRouting
      ? (latestRouting.optical_modality === 1 ? "NBI" : "WLI")
      : "--";
    const niceType = ["N/A", "NICE Type 1", "NICE Type 2"][latestRouting?.nice_type] || "N/A";
    const niceConfidence = latestRouting?.nice_type > 0
      ? formatPct(latestRouting.nice_confidence * 100)
      : "--";
    const latestCoverage = latestRouting ? radarCoverage(latestRouting) : null;
    const latestBlindSpots = blindSpotNames(Number(latestRouting?.blind_spot_mask) || 0);
    const coverageText = latestCoverage
      ? latestCoverage.map((value, index) => `${["Superior", "Inferior", "Left", "Right"][index]} ${formatPct(value)}`).join(" · ")
      : "--";
    const rows = valid.slice(-200).map((item) => {
      const values = [item.frame, formatMs(item.latency), formatPct(item.area), padFrame(item.maskFrame),
        `${formatPct(item.maskArea)} / ${formatFixed(item.circularity, 3)}`, formatPct(item.diameter),
        formatPct(item.excess), GOVERNOR[item.level] || "--", formatInteger(item.runs),
        item.physical.backend, item.physical.status, item.physical.scale, item.physical.size,
        item.device, item.sweep.speed, item.sweep.depth, item.sweep.axial, item.sweep.source,
        item.coverage ? item.coverage.map(formatPct).join(" / ") : "--",
        item.coverage ? blindSpotNames(item.blindSpotMask).join(" / ") || "none" : "--",
        formatMs(item.jpegEncode), Object.values(item.stages).map(formatMs).join(" / "),
        ...Object.values(av5Readout(item.av5)), ...Object.values(av6Readout(item.av6)),
        ...Object.values(av7Readout(item.av7)), ...Object.values(av8Readout(item.av8)),
        ...Object.values(av9Readout(item.av9)), ...Object.values(av10Readout(item.av10))];
      return `<tr>${values.map((value) => `<td>${escapeHtml(value)}</td>`).join("")}</tr>`;
    }).join("");
    const physical = sessionTelemetry.at(-1).physical;
    const lastMask = valid.filter((item) => isFiniteNumber(item.maskArea)).at(-1);
    const qc = latest.right;
    const scheduling = av15Readout(qc);
    const normal = qc ? qc.frame_index + 1 - qc.caution_frames - qc.rapid_frames : null;
    const sweep = sweepReadout(qc);
    const transport = av2Stream.snapshot();
    const streamEncoder = ["h264_qsv", "libx264", "mjpeg"].includes(qc?.stream_codec_label) ? qc.stream_codec_label : "--";
    const summary = `${buildAudioReport(buildDicomSr(qc || {}, []).AudioSynchronization, sessionTelemetry)}${buildAv5Report(qc)}${buildAv6Report(qc)}${buildAv7Report(qc)}${buildAv8Report(qc)}${buildAv9Report(qc)}${buildAv10Report(qc)}${buildAv12Report(qc, sessionTelemetry)}<h2>Streaming and SEI verification</h2>
      <p>Active browser path: ${escapeHtml(transport.activePath)} · Actual protocol: ${transport.protocol} over WebSocket (not RTP/WebRTC) · Encoder: ${streamEncoder} · Browser codec: ${escapeHtml(transport.codec)} · Acceleration: no-preference; hardware decoding is not assumed.</p>
      <p>Current envelope bitrate: ${escapeHtml(formatFixed(transport.bitrateKbps, 1))} kbps (complete AU + RTAV bytes at source FPS, not measured link throughput). SEI telemetry rate is the prior-frame rate to avoid recursive encoding.</p>
      <p>Last picture: ${transport.protocol === "RTAV" ? transport.keyframe ? "IDR" : "P" : "--"} · SEI/output timestamp matched: ${transport.seiMatched} · SEI errors: ${transport.seiErrors} · Decoder errors: ${transport.decoderErrors} · Recoveries / drops: ${transport.recoveries} / ${transport.dropped}.</p>
      <p>H.264 overlays and clinical telemetry come from in-band same-frame SEI, not the outer envelope. Optional native RTP counters are reported independently above.</p>
      <h2>Scan Speed QC</h2>
      <p>Detector: ${escapeHtml(qc?.ep_device_label && safeDeviceLabel(qc) || "--")} · Latest sweep: ${escapeHtml(sweep.speed)} · ${escapeHtml(sweep.depth)} (${escapeHtml(sweep.source)}) · Axial ${escapeHtml(sweep.axial)}</p>
      <p>Native frames: NORMAL ${formatInteger(normal)} · CAUTION ${formatInteger(qc?.caution_frames)} · RAPID ${formatInteger(qc?.rapid_frames)}</p>
      <p>Rapid alerts: ${formatInteger(qc?.rapid_events)} · Re-ID Recoveries: ${formatInteger(qc?.reid_recoveries)}</p>
      <p>Image motion only. Not a physical withdrawal speed. Missing native metrics are shown as --.</p>
      <h2>Mask Area / Circularity</h2>
      <p>Last mask source: ${padFrame(lastMask?.maskFrame)} · Area EMA: ${formatPct(lastMask?.maskArea)} · Circularity: ${formatFixed(lastMask?.circularity, 3)} · Diameter: ${formatPct(lastMask?.diameter)} · BBox overestimate: ${formatPct(lastMask?.excess)}</p>
      <p>Mask estimates may repeat across frames. Area uses FOV area; diameter uses the FOV diagonal.</p>
      <h2>Physical Size (mm)</h2>
      <p>Latest: ${escapeHtml(physical.size)} · ${escapeHtml(physical.status)} · ${escapeHtml(physical.scale)}</p>
      <p>Stage 2 Backend: ${escapeHtml(physical.backend)}. Equivalent diameter and area assume fully open jaws in the lesion plane. Scale may be held for 75 frames. Research estimates only.</p>
      <h2>Load Governor</h2>
      <p>Last level: ${escapeHtml(GOVERNOR[qc?.governor_level] || "--")} · Stage 2 runs: ${formatInteger(qc?.stage2_runs)}</p>
      <h2>Mucosal Coverage Radar</h2>
      <p>${escapeHtml(coverageText)}</p>
      <p>Blind-spot quadrants: ${escapeHtml(latestCoverage ? latestBlindSpots.join(" / ") || "none" : "--")}. RAPID and coverage below 35%. Image motion proxy, not anatomical coverage.</p>
      <h2>Optical routing and JPEG</h2>
      <p>Latest modality: ${escapeHtml(modality)} · NICE: ${escapeHtml(niceType)} · Confidence: ${escapeHtml(niceConfidence)}</p>
      <p>JPEG encode: latest ${escapeHtml(formatMs(latestRouting?.jpeg_encode_ms))} · Average ${escapeHtml(formatMs(averageJpeg))}</p>`;
    const charts = buildOfflineCharts(chartSource, sessionTelemetry, latestCoverage, Number(latestRouting?.blind_spot_mask) || 0);
    const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="dark"><title>Endoscope Summary</title><style>
      :root{--bg:#0B0E14;--surface:#111620;--inset:#0D1119;--line:rgba(148,163,184,.16);--text:#E7EDF4;--muted:#8190A2;--teal:#2DD4BF;--amber:#FBBF24;--coral:#FB7185;--font:Segoe UI,Arial,sans-serif;--mono:Cascadia Code,Consolas,monospace}
      *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 var(--font);font-variant-numeric:tabular-nums;overflow-wrap:anywhere;padding:32px} .report-shell{max-width:1220px;margin:auto}
      .report-header,.report-card,.report-stat{border:1px solid var(--line);border-radius:10px;background:var(--surface);box-shadow:inset 0 1px 0 rgba(255,255,255,.04)}
      .report-header{padding:24px 26px;margin-bottom:14px}.eyebrow{color:var(--teal);font:700 10px var(--mono);letter-spacing:.14em;text-transform:uppercase}.report-header h1{margin:5px 0 4px;font-size:24px}.report-header p{margin:0;color:var(--muted)}
      .report-stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}.report-stat{padding:14px 16px}.report-stat span{display:block;color:var(--muted);font-size:11px}.report-stat strong{display:block;margin-top:5px;color:var(--teal);font:600 22px var(--mono)}
      .report-card{padding:18px;margin-bottom:14px}.report-card h2{margin:0 0 8px;font-size:15px}.report-card p{margin:5px 0;color:var(--muted)}.report-card p+h2{margin-top:18px}code{color:var(--teal);font-family:var(--mono)}
      .table-wrap{overflow:auto;border:1px solid var(--line);border-radius:7px;background:var(--inset)}table{width:100%;min-width:1050px;border-collapse:collapse}th,td{padding:9px 10px;border-bottom:1px solid rgba(148,163,184,.1);text-align:left;white-space:nowrap}th{color:var(--muted);font:600 10px var(--mono);letter-spacing:.04em;text-transform:uppercase}td{font:12px var(--mono);color:var(--text)}tr:last-child td{border-bottom:0}ul{margin:0;padding-left:20px}li{padding:4px 0;color:var(--muted)}
      .report-trends{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.report-trends>div{min-width:0}.report-chart{height:300px;width:100%;background:var(--inset);border-radius:6px}.report-radar{width:280px;height:260px;max-width:100%}h3{color:var(--text);font-size:12px;font-weight:600}label{color:var(--muted);font-size:12px}select{background:var(--inset);border:1px solid var(--line);color:var(--text);border-radius:4px;padding:5px;margin-bottom:6px}#offlineLatency{margin-top:37px}
      @media(max-width:700px){body{padding:16px}.report-stats,.report-trends{grid-template-columns:repeat(2,minmax(0,1fr))}.report-trends{grid-template-columns:minmax(0,1fr)}.report-stat{padding:12px}.report-stat strong{font-size:17px}.report-header h1{font-size:19px}#offlineLatency{margin-top:0}}
      table.latency-matrix{min-width:0}.latency-matrix tr>:not(:first-child){text-align:right}.latency-matrix tbody tr:last-child>*{color:var(--teal)}
      .photo-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px}.photo-grid figure{margin:0;font-size:12px}.photo-grid img{width:100%;border-radius:6px}
      .report-header{border-color:#336c74;background:linear-gradient(115deg,#112a35,#101720)}.optical-review{margin:10px 0;padding:10px;background:var(--inset);border-radius:8px}.optical-review summary{cursor:pointer;color:var(--teal);font-family:var(--mono)}
      .split-view{--split:50%;position:relative;width:fit-content;max-width:100%;margin:10px auto}.split-view img{display:block;max-width:100%}.split-view img+img{position:absolute;inset:0;clip-path:inset(0 calc(100% - var(--split)) 0 0)}.split-view::after{content:"";position:absolute;inset:0 auto 0 var(--split);width:2px;background:white;pointer-events:none}.split-view input{position:absolute;inset:0;margin:0;width:100%;height:100%;opacity:0;cursor:ew-resize;touch-action:none}.split-view:focus-within{outline:2px solid var(--teal)}
    </style></head><body><main class="report-shell">
      <header class="report-header"><div class="eyebrow">Clinical Edge Cockpit · Offline Report · Research demo</div><h1>Endoscope RT Engine Summary</h1><p>Active engine: <code>${actualEngine === "cpp" ? "C++20" : actualEngine === "python" ? "Python Ring" : "--"}</code>. Source filenames and free-text events are omitted for privacy.</p></header>
      <section class="report-stats"><div class="report-stat"><span>Samples</span><strong>${valid.length}</strong></div><div class="report-stat"><span>Average E2E</span><strong>${escapeHtml(formatMs(average))}</strong></div><div class="report-stat"><span>P95 E2E</span><strong>${escapeHtml(formatMs(p95))}</strong></div><div class="report-stat"><span>Right model</span><strong>${["int8_qdq", "fp32"].includes(modelPrecision) ? modelPrecision : "--"}</strong></div></section>
      ${safetyReport(qc)}
      ${navigationReport(qc)}
      ${lumenReport(qc)}
      ${boundaryReport(qc)}
      ${odometryReport(qc)}
      ${multiReport(qc)}
      ${specularReport(qc)}
      ${mosaicReport(qc)}
      ${workflowReport(qc)}
      ${eventReport(qc)}
      ${instrumentReport(qc)}
      ${vesselReport(qc)}
      ${sweepReport(qc)}
      ${opticalReport(opticalCockpit?.keyframes, escapeHtml)}
      ${buildAv13Report(qc, scheduling)}
      ${buildAv14Report(qc, scheduling)}
      ${buildAv16Report(qc)}
      ${buildAv18Report(qc)}
      <section class="report-card"><p>Actual decoder: <code>${escapeHtml(mediaBackendLabel(latestRouting))}</code> · Latest PTS: ${formatInteger(latestRouting?.pts_us)} us.</p>${summary}</section>
      ${charts}
      <section class="report-card"><h2>Frame telemetry · latest ${Math.min(valid.length, 200)} samples</h2><div class="table-wrap"><table><thead><tr><th>Frame</th><th>E2E</th><th>BBox area</th><th>Mask source</th><th>Mask Area / Circularity</th><th>Mask diameter</th><th>BBox overestimate</th><th>Load Governor</th><th>Stage 2 runs</th><th>Stage 2 Backend</th><th>Forceps</th><th>Scale</th><th>Physical Size (mm)</th><th>EP device</th><th>Calibrated sweep</th><th>Relative depth</th><th>Axial score</th><th>Depth source</th><th>Coverage S / I / L / R</th><th>Blind spots</th><th>JPEG encode</th><th>Decode / Quality / Preprocess / Infer / Postprocess / Tracker / Stream pack / Demux / Media decode / Color convert</th><th>RTP packets / bytes</th><th>RTP drops / send errors</th><th>300–3400 Hz RMS / ZCR</th><th>Noise suppressed</th><th>PiP</th><th>Working set</th><th>Worker state</th><th>Worker queue</th><th>Audio capture queue</th><th>Audio cue queue</th><th>Audio marker queue</th><th>Stream encode</th><th>ABR target / loss</th><th>RTCP feedback</th><th>RTCP jitter</th><th>Receiver reports</th><th>OSD SIMD</th><th>Async encode queue</th><th>Encode dropped frames</th><th>Async encode duration</th><th>RTSP status / port</th><th>RTSP active sessions</th><th>YUV SIMD</th><th>Auxiliary video</th><th>Log entries dropped</th><th>Log queue current / high-water</th><th>RTSP TCP / UDP sessions</th><th>AAC RTP packets sent</th><th>Event clips saved</th><th>Active confidence threshold</th><th>Latest saved clip</th><th>AVC codec string</th><th>RTSP sessions reaped</th><th>RTCP NACK received</th><th>RTP retransmitted packets</th><th>Shared-memory frames published</th><th>HLS segments / sequence</th><th>Vascular enhancement</th><th>Native first output</th></tr></thead><tbody>${rows}</tbody></table></div></section>
      <section class="report-card"><h2>Privacy</h2><p>Numeric telemetry, the reported GPU adapter name, allowlisted backend labels and the explicitly requested latest local clip path are included. Corner masking is a heuristic, not guaranteed de-identification. Research estimates are not clinical assessments.</p></section>
    </main></body></html>`;
    const blob = new Blob([html], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "endoscope-summary.html";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    // Give the browser time to open the download before releasing the blob.
    window.setTimeout(() => URL.revokeObjectURL(url), 60000);
    exportInProgress = false;
    updateButtons();
    addEvent(chartSource ? "Interactive offline HTML summary exported." : "Static offline HTML summary exported; local chart source unavailable.", chartSource ? "good" : "warn");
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
    setConnection("connecting", `Connecting ${backend.host}`);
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
      const wasFallback = av2Stream.fallback;
      cuePlayer.reset("reconnect");
      av2Stream.reset(true);
      if (wasFallback) dom.streamCodecSelect.value = "h264";
      socketConnected = true;
      reconnectDelay = 800;
      commandPending = false;
      setConnection("connected", `Connected ${backend.host}`);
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
      cuePlayer.reset("disconnect");
      av2Stream.close();
      cancelIntervalUpdate();
      cancelVisualUpdates();
      av8HealthRevision += 1;
      safetyPending = false;
      safetyRequested = null;
      specularPending = false;
      specularRequested = null;
      av8HealthRequest = null;
      clipTriggerPending = false;
      confidenceRevision += 1;
      confidencePending = false;
      if (confidenceTimer !== null) window.clearTimeout(confidenceTimer);
      confidenceTimer = null;
      socket = null;
      socketConnected = false;
      commandPending = false;
      if (commandTimer) {
        window.clearTimeout(commandTimer);
        commandTimer = null;
      }
      setConnection("disconnected", "Disconnected · retrying");
      applyState("error");
      setNotice(`Backend connection closed. Reconnecting to ${backend.host}.`, "error");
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
    dom.refreshCasesBtn.addEventListener("click", () => syncCases());
    dom.caseHistory.addEventListener("toggle", () => {
      if (dom.caseHistory.open && !caseRequest) syncCases();
    });
    dom.activeCaseSelect.addEventListener("change", () => syncCases({ id: dom.activeCaseSelect.value }));
    dom.createCaseForm.addEventListener("submit", event => {
      event.preventDefault();
      const note = dom.caseNote.value;
      if (new TextEncoder().encode(note).length > 1024) {
        dom.caseStatus.dataset.level = "error";
        dom.caseStatus.textContent = "Use at most 1,024 UTF-8 bytes for the case note.";
        return;
      }
      return syncCases({ note });
    });
    dom.confidenceRange.addEventListener("input", () => queueConfidenceUpdate(dom.confidenceRange));
    dom.confidenceInput.addEventListener("input", () => queueConfidenceUpdate(dom.confidenceInput));
    dom.detectIntervalSelect.addEventListener("change", updateDetectInterval);
    dom.saveClipBtn.addEventListener("click", requestEventClip);
    bindTimeline();
    dom.clipReviewBtn.addEventListener("click", () => {
      if (!dom.clipReviewDrawer.open) dom.clipReviewDrawer.showModal();
      return loadReviewClips();
    });
    dom.clipReviewRefresh.addEventListener("click", loadReviewClips);
    dom.clipReviewClose.addEventListener("click", () => dom.clipReviewDrawer.close());
    dom.clipReviewDrawer.addEventListener("close", closeClipReview);
    dom.clipReviewVideo.addEventListener("error", () => {
      resetReviewTimeline();
      dom.clipReviewStatus.textContent = "Clip playback failed. Refresh the list or select another completed clip.";
    });
    for (const event of ["timeupdate", "loadedmetadata", "resize"]) {
      dom.clipReviewVideo.addEventListener(event, drawReviewOverlay);
    }
    dom.clipReviewVideo.addEventListener("seeking", () => { stopReviewAnimation(); clearReviewOverlay(); });
    dom.clipReviewVideo.addEventListener("seeked", animateReviewOverlay);
    dom.clipReviewVideo.addEventListener("play", animateReviewOverlay);
    for (const event of ["pause", "ended"]) {
      dom.clipReviewVideo.addEventListener(event, () => { stopReviewAnimation(); drawReviewOverlay(); });
    }
    window.addEventListener("resize", drawReviewOverlay);
    dom.safetyFirstToggle.addEventListener("change", updateSafetyFirst);
    dom.specularRestoreToggle.addEventListener("change", updateSpecular);
    dom.opticsToggle.addEventListener("change", updateOptics);
    dom.opticsStrength.addEventListener("input", () => {
      dom.opticsValue.textContent = Math.round(Number(dom.opticsStrength.value) * 100) + "%";
    });
    dom.opticsStrength.addEventListener("change", updateOptics);
    dom.vascularEnhanceSelect.addEventListener("change", updateVascularEnhancement);
    for (const control of visualControls) control.select.addEventListener("change", () => updateVisualMode(control));
    dom.audioMuteBtn.addEventListener("click", async () => {
      const muted = !cuePlayer.muted;
      const activation = muted ? (cuePlayer.mute(), Promise.resolve(false)) : cuePlayer.activate();
      if (socketConnected) sendControl({ action: "audio_mute", muted });
      const enabled = await activation;
      if (!muted && !enabled && cuePlayer.muted) {
        setNotice("Browser audio unavailable or blocked; cues remain silent. Click Audio Cue to retry.", "warn");
      }
    });
    dom.streamCodecSelect.addEventListener("change", () => {
      const codec = dom.streamCodecSelect.value;
      cuePlayer.reset("codec-change");
      av2Stream.reset(codec === "h264");
      if (codec === "h264" && (!globalThis.VideoDecoder || !globalThis.EncodedVideoChunk)) {
        av2Stream.useMjpeg("WebCodecs VideoDecoder is unavailable");
      } else {
        sendControl({ type: "stream_codec", stream_codec: codec });
      }
    });
    window.addEventListener("pagehide", () => { cuePlayer.mute(); av2Stream.close(); });
    dom.trendMetric.addEventListener("change", () => {
      updateLegends();
      scheduleChartRender();
    });
    document.querySelectorAll(".chart-table").forEach(details => details.addEventListener("toggle", () => {
      chartsNeedResize = true;
      scheduleChartRender();
    }));
    dom.startBtn.addEventListener("click", requestStart);
    dom.pauseBtn.addEventListener("click", requestPauseToggle);
    dom.stepBtn.addEventListener("click", requestStep);
    dom.resetBtn.addEventListener("click", requestReset);
    dom.dicomSrBtn.addEventListener("click", async () => {
      if (browserInitialized) await refreshAv8Health();
      exportDicomSr();
    });
    dom.dicomExportBtn.addEventListener("click", exportDicom);
    dom.dicomBinaryBtn.addEventListener("click", () => clinicalRequest(dom.dicomBinaryBtn,
      "/api/export/dicom-sr-dcm", "application/dicom", "endoscope_dicom_sr_tid1500.dcm"));
    dom.clinicalBundleBtn.addEventListener("click", () => clinicalRequest(dom.clinicalBundleBtn,
      "/api/export/bundle", "application/zip", "clinical_bundle.zip"));
    dom.fhirBtn.addEventListener("click", () => clinicalRequest(dom.fhirBtn,
      "/api/export/fhir", "application/fhir+json", "endoscope_fhir_r4_bundle.json"));
    dom.auditVerifyBtn.addEventListener("click", () => clinicalRequest(dom.auditVerifyBtn,
      "/api/audit/verify", "application/json"));
    dom.photodocReset.addEventListener("click", () => refreshPhotos(true));
    dom.exportBtn.addEventListener("click", exportSummary);
    dom.traceExportBtn.addEventListener("click", exportPerfettoTrace);
    dom.chromeTraceBtn.addEventListener("click", exportPerfettoTrace);
    dom.modalitySelect.addEventListener("change", () => {
      const requested = dom.modalitySelect.value;
      if (sendControl({ type: "modality", optical_modality: requested })) {
        setNotice(`Optical modality change requested: ${requested.toUpperCase()}.`, "info");
      } else {
        dom.modalitySelect.value = opticalModalityMode;
      }
    });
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
        updateButtons();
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
      if (dom.clipReviewDrawer.open || opticalCockpit?.dialog.open) return;
      if (event.code === "KeyF" && !event.repeat) {
        event.preventDefault();
        opticalCockpit?.toggleTheater();
      } else if (event.code === "Space") {
        if (tag === "button" || tag === "summary") {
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
    const resized = () => {
      chartsNeedResize = true;
      scheduleChartRender();
    };
    if (window.ResizeObserver) {
      const observer = new ResizeObserver(resized);
      observer.observe(dom.latencyChart.parentElement);
      observer.observe(dom.areaChart.parentElement);
      observer.observe(dom.sessionTimeline.parentElement);
      observer.observe(dom.mucosalRadar.parentElement);
    }
    window.addEventListener("resize", resized);
  }

  function init() {
    const observeAnimationFrame = () => {
      observedPerformance.rafFrames += 1;
      window.requestAnimationFrame(observeAnimationFrame);
    };
    window.requestAnimationFrame(observeAnimationFrame);
    initClinicalCharts();
    echartsSourceReady = loadEchartsSource();
    leftView = new VideoView(document.getElementById("leftFrameCanvas"), "BASELINE FEED · STANDBY", "left");
    rightView = new VideoView(document.getElementById("rightFrameCanvas"), "OPTIMIZED FEED · STANDBY", "right");
    opticalCockpit = new OpticalCockpit();
    window.setInterval(updateFps, 250);
    window.setInterval(refreshAv8Health, 1000);
    window.setInterval(() => {
      if (!document.hidden && !caseRequest && dom.caseStatus.dataset.level === "good") syncCases();
    }, 5000);
    bindEvents();
    initChartsResize();
    clearTelemetry();
    applyState("idle");
    loadVideos();
    syncCases();
    connectSocket();
    updateBrowserAudioReadout(cuePlayer.snapshot());
    browserInitialized = true;
  }

  init();
})();
