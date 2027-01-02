(() => {
  "use strict";

  const BG = "#06131b", CYAN = "#67f4ec", GOLD = "#ffbf60";
  const TAU = 2 * Math.PI, LIMIT = 96, RADIUS = .73, NOSE = 1.12;
  const QUADRANTS = [3, 1, 2, 0]; // Clockwise from right; native order is superior, inferior, left, right.
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const COLS = 96, ROWS = 54;

  // Orthographic camera shared by shaders, vector overlays and software renderer.
  function camera(yaw, pitch, width, height, zoom) {
    const s = Math.sin(yaw), c = Math.cos(yaw), a = Math.sin(pitch), b = Math.cos(pitch);
    return {
      width, height, c, s, a, b,
      x(x, y) { return c * x - s * y; },
      y(x, y, z) { return a * (s * x + c * y) - b * z; },
      fit(left, right, top, bottom) {
        this.scale = zoom * .92 * Math.min(width / (right - left), height / (bottom - top));
        this.dx = (width - this.scale * (left + right)) / 2;
        this.dy = (height - this.scale * (top + bottom)) / 2;
      },
      px(x, y) { return this.dx + this.scale * this.x(x, y); },
      py(x, y, z) { return this.dy + this.scale * this.y(x, y, z); }
    };
  }

  const PROJECT = `#version 300 es
    precision highp float;
    uniform vec4 rotation; // cos(yaw), sin(yaw), sin(pitch), cos(pitch)
    uniform vec3 placement;
    uniform vec2 pixel;
    vec4 project(vec3 p) {
      vec2 r = mat2(rotation.x, rotation.y, -rotation.y, rotation.x) * p.xy;
      vec2 q = vec2(r.x, rotation.z * r.y - rotation.w * p.z);
      float depth = dot(rotation.wz, vec2(r.y, p.z));
      return vec4((q * placement.z + placement.xy) * pixel, -depth * .08, 1.);
    }
  `;

  const RELIEF_VERTEX = PROJECT + `
    uniform sampler2D frame;
    uniform float aspect;
    uniform bool beacon;
    uniform bool reticle;
    uniform vec2 target;
    out vec3 world;
    out vec3 normal;
    out vec2 uv;
    out vec2 marker;
    float luma(vec2 p) { return dot(textureLod(frame, p, 0.).rgb, vec3(.25, .65, .10)); }
    void main() {
      ivec2 grid = ivec2(${COLS}, ${ROWS});
      uv = beacon ? target : vec2(gl_VertexID % (grid.x + 1), gl_VertexID / (grid.x + 1)) / vec2(grid);
      vec2 d = 1. / vec2(grid);
      float m = luma(uv);
      float l = luma(uv - vec2(d.x, 0.)), r = luma(uv + vec2(d.x, 0.));
      float t = luma(uv - vec2(0., d.y)), b = luma(uv + vec2(0., d.y));
      vec2 gradient = vec2(r - l, b - t);
      float mean = (l + r + t + b) * .25;
      float clarity = abs(m - mean);
      float h = .54 * (mean - .35) + min(.35, .55 * length(gradient) + .85 * clarity);
      world = vec3((uv * 2. - 1.) * vec2(aspect, 1.), h);
      normal = normalize(vec3(-gradient * 6., 1.));
      gl_Position = project(world);
      marker = vec2(0.);
      if (beacon) {
        marker = vec2((gl_VertexID & 1) == 0 ? -16. : 16., gl_VertexID < 2 ? -55. : 12.);
        if (reticle) marker.y = gl_VertexID < 2 ? -16. : 16.;
        gl_Position.xy += marker * pixel;
      }
    }
  `;

  const RELIEF_FRAGMENT = `#version 300 es
    precision highp float;
    uniform sampler2D frame;
    uniform bool beacon;
    uniform bool reticle;
    uniform float pulse;
    in vec3 world;
    in vec3 normal;
    in vec2 uv;
    in vec2 marker;
    out vec4 color;
    float line(float v) {
      float d = abs(fract(v + .5) - .5);
      float w = fwidth(v);
      return (1. - smoothstep(.0, max(.001, w), d)) * smoothstep(.005, .04, w);
    }
    void main() {
      if (beacon) {
        if (reticle) {
          float r = length(marker);
          float lineDist = min(abs(marker.x), abs(marker.y));
          float dist = min(abs(r - 8.), max(lineDist, max(4. - r, r - 15.)));
          vec3 ink = pulse >= .45 ? vec3(.45, 1., .93) : vec3(.65, .71, .75);
          color = vec4(ink * (1. - smoothstep(.6, 1.5, dist)), 1. - smoothstep(1.4, 2.2, dist));
          return;
        }
        float base = length(marker * vec2(1., 1.8));
        float tip = length(marker + vec2(0., 39.));
        float shaft = 1. - smoothstep(.65, 1.6, abs(marker.x));
        shaft *= step(-39., marker.y) * step(marker.y, 0.);
        float halo = 1. - smoothstep(.25, 1.7, abs(tip - (6. + 5. * pulse)));
        float ring = 1. - smoothstep(.35, 1.8, abs(base - 9.));
        float core = 1. - smoothstep(2.2, 3.8, tip);
        float alpha = max(max(shaft, ring), max(halo * .8, core)) + .4 * exp(-tip * .18);
        color = vec4(mix(vec3(1., .29, .41), vec3(1., .98, .84), max(core, shaft * .65)), min(1., alpha));
        return;
      }
      vec3 rgb = texture(frame, uv).rgb;
      vec3 face = normalize(cross(dFdx(world), dFdy(world)));
      vec3 n = normalize(normal + .72 * face * sign(face.z));
      float light = max(dot(n, normalize(vec3(-.42, -.55, .83))), .0);
      float vessels = smoothstep(.12, .52, rgb.r - rgb.g) * (1. - rgb.g);
      vec3 tissue = mix(vec3(.022, .115, .165), vec3(.16, .81, .73), clamp(rgb.g * 1.3 + world.z * .42, 0., 1.));
      tissue = mix(tissue, vec3(.92, .36, .33), vessels * .88);
      float grid = max(line(uv.x * 16.), line(uv.y * 9.));
      float contour = line(world.z * 11.);
      color = vec4(tissue * (.45 + .8 * light) + vec3(.44, .94, 1.) * (.18 * grid + .22 * contour), 1.);
    }
  `;

  // Each instance joins two rings. Bands follow arc distance rather than frame count.
  const TUBE_VERTEX = PROJECT + `
    uniform vec4 rows[${LIMIT * 2}];
    out vec2 strip;
    flat out vec4 heat;
    void main() {
      int i = gl_InstanceID * 2;
      vec4 p = rows[i + 2 * (gl_VertexID & 1)];
      heat = rows[i + 3];
      float q = float(gl_VertexID / 2) / 12.;
      float theta = (q - .5) * 1.570796327;
      strip = vec2(q, p.w);
      gl_Position = project(p.xyz - ${RADIUS} * vec3(0., cos(theta), sin(theta)));
    }
  `;

  const TUBE_FRAGMENT = `#version 300 es
    precision highp float;
    in vec2 strip;
    flat in vec4 heat;
    out vec4 color;
    void main() {
      float h = heat[min(3, int(strip.x))];
      bool blind = h < 0.;
      float coverage = blind ? -1. - h : h;
      vec3 tint = blind ? vec3(1., .69, .24) : mix(vec3(.10, .48, .63), vec3(.26, 1., .86), coverage);
      vec2 d = abs(fract(strip + .5) - .5) / max(fwidth(strip), vec2(.0001));
      float edge = 1. - smoothstep(.15, 1.2, min(d.x, d.y));
      color = vec4(tint, .064 + .11 * coverage + .45 * edge);
    }
  `;

  // Split each 36-bit mask into two exactly representable 18-bit words.
  const MOSAIC_VERTEX = PROJECT + `
    uniform highp uvec2 layers[24];
    uniform float roll;
    flat out vec3 tint;
    void main() {
      int layer = gl_InstanceID / 36, sector = gl_InstanceID % 36;
      uint word = layers[layer][sector / 18];
      bool seen = (word & (1u << uint(sector % 18))) != 0u;
      float x = (float(layer) + ((gl_VertexID & 1) == 0 ? .045 : .955) - 12.) * .25;
      float t = (float(sector) + (gl_VertexID < 2 ? .055 : .945)) * .174532925 + roll;
      float mid = (float(sector) + .5) * .174532925 + roll;
      float light = .75 + .25 * cos(mid - .55);
      tint = (seen ? vec3(.17, .88, .77) : vec3(.77, .51, .25)) * light;
      gl_Position = project(vec3(x, cos(t), sin(t)));
    }
  `;

  const MOSAIC_FRAGMENT = `#version 300 es
    precision highp float;
    flat in vec3 tint;
    out vec4 color;
    void main() { color = vec4(tint, 1.); }
  `;

  // Same angular indexing and camera as the instanced mesh. Draw rear strips first.
  function mosaicCanvas(ctx, view, grid, roll) {
    const strips = Array.from({ length: 36 }, (_, i) => {
      const a = (i + .5) * TAU / 36 + roll;
      return { i, depth: view.b * view.c * Math.cos(a) + view.a * Math.sin(a), light: .75 + .25 * Math.cos(a - .55) };
    });
    strips.sort((a, b) => a.depth - b.depth);
    for (const { i, light } of strips) {
      const a = (i + .055) * TAU / 36 + roll, b = (i + .945) * TAU / 36 + roll;
      const y = Math.cos(a), z = Math.sin(a), v = Math.cos(b), w = Math.sin(b);
      const colors = [[196, 130, 64], [43, 224, 196]].map(rgb =>
        "rgb(" + rgb.map(c => Math.round(c * light)).join(",") + ")");
      for (let layer = 0; layer < grid.length; ++layer) {
        const x = (layer + .045 - 12) * .25, u = x + .91 * .25;
        ctx.beginPath();
        ctx.moveTo(view.px(x, y), view.py(x, y, z));
        ctx.lineTo(view.px(u, y), view.py(u, y, z));
        ctx.lineTo(view.px(u, v), view.py(u, v, w));
        ctx.lineTo(view.px(x, v), view.py(x, v, w));
        ctx.closePath();
        ctx.fillStyle = colors[Math.floor(grid[layer] / 2 ** i) % 2];
        ctx.fill();
      }
    }
  }

  function program(gl, vertex, fragment, uniforms) {
    const id = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(id, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(id);
    if (!gl.getProgramParameter(id, gl.LINK_STATUS)) {
      gl.deleteProgram(id);
      return null;
    }
    const result = { id };
    for (const name of ["rotation", "placement", "pixel", ...uniforms]) result[name] = gl.getUniformLocation(id, name);
    return result;
  }

  function setup(gl) {
    const relief = program(gl, RELIEF_VERTEX, RELIEF_FRAGMENT, ["aspect", "beacon", "reticle", "target", "pulse"]);
    const tube = program(gl, TUBE_VERTEX, TUBE_FRAGMENT, ["rows[0]"]);
    const mosaic = program(gl, MOSAIC_VERTEX, MOSAIC_FRAGMENT, ["layers[0]", "roll"]);
    if (!relief || !tube || !mosaic) return null;
    const indices = new Uint16Array(COLS * ROWS * 6);
    let i = 0;
    for (let y = 0; y < ROWS; ++y) {
      for (let x = 0; x < COLS; ++x) {
        const j = y * (COLS + 1) + x, k = j + COLS + 1;
        indices[i++] = j; indices[i++] = k; indices[i++] = j + 1;
        indices[i++] = j + 1; indices[i++] = k; indices[i++] = k + 1;
      }
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, COLS * 3, ROWS * 3);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    return { gl, relief, tube, mosaic };
  }

  function useCamera(gl, program, view) {
    gl.useProgram(program.id);
    gl.uniform4f(program.rotation, view.c, view.s, view.a, view.b);
    gl.uniform3f(program.placement, view.dx - view.width / 2, view.dy - view.height / 2, view.scale);
    gl.uniform2f(program.pixel, 2 / view.width, -2 / view.height);
  }

  function resize(canvas, width, height) {
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
  }

  // Normalize the unrelated pixel and depth units independently, preserving
  // reversals and the relative X/Y motion. Row layout: xyz, arc, four sectors.
  function sweepRows(view, points, rows) {
    const n = Math.min(points.length, LIMIT);
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < n; ++i) {
      const p = points[n === 1 ? 0 : Math.round(i * (points.length - 1) / (n - 1))];
      const j = i * 8;
      rows[j] = p.x; rows[j + 1] = p.y; rows[j + 2] = p.z;
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
      minZ = Math.min(minZ, p.z); maxZ = Math.max(maxZ, p.z);
      for (let k = 0; k < 4; ++k) {
        const q = QUADRANTS[k], value = p.coverage[q] / 100;
        rows[j + 4 + k] = p.mask & (1 << q) ? -1 - value : value;
      }
    }
    const motion = 1.4 / Math.max(18, maxX - minX, maxY - minY);
    const depth = 7.6 / Math.max(.5, maxZ - minZ);
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity, distance = 0;
    for (let j = 0; j < n * 8; j += 8) {
      const x = (rows[j + 2] - minZ) * depth;
      const y = -(rows[j] - (minX + maxX) / 2) * motion;
      const z = -(rows[j + 1] - (minY + maxY) / 2) * motion;
      if (j) distance += Math.hypot(x - rows[j - 8], y - rows[j - 7], z - rows[j - 6]);
      rows[j] = x; rows[j + 1] = y; rows[j + 2] = z; rows[j + 3] = distance * 1.65;
      const u = view.x(x, y), v = view.y(x, y, z);
      left = Math.min(left, u); right = Math.max(right, u);
      top = Math.min(top, v); bottom = Math.max(bottom, v);
    }
    const last = (n - 1) * 8;
    const u = view.x(rows[last] + NOSE, rows[last + 1]), v = view.y(rows[last] + NOSE, rows[last + 1], rows[last + 2]);
    view.fit(Math.min(left, u) - .81, Math.max(right, u) + .81, Math.min(top, v) - .81, Math.max(bottom, v) + .81);
    return n;
  }

  function stroke(ctx, color, width) {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  function ring(ctx, view, rows, j, current) {
    const x = rows[j], y = rows[j + 1], z = rows[j + 2];
    for (let k = 0; k < 4; ++k) {
      const heat = rows[j + 4 + k];
      const coverage = heat < 0 ? -1 - heat : heat;
      ctx.beginPath();
      for (let i = 0; i <= 12; ++i) {
        const t = (k - .48 + .96 * i / 12) * TAU / 4;
        const ry = y - Math.cos(t) * RADIUS;
        ctx.lineTo(view.px(x, ry), view.py(x, ry, z - Math.sin(t) * RADIUS));
      }
      ctx.globalAlpha = current ? 1 : .32 + coverage * .5;
      stroke(ctx, heat < 0 ? GOLD : coverage < .5 ? "#239cb8" : CYAN, current ? 3 : 1.4);
    }
    ctx.globalAlpha = 1;
  }

  function drawProbe(ctx, view, rows, n, fallback) {
    const last = 8 * (n - 1), x = rows[last], y = rows[last + 1], z = rows[last + 2];
    if (fallback) {
      let next = 0;
      for (let j = 0; j < last; j += 8) {
        if (rows[j + 3] < next) continue;
        ring(ctx, view, rows, j, false);
        next = rows[j + 3] + .85;
      }
      for (let k = 0; k < 4; ++k) {
        const dy = Math.cos((k - .5) * TAU / 4) * RADIUS, dz = Math.sin((k - .5) * TAU / 4) * RADIUS;
        ctx.beginPath();
        for (let j = 0; j <= last; j += 8) {
          ctx.lineTo(view.px(rows[j], rows[j + 1] - dy), view.py(rows[j], rows[j + 1] - dy, rows[j + 2] - dz));
        }
        stroke(ctx, "#78dcd46b", 1);
      }
    }
    ctx.beginPath();
    for (let j = 0; j <= last; j += 8) ctx.lineTo(view.px(rows[j], rows[j + 1]), view.py(rows[j], rows[j + 1], rows[j + 2]));
    stroke(ctx, "#18dbda45", 6);
    stroke(ctx, "#b6fff6", 1.7);
    ring(ctx, view, rows, last, true);
    const u = view.px(x, y), v = view.py(x, y, z);
    ctx.beginPath();
    for (let i = 0; i < 4; ++i) {
      const ry = y + (i === 1 || i === 2 ? .52 : -.52);
      ctx.lineTo(view.px(x + NOSE, ry), view.py(x + NOSE, ry, z + (i < 2 ? .36 : -.36)));
    }
    ctx.closePath();
    ctx.fillStyle = "#52efe937"; ctx.fill();
    stroke(ctx, CYAN, 1.25);
    ctx.beginPath();
    for (const dy of [-.52, .52]) {
      for (const dz of [-.36, .36]) {
        ctx.moveTo(u, v); ctx.lineTo(view.px(x + NOSE, y + dy), view.py(x + NOSE, y + dy, z + dz));
      }
    }
    stroke(ctx, "#8cfdfbc9", 1);
    ctx.beginPath(); ctx.arc(u, v, 4, 0, TAU);
    ctx.fillStyle = "#efffff"; ctx.fill(); stroke(ctx, "#14c7bd", 2);
  }

  // Software-only sampler: read a few hundred mesh vertices, never the decoded frame.
  const NX = 40, NY = 23;
  function sampleRelief(ctx, image, mesh) {
    ctx.drawImage(image, 0, 0, NX, NY);
    const data = ctx.getImageData(0, 0, NX, NY).data;
    const luma = i => (data[4 * i] + 2.6 * data[4 * i + 1] + .4 * data[4 * i + 2]) / 1020;
    for (let i = 0; i < NX * NY; ++i) {
      const l = luma(i % NX ? i - 1 : i), r = luma(i % NX === NX - 1 ? i : i + 1);
      const t = luma(i >= NX ? i - NX : i), b = luma(i + NX < NX * NY ? i + NX : i);
      const mean = (l + r + t + b) * .25, gradient = Math.hypot(r - l, b - t);
      const h = .54 * (mean - .35) + Math.min(.35, .55 * gradient + .85 * Math.abs(luma(i) - mean));
      const light = clamp((1 + 2.4 * (r - l) + 3 * (b - t)) / Math.hypot(1, 6 * gradient), .14, 1);
      const tint = clamp((data[4 * i] - data[4 * i + 1] - 25) / 115, 0, .82);
      const value = (.26 + mean + h * .5) * (.48 + light * .52);
      mesh[i].h = h;
      mesh[i].color = `rgb(${Math.round(value * (48 + 215 * tint))},${Math.round(value * (212 - 106 * tint))},${Math.round(value * (206 - 116 * tint))})`;
    }
  }

  function drawMesh(ctx, view, mesh, aspect, anchor, pulse) {
    for (let i = 0; i < mesh.length; ++i) {
      const x = (i % NX * 2 / (NX - 1) - 1) * aspect, y = Math.floor(i / NX) * 2 / (NY - 1) - 1;
      mesh[i].x = view.px(x, y); mesh[i].y = view.py(x, y, mesh[i].h);
    }
    for (let iy = 0; iy < NY - 1; ++iy) {
      const y = view.c < 0 ? NY - 2 - iy : iy;
      for (let ix = 0; ix < NX - 1; ++ix) {
        const x = view.s < 0 ? NX - 2 - ix : ix, i = y * NX + x;
        const a = mesh[i], b = mesh[i + 1], c = mesh[i + NX + 1], d = mesh[i + NX];
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.lineTo(c.x, c.y); ctx.lineTo(d.x, d.y);
        ctx.closePath(); ctx.fillStyle = a.color; ctx.fill();
        stroke(ctx, Math.floor(a.h * 10) !== Math.floor(c.h * 10) ? "#9cecee80" : "#409eac85", .65);
      }
    }
    if (!anchor) return;
    const h = mesh[Math.round(anchor.v * (NY - 1)) * NX + Math.round(anchor.u * (NX - 1))].h;
    const x = (anchor.u * 2 - 1) * aspect, y = anchor.v * 2 - 1;
    const u = view.px(x, y), v = view.py(x, y, h);
    ctx.beginPath(); ctx.ellipse(u, v, 9, 5, 0, 0, TAU); stroke(ctx, "#ff637c", 2);
    ctx.beginPath(); ctx.moveTo(u, v); ctx.lineTo(u, v - 39); stroke(ctx, "#ffbbab", 2);
    ctx.beginPath(); ctx.arc(u, v - 39, 6 + 5 * pulse, 0, TAU); stroke(ctx, "#ff637c", 1.5);
    ctx.beginPath(); ctx.arc(u, v - 39, 3, 0, TAU); ctx.fillStyle = "#fff9e5"; ctx.fill();
  }

  class LumenRenderer {
    constructor(canvas, resetButton, onInvalidate) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d", { alpha: false });
      this.rows = new Float32Array(LIMIT * 8);
      this.masks = new Uint32Array(48);
      // Keep the visible canvas usable if a WebView loses its WebGL context.
      this.surface = document.createElement("canvas");
      this.surface.addEventListener("webglcontextlost", event => {
        event.preventDefault();
        this.gpu = null;
        this.sampled = -Infinity;
        onInvalidate();
      });
      this.surface.addEventListener("webglcontextrestored", () => {
        this.gpu = setup(this.gl);
        this.frame = null;
        onInvalidate();
      });
      this.resetCamera();
      canvas.style.touchAction = "none";
      canvas.addEventListener("pointerdown", event => {
        if (event.button !== 0) return;
        canvas.setPointerCapture(event.pointerId);
        this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      });
      canvas.addEventListener("pointermove", event => {
        if (this.drag?.id !== event.pointerId) return;
        this.yaw += (event.clientX - this.drag.x) * .009;
        this.pitch = clamp(this.pitch + (event.clientY - this.drag.y) * .007, .12, 1.46);
        this.drag.x = event.clientX; this.drag.y = event.clientY;
        this.publishCamera();
        onInvalidate();
      });
      canvas.addEventListener("lostpointercapture", () => { this.drag = null; });
      canvas.addEventListener("wheel", event => {
        event.preventDefault();
        const dy = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1);
        this.zoom = clamp(this.zoom * Math.exp(-dy * .0015), .55, 3);
        this.publishCamera();
        onInvalidate();
      }, { passive: false });
      resetButton.addEventListener("click", () => { this.resetCamera(); onInvalidate(); });
    }

    publishCamera() {
      this.canvas.dataset.camera = [this.yaw, this.pitch, this.zoom].map(v => v.toFixed(3)).join(",");
    }

    resetCamera() {
      this.drag = null;
      this.yaw = 0; this.pitch = .47; this.zoom = 1;
      this.publishCamera();
    }

    clear() {
      this.resetCamera();
      this.frame = null;
      this.sampled = -Infinity;
      this.ctx.fillStyle = BG;
      this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    }

    init() {
      try {
        this.gl = this.surface.getContext("webgl2", { antialias: false, stencil: false });
      } catch (error) {
        // Some WebViews throw rather than returning null for a disabled context.
        this.gl = null;
      }
      this.gpu = this.gl && setup(this.gl);
    }

    relief(ctx, view, source, anchor) {
      const aspect = clamp(source.width / source.height, 1, 2.2);
      const u = Math.abs(view.c) * aspect + Math.abs(view.s);
      const v = view.a * (Math.abs(view.s) * aspect + Math.abs(view.c));
      view.fit(-u, u, -v - .62 * view.b, v + .22 * view.b);
      const target = anchor && { u: clamp(anchor.x / source.width, 0, 1), v: clamp(anchor.y / source.height, 0, 1) };
      const now = performance.now(), pulse = .5 + .5 * Math.sin(now * .006);
      if (!this.gpu) {
        if (!this.mesh) {
          this.mesh = Array.from({ length: NX * NY }, () => ({}));
          const sampler = document.createElement("canvas");
          resize(sampler, NX, NY);
          this.sampler = sampler.getContext("2d", { willReadFrequently: true });
        }
        if (this.sampled == null || this.sampled === -Infinity ||
            (now - this.sampled >= 100 && (source.frame == null || this.frame !== source.frame))) {
          sampleRelief(this.sampler, source.image, this.mesh);
          this.sampled = now;
          this.frame = source.frame;
        }
        drawMesh(ctx, view, this.mesh, aspect, target, pulse);
        if (source.lumen?.enabled) {
          const { u, v, tracking } = source.lumen;
          const h = this.mesh[Math.round(v * (NY - 1)) * NX + Math.round(u * (NX - 1))].h;
          const x = (2 * u - 1) * aspect, y = 2 * v - 1;
          const px = view.px(x, y), py = view.py(x, y, h);
          ctx.beginPath(); ctx.arc(px, py, 8, 0, TAU);
          ctx.moveTo(px - 15, py); ctx.lineTo(px + 15, py);
          ctx.moveTo(px, py - 15); ctx.lineTo(px, py + 15);
          stroke(ctx, "#00151dcc", 3.5);
          stroke(ctx, tracking ? "#72ffed" : "#a6b5c0", 1.5);
        }
        return;
      }
      const { gl, relief } = this.gpu;
      useCamera(gl, relief, view);
      if (source.frame == null || this.frame !== source.frame) {
        if (!this.thumb) {
          this.thumb = document.createElement("canvas");
          resize(this.thumb, COLS * 3, ROWS * 3);
        }
        this.thumb.getContext("2d").drawImage(source.image, 0, 0, this.thumb.width, this.thumb.height);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, this.thumb);
        this.frame = source.frame;
      }
      gl.uniform1f(relief.aspect, aspect);
      gl.uniform1i(relief.beacon, 0);
      gl.uniform1i(relief.reticle, 0);
      gl.enable(gl.DEPTH_TEST);
      gl.drawElements(gl.TRIANGLES, COLS * ROWS * 6, gl.UNSIGNED_SHORT, 0);
      gl.disable(gl.DEPTH_TEST);
      if (target) {
        gl.uniform1i(relief.beacon, 1);
        gl.uniform2f(relief.target, target.u, target.v);
        gl.uniform1f(relief.pulse, pulse);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      if (source.lumen?.enabled) {
        // Project through the same height sample and camera as the mesh.
        gl.uniform1i(relief.beacon, 1);
        gl.uniform1i(relief.reticle, 1);
        gl.uniform2f(relief.target, source.lumen.u, source.lumen.v);
        gl.uniform1f(relief.pulse, source.lumen.confidence);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }

    mosaic(ctx, grid, width, height) {
      // Drag rolls all 36 sectors into view. Depth increases to the right.
      const view = camera(.34, this.pitch, width, height, this.zoom);
      const h = 3 * view.a * view.s + Math.hypot(view.a * view.c, view.b);
      view.fit(-3.2, 3.2, -h, h);
      if (!this.gpu) {
        mosaicCanvas(ctx, view, grid, this.yaw);
        return;
      }
      const { gl, mosaic } = this.gpu;
      for (let i = 0; i < grid.length; ++i) {
        this.masks[i * 2] = grid[i] % 262144;
        this.masks[i * 2 + 1] = Math.floor(grid[i] / 262144);
      }
      useCamera(gl, mosaic, view);
      gl.uniform2uiv(mosaic["layers[0]"], this.masks);
      gl.uniform1f(mosaic.roll, this.yaw);
      gl.enable(gl.DEPTH_TEST);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, grid.length * 36);
      gl.disable(gl.DEPTH_TEST);
    }

    draw(source, anchor, points, mode) {
      if (this.gpu === undefined) this.init();
      if (this.gpu && this.gl.isContextLost()) this.gpu = null;
      const backend = this.gpu ? "webgl2" : "canvas2d";
      const { canvas, ctx, rows } = this;
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (width < 2 || height < 2) return backend;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      resize(canvas, Math.round(width * dpr), Math.round(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = BG; ctx.fillRect(0, 0, width, height);
      ctx.beginPath();
      for (let x = width / 2 % 24; x < width; x += 24) { ctx.moveTo(x, 0); ctx.lineTo(x, height); }
      for (let y = height / 2 % 24; y < height; y += 24) { ctx.moveTo(0, y); ctx.lineTo(width, y); }
      stroke(ctx, "#76c8d010", 1);
      if (mode === "map" && !source?.grid) mode = "both";
      const split = mode === "both" || mode === "map";
      const w = split ? width / 2 : width;
      if (split) {
        ctx.fillStyle = "#76c8d037"; ctx.fillRect(w, 9, 1, height - 18);
      }
      const gl = this.gpu?.gl;
      if (gl) {
        resize(this.surface, canvas.width, canvas.height);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.SCISSOR_TEST);
      }
      const pane = x => {
        ctx.save();
        ctx.translate(x, 0);
        ctx.beginPath(); ctx.rect(0, 0, w, height); ctx.clip();
      };
      const viewport = x => {
        const left = Math.round(x * dpr), size = Math.round((x + w) * dpr) - left;
        gl.viewport(left, 0, size, canvas.height);
        gl.scissor(left, 0, size, canvas.height);
      };
      if (mode !== "sweep" && mode !== "mosaic" && source?.image) {
        if (gl) viewport(0);
        else pane(0);
        this.relief(ctx, camera(this.yaw - .23, this.pitch, w, height, this.zoom), source, anchor);
        if (!gl) ctx.restore();
      }
      let sweep, n;
      if (mode === "map" || mode === "mosaic") {
        if (source?.grid) {
          if (gl) viewport(width - w);
          else pane(width - w);
          this.mosaic(ctx, source.grid, w, height);
          if (!gl) ctx.restore();
        } else {
          ctx.fillStyle = "#9aafb9";
          ctx.textAlign = "center";
          ctx.fillText("暂无拼图数据", width / 2, height / 2);
        }
      } else if (mode !== "relief" && points.length) {
        sweep = camera(this.yaw + .47, this.pitch, w, height, this.zoom);
        n = sweepRows(sweep, points, rows);
        if (gl && n > 1) {
          viewport(width - w);
          const tube = this.gpu.tube;
          useCamera(gl, tube, sweep);
          gl.uniform4fv(tube["rows[0]"], rows, 0, n * 8);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 98, n - 1);
        }
      }
      if (gl) {
        gl.disable(gl.SCISSOR_TEST);
        ctx.drawImage(this.surface, 0, 0, width, height);
      }
      if (sweep) {
        pane(width - w);
        drawProbe(ctx, sweep, rows, n, !gl);
        ctx.restore();
      }
      return backend;
    }
  }

  window.LumenRenderer = LumenRenderer;
})();
