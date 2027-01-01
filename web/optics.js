// Two bounded fragment passes on a transparent surface behind the vector HUD.
(() => {
  "use strict";
  const vertex = `#version 300 es
    out vec2 uv;
    void main() {
      vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
      uv = vec2(p.x, 1.0 - p.y);
      gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    }`;
  const fragment = `#version 300 es
    precision highp float;
    in vec2 uv;
    uniform sampler2D image;
    uniform bool lens;
    uniform vec4 region;
    uniform float phase;
    out vec4 color;

    // Local display only. The native VDI uses the source frame and the lesion contour.
    float darkRidge(vec2 st, float sigma) {
      vec2 stepPx = sigma / vec2(textureSize(image, 0));
      vec3 h = vec3(0.0);
      // Sample the Gaussian derivatives on a 5x5 grid at scale sigma.
      for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
          vec2 p = vec2(float(x), float(y));
          float g = exp(-0.5 * dot(p,p)) / 6.168924;
          float v = texture(image, st + p * stepPx).g * 255.0;
          h += g * v * vec3(p.x*p.x - .924312, p.x*p.y, p.y*p.y - .924312);
        }
      }
      float t = .5 * (h.x + h.z);
      if (t <= 0.0) return 0.0;
      float r = length(vec2(.5 * (h.x - h.z), h.y));
      float ratio = (t-r) / max(t+r, .00001);
      return exp(-2.0 * ratio * ratio) * (1.0 - exp(-(t*t + r*r) / 64.0));
    }
    void main() {
      vec2 p = uv - 0.5;
      if (lens) {
        if (dot(p,p) > 0.25) discard;
        vec2 st = region.xy + p * region.zw;
        if (any(lessThan(st,vec2(0))) || any(greaterThan(st,vec2(1)))) {
          color = vec4(.024,.075,.106,1.0);
          return;
        }
        vec2 gb = texture(image,st).gb;
        color = vec4(dot(gb,vec2(.74,.26)) * .62,
          gb.x * 1.42 - .42 * 64.0 / 255.0,
          dot(gb,vec2(.38,.62)) * 1.34 - .34 * 58.0 / 255.0,1.0);
        float ridge = max(darkRidge(st, 1.0), max(darkRidge(st, 2.0), darkRidge(st, 3.0)));
        color.rgb *= 1.0 - .5 * ridge;
      } else {
        vec2 q = mat2(region.x,-region.y,region.y,region.x) * p;
        float r = length(q * region.zw);
        float level = clamp(floor((r - 1.0) / .29 + .5),0.0,4.0);
        float band = abs(r - 1.0 - level * .29 - sin(phase + level * .5) * .035);
        float edge = 1.0 - smoothstep(0.0,max(.002,fwidth(r)),band);
        vec3 tint = mix(vec3(1,.66,.36),vec3(.26,.90,.75),smoothstep(0.0,1.2,r));
        tint = mix(tint,vec3(.23,.79,1),smoothstep(1.2,2.45,r));
        float a = .20 * (1.0 - smoothstep(.1,2.45,r)) + edge * (.52 - level * .07);
        color = vec4(tint * a,a);
      }
    }`;

  function compile(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    return shader;
  }

  window.OpticalFilters = class {
    constructor(canvas, invalidate) {
      this.canvas = canvas;
      try {
        this.gl = canvas.getContext("webgl2", { antialias: false, depth: false, alpha: true });
      } catch {
        // Disabled contexts may throw in embedded browsers.
        this.gl = null;
      }
      canvas.addEventListener("webglcontextlost", event => {
        event.preventDefault(); this.program = null; invalidate();
      });
      canvas.addEventListener("webglcontextrestored", () => { this.setup(); invalidate(); });
      if (this.gl) this.setup();
    }

    setup() {
      const gl = this.gl, program = gl.createProgram();
      for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const shader = compile(gl, type, source);
        gl.attachShader(program, shader);
        gl.deleteShader(shader);
      }
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        gl.deleteProgram(program);
        return;
      }
      this.program = program;
      gl.useProgram(program);
      this.region = gl.getUniformLocation(program, "region");
      this.lens = gl.getUniformLocation(program, "lens");
      this.phase = gl.getUniformLocation(program, "phase");
      gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      // Heat may be the first pass; the sampler must already be complete.
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      this.frame = null;
    }

    begin(source) {
      const gl = this.gl, c = this.canvas;
      c.hidden = !this.program || !source;
      if (c.hidden) return false;
      if (c.width !== source.canvas.width) c.width = source.canvas.width;
      if (c.height !== source.canvas.height) c.height = source.canvas.height;
      gl.disable(gl.SCISSOR_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const { x, y, dpr, width, height, scale } = source;
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(Math.round(x*dpr), Math.round(y*dpr), Math.round(width*scale*dpr), Math.round(height*scale*dpr));
      return true;
    }

    paint(cx, cy, size, dpr) {
      const gl = this.gl, side = Math.round(size * dpr);
      gl.viewport(Math.round(cx*dpr - side/2), Math.round(this.canvas.height - cy*dpr - side/2), side, side);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    contours(cx, cy, rx, ry, angle, time, dpr) {
      const gl = this.gl, size = 5 * Math.max(rx, ry);
      // Rotate before normalizing the ellipse axes.
      gl.uniform1i(this.lens, 0);
      gl.uniform1f(this.phase, time / 490);
      gl.uniform4f(this.region, Math.cos(angle), Math.sin(angle), size/rx, size/ry);
      this.paint(cx, cy, size, dpr);
    }

    loupe(source, sx, sy, side, x, y, diameter) {
      const gl = this.gl;
      if (this.frame !== source.frame) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source.image);
        this.frame = source.frame;
      }
      gl.uniform1i(this.lens, 1);
      gl.uniform4f(this.region, sx/source.width, sy/source.height, side/source.width, side/source.height);
      this.paint(x, y, diameter, source.dpr);
    }
  };
})();
