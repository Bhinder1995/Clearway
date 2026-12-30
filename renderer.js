/**
 * ClearWay WebGL Renderer Module
 * - Isolated WebGL lifecycle, shader compilation diagnostics, context-loss recovery
 * - Fast native RGBA texSubImage2D uploads (zero per-frame texture reallocations)
 * - GPU renderer string helper for field diagnostics
 */
(function () {
  const UNIFORM_NAMES = [
    'uImg', 'uMap', 'uLut', 'uPx', 'uA', 'uDehaze', 'uNight', 'uStrength',
    'uGlareCut', 'uWarm', 'uExposure', 'uEdge', 'uEdgeColor',
    'uCmp', 'uCompareActive', 'uMirror'
  ];

  class ClearWayRenderer {
    constructor(canvas, onLost, onRestored) {
      this.canvas = canvas;
      this.gl = null;
      this.program = null;
      this.u = {};
      this.textures = [];
      this.contextLost = false;
      this.texImgW = 0;
      this.texImgH = 0;
      this.mapsReady = false;
      this.gpuName = 'Unknown GPU';
      this.onLost = onLost || null;
      this.onRestored = onRestored || null;

      canvas.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        this.contextLost = true;
        if (this.onLost) this.onLost();
      });

      canvas.addEventListener('webglcontextrestored', () => {
        this.gl = null;
        if (this.init()) {
          if (this.onRestored) this.onRestored();
        }
      });
    }

    _compile(type, src) {
      const gl = this.gl;
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(s);
        gl.deleteShader(s);
        throw new Error('Shader compile failed: ' + log);
      }
      return s;
    }

    init() {
      if (this.gl && !this.contextLost) return true;
      const gl = this.canvas.getContext('webgl', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
        powerPreference: 'high-performance'
      });
      if (!gl) return false;
      this.gl = gl;

      try {
        const vs = this._compile(gl.VERTEX_SHADER, window.ClearWayShaders.VS);
        const fs = this._compile(gl.FRAGMENT_SHADER, window.ClearWayShaders.FS);
        const prog = gl.createProgram();
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
          throw new Error('Program link failed: ' + gl.getProgramInfoLog(prog));
        }
        gl.useProgram(prog);
        this.program = prog;

        // Single fullscreen triangle covers clip space cleanly
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        const posLoc = gl.getAttribLocation(prog, 'aPos');
        gl.enableVertexAttribArray(posLoc);
        gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

        this.u = {};
        for (const name of UNIFORM_NAMES) {
          this.u[name] = gl.getUniformLocation(prog, name);
        }

        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);

        this.textures = [];
        for (let i = 0; i < 3; i++) {
          const tex = gl.createTexture();
          gl.activeTexture(gl.TEXTURE0 + i);
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          this.textures.push(tex);
        }

        gl.uniform1i(this.u.uImg, 0);
        gl.uniform1i(this.u.uMap, 1);
        gl.uniform1i(this.u.uLut, 2);

        // Read unmasked GPU string for diagnostics (optional extension)
        try {
          const dbg = gl.getExtension('WEBGL_debug_renderer_info');
          this.gpuName = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER));
        } catch {
          this.gpuName = 'WebGL GPU';
        }

        this.texImgW = 0;
        this.texImgH = 0;
        this.mapsReady = false;
        this.contextLost = false;
        return true;
      } catch (err) {
        console.error(err);
        this.gl = null;
        return false;
      }
    }

    isReady() {
      return !!(this.gl && !this.contextLost);
    }

    ensureSize(w, h) {
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
        if (this.gl) this.gl.viewport(0, 0, w, h);
        return true;
      }
      return false;
    }

    uploadMaps(engine) {
      const gl = this.gl;
      if (!gl || this.contextLost) return;
      gl.activeTexture(gl.TEXTURE1);
      if (!this.mapsReady) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, engine.W, engine.H, 0, gl.RGBA, gl.UNSIGNED_BYTE, engine.map);
        gl.activeTexture(gl.TEXTURE2);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, 256, 16, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, engine.lut);
        this.mapsReady = true;
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, engine.W, engine.H, gl.RGBA, gl.UNSIGNED_BYTE, engine.map);
        gl.activeTexture(gl.TEXTURE2);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 16, gl.LUMINANCE, gl.UNSIGNED_BYTE, engine.lut);
      }
    }

    uploadSource(src, w, h) {
      const gl = this.gl;
      if (!gl || this.contextLost) return;
      gl.activeTexture(gl.TEXTURE0);
      if (this.texImgW !== w || this.texImgH !== h) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
        this.texImgW = w;
        this.texImgH = h;
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, src);
      }
    }

    draw(params) {
      const gl = this.gl;
      if (!gl || this.contextLost) return;
      const u = this.u;
      gl.uniform2f(u.uPx, 1 / params.w, 1 / params.h);
      gl.uniform3fv(u.uA, params.A);
      gl.uniform1f(u.uDehaze, params.dehaze);
      gl.uniform1f(u.uNight, params.night);
      gl.uniform1f(u.uStrength, params.strength);
      gl.uniform1f(u.uGlareCut, params.glareCut);
      gl.uniform1f(u.uWarm, params.warm);
      gl.uniform1f(u.uExposure, params.exposure);
      gl.uniform1f(u.uEdge, params.edge);
      gl.uniform3f(u.uEdgeColor, params.edgeColor[0], params.edgeColor[1], params.edgeColor[2]);
      gl.uniform1f(u.uCmp, params.cmp);
      gl.uniform1f(u.uCompareActive, params.cmp > 0.002 && params.cmp < 0.998 ? 1.0 : 0.0);
      gl.uniform1f(u.uMirror, params.mirror ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    redrawSplitOnly(cmpNorm, edgeColor) {
      const gl = this.gl;
      if (!gl || this.contextLost) return;
      gl.uniform1f(this.u.uCmp, cmpNorm);
      gl.uniform1f(this.u.uCompareActive, cmpNorm > 0.002 && cmpNorm < 0.998 ? 1.0 : 0.0);
      gl.uniform3f(this.u.uEdgeColor, edgeColor[0], edgeColor[1], edgeColor[2]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }

  window.ClearWayRenderer = ClearWayRenderer;
})();
