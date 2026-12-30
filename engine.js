/**
 * ClearWay Vision Engine & Built-in Synthetic Demo Renderer
 * - Zero-allocation pooled TypedArrays (no per-frame GC spikes)
 * - Histogram quantile atmospheric light estimator (resists headlight skew)
 * - Fast integral-image box filter for Guided Filter transmission map
 * - 4x4 Temporal CLAHE LUT + Glare & Haze Telemetry
 * - Animated Foggy Highway & Night Glare synthetic demo generators
 */
(function () {
  const W = 128;
  const H = 72;
  const N = W * H;

  class ClearWayEngine {
    constructor() {
      this.W = W;
      this.H = H;
      this.N = N;

      this.sampleCanvas = document.createElement('canvas');
      this.sampleCanvas.width = W;
      this.sampleCanvas.height = H;
      this.sampleCtx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });

      // Pre-allocated scratch buffers (zero GC churn)
      this.Y = new Float32Array(N);
      this.minRGB = new Float32Array(N);
      this.dark = new Float32Array(N);
      this.trans = new Float32Array(N);
      this.glowSrc = new Float32Array(N);
      this.IpSrc = new Float32Array(N);
      this.IISrc = new Float32Array(N);

      this.mI = new Float32Array(N);
      this.mp = new Float32Array(N);
      this.Ip = new Float32Array(N);
      this.II = new Float32Array(N);
      this.a = new Float32Array(N);
      this.b = new Float32Array(N);
      this.ma = new Float32Array(N);
      this.mb = new Float32Array(N);
      this.glow = new Float32Array(N);

      this.integral = new Float32Array((W + 1) * (H + 1));
      this.dkHist = new Uint32Array(64);
      this.tileHist = new Float32Array(256);

      // Output textures
      this.map = new Uint8Array(N * 4);
      this.lut = new Uint8Array(256 * 16);

      this.resetState();
    }

    resetState() {
      this.A = [0.78, 0.80, 0.82];
      this.light = 0.45;
      this.haze = 0;
      this.glare = 0;
      this.glareAlert = false;
      this.contrast = 0.3;
      this.nightTarget = 0;  // 0 = Day, 1 = Night
      this.dehazeTarget = 1; // 0 = Clear, 1 = Dehaze active
      this.nightBlend = 0;   // Smoothly animated 0..1
      this.dehazeBlend = 1;  // Smoothly animated 0..1
      this.modeTarget = 0;   // 0 = Fog, 1 = Night, 2 = Night Fog
      this.isNightFog = false;
      this.vehicleAhead = false;
      this.vehicleHits = 0;
      this.vehicleScore = 0;
      this.autoReason = 'Analyzing';
      this.lutSeeded = false;
      this.visibility = { label: 'Good', detail: 'Clear View', level: 0 };
      this.visMeters = 500;
      this.visMetersLabel = 'Good';
      this.lut.fill(0);
    }

    /**
     * Check if current GPS speed is unsafe for estimated fog/visibility range.
     */
    checkSpeedWarning(speedKmh) {
      if (speedKmh === null || !Number.isFinite(speedKmh)) return null;
      if (this.visMeters <= 70 && speedKmh > 35) return 'SLOW DOWN';
      if (this.visMeters <= 140 && speedKmh > 55) return 'SLOW DOWN';
      if (this.visMeters <= 250 && speedKmh > 75) return 'SLOW DOWN';
      return null;
    }

    /**
     * Automatic driving-mode tuning profile based on live optical conditions.
     * Tuned for maximum real-world road, lane, and silhouette clarity in every mode.
     */
    getAutoTuning() {
      const h = this.haze;
      const g = this.glare;
      if (this.isNightFog || this.modeTarget === 2) {
        return {
          strength: Math.round(74 + Math.min(18, h * 22)),
          glareCut: Math.round(74 + Math.min(18, g * 24)),
          warm: Math.round(20 + Math.min(16, h * 18)),
          exposure: this.light < 0.12 ? 18 : this.light < 0.18 ? 10 : 4,
          edge: 0
        };
      }
      if (this.nightTarget === 1) {
        return {
          strength: Math.round(76 + Math.min(16, (0.28 - Math.min(0.28, this.light)) * 60)),
          glareCut: Math.round(64 + Math.min(24, g * 26)),
          warm: 12,
          exposure: this.light < 0.09 ? 22 : this.light < 0.15 ? 14 : 6,
          edge: 0
        };
      }
      return {
        strength: Math.round(54 + Math.min(42, h * 58)),
        glareCut: Math.round(35 + Math.min(38, g * 48)),
        warm: h > 0.45 ? 18 : 8,
        exposure: 0,
        edge: 0
      };
    }

    boxFilter(src, dst, r) {
      const I = this.integral;
      const stride = W + 1;
      for (let y = 0; y < H; y++) {
        let rowSum = 0;
        const srcRow = y * W;
        const curRow = (y + 1) * stride;
        const prevRow = y * stride;
        for (let x = 0; x < W; x++) {
          rowSum += src[srcRow + x];
          I[curRow + x + 1] = I[prevRow + x + 1] + rowSum;
        }
      }
      for (let y = 0; y < H; y++) {
        const y0 = y > r ? y - r : 0;
        const y1 = y + r + 1 < H ? y + r + 1 : H;
        const dy = y1 - y0;
        const rowOut = y * W;
        const rowA = y1 * stride;
        const rowB = y0 * stride;
        for (let x = 0; x < W; x++) {
          const x0 = x > r ? x - r : 0;
          const x1 = x + r + 1 < W ? x + r + 1 : W;
          const area = dy * (x1 - x0);
          dst[rowOut + x] = (I[rowA + x1] - I[rowB + x1] - I[rowA + x0] + I[rowB + x0]) / area;
        }
      }
    }

    /**
     * Analyse current video/image/canvas frame and update map + CLAHE LUT buffers.
     * @param {HTMLVideoElement|HTMLImageElement|HTMLCanvasElement} src
     * @param {'a'|'0'|'1'|'2'} selectedMode - 'a' Auto, '0' Fog, '1' Night, '2' Night Fog
     * @param {number} dt - seconds elapsed since last frame
     */
    analyse(src, selectedMode, dt) {
      this.sampleCtx.drawImage(src, 0, 0, W, H);
      const data = this.sampleCtx.getImageData(0, 0, W, H).data;

      const Y = this.Y;
      const minRGB = this.minRGB;
      const glowSrc = this.glowSrc;
      let lumSum = 0;
      let lumSqSum = 0;
      let brightPixels = 0;
      let extremePixels = 0;
      let darkPixels = 0;
      let tailRedCount = 0;
      let tailRedLeft = 0;
      let tailRedRight = 0;

      // Center road corridor bounds for best-effort red taillight cluster detection
      const xMin = (W * 0.24) | 0;
      const xMax = (W * 0.76) | 0;
      const xMid = (W * 0.50) | 0;
      const yMin = (H * 0.36) | 0;
      const yMax = (H * 0.84) | 0;

      for (let i = 0; i < N; i++) {
        const p = i * 4;
        const r = data[p] / 255;
        const g = data[p + 1] / 255;
        const b = data[p + 2] / 255;
        const y = 0.299 * r + 0.587 * g + 0.114 * b;
        Y[i] = y;
        if (y < 0.09) darkPixels++;
        minRGB[i] = r < g ? (r < b ? r : b) : (g < b ? g : b);
        lumSum += y;
        lumSqSum += y * y;

        // Detect intense red brake/taillight pixels ahead inside the driving corridor
        if (r > 0.54 && r - Math.max(g, b) > 0.26) {
          const px = i % W;
          const py = (i / W) | 0;
          if (px >= xMin && px <= xMax && py >= yMin && py <= yMax) {
            tailRedCount++;
            if (px < xMid) tailRedLeft++;
            else tailRedRight++;
          }
        }

        // Localized glare energy map (higher threshold so uniform foggy sky isn't treated as glare)
        if (y > 0.84) {
          glowSrc[i] = (y - 0.84) / 0.16;
          brightPixels++;
          if (y > 0.94) extremePixels++;
        } else {
          glowSrc[i] = 0;
        }
      }

      const avgLum = lumSum / N;
      const variance = Math.max(0, lumSqSum / N - avgLum * avgLum);
      const stdDev = Math.sqrt(variance);

      // Seed ambient metrics immediately on first frame of a source (prevents slow transition lag)
      if (!this.lutSeeded) {
        this.contrast = stdDev;
        this.light = avgLum;
      } else {
        this.contrast += (stdDev - this.contrast) * 0.25;
        this.light += (avgLum - this.light) * 0.2;
      }
      // Measure specular glare ratio; suppress false alarms in bright overcast/foggy daylight
      const brightRatio = brightPixels / N;
      const extremeRatio = extremePixels / N;
      const isDayFog = avgLum > 0.56;
      const rawGlare = isDayFog
        ? Math.min(0.32, (brightRatio * 1.4 + extremeRatio * 2.8) * 0.65)
        : Math.min(1, brightRatio * 5.2 + extremeRatio * 18.0);
      // Fast-attack / smooth-release glare EMA (catches sudden high-beams immediately without pumping)
      const glareAlpha = rawGlare > this.glare ? 0.55 : 0.18;
      this.glare += (rawGlare - this.glare) * (this.lutSeeded ? glareAlpha : 1.0);
      this.glareAlert = !isDayFog && (this.glare > 0.36 || extremeRatio > 0.012);

      // Debounced taillight-based VEHICLE AHEAD cue (rejects giant full-frame red wash & tiny specks)
      const corridorArea = (xMax - xMin) * (yMax - yMin);
      const redRatio = tailRedCount / Math.max(1, corridorArea);
      this.vehicleScore = Math.min(1, redRatio * 90);
      const isPairOrStrongCluster =
        (tailRedLeft >= 6 && tailRedRight >= 6) || tailRedCount >= 22;
      const notFullRedWash = redRatio < 0.22;
      if (isPairOrStrongCluster && notFullRedWash) {
        this.vehicleHits = Math.min(4, this.vehicleHits + 1);
      } else {
        this.vehicleHits = Math.max(0, this.vehicleHits - 1);
      }
      this.vehicleAhead = this.vehicleHits >= 2;

      // Dark channel (5x5 minimum filter) + 64-bin histogram for outlier-safe airlight
      const dark = this.dark;
      const dkHist = this.dkHist;
      dkHist.fill(0);

      for (let y = 0; y < H; y++) {
        const j0 = y > 2 ? y - 2 : 0;
        const j1 = y + 2 < H ? y + 2 : H - 1;
        for (let x = 0; x < W; x++) {
          const i0 = x > 2 ? x - 2 : 0;
          const i1 = x + 2 < W ? x + 2 : W - 1;
          let m = 1;
          for (let j = j0; j <= j1; j++) {
            const row = j * W;
            for (let i = i0; i <= i1; i++) {
              const v = minRGB[row + i];
              if (v < m) m = v;
            }
          }
          dark[y * W + x] = m;
          const bin = Math.min(63, (m * 63) | 0);
          dkHist[bin]++;
        }
      }

      // Estimate diffuse atmospheric light from 92nd..98.5th percentile band
      // (ignores top 1.5% specular headlight / streetlamp spikes)
      const lowRank = Math.floor(N * 0.92);
      const highRank = Math.floor(N * 0.985);
      let acc = 0;
      let binLo = 0;
      let binHi = 63;
      for (let bi = 0; bi < 64; bi++) {
        acc += dkHist[bi];
        if (acc >= lowRank && binLo === 0) binLo = bi;
        if (acc >= highRank) { binHi = bi; break; }
      }
      const dLo = binLo / 63;
      const dHi = Math.max(dLo + 0.02, binHi / 63);

      let aR = 0, aG = 0, aB = 0, aCnt = 0;
      for (let i = 0; i < N; i++) {
        const dv = dark[i];
        if (dv >= dLo && dv <= dHi) {
          const p = i * 4;
          aR += data[p];
          aG += data[p + 1];
          aB += data[p + 2];
          aCnt++;
        }
      }

      if (aCnt > 8) {
        const inv = 1 / (aCnt * 255);
        // Allow a dimmer airlight floor at night so winter night fog dehazes without crushing shadows
        const aMin = this.light < 0.32 ? 0.18 : 0.42;
        const aMax = this.light < 0.32 ? 0.84 : 0.95;
        const tR = Math.min(aMax, Math.max(aMin, aR * inv));
        const tG = Math.min(aMax, Math.max(aMin, aG * inv));
        const tB = Math.min(aMax, Math.max(aMin, aB * inv));
        if (!this.lutSeeded) {
          this.A[0] = tR;
          this.A[1] = tG;
          this.A[2] = tB;
        } else {
          this.A[0] += (tR - this.A[0]) * 0.14;
          this.A[1] += (tG - this.A[1]) * 0.14;
          this.A[2] += (tB - this.A[2]) * 0.14;
        }
      }

      const al = (this.A[0] + this.A[1] + this.A[2]) / 3;
      const hazeDenom = Math.max(al, 0.32);
      const trans = this.trans;
      const IpSrc = this.IpSrc;
      const IISrc = this.IISrc;
      let hazeSum = 0;
      let darkSum = 0;

      for (let i = 0; i < N; i++) {
        const dv = dark[i];
        darkSum += dv;
        const q = Math.min(1, dv / hazeDenom);
        hazeSum += q;
        const tr = 1 - 0.88 * q;
        trans[i] = tr;
        const yv = Y[i];
        IpSrc[i] = yv * tr;
        IISrc[i] = yv * yv;
      }

      const avgDark = darkSum / N;
      this.darkFrac = darkPixels / N;
      const rawHaze = Math.max(0, Math.min(1, hazeSum / N));
      if (!this.lutSeeded) this.haze = rawHaze;
      else this.haze += (rawHaze - this.haze) * 0.25;

      // Determine orthogonal Night & Dehaze targets (supports Day Fog, Clear Night, and Winter Night Fog!)
      if (selectedMode === 'a') {
        const nightThreshold = this.nightTarget ? 0.34 : 0.27;
        this.nightTarget = this.light < nightThreshold ? 1 : 0;

        if (this.nightTarget === 1) {
          const darkFrac = this.darkFrac || 0;
          const nightFogDetected =
            (avgDark >= 0.14 && darkFrac < 0.18) ||
            (avgDark >= 0.11 && darkFrac < 0.10 && this.haze > 0.42);
          this.dehazeTarget = nightFogDetected ? 1 : 0;
          this.isNightFog = nightFogDetected;

          if (nightFogDetected) {
            this.modeTarget = 2; // Night Fog
            this.autoReason = this.glareAlert ? 'Night fog / glare' : 'Winter night fog';
          } else {
            this.modeTarget = 1; // Night
            this.autoReason = this.glareAlert ? 'Clear night / glare' : 'Clear night';
          }
        } else {
          this.dehazeTarget = 1;
          this.isNightFog = false;
          this.modeTarget = 0; // Fog
          if (this.haze > 0.58) this.autoReason = 'Dense haze detected';
          else if (this.haze > 0.32) this.autoReason = 'Mist / haze active';
          else this.autoReason = 'Daylight clarity';
        }
      } else if (selectedMode === '2') {
        this.nightTarget = 1;
        this.dehazeTarget = 1;
        this.isNightFog = true;
        this.modeTarget = 2;
        this.autoReason = this.glareAlert ? 'Manual Night Fog / glare' : 'Manual Night Fog';
      } else if (selectedMode === '1') {
        this.nightTarget = 1;
        this.dehazeTarget = 0;
        this.isNightFog = false;
        this.modeTarget = 1;
        this.autoReason = 'Manual Night';
      } else {
        this.nightTarget = 0;
        this.dehazeTarget = 1;
        this.isNightFog = false;
        this.modeTarget = 0;
        this.autoReason = 'Manual Fog';
      }

      // Smooth orthogonal crossfade (instant seed on first frame of a new source)
      const blendRate = this.lutSeeded ? Math.min(1, Math.max(0.08, (dt || 0.05) * 4.0)) : 1.0;
      this.nightBlend += (this.nightTarget - this.nightBlend) * blendRate;
      this.dehazeBlend += (this.dehazeTarget - this.dehazeBlend) * blendRate;
      if (Math.abs(this.nightTarget - this.nightBlend) < 0.004) this.nightBlend = this.nightTarget;
      if (Math.abs(this.dehazeTarget - this.dehazeBlend) < 0.004) this.dehazeBlend = this.dehazeTarget;

      // Relative visibility category for drivers (no false metre precision) + internal range estimate for warnings.
      // Dark pixels alone are NOT fog: on clear dark nights use higher haze thresholds.
      let rawMeters = 550;
      if (this.nightTarget === 1 && !this.isNightFog && this.modeTarget !== 2) {
        if (this.haze > 0.52) {
          this.visibility = { label: 'Low', detail: 'Hazy Night', level: 2 };
          rawMeters = 140;
        } else if (this.haze > 0.38) {
          this.visibility = { label: 'Medium', detail: 'Light Haze', level: 1 };
          rawMeters = 260;
        } else {
          this.visibility = { label: 'Good', detail: 'Clear Night', level: 0 };
          rawMeters = 450;
        }
      } else if (this.isNightFog || this.modeTarget === 2) {
        if (this.haze > 0.52) {
          this.visibility = { label: 'Very Low', detail: 'Dense Night Fog', level: 3 };
          rawMeters = Math.max(15, 70 - (this.haze - 0.52) * 120);
        } else {
          this.visibility = { label: 'Low', detail: 'Night Fog', level: 2 };
          rawMeters = 155 - this.haze * 165;
        }
      } else if (this.haze > 0.62) {
        this.visibility = { label: 'Very Low', detail: 'Dense Fog', level: 3 };
        rawMeters = Math.max(20, 85 - (this.haze - 0.62) * 175);
      } else if (this.haze > 0.42) {
        this.visibility = { label: 'Low', detail: 'Moderate Fog', level: 2 };
        rawMeters = 185 - (this.haze - 0.42) * 520;
      } else if (this.haze > 0.24) {
        this.visibility = { label: 'Medium', detail: 'Light Mist', level: 1 };
        rawMeters = 420 - (this.haze - 0.24) * 1250;
      } else {
        this.visibility = { label: 'Good', detail: 'Clear View', level: 0 };
        rawMeters = 600;
      }
      rawMeters = Math.max(15, Math.min(600, rawMeters));
      if (!this.lutSeeded) this.visMeters = rawMeters;
      else this.visMeters += (rawMeters - this.visMeters) * 0.18;

      this.visMetersLabel = this.visibility.label;

      // Guided filter linear coefficients (zero allocations)
      this.boxFilter(Y, this.mI, 8);
      this.boxFilter(trans, this.mp, 8);
      this.boxFilter(IpSrc, this.Ip, 8);
      this.boxFilter(IISrc, this.II, 8);

      const mI = this.mI, mp = this.mp, Ip = this.Ip, II = this.II;
      const a = this.a, b = this.b;
      for (let i = 0; i < N; i++) {
        const cov = Ip[i] - mI[i] * mp[i];
        const vr = II[i] - mI[i] * mI[i] + 0.0025;
        const ai = Math.max(-2, Math.min(2, cov / vr));
        a[i] = ai;
        b[i] = Math.max(-2, Math.min(2, mp[i] - ai * mI[i]));
      }

      this.boxFilter(a, this.ma, 8);
      this.boxFilter(b, this.mb, 8);
      this.boxFilter(glowSrc, this.glow, 6);

      const map = this.map;
      const ma = this.ma, mb = this.mb, glow = this.glow;
      for (let i = 0; i < N; i++) {
        const p = i * 4;
        const va = (ma[i] + 2) * 63.75;
        const vb = (mb[i] + 2) * 63.75;
        const vg = glow[i] * 255;
        map[p] = va < 0 ? 0 : va > 255 ? 255 : va;
        map[p + 1] = vb < 0 ? 0 : vb > 255 ? 255 : vb;
        map[p + 2] = vg < 0 ? 0 : vg > 255 ? 255 : vg;
        map[p + 3] = 255;
      }

      // 4x4 CLAHE Lookup Table with temporal smoothing
      const tileHist = this.tileHist;
      const lut = this.lut;
      const clipLimit = 6;
      const tilePixels = 32 * 18;
      const smooth = this.lutSeeded ? 0.34 : 1.0;

      for (let t = 0; t < 16; t++) {
        tileHist.fill(0);
        const x0 = (t & 3) * 32;
        const y0 = (t >> 2) * 18;
        let validPixels = 0;
        for (let y = y0; y < y0 + 18; y++) {
          const row = y * W;
          for (let x = x0; x < x0 + 32; x++) {
            const yv = Y[row + x];
            // Exclude blown headlight cores at night so passing beams don't pump surrounding tile exposure
            if (this.nightTarget === 1 && yv > 0.92) continue;
            const bin = Math.min(255, (yv * 255) | 0);
            tileHist[bin]++;
            validPixels++;
          }
        }
        const denom = Math.max(1, validPixels);
        let excess = 0;
        for (let i = 0; i < 256; i++) {
          if (tileHist[i] > clipLimit) {
            excess += tileHist[i] - clipLimit;
            tileHist[i] = clipLimit;
          }
        }
        const redist = excess / 256;
        let cdf = 0;
        const base = t * 256;
        for (let i = 0; i < 256; i++) {
          cdf += tileHist[i] + redist;
          const target = Math.min(255, (cdf / denom) * 255);
          lut[base + i] += (target - lut[base + i]) * smooth;
        }
      }
      this.lutSeeded = true;
    }
  }

  /**
   * Procedural animated driving scenes for instant before/after testing
   * without needing a physical foggy road or sample video.
   */
  class ClearWayDemo {
    constructor(width = 960, height = 540) {
      this.canvas = document.createElement('canvas');
      this.canvas.width = width;
      this.canvas.height = height;
      this.ctx = this.canvas.getContext('2d');
      this.mode = 'fog'; // 'fog' | 'night'
      this.t = 0;
    }

    setMode(mode) {
      if (mode === 'nightfog') this.mode = 'nightfog';
      else if (mode === 'night') this.mode = 'night';
      else this.mode = 'fog';
    }

    render(dt) {
      this.t += dt;
      if (this.mode === 'nightfog') this.renderNightFog();
      else if (this.mode === 'night') this.renderNight();
      else this.renderFog();
      return this.canvas;
    }

    renderFog() {
      const ctx = this.ctx;
      const w = this.canvas.width;
      const h = this.canvas.height;
      const hy = h * 0.47;
      const vx = w * 0.5 + Math.sin(this.t * 0.35) * 18;

      // Soft multi-stop dawn fog sky
      const sky = ctx.createLinearGradient(0, 0, 0, hy + 20);
      sky.addColorStop(0, '#7e93a6');
      sky.addColorStop(0.45, '#b2c2ce');
      sky.addColorStop(0.82, '#d5dfe6');
      sky.addColorStop(1, '#e1e7eb');
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, w, hy + 20);

      // Diffused low morning sun glow
      const sun = ctx.createRadialGradient(vx - 150, hy * 0.54, 10, vx - 150, hy * 0.54, 240);
      sun.addColorStop(0, 'rgba(255,248,232,0.72)');
      sun.addColorStop(0.4, 'rgba(242,238,228,0.28)');
      sun.addColorStop(1, 'rgba(220,228,233,0)');
      ctx.fillStyle = sun;
      ctx.fillRect(0, 0, w, hy + 20);

      // Layered distant ridges (atmospheric perspective)
      ctx.fillStyle = '#aebdc7';
      ctx.beginPath();
      ctx.moveTo(0, hy + 2);
      for (let x = 0; x <= w; x += 40) {
        ctx.lineTo(x, hy - 26 - Math.sin(x * 0.006 + 0.4) * 28 - Math.cos(x * 0.015) * 12);
      }
      ctx.lineTo(w, hy + 2);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = '#92a4ad';
      ctx.beginPath();
      ctx.moveTo(0, hy + 2);
      for (let x = 0; x <= w; x += 36) {
        ctx.lineTo(x, hy - 12 - Math.sin(x * 0.011 + 2.1) * 14 - Math.cos(x * 0.025) * 7);
      }
      ctx.lineTo(w, hy + 2);
      ctx.closePath();
      ctx.fill();

      // Misty fields flanking highway
      const fields = ctx.createLinearGradient(0, hy, 0, h);
      fields.addColorStop(0, '#c8d2d8');
      fields.addColorStop(0.18, '#8d9ba0');
      fields.addColorStop(0.55, '#596763');
      fields.addColorStop(1, '#39463e');
      ctx.fillStyle = fields;
      ctx.fillRect(0, hy, w, h - hy);

      // Gravel shoulders + main asphalt highway
      ctx.fillStyle = '#6f777a';
      ctx.beginPath();
      ctx.moveTo(vx - 38, hy);
      ctx.lineTo(vx + 38, hy);
      ctx.lineTo(w * 1.06, h);
      ctx.lineTo(-w * 0.06, h);
      ctx.closePath();
      ctx.fill();

      const road = ctx.createLinearGradient(0, hy, 0, h);
      road.addColorStop(0, '#b9c3c8');
      road.addColorStop(0.22, '#6f787e');
      road.addColorStop(0.65, '#3b4248');
      road.addColorStop(1, '#252b30');
      ctx.fillStyle = road;
      ctx.beginPath();
      ctx.moveTo(vx - 26, hy);
      ctx.lineTo(vx + 26, hy);
      ctx.lineTo(w * 0.94, h);
      ctx.lineTo(w * 0.06, h);
      ctx.closePath();
      ctx.fill();

      // Subtle asphalt sheen along lane center
      const sheen = ctx.createLinearGradient(0, hy, 0, h);
      sheen.addColorStop(0, 'rgba(220,230,236,0.22)');
      sheen.addColorStop(0.5, 'rgba(180,192,200,0.06)');
      sheen.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = sheen;
      ctx.beginPath();
      ctx.moveTo(vx - 16, hy);
      ctx.lineTo(vx + 16, hy);
      ctx.lineTo(w * 0.72, h);
      ctx.lineTo(w * 0.28, h);
      ctx.closePath();
      ctx.fill();

      // Crisp outer lane markings
      ctx.strokeStyle = 'rgba(242,245,246,0.78)';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(vx - 23, hy + 2);
      ctx.lineTo(w * 0.10, h);
      ctx.moveTo(vx + 23, hy + 2);
      ctx.lineTo(w * 0.90, h);
      ctx.stroke();

      // Steel guardrail lines & receding posts
      ctx.strokeStyle = 'rgba(175,186,194,0.65)';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(vx - 38, hy + 2);
      ctx.lineTo(-w * 0.02, h * 0.86);
      ctx.moveTo(vx + 38, hy + 2);
      ctx.lineTo(w * 1.02, h * 0.86);
      ctx.stroke();

      // Animated dashed yellow highway dividers + cat's-eye studs
      const count = 12;
      const phase = (this.t * 2.1) % 1;
      for (let i = 0; i < count; i++) {
        const z0 = (i + phase) / count;
        const z1 = (i + phase + 0.44) / count;
        const p0 = z0 * z0;
        const p1 = z1 * z1;
        const y0 = hy + (h - hy) * p0;
        const y1 = hy + (h - hy) * p1;
        ctx.strokeStyle = `rgba(244, 206, 86, ${0.35 + p0 * 0.58})`;
        ctx.lineWidth = 1.4 + p0 * 8;
        ctx.beginPath();
        ctx.moveTo(vx, y0);
        ctx.lineTo(vx, y1);
        ctx.stroke();

        // Reflective cat's-eye studs on edge lines
        const sxSpread = 23 + p0 * (w * 0.40);
        const studR = 1 + p0 * 3;
        ctx.fillStyle = `rgba(255, 198, 92, ${0.4 + p0 * 0.6})`;
        ctx.beginPath();
        ctx.arc(vx - sxSpread, y0, studR, 0, Math.PI * 2);
        ctx.arc(vx + sxSpread, y0, studR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Layered roadside pine silhouettes & utility poles
      const pCount = 10;
      const pPhase = (this.t * 1.35) % 1;
      for (let i = 0; i < pCount; i++) {
        const z = (i + pPhase) / pCount;
        const depth = z * z;
        const y = hy + (h - hy) * depth;
        const spread = 40 + depth * w * 0.49;
        const sc = 0.22 + depth * 1.65;
        const alpha = 0.16 + depth * 0.62;

        for (const side of [-1, 1]) {
          const tx = vx + side * (spread + 62 * sc);
          const th = 95 * sc;
          const tw = 34 * sc;
          ctx.fillStyle = `rgba(38, 52, 48, ${alpha})`;
          ctx.beginPath();
          ctx.moveTo(tx, y - th);
          ctx.lineTo(tx - tw, y - th * 0.18);
          ctx.lineTo(tx + tw, y - th * 0.18);
          ctx.closePath();
          ctx.fill();
          ctx.fillRect(tx - 3 * sc, y - th * 0.22, 6 * sc, th * 0.24);

          // Guardrail reflector post
          const bx = vx + side * (spread + 4 * sc);
          ctx.fillStyle = `rgba(206, 214, 218, ${0.28 + depth * 0.62})`;
          ctx.fillRect(bx - 2 * sc, y - 24 * sc, 4 * sc, 24 * sc);
          ctx.fillStyle = side < 0 ? 'rgba(255,190,82,0.85)' : 'rgba(255,90,72,0.85)';
          ctx.fillRect(bx - 2 * sc, y - 19 * sc, 4 * sc, 5 * sc);
        }
      }

      // Realistic SUV ahead with cabin glass, tyres, license plate & glowing LED taillights
      const carZ = 0.47 + Math.sin(this.t * 0.62) * 0.045;
      const cd = carZ * carZ;
      const cy = hy + (h - hy) * cd;
      const cw = 36 + cd * 195;
      const ch = cw * 0.62;
      const cx = vx + cw * 0.50;
      this._drawRearVehicle(ctx, cx, cy, cw, ch, '#2e3842', '#1d252d', true);

      // Drifting volumetric fog veil
      const veil = ctx.createLinearGradient(0, 0, 0, h);
      veil.addColorStop(0, 'rgba(218, 226, 232, 0.56)');
      veil.addColorStop(0.45, 'rgba(224, 232, 237, 0.74)');
      veil.addColorStop(0.76, 'rgba(208, 218, 224, 0.46)');
      veil.addColorStop(1, 'rgba(190, 202, 210, 0.20)');
      ctx.fillStyle = veil;
      ctx.fillRect(0, 0, w, h);

      for (let i = 0; i < 5; i++) {
        const fx = ((this.t * (16 + i * 6) + i * 240) % (w + 480)) - 240;
        const fy = hy - 30 + i * 48;
        const fg = ctx.createRadialGradient(fx, fy, 10, fx, fy, 280);
        fg.addColorStop(0, 'rgba(232,238,242,0.34)');
        fg.addColorStop(1, 'rgba(232,238,242,0)');
        ctx.fillStyle = fg;
        ctx.fillRect(fx - 280, fy - 120, 560, 240);
      }
    }

    _drawRearVehicle(ctx, cx, cy, cw, ch, bodyCol, glassCol, hasHalos) {
      // Ground shadow
      ctx.fillStyle = 'rgba(0,0,0,0.42)';
      ctx.beginPath();
      ctx.ellipse(cx, cy + 2, cw * 0.56, Math.max(4, ch * 0.08), 0, 0, Math.PI * 2);
      ctx.fill();

      // Tyres
      ctx.fillStyle = '#0e1216';
      ctx.fillRect(cx - cw * 0.46, cy - ch * 0.22, cw * 0.17, ch * 0.24);
      ctx.fillRect(cx + cw * 0.29, cy - ch * 0.22, cw * 0.17, ch * 0.24);

      // Lower body
      ctx.fillStyle = bodyCol;
      ctx.beginPath();
      if (typeof ctx.roundRect === 'function') ctx.roundRect(cx - cw * 0.5, cy - ch * 0.68, cw, ch * 0.56, 8);
      else ctx.rect(cx - cw * 0.5, cy - ch * 0.68, cw, ch * 0.56);
      ctx.fill();

      // Cabin greenhouse
      ctx.beginPath();
      if (typeof ctx.roundRect === 'function') ctx.roundRect(cx - cw * 0.39, cy - ch * 1.05, cw * 0.78, ch * 0.44, 10);
      else ctx.rect(cx - cw * 0.39, cy - ch * 1.05, cw * 0.78, ch * 0.44);
      ctx.fill();

      // Rear windshield
      ctx.fillStyle = glassCol;
      ctx.beginPath();
      if (typeof ctx.roundRect === 'function') ctx.roundRect(cx - cw * 0.31, cy - ch * 0.96, cw * 0.62, ch * 0.26, 5);
      else ctx.rect(cx - cw * 0.31, cy - ch * 0.96, cw * 0.62, ch * 0.26);
      ctx.fill();

      // License plate rectangle
      ctx.fillStyle = 'rgba(220,224,228,0.68)';
      ctx.fillRect(cx - cw * 0.12, cy - ch * 0.36, cw * 0.24, ch * 0.10);

      // Taillight bars + diffused fog halos
      for (const s of [-1, 1]) {
        const lx = cx + s * cw * 0.36;
        const ly = cy - ch * 0.49;
        if (hasHalos) {
          const tail = ctx.createRadialGradient(lx, ly, 2, lx, ly, cw * 0.30);
          tail.addColorStop(0, 'rgba(255,64,56,0.96)');
          tail.addColorStop(0.32, 'rgba(255,40,36,0.36)');
          tail.addColorStop(1, 'rgba(255,36,30,0)');
          ctx.fillStyle = tail;
          ctx.beginPath();
          ctx.arc(lx, ly, cw * 0.30, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.fillStyle = '#ff3b30';
        ctx.fillRect(lx - cw * 0.09, ly - ch * 0.035, cw * 0.18, ch * 0.07);
      }
    }

    renderNight() {
      const ctx = this.ctx;
      const w = this.canvas.width;
      const h = this.canvas.height;
      const hy = h * 0.48;
      const vx = w * 0.5 + Math.sin(this.t * 0.35) * 18;

      // Deep night sky
      const sky = ctx.createLinearGradient(0, 0, 0, hy);
      sky.addColorStop(0, '#02040a');
      sky.addColorStop(0.75, '#070f1e');
      sky.addColorStop(1, '#101b2c');
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, w, hy + 2);

      // Dark horizon trees
      ctx.fillStyle = '#070d14';
      ctx.fillRect(0, hy - 18, w, 20);

      // Dark shoulders
      const ground = ctx.createLinearGradient(0, hy, 0, h);
      ground.addColorStop(0, '#060a10');
      ground.addColorStop(1, '#121820');
      ctx.fillStyle = ground;
      ctx.fillRect(0, hy, w, h - hy);

      // Road surface with subtle headlight cone illumination
      const roadGrad = ctx.createLinearGradient(0, hy, 0, h);
      roadGrad.addColorStop(0, '#0a0f16');
      roadGrad.addColorStop(0.35, '#19222c');
      roadGrad.addColorStop(1, '#222b36');
      ctx.fillStyle = roadGrad;
      ctx.beginPath();
      ctx.moveTo(vx - 24, hy);
      ctx.lineTo(vx + 24, hy);
      ctx.lineTo(w * 0.96, h);
      ctx.lineTo(w * 0.04, h);
      ctx.closePath();
      ctx.fill();

      // Own low-beam glow on road
      const ownBeam = ctx.createRadialGradient(w * 0.55, h * 0.92, 20, w * 0.5, hy + 80, h * 0.58);
      ownBeam.addColorStop(0, 'rgba(220,232,248,0.18)');
      ownBeam.addColorStop(0.55, 'rgba(180,200,220,0.08)');
      ownBeam.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = ownBeam;
      ctx.fillRect(0, hy, w, h - hy);

      // Subtle painted edge markings
      ctx.strokeStyle = 'rgba(195,205,215,0.42)';
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(vx - 22, hy + 4);
      ctx.lineTo(w * 0.08, h);
      ctx.moveTo(vx + 22, hy + 4);
      ctx.lineTo(w * 0.92, h);
      ctx.stroke();

      // Animated dashed center line
      ctx.strokeStyle = 'rgba(225,190,105,0.58)';
      const count = 11;
      const phase = (this.t * 2.4) % 1;
      for (let i = 0; i < count; i++) {
        const z0 = (i + phase) / count;
        const z1 = (i + phase + 0.42) / count;
        const p0 = z0 * z0;
        const p1 = z1 * z1;
        const y0 = hy + (h - hy) * p0;
        const y1 = hy + (h - hy) * p1;
        ctx.lineWidth = 1.5 + p0 * 8;
        ctx.beginPath();
        ctx.moveTo(vx, y0);
        ctx.lineTo(vx, y1);
        ctx.stroke();
      }

      // Overhead streetlamps drifting by
      const lampCount = 5;
      const lPhase = (this.t * 0.72) % 1;
      for (let i = 0; i < lampCount; i++) {
        const z = (i + lPhase) / lampCount;
        const d = z * z;
        const ly = hy - 14 - d * 195;
        const lx = vx + (44 + d * w * 0.46);
        const r = 12 + d * 88;
        const lg = ctx.createRadialGradient(lx, ly, 1, lx, ly, r);
        lg.addColorStop(0, 'rgba(255,244,210,0.95)');
        lg.addColorStop(0.28, 'rgba(255,198,110,0.34)');
        lg.addColorStop(1, 'rgba(255,180,80,0)');
        ctx.fillStyle = lg;
        ctx.beginPath();
        ctx.arc(lx, ly, r, 0, Math.PI * 2);
        ctx.fill();
      }

      // Dim pedestrian/cyclist silhouette near right shoulder (shows shadow lift value!)
      const pedZ = 0.62 + Math.sin(this.t * 0.42) * 0.08;
      const pd = pedZ * pedZ;
      const py = hy + (h - hy) * pd;
      const px = vx + (34 + pd * w * 0.34);
      const ph = 24 + pd * 88;
      ctx.fillStyle = '#18222f';
      ctx.beginPath();
      ctx.arc(px, py - ph * 0.86, ph * 0.13, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillRect(px - ph * 0.12, py - ph * 0.72, ph * 0.24, ph * 0.48);
      ctx.fillRect(px - ph * 0.11, py - ph * 0.24, ph * 0.08, ph * 0.25);
      ctx.fillRect(px + ph * 0.03, py - ph * 0.24, ph * 0.08, ph * 0.25);
      // Tiny reflective ankle strip
      ctx.fillStyle = 'rgba(210,220,235,0.45)';
      ctx.fillRect(px - ph * 0.11, py - ph * 0.09, ph * 0.22, Math.max(2, ph * 0.035));

      // Oncoming vehicle with intense blinding high-beam glare
      const ocPhase = (this.t * 0.32) % 1;
      const od = Math.pow(ocPhase, 1.85);
      const oy = hy + (h - hy) * (0.04 + od * 0.72);
      const ox = vx - (22 + od * w * 0.25);
      const sep = 12 + od * 76;
      const beamR = 28 + od * 220;

      // Dark car body
      ctx.fillStyle = '#0c1118';
      ctx.fillRect(ox - sep * 0.85, oy - sep * 0.55, sep * 1.7, sep * 0.78);

      // Harsh cool-white oncoming headlights (tests ClearWay anti-glare!)
      for (const side of [-1, 1]) {
        const hx = ox + side * sep * 0.52;
        const flare = ctx.createRadialGradient(hx, oy, 2, hx, oy, beamR);
        flare.addColorStop(0, 'rgba(255,255,255,1)');
        flare.addColorStop(0.14, 'rgba(225,242,255,0.88)');
        flare.addColorStop(0.38, 'rgba(135,190,255,0.34)');
        flare.addColorStop(1, 'rgba(80,140,255,0)');
        ctx.fillStyle = flare;
        ctx.beginPath();
        ctx.arc(hx, oy, beamR, 0, Math.PI * 2);
        ctx.fill();

        // Anamorphic starburst streak
        ctx.fillStyle = `rgba(210,235,255,${0.2 + od * 0.32})`;
        ctx.fillRect(hx - beamR * 0.9, oy - 2, beamR * 1.8, 4);
      }

      // Wet-road glare reflection beneath oncoming beams
      const refl = ctx.createRadialGradient(ox, oy + 24 + od * 65, 10, ox, oy + 32 + od * 80, beamR * 0.9);
      refl.addColorStop(0, 'rgba(190,220,255,0.28)');
      refl.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = refl;
      ctx.fillRect(0, hy, w, h - hy);
    }

    renderNightFog() {
      // Base dark winter night road with oncoming headlights & silhouette
      this.renderNight();

      const ctx = this.ctx;
      const w = this.canvas.width;
      const h = this.canvas.height;
      const hy = h * 0.48;
      const vx = w * 0.5 + Math.sin(this.t * 0.35) * 18;

      // Distant SUV ahead with fog-diffused red LED taillights
      const carZ = 0.48 + Math.sin(this.t * 0.55) * 0.04;
      const cd = carZ * carZ;
      const cy = hy + (h - hy) * cd;
      const cw = 36 + cd * 185;
      const ch = cw * 0.60;
      const cx = vx + cw * 0.52;
      this._drawRearVehicle(ctx, cx, cy, cw, ch, '#18202b', '#0d131b', true);

      // Cold milky winter fog veil illuminated by headlights & streetlamps
      const veil = ctx.createLinearGradient(0, 0, 0, h);
      veil.addColorStop(0, 'rgba(42, 54, 72, 0.48)');
      veil.addColorStop(0.45, 'rgba(72, 86, 108, 0.58)');
      veil.addColorStop(0.75, 'rgba(64, 78, 96, 0.44)');
      veil.addColorStop(1, 'rgba(34, 44, 58, 0.28)');
      ctx.fillStyle = veil;
      ctx.fillRect(0, 0, w, h);

      // Volumetric drifting winter fog banks catching blue-white oncoming light
      const ocPhase = (this.t * 0.32) % 1;
      const od = Math.pow(ocPhase, 1.85);
      const oy = hy + (h - hy) * (0.04 + od * 0.72);
      const ox = vx - (22 + od * w * 0.25);
      const scatterR = 120 + od * 260;
      const scatter = ctx.createRadialGradient(ox, oy, 16, ox, oy, scatterR);
      scatter.addColorStop(0, 'rgba(215, 232, 250, 0.52)');
      scatter.addColorStop(0.4, 'rgba(130, 158, 192, 0.28)');
      scatter.addColorStop(1, 'rgba(70, 88, 112, 0)');
      ctx.fillStyle = scatter;
      ctx.fillRect(0, 0, w, h);

      for (let i = 0; i < 4; i++) {
        const fx = ((this.t * (14 + i * 6) + i * 260) % (w + 460)) - 230;
        const fy = hy - 25 + i * 54;
        const fg = ctx.createRadialGradient(fx, fy, 12, fx, fy, 270);
        fg.addColorStop(0, 'rgba(115, 134, 156, 0.30)');
        fg.addColorStop(1, 'rgba(55, 68, 86, 0)');
        ctx.fillStyle = fg;
        ctx.fillRect(fx - 270, fy - 120, 540, 240);
      }
    }
  }

  window.ClearWayEngine = ClearWayEngine;
  window.ClearWayDemo = ClearWayDemo;
})();
