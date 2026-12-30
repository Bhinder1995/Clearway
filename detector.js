/**
 * ClearWay On-Device AI Hazard Detector (Non-Blocking & Accuracy-Tuned)
 * - 100% on-device: zero video frames leave the browser.
 * - Avoids stalling the live camera WebGL pipeline by:
 *   1) Preferring TF.js WASM backend (runs off the GPU context!) with safe WebGL fallback.
 *   2) Reading directly from the source video/image via a 2D road-band crop
 *      (zero WebGL canvas readback deadlocks!).
 *   3) Aspect-preserving 320x320 square input matching MobileNet-SSD native shape.
 *   4) Timeout watchdogs, proper script-load promise caching, and adaptive cadence.
 * - Accuracy upgrades: fog/night contrast pre-boost, non-max suppression dedup,
 *   road-corridor filtering, and IoU-smoothed temporal tracking.
 */
(function () {
  const TF_VER = '4.20.0';
  const TF_URL = `https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@${TF_VER}/dist/tf.min.js`;
  const WASM_URL = `https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@${TF_VER}/dist/tf-backend-wasm.min.js`;
  const WASM_DIR = `https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@${TF_VER}/dist/`;
  const COCO_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js';

  const ANIMAL_CLASSES = new Set([
    'cow', 'dog', 'cat', 'horse', 'sheep', 'bird', 'elephant', 'bear', 'zebra', 'giraffe'
  ]);
  const BIKE_CLASSES = new Set(['bicycle', 'motorcycle']);
  const HEAVY_CLASSES = new Set(['truck', 'bus']);
  const CAR_CLASSES = new Set(['car']);
  const PERSON_CLASSES = new Set(['person']);

  const scriptPromises = new Map();

  function classifyHazard(cls) {
    if (ANIMAL_CLASSES.has(cls)) {
      return { group: 'animal', alert: 'ANIMAL ON ROAD', label: cls.toUpperCase(), priority: 4, color: '#ff4d4d' };
    }
    if (PERSON_CLASSES.has(cls)) {
      return { group: 'person', alert: 'PERSON AHEAD', label: 'PERSON', priority: 4, color: '#ff4d4d' };
    }
    if (BIKE_CLASSES.has(cls)) {
      return { group: 'bike', alert: 'BIKE AHEAD', label: cls === 'motorcycle' ? 'BIKE' : 'CYCLE', priority: 3, color: '#ff9f2e' };
    }
    if (HEAVY_CLASSES.has(cls)) {
      return { group: 'heavy', alert: cls === 'bus' ? 'BUS AHEAD' : 'TRUCK AHEAD', label: cls.toUpperCase(), priority: 2, color: '#ff6b3d' };
    }
    if (CAR_CLASSES.has(cls)) {
      return { group: 'car', alert: 'VEHICLE AHEAD', label: 'CAR', priority: 1, color: '#ffb23e' };
    }
    return null;
  }

  function loadScript(src, timeoutMs = 15000) {
    if (scriptPromises.has(src)) return scriptPromises.get(src);
    const p = new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[src="${src}"]`);
      if (existing && existing.dataset.loaded === '1') {
        resolve();
        return;
      }
      if (existing) existing.remove();

      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.crossOrigin = 'anonymous';
      let done = false;
      const timer = setTimeout(() => {
        if (done) return;
        done = true;
        s.remove();
        scriptPromises.delete(src);
        reject(new Error('Timed out loading ' + src));
      }, timeoutMs);

      s.onload = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        s.dataset.loaded = '1';
        resolve();
      };
      s.onerror = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        s.remove();
        scriptPromises.delete(src);
        reject(new Error('Failed to load ' + src));
      };
      document.head.appendChild(s);
    });
    scriptPromises.set(src, p);
    return p;
  }

  function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }

  function boxIoU(a, b) {
    const ax1 = a[0], ay1 = a[1], ax2 = a[0] + a[2], ay2 = a[1] + a[3];
    const bx1 = b[0], by1 = b[1], bx2 = b[0] + b[2], by2 = b[1] + b[3];
    const ix1 = Math.max(ax1, bx1);
    const iy1 = Math.max(ay1, by1);
    const ix2 = Math.min(ax2, bx2);
    const iy2 = Math.min(ay2, by2);
    const iw = Math.max(0, ix2 - ix1);
    const ih = Math.max(0, iy2 - iy1);
    const inter = iw * ih;
    if (inter <= 0) return 0;
    const union = a[2] * a[3] + b[2] * b[3] - inter;
    return union > 0 ? inter / union : 0;
  }

  class ClearWayDetector {
    constructor() {
      this.status = 'off'; // 'off' | 'loading' | 'ready' | 'offline'
      this.backend = 'none';
      this.quality = 'fast'; // 'fast' (lite_mobilenet_v2) | 'accurate' (mobilenet_v2)
      this.model = null;
      this.loadedQuality = null;
      this.enabled = false;
      this.busy = false;
      this.busySince = 0;
      this.lastRunAt = 0;
      this.intervalMs = 650;
      this.lastInferMs = 0;
      this.lastError = '';
      this.onStatusChange = null;

      // 320x320 square matches MobileNet-SSD's native 300x300 input aspect ratio!
      this.workSize = 320;
      this.workCanvas = document.createElement('canvas');
      this.workCanvas.width = this.workSize;
      this.workCanvas.height = this.workSize;
      this.workCtx = this.workCanvas.getContext('2d', { willReadFrequently: false });
      this.supportsFilter = 'filter' in this.workCtx;

      // Last crop mapping so bboxNorm translates back to exact full-frame coordinates
      this._crop = { sx: 0, sy: 0, sw: 1, sh: 1, dx: 0, dy: 0, dw: 320, dh: 320, srcW: 1, srcH: 1 };

      this.detections = []; // Smoothed active tracked road hazards
      this.tracks = [];
      this.topHazard = null;
      this._boxSig = '';
      this._loadPromise = null;
    }

    _notify() {
      if (typeof this.onStatusChange === 'function') {
        this.onStatusChange(this.status, this.backend);
      }
    }

    async setQuality(quality) {
      const next = quality === 'accurate' ? 'accurate' : 'fast';
      if (next === this.quality) return true;
      this.quality = next;
      if (this.status === 'ready' && this.loadedQuality !== next) {
        this.model = null;
        this.loadedQuality = null;
        this.status = 'off';
        this.tracks = [];
        this.detections = [];
        this.topHazard = null;
        this._boxSig = '';
        if (this.enabled) return this.enable();
      }
      return true;
    }

    async _initBackend() {
      const tf = window.tf;
      if (!tf) throw new Error('TensorFlow.js missing');
      if (typeof tf.enableProdMode === 'function') tf.enableProdMode();

      // Prefer WASM backend so AI runs OFF the camera's WebGL GPU context (zero stalls/freezes!)
      try {
        await loadScript(WASM_URL, 12000);
        if (tf.wasm && typeof tf.wasm.setWasmPaths === 'function') {
          tf.wasm.setWasmPaths(WASM_DIR);
        }
        await sleep(10);
        const ok = await Promise.race([
          tf.setBackend('wasm'),
          new Promise((_, rej) => setTimeout(() => rej(new Error('WASM timeout')), 9000))
        ]);
        if (ok) {
          await tf.ready();
          this.backend = 'wasm';
          return;
        }
      } catch {
        // Fallback to tuned WebGL backend
      }

      // Safe WebGL fallback: pack ops + yield + avoid unbounded texture growth
      try {
        if (tf.env) {
          tf.env().set('WEBGL_PACK', true);
          tf.env().set('WEBGL_DELETE_TEXTURE_THRESHOLD', 0);
          tf.env().set('WEBGL_FLUSH_THRESHOLD', 2);
        }
        await tf.setBackend('webgl');
        await tf.ready();
        this.backend = 'webgl';
      } catch {
        await tf.setBackend('cpu');
        await tf.ready();
        this.backend = 'cpu';
      }
    }

    async enable() {
      if (this.status === 'ready' && this.loadedQuality === this.quality) {
        this.enabled = true;
        this._notify();
        return true;
      }
      if (this.status === 'loading' && this._loadPromise) {
        this.enabled = true;
        return this._loadPromise;
      }

      this.enabled = true;
      this.status = 'loading';
      this.lastError = '';
      this._notify();

      this._loadPromise = (async () => {
        try {
          if (!window.tf) await loadScript(TF_URL);
          await sleep(20); // Yield to compositor so live camera stays smooth
          await this._initBackend();
          if (!window.cocoSsd) await loadScript(COCO_URL);
          await sleep(20);

          const baseModel = this.quality === 'accurate' ? 'mobilenet_v2' : 'lite_mobilenet_v2';
          this.model = await window.cocoSsd.load({ base: baseModel });
          this.loadedQuality = this.quality;

          // Non-blocking warmup with one tiny blank pass so first real frame doesn't stall
          await sleep(25);
          this.workCtx.fillStyle = '#000';
          this.workCtx.fillRect(0, 0, this.workSize, this.workSize);
          await this.model.detect(this.workCanvas, 1, 0.9);

          this.status = 'ready';
          this.intervalMs = this.backend === 'cpu' ? 1400 : 650;
          this._notify();
          return this.enabled;
        } catch (err) {
          this.status = 'offline';
          this.enabled = false;
          this.lastError = err && err.message ? err.message : 'Model unavailable offline';
          this._notify();
          return false;
        } finally {
          this._loadPromise = null;
        }
      })();

      return this._loadPromise;
    }

    disable() {
      this.enabled = false;
      this.busy = false;
      this.detections = [];
      this.tracks = [];
      this.topHazard = null;
      this._boxSig = '';
      this._notify();
    }

    /**
     * Prepare aspect-preserving 320x320 road-horizon input with light contrast boost
     * for foggy/night visibility without reading back the live WebGL canvas.
     */
    _prepareInput(src, opts) {
      const srcW = src.videoWidth || src.naturalWidth || src.width;
      const srcH = src.videoHeight || src.naturalHeight || src.height;
      if (!srcW || !srcH) return false;

      const size = this.workSize;
      const ctx = this.workCtx;
      const aspect = srcW / srcH;

      let sx = 0, sy = 0, sw = srcW, sh = srcH;
      let dx = 0, dy = 0, dw = size, dh = size;

      if (aspect < 0.95) {
        // Portrait phone video: crop squarely around the road horizon band
        // (skips empty top sky & dashboard hood, DOUBLES resolution on vehicles/animals!)
        sw = srcW;
        sh = Math.min(srcH, srcW);
        sy = Math.max(0, Math.min(srcH - sh, Math.round(srcH * 0.24)));
        sx = 0;
        dx = 0;
        dy = 0;
        dw = size;
        dh = size;
      } else {
        // Landscape video: preserve full width (letterbox vertically into square)
        sx = 0;
        sy = 0;
        sw = srcW;
        sh = srcH;
        dw = size;
        dh = Math.max(1, Math.round(size / aspect));
        dx = 0;
        dy = Math.round((size - dh) * 0.5);
      }

      this._crop = { sx, sy, sw, sh, dx, dy, dw, dh, srcW, srcH };

      ctx.save();
      if (this.supportsFilter) ctx.filter = 'none';
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, size, size);

      if (this.supportsFilter && opts) {
        if (opts.isNight) {
          ctx.filter = opts.isFog
            ? 'brightness(1.36) contrast(1.34) saturate(1.12)'
            : 'brightness(1.42) contrast(1.22)';
        } else if (opts.isFog) {
          ctx.filter = 'contrast(1.40) brightness(0.96) saturate(1.16)';
        }
      }

      ctx.drawImage(src, sx, sy, sw, sh, dx, dy, dw, dh);
      ctx.restore();
      return true;
    }

    /**
     * Map a bbox from workCanvas pixels back into normalized full-frame [0..1] coords.
     */
    _mapBoxToFullFrame(bbox, crop) {
      const [bx, by, bw, bh] = bbox;
      if (!crop || crop.dw <= 0 || crop.dh <= 0 || crop.srcW <= 0 || crop.srcH <= 0) {
        return [bx / this.workSize, by / this.workSize, bw / this.workSize, bh / this.workSize];
      }
      // Remove letterbox offset, convert to source crop pixels, then add crop origin
      const rx1 = Math.max(0, Math.min(crop.dw, bx - crop.dx)) / crop.dw;
      const ry1 = Math.max(0, Math.min(crop.dh, by - crop.dy)) / crop.dh;
      const rx2 = Math.max(0, Math.min(crop.dw, bx + bw - crop.dx)) / crop.dw;
      const ry2 = Math.max(0, Math.min(crop.dh, by + bh - crop.dy)) / crop.dh;

      const fx1 = (crop.sx + rx1 * crop.sw) / crop.srcW;
      const fy1 = (crop.sy + ry1 * crop.sh) / crop.srcH;
      const fx2 = (crop.sx + rx2 * crop.sw) / crop.srcW;
      const fy2 = (crop.sy + ry2 * crop.sh) / crop.srcH;
      return [fx1, fy1, Math.max(0, fx2 - fx1), Math.max(0, fy2 - fy1)];
    }

    /**
     * Filter raw COCO-SSD predictions to genuine road-path hazards with NMS dedup.
     * Pure helper (also directly testable in Node!).
     */
    filterPredictions(preds, imgW, imgH, crop = null) {
      const candidates = [];
      for (let i = 0; i < preds.length; i++) {
        const p = preds[i];
        const info = classifyHazard(p.class);
        if (!info) continue;

        // Slightly lower threshold for animals & people to spot faint foggy silhouettes earlier
        const minScore =
          info.group === 'animal' || info.group === 'person'
            ? 0.34
            : info.group === 'bike'
              ? 0.38
              : 0.40;
        if (p.score < minScore) continue;

        const norm = crop
          ? this._mapBoxToFullFrame(p.bbox, crop)
          : [p.bbox[0] / imgW, p.bbox[1] / imgH, p.bbox[2] / imgW, p.bbox[3] / imgH];

        const [nx, ny, nw, nh] = norm;
        if (nw <= 0.02 || nh <= 0.04) continue;
        const cx = nx + nw * 0.5;
        const bottom = ny + nh;

        // Keep objects inside the forward driving corridor (ignore distant sky/far sidewalk)
        const inCorridor = cx >= 0.12 && cx <= 0.88;
        const onRoadPlane = bottom >= 0.35 && nh >= 0.07;
        if (!inCorridor || !onRoadPlane) continue;

        // Ignore bogus full-frame boxes
        if (nw * nh > 0.78) continue;

        // Avoid distant birds flying high in sky
        if (p.class === 'bird' && bottom < 0.62) continue;

        const urgency = info.priority * 1.2 + bottom * 1.8 + Math.min(1.5, nw * nh * 5.0);
        candidates.push({
          cls: p.class,
          group: info.group,
          alert: info.alert,
          label: info.label,
          priority: info.priority,
          color: info.color,
          score: p.score,
          urgency,
          bboxNorm: norm,
          isUrgent: bottom > 0.70 || nw * nh > 0.12 || info.group === 'animal' || info.group === 'person'
        });
      }

      // Sort by score & priority then deduplicate overlapping boxes (e.g. truck labeled as car + truck)
      candidates.sort((a, b) => (b.priority * 0.25 + b.score) - (a.priority * 0.25 + a.score));
      const kept = [];
      for (let i = 0; i < candidates.length; i++) {
        const c = candidates[i];
        let overlap = false;
        for (let j = 0; j < kept.length; j++) {
          if (boxIoU(c.bboxNorm, kept[j].bboxNorm) > 0.52) {
            overlap = true;
            break;
          }
        }
        if (!overlap) kept.push(c);
      }

      kept.sort((a, b) => b.urgency - a.urgency);
      return kept.slice(0, 5);
    }

    /**
     * Smooth & persist tracks across frames with IoU matching so boxes never blink or jitter.
     */
    _updateTracks(hazards) {
      const nextTracks = [];
      const usedTrackIdx = new Set();

      for (let i = 0; i < hazards.length; i++) {
        const h = hazards[i];
        let bestIdx = -1;
        let bestIoU = 0.25;
        for (let j = 0; j < this.tracks.length; j++) {
          if (usedTrackIdx.has(j)) continue;
          const t = this.tracks[j];
          const iou = boxIoU(h.bboxNorm, t.bboxNorm);
          if (iou > bestIoU) {
            bestIoU = iou;
            bestIdx = j;
          }
        }

        if (bestIdx >= 0) {
          usedTrackIdx.add(bestIdx);
          const prev = this.tracks[bestIdx];
          // Smooth EMA bbox interpolation stops jitter on moving cars/animals
          const a = 0.58;
          const smBox = [
            prev.bboxNorm[0] + (h.bboxNorm[0] - prev.bboxNorm[0]) * a,
            prev.bboxNorm[1] + (h.bboxNorm[1] - prev.bboxNorm[1]) * a,
            prev.bboxNorm[2] + (h.bboxNorm[2] - prev.bboxNorm[2]) * a,
            prev.bboxNorm[3] + (h.bboxNorm[3] - prev.bboxNorm[3]) * a
          ];
          nextTracks.push(Object.assign({}, h, {
            bboxNorm: smBox,
            hits: Math.min(6, prev.hits + 1),
            missed: 0
          }));
        } else {
          nextTracks.push(Object.assign({}, h, { hits: 1, missed: 0 }));
        }
      }

      // Keep briefly lost confirmed tracks alive for 1 missed tick so boxes don't blink off
      for (let j = 0; j < this.tracks.length; j++) {
        if (usedTrackIdx.has(j)) continue;
        const t = this.tracks[j];
        if (t.hits >= 2 && t.missed < 1) {
          nextTracks.push(Object.assign({}, t, { missed: t.missed + 1, score: t.score * 0.9 }));
        }
      }

      nextTracks.sort((a, b) => b.urgency - a.urgency);
      this.tracks = nextTracks.slice(0, 5);
      this.detections = this.tracks.filter((t) => t.hits >= 2 || t.score >= 0.52);
      this.topHazard = this.detections.length > 0 ? this.detections[0] : null;
    }

    /**
     * Trigger non-blocking async detection on the raw source element (never stalls WebGL!).
     */
    tick(sourceEl, now, opts = null) {
      if (!this.enabled || this.status !== 'ready' || !this.model) return;

      // Safety watchdog: if inference ever stalls > 6s on a struggling phone, unlock & back off
      if (this.busy) {
        if (now - this.busySince > 6000) {
          this.busy = false;
          this.intervalMs = 1800;
        }
        return;
      }

      if (now - this.lastRunAt < this.intervalMs) return;
      if (!this._prepareInput(sourceEl, opts)) return;

      this.lastRunAt = now;
      this.busy = true;
      this.busySince = now;
      const cropSnapshot = this._crop;
      const t0 = performance.now();

      this.model.detect(this.workCanvas, 10, 0.30)
        .then((preds) => {
          if (!this.enabled) return;
          const filtered = this.filterPredictions(preds, this.workSize, this.workSize, cropSnapshot);
          this._updateTracks(filtered);
        })
        .catch(() => {
          // Keep live video running cleanly
        })
        .finally(() => {
          this.lastInferMs = performance.now() - t0;
          // Adaptive throttle keeps UI & camera silky smooth on mid/low phones
          if (this.lastInferMs > 550) this.intervalMs = 1600;
          else if (this.lastInferMs > 320) this.intervalMs = 1100;
          else if (this.lastInferMs > 160) this.intervalMs = 760;
          else this.intervalMs = 480;
          this.busy = false;
        });
    }

    /**
     * Draw sleek corner-bracket bounding boxes (doesn't clutter the road inside the box).
     */
    drawBoxes(overlayCanvas, mirror = false) {
      if (!overlayCanvas) return;
      const w = overlayCanvas.width;
      const h = overlayCanvas.height;
      const sig = this.enabled
        ? `${w}x${h}:${mirror}:` +
          this.detections
            .map((x) => x.bboxNorm.map((v) => Math.round(v * 400)).join(',') + x.label + Math.round(x.score * 50))
            .join('|')
        : 'off';
      if (sig === this._boxSig) return;
      this._boxSig = sig;

      const ctx = overlayCanvas.getContext('2d');
      ctx.clearRect(0, 0, w, h);
      if (!this.enabled || this.detections.length === 0) return;

      const lw = Math.max(2, Math.round(w / 300));
      const fontSize = Math.max(12, Math.round(w / 44));
      ctx.font = `700 ${fontSize}px "Chakra Petch", system-ui, sans-serif`;

      for (let i = 0; i < this.detections.length; i++) {
        const d = this.detections[i];
        let [nx, ny, nw, nh] = d.bboxNorm;
        if (mirror) nx = 1 - nx - nw;

        const x = nx * w;
        const y = ny * h;
        const bw = nw * w;
        const bh = nh * h;
        const cLen = Math.min(18, bw * 0.24, bh * 0.24);

        // Subtle translucent border + crisp glowing corner brackets
        ctx.lineWidth = 1;
        ctx.strokeStyle = d.color + '88';
        ctx.strokeRect(x, y, bw, bh);

        ctx.lineWidth = lw;
        ctx.strokeStyle = d.color;
        ctx.beginPath();
        // Top-left
        ctx.moveTo(x, y + cLen); ctx.lineTo(x, y); ctx.lineTo(x + cLen, y);
        // Top-right
        ctx.moveTo(x + bw - cLen, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + cLen);
        // Bottom-left
        ctx.moveTo(x, y + bh - cLen); ctx.lineTo(x, y + bh); ctx.lineTo(x + cLen, y + bh);
        // Bottom-right
        ctx.moveTo(x + bw - cLen, y + bh); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw, y + bh - cLen);
        ctx.stroke();

        const text = `${d.label} ${Math.round(d.score * 100)}%`;
        const tw = ctx.measureText(text).width + 12;
        const th = Math.max(20, fontSize + 7);
        const ty = y > th + 3 ? y - th - 1 : y + 2;

        ctx.fillStyle = d.color;
        ctx.fillRect(x, ty, tw, th);
        ctx.fillStyle = '#070b10';
        ctx.fillText(text, x + 6, ty + th - 6);
      }
    }
  }

  window.ClearWayDetector = ClearWayDetector;
})();
