/**
 * ClearWay On-Device AI Hazard Detector (Optional, Lazy-Loaded)
 * Uses TensorFlow.js + COCO-SSD (lite_mobilenet_v2) running 100% in the browser.
 * - Zero video frames leave the device.
 * - Lazy-loaded only when enabled so page startup & WebGL rendering stay instant.
 * - Runs on a downscaled 320x180 copy of the CLEARWAY-ENHANCED frame so dehazed/night-lifted
 *   objects (animals, bikes, people, cars, trucks, buses) are detected far more reliably.
 * - Strict road-corridor filtering & temporal debouncing minimize false alarms.
 */
(function () {
  const TF_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.20.0/dist/tf.min.js';
  const COCO_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js';

  const ANIMAL_CLASSES = new Set([
    'cow', 'dog', 'cat', 'horse', 'sheep', 'bird', 'elephant', 'bear', 'zebra', 'giraffe'
  ]);
  const BIKE_CLASSES = new Set(['bicycle', 'motorcycle']);
  const HEAVY_CLASSES = new Set(['truck', 'bus']);
  const CAR_CLASSES = new Set(['car']);
  const PERSON_CLASSES = new Set(['person']);

  function classifyHazard(cls) {
    if (ANIMAL_CLASSES.has(cls)) return { group: 'animal', alert: 'ANIMAL ON ROAD', label: cls.toUpperCase(), priority: 4, color: '#ff4d4d' };
    if (PERSON_CLASSES.has(cls)) return { group: 'person', alert: 'PERSON AHEAD', label: 'PERSON', priority: 4, color: '#ff4d4d' };
    if (BIKE_CLASSES.has(cls)) return { group: 'bike', alert: 'BIKE AHEAD', label: cls.toUpperCase(), priority: 3, color: '#ff9f2e' };
    if (HEAVY_CLASSES.has(cls)) return { group: 'heavy', alert: cls === 'bus' ? 'BUS AHEAD' : 'TRUCK AHEAD', label: cls.toUpperCase(), priority: 2, color: '#ff6b3d' };
    if (CAR_CLASSES.has(cls)) return { group: 'car', alert: 'VEHICLE AHEAD', label: 'CAR', priority: 1, color: '#ffb23e' };
    return null;
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (document.querySelector(`script[src="${src}"]`)) {
        resolve();
        return;
      }
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.crossOrigin = 'anonymous';
      s.onload = () => resolve();
      s.onerror = () => reject(new Error('Failed to load ' + src));
      document.head.appendChild(s);
    });
  }

  class ClearWayDetector {
    constructor() {
      this.status = 'off'; // 'off' | 'loading' | 'ready' | 'offline'
      this.model = null;
      this.enabled = false;
      this.busy = false;
      this.lastRunAt = 0;
      this.intervalMs = 420; // ~2.4 Hz async inference (won't drop WebGL render FPS)

      this.workCanvas = document.createElement('canvas');
      this.workCanvas.width = 320;
      this.workCanvas.height = 180;
      this.workCtx = this.workCanvas.getContext('2d', { willReadFrequently: false });

      this.detections = [];    // Filtered active road-corridor hazards
      this.topHazard = null;   // Highest priority hazard for red strip + beep
      this.consecutiveHits = 0;
      this.lastError = '';
    }

    async enable() {
      if (this.status === 'ready') {
        this.enabled = true;
        return true;
      }
      if (this.status === 'loading') {
        this.enabled = true;
        return false;
      }
      this.enabled = true;
      this.status = 'loading';
      this.lastError = '';
      try {
        if (!window.tf) await loadScript(TF_URL);
        if (!window.cocoSsd) await loadScript(COCO_URL);
        // Load lightweight fast model for mobile responsiveness
        this.model = await window.cocoSsd.load({ base: 'lite_mobilenet_v2' });
        this.status = 'ready';
        return true;
      } catch (err) {
        this.status = 'offline';
        this.enabled = false;
        this.lastError = err && err.message ? err.message : 'Model unavailable offline';
        return false;
      }
    }

    disable() {
      this.enabled = false;
      this.detections = [];
      this.topHazard = null;
      this.consecutiveHits = 0;
    }

    /**
     * Filter raw COCO-SSD predictions to genuine road-path hazards.
     * Pure helper (also directly testable in Node!).
     */
    filterPredictions(preds, imgW, imgH) {
      const hazards = [];
      for (let i = 0; i < preds.length; i++) {
        const p = preds[i];
        const info = classifyHazard(p.class);
        if (!info) continue;

        // Slightly lower threshold for animals & people so we catch faint foggy silhouettes earlier
        const minScore = info.group === 'animal' || info.group === 'person' ? 0.36 : 0.42;
        if (p.score < minScore) continue;

        const [bx, by, bw, bh] = p.bbox;
        const nx = bx / imgW;
        const ny = by / imgH;
        const nw = bw / imgW;
        const nh = bh / imgH;
        const cx = nx + nw * 0.5;
        const bottom = ny + nh;

        // Keep objects inside the forward driving corridor (ignore distant sidewalks/sky)
        const inCorridor = cx >= 0.14 && cx <= 0.86;
        const onRoadPlane = bottom >= 0.38 && nh >= 0.09;
        if (!inCorridor || !onRoadPlane) continue;

        // Ignore huge bogus full-frame boxes
        if (nw * nh > 0.78) continue;

        // Proximity score (closer / lower / larger in frame = higher urgency)
        const urgency = info.priority * 1.2 + bottom * 1.8 + Math.min(1.5, (nw * nh) * 5.0);
        hazards.push({
          cls: p.class,
          group: info.group,
          alert: info.alert,
          label: info.label,
          priority: info.priority,
          color: info.color,
          score: p.score,
          urgency,
          bboxNorm: [nx, ny, nw, nh],
          isUrgent: bottom > 0.72 || nw * nh > 0.12 || info.group === 'animal' || info.group === 'person'
        });
      }

      hazards.sort((a, b) => b.urgency - a.urgency);
      return hazards.slice(0, 4);
    }

    /**
     * Trigger async detection on the latest enhanced canvas frame (non-blocking).
     */
    tick(sourceCanvas, now) {
      if (!this.enabled || this.status !== 'ready' || !this.model || this.busy) return;
      if (now - this.lastRunAt < this.intervalMs) return;
      if (!sourceCanvas || !sourceCanvas.width || !sourceCanvas.height) return;

      this.lastRunAt = now;
      this.busy = true;

      // Copy enhanced WebGL canvas into tiny 320x180 offscreen canvas before async inference
      const ww = this.workCanvas.width;
      const wh = this.workCanvas.height;
      try {
        this.workCtx.drawImage(sourceCanvas, 0, 0, ww, wh);
      } catch {
        this.busy = false;
        return;
      }

      this.model.detect(this.workCanvas, 8, 0.32)
        .then((preds) => {
          if (!this.enabled) return;
          const filtered = this.filterPredictions(preds, ww, wh);
          this.detections = filtered;

          if (filtered.length > 0) {
            const top = filtered[0];
            // High-confidence (>=0.58) or animal/person alerts immediately; others debounce 2 ticks
            if (top.score >= 0.58 || this.consecutiveHits >= 1) {
              this.topHazard = top;
            }
            this.consecutiveHits = Math.min(4, this.consecutiveHits + 1);
          } else {
            this.consecutiveHits = Math.max(0, this.consecutiveHits - 1);
            if (this.consecutiveHits === 0) this.topHazard = null;
          }
        })
        .catch(() => {
          // Keep running smoothly without crashing video
        })
        .finally(() => {
          this.busy = false;
        });
    }

    /**
     * Draw crisp, non-cluttering bounding boxes for detected road hazards.
     */
    drawBoxes(overlayCanvas, mirror = false) {
      if (!overlayCanvas) return;
      const ctx = overlayCanvas.getContext('2d');
      const w = overlayCanvas.width;
      const h = overlayCanvas.height;
      ctx.clearRect(0, 0, w, h);

      if (!this.enabled || this.detections.length === 0) return;

      ctx.lineWidth = Math.max(2, Math.round(w / 320));
      ctx.font = `700 ${Math.max(12, Math.round(w / 46))}px "Chakra Petch", system-ui, sans-serif`;

      for (let i = 0; i < this.detections.length; i++) {
        const d = this.detections[i];
        let [nx, ny, nw, nh] = d.bboxNorm;
        if (mirror) nx = 1 - nx - nw;

        const x = nx * w;
        const y = ny * h;
        const bw = nw * w;
        const bh = nh * h;

        ctx.strokeStyle = d.color;
        ctx.strokeRect(x, y, bw, bh);

        const text = `${d.label} ${Math.round(d.score * 100)}%`;
        const tw = ctx.measureText(text).width + 10;
        const th = Math.max(18, Math.round(w / 36));
        const ty = y > th + 4 ? y - th : y;

        ctx.fillStyle = d.color;
        ctx.fillRect(x, ty, tw, th);
        ctx.fillStyle = '#070b10';
        ctx.fillText(text, x + 5, ty + th - 5);
      }
    }
  }

  window.ClearWayDetector = ClearWayDetector;
})();
