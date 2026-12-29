/**
 * ClearWay Pro — Main Application Controller
 * Handles WebGL lifecycle & context recovery, zero-leak camera/file/demo sources,
 * draggable canvas-aligned compare wipe, snapshot PNG export, hardware controls
 * (flip camera, torch, zoom), Wake Lock, themes, keyboard shortcuts, and storage.
 */
(function () {
  const $ = (id) => document.getElementById(id);

  const STORE_KEY = 'clearway_pro_prefs_v2';
  const THEMES = {
    cyan:  { rgb: [0.24, 0.95, 1.0],  hex: '#3df2ff', bg: '#040911' },
    amber: { rgb: [1.0,  0.67, 0.20], hex: '#ffaa33', bg: '#090603' },
    red:   { rgb: [1.0,  0.31, 0.28], hex: '#ff4f47', bg: '#070202' }
  };

  const DEFAULTS = {
    theme: 'cyan',
    mode: 'a',
    strength: 70,
    cmp: 0,
    glareCut: 75,
    warm: 25,
    exposure: 0,
    edge: 0,
    mirror: false,
    snapSideBySide: true
  };

  // DOM References
  const stageWrap = $('stage-wrap');
  const view = $('view');
  const canvas = $('c');
  const hazardCanvas = $('hazardCanvas');
  const overlay = $('canvasOverlay');
  const startSec = $('start');
  const msgEl = $('msg');
  const glareBanner = $('glareBanner');
  const alertStrip = $('alertStrip');
  const alertStripText = $('alertStripText');
  const lagBanner = $('lagBanner');
  const glarePill = $('glarePill');
  const dbMode = $('dbMode');
  const dbVis = $('dbVis');
  const dbSpeed = $('dbSpeed');
  const dbSpeedWrap = $('dbSpeedWrap');
  const viewSwitcher = $('viewSwitcher');
  const driveModeFab = $('driveModeFab');
  const fabLabel = $('fabLabel');
  const driveCornerTools = $('driveCornerTools');
  const btnDriveAi = $('btnDriveAi');
  const btnDriveGps = $('btnDriveGps');
  const btnDriveBeep = $('btnDriveBeep');
  const btnDriveToLab = $('btnDriveToLab');
  const topStatus = $('topStatus');
  const liveDot = $('liveDot');
  const sourceLabel = $('sourceLabel');
  const btnHome = $('btnHome');
  const btnFullscreen = $('btnFullscreen');
  const btnTune = $('btnTune');
  const tuneDrawer = $('tuneDrawer');
  const btnReset = $('btnReset');
  const camControls = $('camControls');
  const btnCamFlip = $('btnCamFlip');
  const btnTorch = $('btnTorch');
  const zoomRow = $('zoomRow');
  const camZoom = $('camZoom');
  const camZoomVal = $('camZoomVal');
  const mediaBar = $('mediaBar');
  const mbPlay = $('mbPlay');
  const mbSeek = $('mbSeek');
  const mbTime = $('mbTime');
  const mbLoop = $('mbLoop');

  const compareLayer = $('compareLayer');
  const compareHandle = $('compareHandle');
  const tagRaw = $('tagRaw');
  const tagPro = $('tagPro');

  const qfAi = $('qfAi');
  const qfCompare = $('qfCompare');
  const qfEdge = $('qfEdge');
  const qfMirror = $('qfMirror');
  const qfSnap = $('qfSnap');
  const qfFps = $('qfFps');

  const slStrength = $('k');
  const slCmp = $('cmp');
  const slGlare = $('glareCut');
  const slWarm = $('warm');
  const slExposure = $('exposure');
  const slEdge = $('edgeLevel');
  const snapSideBySide = $('snapSideBySide');

  // Core instances
  const engine = new window.ClearWayEngine();
  const demo = new window.ClearWayDemo(960, 540);
  const detector = window.ClearWayDetector ? new window.ClearWayDetector() : null;
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.loop = true;

  // WebGL State
  let gl = null;
  let program = null;
  let uniforms = {};
  let textures = [];
  let contextLost = false;

  // Runtime State
  let prefs = loadPrefs();
  let uiMode = 'drive'; // 'drive' (minimal road HUD) | 'lab' (full compare & tuning)
  let sourceKind = 'none'; // 'none' | 'camera' | 'video' | 'image' | 'demo'
  let activeSrc = null;
  let activeStream = null;
  let activeObjectUrl = null;
  let facingMode = 'environment';
  let torchOn = false;
  let wakeLock = null;

  // On-device GPS speed & warning beep state (opt-in, never leaves browser)
  let gpsWatchId = null;
  let gpsSpeedKmh = null;
  let gpsActive = false;
  let beepEnabled = true;
  let audioCtx = null;
  let lastBeepAt = 0;
  let lastAlertText = '';

  // Adaptive resolution scaling for live video (protects real-road latency & battery)
  const RES_STEPS = [1280, 960, 720, 640];
  const isMobileHint = (navigator.maxTouchPoints || 0) > 0 && window.innerWidth <= 920;
  let resStepIdx = isMobileHint ? 1 : 0;
  let lowFpsSince = 0;
  let lastScaleChangeAt = 0;
  let lagWarning = false;
  let lastAnalysisAt = 0;
  let minFpsSeen = 0;
  let texImgW = 0;
  let texImgH = 0;
  let texMapsReady = false;

  let running = false;
  let rafId = 0;
  let frameCount = 0;
  let needsStaticRender = true;
  let lastFrameAt = 0;
  let lastVideoTime = -1;
  let lastVideoChangeAt = 0;
  let fpsSmooth = 0;
  let msSmooth = 0;
  let lastHudUpdate = 0;
  let msgTimer = 0;
  let seeking = false;

  // ---------------- Preferences ----------------
  function loadPrefs() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORE_KEY) || '{}');
      return Object.assign({}, DEFAULTS, saved);
    } catch {
      return Object.assign({}, DEFAULTS);
    }
  }

  function savePrefs() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(prefs));
    } catch { /* ignore storage quota errors */ }
  }

  function say(text, autoClearMs = 0) {
    clearTimeout(msgTimer);
    msgEl.textContent = text || '';
    msgEl.hidden = !text;
    if (text && autoClearMs > 0) {
      msgTimer = setTimeout(() => { msgEl.hidden = true; }, autoClearMs);
    }
  }

  // ---------------- Theme System ----------------
  function applyTheme(name) {
    const key = THEMES[name] ? name : 'cyan';
    prefs.theme = key;
    document.documentElement.setAttribute('data-theme', key);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute('content', THEMES[key].bg);
    document.querySelectorAll('[data-theme-set]').forEach((btn) => {
      btn.setAttribute('aria-pressed', btn.dataset.themeSet === key ? 'true' : 'false');
    });
    needsStaticRender = true;
    savePrefs();
  }

  // ---------------- WebGL Initialization & Recovery ----------------
  function compileShader(type, src) {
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

  function initGL() {
    if (gl && !contextLost) return true;
    gl = canvas.getContext('webgl', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false, // Faster swaps & less heat on mobile GPUs
      desynchronized: true          // Lower glass-to-glass latency where supported
    });
    if (!gl) {
      say('WebGL is unavailable in this browser. Please enable hardware acceleration or use Chrome, Edge, or Safari.');
      return false;
    }

    try {
      const vs = compileShader(gl.VERTEX_SHADER, window.ClearWayShaders.VS);
      const fs = compileShader(gl.FRAGMENT_SHADER, window.ClearWayShaders.FS);
      program = gl.createProgram();
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        throw new Error('Program link failed: ' + gl.getProgramInfoLog(program));
      }
      gl.useProgram(program);

      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      const posLoc = gl.getAttribLocation(program, 'aPos');
      gl.enableVertexAttribArray(posLoc);
      gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

      const uNames = [
        'uImg', 'uMap', 'uLut', 'uPx', 'uA', 'uDehaze', 'uNight', 'uStrength',
        'uGlareCut', 'uWarm', 'uExposure', 'uEdge', 'uEdgeColor',
        'uCmp', 'uCompareActive', 'uMirror'
      ];
      uniforms = {};
      for (const name of uNames) {
        uniforms[name] = gl.getUniformLocation(program, name);
      }

      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      textures = [];
      for (let i = 0; i < 3; i++) {
        const tex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        textures.push(tex);
      }

      gl.uniform1i(uniforms.uImg, 0);
      gl.uniform1i(uniforms.uMap, 1);
      gl.uniform1i(uniforms.uLut, 2);

      // Seed map & lut textures so first draw is always valid
      texImgW = 0;
      texImgH = 0;
      texMapsReady = false;
      uploadAnalysisTextures();
      contextLost = false;
      needsStaticRender = true;
      return true;
    } catch (err) {
      console.error(err);
      say('Graphics filter could not start on this device.');
      gl = null;
      return false;
    }
  }

  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    contextLost = true;
    say('Graphics context interrupted — restoring...');
  });

  canvas.addEventListener('webglcontextrestored', () => {
    gl = null;
    if (initGL()) {
      say('', 0);
      needsStaticRender = true;
    }
  });

  function uploadAnalysisTextures() {
    if (!gl || contextLost) return;
    gl.activeTexture(gl.TEXTURE1);
    if (!texMapsReady) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, engine.W, engine.H, 0, gl.RGBA, gl.UNSIGNED_BYTE, engine.map);
      gl.activeTexture(gl.TEXTURE2);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, 256, 16, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, engine.lut);
      texMapsReady = true;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, engine.W, engine.H, gl.RGBA, gl.UNSIGNED_BYTE, engine.map);
      gl.activeTexture(gl.TEXTURE2);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 16, gl.LUMINANCE, gl.UNSIGNED_BYTE, engine.lut);
    }
  }

  // ---------------- Canvas-Aligned Overlay Geometry ----------------
  function syncOverlayRect() {
    if (overlay.hidden || !canvas.width || !canvas.height) return;
    const vw = view.clientWidth;
    const vh = view.clientHeight;
    if (!vw || !vh) return;
    const ca = canvas.width / canvas.height;
    const va = vw / vh;
    let rw, rh, rx, ry;
    if (va > ca) {
      rh = vh;
      rw = rh * ca;
      rx = (vw - rw) / 2;
      ry = 0;
    } else {
      rw = vw;
      rh = rw / ca;
      rx = 0;
      ry = (vh - rh) / 2;
    }
    overlay.style.left = rx + 'px';
    overlay.style.top = ry + 'px';
    overlay.style.width = rw + 'px';
    overlay.style.height = rh + 'px';
    if (hazardCanvas && (hazardCanvas.width !== Math.round(rw) || hazardCanvas.height !== Math.round(rh))) {
      hazardCanvas.width = Math.max(2, Math.round(rw));
      hazardCanvas.height = Math.max(2, Math.round(rh));
    }
  }

  window.addEventListener('resize', syncOverlayRect);
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(syncOverlayRect).observe(view);
  }

  // ---------------- UI Sync Helpers ----------------
  function syncControlUI() {
    slStrength.value = prefs.strength;
    $('kVal').textContent = prefs.strength + '%';

    slCmp.value = prefs.cmp;
    $('cmpVal').textContent = prefs.cmp + '%';
    compareLayer.setAttribute('aria-valuenow', String(prefs.cmp));

    const splitActive = prefs.cmp > 0 && prefs.cmp < 100;
    compareHandle.hidden = !splitActive;
    compareHandle.style.left = prefs.cmp + '%';
    tagRaw.hidden = prefs.cmp < 8;
    tagPro.hidden = prefs.cmp > 92;
    qfCompare.setAttribute('aria-pressed', splitActive ? 'true' : 'false');

    slGlare.value = prefs.glareCut;
    $('glareCutVal').textContent = prefs.glareCut + '%';

    slWarm.value = prefs.warm;
    $('warmVal').textContent = prefs.warm + '%';

    slExposure.value = prefs.exposure;
    $('exposureVal').textContent = (prefs.exposure > 0 ? '+' : '') + prefs.exposure + '%';

    slEdge.value = prefs.edge;
    $('edgeLevelVal').textContent = prefs.edge === 0 ? 'Off' : prefs.edge + '%';
    qfEdge.setAttribute('aria-pressed', prefs.edge > 0 ? 'true' : 'false');

    qfMirror.setAttribute('aria-pressed', prefs.mirror ? 'true' : 'false');
    snapSideBySide.checked = !!prefs.snapSideBySide;

    document.querySelectorAll('[data-m]').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.m === prefs.mode ? 'true' : 'false');
    });

    if (prefs.mode === 'a') {
      fabLabel.textContent = 'AUTO';
      driveModeFab.className = 'is-auto';
    } else if (prefs.mode === '0') {
      fabLabel.textContent = 'DAY';
      driveModeFab.className = 'is-day';
    } else {
      fabLabel.textContent = 'NIGHT';
      driveModeFab.className = 'is-night';
    }

    needsStaticRender = true;
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '0:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ':' + (s < 10 ? '0' : '') + s;
  }

  // ---------------- UI Mode (Full-Screen Drive vs Test/Demo) ----------------
  function setUiMode(mode) {
    uiMode = mode === 'lab' ? 'lab' : 'drive';
    stageWrap.classList.toggle('ui-drive', uiMode === 'drive');
    stageWrap.classList.toggle('ui-lab', uiMode === 'lab');
    const isDriving = uiMode === 'drive' && sourceKind !== 'none';
    document.body.classList.toggle('driving-active', isDriving);
    driveModeFab.hidden = !isDriving;
    driveCornerTools.hidden = !isDriving;
    document.querySelectorAll('[data-ui-set]').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.uiSet === uiMode ? 'true' : 'false');
    });
    // Force full processed view in Drive mode (no accidental 50/50 split while driving)
    if (uiMode === 'drive' && prefs.cmp !== 0) {
      prefs.cmp = 0;
      syncControlUI();
    }
    requestAnimationFrame(syncOverlayRect);
  }

  // ---------------- Web Audio Alert Beep (zero external audio files) ----------------
  function unlockAudio() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!audioCtx) audioCtx = new AC();
      if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    } catch { /* ignore unsupported audio */ }
  }

  function playAlertBeep(isUrgent) {
    if (!beepEnabled || !audioCtx || audioCtx.state !== 'running') return;
    const now = performance.now();
    if (now - lastBeepAt < 3200) return;
    lastBeepAt = now;
    try {
      const t = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(isUrgent ? 920 : 740, t);
      osc.frequency.setValueAtTime(isUrgent ? 660 : 580, t + 0.09);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.18, t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(t);
      osc.stop(t + 0.24);
    } catch { /* ignore audio errors */ }
  }

  // ---------------- On-Device GPS Speed (opt-in) ----------------
  function stopGps() {
    if (gpsWatchId !== null && navigator.geolocation) {
      try { navigator.geolocation.clearWatch(gpsWatchId); } catch { /* ignore */ }
    }
    gpsWatchId = null;
    gpsSpeedKmh = null;
    gpsActive = false;
    btnDriveGps.setAttribute('aria-pressed', 'false');
    dbSpeed.textContent = 'Speed --';
    dbSpeedWrap.hidden = false;
  }

  function toggleGps() {
    if (gpsActive) {
      stopGps();
      say('GPS speed off.', 1800);
      return;
    }
    if (!navigator.geolocation) {
      say('GPS speed is not available on this device.', 2800);
      return;
    }
    gpsActive = true;
    btnDriveGps.setAttribute('aria-pressed', 'true');
    dbSpeed.textContent = 'Speed ...';
    gpsWatchId = navigator.geolocation.watchPosition(
      (pos) => {
        const ms = pos.coords && pos.coords.speed;
        gpsSpeedKmh = Number.isFinite(ms) && ms >= 0 ? Math.round(ms * 3.6) : 0;
        dbSpeed.textContent = gpsSpeedKmh + ' km/h';
      },
      () => {
        stopGps();
        say('Location permission denied - speed unavailable.', 3200);
      },
      { enableHighAccuracy: true, maximumAge: 1500, timeout: 8000 }
    );
  }

  // ---------------- Optional On-Device AI Hazard Detection ----------------
  function syncAiButtons() {
    if (!detector) return;
    const active = detector.enabled && detector.status === 'ready';
    const loading = detector.status === 'loading';
    const text = loading ? 'AI...' : active ? 'AI ON' : 'AI OFF';
    const labText = loading ? 'AI Loading...' : active ? 'AI On' : 'AI Off';
    btnDriveAi.innerHTML = `<span class="dc-dot" aria-hidden="true"></span>${text}`;
    btnDriveAi.setAttribute('aria-pressed', active || loading ? 'true' : 'false');
    qfAi.textContent = labText;
    qfAi.setAttribute('aria-pressed', active || loading ? 'true' : 'false');
  }

  async function toggleAi() {
    if (!detector) return;
    unlockAudio();
    if (detector.enabled && detector.status === 'ready') {
      detector.disable();
      if (hazardCanvas) hazardCanvas.getContext('2d').clearRect(0, 0, hazardCanvas.width, hazardCanvas.height);
      syncAiButtons();
      say('AI hazard detection off (optical taillight alert stays active).', 2400);
      return;
    }
    if (detector.status === 'loading') return;
    say('Loading on-device AI detector (animals, bikes, people, trucks)…', 0);
    const p = detector.enable();
    syncAiButtons();
    const ok = await p;
    syncAiButtons();
    if (ok) {
      say('AI detector ready — running 100% locally on your device.', 2800);
    } else {
      say('AI model unavailable offline — using built-in optical alerts.', 3400);
    }
  }

  // ---------------- Resource Cleanup ----------------
  function stopActiveSources() {
    stopGps();
    if (detector) {
      detector.detections = [];
      detector.topHazard = null;
      detector.consecutiveHits = 0;
    }
    if (hazardCanvas) {
      hazardCanvas.getContext('2d').clearRect(0, 0, hazardCanvas.width, hazardCanvas.height);
    }
    if (activeStream) {
      activeStream.getTracks().forEach((t) => {
        try { t.stop(); } catch { /* ignore */ }
      });
      activeStream = null;
    }
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    video.load();
    if (activeObjectUrl) {
      URL.revokeObjectURL(activeObjectUrl);
      activeObjectUrl = null;
    }
    torchOn = false;
    btnTorch.setAttribute('aria-pressed', 'false');
    btnTorch.hidden = true;
    zoomRow.hidden = true;
    camControls.hidden = true;
    mediaBar.hidden = true;
    releaseWakeLock();
  }

  async function requestWakeLock() {
    try {
      if ('wakeLock' in navigator && !wakeLock) {
        wakeLock = await navigator.wakeLock.request('screen');
        wakeLock.addEventListener('release', () => { wakeLock = null; });
      }
    } catch { /* unsupported or blocked */ }
  }

  function releaseWakeLock() {
    if (wakeLock) {
      try { wakeLock.release(); } catch { /* ignore */ }
      wakeLock = null;
    }
  }

  // ---------------- Begin / Stop Session ----------------
  function enterSession(kind, el, label) {
    sourceKind = kind;
    activeSrc = el;
    frameCount = 0;
    lastVideoTime = -1;
    lastVideoChangeAt = performance.now();
    lastFrameAt = performance.now();
    needsStaticRender = true;
    engine.resetState();

    startSec.hidden = true;
    overlay.hidden = false;
    topStatus.hidden = false;
    viewSwitcher.hidden = false;
    btnHome.hidden = false;
    sourceLabel.textContent = label;
    liveDot.classList.toggle('is-live', kind === 'camera');
    camControls.hidden = kind !== 'camera';
    mediaBar.hidden = kind !== 'video';
    view.classList.toggle('has-media-bar', kind === 'video');
    resStepIdx = isMobileHint && (kind === 'camera' || kind === 'video') ? 1 : 0;
    lowFpsSince = 0;
    lastAnalysisAt = 0;
    minFpsSeen = 0;
    fpsSmooth = 0;
    lagWarning = false;
    lagBanner.hidden = true;
    say('');

    // Live camera opens in minimal distraction-free Drive View; demos/photos open in Lab View
    setUiMode(kind === 'camera' ? 'drive' : 'lab');

    if (kind === 'video') {
      mbPlay.textContent = 'Pause';
      mbPlay.setAttribute('aria-pressed', 'false');
      mbLoop.setAttribute('aria-pressed', video.loop ? 'true' : 'false');
    }

    if (!running) {
      running = true;
      rafId = requestAnimationFrame(loop);
    }
  }

  function goHome() {
    stopActiveSources();
    sourceKind = 'none';
    activeSrc = null;
    startSec.hidden = false;
    overlay.hidden = true;
    topStatus.hidden = true;
    viewSwitcher.hidden = true;
    driveModeFab.hidden = true;
    driveCornerTools.hidden = true;
    btnHome.hidden = true;
    glareBanner.hidden = true;
    alertStrip.hidden = true;
    lagBanner.hidden = true;
    lastAlertText = '';
    setUiMode('drive');
    say('');
  }

  // ---------------- Camera Controls ----------------
  function inspectCameraCapabilities(stream) {
    const track = stream.getVideoTracks()[0];
    if (!track || typeof track.getCapabilities !== 'function') return;
    const caps = track.getCapabilities();

    // Request continuous focus, exposure & white-balance where supported so fog doesn't blur/pump
    const advanced = {};
    if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
      advanced.focusMode = 'continuous';
    }
    if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('continuous')) {
      advanced.exposureMode = 'continuous';
    }
    if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('continuous')) {
      advanced.whiteBalanceMode = 'continuous';
    }
    if (Object.keys(advanced).length > 0) {
      track.applyConstraints({ advanced: [advanced] }).catch(() => {});
    }

    if (caps.torch) {
      btnTorch.hidden = false;
    }
    if (caps.zoom && caps.zoom.max > caps.zoom.min) {
      zoomRow.hidden = false;
      const min = Math.max(100, Math.round(caps.zoom.min * 100));
      const max = Math.min(400, Math.round(caps.zoom.max * 100));
      camZoom.min = String(min);
      camZoom.max = String(max);
      camZoom.value = String(min);
      camZoomVal.textContent = (min / 100).toFixed(1) + '\u00d7';
    }
  }

  async function startCamera(requestedFacing = facingMode) {
    if (!initGL()) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      say('Camera requires HTTPS or localhost in a modern browser. Try the built-in demos or upload a video/photo.');
      return;
    }
    stopActiveSources();
    facingMode = requestedFacing;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 }
        },
        audio: false
      });
      activeStream = stream;
      video.srcObject = stream;
      video.loop = false;
      await video.play();
      inspectCameraCapabilities(stream);
      enterSession('camera', video, facingMode === 'environment' ? 'Live Rear Cam' : 'Live Front Cam');
      requestWakeLock();
    } catch (err) {
      console.warn('Camera error:', err);
      say('Camera access unavailable or denied. Allow camera permission, or try the built-in Fog/Night demos.');
    }
  }

  btnCamFlip.onclick = () => {
    const next = facingMode === 'environment' ? 'user' : 'environment';
    startCamera(next);
  };

  btnTorch.onclick = async () => {
    if (!activeStream) return;
    const track = activeStream.getVideoTracks()[0];
    if (!track) return;
    torchOn = !torchOn;
    try {
      await track.applyConstraints({ advanced: [{ torch: torchOn }] });
      btnTorch.setAttribute('aria-pressed', torchOn ? 'true' : 'false');
    } catch {
      torchOn = false;
      btnTorch.setAttribute('aria-pressed', 'false');
      say('Torch is not supported on this camera lens.', 3000);
    }
  };

  camZoom.oninput = async () => {
    const z = Number(camZoom.value) / 100;
    camZoomVal.textContent = z.toFixed(1) + '\u00d7';
    if (!activeStream) return;
    const track = activeStream.getVideoTracks()[0];
    if (!track) return;
    try {
      await track.applyConstraints({ advanced: [{ zoom: z }] });
    } catch { /* ignore unsupported zoom steps */ }
  };

  // ---------------- File Upload (Video / Image) ----------------
  $('fileInput').onchange = (e) => {
    const file = e.target.files && e.target.files[0];
    e.target.value = ''; // Allow re-selecting the exact same file
    if (!file || !initGL()) return;

    stopActiveSources();
    const url = URL.createObjectURL(file);
    activeObjectUrl = url;

    if (file.type.startsWith('image/')) {
      const img = new Image();
      img.onload = () => {
        enterSession('image', img, 'Photo: ' + file.name.slice(0, 22));
      };
      img.onerror = () => {
        stopActiveSources();
        say('Could not load that image file.');
      };
      img.src = url;
    } else {
      video.loop = true;
      video.src = url;
      video.play()
        .then(() => enterSession('video', video, 'Video: ' + file.name.slice(0, 22)))
        .catch(() => {
          stopActiveSources();
          say('This video format cannot be decoded by your browser.');
        });
    }
  };

  // ---------------- Built-in Synthetic Demos ----------------
  function startDemo(kind) {
    if (!initGL()) return;
    stopActiveSources();
    demo.setMode(kind);
    const label =
      kind === 'nightfog'
        ? 'Demo: Winter Night Fog'
        : kind === 'night'
          ? 'Demo: Night Glare'
          : 'Demo: Foggy Highway';
    // Match manual mode cleanly if user is not on Auto
    if (prefs.mode !== 'a') {
      prefs.mode = kind === 'nightfog' ? '2' : kind === 'night' ? '1' : '0';
      syncControlUI();
    }
    const cDemo = demo.render(0.016);
    enterSession('demo', cDemo, label);
    // Show helpful 50/50 split on demo start so before/after impact is instant
    if (prefs.cmp === 0) {
      prefs.cmp = 50;
      syncControlUI();
    }
  }

  $('demoFog').onclick = () => startDemo('fog');
  $('demoNight').onclick = () => startDemo('night');
  $('demoNightFog').onclick = () => startDemo('nightfog');
  $('go').onclick = () => { unlockAudio(); startCamera(facingMode); };
  btnHome.onclick = goHome;
  $('brandHome').onclick = (e) => {
    if (sourceKind !== 'none') {
      e.preventDefault();
      goHome();
    }
  };

  // ---------------- Media Playback Controls ----------------
  mbPlay.onclick = () => {
    if (sourceKind !== 'video') return;
    if (video.paused) {
      video.play().catch(() => {});
      mbPlay.textContent = 'Pause';
      mbPlay.setAttribute('aria-pressed', 'false');
    } else {
      video.pause();
      mbPlay.textContent = 'Play';
      mbPlay.setAttribute('aria-pressed', 'true');
    }
  };

  mbLoop.onclick = () => {
    video.loop = !video.loop;
    mbLoop.setAttribute('aria-pressed', video.loop ? 'true' : 'false');
  };

  mbSeek.addEventListener('pointerdown', () => { seeking = true; });
  mbSeek.addEventListener('pointerup', () => { seeking = false; });
  mbSeek.oninput = () => {
    if (sourceKind === 'video' && Number.isFinite(video.duration)) {
      video.currentTime = (Number(mbSeek.value) / 1000) * video.duration;
      needsStaticRender = true;
    }
  };

  // ---------------- Main Render Loop ----------------
  function loop(now) {
    rafId = requestAnimationFrame(loop);
    if (!gl || contextLost || !activeSrc || sourceKind === 'none') return;

    const dt = Math.min(0.1, Math.max(0.001, (now - lastFrameAt) / 1000));
    lastFrameAt = now;

    // Advance synthetic animated demo
    if (sourceKind === 'demo') {
      demo.render(dt);
    }

    // Watchdog for frozen live camera
    if (sourceKind === 'camera') {
      if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        lastVideoChangeAt = now;
        if (!msgEl.hidden && msgEl.textContent.startsWith('Camera frozen')) say('');
      } else if (now - lastVideoChangeAt > 900) {
        say('Camera feed paused or frozen — keep eyes on the road.');
        return;
      }
    }

    // Skip redundant GPU uploads on static images / paused videos unless controls changed
    const isStatic = sourceKind === 'image' || (sourceKind === 'video' && video.paused);
    if (isStatic && !needsStaticRender) {
      return;
    }

    const srcW = activeSrc.videoWidth || activeSrc.naturalWidth || activeSrc.width;
    const srcH = activeSrc.videoHeight || activeSrc.naturalHeight || activeSrc.height;
    if (!srcW || !srcH) return;

    const t0 = performance.now();
    const maxW = sourceKind === 'camera' || sourceKind === 'video' ? RES_STEPS[resStepIdx] : 1280;
    const scale = Math.min(1, maxW / srcW);
    const cw = Math.max(2, (srcW * scale) | 0);
    const ch = Math.max(2, (srcH * scale) | 0);

    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
      gl.viewport(0, 0, cw, ch);
      syncOverlayRect();
    }

    // Run DCP/GuidedFilter/CLAHE analysis at ~9 Hz (saves CPU/heat on 30-60fps live feeds)
    if (frameCount === 0 || isStatic || now - lastAnalysisAt >= 110) {
      lastAnalysisAt = now;
      engine.analyse(activeSrc, prefs.mode, dt);
      uploadAnalysisTextures();
    }
    frameCount++;

    gl.activeTexture(gl.TEXTURE0);
    const upW = activeSrc.videoWidth || activeSrc.naturalWidth || activeSrc.width;
    const upH = activeSrc.videoHeight || activeSrc.naturalHeight || activeSrc.height;
    if (texImgW !== upW || texImgH !== upH) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, activeSrc);
      texImgW = upW;
      texImgH = upH;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGB, gl.UNSIGNED_BYTE, activeSrc);
    }

    // In Drive Mode, apply fully automatic tuning; in Lab Mode, obey user sliders
    const autoTune = uiMode === 'drive' ? engine.getAutoTuning() : null;
    const effStrength = autoTune ? autoTune.strength : prefs.strength;
    const effGlareCut = autoTune ? autoTune.glareCut : prefs.glareCut;
    const effWarm = autoTune ? autoTune.warm : prefs.warm;
    const effEdge = autoTune ? autoTune.edge : prefs.edge;
    const effCmp = uiMode === 'drive' ? 0 : prefs.cmp;

    const themeRgb = (THEMES[prefs.theme] || THEMES.cyan).rgb;
    gl.uniform2f(uniforms.uPx, 1 / cw, 1 / ch);
    gl.uniform3fv(uniforms.uA, engine.A);
    gl.uniform1f(uniforms.uDehaze, engine.dehazeBlend);
    gl.uniform1f(uniforms.uNight, engine.nightBlend);
    gl.uniform1f(uniforms.uStrength, effStrength / 100);
    gl.uniform1f(uniforms.uGlareCut, effGlareCut / 100);
    gl.uniform1f(uniforms.uWarm, effWarm / 100);
    gl.uniform1f(uniforms.uExposure, (autoTune ? autoTune.exposure : prefs.exposure) / 100);
    gl.uniform1f(uniforms.uEdge, effEdge / 100);
    gl.uniform3f(uniforms.uEdgeColor, themeRgb[0], themeRgb[1], themeRgb[2]);
    gl.uniform1f(uniforms.uCmp, effCmp / 100);
    gl.uniform1f(uniforms.uCompareActive, effCmp > 0 && effCmp < 100 ? 1.0 : 0.0);
    gl.uniform1f(uniforms.uMirror, prefs.mirror ? 1.0 : 0.0);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    needsStaticRender = false;

    // Run non-blocking on-device AI hazard detector on the CLEARWAY-ENHANCED frame
    // (called synchronously right after drawArrays so preserveDrawingBuffer:false stays valid!)
    if (detector && detector.enabled && detector.status === 'ready') {
      detector.tick(canvas, now);
      detector.drawBoxes(hazardCanvas, prefs.mirror);
    }

    // Smoothed timing metrics
    const renderMs = performance.now() - t0;
    msSmooth = msSmooth ? msSmooth * 0.85 + renderMs * 0.15 : renderMs;
    const instFps = Math.min(120, 1 / dt);
    fpsSmooth = fpsSmooth ? fpsSmooth * 0.88 + instFps * 0.12 : instFps;

    // Adaptive resolution & <15 fps real-road lag guard on live camera/video
    const isLiveStream = sourceKind === 'camera' || (sourceKind === 'video' && !video.paused);
    if (isLiveStream && frameCount > 15) {
      if (minFpsSeen === 0 || fpsSmooth < minFpsSeen) minFpsSeen = fpsSmooth;
      if (fpsSmooth < 18 && now - lastScaleChangeAt > 2000 && resStepIdx < RES_STEPS.length - 1) {
        resStepIdx++;
        lastScaleChangeAt = now;
      }
      if (fpsSmooth < 15) {
        if (!lowFpsSince) lowFpsSince = now;
        if (now - lowFpsSince > 1500) lagWarning = true;
      } else {
        lowFpsSince = 0;
        lagWarning = false;
      }
    } else {
      lagWarning = false;
    }

    // Update video scrubber
    if (sourceKind === 'video' && Number.isFinite(video.duration) && !seeking) {
      mbSeek.value = String(Math.round((video.currentTime / video.duration) * 1000));
      mbTime.textContent = formatTime(video.currentTime) + ' / ' + formatTime(video.duration);
    }

    // Throttled HUD updates (~4 Hz for readability)
    if (now - lastHudUpdate > 240 || isStatic) {
      lastHudUpdate = now;
      const modeText =
        engine.modeTarget === 2 ? 'Night Fog' : engine.modeTarget === 1 ? 'Night' : 'Fog';
      const hazePct = Math.round(engine.haze * 100);
      const glarePct = Math.round(engine.glare * 100);
      const speedText = gpsSpeedKmh !== null ? gpsSpeedKmh + ' km/h' : 'Speed --';

      dbMode.textContent = modeText;
      dbVis.textContent = engine.visibility.label;
      dbSpeed.textContent = speedText;
      dbSpeedWrap.hidden = false;

      // Single big thumb-size Day / Night / Auto button (bottom-right)
      if (prefs.mode === 'a') {
        fabLabel.textContent = 'AUTO';
        driveModeFab.className = 'is-auto';
      } else if (prefs.mode === '0') {
        fabLabel.textContent = 'DAY';
        driveModeFab.className = 'is-day';
      } else {
        fabLabel.textContent = 'NIGHT';
        driveModeFab.className = 'is-night';
      }

      // Red warning strip priority:
      // 1. SLOW DOWN (GPS speed vs visibility)
      // 2. On-device AI hazard (ANIMAL ON ROAD / PERSON AHEAD / BIKE / TRUCK / BUS / VEHICLE)
      // 3. Offline optical taillight fallback (VEHICLE AHEAD)
      const speedWarn = engine.checkSpeedWarning(gpsSpeedKmh);
      const aiHazard = detector && detector.enabled ? detector.topHazard : null;
      const alertText =
        speedWarn ||
        (aiHazard ? aiHazard.alert : '') ||
        (engine.vehicleAhead ? 'VEHICLE AHEAD' : '');
      if (alertText) {
        alertStripText.textContent = alertText;
        alertStrip.hidden = false;
        const urgent =
          alertText === 'SLOW DOWN' ||
          alertText === 'ANIMAL ON ROAD' ||
          alertText === 'PERSON AHEAD' ||
          (aiHazard && aiHazard.isUrgent);
        if (alertText !== lastAlertText || uiMode === 'drive') {
          playAlertBeep(urgent);
        }
        lastAlertText = alertText;
      } else {
        alertStrip.hidden = true;
        lastAlertText = '';
      }

            // Full Lab cards (driver-meaningful; no developer timing in driving context)
      $('statVis').textContent = engine.visibility.label;
      $('statHaze').textContent = (engine.visibility.detail || '') + (engine.visibility.detail ? ' | ' : '') + 'Haze ' + hazePct + '%';
      $('statMode').textContent = modeText;
      $('statReason').textContent = engine.autoReason;

      $('statGlare').textContent = glarePct > 42 ? 'High' : glarePct > 18 ? 'Mod' : 'Low';
      $('statGlarePct').textContent = glarePct + '%';
      glarePill.classList.toggle('is-alert', engine.glareAlert);

      $('statRangeLabel').textContent = 'Speed';
      $('statRange').textContent = gpsSpeedKmh !== null ? speedText : '--';
      $('statSpeedSub').textContent = gpsSpeedKmh !== null ? 'GPS on' : 'GPS off';

      const minNote = minFpsSeen > 0 && !isStatic ? ' (min ' + Math.round(minFpsSeen) + ')' : '';
      qfFps.textContent = isStatic ? '' : Math.round(fpsSmooth) + ' fps' + minNote;

      glareBanner.hidden = !engine.glareAlert;
      lagBanner.hidden = !lagWarning;
      if (lagWarning) {
        lagBanner.textContent = `Low FPS (${Math.round(fpsSmooth)} fps) - frame delay. Look at the road.`;
      }
    }
  }

  // ---------------- Camera Controls ----------------
  function inspectCameraCapabilities(stream) {
    const track = stream.getVideoTracks()[0];
    if (!track || typeof track.getCapabilities !== 'function') return;
    const caps = track.getCapabilities();

    // Request continuous focus, exposure & white-balance where supported so fog doesn't blur/pump
    const advanced = {};
    if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
      advanced.focusMode = 'continuous';
    }
    if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('continuous')) {
      advanced.exposureMode = 'continuous';
    }
    if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('continuous')) {
      advanced.whiteBalanceMode = 'continuous';
    }
    if (Object.keys(advanced).length > 0) {
      track.applyConstraints({ advanced: [advanced] }).catch(() => {});
    }

    if (caps.torch) {
      btnTorch.hidden = false;
    }
    if (caps.zoom && caps.zoom.max > caps.zoom.min) {
      zoomRow.hidden = false;
      const min = Math.max(100, Math.round(caps.zoom.min * 100));
      const max = Math.min(400, Math.round(caps.zoom.max * 100));
      camZoom.min = String(min);
      camZoom.max = String(max);
      camZoom.value = String(min);
      camZoomVal.textContent = (min / 100).toFixed(1) + '\u00d7';
    }
  }

  async function startCamera(requestedFacing = facingMode) {
    if (!initGL()) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      say('Camera requires HTTPS or localhost in a modern browser. Try the built-in demos or upload a video/photo.');
      return;
    }
    stopActiveSources();
    facingMode = requestedFacing;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 }
        },
        audio: false
      });
      activeStream = stream;
      video.srcObject = stream;
      video.loop = false;
      await video.play();
      inspectCameraCapabilities(stream);
      enterSession('camera', video, facingMode === 'environment' ? 'Live Rear Cam' : 'Live Front Cam');
      requestWakeLock();
    } catch (err) {
      console.warn('Camera error:', err);
      say('Camera access unavailable or denied. Allow camera permission, or try the built-in Fog/Night demos.');
    }
  }

  btnCamFlip.onclick = () => {
    const next = facingMode === 'environment' ? 'user' : 'environment';
    startCamera(next);
  };

  btnTorch.onclick = async () => {
    if (!activeStream) return;
    const track = activeStream.getVideoTracks()[0];
    if (!track) return;
    torchOn = !torchOn;
    try {
      await track.applyConstraints({ advanced: [{ torch: torchOn }] });
      btnTorch.setAttribute('aria-pressed', torchOn ? 'true' : 'false');
    } catch {
      torchOn = false;
      btnTorch.setAttribute('aria-pressed', 'false');
      say('Torch is not supported on this camera lens.', 3000);
    }
  };

  camZoom.oninput = async () => {
    const z = Number(camZoom.value) / 100;
    camZoomVal.textContent = z.toFixed(1) + '\u00d7';
    if (!activeStream) return;
    const track = activeStream.getVideoTracks()[0];
    if (!track) return;
    try {
      await track.applyConstraints({ advanced: [{ zoom: z }] });
    } catch { /* ignore unsupported zoom steps */ }
  };

  // ---------------- File Upload (Video / Image) ----------------
  $('fileInput').onchange = (e) => {
    const file = e.target.files && e.target.files[0];
    e.target.value = ''; // Allow re-selecting the exact same file
    if (!file || !initGL()) return;

    stopActiveSources();
    const url = URL.createObjectURL(file);
    activeObjectUrl = url;

    if (file.type.startsWith('image/')) {
      const img = new Image();
      img.onload = () => {
        enterSession('image', img, 'Photo: ' + file.name.slice(0, 22));
      };
      img.onerror = () => {
        stopActiveSources();
        say('Could not load that image file.');
      };
      img.src = url;
    } else {
      video.loop = true;
      video.src = url;
      video.play()
        .then(() => enterSession('video', video, 'Video: ' + file.name.slice(0, 22)))
        .catch(() => {
          stopActiveSources();
          say('This video format cannot be decoded by your browser.');
        });
    }
  };

  // ---------------- Built-in Synthetic Demos ----------------
  function startDemo(kind) {
    if (!initGL()) return;
    stopActiveSources();
    demo.setMode(kind);
    const label =
      kind === 'nightfog'
        ? 'Demo: Winter Night Fog'
        : kind === 'night'
          ? 'Demo: Night Glare'
          : 'Demo: Foggy Highway';
    // Match manual mode cleanly if user is not on Auto
    if (prefs.mode !== 'a') {
      prefs.mode = kind === 'nightfog' ? '2' : kind === 'night' ? '1' : '0';
      syncControlUI();
    }
    const cDemo = demo.render(0.016);
    enterSession('demo', cDemo, label);
    // Show helpful 50/50 split on demo start so before/after impact is instant
    if (prefs.cmp === 0) {
      prefs.cmp = 50;
      syncControlUI();
    }
  }

  $('demoFog').onclick = () => startDemo('fog');
  $('demoNight').onclick = () => startDemo('night');
  $('demoNightFog').onclick = () => startDemo('nightfog');
  $('go').onclick = () => { unlockAudio(); startCamera(facingMode); };
  btnHome.onclick = goHome;
  $('brandHome').onclick = (e) => {
    if (sourceKind !== 'none') {
      e.preventDefault();
      goHome();
    }
  };

  // ---------------- Media Playback Controls ----------------
  mbPlay.onclick = () => {
    if (sourceKind !== 'video') return;
    if (video.paused) {
      video.play().catch(() => {});
      mbPlay.textContent = 'Pause';
      mbPlay.setAttribute('aria-pressed', 'false');
    } else {
      video.pause();
      mbPlay.textContent = 'Play';
      mbPlay.setAttribute('aria-pressed', 'true');
    }
  };

  mbLoop.onclick = () => {
    video.loop = !video.loop;
    mbLoop.setAttribute('aria-pressed', video.loop ? 'true' : 'false');
  };

  mbSeek.addEventListener('pointerdown', () => { seeking = true; });
  mbSeek.addEventListener('pointerup', () => { seeking = false; });
  mbSeek.oninput = () => {
    if (sourceKind === 'video' && Number.isFinite(video.duration)) {
      video.currentTime = (Number(mbSeek.value) / 1000) * video.duration;
      needsStaticRender = true;
    }
  };

  // ---------------- Main Render Loop ----------------
  function loop(now) {
    rafId = requestAnimationFrame(loop);
    if (!gl || contextLost || !activeSrc || sourceKind === 'none') return;

    const dt = Math.min(0.1, Math.max(0.001, (now - lastFrameAt) / 1000));
    lastFrameAt = now;

    // Advance synthetic animated demo
    if (sourceKind === 'demo') {
      demo.render(dt);
    }

    // Watchdog for frozen live camera
    if (sourceKind === 'camera') {
      if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        lastVideoChangeAt = now;
        if (!msgEl.hidden && msgEl.textContent.startsWith('Camera frozen')) say('');
      } else if (now - lastVideoChangeAt > 900) {
        say('Camera feed paused or frozen — keep eyes on the road.');
        return;
      }
    }

    // Skip redundant GPU uploads on static images / paused videos unless controls changed
    const isStatic = sourceKind === 'image' || (sourceKind === 'video' && video.paused);
    if (isStatic && !needsStaticRender) {
      return;
    }

    const srcW = activeSrc.videoWidth || activeSrc.naturalWidth || activeSrc.width;
    const srcH = activeSrc.videoHeight || activeSrc.naturalHeight || activeSrc.height;
    if (!srcW || !srcH) return;

    const t0 = performance.now();
    const maxW = sourceKind === 'camera' || sourceKind === 'video' ? RES_STEPS[resStepIdx] : 1280;
    const scale = Math.min(1, maxW / srcW);
    const cw = Math.max(2, (srcW * scale) | 0);
    const ch = Math.max(2, (srcH * scale) | 0);

    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
      gl.viewport(0, 0, cw, ch);
      syncOverlayRect();
    }

    // Run DCP/GuidedFilter/CLAHE analysis at ~9 Hz (saves CPU/heat on 30-60fps live feeds)
    if (frameCount === 0 || isStatic || now - lastAnalysisAt >= 110) {
      lastAnalysisAt = now;
      engine.analyse(activeSrc, prefs.mode, dt);
      uploadAnalysisTextures();
    }
    frameCount++;

    gl.activeTexture(gl.TEXTURE0);
    const upW = activeSrc.videoWidth || activeSrc.naturalWidth || activeSrc.width;
    const upH = activeSrc.videoHeight || activeSrc.naturalHeight || activeSrc.height;
    if (texImgW !== upW || texImgH !== upH) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, activeSrc);
      texImgW = upW;
      texImgH = upH;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGB, gl.UNSIGNED_BYTE, activeSrc);
    }

    // In Drive Mode, apply fully automatic tuning; in Lab Mode, obey user sliders
    const autoTune = uiMode === 'drive' ? engine.getAutoTuning() : null;
    const effStrength = autoTune ? autoTune.strength : prefs.strength;
    const effGlareCut = autoTune ? autoTune.glareCut : prefs.glareCut;
    const effWarm = autoTune ? autoTune.warm : prefs.warm;
    const effEdge = autoTune ? autoTune.edge : prefs.edge;
    const effCmp = uiMode === 'drive' ? 0 : prefs.cmp;

    const themeRgb = (THEMES[prefs.theme] || THEMES.cyan).rgb;
    gl.uniform2f(uniforms.uPx, 1 / cw, 1 / ch);
    gl.uniform3fv(uniforms.uA, engine.A);
    gl.uniform1f(uniforms.uDehaze, engine.dehazeBlend);
    gl.uniform1f(uniforms.uNight, engine.nightBlend);
    gl.uniform1f(uniforms.uStrength, effStrength / 100);
    gl.uniform1f(uniforms.uGlareCut, effGlareCut / 100);
    gl.uniform1f(uniforms.uWarm, effWarm / 100);
    gl.uniform1f(uniforms.uExposure, (autoTune ? autoTune.exposure : prefs.exposure) / 100);
    gl.uniform1f(uniforms.uEdge, effEdge / 100);
    gl.uniform3f(uniforms.uEdgeColor, themeRgb[0], themeRgb[1], themeRgb[2]);
    gl.uniform1f(uniforms.uCmp, effCmp / 100);
    gl.uniform1f(uniforms.uCompareActive, effCmp > 0 && effCmp < 100 ? 1.0 : 0.0);
    gl.uniform1f(uniforms.uMirror, prefs.mirror ? 1.0 : 0.0);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    needsStaticRender = false;

    // Run non-blocking on-device AI hazard detector on the CLEARWAY-ENHANCED frame
    // (called synchronously right after drawArrays so preserveDrawingBuffer:false stays valid!)
    if (detector && detector.enabled && detector.status === 'ready') {
      detector.tick(canvas, now);
      detector.drawBoxes(hazardCanvas, prefs.mirror);
    }

    // Smoothed timing metrics
    const renderMs = performance.now() - t0;
    msSmooth = msSmooth ? msSmooth * 0.85 + renderMs * 0.15 : renderMs;
    const instFps = Math.min(120, 1 / dt);
    fpsSmooth = fpsSmooth ? fpsSmooth * 0.88 + instFps * 0.12 : instFps;

    // Adaptive resolution & <15 fps real-road lag guard on live camera/video
    const isLiveStream = sourceKind === 'camera' || (sourceKind === 'video' && !video.paused);
    if (isLiveStream && frameCount > 15) {
      if (minFpsSeen === 0 || fpsSmooth < minFpsSeen) minFpsSeen = fpsSmooth;
      if (fpsSmooth < 18 && now - lastScaleChangeAt > 2000 && resStepIdx < RES_STEPS.length - 1) {
        resStepIdx++;
        lastScaleChangeAt = now;
      }
      if (fpsSmooth < 15) {
        if (!lowFpsSince) lowFpsSince = now;
        if (now - lowFpsSince > 1500) lagWarning = true;
      } else {
        lowFpsSince = 0;
        lagWarning = false;
      }
    } else {
      lagWarning = false;
    }

    // Update video scrubber
    if (sourceKind === 'video' && Number.isFinite(video.duration) && !seeking) {
      mbSeek.value = String(Math.round((video.currentTime / video.duration) * 1000));
      mbTime.textContent = formatTime(video.currentTime) + ' / ' + formatTime(video.duration);
    }

    // Throttled HUD updates (~4 Hz for readability)
    if (now - lastHudUpdate > 240 || isStatic) {
      lastHudUpdate = now;
      const modeText =
        engine.modeTarget === 2 ? 'Night Fog' : engine.modeTarget === 1 ? 'Night' : 'Fog';
      const hazePct = Math.round(engine.haze * 100);
      const glarePct = Math.round(engine.glare * 100);
      const speedText = gpsSpeedKmh !== null ? gpsSpeedKmh + ' km/h' : 'Speed --';

      dbMode.textContent = modeText;
      dbVis.textContent = engine.visibility.label;
      dbSpeed.textContent = speedText;
      dbSpeedWrap.hidden = false;

      // Single big thumb-size Day / Night / Auto button (bottom-right)
      if (prefs.mode === 'a') {
        fabLabel.textContent = 'AUTO';
        driveModeFab.className = 'is-auto';
      } else if (prefs.mode === '0') {
        fabLabel.textContent = 'DAY';
        driveModeFab.className = 'is-day';
      } else {
        fabLabel.textContent = 'NIGHT';
        driveModeFab.className = 'is-night';
      }

      // Red warning strip priority:
      // 1. SLOW DOWN (GPS speed vs visibility)
      // 2. On-device AI hazard (ANIMAL ON ROAD / PERSON AHEAD / BIKE / TRUCK / BUS / VEHICLE)
      // 3. Offline optical taillight fallback (VEHICLE AHEAD)
      const speedWarn = engine.checkSpeedWarning(gpsSpeedKmh);
      const aiHazard = detector && detector.enabled ? detector.topHazard : null;
      const alertText =
        speedWarn ||
        (aiHazard ? aiHazard.alert : '') ||
        (engine.vehicleAhead ? 'VEHICLE AHEAD' : '');
      if (alertText) {
        alertStripText.textContent = alertText;
        alertStrip.hidden = false;
        const urgent =
          alertText === 'SLOW DOWN' ||
          alertText === 'ANIMAL ON ROAD' ||
          alertText === 'PERSON AHEAD' ||
          (aiHazard && aiHazard.isUrgent);
        if (alertText !== lastAlertText || uiMode === 'drive') {
          playAlertBeep(urgent);
        }
        lastAlertText = alertText;
      } else {
        alertStrip.hidden = true;
        lastAlertText = '';
      }

      // Full Lab cards (driver-meaningful range/speed instead of "Static 37.6ms")
      $('statVis').textContent = engine.visibility.label;
      $('statHaze').textContent = 'Haze ' + hazePct + '%';
      $('statMode').textContent = modeText;
      $('statReason').textContent = engine.autoReason;

      $('statGlare').textContent = glarePct > 42 ? 'High' : glarePct > 18 ? 'Mod' : 'Low';
      $('statGlarePct').textContent = glarePct + '%';
      glarePill.classList.toggle('is-alert', engine.glareAlert);

      if (speedText) {
        $('statRangeLabel').textContent = 'GPS Speed';
        $('statRange').textContent = speedText;
        $('statSpeedSub').textContent = 'Vis ' + engine.visMetersLabel + ' est.';
      } else {
        $('statRangeLabel').textContent = 'Est. Range';
        $('statRange').textContent = engine.visMetersLabel;
        $('statSpeedSub').textContent = 'Contrast est.';
      }

      // Compact developer readout in Lab quick bar only (with min FPS for field tests)
      const minNote = minFpsSeen > 0 && !isStatic ? ' (min ' + Math.round(minFpsSeen) + ')' : '';
      qfFps.textContent = isStatic
        ? 'Static · ' + msSmooth.toFixed(0) + 'ms'
        : Math.round(fpsSmooth) + ' fps' + minNote + ' · ' + cw + 'px';

      glareBanner.hidden = !engine.glareAlert;
      lagBanner.hidden = !lagWarning;
      if (lagWarning) {
        lagBanner.textContent = `Low FPS (${Math.round(fpsSmooth)} fps) — frame delay! Look directly at the road.`;
      }
    }
  }

  // ---------------- Interactive Draggable Compare Wipe ----------------
  let draggingWipe = false;
  function updateWipeFromClientX(clientX) {
    const rect = compareLayer.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, Math.round(((clientX - rect.left) / rect.width) * 100)));
    prefs.cmp = pct;
    syncControlUI();
    savePrefs();
  }

  compareLayer.addEventListener('pointerdown', (e) => {
    if (e.target.closest('#quickFloat')) return;
    draggingWipe = true;
    compareLayer.setPointerCapture(e.pointerId);
    updateWipeFromClientX(e.clientX);
  });

  compareLayer.addEventListener('pointermove', (e) => {
    if (!draggingWipe) return;
    updateWipeFromClientX(e.clientX);
  });

  compareLayer.addEventListener('pointerup', (e) => {
    draggingWipe = false;
    try { compareLayer.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
  });

  compareLayer.addEventListener('pointercancel', () => { draggingWipe = false; });

  compareLayer.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') {
      prefs.cmp = Math.max(0, prefs.cmp - 5);
      syncControlUI();
      savePrefs();
    } else if (e.key === 'ArrowRight') {
      prefs.cmp = Math.min(100, prefs.cmp + 5);
      syncControlUI();
      savePrefs();
    }
  });

  // ---------------- Snapshot Capture (PNG) ----------------
  function captureSnapshot() {
    if (!gl || !activeSrc || sourceKind === 'none') return;
    const w = canvas.width;
    const h = canvas.height;
    const sideBySide = !!snapSideBySide.checked;

    const out = document.createElement('canvas');
    out.width = sideBySide ? w * 2 : w;
    out.height = h + 42; // Room for clean telemetry footer bar
    const ctx = out.getContext('2d');

    ctx.fillStyle = '#040911';
    ctx.fillRect(0, 0, out.width, out.height);

    // Ensure latest frame is drawn synchronously right before readback (works with preserveDrawingBuffer: false)
    const themeHex = (THEMES[prefs.theme] || THEMES.cyan).hex;
    if (sideBySide) {
      const prevCmp = prefs.cmp;
      ctx.save();
      if (prefs.mirror) {
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(activeSrc, 0, 0, w, h);
      ctx.restore();
      prefs.cmp = 0;
      renderSingleImmediate();
      ctx.drawImage(canvas, w, 0, w, h);
      prefs.cmp = prevCmp;
      renderSingleImmediate();

      // Divider & labels
      ctx.fillStyle = themeHex;
      ctx.fillRect(w - 1, 0, 2, h);
      drawBadge(ctx, 'ORIGINAL', 14, 14, '#e9f7ff', 'rgba(4,9,17,0.78)');
      drawBadge(ctx, 'CLEARWAY PRO', w + 14, 14, themeHex, 'rgba(4,9,17,0.78)');
    } else {
      renderSingleImmediate();
      ctx.drawImage(canvas, 0, 0, w, h);
    }

    // Stamp bar
    ctx.fillStyle = '#081320';
    ctx.fillRect(0, h, out.width, 42);
    ctx.fillStyle = '#ebf6ff';
    ctx.font = '600 16px "Chakra Petch", system-ui, sans-serif';
    const modeName =
      engine.modeTarget === 2
        ? 'Winter Night Fog'
        : engine.modeTarget === 1
          ? 'Night Anti-Glare'
          : 'Fog Dehaze';
    const stamp = `ClearWay Pro  ·  ${modeName}  ·  ${engine.visibility.label}  ·  Haze ${Math.round(engine.haze * 100)}%  ·  ${new Date().toLocaleString()}`;
    ctx.fillText(stamp, 16, h + 27);

    const a = document.createElement('a');
    a.href = out.toDataURL('image/png');
    const fileTag = engine.modeTarget === 2 ? 'night-fog' : engine.modeTarget === 1 ? 'night' : 'fog';
    a.download = `clearway-${fileTag}-${Date.now()}.png`;
    a.click();
    say('Snapshot saved as PNG.', 2600);
  }

  function drawBadge(ctx, text, x, y, fg, bg) {
    ctx.font = '700 14px "Chakra Petch", system-ui, sans-serif';
    const tw = ctx.measureText(text).width;
    ctx.fillStyle = bg;
    ctx.fillRect(x, y, tw + 16, 26);
    ctx.fillStyle = fg;
    ctx.fillText(text, x + 8, y + 18);
  }

  function renderSingleImmediate() {
    if (!gl || !activeSrc) return;
    const themeRgb = (THEMES[prefs.theme] || THEMES.cyan).rgb;
    gl.uniform1f(uniforms.uCmp, prefs.cmp / 100);
    gl.uniform1f(uniforms.uCompareActive, prefs.cmp > 0 && prefs.cmp < 100 ? 1.0 : 0.0);
    gl.uniform3f(uniforms.uEdgeColor, themeRgb[0], themeRgb[1], themeRgb[2]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // ---------------- Wire Controls & Listeners ----------------
  document.querySelectorAll('[data-theme-set]').forEach((btn) => {
    btn.onclick = () => applyTheme(btn.dataset.themeSet);
  });

  document.querySelectorAll('[data-ui-set]').forEach((btn) => {
    btn.onclick = () => setUiMode(btn.dataset.uiSet);
  });

  // One big thumb-size bottom-right button: cycles AUTO -> DAY -> NIGHT (with Night Fog dehaze)
  driveModeFab.onclick = () => {
    unlockAudio();
    if (prefs.mode === 'a') prefs.mode = '0';      // DAY (fog dehaze)
    else if (prefs.mode === '0') prefs.mode = '2'; // NIGHT (shadow lift + glare + night fog dehaze)
    else prefs.mode = 'a';                         // AUTO
    syncControlUI();
    savePrefs();
  };

  btnDriveAi.onclick = toggleAi;
  qfAi.onclick = toggleAi;
  btnDriveGps.onclick = () => { unlockAudio(); toggleGps(); };
  btnDriveBeep.onclick = () => {
    unlockAudio();
    beepEnabled = !beepEnabled;
    btnDriveBeep.setAttribute('aria-pressed', beepEnabled ? 'true' : 'false');
    say(beepEnabled ? 'Warning beep ON' : 'Warning beep muted', 1600);
  };
  btnDriveToLab.onclick = () => setUiMode('lab');

  document.querySelectorAll('[data-m]').forEach((btn) => {
    btn.onclick = () => {
      prefs.mode = btn.dataset.m;
      syncControlUI();
      savePrefs();
    };
  });

  document.querySelectorAll('[data-cmp]').forEach((btn) => {
    btn.onclick = () => {
      prefs.cmp = Number(btn.dataset.cmp);
      syncControlUI();
      savePrefs();
    };
  });

  const bindSlider = (el, key) => {
    el.oninput = () => {
      prefs[key] = Number(el.value);
      syncControlUI();
      savePrefs();
    };
  };

  bindSlider(slStrength, 'strength');
  bindSlider(slCmp, 'cmp');
  bindSlider(slGlare, 'glareCut');
  bindSlider(slWarm, 'warm');
  bindSlider(slExposure, 'exposure');
  bindSlider(slEdge, 'edge');

  snapSideBySide.onchange = () => {
    prefs.snapSideBySide = snapSideBySide.checked;
    savePrefs();
  };

  btnTune.onclick = () => {
    const open = tuneDrawer.hidden;
    tuneDrawer.hidden = !open;
    btnTune.setAttribute('aria-expanded', open ? 'true' : 'false');
    btnTune.innerHTML = open ? 'Tune &#x25B4;' : 'Tune &#x25BE;';
    requestAnimationFrame(syncOverlayRect);
  };

  btnReset.onclick = () => {
    const themeKeep = prefs.theme;
    prefs = Object.assign({}, DEFAULTS, { theme: themeKeep });
    syncControlUI();
    savePrefs();
    say('Controls reset to defaults.', 2000);
  };

  qfCompare.onclick = () => {
    prefs.cmp = prefs.cmp === 50 ? 0 : 50;
    syncControlUI();
    savePrefs();
  };

  qfEdge.onclick = () => {
    prefs.edge = prefs.edge > 0 ? 0 : 65;
    syncControlUI();
    savePrefs();
  };

  qfMirror.onclick = () => {
    prefs.mirror = !prefs.mirror;
    syncControlUI();
    savePrefs();
  };

  qfSnap.onclick = captureSnapshot;

  btnFullscreen.onclick = () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  };

  document.addEventListener('fullscreenchange', () => {
    btnFullscreen.setAttribute('aria-pressed', document.fullscreenElement ? 'true' : 'false');
    btnFullscreen.textContent = document.fullscreenElement ? 'Exit' : 'Full';
    setTimeout(syncOverlayRect, 60);
  });

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && sourceKind === 'camera') {
      video.play().catch(() => {});
      requestWakeLock();
    }
  });

  // Keyboard Shortcuts
  document.addEventListener('keydown', (e) => {
    const tag = e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;

    const k = e.key.toLowerCase();
    if (k === 'm') {
      const order = ['a', '0', '1', '2'];
      prefs.mode = order[(order.indexOf(prefs.mode) + 1) % order.length];
      syncControlUI();
      savePrefs();
    } else if (k === 'c') {
      qfCompare.click();
    } else if (k === 'e') {
      qfEdge.click();
    } else if (k === 'h') {
      qfMirror.click();
    } else if (k === 's' && sourceKind !== 'none') {
      e.preventDefault();
      captureSnapshot();
    } else if (k === 't') {
      const order = ['cyan', 'amber', 'red'];
      applyTheme(order[(order.indexOf(prefs.theme) + 1) % order.length]);
    } else if (k === 'f') {
      btnFullscreen.click();
    } else if (k === ' ' && sourceKind === 'video') {
      e.preventDefault();
      mbPlay.click();
    }
  });

  // ---------------- Boot ----------------
  applyTheme(prefs.theme);
  syncControlUI();
  setUiMode('drive');
})();
