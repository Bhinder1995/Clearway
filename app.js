/**
 * ClearWay v3 — Clean Application Orchestrator
 * Uses ClearWayRenderer (WebGL), ClearWayEngine (DCP/CLAHE/Metrics),
 * ClearWayDemo (realistic animated scenes), and ClearWayDetector (WASM/AI).
 */
(function () {
  const $ = (id) => document.getElementById(id);

  const STORE_KEY = 'clearway_v3_prefs';
  const THEMES = {
    slate: { rgb: [0.30, 0.82, 0.88], hex: '#4dd0e1', bg: '#070b10' },
    amber: { rgb: [1.00, 0.71, 0.33], hex: '#ffb454', bg: '#0a0704' },
    red:   { rgb: [0.91, 0.33, 0.31], hex: '#e8554e', bg: '#080303' }
  };

  const DEFAULTS = {
    theme: 'slate',
    autoNightTheme: true,
    mode: 'a',
    strength: 72,
    cmp: 0,
    glareCut: 75,
    warm: 20,
    exposure: 0,
    edge: 0,
    mirror: false,
    snapSideBySide: true,
    audioMode: 'voice', // 'voice' | 'beep' | 'mute'
    aiSens: 55
  };

  // DOM References
  const stageWrap = $('stage-wrap');
  const view = $('view');
  const canvas = $('c');
  const hazardCanvas = $('hazardCanvas');
  const overlay = $('canvasOverlay');
  const dropOverlay = $('dropOverlay');
  const horizonGuide = $('horizonGuide');
  const rawBadge = $('rawBadge');
  const startSec = $('start');
  const msgEl = $('msg');

  const viewSwitcher = $('viewSwitcher');
  const studioRibbon = $('studioRibbon');
  const liveDot = $('liveDot');
  const sourceLabel = $('sourceLabel');
  const glarePill = $('glarePill');
  const btnHome = $('btnHome');
  const btnInstall = $('btnInstall');
  const panel = $('panel');

  const driveBar = $('driveBar');
  const dbMode = $('dbMode');
  const dbVis = $('dbVis');
  const dbSpeed = $('dbSpeed');
  const btnDriveExit = $('btnDriveExit');
  const alertStrip = $('alertStrip');
  const alertStripText = $('alertStripText');
  const lagBanner = $('lagBanner');
  const driveDock = $('driveDock');
  const btnDriveAi = $('btnDriveAi');
  const driveAiLabel = $('driveAiLabel');
  const btnDriveGps = $('btnDriveGps');
  const btnDriveAudio = $('btnDriveAudio');
  const driveAudioIcon = $('driveAudioIcon');
  const driveAudioLabel = $('driveAudioLabel');
  const btnDriveToLab = $('btnDriveToLab');
  const driveModeFab = $('driveModeFab');
  const fabLabel = $('fabLabel');

  const compareLayer = $('compareLayer');
  const compareHandle = $('compareHandle');
  const tagRaw = $('tagRaw');
  const tagPro = $('tagPro');

  const mediaBar = $('mediaBar');
  const mbPlay = $('mbPlay');
  const mbSeek = $('mbSeek');
  const mbTime = $('mbTime');
  const mbLoop = $('mbLoop');

  const slStrength = $('k');
  const slCmp = $('cmp');
  const slGlare = $('glareCut');
  const slWarm = $('warm');
  const slExposure = $('exposure');
  const slEdge = $('edgeLevel');
  const slAiSens = $('aiSens');
  const snapSideBySide = $('snapSideBySide');

  const qfAi = $('qfAi');
  const qfAiLabel = $('qfAiLabel');
  const btnAiQuality = $('btnAiQuality');
  const aiStatusLine = $('aiStatusLine');
  const qfSnap = $('qfSnap');
  const qfMirror = $('qfMirror');
  const qfEdge = $('qfEdge');
  const btnFullscreen = $('btnFullscreen');
  const btnAutoNight = $('btnAutoNight');
  const btnCopyDiag = $('btnCopyDiag');
  const btnCamFlip = $('btnCamFlip');
  const btnTorch = $('btnTorch');
  const zoomRow = $('zoomRow');
  const camZoom = $('camZoom');
  const camZoomVal = $('camZoomVal');
  const diagSummary = $('diagSummary');
  const qfFps = $('qfFps');

  // Core Modules
  const engine = new window.ClearWayEngine();
  const demo = new window.ClearWayDemo(960, 540);
  const detector = window.ClearWayDetector ? new window.ClearWayDetector() : null;
  const renderer = new window.ClearWayRenderer(
    canvas,
    () => say('Graphics context paused — restoring…', 0),
    () => { say('', 0); needsStaticRender = true; }
  );

  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.loop = true;

  // State
  let prefs = loadPrefs();
  let uiMode = 'drive';
  let activeTab = 'modes';
  let sourceKind = 'none';
  let activeSrc = null;
  let activeStream = null;
  let activeObjectUrl = null;
  let facingMode = 'environment';
  let torchOn = false;
  let wakeLock = null;
  let deferredInstall = null;
  let themeManualOverride = false;
  let peekingRaw = false;
  let horizonTimer = 0;

  // GPS & Audio
  let gpsWatchId = null;
  let gpsSpeedKmh = null;
  let gpsActive = false;
  let audioCtx = null;
  let lastBeepAt = 0;
  let lastVoiceAt = 0;
  let lastAlertText = '';

  // Adaptive Resolution (starts crisp HD on phone, Full HD on desktop, auto-recovers)
  const RES_STEPS = [1920, 1280, 960, 720];
  const isMobileHint = (navigator.maxTouchPoints || 0) > 0 && window.innerWidth <= 920;
  const baseResIdx = isMobileHint ? 1 : 0;
  let resStepIdx = baseResIdx;
  let lowFpsSince = 0;
  let highFpsSince = 0;
  let lastScaleChangeAt = 0;
  let lagWarning = false;
  let lastAnalysisAt = 0;
  let lastRenderedAt = 0;
  let minFpsSeen = 0;
  let curW = 0;
  let curH = 0;

  let running = false;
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

  // ---------------- Preferences & Toast ----------------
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
    } catch { /* ignore quota */ }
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
  function applyTheme(name, isManual = false) {
    const key = THEMES[name] ? name : 'slate';
    if (isManual) {
      themeManualOverride = true;
      prefs.theme = key;
      savePrefs();
    }
    document.documentElement.setAttribute('data-theme', key);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', THEMES[key].bg);
    document.querySelectorAll('[data-theme-set]').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.themeSet === key ? 'true' : 'false');
    });
    needsStaticRender = true;
  }

  function activeThemeKey() {
    return document.documentElement.getAttribute('data-theme') || 'slate';
  }

  // ---------------- Audio Alerts (Voice -> Beep -> Mute) ----------------
  function unlockAudio() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!audioCtx) audioCtx = new AC();
      if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
    } catch { /* ignore */ }
  }

  function playBeep(isUrgent) {
    if (!audioCtx || audioCtx.state !== 'running') return;
    const now = performance.now();
    if (now - lastBeepAt < 3200) return;
    lastBeepAt = now;
    try {
      const t = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(isUrgent ? 880 : 660, t);
      osc.frequency.setValueAtTime(isUrgent ? 620 : 520, t + 0.09);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.16, t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(t);
      osc.stop(t + 0.24);
    } catch { /* ignore */ }
  }

  function triggerAlertAudio(alertText, isUrgent) {
    if (prefs.audioMode === 'mute') return;
    if (prefs.audioMode === 'voice' && 'speechSynthesis' in window) {
      const now = performance.now();
      if (now - lastVoiceAt < 4500) return;
      lastVoiceAt = now;
      try {
        window.speechSynthesis.cancel();
        const phrase = alertText
          .toLowerCase()
          .replace(/\b\w/g, (c) => c.toUpperCase());
        const utt = new SpeechSynthesisUtterance(phrase);
        utt.rate = 1.06;
        utt.pitch = isUrgent ? 1.08 : 1.0;
        utt.volume = 0.95;
        window.speechSynthesis.speak(utt);
        return;
      } catch { /* fallback to beep */ }
    }
    playBeep(isUrgent);
  }

  function syncAudioUI() {
    const mode = prefs.audioMode;
    const icon = mode === 'voice' ? '#i-voice' : mode === 'beep' ? '#i-beep' : '#i-mute';
    const label = mode === 'voice' ? 'Voice' : mode === 'beep' ? 'Beep' : 'Mute';
    driveAudioIcon.innerHTML = `<use href="${icon}"/>`;
    driveAudioLabel.textContent = label;
    btnDriveAudio.dataset.audio = mode;
    btnDriveAudio.setAttribute('aria-pressed', mode !== 'mute' ? 'true' : 'false');
  }

  // ---------------- GPS Speed ----------------
  function stopGps() {
    if (gpsWatchId !== null && navigator.geolocation) {
      try { navigator.geolocation.clearWatch(gpsWatchId); } catch { /* ignore */ }
    }
    gpsWatchId = null;
    gpsSpeedKmh = null;
    gpsActive = false;
    btnDriveGps.setAttribute('aria-pressed', 'false');
    dbSpeed.textContent = '-- km/h';
  }

  function toggleGps() {
    unlockAudio();
    if (gpsActive) {
      stopGps();
      say('GPS speed off', 1600);
      return;
    }
    if (!navigator.geolocation) {
      say('GPS speed unavailable on this device', 2600);
      return;
    }
    gpsActive = true;
    btnDriveGps.setAttribute('aria-pressed', 'true');
    dbSpeed.textContent = '…';
    gpsWatchId = navigator.geolocation.watchPosition(
      (pos) => {
        const ms = pos.coords && pos.coords.speed;
        gpsSpeedKmh = Number.isFinite(ms) && ms >= 0 ? Math.round(ms * 3.6) : 0;
        dbSpeed.textContent = gpsSpeedKmh + ' km/h';
      },
      () => {
        stopGps();
        say('Location permission denied', 2800);
      },
      { enableHighAccuracy: true, maximumAge: 1500, timeout: 8000 }
    );
  }

  // ---------------- On-Device AI Detector ----------------
  function syncAiUI(stageText = '') {
    if (!detector) return;
    const active = detector.enabled && detector.status === 'ready';
    const loading = detector.status === 'loading';
    const offline = detector.status === 'offline';

    driveAiLabel.textContent = loading ? 'AI…' : active ? 'AI On' : offline ? 'Retry' : 'AI';
    btnDriveAi.classList.toggle('is-loading', loading);
    btnDriveAi.setAttribute('aria-pressed', active ? 'true' : 'false');

    qfAiLabel.textContent = loading ? 'Loading…' : active ? 'AI Active' : offline ? 'Retry AI' : 'Enable AI Alerts';
    qfAi.setAttribute('aria-pressed', active ? 'true' : 'false');

    const isAcc = detector.quality === 'accurate';
    btnAiQuality.textContent = isAcc ? 'Model: Accurate' : 'Model: Fast';
    btnAiQuality.setAttribute('aria-pressed', isAcc ? 'true' : 'false');

    if (loading) {
      aiStatusLine.textContent = stageText || detector.stage || 'Loading model…';
    } else if (active) {
      const ms = detector.lastInferMs ? ` · ${Math.round(detector.lastInferMs)}ms` : '';
      aiStatusLine.textContent = `Running (${detector.backend.toUpperCase()}${ms})`;
    } else if (offline) {
      aiStatusLine.textContent = 'Offline — optical taillight fallback active';
    } else {
      aiStatusLine.textContent = 'Off · optical taillight cue active';
    }
  }

  if (detector) {
    detector.setSensitivity(prefs.aiSens / 100);
    detector.onStatusChange = (status, backend, stage) => syncAiUI(stage);
  }

  async function toggleAi() {
    if (!detector) return;
    unlockAudio();
    if (detector.enabled && detector.status === 'ready') {
      detector.disable();
      clearHazardCanvas();
      syncAiUI();
      say('AI paused — optical alerts remain on', 2000);
      return;
    }
    if (detector.status === 'loading') return;
    const p = detector.enable();
    syncAiUI('Loading AI engine…');
    const ok = await p;
    syncAiUI();
    say(ok ? `AI ready (${detector.backend.toUpperCase()})` : 'AI unavailable offline', 2800);
  }

  function clearHazardCanvas() {
    if (hazardCanvas) {
      const ctx = hazardCanvas.getContext('2d');
      ctx.clearRect(0, 0, hazardCanvas.width, hazardCanvas.height);
    }
  }

  // ---------------- Canvas Overlay Sizing ----------------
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

    if (hazardCanvas) {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const hw = Math.max(2, Math.round(rw * dpr));
      const hh = Math.max(2, Math.round(rh * dpr));
      if (hazardCanvas.width !== hw || hazardCanvas.height !== hh) {
        hazardCanvas.width = hw;
        hazardCanvas.height = hh;
        if (detector) detector._boxSig = '';
      }
    }
  }

  window.addEventListener('resize', syncOverlayRect);
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(syncOverlayRect).observe(view);
  }

  // ---------------- UI Sync & Modes ----------------
  function setTab(tab) {
    activeTab = tab;
    document.querySelectorAll('.tab-btn').forEach((b) => {
      b.setAttribute('aria-selected', b.dataset.tab === tab ? 'true' : 'false');
    });
    document.querySelectorAll('.tab-pane').forEach((p) => {
      p.hidden = p.dataset.pane !== tab;
    });
    requestAnimationFrame(syncOverlayRect);
  }

  function setUiMode(mode) {
    uiMode = mode === 'lab' ? 'lab' : 'drive';
    stageWrap.classList.toggle('ui-drive', uiMode === 'drive');
    stageWrap.classList.toggle('ui-lab', uiMode === 'lab');
    const active = sourceKind !== 'none';
    const isDriving = uiMode === 'drive' && active;
    document.body.classList.toggle('driving-active', isDriving);

    driveDock.hidden = !isDriving;
    btnDriveExit.hidden = !isDriving;
    studioRibbon.hidden = !(uiMode === 'lab' && active);
    panel.hidden = !(uiMode === 'lab' && active);
    if (uiMode === 'lab') horizonGuide.hidden = true;

    document.querySelectorAll('[data-ui-set]').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.uiSet === uiMode ? 'true' : 'false');
    });

    if (uiMode === 'drive' && prefs.cmp !== 0) {
      prefs.cmp = 0;
      syncControlUI();
    }
    requestAnimationFrame(syncOverlayRect);
  }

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

    slGlare.value = prefs.glareCut;
    $('glareCutVal').textContent = prefs.glareCut + '%';

    slWarm.value = prefs.warm;
    $('warmVal').textContent = prefs.warm + '%';

    slExposure.value = prefs.exposure;
    $('exposureVal').textContent = (prefs.exposure > 0 ? '+' : '') + prefs.exposure + '%';

    slEdge.value = prefs.edge;
    $('edgeLevelVal').textContent = prefs.edge === 0 ? 'Off' : prefs.edge + '%';
    qfEdge.setAttribute('aria-pressed', prefs.edge > 0 ? 'true' : 'false');

    slAiSens.value = prefs.aiSens;
    $('aiSensVal').textContent = prefs.aiSens + '%';

    qfMirror.setAttribute('aria-pressed', prefs.mirror ? 'true' : 'false');
    btnAutoNight.setAttribute('aria-pressed', prefs.autoNightTheme ? 'true' : 'false');
    snapSideBySide.checked = !!prefs.snapSideBySide;

    document.querySelectorAll('[data-m]').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.m === prefs.mode ? 'true' : 'false');
    });

    if (prefs.mode === 'a') {
      fabLabel.textContent = 'AUTO';
      driveModeFab.className = 'dd-mode is-auto';
    } else if (prefs.mode === '0') {
      fabLabel.textContent = 'DAY';
      driveModeFab.className = 'dd-mode is-day';
    } else {
      fabLabel.textContent = 'NIGHT';
      driveModeFab.className = 'dd-mode is-night';
    }

    syncAudioUI();
    needsStaticRender = true;
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '0:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ':' + (s < 10 ? '0' : '') + s;
  }

  // ---------------- Session Lifecycle ----------------
  function stopActiveSources() {
    stopGps();
    clearTimeout(horizonTimer);
    horizonGuide.hidden = true;
    peekingRaw = false;
    rawBadge.hidden = true;
    if (detector) {
      detector.detections = [];
      detector.tracks = [];
      detector.topHazard = null;
      detector._boxSig = '';
    }
    clearHazardCanvas();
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
    btnCamFlip.hidden = true;
    zoomRow.hidden = true;
    mediaBar.hidden = true;
    if (wakeLock) {
      try { wakeLock.release(); } catch { /* ignore */ }
      wakeLock = null;
    }
  }

  async function requestWakeLock() {
    try {
      if ('wakeLock' in navigator && !wakeLock) {
        wakeLock = await navigator.wakeLock.request('screen');
        wakeLock.addEventListener('release', () => { wakeLock = null; });
      }
    } catch { /* unsupported */ }
  }

  function enterSession(kind, el, label) {
    sourceKind = kind;
    activeSrc = el;
    frameCount = 0;
    lastVideoTime = -1;
    lastVideoChangeAt = performance.now();
    lastFrameAt = performance.now();
    lastRenderedAt = 0;
    lastAnalysisAt = 0;
    resStepIdx = baseResIdx;
    lowFpsSince = 0;
    highFpsSince = 0;
    minFpsSeen = 0;
    fpsSmooth = 0;
    lagWarning = false;
    themeManualOverride = false;
    needsStaticRender = true;
    engine.resetState();

    startSec.hidden = true;
    overlay.hidden = false;
    viewSwitcher.hidden = false;
    sourceLabel.textContent = label;
    liveDot.classList.toggle('is-live', kind === 'camera');
    btnCamFlip.hidden = kind !== 'camera';
    mediaBar.hidden = kind !== 'video';
    lagBanner.hidden = true;
    alertStrip.hidden = true;
    say('');

    setUiMode(kind === 'camera' ? 'drive' : 'lab');
    if (kind === 'camera') {
      horizonGuide.hidden = false;
      horizonTimer = setTimeout(() => { horizonGuide.hidden = true; }, 4200);
    }
    if (kind === 'video') {
      mbPlay.textContent = 'Pause';
      mbPlay.setAttribute('aria-pressed', 'false');
      mbLoop.setAttribute('aria-pressed', video.loop ? 'true' : 'false');
    }

    if (!running) {
      running = true;
      requestAnimationFrame(loop);
    }
  }

  function goHome() {
    stopActiveSources();
    sourceKind = 'none';
    activeSrc = null;
    startSec.hidden = false;
    overlay.hidden = true;
    viewSwitcher.hidden = true;
    studioRibbon.hidden = true;
    panel.hidden = true;
    driveDock.hidden = true;
    btnDriveExit.hidden = true;
    alertStrip.hidden = true;
    lagBanner.hidden = true;
    lastAlertText = '';
    document.body.classList.remove('driving-active');
    applyTheme(prefs.theme, false);
    say('');
  }

  // ---------------- Camera Start & Capabilities ----------------
  function inspectCamera(stream) {
    const track = stream.getVideoTracks()[0];
    if (!track || typeof track.getCapabilities !== 'function') return;
    const caps = track.getCapabilities();
    const adv = {};
    if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) adv.focusMode = 'continuous';
    if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('continuous')) adv.exposureMode = 'continuous';
    if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('continuous')) adv.whiteBalanceMode = 'continuous';
    if (Object.keys(adv).length > 0) track.applyConstraints({ advanced: [adv] }).catch(() => {});

    if (caps.torch) btnTorch.hidden = false;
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
    if (!renderer.init()) {
      say('WebGL unavailable — enable hardware acceleration or use Chrome/Safari');
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      say('Camera requires https:// or localhost. Try a demo or upload a file.');
      return;
    }
    stopActiveSources();
    facingMode = requestedFacing;
    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: facingMode }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30, max: 60 } },
          audio: false
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
          audio: false
        });
      }
      activeStream = stream;
      video.srcObject = stream;
      video.loop = false;
      await video.play();
      inspectCamera(stream);
      enterSession('camera', video, facingMode === 'environment' ? 'Rear Cam' : 'Front Cam');
      requestWakeLock();
    } catch {
      say('Camera permission denied — allow access or try a built-in demo');
    }
  }

  // ---------------- File Upload & Drag-and-Drop ----------------
  function handleFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/') && !file.type.startsWith('video/')) {
      say('Please drop a video or image file', 2400);
      return;
    }
    if (!renderer.init()) {
      say('WebGL unavailable in this browser');
      return;
    }
    stopActiveSources();
    const url = URL.createObjectURL(file);
    activeObjectUrl = url;
    if (file.type.startsWith('image/')) {
      const img = new Image();
      img.onload = () => enterSession('image', img, file.name.slice(0, 20));
      img.onerror = () => { stopActiveSources(); say('Could not read that image'); };
      img.src = url;
    } else {
      video.loop = true;
      video.src = url;
      video.play()
        .then(() => enterSession('video', video, file.name.slice(0, 20)))
        .catch(() => { stopActiveSources(); say('Unsupported video format'); });
    }
  }

  let dragDepth = 0;
  view.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth++;
    dropOverlay.hidden = false;
  });
  view.addEventListener('dragover', (e) => e.preventDefault());
  view.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dropOverlay.hidden = true;
  });
  view.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropOverlay.hidden = true;
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  // ---------------- Built-In Demos ----------------
  function startDemo(kind) {
    if (!renderer.init()) {
      say('WebGL unavailable in this browser');
      return;
    }
    stopActiveSources();
    demo.setMode(kind);
    const label = kind === 'nightfog' ? 'Winter Night Fog' : kind === 'night' ? 'Night Glare' : 'Foggy Highway';
    if (prefs.mode !== 'a') {
      prefs.mode = kind === 'nightfog' ? '2' : kind === 'night' ? '1' : '0';
      syncControlUI();
    }
    const cDemo = demo.render(0.016);
    enterSession('demo', cDemo, label);
    prefs.cmp = 50;
    syncControlUI();
  }

  // ---------------- Main Render Loop ----------------
  function loop(now) {
    requestAnimationFrame(loop);
    if (!renderer.isReady() || !activeSrc || sourceKind === 'none') return;

    const dt = Math.min(0.1, Math.max(0.001, (now - lastFrameAt) / 1000));
    lastFrameAt = now;

    if (sourceKind === 'demo') demo.render(dt);

    if (sourceKind === 'camera') {
      if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        lastVideoChangeAt = now;
      } else {
        if (now - lastVideoChangeAt > 1200) say('Camera feed paused — watch the road');
        if (!needsStaticRender) {
          if (detector && detector.enabled && detector.status === 'ready') {
            detector.drawBoxes(hazardCanvas, prefs.mirror);
          }
          return;
        }
      }
    }

    const isStatic = sourceKind === 'image' || (sourceKind === 'video' && video.paused);
    if (isStatic && !needsStaticRender) {
      if (detector && detector.enabled && detector.status === 'ready') {
        detector.tick(activeSrc, now, { isNight: engine.nightTarget === 1, isFog: engine.dehazeTarget === 1 });
        detector.drawBoxes(hazardCanvas, prefs.mirror);
      }
      return;
    }

    const srcW = activeSrc.videoWidth || activeSrc.naturalWidth || activeSrc.width;
    const srcH = activeSrc.videoHeight || activeSrc.naturalHeight || activeSrc.height;
    if (!srcW || !srcH) return;

    const t0 = performance.now();
    const maxW = sourceKind === 'camera' || sourceKind === 'video' ? RES_STEPS[resStepIdx] : 1920;
    const scale = Math.min(1, maxW / srcW);
    curW = Math.max(2, (srcW * scale) | 0);
    curH = Math.max(2, (srcH * scale) | 0);

    if (renderer.ensureSize(curW, curH)) syncOverlayRect();

    if (frameCount === 0 || isStatic || now - lastAnalysisAt >= 110) {
      lastAnalysisAt = now;
      engine.analyse(activeSrc, prefs.mode, dt);
      renderer.uploadMaps(engine);
    }
    frameCount++;

    renderer.uploadSource(activeSrc, srcW, srcH);

    const autoTune = uiMode === 'drive' ? engine.getAutoTuning() : null;
    const effStrength = peekingRaw ? 0 : (autoTune ? autoTune.strength : prefs.strength);
    const effGlare = peekingRaw ? 0 : (autoTune ? autoTune.glareCut : prefs.glareCut);
    const effWarm = peekingRaw ? 0 : (autoTune ? autoTune.warm : prefs.warm);
    const effExp = peekingRaw ? 0 : (autoTune ? autoTune.exposure : prefs.exposure);
    const effEdge = peekingRaw ? 0 : (autoTune ? autoTune.edge : prefs.edge);
    const effCmp = uiMode === 'drive' ? (peekingRaw ? 1 : 0) : prefs.cmp / 100;

    renderer.draw({
      w: curW,
      h: curH,
      A: engine.A,
      dehaze: engine.dehazeBlend,
      night: engine.nightBlend,
      strength: effStrength / 100,
      glareCut: effGlare / 100,
      warm: effWarm / 100,
      exposure: effExp / 100,
      edge: effEdge / 100,
      edgeColor: (THEMES[activeThemeKey()] || THEMES.slate).rgb,
      cmp: effCmp,
      mirror: prefs.mirror
    });
    needsStaticRender = false;

    if (detector && detector.enabled && detector.status === 'ready') {
      detector.tick(activeSrc, now, { isNight: engine.nightTarget === 1, isFog: engine.dehazeTarget === 1 });
      detector.drawBoxes(hazardCanvas, prefs.mirror);
    }

    const renderMs = performance.now() - t0;
    msSmooth = msSmooth ? msSmooth * 0.85 + renderMs * 0.15 : renderMs;
    const fDelta = lastRenderedAt ? Math.max(0.001, (now - lastRenderedAt) / 1000) : dt;
    lastRenderedAt = now;
    const instFps = Math.min(120, 1 / fDelta);
    fpsSmooth = fpsSmooth ? fpsSmooth * 0.88 + instFps * 0.12 : instFps;

    const isLive = sourceKind === 'camera' || (sourceKind === 'video' && !video.paused);
    if (isLive && frameCount > 12) {
      if (minFpsSeen === 0 || fpsSmooth < minFpsSeen) minFpsSeen = fpsSmooth;
      if (fpsSmooth < 18 && now - lastScaleChangeAt > 2500 && resStepIdx < RES_STEPS.length - 1) {
        resStepIdx++;
        lastScaleChangeAt = now;
        highFpsSince = 0;
      } else if (fpsSmooth > 26 && msSmooth < 14 && resStepIdx > baseResIdx) {
        if (!highFpsSince) highFpsSince = now;
        if (now - highFpsSince > 6000) {
          resStepIdx--;
          lastScaleChangeAt = now;
          highFpsSince = 0;
        }
      } else {
        highFpsSince = 0;
      }
      if (fpsSmooth < 15) {
        if (!lowFpsSince) lowFpsSince = now;
        lagWarning = now - lowFpsSince > 1500;
      } else {
        lowFpsSince = 0;
        lagWarning = false;
      }
    } else {
      lagWarning = false;
    }

    if (sourceKind === 'video' && Number.isFinite(video.duration) && !seeking) {
      mbSeek.value = String(Math.round((video.currentTime / video.duration) * 1000));
      mbTime.textContent = formatTime(video.currentTime) + ' / ' + formatTime(video.duration);
    }

    if (now - lastHudUpdate > 240 || isStatic) {
      lastHudUpdate = now;
      const modeText = engine.modeTarget === 2 ? 'Night Fog' : engine.modeTarget === 1 ? 'Night' : 'Fog';
      const hazePct = Math.round(engine.haze * 100);
      const glarePct = Math.round(engine.glare * 100);
      const speedText = gpsSpeedKmh !== null ? gpsSpeedKmh + ' km/h' : '-- km/h';

      // Auto Night-Safe Chrome (only when user hasn't manually forced a theme this session)
      if (prefs.autoNightTheme && !themeManualOverride && sourceKind === 'camera') {
        const want = engine.nightTarget === 1 ? 'red' : prefs.theme;
        if (activeThemeKey() !== want) applyTheme(want, false);
      }

      dbMode.textContent = modeText;
      dbVis.textContent = engine.visibility.label;
      dbSpeed.textContent = speedText;

      $('statMode').textContent = modeText;
      $('statVis').textContent = engine.visibility.label;
      $('statHaze').textContent = hazePct + '%';
      $('statGlare').textContent = glarePct + '%';
      glarePill.classList.toggle('is-alert', engine.glareAlert);
      $('statRange').textContent = speedText;
      $('statReason').textContent = engine.autoReason;
      qfFps.textContent = isStatic ? 'Static' : `${Math.round(fpsSmooth)} fps · ${curW}px`;
      diagSummary.textContent = `${renderer.gpuName.slice(0, 26)} · ${curW}×${curH}`;

      if (detector && detector.enabled && detector.status === 'ready') syncAiUI();

      // Priority Alert Strip + Voice/Beep
      const speedWarn = engine.checkSpeedWarning(gpsSpeedKmh);
      const aiHazard = detector && detector.enabled ? detector.topHazard : null;
      const alertText = speedWarn || (aiHazard ? aiHazard.alert : '') || (engine.vehicleAhead ? 'VEHICLE AHEAD' : '');
      if (alertText) {
        alertStripText.textContent = alertText;
        alertStrip.hidden = false;
        const urgent = alertText === 'SLOW DOWN' || (aiHazard && aiHazard.isUrgent);
        if (alertText !== lastAlertText || uiMode === 'drive') {
          triggerAlertAudio(alertText, urgent);
        }
        lastAlertText = alertText;
      } else {
        alertStrip.hidden = true;
        lastAlertText = '';
      }

      lagBanner.hidden = !lagWarning;
      if (lagWarning) lagBanner.textContent = `Low FPS (${Math.round(fpsSmooth)}) — look directly at the road`;
    }
  }

  // ---------------- Hold-to-Peek Raw Original (Drive Mode) ----------------
  function startPeek(e) {
    if (uiMode !== 'drive' || sourceKind === 'none') return;
    if (e.target.closest('button')) return;
    peekingRaw = true;
    rawBadge.hidden = false;
    needsStaticRender = true;
  }
  function endPeek() {
    if (!peekingRaw) return;
    peekingRaw = false;
    rawBadge.hidden = true;
    needsStaticRender = true;
  }
  view.addEventListener('pointerdown', startPeek);
  window.addEventListener('pointerup', endPeek);
  window.addEventListener('pointercancel', endPeek);

  // ---------------- Studio Compare Wipe with Magnetic Snap ----------------
  let draggingWipe = false;
  function updateWipe(clientX) {
    const rect = compareLayer.getBoundingClientRect();
    if (!rect.width) return;
    let pct = Math.max(0, Math.min(100, Math.round(((clientX - rect.left) / rect.width) * 100)));
    if (Math.abs(pct - 50) <= 3) pct = 50;
    else if (pct <= 2) pct = 0;
    else if (pct >= 98) pct = 100;
    prefs.cmp = pct;
    syncControlUI();
    savePrefs();
  }
  compareLayer.addEventListener('pointerdown', (e) => {
    draggingWipe = true;
    compareLayer.setPointerCapture(e.pointerId);
    updateWipe(e.clientX);
  });
  compareLayer.addEventListener('pointermove', (e) => {
    if (draggingWipe) updateWipe(e.clientX);
  });
  compareLayer.addEventListener('pointerup', (e) => {
    draggingWipe = false;
    try { compareLayer.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
  });
  compareLayer.addEventListener('pointercancel', () => { draggingWipe = false; });

  // ---------------- Snapshot PNG Export ----------------
  function captureSnapshot() {
    if (!renderer.isReady() || !activeSrc || sourceKind === 'none') return;
    const w = canvas.width;
    const h = canvas.height;
    const sbs = !!snapSideBySide.checked;
    const accentHex = (THEMES[activeThemeKey()] || THEMES.slate).hex;

    const out = document.createElement('canvas');
    out.width = sbs ? w * 2 : w;
    out.height = h + 44;
    const ctx = out.getContext('2d');
    ctx.fillStyle = '#070b10';
    ctx.fillRect(0, 0, out.width, out.height);

    if (sbs) {
      const prevCmp = prefs.cmp;
      ctx.save();
      if (prefs.mirror) { ctx.translate(w, 0); ctx.scale(-1, 1); }
      ctx.drawImage(activeSrc, 0, 0, w, h);
      ctx.restore();
      renderer.redrawSplitOnly(0, (THEMES[activeThemeKey()] || THEMES.slate).rgb);
      ctx.drawImage(canvas, w, 0, w, h);
      if (detector && detector.enabled && hazardCanvas.width > 0) ctx.drawImage(hazardCanvas, w, 0, w, h);
      renderer.redrawSplitOnly(prevCmp / 100, (THEMES[activeThemeKey()] || THEMES.slate).rgb);
      ctx.fillStyle = accentHex;
      ctx.fillRect(w - 1, 0, 2, h);
    } else {
      renderer.redrawSplitOnly(prefs.cmp / 100, (THEMES[activeThemeKey()] || THEMES.slate).rgb);
      ctx.drawImage(canvas, 0, 0, w, h);
      if (detector && detector.enabled && hazardCanvas.width > 0) ctx.drawImage(hazardCanvas, 0, 0, w, h);
    }

    ctx.fillStyle = '#0c121a';
    ctx.fillRect(0, h, out.width, 44);
    ctx.fillStyle = '#eff4f9';
    ctx.font = '600 15px "Space Grotesk", system-ui, sans-serif';
    const modeName = engine.modeTarget === 2 ? 'Winter Night Fog' : engine.modeTarget === 1 ? 'Night' : 'Fog';
    ctx.fillText(`ClearWay v3  ·  ${modeName}  ·  Vis ${engine.visibility.label}  ·  ${new Date().toLocaleString()}`, 16, h + 28);

    const a = document.createElement('a');
    a.href = out.toDataURL('image/png');
    a.download = `clearway-${modeName.toLowerCase().replace(/\s+/g, '-')}-${Date.now()}.png`;
    a.click();
    say('Snapshot saved', 2200);
  }

  // ---------------- Copy Diagnostic Report ----------------
  async function copyDiagnostics() {
    const report = [
      'ClearWay v3 Diagnostic Report',
      `Resolution: ${curW}x${curH}`,
      `FPS: ${Math.round(fpsSmooth)} (min ${Math.round(minFpsSeen)}) | Render: ${msSmooth.toFixed(1)} ms`,
      `Mode: ${engine.modeTarget} | Haze: ${Math.round(engine.haze * 100)}% | Glare: ${Math.round(engine.glare * 100)}%`,
      `AI: ${detector ? `${detector.status} (${detector.backend}, ${detector.quality}, ${Math.round(detector.lastInferMs)}ms)` : 'n/a'}`,
      `GPU: ${renderer.gpuName}`
    ].join('\n');
    try {
      await navigator.clipboard.writeText(report);
      say('Diagnostic report copied', 2200);
    } catch {
      say(report.split('\n')[2], 3200);
    }
  }

  // ---------------- Wire Controls ----------------
  $('go').onclick = () => { unlockAudio(); startCamera(facingMode); };
  $('fileInput').onchange = (e) => { const f = e.target.files && e.target.files[0]; e.target.value = ''; handleFile(f); };
  $('demoFog').onclick = () => startDemo('fog');
  $('demoNight').onclick = () => startDemo('night');
  $('demoNightFog').onclick = () => startDemo('nightfog');

  btnHome.onclick = goHome;
  btnDriveExit.onclick = goHome;
  horizonGuide.onclick = () => { horizonGuide.hidden = true; };
  $('brandHome').onclick = (e) => { if (sourceKind !== 'none') { e.preventDefault(); goHome(); } };

  document.querySelectorAll('[data-theme-set]').forEach((b) => {
    b.onclick = () => applyTheme(b.dataset.themeSet, true);
  });
  document.querySelectorAll('[data-ui-set]').forEach((b) => {
    b.onclick = () => setUiMode(b.dataset.uiSet);
  });
  document.querySelectorAll('.tab-btn').forEach((b) => {
    b.onclick = () => setTab(b.dataset.tab);
  });
  document.querySelectorAll('[data-m]').forEach((b) => {
    b.onclick = () => { prefs.mode = b.dataset.m; syncControlUI(); savePrefs(); };
  });
  document.querySelectorAll('[data-cmp]').forEach((b) => {
    b.onclick = () => { prefs.cmp = Number(b.dataset.cmp); syncControlUI(); savePrefs(); };
  });
  document.querySelectorAll('[data-cls]').forEach((b) => {
    b.onclick = () => {
      if (!detector) return;
      const g = b.dataset.cls;
      const next = b.getAttribute('aria-pressed') !== 'true';
      b.setAttribute('aria-pressed', next ? 'true' : 'false');
      detector.setGroupEnabled(g, next);
    };
  });

  const bindRange = (el, key, after) => {
    el.oninput = () => {
      prefs[key] = Number(el.value);
      syncControlUI();
      savePrefs();
      if (after) after(prefs[key]);
    };
  };
  bindRange(slStrength, 'strength');
  bindRange(slCmp, 'cmp');
  bindRange(slGlare, 'glareCut');
  bindRange(slWarm, 'warm');
  bindRange(slExposure, 'exposure');
  bindRange(slEdge, 'edge');
  bindRange(slAiSens, 'aiSens', (v) => { if (detector) detector.setSensitivity(v / 100); });

  snapSideBySide.onchange = () => { prefs.snapSideBySide = snapSideBySide.checked; savePrefs(); };

  driveModeFab.onclick = () => {
    unlockAudio();
    prefs.mode = prefs.mode === 'a' ? '0' : prefs.mode === '0' ? '2' : 'a';
    syncControlUI();
    savePrefs();
  };
  btnDriveAi.onclick = toggleAi;
  qfAi.onclick = toggleAi;
  btnDriveGps.onclick = toggleGps;
  btnDriveToLab.onclick = () => setUiMode('lab');

  btnDriveAudio.onclick = () => {
    unlockAudio();
    const order = ['voice', 'beep', 'mute'];
    prefs.audioMode = order[(order.indexOf(prefs.audioMode) + 1) % order.length];
    syncAudioUI();
    savePrefs();
    say(`Alerts: ${prefs.audioMode.toUpperCase()}`, 1400);
  };

  btnAiQuality.onclick = async () => {
    if (!detector) return;
    const next = detector.quality === 'accurate' ? 'fast' : 'accurate';
    say(next === 'accurate' ? 'Switching to accurate model…' : 'Switching to fast model…', 2000);
    await detector.setQuality(next);
    syncAiUI();
  };

  qfSnap.onclick = captureSnapshot;
  qfMirror.onclick = () => { prefs.mirror = !prefs.mirror; syncControlUI(); savePrefs(); };
  qfEdge.onclick = () => { prefs.edge = prefs.edge > 0 ? 0 : 60; syncControlUI(); savePrefs(); };
  btnAutoNight.onclick = () => {
    prefs.autoNightTheme = !prefs.autoNightTheme;
    themeManualOverride = false;
    syncControlUI();
    savePrefs();
    say(prefs.autoNightTheme ? 'Auto night-safe theme ON' : 'Auto night-safe theme OFF', 1800);
  };
  btnCopyDiag.onclick = copyDiagnostics;

  $('btnReset').onclick = () => {
    const tKeep = prefs.theme;
    prefs = Object.assign({}, DEFAULTS, { theme: tKeep });
    if (detector) detector.setSensitivity(prefs.aiSens / 100);
    syncControlUI();
    savePrefs();
    say('Controls reset', 1600);
  };

  btnCamFlip.onclick = () => startCamera(facingMode === 'environment' ? 'user' : 'environment');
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
      say('Torch unsupported on this lens', 2200);
    }
  };
  camZoom.oninput = async () => {
    const z = Number(camZoom.value) / 100;
    camZoomVal.textContent = z.toFixed(1) + '\u00d7';
    if (!activeStream) return;
    const track = activeStream.getVideoTracks()[0];
    if (track) track.applyConstraints({ advanced: [{ zoom: z }] }).catch(() => {});
  };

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

  btnFullscreen.onclick = () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    else document.exitFullscreen?.().catch(() => {});
  };
  document.addEventListener('fullscreenchange', () => {
    btnFullscreen.setAttribute('aria-pressed', document.fullscreenElement ? 'true' : 'false');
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
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'm') {
      const order = ['a', '0', '1', '2'];
      prefs.mode = order[(order.indexOf(prefs.mode) + 1) % order.length];
      syncControlUI();
      savePrefs();
    } else if (k === 'c') {
      prefs.cmp = prefs.cmp === 50 ? 0 : 50;
      syncControlUI();
      savePrefs();
    } else if (k === 'e') {
      qfEdge.click();
    } else if (k === 'h') {
      qfMirror.click();
    } else if (k === 's' && sourceKind !== 'none') {
      e.preventDefault();
      captureSnapshot();
    } else if (k === 't') {
      const order = ['slate', 'amber', 'red'];
      applyTheme(order[(order.indexOf(activeThemeKey()) + 1) % order.length], true);
    } else if (k === 'f') {
      btnFullscreen.click();
    } else if (k === ' ' && sourceKind === 'video') {
      e.preventDefault();
      mbPlay.click();
    }
  });

  // PWA Service Worker & Install Prompt
  if ('serviceWorker' in navigator && location.protocol !== 'file:') {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('./sw.js').catch(() => {});
    });
  }
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstall = e;
    btnInstall.hidden = false;
  });
  btnInstall.onclick = async () => {
    if (!deferredInstall) return;
    deferredInstall.prompt();
    try { await deferredInstall.userChoice; } catch { /* ignore */ }
    deferredInstall = null;
    btnInstall.hidden = true;
  };

  // Boot
  applyTheme(prefs.theme, false);
  syncControlUI();
  syncAiUI();
  setUiMode('drive');
  setTab('modes');
})();
