# ClearWay Pro — Fog Dehaze & Night Anti-Glare Web App

A **100% on-device WebGL** visibility companion for foggy days, night driving, and winter night fog — running privately inside your browser with zero cloud uploads.

> **Safety Notice:** ClearWay is designed for **parked testing, passengers, or securely mounted hands-free use only**. Never hold, adjust, or watch a phone screen while driving or riding. Digital processing cannot see through opaque fog and has slight camera latency. Always prioritize looking directly at the road.

## Key Features

- **Dual-Stage Vision Pipeline (`shaders.js`, `engine.js`)**
  - **Auto** mode smoothly blends between **Fog**, **Night**, and **Winter Night Fog** (simultaneous DCP dehazing + shadow lift + backscatter cut + glare suppression).
  - Edge-preserving bilateral denoise + coring micro-contrast sharpening keep lane markings, signs, and distant silhouettes crisp.
  - Adaptive anti-glare limiter with **fast attack / smooth release** suppresses oncoming white/blue headlight bloom while **protecting red brake/taillights**.
  - Night CLAHE ignores blown headlight cores so passing beams do not pump surrounding road brightness.
- **Full-Screen Driving Mode (`index.html`, `styles.css`, `app.js`)**
  - One slim top bar: `Dense Fog • Visibility ~40m • 38 km/h` (optical contrast estimate + optional on-device GPS speed).
  - Unobstructed `100dvh` full-screen road view with one big bottom-right thumb button cycling **`AUTO` → `DAY` → `NIGHT`**.
  - Adaptive resolution scaling (`1280 → 960 → 720 → 640px`) and `<15 fps` real-road frame-lag alert.
  - Red warning strip + Web Audio beep for **`SLOW DOWN`** (GPS speed vs. visibility) and **`VEHICLE AHEAD`**.
- **Separate Test / Demo Mode**
  - Built-in animated **Foggy Highway**, **Night Glare**, and **Winter Night Fog** demos.
  - Draggable 50/50 compare wipe, Sobel **Edges** overlay, **Mirror** windshield flip, **Snapshot** PNG export, **Cyan / Amber / Red Night-Safe** HUD themes, and compact live `fps (min) · px` readout.
  - Upload local dashcam videos or photos with full playback scrubbing.
- **Optional On-Device AI Hazard Detection (`detector.js`)**
  - Lazy-loads TensorFlow.js + COCO-SSD (`lite_mobilenet_v2`) when toggled (`AI`) and runs asynchronously on a `320×180` copy of the ClearWay-enhanced canvas.
  - Flags road-corridor hazards: **`ANIMAL ON ROAD`**, **`PERSON AHEAD`**, **`BIKE AHEAD`**, **`TRUCK AHEAD`**, **`BUS AHEAD`**, and **`VEHICLE AHEAD`**.
  - Falls back cleanly to the offline optical dual-taillight detector if no internet is available.
- **Driving Safety Guidelines Footer**
  - Covers foggy-day rules, night driving rules, winter night fog tips, safe app usage/limits, keyboard shortcuts, and 100% on-device privacy.

## Project Structure

- `index.html` — Semantic cockpit shell, Drive/Test modes, and Driving Guidelines footer
- `styles.css` — Responsive layouts and Cyan / Amber / Red Night-Safe themes
- `shaders.js` — WebGL GLSL ES 1.00 dual-stage dehaze/night/anti-glare shader
- `engine.js` — Zero-allocation DCP, Guided Filter, CLAHE, visibility/speed checks, optical taillight detector, and 3 synthetic demo scenes
- `detector.js` — Optional lazy-loaded on-device AI hazard detector (COCO-SSD Lite)
- `app.js` — Camera lifecycle, adaptive resolution, GPS speed, Web Audio beep, compare wipe, snapshots, and shortcuts
- `manifest.json` — Installable PWA manifest with inline SVG icons
- `clearway.html` — Original prototype kept as backup

## Running Locally

Open `index.html` directly to test the built-in animated demos or uploaded media.

For **live camera access** and **on-device GPS speed**, serve over `localhost` or `https://`:

```bash
npx serve .
# or
python -m http.server 8080
```

## Field-Test Notes

- Always benchmark on **live camera video** (target `20+ fps`, minimum `15 fps`) on your actual phone before trusting it as a passenger aid.
- Camera/AI alerts are **assistance cues only** — never radar, LiDAR, or automatic braking.
