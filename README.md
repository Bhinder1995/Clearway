# ClearWay v3 — Fog & Night Driving Vision

A **100% on-device WebGL & PWA** visibility companion for foggy days, night glare, and winter night fog — running privately inside your browser with zero cloud uploads.

> **Safety Notice:** ClearWay is designed for **parked testing, passengers, or securely mounted hands-free use only**. Never hold, adjust, or watch a phone screen while driving or riding. Software cannot see through opaque fog and has slight camera latency. Always prioritize looking directly at the road and enable Do Not Disturb before driving.

## What's New in v3

- **Calm Automotive Design System**: Replaced neon sci-fi styling with matte **Slate Ice / Warm Amber / Cockpit Red** themes, `Space Grotesk` + `Inter` typography, inline SVG icons, and `env(safe-area-inset-*)` phone ergonomics.
- **Uncluttered Above-the-Fold Landing Screen**: Clean headline, primary camera CTA, drag-and-drop video/photo upload, and 3 visual demo thumbnail cards.
- **Full-Screen Driving Cockpit (`Drive` Mode)**:
  - Exact-centered single slim top telemetry pill (`Mode · Visibility · Speed`).
  - Subtle **horizon aiming guide** on first camera launch and **press-and-hold Raw Peek** to compare unprocessed video.
  - Optional **Voice → Beep → Mute** hazard alerts (Web Speech API + Web Audio chime).
  - Single clean bottom row (`AI`, `GPS`, `Audio`, `Studio` | `AUTO / DAY / NIGHT`).
  - Optional **Auto Night-Safe UI** that switches chrome to Red after dark.
- **Studio Workspace (`Studio` Mode)**:
  - Hairline status ribbon placed *above* the video — zero occlusion.
  - Tabbed bottom console: **`Modes` | `Tune` | `AI Alerts` | `Tools`**.
  - Realistic upgraded animated demos (**Foggy Highway**, **Night Glare**, **Winter Night Fog**) with magnetic-snap draggable wipe (`0 / 50 / 100`).
  - Copyable **Diagnostic / Benchmark Report** (GPU, resolution, FPS, min FPS, AI backend & latency).
- **Enhanced Non-Blocking AI (`detector.js`)**:
  - Prefers **TF.js WASM backend** (runs off the GPU context so live video never stalls).
  - Aspect-preserving `320×320` road-horizon crop, fog/night contrast pre-boost, aspect-ratio sanity checks, NMS dedup, IoU tracking, **`NEAR / MID / FAR`** badges, sensitivity slider, and class toggles.
- **Offline PWA (`sw.js`)**:
  - Caches app shell for offline highway launch and caches TF.js / WASM / COCO-SSD model assets after first online load.

## Files

- `index.html` — Inline SVG sprite, Drive/Studio shell, visual Safety Field Manual footer
- `styles.css` — Matte automotive design system & responsive portrait/landscape layouts
- `shaders.js` — Dual-stage GLSL ES 1.00 dehaze / night / taillight-safe anti-glare shader
- `renderer.js` — Dedicated WebGL lifecycle, `RGBA` `texSubImage2D` uploads, context recovery
- `engine.js` — Zero-allocation DCP, Guided Filter, CLAHE, visibility/speed checks, upgraded demos
- `detector.js` — Non-blocking WASM-preferred AI hazard detector + IoU tracker
- `app.js` — App controller (camera, GPS, Voice/Beep, hold-to-peek, snapshots, diagnostics, PWA)
- `sw.js` — Offline Service Worker (app shell + cached AI model)
- `manifest.json` — Installable PWA manifest
- `clearway.html` — Original prototype kept as backup

## Running Locally

Open via a local HTTPS or localhost server (required for camera, GPS, and Service Worker):

```bash
npx serve .
# or
python -m http.server 8080
```
