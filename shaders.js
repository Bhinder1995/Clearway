/**
 * ClearWay WebGL Shaders
 * - Dual orthogonal pipeline: uDehaze (0..1) + uNight (0..1)
 *   Runs simultaneous dehazing + shadow lift + backscatter cut + anti-glare
 *   for day fog, clear night, and winter night fog!
 * - High-clarity optical tuning: crisp edge-preserving denoise, natural color
 *   recovery against milky fog, clean photographic night lift (no blotchy noise),
 *   taillight-safe glare limiter, and smooth Sobel lane/edge assist.
 */
window.ClearWayShaders = {
  VS: `
    attribute vec2 aPos;
    varying vec2 vScreen;
    void main() {
      vScreen = vec2(aPos.x + 1.0, 1.0 - aPos.y) * 0.5;
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `,

  FS: `
    #ifdef GL_FRAGMENT_PRECISION_HIGH
      precision highp float;
    #else
      precision mediump float;
    #endif

    varying vec2 vScreen;

    uniform sampler2D uImg;
    uniform sampler2D uMap;
    uniform sampler2D uLut;
    uniform vec2 uPx;
    uniform vec3 uA;
    uniform float uDehaze;        // 0..1 DCP dehazing (Day Fog AND Winter Night Fog)
    uniform float uNight;         // 0..1 Night shadow lift / denoise / glare profile
    uniform float uStrength;      // 0..1 master effect strength
    uniform float uGlareCut;      // 0..1 anti-glare suppression
    uniform float uWarm;          // 0..1 amber / blue-light cut
    uniform float uExposure;      // -0.3..0.4 exposure trim
    uniform float uEdge;          // 0..1 Sobel lane/edge assist overlay
    uniform vec3 uEdgeColor;      // Theme accent RGB for edge overlay
    uniform float uCmp;           // 0..1 compare split position (screen X)
    uniform float uCompareActive; // 1.0 if split line visible
    uniform float uMirror;        // 1.0 for horizontal HUD windshield mirror

    float luma(vec3 c) {
      return dot(c, vec3(0.299, 0.587, 0.114));
    }

    float claheSample(float y, vec2 tile) {
      return texture2D(uLut, vec2(y * 0.996 + 0.002, (tile.y * 4.0 + tile.x + 0.5) / 16.0)).r;
    }

    float evalClahe(float y, vec2 uv) {
      vec2 g = clamp(uv * 4.0 - 0.5, 0.0, 3.0);
      vec2 a = floor(g);
      vec2 b = min(a + 1.0, 3.0);
      vec2 f = g - a;
      float e00 = claheSample(y, a);
      float e10 = claheSample(y, vec2(b.x, a.y));
      float e01 = claheSample(y, vec2(a.x, b.y));
      float e11 = claheSample(y, b);
      return mix(mix(e00, e10, f.x), mix(e01, e11, f.x), f.y);
    }

    void main() {
      vec2 uv = vec2(uMirror > 0.5 ? 1.0 - vScreen.x : vScreen.x, vScreen.y);
      vec3 orig = texture2D(uImg, uv).rgb;

      // Crisp split divider line aligned to draggable compare handle
      if (uCompareActive > 0.5 && uCmp > 0.003 && uCmp < 0.997) {
        float dist = abs(vScreen.x - uCmp);
        if (dist < max(uPx.x * 1.6, 0.0011)) {
          gl_FragColor = vec4(mix(uEdgeColor, vec3(1.0), 0.4), 1.0);
          return;
        }
      }

      // Unprocessed side when compare wipe is active
      if (uCmp > 0.001 && vScreen.x < uCmp) {
        gl_FragColor = vec4(orig, 1.0);
        return;
      }

      // 8-tap tight edge-preserving bilateral denoise + local blur for unsharp detail
      // Tight radius & high sigma keep lane lines, signs, poles, and vehicles razor sharp.
      vec2 stepPx = clamp(uPx * 1.15, vec2(0.0005), vec2(0.0022));
      vec2 stepDiag = stepPx * 0.70710678;
      vec3 sum = orig;
      vec3 blur = vec3(0.0);
      float wSum = 1.0;
      float noiseSigma = mix(150.0, 82.0, uNight);

      vec3 s; vec3 df; float w;
      s = texture2D(uImg, clamp(uv + vec2( stepPx.x,  0.0), 0.0, 1.0)).rgb;            df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      s = texture2D(uImg, clamp(uv + vec2(-stepPx.x,  0.0), 0.0, 1.0)).rgb;            df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      s = texture2D(uImg, clamp(uv + vec2( 0.0,  stepPx.y), 0.0, 1.0)).rgb;            df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      s = texture2D(uImg, clamp(uv + vec2( 0.0, -stepPx.y), 0.0, 1.0)).rgb;            df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      s = texture2D(uImg, clamp(uv + vec2( stepDiag.x,  stepDiag.y), 0.0, 1.0)).rgb;   df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      s = texture2D(uImg, clamp(uv + vec2(-stepDiag.x,  stepDiag.y), 0.0, 1.0)).rgb;   df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      s = texture2D(uImg, clamp(uv + vec2( stepDiag.x, -stepDiag.y), 0.0, 1.0)).rgb;   df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      s = texture2D(uImg, clamp(uv + vec2(-stepDiag.x, -stepDiag.y), 0.0, 1.0)).rgb;   df = s - orig; w = exp(-dot(df, df) * noiseSigma); sum += s * w; wSum += w; blur += s;
      blur *= 0.125;

      float origY = luma(orig);
      // Denoise stronger only in flat noisy dark shadows; keep bright/detailed road crisp
      float darkSmooth = mix(1.0, 1.0 - smoothstep(0.10, 0.36, origY), uNight * 0.65);
      float denoiseAmt = mix(0.14, 0.42, uNight) * uStrength * darkSmooth;
      vec3 clean = mix(orig, sum / wSum, denoiseAmt);

      // Map texture: R=guided_a, G=guided_b, B=glow_bloom
      vec4 mapSample = texture2D(uMap, uv);
      float glow = mapSample.b;

      // --- STAGE 1: ORTHOGONAL DCP DEHAZING (Day Fog AND Winter Night Fog) ---
      float tRaw = (mapSample.r * 4.0 - 2.0) * origY + (mapSample.g * 4.0 - 2.0);
      // Protect overcast daytime sky from banding while keeping road/horizon crisp
      float skyFactor = smoothstep(0.58, 0.94, origY) * smoothstep(0.50, 0.08, uv.y) * (1.0 - uNight);
      float tBaseFloor = mix(0.24, 0.36, uNight);
      float tFloor = mix(tBaseFloor, 0.56, skyFactor);
      float t = clamp(tRaw, tFloor, 1.0);

      // Gate out ultra-dark near-black regions in night fog so shadows never crush
      float nightDehazeGate = mix(1.0, smoothstep(0.025, 0.14, origY), uNight);
      float effDehaze = uDehaze * uStrength * nightDehazeGate;
      float effT = mix(1.0, t, effDehaze * mix(0.94, 0.82, uNight));

      vec3 fogRecovered = clamp((clean - uA) / max(effT, 0.24) + uA, 0.0, 1.0);

      // Gentle S-curve contrast anchor pulls silhouettes & lane lines out of pale fog
      float fogLuma = luma(fogRecovered);
      float sCurve = fogLuma * fogLuma * (3.0 - 2.0 * fogLuma);
      float sMix = effDehaze * mix(0.28, 0.18, uNight);
      fogRecovered = clamp(fogRecovered * (mix(fogLuma, sCurve, sMix) / max(fogLuma, 0.025)), 0.0, 1.0);

      // Subtle milky backscatter cut for winter night fog
      float nightFogFactor = uNight * uDehaze;
      if (nightFogFactor > 0.01) {
        vec3 scatterTint = uA * (0.20 * nightFogFactor * uStrength * smoothstep(0.08, 0.34, origY) * (1.0 - smoothstep(0.75, 0.98, origY)));
        fogRecovered = max(fogRecovered - scatterTint * 0.48, 0.0);
      }

      vec3 color = mix(clean, fogRecovered, effDehaze);

      // Controlled exposure trim (fixed range: -0.30..+0.40 maps to ~0.74x..1.50x, never blows out!)
      float expMul = exp2(uExposure * 1.45);
      color = clamp(color * expMul, 0.0, 1.25);

      // --- STAGE 2: CLAHE LOCAL CONTRAST ---
      float y = luma(color);
      float eqY = evalClahe(clamp(y, 0.0, 1.0), uv);
      float claheWeight = mix(0.46, mix(0.32, 0.46, uDehaze), uNight);
      float ny = mix(y, eqY, uStrength * claheWeight);

      // --- STAGE 3: CLEAN PHOTOGRAPHIC NIGHT SHADOW LIFT & SOFT SHOULDER ---
      if (uNight > 0.01) {
        // Balanced lift improves pedestrians/unlit vehicles without turning black noise gray
        float liftStrength = mix(0.42, 0.34, uDehaze);
        float liftPower = 1.0 - liftStrength * uStrength * uNight * (1.0 - smoothstep(0.0, 0.70, ny));
        float lifted = pow(max(ny, 0.0), max(liftPower, 0.50));
        // Clean black toe preserves dark sky & suppresses ISO grain floor
        float toe = smoothstep(0.008, 0.085, ny);
        lifted = mix(ny * 0.92, lifted, toe);
        // Gentle highlight shoulder keeps streetlamps & reflective signs sharp
        float rolled = lifted / (1.0 + mix(0.14, 0.24, uDehaze) * uStrength * lifted * lifted);
        ny = mix(ny, rolled, uNight);
      }

      // --- STAGE 4: TAILLIGHT-SAFE ADAPTIVE ANTI-GLARE LIMITER ---
      // Protect RED brake/taillights ahead from being suppressed as oncoming glare
      float redDominance = clamp((orig.r - max(orig.g, orig.b) - 0.10) * 4.5, 0.0, 1.0);
      float taillightProtect = 1.0 - redDominance * 0.88;

      float glareEnergy = max(y, glow * mix(1.75, 2.05, nightFogFactor));
      float glareThreshold = mix(0.68, mix(0.56, 0.46, uDehaze), uNight);
      float glareMask = smoothstep(glareThreshold, 0.97, glareEnergy) * taillightProtect;
      float glareStrength = uGlareCut * mix(0.30, mix(0.68, 0.80, uDehaze), uNight);
      ny *= 1.0 - glareStrength * glareMask;

      float haloMask = smoothstep(mix(0.24, 0.15, nightFogFactor), 0.72, glow) * (1.0 - glareMask * 0.35) * taillightProtect;
      ny *= 1.0 - glareStrength * mix(0.16, mix(0.24, 0.38, uDehaze), uNight) * haloMask;

      // Safe RGB reconstruction (capped to prevent 6x dark sensor noise blow-ups!)
      float scale = clamp(ny / max(y, 0.022), 0.22, 3.2);
      vec3 mapped = color * scale;

      // Noise-gated chroma suppression in near-black night shadows (eliminates purple/green speckles)
      float outY = luma(mapped);
      float shadowNoiseGate = smoothstep(0.035, 0.20, origY);
      float desatFactor = uNight * uStrength * (1.0 - shadowNoiseGate) * 0.65;
      mapped = mix(mapped, vec3(outY), desatFactor);

      // Gentle saturation recovery in dehazed fog (makes yellow lane lines, signs & taillights pop)
      float satBoost = mix(1.0, 1.16, effDehaze * shadowNoiseGate);
      mapped = mix(vec3(outY), mapped, satBoost);

      // Coring unsharp detail enhancement: crisps road edges & distant vehicles while ignoring ISO grain
      vec3 detail = clamp(orig - blur, -0.14, 0.14);
      float detailMag = length(detail);
      float coring = smoothstep(0.006, 0.028, detailMag);
      float sharpAmt = uStrength * mix(1.30, mix(0.70, 1.00, uDehaze), uNight);
      mapped += detail * sharpAmt * coring * smoothstep(0.03, 0.13, origY);

      // Subtle warm/amber backscatter & blue-light cut (never turns image muddy yellow)
      float effWarm = clamp(uWarm + nightFogFactor * 0.14 * uStrength, 0.0, 1.0);
      vec3 warmTint = mix(vec3(1.0), vec3(1.05, 0.96, 0.76), effWarm);
      mapped *= warmTint;

      mapped = clamp(mapped, 0.0, 1.0);

      // --- STAGE 5: SMOOTHED SOBEL EDGE / LANE ASSIST ---
      if (uEdge > 0.01) {
        vec2 ex = vec2(clamp(uPx.x * 2.0, 0.0012, 0.0036), 0.0);
        vec2 ey = vec2(0.0, clamp(uPx.y * 2.0, 0.0012, 0.0036));
        float lL = (luma(texture2D(uImg, clamp(uv - ex + ey * 0.5, 0.0, 1.0)).rgb) +
                    luma(texture2D(uImg, clamp(uv - ex - ey * 0.5, 0.0, 1.0)).rgb)) * 0.5;
        float lR = (luma(texture2D(uImg, clamp(uv + ex + ey * 0.5, 0.0, 1.0)).rgb) +
                    luma(texture2D(uImg, clamp(uv + ex - ey * 0.5, 0.0, 1.0)).rgb)) * 0.5;
        float lU = (luma(texture2D(uImg, clamp(uv - ey + ex * 0.5, 0.0, 1.0)).rgb) +
                    luma(texture2D(uImg, clamp(uv - ey - ex * 0.5, 0.0, 1.0)).rgb)) * 0.5;
        float lD = (luma(texture2D(uImg, clamp(uv + ey + ex * 0.5, 0.0, 1.0)).rgb) +
                    luma(texture2D(uImg, clamp(uv + ey - ex * 0.5, 0.0, 1.0)).rgb)) * 0.5;
        float grad = length(vec2(lR - lL, lD - lU));
        float edgeLo = mix(0.068, 0.050, nightFogFactor);
        float noiseFloor = smoothstep(0.05, 0.17, origY);
        float edgeMask = smoothstep(edgeLo, 0.24, grad) * noiseFloor * (1.0 - smoothstep(0.80, 0.96, glow));
        float roadBoost = mix(0.65, 1.25, smoothstep(0.32, 0.95, uv.y));
        mapped = mix(mapped, clamp(mapped * 0.48 + uEdgeColor * 1.12, 0.0, 1.0), edgeMask * uEdge * roadBoost * 0.80);
      }

      gl_FragColor = vec4(mapped, 1.0);
    }
  `
};
