/**
 * ClearWay WebGL Shaders
 * - Dual orthogonal pipeline: uDehaze (0..1) + uNight (0..1)
 *   Enables simultaneous dehazing + night shadow lift + glare suppression
 *   for winter night fog!
 * - Adaptive precision (highp when supported, mediump fallback)
 * - Noise-gated shadow lift to eliminate purple/green sensor speckles
 * - Resolution-aware unrolled bilateral denoise & Sobel edge/lane assist
 * - Screen-aligned compare wipe & optional HUD mirror flip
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
    uniform float uDehaze;        // 0..1 DCP dehazing amount (works in Day Fog AND Night Fog!)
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

      // Crisp split divider line (screen-space so it aligns with draggable handle)
      if (uCompareActive > 0.5 && uCmp > 0.003 && uCmp < 0.997) {
        float dist = abs(vScreen.x - uCmp);
        if (dist < max(uPx.x * 1.4, 0.0011)) {
          gl_FragColor = vec4(mix(uEdgeColor, vec3(1.0), 0.35), 1.0);
          return;
        }
      }

      // Raw original side when compare wipe is active
      if (uCmp > 0.001 && vScreen.x < uCmp) {
        gl_FragColor = vec4(orig, 1.0);
        return;
      }

      // 8-tap edge-preserving bilateral denoise & local blur (unrolled for WebGL 1.0 safety)
      // Tight sigma preserves faint lane markings, poles, and distant vehicle edges!
      vec2 stepPx = clamp(uPx * 1.45, vec2(0.00065), vec2(0.0030));
      vec2 stepDiag = stepPx * 0.70710678;
      vec3 sum = orig;
      vec3 blur = vec3(0.0);
      float wSum = 1.0;
      float noiseSigma = mix(115.0, 68.0, uNight);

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

      // Lighter denoise keeps distant vehicles, signs, and road markings razor sharp
      float denoiseAmt = mix(0.20, 0.46, uNight) * uStrength;
      vec3 clean = mix(orig, sum / wSum, denoiseAmt);

      // Map texture: R=guided_a, G=guided_b, B=glow_bloom
      vec4 mapSample = texture2D(uMap, uv);
      float origY = luma(orig);
      float glow = mapSample.b;

      // --- STAGE 1: ORTHOGONAL DCP DEHAZING (Day Fog AND Night Fog!) ---
      float tRaw = (mapSample.r * 4.0 - 2.0) * origY + (mapSample.g * 4.0 - 2.0);
      // Sky protection in daytime; gentler floor at night so dark sky never crushes
      float skyFactor = smoothstep(0.55, 0.92, origY) * smoothstep(0.52, 0.08, uv.y) * (1.0 - uNight);
      float tBaseFloor = mix(0.22, 0.34, uNight);
      float tFloor = mix(tBaseFloor, 0.54, skyFactor);
      float t = clamp(tRaw, tFloor, 1.0);

      // Protect ultra-dark pure-black noise regions from being subtracted below zero in night fog
      float nightDehazeGate = mix(1.0, smoothstep(0.02, 0.12, origY), uNight);
      float effDehaze = uDehaze * uStrength * nightDehazeGate;
      float effT = mix(1.0, t, effDehaze * mix(0.95, 0.84, uNight));

      vec3 fogRecovered = clamp((clean - uA) / max(effT, 0.22) + uA, 0.0, 1.0);
      // Recover subtle rich dark contrast against pale fog veil (keeps distant vehicles crisp!)
      float fogLuma = luma(fogRecovered);
      float sCurve = fogLuma * fogLuma * (3.0 - 2.0 * fogLuma);
      float sMix = effDehaze * mix(0.32, 0.22, uNight);
      fogRecovered = clamp(fogRecovered * (mix(fogLuma, sCurve, sMix) / max(fogLuma, 0.02)), 0.0, 1.0);

      // In heavy night fog, also gently pull down milky headlight backscatter veil
      float nightFogFactor = uNight * uDehaze;
      if (nightFogFactor > 0.01) {
        vec3 scatterTint = uA * (0.24 * nightFogFactor * uStrength * smoothstep(0.06, 0.32, origY) * (1.0 - smoothstep(0.75, 0.98, origY)));
        fogRecovered = max(fogRecovered - scatterTint * 0.50, 0.0);
      }

      vec3 color = mix(clean, fogRecovered, effDehaze);

      // Apply gentle exposure trim before tone curve
      float expMul = exp2(uExposure * 1.45);
      color = clamp(color * expMul, 0.0, 1.4);

      // --- STAGE 2: CLAHE LOCAL CONTRAST ---
      float y = luma(color);
      float eqY = evalClahe(clamp(y, 0.0, 1.0), uv);
      // Stronger local separation in dense fog & winter night fog for maximum object visibility
      float claheWeight = mix(0.48, mix(0.38, 0.50, uDehaze), uNight);
      float ny = mix(y, eqY, uStrength * claheWeight);

      // --- STAGE 3: PHOTOGRAPHIC NIGHT SHADOW LIFT & HIGHLIGHT ROLL-OFF ---
      if (uNight > 0.01) {
        // Stronger shadow visibility for dark pedestrians, unlit trucks, and potholes
        float liftStrength = mix(0.40, 0.34, uDehaze);
        float liftPower = 1.0 - liftStrength * uStrength * uNight * (1.0 - smoothstep(0.0, 0.68, ny));
        float lifted = pow(max(ny, 0.0), max(liftPower, 0.48));
        // Gentle toe keeps pitch-black noise clean instead of milky gray
        float toe = smoothstep(0.0, 0.08, ny);
        lifted = mix(ny * 0.85, lifted, toe);
        // Soft shoulder compression so streetlights & fog-scattered beams don't clip
        float rolled = lifted / (1.0 + mix(0.16, 0.24, uDehaze) * uStrength * lifted * lifted);
        ny = mix(ny, rolled, uNight);
      }

      // --- STAGE 4: INDEPENDENT ADAPTIVE ANTI-GLARE LIMITER ---
      // Protect RED brake/taillights ahead from being dimmed as oncoming white/blue headlight glare!
      float redDominance = clamp((orig.r - max(orig.g, orig.b) - 0.10) * 4.5, 0.0, 1.0);
      float taillightProtect = 1.0 - redDominance * 0.85;

      // Headlights bloom wider in fog, so boost halo damping when both uNight and uDehaze are high
      float glareEnergy = max(y, glow * mix(1.75, 2.05, nightFogFactor));
      float glareThreshold = mix(0.68, mix(0.50, 0.44, uDehaze), uNight);
      float glareMask = smoothstep(glareThreshold, 0.97, glareEnergy) * taillightProtect;
      float glareStrength = uGlareCut * mix(0.32, mix(0.76, 0.86, uDehaze), uNight);
      ny *= 1.0 - glareStrength * glareMask;

      // Local backscatter halo damping around fog-diffused headlight blooms (red tails spared)
      float haloMask = smoothstep(mix(0.20, 0.14, nightFogFactor), 0.72, glow) * (1.0 - glareMask * 0.35) * taillightProtect;
      ny *= 1.0 - glareStrength * mix(0.26, 0.42, nightFogFactor) * haloMask;

      // Reconstruct RGB with noise-gated chroma preservation in deep shadows
      float scale = clamp(ny / max(y, 0.018), 0.15, 3.2);
      vec3 mapped = color * scale;

      // Prevent purple/green sensor speckles when shadow lift amplifies dark noise
      float shadowNoiseGate = smoothstep(0.03, 0.19, origY);
      float desatFactor = uNight * uStrength * (1.0 - shadowNoiseGate) * 0.68;
      mapped = mix(mapped, vec3(luma(mapped)), desatFactor);

      // Coring micro-contrast sharpening: boosts real road/vehicle detail while skipping tiny ISO grain!
      vec3 detail = clamp(orig - blur, -0.15, 0.15);
      float detailMag = length(detail);
      float coring = smoothstep(0.008, 0.032, detailMag);
      float sharpAmt = uStrength * mix(1.25, mix(0.55, 0.95, uDehaze), uNight);
      mapped += detail * sharpAmt * coring * smoothstep(0.035, 0.14, origY);

      // Warm / Amber backscatter & blue-light cut (extra subtle boost automatically in Night Fog)
      float effWarm = clamp(uWarm + nightFogFactor * 0.18 * uStrength, 0.0, 1.0);
      vec3 warmTint = mix(vec3(1.0), vec3(1.06, 0.95, 0.72), effWarm);
      mapped *= warmTint;

      mapped = clamp(mapped, 0.0, 1.0);

      // --- STAGE 5: SMOOTHED SOBEL EDGE / LANE ASSIST (reduced asphalt flicker) ---
      if (uEdge > 0.01) {
        vec2 ex = vec2(clamp(uPx.x * 2.1, 0.0012, 0.0038), 0.0);
        vec2 ey = vec2(0.0, clamp(uPx.y * 2.1, 0.0012, 0.0038));
        // Wider 2-tap averaged luminance samples suppress single-pixel ISO grain shimmer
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
        // Gate out ultra-dark noisy asphalt grain and blown headlight cores
        float noiseFloor = smoothstep(0.05, 0.17, origY);
        float edgeMask = smoothstep(edgeLo, 0.24, grad) * noiseFloor * (1.0 - smoothstep(0.80, 0.96, glow));
        float roadBoost = mix(0.65, 1.25, smoothstep(0.32, 0.95, uv.y));
        mapped = mix(mapped, clamp(mapped * 0.48 + uEdgeColor * 1.12, 0.0, 1.0), edgeMask * uEdge * roadBoost * 0.80);
      }

      gl_FragColor = vec4(mapped, 1.0);
    }
  `
};
