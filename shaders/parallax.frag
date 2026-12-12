// Fake-3D parallax for a cut-out bust.  GLSL ES 1.00 (also compiled on desktop by tools/preview.py).
//
// uColor : premultiplied RGBA of the anonymized portrait (alpha = matte)
// uDepth : R = relative nearness (1 = nose tip, 0 = background), A = blurred matte (for the drop shadow)
//
// Every screen pixel marches a ray through the height field from near to far and takes the colour where
// it first hits, so near parts slide over far parts and occlude them as the view offset changes.
precision highp float;

varying vec2 vUv;

uniform sampler2D uColor;
uniform sampler2D uDepth;
uniform vec2 uOffset;     // uv shift per unit of depth (from device tilt)
uniform float uFocus;     // depth that stays put (face centre)
uniform float uZoom;      // < 1 shows a margin around the cut-out
uniform vec2 uLight;      // light direction xy (moves with tilt)
uniform float uShade;     // 0..1 strength of depth relighting
uniform vec2 uTexel;      // 1 / depth texture size

const int STEPS = 40;

float depthAt(vec2 uv) {
    return texture2D(uDepth, uv).r;
}

bool inside(vec2 uv) {
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
}

void main() {
    vec2 uv = (vUv - 0.5) / uZoom + 0.5;

    // ---- backdrop: dark studio gradient + soft drop shadow of the cut-out ----
    vec2 p = vUv - vec2(0.5, 0.42);
    float r = length(p * vec2(1.0, 0.8));
    vec3 bg = mix(vec3(0.16, 0.17, 0.20), vec3(0.035, 0.035, 0.045), smoothstep(0.0, 0.75, r));
    vec2 shUv = uv - uOffset * (0.0 - uFocus) * 1.6 + vec2(0.0, 0.012);
    float sh = inside(shUv) ? texture2D(uDepth, shUv).a : 0.0;
    bg *= 1.0 - 0.55 * sh;

    // far outside the portrait nothing can be hit (max shift is ~0.11): skip the march
    if (uv.x < -0.2 || uv.x > 1.2 || uv.y < -0.2 || uv.y > 1.2) {
        gl_FragColor = vec4(bg, 1.0);
        return;
    }

    // ---- ray march: height h from 1 (nearest) to 0 (background) ----
    float stepH = 1.0 / float(STEPS);
    vec2 prevUv = uv - uOffset * (1.0 - uFocus);
    float prevDiff = depthAt(prevUv) - 1.0;
    vec2 hitUv = uv - uOffset * (0.0 - uFocus);
    bool found = prevDiff >= 0.0;
    if (found) hitUv = prevUv;
    for (int i = 1; i <= STEPS; i++) {
        if (found) break;
        float h = 1.0 - float(i) * stepH;
        vec2 sUv = uv - uOffset * (h - uFocus);
        float diff = depthAt(sUv) - h;
        if (diff >= 0.0) {
            float t = prevDiff / (prevDiff - diff);
            hitUv = mix(prevUv, sUv, t);
            found = true;
        }
        prevUv = sUv;
        prevDiff = diff;
    }

    vec4 c = inside(hitUv) ? texture2D(uColor, hitUv) : vec4(0.0);

    // ---- relight from the depth normal so the bust reads as a solid ----
    float dx = depthAt(hitUv + vec2(uTexel.x * 2.0, 0.0)) - depthAt(hitUv - vec2(uTexel.x * 2.0, 0.0));
    float dy = depthAt(hitUv + vec2(0.0, uTexel.y * 2.0)) - depthAt(hitUv - vec2(0.0, uTexel.y * 2.0));
    vec3 n = normalize(vec3(-dx * 18.0, dy * 18.0, 1.0));
    vec3 l = normalize(vec3(uLight, 1.0));
    float lambert = dot(n, l);
    float shade = mix(1.0, 0.72 + 0.34 * lambert, uShade);
    c.rgb *= shade;

    gl_FragColor = vec4(c.rgb + bg * (1.0 - c.a), 1.0);
}
