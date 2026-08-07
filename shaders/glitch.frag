#version 330 core

// Digital Glitch — CRT/VHS distortion on webcam texture
// Samples tex0 with RGB channel separation, scanlines, block displacement

uniform float iTime;
uniform vec2 iResolution;
uniform sampler2D tex0;

in vec2 fragCoord;
out vec4 fragColor;

// Pseudo-random hash
float hash(float n) {
    return fract(sin(n) * 43758.5453123);
}

float hash2(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    vec2 uv = fragCoord;

    // --- Glitch intensity (random bursts keyed to fractional time) ---
    float glitchSeed = floor(iTime * 5.0);
    float glitchRand = hash(glitchSeed);
    float intensity = step(0.3, glitchRand) * hash(glitchSeed + 1.0);

    // --- Block displacement ---
    // Divide screen into horizontal strips; hash decides per-strip x-offset
    float blockCount = 20.0;
    float stripId = floor(uv.y * blockCount);
    float stripHash = hash(stripId + glitchSeed * 7.0);
    float blockActive = step(0.6, intensity) * step(0.5, stripHash);
    float blockShift = (stripHash - 0.5) * 0.15 * blockActive * intensity;
    vec2 blockUv = uv + vec2(blockShift, 0.0);

    // --- RGB channel separation ---
    float shift = intensity * 0.02;
    float r = texture(tex0, clamp(blockUv + vec2(shift, 0.0), 0.0, 1.0)).r;
    float g = texture(tex0, clamp(blockUv + vec2(0.0, shift * 0.5), 0.0, 1.0)).g;
    float b = texture(tex0, clamp(blockUv - vec2(shift, 0.0), 0.0, 1.0)).b;
    vec3 color = vec3(r, g, b);

    // --- Scanlines (darken every 3rd pixel row) ---
    float scanline = 1.0 - 0.08 * step(mod(gl_FragCoord.y + iTime * 60.0, 3.0), 1.0);
    color *= scanline;

    // --- Color inversion flash ---
    float flashSeed = floor(iTime * 10.0);
    float flashChance = hash(flashSeed + 42.0);
    if (intensity > 0.7 && flashChance > 0.85) {
        // Invert a horizontal band
        float bandCenter = hash(flashSeed + 99.0);
        float bandHalf = 0.08 + hash(flashSeed + 77.0) * 0.1;
        float inBand = step(abs(uv.y - bandCenter), bandHalf);
        color = mix(color, 1.0 - color, inBand);
    }

    // --- Noise grain ---
    float noise = (hash2(uv * iResolution + iTime * 100.0) - 0.5) * intensity * 0.15;
    color += noise;

    // --- Subtle green tint ---
    color.g += 0.02;

    // --- CRT vignette ---
    vec2 center = uv - 0.5;
    float dist = length(center * vec2(1.0, iResolution.y / iResolution.x));
    float vignette = smoothstep(0.9, 0.4, dist);
    color *= mix(0.3, 1.0, vignette);

    fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
