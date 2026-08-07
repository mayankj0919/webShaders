#version 330 core

// Plasma Nebula — Procedural cosmic plasma with sine wave layering
// Purely procedural, does NOT sample tex0

uniform float iTime;
uniform vec2 iResolution;

in vec2 fragCoord;
out vec4 fragColor;

// HSV to RGB conversion
vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

// Pseudo-random hash
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    // Normalize coordinates to [0, 4π] range to match the original effect
    vec2 uv = fragCoord * 4.0 * 3.14159;

    float t = iTime * 0.8;

    // 5-layer plasma function (matching the original numpy version)
    float v1 = sin(uv.x * 1.0 + t);
    float v2 = sin(uv.y * 1.2 - t * 0.7);
    float v3 = sin((uv.x + uv.y) * 0.7 + t * 0.5);
    float v4 = sin(length(uv) * 0.8 - t * 0.6);
    float v5 = sin(uv.x * 0.5 + sin(uv.y * 0.5 + t * 0.3) * 2.0);

    float v = (v1 + v2 + v3 + v4 + v5) / 5.0;  // Range [-1, 1]

    // Map to hue: purple-blue-cyan range [0.55, 1.0]
    float hue = (v + 1.0) / 2.0 * 0.25 + 0.55;
    float sat = 0.85;
    float val = (v + 1.0) / 2.0 * 0.7 + 0.25;

    // Pulsing brightness
    float pulse = (sin(iTime * 2.5) + 1.0) / 2.0 * 0.12;
    val += pulse;

    vec3 color = hsv2rgb(vec3(hue, sat, val));

    // Sparkle particles via hash
    vec2 cellSize = vec2(30.0, 30.0) / iResolution;
    vec2 cell = floor(fragCoord / cellSize);
    float sparklePhase = hash(cell) * 6.2832;
    float sparkleSpeed = hash(cell + 100.0) * 0.5 + 0.2;
    float sparkle = (sin(iTime * sparkleSpeed * 3.0 + sparklePhase) + 1.0) / 2.0;

    if (sparkle > 0.85) {
        // Distance from cell center
        vec2 cellCenter = (cell + 0.5) * cellSize;
        float dist = length(fragCoord - cellCenter) / length(cellSize * 0.5);
        float glow = smoothstep(1.0, 0.0, dist) * (sparkle - 0.85) * 6.67;
        color += vec3(0.8, 0.7, 1.0) * glow * 0.4;
    }

    // Soft glow (approximated via slight color boost in bright areas)
    color = mix(color, color * 1.15, smoothstep(0.4, 0.8, val));

    fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
