#version 330 core

// Thermal Scan — Infrared heat vision with custom INFERNO gradient
// Computes luminance from webcam texture and maps to thermal colormap

uniform float iTime;
uniform vec2 iResolution;
uniform sampler2D tex0;

in vec2 fragCoord;
out vec4 fragColor;

// 5-stop INFERNO-style thermal gradient ramp
vec3 inferno(float t) {
    // Color stops matching matplotlib's INFERNO colormap
    const vec3 c0 = vec3(0.001, 0.000, 0.014);   // black
    const vec3 c1 = vec3(0.281, 0.047, 0.471);   // dark purple
    const vec3 c2 = vec3(0.866, 0.317, 0.149);   // red-orange
    const vec3 c3 = vec3(0.993, 0.745, 0.154);   // yellow
    const vec3 c4 = vec3(0.988, 0.998, 0.745);   // bright white-yellow

    t = clamp(t, 0.0, 1.0);
    if (t < 0.25) return mix(c0, c1, t / 0.25);
    if (t < 0.50) return mix(c1, c2, (t - 0.25) / 0.25);
    if (t < 0.75) return mix(c2, c3, (t - 0.50) / 0.25);
    return mix(c3, c4, (t - 0.75) / 0.25);
}

void main() {
    vec2 uv = fragCoord;
    vec2 texel = 1.0 / iResolution;

    // Sample webcam and compute luminance (BT.601)
    vec3 cam = texture(tex0, uv).rgb;
    float lum = dot(cam, vec3(0.299, 0.587, 0.114));

    // Apply INFERNO thermal gradient
    vec3 color = inferno(lum);

    // --- Sobel edge detection for heat signature glow ---
    float tl = dot(texture(tex0, uv + vec2(-texel.x, -texel.y)).rgb, vec3(0.299, 0.587, 0.114));
    float tr = dot(texture(tex0, uv + vec2( texel.x, -texel.y)).rgb, vec3(0.299, 0.587, 0.114));
    float bl = dot(texture(tex0, uv + vec2(-texel.x,  texel.y)).rgb, vec3(0.299, 0.587, 0.114));
    float br = dot(texture(tex0, uv + vec2( texel.x,  texel.y)).rgb, vec3(0.299, 0.587, 0.114));
    float l  = dot(texture(tex0, uv + vec2(-texel.x,  0.0    )).rgb, vec3(0.299, 0.587, 0.114));
    float r  = dot(texture(tex0, uv + vec2( texel.x,  0.0    )).rgb, vec3(0.299, 0.587, 0.114));
    float t  = dot(texture(tex0, uv + vec2( 0.0,     -texel.y)).rgb, vec3(0.299, 0.587, 0.114));
    float b  = dot(texture(tex0, uv + vec2( 0.0,      texel.y)).rgb, vec3(0.299, 0.587, 0.114));

    float sobelX = -tl - 2.0*l - bl + tr + 2.0*r + br;
    float sobelY = -tl - 2.0*t - tr + bl + 2.0*b + br;
    float edge = length(vec2(sobelX, sobelY));

    // Additive warm edge glow
    color += vec3(0.7, 0.9, 1.0) * smoothstep(0.05, 0.3, edge) * 0.35;

    // --- Animated scan line ---
    float scanPos = mod(iTime * 0.4, 1.0);
    float scanDist = abs(uv.y - scanPos);
    float scanLine = smoothstep(0.015, 0.0, scanDist);
    color += vec3(0.7, 1.0, 1.0) * scanLine * 0.5;

    // --- Grid overlay ---
    float gridSpacing = 30.0;
    vec2 gridUv = mod(fragCoord * iResolution, gridSpacing);
    float gridLine = step(gridUv.x, 1.0) + step(gridUv.y, 1.0);
    gridLine = min(gridLine, 1.0);
    color = mix(color, vec3(0.24, 0.24, 0.32), gridLine * 0.25);

    // --- Vignette ---
    vec2 center = (uv - 0.5) * 2.0;
    float dist = length(center);
    float vignette = smoothstep(1.5, 0.7, dist);
    color *= mix(0.2, 1.0, vignette);

    fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
