#version 330 core
uniform float iTime;
uniform vec2 iResolution;
uniform sampler2D tex0;
in vec2 fragCoord;
out vec4 fragColor;

// 2D Hash
vec2 hash(vec2 p) {
    p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return -1.0 + 2.0 * fract(sin(p) * 43758.5453123);
}

// Simplex noise
float noise(vec2 p) {
    const float K1 = 0.366025404;
    const float K2 = 0.211324865;
    vec2 i = floor(p + (p.x + p.y) * K1);
    vec2 a = p - i + (i.x + i.y) * K2;
    float m = step(a.y, a.x); 
    vec2 o = vec2(m, 1.0 - m);
    vec2 b = a - o + K2;
    vec2 c = a - 1.0 + 2.0 * K2;
    vec3 h = max(0.5 - vec3(dot(a,a), dot(b,b), dot(c,c)), 0.0);
    vec3 n = h * h * h * h * vec3(dot(a, hash(i)), dot(b, hash(i + o)), dot(c, hash(i + 1.0)));
    return dot(n, vec3(70.0));
}

void main() {
    vec2 uv = fragCoord;
    
    // Create animated wavy distortion (refraction)
    float n1 = noise(uv * 4.0 + iTime * 0.5);
    float n2 = noise(uv * 6.0 - iTime * 0.4);
    vec2 distortion = vec2(n1, n2) * 0.05;
    
    // Chromatic aberration (RGB shift) during refraction
    float r = texture(tex0, clamp(uv + distortion + vec2(0.015, 0.0), 0.0, 1.0)).r;
    float g = texture(tex0, clamp(uv + distortion, 0.0, 1.0)).g;
    float b = texture(tex0, clamp(uv + distortion - vec2(0.015, 0.0), 0.0, 1.0)).b;
    vec3 color = vec3(r, g, b);
    
    // Add a glossy glass highlight
    float highlight = smoothstep(0.2, 0.6, n1 * n2 + 0.2);
    color += vec3(0.3, 0.5, 0.6) * highlight;
    
    // Subtle darkening at edges
    vec2 center = uv - 0.5;
    float dist = length(center * vec2(1.0, iResolution.y / iResolution.x));
    color *= smoothstep(0.9, 0.4, dist);
    
    fragColor = vec4(color, 1.0);
}
