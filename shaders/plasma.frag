#version 330 core
uniform float iTime;
uniform vec2 iResolution;
in vec2 fragCoord;
out vec4 fragColor;

void main() {
    vec2 uv = fragCoord;
    vec2 p = uv * 3.0; // scale
    
    float t = iTime * 0.5;
    
    // Fluid turbulence math (creates swirling, continuous waves)
    for(int i = 1; i < 6; i++) {
        vec2 newp = p;
        newp.x += 0.5 / float(i) * sin(float(i) * p.y + t + 0.3);
        newp.y += 0.5 / float(i) * cos(float(i) * p.x + t + 0.3);
        p = newp;
    }
    
    // Map turbulence to intensity
    float intensity = 0.5 * sin(3.0 * p.x) + 0.5;
    
    // Color mapping: Deep purple -> Magenta -> Electric Cyan
    vec3 baseColor = vec3(0.1, 0.0, 0.3); 
    vec3 midColor  = vec3(0.8, 0.1, 0.9); 
    vec3 highColor = vec3(0.0, 0.9, 1.0); 
    
    vec3 color = mix(baseColor, midColor, smoothstep(0.0, 0.5, intensity));
    color = mix(color, highColor, smoothstep(0.5, 1.0, intensity));
    
    // Soft glowing vignette around the edges
    vec2 center = uv - 0.5;
    float dist = length(center * vec2(1.0, iResolution.y / iResolution.x));
    color *= smoothstep(0.9, 0.3, dist);
    
    fragColor = vec4(color, 1.0);
}
