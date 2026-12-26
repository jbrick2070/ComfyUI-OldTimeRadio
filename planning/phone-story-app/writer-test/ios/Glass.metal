// Curved screen glass for the progress show: bend, color fringe, glow, scanlines, a ring when a step lands,
// and glow that follows the voice (`level`).
#include <metal_stdlib>
#include <SwiftUI/SwiftUI_Metal.h>
using namespace metal;

[[ stitchable ]] half4 glass(float2 p, SwiftUI::Layer layer, float2 size, float time, float hit, float ring, float level) {
    float2 uv = p / size * 2 - 1;
    float r2 = dot(uv, uv);
    float2 q = (uv * (1 + 0.022 * r2) + 1) * 0.5 * size;
    // The ring travels out from the middle and bends what it passes.
    float2 fromMiddle = q - size * float2(0.5, 0.55);
    float d = length(fromMiddle), front = ring * size.y * 0.8;
    float wave = exp(-pow((d - front) / 34, 2)) * hit * smoothstep(30.0, 120.0, d);
    q -= normalize(fromMiddle + 0.001) * wave * 14;
    float fringe = 0.2 + 0.25 * r2 + 5 * wave + 1.5 * hit;   // calm glass at rest, so words stay sharp
    half4 c = layer.sample(q);
    c.r = layer.sample(q + float2(fringe, 0)).r;
    c.b = layer.sample(q - float2(fringe, 0)).b;
    half3 glow = 0;
    for (int i = 0; i < 8; i++) {
        float a = i * 0.7854;
        float2 o = float2(cos(a), sin(a));
        glow += layer.sample(q + o * 2).rgb * 0.045h + layer.sample(q + o * 5).rgb * 0.028h;
    }
    c.rgb += glow * (0.55h + 0.5h * half(hit) + 1.6h * half(level));
    c.rgb *= 0.96h + 0.04h * half(sin(q.y * 2.1 + time * 2));
    c.rgb *= half(1 - 0.20 * r2);
    c.rgb += half3(0.87, 0.71, 0.36) * half(wave * 0.35);
    float2 edge = step(0, q) * step(q, size);
    return half4(mix(half3(0.09, 0.04, 0.17), c.rgb, half(edge.x * edge.y)), 1);   // the night purple shows past the edge
}
