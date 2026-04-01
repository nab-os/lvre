#version 450

layout(set = 0, binding = 0) uniform texture2D atlas;
layout(set = 0, binding = 1) uniform sampler s;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 f_color;

layout(push_constant) uniform PushConstantData {
    mat4 projection;
    vec4 color;
    vec2 global_position;
} pc;
void main() {
    float alpha = texture(sampler2D(atlas, s), v_uv).r;
    alpha = smoothstep(0.1, 0.9, alpha);

    vec2 pos = gl_FragCoord.xy;
    vec3 rainbow = vec3(
        sin(pos.x * 0.05) * 0.5 + 0.5,
        sin(pos.x * 0.05 + 2.094) * 0.5 + 0.5,  // +120°
        sin(pos.x * 0.05 + 4.188) * 0.5 + 0.5   // +240°
    );

    f_color = vec4(rainbow, pc.color.a * alpha);
}
