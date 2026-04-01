#version 450

layout(location = 0) in vec2 position;
layout(location = 1) in vec2 uv;

layout(location = 0) out vec2 v_uv;

layout(push_constant) uniform PushConstantData {
    mat4 projection;
    vec4 color;
    vec2 global_position;
} pc;

void main() {
    vec2 world_pos = position + pc.global_position;
    gl_Position = pc.projection * vec4(world_pos, 0.0, 1.0);
    v_uv = uv;
}
