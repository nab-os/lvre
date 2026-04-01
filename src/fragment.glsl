#version 450
#include <src/engine.glsl>

struct Result {
    uint score;
    uint index;
};

layout(location = 0) out vec4 f_color;

layout(std430, set = 0, binding = 0) buffer InputScores {
    Result scores[];
};

layout(std430, set = 0, binding = 1) buffer InputScoresReduced {
    Result best_result[];
};
layout(set = 0, binding = 2) uniform texture2D trajectory;
layout(set = 0, binding = 3) uniform sampler s;

layout(push_constant) uniform PushConstantData {
    vec2 planet_b;
    vec2 planet_g;
    vec2 planet_r;
    vec2 spawn;
    vec2 window_size;
    uint width;
    uint height;
    uint subpixel_division;
} pc;

vec3 turbo(float x)
{
    const vec4 kRed = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kGreen = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kBlue = vec4(0.10667330, 13.01702000, -68.04478000, 159.44750000);

    return clamp(vec3(
        kRed.x + x*(kRed.y + x*(kRed.z + x*kRed.w)),
        kGreen.x + x*(kGreen.y + x*(kGreen.z + x*kGreen.w)),
        kBlue.x + x*(kBlue.y + x*(kBlue.z + x*kBlue.w))
    ), 0.0, 1.0);
}

void main() {
    Result result = best_result[0];
    float rx = float(result.index % pc.width);
    float ry = float(result.index / pc.width);
    vec2 sim_coord = vec2(rx, ry) / pc.subpixel_division;
    vec2 best_velocity = screen_to_world(sim_coord) - pc.spawn;

    vec2 uv = gl_FragCoord.xy / pc.window_size;

    float sim_aspect = float(pc.width) / float(pc.height);
    float win_aspect = pc.window_size.x / pc.window_size.y;

    vec2 sim_uv;

    if (win_aspect > sim_aspect)
    {
        // window is wider - horizontal bars
        float scale = sim_aspect / win_aspect;
        sim_uv = vec2((uv.x - 0.5) / scale + 0.5, uv.y);
    }
    else
    {
        // window is taller - vertical bars
        float scale = win_aspect / sim_aspect;
        sim_uv = vec2(uv.x, (uv.y - 0.5) / scale + 0.5);
    }

    // bars
    if (sim_uv.x < 0.0 || sim_uv.x > 1.0 || sim_uv.y < 0.0 || sim_uv.y > 1.0)
    {
        f_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    uint idx = uint(sim_uv.x * float(pc.width));
    uint idy = uint(sim_uv.y * float(pc.height));
    uint index = uint(idx + idy * float(pc.width));

    uint score = scores[index].score;
    uint max_score = result.score;
    float score_norm = 0.0;
    if (max_score > 0) {
        score_norm = float(score) / float(max_score);
    }
    float score_scaled = pow(score_norm, 0.4);

    vec3 color = turbo(score_scaled);

    float x = float(idx) / pc.subpixel_division;
    float y = float(idy) / pc.subpixel_division;
    vec2 pixel_world = screen_to_world(vec2(x, y));
    if (distance(pc.planet_b, pixel_world) < 15.0) {
        color = vec3(0.0, 0.0, 1.0);
    }
    if (distance(pc.planet_g, pixel_world) < 15.0) {
        color = vec3(0.0, 1.0, 0.0);
    }
    if (distance(pc.planet_r, pixel_world) < 15.0) {
        color = vec3(1.0, 0.0, 0.0);
    }
    if (distance(pc.spawn, pixel_world) < 7.0) {
        color = vec3(1.0, 1.0, 1.0);
    }

    vec2 best_world_click = best_velocity + pc.spawn;
    if (distance(pixel_world, best_world_click) < 15.0) {
        vec2 pixel_to_velocity = pixel_world - best_world_click;
        float cross_h = step(abs(pixel_to_velocity.y), 0.5);
        float cross_v = step(abs(pixel_to_velocity.x), 0.5);
        float cross = max(cross_h, cross_v);
        vec3 cross_color = vec3(1.0, 1.0, 1.0);
        color = mix(color, cross_color, cross);
    }

    vec4 trajectory_data = texture(sampler2D(trajectory, s), vec2(sim_uv.x, sim_uv.y));
    color = mix(color, trajectory_data.xyz, trajectory_data.w);

    f_color = vec4(color, 1.0);
}
