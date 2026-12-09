// Instanced 3D Flora Shadow Pass (casts real 4096px swaying shadows from trees & shrubs onto terrain!)

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    world_info: vec4<f32>,
    style_params: vec4<f32>,
    region_rect: vec4<f32>,
    region_extra: vec4<f32>,
    cursor_ring: vec4<f32>,
    viewport: vec4<f32>,
    env_extra: vec4<f32>,
    spring_markers: array<vec4<f32>, 8>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) flex: f32,
    @location(6) inst_pos_scale: vec4<f32>,
    @location(7) inst_rot_tint_kind: vec4<f32>,
}

@vertex
fn vs_main(in: VertIn) -> @builtin(position) vec4<f32> {
    let base_pos = in.inst_pos_scale.xyz;
    let sc = in.inst_pos_scale.w;
    let yaw = in.inst_rot_tint_kind.x;
    let tint_var = in.inst_rot_tint_kind.y;
    let h_scale = in.inst_rot_tint_kind.z;

    let cy = cos(yaw);
    let sy = sin(yaw);
    let lp = vec3<f32>(in.pos.x * sc, in.pos.y * sc * h_scale, in.pos.z * sc);
    let rot_p = vec3<f32>(lp.x * cy - lp.z * sy, lp.y, lp.x * sy + lp.z * cy);

    let time = frame.camera_pos.w;
    let wind_dir = normalize(frame.env_extra.zw + vec2<f32>(1e-4, 0.0));
    let gust_phase = dot(base_pos.xz, wind_dir) * 0.13 - time * 1.45 + sin(base_pos.x * 0.05 - base_pos.z * 0.04) * 1.8;
    let gust = 0.55 + 0.45 * sin(gust_phase);
    let flutter = sin(dot(base_pos.xz, wind_dir) * 0.65 - time * 3.1 + tint_var * 6.28318 + lp.y * 1.2);
    let sway_amt = in.flex * sc * (0.28 * gust + 0.11 * flutter);

    let world_pos = base_pos + rot_p + vec3<f32>(wind_dir.x * sway_amt, 0.0, wind_dir.y * sway_amt);
    return frame.light_view_proj * vec4<f32>(world_pos, 1.0);
}
