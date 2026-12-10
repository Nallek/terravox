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
    clip_hole: vec4<f32>,
    spring_markers: array<vec4<f32>, 8>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) ao: f32,
    @location(2) normal: vec3<f32>,
    @location(3) wetness: f32,
    @location(4) mat_a: vec4<f32>,
    @location(5) mat_b: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_xz: vec2<f32>,
    @location(1) ao_flag: f32,
}

@vertex
fn vs_main(in: VertexIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = frame.light_view_proj * vec4<f32>(in.position, 1.0);
    out.world_xz = in.position.xz;
    out.ao_flag = in.ao;
    return out;
}

@fragment
fn fs_main(in: VsOut) {
    if (in.ao_flag >= 0.0 && frame.clip_hole.z > 0.5) {
        let ch_dx = abs(in.world_xz.x - frame.clip_hole.x);
        let ch_dz = abs(in.world_xz.y - frame.clip_hole.y);
        if (max(ch_dx, ch_dz) < frame.clip_hole.z - 4.0) {
            discard;
        }
    }
}
