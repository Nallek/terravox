// Stylized Atmospheric Sky Dome with Volumetric-Feeling Sunlit Cumulus & Cirrus Clouds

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
    env_extra: vec4<f32>, // x = snow_line, y = pad, z = pad, w = pad
    clip_hole: vec4<f32>,
    spring_markers: array<vec4<f32>, 8>,
}

struct PaletteUniform {
    grass: vec4<f32>,
    rock: vec4<f32>,
    snow: vec4<f32>,
    sand: vec4<f32>,
    dirt: vec4<f32>,
    moss: vec4<f32>,
    basalt: vec4<f32>,
    water_shallow: vec4<f32>,
    water_deep: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sun_color: vec4<f32>,
    shadow_tint: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> pal: PaletteUniform;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var out: VsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.9999, 1.0);
    out.ndc = pos[vid];
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let d = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * d);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm_clouds(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 5; i = i + 1) {
        v += a * vnoise(q);
        q = mat2x2<f32>(0.8, 0.6, -0.6, 0.8) * q * 2.04;
        a *= 0.5;
    }
    return v;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let near_w = frame.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_w = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let ray_dir = normalize(far_w.xyz / far_w.w - near_w.xyz / near_w.w);

    let up = clamp(ray_dir.y, -0.25, 1.0);
    let horizon_t = pow(1.0 - clamp(up, 0.0, 1.0), 2.5);
    var col = mix(pal.sky_zenith.rgb, pal.sky_horizon.rgb, horizon_t);

    // Warm golden atmospheric scattering band near the sun's azimuth along the horizon
    let sun_dir = normalize(frame.sun_dir.xyz);
    let sun_dot = max(dot(ray_dir, sun_dir), 0.0);
    let warm_horizon = pow(sun_dot, 3.0) * pow(1.0 - abs(ray_dir.y), 4.0) * 0.24;
    col += pal.sun_color.rgb * warm_horizon;

    if (ray_dir.y < 0.0) {
        let down_t = clamp(-ray_dir.y * 4.5, 0.0, 1.0);
        col = mix(pal.sky_horizon.rgb * 0.92, pal.water_deep.rgb * 1.15, down_t);
    }

    // Crisp sun disc + Mie atmospheric halo
    let halo = pow(sun_dot, 12.0) * 0.14 + pow(sun_dot, 96.0) * 0.42;
    let disc = smoothstep(0.9985, 0.9994, sun_dot) * 2.4;
    col += pal.sun_color.rgb * (halo + disc);

    // Multi-layered stylized sunlit clouds with warm crests & cool undersides
    if (ray_dir.y > 0.025) {
        let t = frame.camera_pos.w * 0.006;
        let cloud_uv = ray_dir.xz / (ray_dir.y + 0.16) * 1.25 + vec2<f32>(t, t * 0.35);
        let c_base = fbm_clouds(cloud_uv);
        let c_sun = fbm_clouds(cloud_uv + sun_dir.xz * 0.14);
        let density = smoothstep(0.49, 0.78, c_base) * smoothstep(0.025, 0.22, ray_dir.y);
        let light_rim = clamp((c_base - c_sun) * 3.5 + 0.58, 0.0, 1.0);

        let cloud_shadow = mix(pal.shadow_tint.rgb * 0.95, pal.sky_horizon.rgb * 0.92, 0.55);
        let cloud_bright = mix(vec3<f32>(0.96, 0.97, 1.0), pal.sun_color.rgb * 0.58, 0.45 + 0.4 * pow(sun_dot, 4.0));
        let cloud_col = mix(cloud_shadow, cloud_bright, light_rim);
        col = mix(col, cloud_col, density * 0.68);
    }

    return vec4<f32>(col, 1.0);
}
