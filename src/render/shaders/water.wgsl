// Realistic Water Surface Shader:
// - Reads live GPU shallow-water simulation state (height, water_depth, flow velocity)
// - Beer-Lambert physical depth absorption (clear turquoise shallows -> deep ocean navy)
// - True screen-space refraction of underwater seabed & rocks
// - Dual-phase flow-advected river/waterfall normals + Gerstner wave ripples
// - Shoreline contact foam + live velocity-driven rapids & waterfall whitewater foam
// - Schlick Fresnel sky reflections + GGX sun specular highlights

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
@group(0) @binding(2) var shadow_map: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<storage, read> sim_state: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> sim_vel: array<vec4<f32>>;
@group(1) @binding(2) var scene_color_tex: texture_2d<f32>;
@group(1) @binding(3) var scene_depth_tex: texture_depth_2d;
@group(1) @binding(4) var linear_sampler: sampler;

struct WaterVertIn {
    @location(0) grid_pos: vec2<f32>,
    @location(1) is_outer: f32,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) surf_normal: vec3<f32>,
    @location(2) water_depth: f32,
    @location(3) velocity: vec2<f32>,
    @location(4) is_outer: f32,
    @location(5) shadow_pos: vec4<f32>,
}

fn sample_cell(ix: i32, iz: i32) -> vec4<f32> {
    let w = i32(frame.world_info.x);
    let d = i32(frame.world_info.z);
    let cx = clamp(ix, 0, w - 1);
    let cz = clamp(iz, 0, d - 1);
    return sim_state[u32(cx) + u32(cz) * u32(w)];
}

fn sample_vel(ix: i32, iz: i32) -> vec2<f32> {
    let w = i32(frame.world_info.x);
    let d = i32(frame.world_info.z);
    let cx = clamp(ix, 0, w - 1);
    let cz = clamp(iz, 0, d - 1);
    return sim_vel[u32(cx) + u32(cz) * u32(w)].xy;
}

@vertex
fn vs_main(in: WaterVertIn) -> VsOut {
    let gx = in.grid_pos.x;
    let gz = in.grid_pos.y;
    let w_f = frame.world_info.x;
    let d_f = frame.world_info.z;
    let scale = frame.world_info.w;
    let sea = frame.sun_dir.w;
    let time = frame.camera_pos.w;
    let wave_amp = frame.style_params.z;

    let is_outer = in.is_outer;

    var water_y = sea;
    var depth = 24.0;
    var vel = vec2<f32>(0.0, 0.0);
    var surf_n = vec3<f32>(0.0, 1.0, 0.0);

    if (is_outer < 0.5) {
        let ix = i32(round(gx));
        let iz = i32(round(gz));
        let s_c = sample_cell(ix, iz);
        let h_c = s_c.x;
        depth = s_c.y;
        vel = sample_vel(ix, iz);

        if (depth > 0.015) {
            water_y = h_c + depth;
            // Smooth water surface normal across neighbors (ignoring dry neighbors to avoid cliff spikes)
            let sl = sample_cell(ix - 1, iz);
            let sr = sample_cell(ix + 1, iz);
            let st = sample_cell(ix, iz - 1);
            let sb = sample_cell(ix, iz + 1);
            let wl = select(water_y, sl.x + sl.y, sl.y > 0.02);
            let wr = select(water_y, sr.x + sr.y, sr.y > 0.02);
            let wt = select(water_y, st.x + st.y, st.y > 0.02);
            let wb = select(water_y, sb.x + sb.y, sb.y > 0.02);
            surf_n = normalize(vec3<f32>(wl - wr, 2.0, wt - wb));
        } else {
            // Tuck dry vertices safely below terrain so they never poke through
            water_y = h_c - 1.1;
            depth = 0.0;
        }
    } else {
        // Seamlessly match inner border water depth at the world edge, then deepen smoothly toward horizon
        let bx = clamp(gx, 0.0, w_f - 1.0);
        let bz = clamp(gz, 0.0, d_f - 1.0);
        let s_b = sample_cell(i32(round(bx)), i32(round(bz)));
        let out_dist = length(vec2<f32>(gx - bx, gz - bz));
        let edge_depth = max(s_b.y, max(sea - s_b.x, 1.5));
        depth = mix(edge_depth, 26.0, smoothstep(0.0, 55.0, out_dist));
    }

    // Gentle multi-directional Gerstner vertical swell (damped cleanly near shorelines)
    let swell_mask = smoothstep(0.15, 2.4, depth);
    let w1 = sin(gx * 0.16 + gz * 0.09 + time * 1.75) * 0.52;
    let w2 = sin(gx * -0.11 + gz * 0.21 + time * 2.35) * 0.34;
    let w3 = sin(gx * 0.31 - gz * 0.27 + time * 3.10) * 0.14;
    water_y += (w1 + w2 + w3) * wave_amp * swell_mask;

    let world_pos = vec3<f32>(gx * scale, water_y * scale, gz * scale);

    var out: VsOut;
    out.world_pos = world_pos;
    out.surf_normal = surf_n;
    out.water_depth = depth;
    out.velocity = vel;
    out.is_outer = is_outer;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.shadow_pos = frame.light_view_proj * vec4<f32>(world_pos, 1.0);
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

fn wave_height_fn(p: vec2<f32>, t: f32) -> f32 {
    var h = 0.0;
    h += vnoise(p * 0.36 + vec2<f32>(t * 0.55, t * 0.32)) * 0.50;
    h += vnoise(p * 0.82 - vec2<f32>(t * 0.48, -t * 0.61)) * 0.30;
    h += vnoise(p * 1.95 + vec2<f32>(-t * 0.85, t * 0.72)) * 0.15;
    h += vnoise(p * 4.10 + vec2<f32>(t * 1.15, -t * 0.95)) * 0.05;
    return h;
}

// Dual-phase flow-advected procedural ripple normal so rivers visibly rush downstream!
fn flow_normal(xz: vec2<f32>, vel: vec2<f32>, t: f32, amp: f32) -> vec3<f32> {
    let eps = 0.22;
    let flow = clamp(vel, vec2<f32>(-4.5), vec2<f32>(4.5)) * 0.42;

    let phase0 = fract(t * 0.35);
    let phase1 = fract(t * 0.35 + 0.5);
    let blend = abs(2.0 * phase0 - 1.0);

    let p0 = xz - flow * phase0 * 2.4;
    let p1 = xz - flow * phase1 * 2.4 + vec2<f32>(37.2, 19.8);

    let h0c = wave_height_fn(p0, t);
    let h0x = wave_height_fn(p0 + vec2<f32>(eps, 0.0), t);
    let h0z = wave_height_fn(p0 + vec2<f32>(0.0, eps), t);

    let h1c = wave_height_fn(p1, t);
    let h1x = wave_height_fn(p1 + vec2<f32>(eps, 0.0), t);
    let h1z = wave_height_fn(p1 + vec2<f32>(0.0, eps), t);

    let dhx = mix(h0x - h0c, h1x - h1c, blend) / eps;
    let dhz = mix(h0z - h0c, h1z - h1c, blend) / eps;

    let strength = (0.34 + length(flow) * 0.26) * clamp(amp * 2.2 + 0.55, 0.35, 1.8);
    return normalize(vec3<f32>(-dhx * strength, 1.0, -dhz * strength));
}

fn linearize_depth(d: f32, near: f32, far: f32) -> f32 {
    return (near * far) / max(far - d * (far - near), 1e-4);
}

fn sample_shadow(shadow_pos: vec4<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, proj.z - 0.0018);
}

fn sky_reflection(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    let h_t = pow(1.0 - up, 2.3);
    var col = mix(pal.sky_zenith.rgb, pal.sky_horizon.rgb, h_t);
    let s_dot = max(dot(dir, sun_dir), 0.0);
    col += pal.sun_color.rgb * (pow(s_dot, 12.0) * 0.3 + pow(s_dot, 80.0) * 0.8);
    return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.water_depth < 0.025) {
        discard;
    }

    let pos = in.world_pos;
    let time = frame.camera_pos.w;
    let view_vec = frame.camera_pos.xyz - pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);
    let sun_dir = normalize(frame.sun_dir.xyz);
    let wave_amp = frame.style_params.z;
    let clarity = clamp(frame.style_params.w, 0.25, 2.5);

    // Combine macroscopic flowing surface normal with flow-advected capillary ripple normal
    let ripple_n = flow_normal(pos.xz, in.velocity, time, wave_amp);
    let macro_n = normalize(in.surf_normal);
    let n = normalize(vec3<f32>(
        macro_n.x + ripple_n.x * 0.72,
        macro_n.y,
        macro_n.z + ripple_n.z * 0.72
    ));

    // Screen UV & true water column thickness from scene_depth_tex
    let vp_size = max(frame.viewport.xy, vec2<f32>(1.0));
    let screen_uv = in.clip_pos.xy / vp_size;
    let max_coord = vec2<i32>(vp_size) - vec2<i32>(1, 1);
    let px_coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), max_coord);
    let scene_d_raw = textureLoad(scene_depth_tex, px_coord, 0);
    let lin_scene = linearize_depth(scene_d_raw, frame.viewport.z, frame.viewport.w);
    let lin_water = linearize_depth(in.clip_pos.z, frame.viewport.z, frame.viewport.w);
    let view_thickness = max(lin_scene - lin_water, 0.0);

    // Use minimum of view thickness and simulated vertical water depth for crisp shorelines & seamless ocean edge
    let eff_depth = select(min(view_thickness, in.water_depth * 2.2), in.water_depth * 2.2, in.is_outer > 0.5);

    // Screen-space refraction with silhouette safety check
    let refract_strength = 0.018 * clamp(eff_depth * 0.45, 0.0, 1.0) / (1.0 + dist * 0.008);
    let refract_uv = clamp(screen_uv + n.xz * refract_strength, vec2<f32>(0.002), vec2<f32>(0.998));
    let ref_coord = clamp(vec2<i32>(refract_uv * vp_size), vec2<i32>(0, 0), max_coord);
    let ref_depth_raw = textureLoad(scene_depth_tex, ref_coord, 0);
    let lin_ref = linearize_depth(ref_depth_raw, frame.viewport.z, frame.viewport.w);
    let safe_uv = select(screen_uv, refract_uv, lin_ref >= lin_water - 0.15);
    let bg_color = textureSampleLevel(scene_color_tex, linear_sampler, safe_uv, 0.0).rgb;

    // Beer-Lambert optical absorption (crystal clear turquoise shallows -> deep oceanic navy)
    let absorb_depth = eff_depth / clarity;
    let transmittance = exp(-absorb_depth * vec3<f32>(0.42, 0.15, 0.085));
    let shallow_tint = pal.water_shallow.rgb;
    let deep_tint = pal.water_deep.rgb;

    let shadow = sample_shadow(in.shadow_pos);
    let sun_lit = 0.42 + 0.58 * shadow;

    // Subsurface scattering in wave crests & shallow sun-lit water
    let sss_angle = pow(max(dot(view_dir, -sun_dir + n * 0.45), 0.0), 3.0);
    let sss = shallow_tint * (0.28 + 0.55 * sss_angle) * exp(-absorb_depth * 0.12) * sun_lit;

    let body_col = mix(deep_tint * (0.65 + 0.35 * shadow), shallow_tint * sun_lit, exp(-absorb_depth * 0.22)) + sss;
    var water_col = mix(body_col, bg_color * mix(vec3<f32>(1.0), shallow_tint * 1.4, 0.22), transmittance);

    // Schlick Fresnel sky reflection + GGX sun specular sparkle
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = clamp(0.03 + 0.97 * pow(1.0 - ndv, 4.6), 0.0, 0.94);
    let refl_dir = reflect(-view_dir, n);
    let refl_col = sky_reflection(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z), sun_dir);
    water_col = mix(water_col, refl_col, fresnel * 0.84);

    // Crisp sun specular highlight + secondary wide sheen
    let half_v = normalize(sun_dir + view_dir);
    let ndh = max(dot(n, half_v), 0.0);
    let spec_tight = pow(ndh, 320.0) * 3.4 * shadow;
    let spec_broad = pow(ndh, 32.0) * 0.22 * shadow;
    water_col += pal.sun_color.rgb * (spec_tight + spec_broad);

    // =========================================================================
    // Realistic Animated Foam: Shoreline Contact + Flowing Rapids / Waterfalls!
    // =========================================================================
    let speed = length(in.velocity);
    let slope_steep = clamp(1.0 - macro_n.y, 0.0, 1.0);
    let foam_noise = vnoise(pos.xz * 0.85 - in.velocity * time * 0.25 + vec2<f32>(time * 0.4, -time * 0.3))
        * 0.6 + vnoise(pos.xz * 2.1 + vec2<f32>(-time * 0.6, time * 0.5)) * 0.4;

    // 1. Shoreline lapping foam ribbon
    let shore_band = 1.0 - smoothstep(0.05, 1.35, min(view_thickness, in.water_depth));
    let lap_wave = sin(min(view_thickness, in.water_depth) * 7.0 - time * 2.8 + foam_noise * 3.2) * 0.5 + 0.5;
    let shore_foam = shore_band * smoothstep(0.32, 0.68, foam_noise * 0.72 + lap_wave * 0.45) * (1.0 - in.is_outer);

    // 2. Rapids, turbulent streams & waterfall whitewater foam (from live GPU velocity & slope!)
    let rapids_energy = smoothstep(0.55, 2.4, speed) * 0.82 + smoothstep(0.05, 0.28, slope_steep) * 0.95;
    let rapids_foam = clamp(rapids_energy * smoothstep(0.24, 0.68, foam_noise + rapids_energy * 0.25), 0.0, 0.95);

    let total_foam = clamp(shore_foam * 0.88 + rapids_foam, 0.0, 0.96);
    let foam_col = mix(pal.sky_horizon.rgb * 0.85, vec3<f32>(0.98, 0.99, 1.0) * pal.sun_color.rgb * 0.85, 0.45 + 0.55 * shadow);
    water_col = mix(water_col, foam_col, total_foam);

    // Smooth shoreline edge alpha feathering
    let edge_alpha = smoothstep(0.025, 0.22, in.water_depth) * smoothstep(0.0, 0.14, max(view_thickness, in.is_outer * 10.0));

    // Atmospheric fog matching sky & terrain seamlessly
    let fog_density = frame.style_params.y;
    let fog_dist = max(dist - 140.0, 0.0);
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * 1.1), 0.0, 0.92);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 6.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.25);
    water_col = mix(water_col, fog_col, fog_f);

    return vec4<f32>(water_col, clamp(edge_alpha, 0.0, 1.0));
}
