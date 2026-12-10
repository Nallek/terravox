// Ultra-High-Fidelity Dual-Scale Triplanar PBR Terrain Shader (v0.7.0):
// - Samples 7 Rayon-synthesized 512x512 seamless mipmapped PBR material layers (16x Anisotropic):
//     0: Meadow Turf  1: Fractured Cliff Granite  2: Snow Sastrugi  3: Wind-Rippled Sand & Pebbles
//     4: Forest Soil/Loam & Gravel  5: Plush Woodland Moss  6: Volcanic Basalt
// - Dual-scale rotated anti-tiling triplanar sampling (zero visible repetition at any zoom!)
// - Hardware-textured 8-step Grazing-Safe POM + 3-step Micro-Self-Shadowing (blazing-fast DX12 compile!)
// - GGX Microfacet PBR Specular + Wet Shoreline Gloss + 16-tap 4K PCF Soft Shadows + Liquid Caustics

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
    env_extra: vec4<f32>, // x = snow_line, y = detail (0..1), z = wind_dx, w = wind_dz
    clip_hole: vec4<f32>, // x = center_x_m, y = center_z_m, z = outer_half_m, w = ring0_half_m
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

@group(1) @binding(0) var mat_albedo_rough: texture_2d_array<f32>;
@group(1) @binding(1) var mat_normal_hao: texture_2d_array<f32>;
@group(1) @binding(2) var mat_sampler: sampler;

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
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) ao: f32,
    @location(3) wetness: f32,
    @location(4) mat_a: vec4<f32>,
    @location(5) mat_b: vec4<f32>,
    @location(6) shadow_pos: vec4<f32>,
}

@vertex
fn vs_main(in: VertexIn) -> VsOut {
    var out: VsOut;
    out.world_pos = in.position;
    out.normal = normalize(in.normal);
    out.ao = in.ao;
    out.wetness = in.wetness;
    out.mat_a = in.mat_a;
    out.mat_b = in.mat_b;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    let shadow_world = in.position + out.normal * 0.42;
    out.shadow_pos = frame.light_view_proj * vec4<f32>(shadow_world, 1.0);
    return out;
}

// ============================================================================
// Fast Macro Noise & Liquid Underwater Caustics
// ============================================================================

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

fn fbm2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.52;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        v += a * vnoise(q);
        q = mat2x2<f32>(0.8, 0.6, -0.6, 0.8) * q * 2.07;
        a *= 0.5;
    }
    return v;
}

fn caustic_wave(xz: vec2<f32>, t: f32) -> f32 {
    let w1 = vnoise(xz * 0.28 + vec2<f32>(t * 0.22, -t * 0.16)) * 2.1;
    let w2 = vnoise(xz * 0.28 + vec2<f32>(9.7 - t * 0.17, 5.3 + t * 0.21)) * 2.1;
    let q = xz + vec2<f32>(w1, w2);
    let r1 = 1.0 - abs(vnoise(q * 0.68 + vec2<f32>(t * 0.30, t * 0.20)) * 2.0 - 1.0);
    let r2 = 1.0 - abs(vnoise(q * 0.94 - vec2<f32>(t * 0.24, -t * 0.28)) * 2.0 - 1.0);
    let web = pow(r1, 4.2) * 0.72 + pow(r2, 4.2) * 0.62 + pow(r1 * r2, 3.0) * 1.1;
    return clamp(web, 0.0, 1.35);
}

fn caustics_rgb(xz: vec2<f32>, t: f32) -> vec3<f32> {
    let r = caustic_wave(xz + vec2<f32>(0.05, 0.02), t);
    let g = caustic_wave(xz, t);
    let b = caustic_wave(xz - vec2<f32>(0.05, 0.02), t);
    return vec3<f32>(r, g, b);
}

// ============================================================================
// Dual-Scale Anti-Tiling Triplanar PBR Sampler (Hardware Mipmaps + 16x Aniso!)
// ============================================================================

struct PbrSample {
    albedo: vec3<f32>,
    roughness: f32,
    normal_ws: vec3<f32>,
    height: f32,
    ao: f32,
}

fn triplanar_weights(n: vec3<f32>) -> vec3<f32> {
    let bw = pow(abs(n), vec3<f32>(5.0));
    return bw / max(bw.x + bw.y + bw.z, 1e-4);
}

// Fast single-lookup height probe for hardware-textured POM & micro-self-shadowing!
fn sample_layer_height_lod(uv: vec2<f32>, layer: i32) -> f32 {
    return textureSampleLevel(mat_normal_hao, mat_sampler, uv, layer, 0.0).b;
}

// Samples a single PBR material layer across triplanar planes with dual-scale anti-tiling breakup!
fn sample_triplanar_pbr(
    p: vec3<f32>,
    base_n: vec3<f32>,
    tw: vec3<f32>,
    layer: i32,
    tile_scale: f32,
    close_weight: f32,
    bump_scale: f32,
) -> PbrSample {
    // Macro tile + rotated high-detail close-up tile -> ZERO visible repetition!
    let rot_m = mat2x2<f32>(0.80, 0.60, -0.60, 0.80);
    let s_near = tile_scale;
    let s_far = tile_scale * 0.34;
    let detail_mix = 0.42 + 0.40 * close_weight;

    var alb = vec3<f32>(0.0);
    var rough = 0.0;
    var h_acc = 0.0;
    var ao_acc = 0.0;
    var n_ws = vec3<f32>(0.0);

    // X-facing cliff plane (YZ)
    if (tw.x > 0.02) {
        let uv1 = p.zy * s_near;
        let uv2 = (rot_m * p.zy) * s_far + vec2<f32>(0.37, 0.71);
        let ar1 = textureSample(mat_albedo_rough, mat_sampler, uv1, layer);
        let ar2 = textureSample(mat_albedo_rough, mat_sampler, uv2, layer);
        let nh1 = textureSample(mat_normal_hao, mat_sampler, uv1, layer);
        let nh2 = textureSample(mat_normal_hao, mat_sampler, uv2, layer);

        let ar = mix(ar2, ar1, detail_mix);
        let nh = mix(nh2, nh1, detail_mix);
        let tn = (nh.rg * 2.0 - vec2<f32>(1.0)) * bump_scale;
        let sx = select(-1.0, 1.0, base_n.x >= 0.0);
        // Whiteout normal blend onto X projection
        let nx_ws = normalize(vec3<f32>(base_n.x, base_n.y + tn.y, base_n.z + tn.x * sx));

        alb += ar.rgb * tw.x;
        rough += ar.a * tw.x;
        h_acc += nh.b * tw.x;
        ao_acc += nh.a * tw.x;
        n_ws += nx_ws * tw.x;
    }

    // Y-facing top/ground plane (XZ)
    if (tw.y > 0.02) {
        let uv1 = p.xz * s_near;
        let uv2 = (rot_m * p.xz) * s_far + vec2<f32>(0.53, 0.29);
        let ar1 = textureSample(mat_albedo_rough, mat_sampler, uv1, layer);
        let ar2 = textureSample(mat_albedo_rough, mat_sampler, uv2, layer);
        let nh1 = textureSample(mat_normal_hao, mat_sampler, uv1, layer);
        let nh2 = textureSample(mat_normal_hao, mat_sampler, uv2, layer);

        let ar = mix(ar2, ar1, detail_mix);
        let nh = mix(nh2, nh1, detail_mix);
        let tn = (nh.rg * 2.0 - vec2<f32>(1.0)) * bump_scale;
        let ny_ws = normalize(vec3<f32>(base_n.x + tn.x, base_n.y, base_n.z + tn.y));

        alb += ar.rgb * tw.y;
        rough += ar.a * tw.y;
        h_acc += nh.b * tw.y;
        ao_acc += nh.a * tw.y;
        n_ws += ny_ws * tw.y;
    }

    // Z-facing cliff plane (XY)
    if (tw.z > 0.02) {
        let uv1 = p.xy * s_near;
        let uv2 = (rot_m * p.xy) * s_far + vec2<f32>(0.19, 0.61);
        let ar1 = textureSample(mat_albedo_rough, mat_sampler, uv1, layer);
        let ar2 = textureSample(mat_albedo_rough, mat_sampler, uv2, layer);
        let nh1 = textureSample(mat_normal_hao, mat_sampler, uv1, layer);
        let nh2 = textureSample(mat_normal_hao, mat_sampler, uv2, layer);

        let ar = mix(ar2, ar1, detail_mix);
        let nh = mix(nh2, nh1, detail_mix);
        let tn = (nh.rg * 2.0 - vec2<f32>(1.0)) * bump_scale;
        let sz = select(-1.0, 1.0, base_n.z >= 0.0);
        let nz_ws = normalize(vec3<f32>(base_n.x + tn.x * sz, base_n.y + tn.y, base_n.z));

        alb += ar.rgb * tw.z;
        rough += ar.a * tw.z;
        h_acc += nh.b * tw.z;
        ao_acc += nh.a * tw.z;
        n_ws += nz_ws * tw.z;
    }

    var out: PbrSample;
    out.albedo = alb;
    out.roughness = rough;
    out.normal_ws = normalize(n_ws);
    out.height = h_acc;
    out.ao = ao_acc;
    return out;
}

// 16-tap rotated Vogel-disk PCF soft shadows over 4096px shadow map
fn sample_shadow_pcf(shadow_pos: vec4<f32>, world_xz: vec2<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    let texel = 1.0 / 4096.0;
    let depth = proj.z - 0.00075;
    let rot = hash21(world_xz * 13.7) * 6.28318;
    let golden = 2.3999632;

    var sum = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 16.0) * 2.2;
        let theta = f32(i) * golden + rot;
        let off = vec2<f32>(cos(theta), sin(theta)) * r * texel;
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + off, depth);
    }
    return sum / 16.0;
}

// GGX Microfacet specular BRDF for realistic sunlit stone, damp soil, wet sand & snow sparkle!
fn ggx_specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32, f0: f32) -> f32 {
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let ndl = max(dot(n, l), 0.0);
    let a = max(roughness * roughness, 0.025);
    let a2 = a * a;
    let d_denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (3.14159265 * d_denom * d_denom);
    let k = (roughness + 1.0);
    let k2 = (k * k) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k2) + k2);
    let g_l = ndl / (ndl * (1.0 - k2) + k2);
    let f = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    return (d * g_v * g_l * f) / max(4.0 * ndv * ndl, 0.001) * ndl;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let base_pos = in.world_pos;
    // Negative AO encodes streamed Ring-0 (1m) / Ring-1 (4m) clipmap vertices;
    // positive AO encodes coarse Macro chunks which discard seamlessly inside clip_hole!
    let is_streamed = in.ao < 0.0;
    let geom_ao = clamp(abs(in.ao), 0.18, 1.0);
    if (!is_streamed && frame.clip_hole.z > 0.5) {
        let ch_dx = abs(base_pos.x - frame.clip_hole.x);
        let ch_dz = abs(base_pos.z - frame.clip_hole.y);
        if (max(ch_dx, ch_dz) < frame.clip_hole.z - 4.0) {
            discard;
        }
    }
    let base_n = normalize(in.normal);
    let tw = triplanar_weights(base_n);
    let view_vec = frame.camera_pos.xyz - base_pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);
    let sun_dir = normalize(frame.sun_dir.xyz);
    let time = frame.camera_pos.w;
    let sea_level = frame.sun_dir.w;
    let snow_line = frame.env_extra.x;
    let detail = clamp(frame.env_extra.y, 0.0, 1.0);
    let wind_dir = normalize(frame.env_extra.zw + vec2<f32>(1e-4, 0.0));
    let stylize = frame.style_params.x;
    let wet = clamp(in.wetness, 0.0, 1.0);
    let flow_wear = clamp(in.mat_b.w, 0.0, 1.0);

    // =========================================================================
    // 1. Continuous Sub-Pixel Ecological Biome Weights (scales cleanly across 0.26km .. 4.1km worlds!)
    // =========================================================================
    let v_scale = max(frame.world_info.w, 1.0);
    let macro_var = fbm2(base_pos.xz * (0.022 / sqrt(v_scale)));
    let meso_var = fbm2(base_pos.xz * (0.078 / sqrt(v_scale)) + vec2<f32>(11.4, -7.2));
    let bio_jitter = ((macro_var - 0.5) * 9.0 + (meso_var - 0.5) * 4.2) * v_scale;
    let slope_up = clamp(base_n.y, 0.0, 1.0);

    let w_sand_auto = (1.0 - smoothstep(sea_level + 1.2 * v_scale, sea_level + 5.2 * v_scale, base_pos.y + bio_jitter * 0.32))
        * smoothstep(0.50, 0.78, slope_up);
    let snow_alt = smoothstep(snow_line - 6.0 * v_scale, snow_line + 7.5 * v_scale, base_pos.y + bio_jitter);
    let snow_slope = smoothstep(0.56 + detail * 0.04, 0.82, slope_up + (meso_var - 0.5) * 0.16);
    let w_snow_auto = snow_alt * snow_slope;
    let damp_zone = (1.0 - smoothstep(sea_level + 2.0 * v_scale, sea_level + 28.0 * v_scale, base_pos.y)) * smoothstep(0.42, 0.72, slope_up);
    let fertile_valley = flow_wear * smoothstep(0.58, 0.82, slope_up) * (1.0 - w_snow_auto);
    let w_moss_auto = clamp((wet * 0.52 + fertile_valley * 0.65) * damp_zone + smoothstep(0.50, 0.76, meso_var) * 0.28 * damp_zone, 0.0, 0.85);
    let rock_slope = 1.0 - smoothstep(0.54 - detail * 0.04, 0.81, slope_up + (meso_var - 0.5) * 0.14);
    let high_crag = smoothstep(snow_line - 18.0 * v_scale, snow_line + 2.0 * v_scale, base_pos.y + bio_jitter * 0.65) * (1.0 - smoothstep(0.72, 0.92, slope_up));
    let w_rock_auto = clamp(max(rock_slope, high_crag * 0.92), 0.0, 1.0);
    let w_dirt_auto = smoothstep(0.48, 0.68, slope_up) * (1.0 - smoothstep(0.70, 0.86, slope_up)) * (0.48 + 0.26 * detail)
        + flow_wear * smoothstep(0.44, 0.72, slope_up) * (1.0 - smoothstep(0.78, 0.92, slope_up)) * 0.44 * (1.0 - w_sand_auto);
    let w_grass_auto = max(0.0, (1.0 - w_rock_auto) * (1.0 - w_sand_auto) * (1.0 - w_snow_auto) * (1.0 - w_moss_auto * 0.48))
        + fertile_valley * 0.35 * (1.0 - w_sand_auto);

    let ov_sum = in.mat_a.x + in.mat_a.y + in.mat_a.z + in.mat_a.w + in.mat_b.x + in.mat_b.y + in.mat_b.z;
    let ov_blend = clamp(ov_sum, 0.0, 1.0);
    let ov_inv = 1.0 / max(ov_sum, 1e-4);

    var w_grass = mix(w_grass_auto, in.mat_a.x * ov_inv, ov_blend);
    var w_rock = mix(w_rock_auto, in.mat_a.y * ov_inv, ov_blend);
    var w_snow = mix(w_snow_auto, in.mat_a.z * ov_inv, ov_blend);
    var w_sand = mix(w_sand_auto, in.mat_a.w * ov_inv, ov_blend);
    var w_dirt = mix(w_dirt_auto, in.mat_b.x * ov_inv, ov_blend);
    var w_moss = mix(w_moss_auto, in.mat_b.y * ov_inv, ov_blend);
    var w_basalt = mix(0.0, in.mat_b.z * ov_inv, ov_blend);

    let total_w = max(w_grass + w_rock + w_snow + w_sand + w_dirt + w_moss + w_basalt, 1e-4);
    w_grass /= total_w;
    w_rock /= total_w;
    w_snow /= total_w;
    w_sand /= total_w;
    w_dirt /= total_w;
    w_moss /= total_w;
    w_basalt /= total_w;

    // Identify dominant material layer for super-fast hardware-textured POM & micro-self-shadowing!
    var dom_layer: i32 = 0;
    var dom_w = w_grass;
    var dom_scale = 0.14;
    if (w_rock > dom_w)   { dom_w = w_rock;   dom_layer = 1; dom_scale = 0.11; }
    if (w_snow > dom_w)   { dom_w = w_snow;   dom_layer = 2; dom_scale = 0.10; }
    if (w_sand > dom_w)   { dom_w = w_sand;   dom_layer = 3; dom_scale = 0.15; }
    if (w_dirt > dom_w)   { dom_w = w_dirt;   dom_layer = 4; dom_scale = 0.16; }
    if (w_moss > dom_w)   { dom_w = w_moss;   dom_layer = 5; dom_scale = 0.16; }
    if (w_basalt > dom_w) { dom_w = w_basalt; dom_layer = 6; dom_scale = 0.12; }

    // =========================================================================
    // 2. Hardware-Textured Grazing-Safe 8-Step POM + 3-Step Micro-Self-Shadowing!
    // =========================================================================
    let close_w = 1.0 - smoothstep(26.0, 140.0, dist);
    let ndv_geom = max(dot(base_n, view_dir), 0.0);
    let grazing_safe = smoothstep(0.18, 0.70, ndv_geom);
    let mat_pom = w_rock * 0.22 + w_basalt * 0.22 + w_dirt * 0.14 + w_sand * 0.11 + w_moss * 0.10 + w_snow * 0.09 + w_grass * 0.05;
    let pom_depth = mat_pom * (0.25 + 0.75 * detail) * close_w * grazing_safe;

    var pos = base_pos;
    var micro_shadow = 1.0;

    if (pom_depth > 0.008) {
        let an = abs(base_n);
        let use_y = an.y >= an.x && an.y >= an.z;
        let use_x = !use_y && an.x >= an.z;

        let ray_dir = -view_dir;
        let ray_tan = ray_dir - base_n * dot(ray_dir, base_n);
        var max_off = (ray_tan / max(ndv_geom, 0.42)) * pom_depth;
        let olen = length(max_off);
        if (olen > 0.34) {
            max_off = max_off * (0.34 / olen);
        }

        let dt = 1.0 / 8.0;
        var cur_t = 0.0;
        var prev_t = 0.0;
        var cur_layer = 1.0;
        let uv0 = select(select(base_pos.xy, base_pos.zy, use_x), base_pos.xz, use_y) * dom_scale;
        var cur_h = sample_layer_height_lod(uv0, dom_layer);
        var prev_diff = cur_layer - cur_h;

        for (var i = 0; i < 8; i = i + 1) {
            if (cur_h >= cur_layer) {
                break;
            }
            prev_t = cur_t;
            prev_diff = cur_layer - cur_h;
            cur_t += dt;
            cur_layer -= dt;
            let sp = base_pos + max_off * cur_t;
            let uv_s = select(select(sp.xy, sp.zy, use_x), sp.xz, use_y) * dom_scale;
            cur_h = sample_layer_height_lod(uv_s, dom_layer);
        }

        let cur_diff = cur_layer - cur_h;
        var best_t = cur_t;
        if (prev_diff > 0.0 && cur_diff <= 0.0) {
            best_t = mix(prev_t, cur_t, clamp(prev_diff / max(prev_diff - cur_diff, 1e-4), 0.0, 1.0));
        }
        pos = base_pos + max_off * best_t;

        // Crisp 3-step Micro-Self-Shadowing across real rock fractures, pebbles & soil clods!
        let ndl_geom = dot(base_n, sun_dir);
        if (ndl_geom > 0.06) {
            let uv_hit = select(select(pos.xy, pos.zy, use_x), pos.xz, use_y) * dom_scale;
            let hit_h = sample_layer_height_lod(uv_hit, dom_layer);
            let l_tan = sun_dir - base_n * ndl_geom;
            let l_step = (l_tan / max(ndl_geom, 0.35)) * pom_depth * 0.48;
            var occ = 0.0;
            for (var s = 1; s <= 3; s = s + 1) {
                let frac = f32(s) * 0.33;
                let pp = pos + l_step * f32(s);
                let uv_p = select(select(pp.xy, pp.zy, use_x), pp.xz, use_y) * dom_scale;
                let ph = sample_layer_height_lod(uv_p, dom_layer);
                let ray_h = hit_h + frac * 0.85;
                if (ph > ray_h) {
                    occ = max(occ, (ph - ray_h) * (1.25 - frac * 0.35));
                }
            }
            micro_shadow = clamp(1.0 - occ * (1.15 * close_w), 0.44, 1.0);
        }
    }

    // =========================================================================
    // 3. Multi-Material Height-Blended Triplanar PBR Evaluation!
    // =========================================================================
    let bump_master = (0.32 + 0.88 * detail) * (1.0 - smoothstep(0.25, 0.95, wet) * 0.35);

    // Gentle animated wind sway on meadow grass turf underneath 3D grass blades!
    let gust_n = vnoise(pos.xz * 0.075 + wind_dir * (-time * 0.14));
    let grass_gust = sin(dot(pos.xz, wind_dir) * 0.18 - time * 1.25 + gust_n * 3.4) * 0.5 + 0.5;
    let grass_pos = pos - vec3<f32>(wind_dir.x, 0.0, wind_dir.y) * (grass_gust * 0.10);

    var final_albedo = vec3<f32>(0.0);
    var final_rough = 0.0;
    var final_n = vec3<f32>(0.0);
    var final_ao = 0.0;
    var final_h = 0.0;

    if (w_grass > 0.01) {
        let s = sample_triplanar_pbr(grass_pos, base_n, tw, 0, 0.14, close_w, bump_master * 0.72);
        let meadow_tint = mix(pal.grass.rgb * vec3<f32>(0.88, 1.02, 0.84), pal.grass.rgb * vec3<f32>(1.28, 1.18, 0.74), smoothstep(0.24, 0.78, macro_var * 0.6 + meso_var * 0.4));
        let col = s.albedo * meadow_tint * 1.18;
        final_albedo += col * w_grass;
        final_rough += s.roughness * w_grass;
        final_n += s.normal_ws * w_grass;
        final_ao += s.ao * w_grass;
        final_h += s.height * w_grass;
    }
    if (w_rock > 0.01) {
        let s = sample_triplanar_pbr(pos, base_n, tw, 1, 0.11, close_w, bump_master * 1.18);
        let strata_tone = mix(pal.rock.rgb * vec3<f32>(0.84, 0.88, 0.96), pal.rock.rgb * vec3<f32>(1.22, 1.12, 0.96), smoothstep(0.25, 0.75, meso_var));
        var col = s.albedo * strata_tone * 1.26;
        // Subtle moss tucking onto upward-facing rock shelves!
        let ledge_moss = smoothstep(0.55, 0.84, s.normal_ws.y) * smoothstep(0.46, 0.78, meso_var) * (1.0 - smoothstep(snow_line - 12.0, snow_line, pos.y));
        col = mix(col, pal.moss.rgb * 0.88, ledge_moss * 0.42 * detail);
        final_albedo += col * w_rock;
        final_rough += s.roughness * w_rock;
        final_n += s.normal_ws * w_rock;
        final_ao += s.ao * w_rock;
        final_h += s.height * w_rock;
    }
    if (w_snow > 0.01) {
        let s = sample_triplanar_pbr(pos, base_n, tw, 2, 0.10, close_w, bump_master * 0.72);
        let col = s.albedo * pal.snow.rgb * 1.06;
        final_albedo += col * w_snow;
        final_rough += s.roughness * w_snow;
        final_n += s.normal_ws * w_snow;
        final_ao += s.ao * w_snow;
        final_h += s.height * w_snow;
    }
    if (w_sand > 0.01) {
        let s = sample_triplanar_pbr(pos, base_n, tw, 3, 0.15, close_w, bump_master * 0.95);
        let sand_tone = mix(pal.sand.rgb * vec3<f32>(0.94, 0.92, 0.88), pal.sand.rgb * vec3<f32>(1.08, 1.02, 0.92), smoothstep(0.22, 0.78, meso_var));
        let col = s.albedo * sand_tone * 1.12;
        final_albedo += col * w_sand;
        final_rough += s.roughness * w_sand;
        final_n += s.normal_ws * w_sand;
        final_ao += s.ao * w_sand;
        final_h += s.height * w_sand;
    }
    if (w_dirt > 0.01) {
        let s = sample_triplanar_pbr(pos, base_n, tw, 4, 0.16, close_w, bump_master * 1.05);
        let col = s.albedo * pal.dirt.rgb * 1.38;
        final_albedo += col * w_dirt;
        final_rough += s.roughness * w_dirt;
        final_n += s.normal_ws * w_dirt;
        final_ao += s.ao * w_dirt;
        final_h += s.height * w_dirt;
    }
    if (w_moss > 0.01) {
        let s = sample_triplanar_pbr(pos, base_n, tw, 5, 0.16, close_w, bump_master * 0.82);
        let col = s.albedo * pal.moss.rgb * 1.28;
        final_albedo += col * w_moss;
        final_rough += s.roughness * w_moss;
        final_n += s.normal_ws * w_moss;
        final_ao += s.ao * w_moss;
        final_h += s.height * w_moss;
    }
    if (w_basalt > 0.01) {
        let s = sample_triplanar_pbr(pos, base_n, tw, 6, 0.12, close_w, bump_master * 1.15);
        let col = s.albedo * pal.basalt.rgb * 1.45;
        final_albedo += col * w_basalt;
        final_rough += s.roughness * w_basalt;
        final_n += s.normal_ws * w_basalt;
        final_ao += s.ao * w_basalt;
        final_h += s.height * w_basalt;
    }

    // Wind gust sheen tilt on meadows
    let grass_group = clamp(w_grass + w_moss, 0.0, 1.0);
    let wind_tilt = vec3<f32>(wind_dir.x, 0.0, wind_dir.y) * ((grass_gust - 0.45) * 0.12 * grass_group);
    let n = normalize(final_n + wind_tilt);
    var albedo = final_albedo + pal.grass.rgb * (smoothstep(0.55, 0.98, grass_gust) * 0.06 * grass_group);

    // Ecological erosion valley coloration (fertile dark loam & moss on gentle riverbanks, rock in steep gorges)
    let steep_gorge = 1.0 - smoothstep(0.54, 0.78, slope_up);
    let valley_wear = mix(mix(pal.moss.rgb * 0.85, pal.dirt.rgb * 0.88, meso_var), pal.rock.rgb * 0.60, steep_gorge);
    albedo = mix(albedo, valley_wear, flow_wear * (0.20 + 0.24 * steep_gorge));

    // Physically darkened & glossy wet shorelines, river cobbles & damp soil!
    let wet_soaked = smoothstep(0.05, 0.95, wet);
    albedo *= mix(1.0, 0.48, wet_soaked * 0.84);
    let roughness = clamp(mix(final_rough, 0.11, wet_soaked * 0.88), 0.08, 0.98);

    // =========================================================================
    // 4. Physically-Based Stylized Lighting + GGX Specular + 4K Soft Shadows!
    // =========================================================================
    let ndl_raw = dot(n, sun_dir);
    let macro_shadow = sample_shadow_pcf(in.shadow_pos, base_pos.xz);
    let shadow = macro_shadow * micro_shadow;

    let pbr_diff = max(ndl_raw, 0.0);
    let styl_diff = smoothstep(-0.04, 0.52, ndl_raw) * 0.62 + smoothstep(0.36, 0.90, ndl_raw) * 0.38;
    let diff = mix(pbr_diff, styl_diff, stylize * 0.38) * shadow;

    let hemi = n.y * 0.5 + 0.5;
    let sky_amb = mix(pal.shadow_tint.rgb * 0.44, pal.sky_horizon.rgb * 0.38, hemi);
    let warm_bounce = max(dot(n, normalize(vec3<f32>(-sun_dir.x, -0.35, -sun_dir.z))), 0.0)
        * pal.sun_color.rgb * 0.075 * mix(pal.sand.rgb, pal.grass.rgb, 0.5);
    let micro_ao = mix(1.0, final_ao, 0.45 + 0.55 * detail);
    let total_ao = pow(geom_ao, 1.15) * micro_ao;

    var lit = albedo * (pal.sun_color.rgb * diff * 0.98 + (sky_amb + warm_bounce) * total_ao);

    // GGX Microfacet Specular (crisp wet shore reflections, sunlit quartz grains, crystalline rock & snow sparkle!)
    let f0 = mix(0.035, 0.065, wet_soaked);
    let spec_ggx = ggx_specular(n, view_dir, sun_dir, roughness, f0) * shadow;
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - ndv, 4.2);
    let wet_refl = fresnel * wet_soaked * 0.58 * pal.sky_horizon.rgb * total_ao;
    let ridge_rim = fresnel * smoothstep(0.05, 0.78, ndl_raw + 0.42) * (0.10 + 0.14 * stylize) * total_ao;

    // Fine sparkling quartz glints on sunlit beach sand & snow crystals
    let micro_glint = smoothstep(0.78, 0.96, hash21(floor(pos.xz * 26.0))) * close_w;
    let glint_spec = pow(max(dot(n, normalize(sun_dir + view_dir)), 0.0), 64.0)
        * (w_sand * 0.42 + w_snow * 0.75) * micro_glint * (1.0 - wet_soaked * 0.5) * shadow;

    lit += pal.sun_color.rgb * (spec_ggx * 0.85 + glint_spec) + wet_refl + pal.sky_horizon.rgb * ridge_rim;

    // Liquid organic chromatic underwater caustics on submerged sand & stones
    if (base_pos.y < sea_level) {
        let sub_depth = sea_level - base_pos.y;
        let c_fade = exp(-sub_depth * 0.14) * smoothstep(0.0, 0.28, sub_depth);
        let c_rgb = caustics_rgb(pos.xz, time);
        lit += pal.sun_color.rgb * pal.water_shallow.rgb * c_rgb * c_fade * (0.50 + 0.50 * macro_shadow) * max(n.y, 0.15);
    }

    // Layered Regional Atmospheric Aerial Perspective (crystal-clear up to 16km+ continents!)
    let fog_density = frame.style_params.y / v_scale;
    let fog_dist = max(dist - 190.0 * v_scale, 0.0);
    let height_fog = exp(-max(base_pos.y - sea_level, 0.0) * (0.022 / v_scale));
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * (0.58 + 0.62 * height_fog)), 0.0, 0.78);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 5.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.28);
    lit = mix(lit, fog_col, fog_f);

    // =========================================================================
    // 5. Crisp World-Space Studio Overlays
    // =========================================================================
    if (frame.region_extra.w > 0.5) {
        let g16 = abs(fract(base_pos.xz / 16.0 + 0.5) - 0.5);
        let line = 1.0 - smoothstep(0.0, 0.018, min(g16.x, g16.y));
        lit = mix(lit, vec3<f32>(0.95, 0.98, 1.0), line * 0.20);
    }

    if (frame.region_extra.x > 0.5) {
        let rx = max(frame.region_rect.z, 2.0);
        let rz = max(frame.region_rect.w, 2.0);
        let nx = (base_pos.x - frame.region_rect.x) / rx;
        let nz = (base_pos.z - frame.region_rect.y) / rz;
        var d: f32;
        if (frame.region_extra.z > 0.5) {
            d = max(abs(nx), abs(nz));
        } else {
            d = sqrt(nx * nx + nz * nz);
        }
        let feather = clamp(frame.region_extra.y, 0.05, 0.85);
        let inner = clamp(1.0 - feather, 0.0, 0.95);

        if (d < 1.0) {
            let fill_m = select(0.09, 0.14, d < inner);
            lit = mix(lit, vec3<f32>(0.18, 0.88, 1.0), fill_m);
        }
        let outer_ring = 1.0 - smoothstep(0.0, 0.028, abs(d - 1.0));
        let angle = atan2(nz, nx);
        let dash = step(0.0, sin(angle * 22.0 + time * 2.2));
        let inner_ring = (1.0 - smoothstep(0.0, 0.020, abs(d - inner))) * dash;

        lit = mix(lit, vec3<f32>(0.22, 0.96, 1.0) * 1.4, outer_ring * 0.92);
        lit = mix(lit, vec3<f32>(1.0, 0.82, 0.30) * 1.2, inner_ring * 0.72);
    }

    if (frame.cursor_ring.w > 0.1) {
        let d_cur = length(base_pos - frame.cursor_ring.xyz);
        let r_cur = frame.cursor_ring.w;
        let ring = 1.0 - smoothstep(0.0, max(0.35, r_cur * 0.045), abs(d_cur - r_cur));
        let dot_c = 1.0 - smoothstep(0.0, 0.65, d_cur);
        lit = mix(lit, vec3<f32>(1.0, 0.78, 0.25) * 1.4, ring * 0.85);
        lit = mix(lit, vec3<f32>(1.0, 0.98, 0.90) * 1.5, dot_c * 0.9);
    }

    for (var s = 0; s < 8; s = s + 1) {
        let sp = frame.spring_markers[s];
        if (sp.w > 0.5) {
            let d_sp = length(base_pos.xz - sp.xz);
            let pulse = (3.2 + sin(time * 4.0 + f32(s)) * 0.6) * v_scale;
            let ring_sp = 1.0 - smoothstep(0.0, 0.45 * v_scale, abs(d_sp - pulse));
            let core_sp = 1.0 - smoothstep(0.0, 1.25 * v_scale, d_sp);
            lit = mix(lit, vec3<f32>(0.20, 0.94, 1.0) * 1.5, clamp(ring_sp * 0.8 + core_sp * 0.9, 0.0, 1.0));
        }
    }

    return vec4<f32>(lit, 1.0);
}
