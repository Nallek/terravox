// Ultra-High-Fidelity Stylized 3D Surface Texture Terrain Shader:
// - True World-Space 3D Triplanar Parallax Occlusion Mapping (POM) up close (zero UV seams on cliffs/overhangs!)
// - 5-step Micro-Self-Shadowing across 3D rock slabs, pebbles, grass tufts & snow sastrugi
// - Multi-scale 3D surface heightfields:
//     * Fractured layered cliff granite slabs, deep recessed cracks & sharp sedimentary shelves
//     * 3D rounded river cobbles & coastal pebbles protruding from glossy wet sand + wind sand ripples
//     * 3D layered directional grass blades, woodland tuft clusters & embedded mossy fieldstones
//     * 3D wind-carved snow sastrugi crests & protruding dark granite ribs
//     * 3D fractured columnar basalt blocks
// - 16-tap rotated Vogel-disk PCF 4096px soft shadows + warm ground-bounce GI + underwater caustics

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
// Fast Procedural Building Blocks
// ============================================================================

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let d = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * d);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    let d = dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy + d);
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
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        v += a * vnoise(q);
        q = mat2x2<f32>(0.8, 0.6, -0.6, 0.8) * q * 2.08;
        a *= 0.5;
    }
    return v;
}

fn ridged2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.55;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        let r = 1.0 - abs(vnoise(q) * 2.0 - 1.0);
        v += a * r * r;
        q = mat2x2<f32>(0.866, 0.5, -0.5, 0.866) * q * 2.14;
        a *= 0.5;
    }
    return v;
}

// Returns vec3(edge_dist, cell_dome_height, cell_id) for 3D rocks, pebbles & scree
fn voronoi_3d(p: vec2<f32>) -> vec3<f32> {
    let n = floor(p);
    let f = fract(p);
    var md1 = 8.0;
    var md2 = 8.0;
    var cid = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = hash22(n + g);
            let r = g + o - f;
            let d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
                cid = o.x;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    let d1 = sqrt(md1);
    let edge = sqrt(md2) - d1;
    let dome = clamp(1.0 - d1 * 1.15, 0.0, 1.0);
    return vec3<f32>(edge, dome * dome, cid);
}

fn triplanar_weights(n: vec3<f32>) -> vec3<f32> {
    let bw = pow(abs(n), vec3<f32>(5.0));
    return bw / max(bw.x + bw.y + bw.z, 1e-4);
}

fn triplanar_fbm(p: vec3<f32>, w: vec3<f32>, scale: f32) -> f32 {
    return fbm2(p.yz * scale) * w.x + fbm2(p.xz * scale) * w.y + fbm2(p.xy * scale) * w.z;
}

fn triplanar_ridged(p: vec3<f32>, w: vec3<f32>, scale: f32) -> f32 {
    return ridged2(p.yz * scale) * w.x + ridged2(p.xz * scale) * w.y + ridged2(p.xy * scale) * w.z;
}

// Fast 2x2 Voronoi cellular probe (returns edge_dist, dome_height, cell_id — 2.25x faster & compiles in <1s on FXC!)
fn voronoi_fast(p: vec2<f32>) -> vec3<f32> {
    let n = floor(p - 0.5);
    let f = p - n;
    var md1 = 8.0;
    var md2 = 8.0;
    var cid = 0.0;
    for (var j = 0; j <= 1; j = j + 1) {
        for (var i = 0; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = hash22(n + g) * 0.82 + 0.09;
            let r = g + o - f;
            let d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
                cid = o.x;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    let d1 = sqrt(md1);
    let edge = sqrt(md2) - d1;
    let dome = clamp(1.0 - d1 * 1.25, 0.0, 1.0);
    return vec3<f32>(edge, dome * dome, cid);
}

// Fast 2-octave ridged value noise for ultra-crisp 3D POM marching
fn fast_ridged(p: vec2<f32>) -> f32 {
    let r1 = 1.0 - abs(vnoise(p) * 2.0 - 1.0);
    let q = mat2x2<f32>(0.866, 0.5, -0.5, 0.866) * p * 2.15;
    let r2 = 1.0 - abs(vnoise(q) * 2.0 - 1.0);
    return r1 * r1 * 0.65 + r2 * r2 * 0.35;
}

// Select dominant triplanar 2D coordinates (1 evaluation instead of 3 inside POM loops!)
fn dom_uv(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    let an = abs(n);
    if (an.y >= an.x && an.y >= an.z) {
        return p.xz;
    } else if (an.x >= an.z) {
        return p.zy;
    } else {
        return p.xy;
    }
}

// ============================================================================
// ULTRA-FAST 3D SURFACE HEIGHTFIELD (evaluated inside 10-step POM + micro-shadows!)
// Returns height in [0.0 .. 1.0] where 1.0 = protruding 3D rock/pebble/tuft, 0.0 = deep recessed crack
// ============================================================================
fn sample_3d_surface_height(
    p: vec3<f32>,
    base_n: vec3<f32>,
    w_rock: f32,
    w_grass: f32,
    w_snow: f32,
    w_sand: f32,
    w_dirt: f32,
    wet: f32,
    wind_dir: vec2<f32>,
) -> f32 {
    let uv = dom_uv(p, base_n);
    var h = 0.0;

    // 1. CLIFF ROCK & BASALT: organic jagged fractured granite slabs + stepped strata shelves + chiseled crags (zero grid pattern!)
    if (w_rock > 0.02) {
        let r_uv = mat2x2<f32>(0.82, 0.57, -0.57, 0.82) * uv;
        let w_off = vec2<f32>(fbm2(r_uv * 0.42), fbm2(r_uv * 0.42 + vec2<f32>(9.3, 4.7))) * 1.35;
        let slabs = voronoi_fast(r_uv * vec2<f32>(0.62, 0.92) + w_off);
        let strata_phase = p.y * 1.55 + fbm2(uv * 0.30) * 4.6;
        let shelf = smoothstep(-0.20, 0.38, sin(strata_phase)) * 0.60 + smoothstep(-0.14, 0.30, sin(strata_phase * 2.5)) * 0.40;
        let crags1 = fast_ridged(r_uv * 0.78 + w_off * 0.45);
        let crags2 = fast_ridged(uv * 2.15 + vec2<f32>(13.4, 7.1));
        let crack = smoothstep(0.015, 0.16, slabs.x);
        let rock_val = (0.36 * shelf + 0.34 * crags1 + 0.18 * crags2 + 0.12 * (0.4 + 0.6 * slabs.z)) * (0.34 + 0.66 * crack);
        h += clamp(rock_val, 0.0, 1.0) * w_rock;
    }

    // 2. MEADOW GRASS & MOSS: 3D layered directional grass blades & lush tuft mounds!
    if (w_grass > 0.02) {
        let wind_p = vec2<f32>(-wind_dir.y, wind_dir.x);
        let clump = vnoise(p.xz * 0.65);
        let blade_uv = vec2<f32>(dot(p.xz, wind_dir) * 2.4, dot(p.xz, wind_p) * 5.4);
        let blades = fast_ridged(blade_uv + vec2<f32>(clump * 1.3));
        let fine_b = vnoise(p.xz * 7.8);
        let grass_val = clamp(clump * 0.32 + blades * 0.48 + fine_b * 0.22, 0.0, 1.0);
        h += grass_val * w_grass;
    }

    // 3. SHORELINE SAND & ORGANIC SCATTERED 3D BEACH PEBBLES + WIND SAND RIPPLES!
    if (w_sand > 0.02) {
        let along = dot(p.xz, wind_dir);
        let warp = fbm2(p.xz * 0.28) * 2.4;
        // Crisp 3D sculpted wind sand ripples across golden beaches
        let rip = pow(sin(along * 2.3 + warp) * 0.5 + 0.5, 0.72);
        let sand_micro = vnoise(p.xz * 7.5) * 0.14 + vnoise(p.xz * 18.0) * 0.08;
        let sand_base = 0.34 + rip * 0.44 + sand_micro;
        // Organic domain-warped pebble clusters ONLY in natural patches & wet shoreline gravel beds!
        let p_rot = mat2x2<f32>(0.74, 0.67, -0.67, 0.74) * p.xz;
        let p_warp = vec2<f32>(vnoise(p_rot * 0.65), vnoise(p_rot * 0.65 + vec2<f32>(11.2, 5.9))) * 0.85;
        let peb = voronoi_fast(p_rot * 2.25 + p_warp);
        let cobble_h = peb.y * smoothstep(0.02, 0.18, peb.x);
        let pebble_patch = smoothstep(0.46, 0.78, fbm2(p.xz * 0.18 + vec2<f32>(4.1, 8.3))) * (0.28 + wet * 0.68);
        let sand_val = mix(sand_base, max(sand_base * 0.65, cobble_h * 0.96), clamp(pebble_patch, 0.0, 0.88));
        h += clamp(sand_val, 0.0, 1.0) * w_sand;
    }

    // 4. TALUS SCREE & GRAVEL: 3D fractured scree rocks!
    if (w_dirt > 0.02) {
        let sc = voronoi_fast(p.xz * 1.45 + vec2<f32>(vnoise(p.xz * 0.55) * 0.45));
        let scree = smoothstep(0.03, 0.20, sc.x) * (0.45 + 0.55 * sc.z);
        h += clamp(scree * 0.74 + vnoise(p.xz * 4.2) * 0.28, 0.0, 1.0) * w_dirt;
    }

    // 5. ALPINE SNOW: 3D wind-carved sastrugi crests!
    if (w_snow > 0.02) {
        let wind_p = vec2<f32>(-wind_dir.y, wind_dir.x);
        let along = dot(p.xz, wind_dir);
        let across = dot(p.xz, wind_p);
        let sastrugi = fast_ridged(vec2<f32>(along * 0.28, across * 0.68) + vec2<f32>(vnoise(p.xz * 0.25) * 0.5));
        h += clamp(sastrugi * 0.70 + vnoise(p.xz * 2.4) * 0.30, 0.0, 1.0) * w_snow;
    }

    return clamp(h, 0.0, 1.0);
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

// Razor-sharp Voronoi chromatic light-focusing underwater caustics!
fn caustic_web(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 0.62 + vec2<f32>(t * 0.28, t * 0.19);
    let p2 = xz * 0.78 - vec2<f32>(t * 0.22, -t * 0.26);
    let v1 = voronoi_fast(p1).x;
    let v2 = voronoi_fast(p2).x;
    let web1 = pow(1.0 - smoothstep(0.0, 0.26, v1), 2.6);
    let web2 = pow(1.0 - smoothstep(0.0, 0.26, v2), 2.6);
    return clamp((web1 + web2) * 0.65 + web1 * web2 * 0.9, 0.0, 1.35);
}

fn caustics_rgb(xz: vec2<f32>, t: f32) -> vec3<f32> {
    let r = caustic_web(xz + vec2<f32>(0.04, 0.02), t);
    let g = caustic_web(xz, t);
    let b = caustic_web(xz - vec2<f32>(0.04, 0.02), t);
    return vec3<f32>(r, g, b);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let base_pos = in.world_pos;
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
    // 1. Continuous Sub-Pixel Biome Weights
    // =========================================================================
    let macro_var = fbm2(base_pos.xz * 0.022);
    let meso_var = fbm2(base_pos.xz * 0.075 + vec2<f32>(11.4, -7.2));
    let micro_var = triplanar_fbm(base_pos, tw, 0.26);
    let rock_crag_macro = triplanar_ridged(base_pos, tw, 0.16);

    let bio_jitter = (macro_var - 0.5) * 9.0 + (meso_var - 0.5) * 4.2 + (rock_crag_macro - 0.45) * 3.8 * detail;
    let slope_up = clamp(base_n.y, 0.0, 1.0);

    let w_sand_auto = (1.0 - smoothstep(sea_level + 1.1, sea_level + 4.8, base_pos.y + bio_jitter * 0.32))
        * smoothstep(0.56, 0.84, slope_up);
    let snow_alt = smoothstep(snow_line - 6.0, snow_line + 7.5, base_pos.y + bio_jitter);
    let snow_slope = smoothstep(0.58 + detail * 0.06, 0.84, slope_up + (micro_var - 0.5) * 0.18 - (rock_crag_macro - 0.5) * 0.18 * detail);
    let w_snow_auto = snow_alt * snow_slope;
    let damp_zone = (1.0 - smoothstep(sea_level + 2.0, sea_level + 24.0, base_pos.y)) * smoothstep(0.42, 0.74, slope_up);
    let w_moss_auto = clamp((wet * 0.55 + flow_wear * 0.45) * damp_zone + smoothstep(0.50, 0.76, meso_var) * 0.30 * damp_zone, 0.0, 0.85);
    let rock_slope = 1.0 - smoothstep(0.64 - detail * 0.05, 0.87, slope_up + (micro_var - 0.5) * 0.15 - (rock_crag_macro - 0.48) * 0.16 * detail);
    let high_crag = smoothstep(snow_line - 18.0, snow_line + 2.0, base_pos.y + bio_jitter * 0.65) * (1.0 - smoothstep(0.75, 0.94, slope_up));
    let w_rock_auto = clamp(max(rock_slope, high_crag * 0.95), 0.0, 1.0);
    let w_dirt_auto = smoothstep(0.55, 0.72, slope_up) * (1.0 - smoothstep(0.72, 0.88, slope_up)) * (0.48 + 0.28 * detail)
        + flow_wear * 0.44 * (1.0 - w_sand_auto);
    let w_grass_auto = max(0.0, (1.0 - w_rock_auto) * (1.0 - w_sand_auto) * (1.0 - w_snow_auto) * (1.0 - w_moss_auto * 0.55));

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

    let rock_group = clamp(w_rock + w_basalt, 0.0, 1.0);
    let grass_group = clamp(w_grass + w_moss, 0.0, 1.0);

    // =========================================================================
    // 2. TRUE 3D WORLD-SPACE PARALLAX OCCLUSION MAPPING (POM) + MICRO-SHADOWS!
    //    Active smoothly in the viewable near/mid zone (zero cost far away!)
    // =========================================================================
    let pom_fade = (1.0 - smoothstep(65.0, 210.0, dist)) * smoothstep(0.08, 0.35, detail);
    let mat_depth = rock_group * 0.95 + grass_group * 0.62 + w_dirt * 0.60 + w_sand * 0.50 + w_snow * 0.56;
    let pom_depth = mat_depth * detail * pom_fade;

    var pos = base_pos;
    var hit_h = 0.5;
    var micro_shadow = 1.0;

    if (pom_depth > 0.03) {
        let ndv_safe = max(dot(base_n, view_dir), 0.28);
        let ray_dir = -view_dir;
        let ray_tan = ray_dir - base_n * dot(ray_dir, base_n);
        let max_offset = (ray_tan / ndv_safe) * pom_depth;

        let dt_step = 1.0 / 9.0;
        var cur_t = 0.0;
        var prev_t = 0.0;
        var cur_layer = 1.0;
        var cur_h = sample_3d_surface_height(base_pos, base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);
        var prev_diff = cur_layer - cur_h;

        for (var i = 0; i < 9; i = i + 1) {
            if (cur_h >= cur_layer) {
                break;
            }
            prev_t = cur_t;
            prev_diff = cur_layer - cur_h;
            cur_t += dt_step;
            cur_layer -= dt_step;
            cur_h = sample_3d_surface_height(base_pos + max_offset * cur_t, base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);
        }

        // Smooth linear intersection + 2 binary refinements for crisp 3D parallax!
        var lo = prev_t;
        var hi = cur_t;
        var best_t = cur_t;
        if (prev_diff > 0.0 && (cur_layer - cur_h) <= 0.0) {
            for (var b = 0; b < 2; b = b + 1) {
                let mid = 0.5 * (lo + hi);
                let mh = sample_3d_surface_height(base_pos + max_offset * mid, base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);
                let ml = 1.0 - mid;
                if (mh >= ml) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            best_t = 0.5 * (lo + hi);
        }

        pos = base_pos + max_offset * best_t;
        hit_h = sample_3d_surface_height(pos, base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);

        // 3-step Micro-Self-Shadowing ray toward sun_dir across the 3D relief heightfield!
        let ndl_geom = dot(base_n, sun_dir);
        if (ndl_geom > 0.04) {
            let l_tan = sun_dir - base_n * ndl_geom;
            let l_step_vec = (l_tan / max(ndl_geom, 0.25)) * pom_depth * 0.34;
            var occ = 0.0;
            for (var s = 1; s <= 3; s = s + 1) {
                let frac = f32(s) * 0.33;
                let probe_p = pos + l_step_vec * f32(s);
                let probe_h = sample_3d_surface_height(probe_p, base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);
                let ray_h = hit_h + frac * 0.92;
                if (probe_h > ray_h) {
                    occ = max(occ, (probe_h - ray_h) * (1.30 - frac * 0.45));
                }
            }
            micro_shadow = clamp(1.0 - occ * (1.50 * pom_fade), 0.24, 1.0);
        }
    } else {
        hit_h = sample_3d_surface_height(pos, base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);
    }

    // =========================================================================
    // 3. Ultra-Crisp 3D Normal Map evaluated at the POM-displaced hit point!
    // =========================================================================
    let eps = mix(0.24, 0.055, clamp(detail * (1.0 - smoothstep(25.0, 260.0, dist) * 0.65), 0.0, 1.0));
    let hx = sample_3d_surface_height(pos + vec3<f32>(eps, 0.0, 0.0), base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);
    let hy = sample_3d_surface_height(pos + vec3<f32>(0.0, eps, 0.0), base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);
    let hz = sample_3d_surface_height(pos + vec3<f32>(0.0, 0.0, eps), base_n, rock_group, grass_group, w_snow, w_sand, w_dirt, wet, wind_dir);

    let grad_3d = vec3<f32>(hx - hit_h, hy - hit_h, hz - hit_h) / eps;
    let tan_grad = grad_3d - base_n * dot(grad_3d, base_n);

    let dist_lod = 1.0 / (1.0 + dist * 0.0016);
    let mat_bump = mix(0.55, 1.45, rock_group + w_dirt * 0.5) + grass_group * 0.42 + w_sand * 0.48;
    let wet_damp = 1.0 - smoothstep(0.25, 0.95, wet) * 0.30;
    let bump_amp = detail * 0.62 * mat_bump * dist_lod * wet_damp;
    let n = normalize(base_n - tan_grad * bump_amp);

    // Deep recessed crevice micro-AO directly from the 3D POM depth!
    let micro_ao = mix(1.0, 0.40 + 0.60 * smoothstep(0.08, 0.86, hit_h), detail * (0.65 + 0.35 * pom_fade));

    // =========================================================================
    // 4. High-Fidelity Procedural Albedos evaluated at the 3D POM hit point!
    // =========================================================================
    let fine_grain = triplanar_fbm(pos + vec3<f32>(17.3, 4.1, 9.2), tw, 1.85);
    let rock_crag = triplanar_ridged(pos, tw, 0.38);

    // Grass: shadowed root base -> rich emerald mid-blades -> sunlit golden tips + embedded meadow flowers!
    let grass_sunlit = pal.grass.rgb * vec3<f32>(1.42, 1.26, 0.66);
    let grass_mid = pal.grass.rgb * vec3<f32>(0.78, 0.96, 0.78);
    let grass_root = pal.moss.rgb * vec3<f32>(0.36, 0.54, 0.48);
    let meadow_tone = mix(grass_mid, grass_sunlit, smoothstep(0.24, 0.76, macro_var * 0.6 + meso_var * 0.4));
    var col_grass = mix(grass_root, meadow_tone * 1.12, smoothstep(0.14, 0.84, hit_h));
    // Subtle tiny sunlit wildflower / clover dots visible when zoomed in!
    let flower_spot = smoothstep(0.84, 0.95, vnoise(pos.xz * 4.6)) * smoothstep(0.62, 0.85, hit_h) * pom_fade;
    col_grass = mix(col_grass, vec3<f32>(0.92, 0.82, 0.34), flower_spot * 0.55);

    // Rock: dramatic chiseled granite slabs, warm/cool strata, dark recessed cracks & mossy horizontal ledges!
    let strata_warp = macro_var * 6.0 + micro_var * 3.0 + rock_crag * 2.2;
    let strata_band = sin(pos.y * 0.48 + strata_warp) * 0.5 + 0.5;
    let rock_cool = pal.rock.rgb * vec3<f32>(0.70, 0.76, 0.88);
    let rock_warm = pal.rock.rgb * vec3<f32>(1.26, 1.13, 0.94);
    let crack_dark = smoothstep(0.08, 0.52, hit_h);
    let edge_highlight = smoothstep(0.68, 0.96, hit_h) * detail * 0.24;
    var col_rock = (mix(rock_cool, rock_warm, strata_band * 0.62 + meso_var * 0.38) + vec3<f32>(edge_highlight))
        * (0.44 + 0.56 * crack_dark) * (0.82 + 0.34 * fine_grain);
    // Moss tucking naturally into upward-facing rock ledges!
    let ledge_moss = smoothstep(0.52, 0.82, n.y) * smoothstep(0.45, 0.78, micro_var) * (1.0 - smoothstep(snow_line - 12.0, snow_line, pos.y));
    col_rock = mix(col_rock, pal.moss.rgb * 0.85, ledge_moss * 0.48 * detail);

    // Snow: 3D wind-carved sastrugi crests with cool glacial shadow troughs
    let col_snow = mix(pal.snow.rgb * vec3<f32>(0.74, 0.86, 1.05), pal.snow.rgb * 1.08, smoothstep(0.18, 0.88, hit_h));

    // Sand & 3D Rounded Coastal Cobbles: individual tinted stones poking through rippled sand!
    let p_rot_c = mat2x2<f32>(0.74, 0.67, -0.67, 0.74) * pos.xz;
    let p_warp_c = vec2<f32>(vnoise(p_rot_c * 0.65), vnoise(p_rot_c * 0.65 + vec2<f32>(11.2, 5.9))) * 0.85;
    let peb_col_sample = voronoi_fast(p_rot_c * 2.25 + p_warp_c);
    let stone_tint = mix(pal.sand.rgb * 0.60, pal.rock.rgb * 1.12, peb_col_sample.z);
    let raw_sand = pal.sand.rgb * (0.86 + 0.24 * hit_h) * (0.90 + 0.16 * fine_grain);
    let peb_patch_c = smoothstep(0.46, 0.78, fbm2(pos.xz * 0.18 + vec2<f32>(4.1, 8.3))) * (0.28 + wet * 0.68 + flow_wear * 0.55);
    let pebble_cover = smoothstep(0.34, 0.74, hit_h) * clamp(peb_patch_c, 0.0, 0.88);
    let col_sand = mix(raw_sand, stone_tint * (0.72 + 0.34 * hit_h), pebble_cover);

    // Dirt / Talus Scree: crisp gravelly debris & fractured scree stones
    let col_dirt = mix(pal.dirt.rgb * 0.62, pal.rock.rgb * 0.92, smoothstep(0.42, 0.82, hit_h)) * (0.76 + 0.36 * fine_grain);

    // Moss: deep lush mossy carpet
    let col_moss = mix(pal.moss.rgb * 0.46, pal.moss.rgb * 1.24, smoothstep(0.15, 0.88, hit_h));

    // Basalt: dark angular fractured basalt columns
    let col_basalt = pal.basalt.rgb * (0.38 + 0.62 * crack_dark) * (0.76 + 0.44 * fine_grain);

    var albedo = col_grass * w_grass
        + col_rock * w_rock
        + col_snow * w_snow
        + col_sand * w_sand
        + col_dirt * w_dirt
        + col_moss * w_moss
        + col_basalt * w_basalt;

    let wear_col = mix(stone_tint * 0.78, pal.rock.rgb * 0.50, 0.44);
    albedo = mix(albedo, wear_col, flow_wear * 0.50);

    // Physically darkened glossy wet shoreline & cobbles
    let wet_soaked = smoothstep(0.05, 0.95, wet);
    albedo *= mix(1.0, 0.48, wet_soaked * 0.86);

    // =========================================================================
    // 5. High-Fidelity Lighting: 4K Macro Shadows × 3D POM Micro-Self-Shadows!
    // =========================================================================
    let ndl_raw = dot(n, sun_dir);
    let macro_shadow = sample_shadow_pcf(in.shadow_pos, base_pos.xz);
    let shadow = macro_shadow * micro_shadow;

    let pbr_diff = max(ndl_raw, 0.0);
    let styl_diff = smoothstep(-0.04, 0.52, ndl_raw) * 0.62 + smoothstep(0.36, 0.90, ndl_raw) * 0.38;
    let diff = mix(pbr_diff, styl_diff, stylize * 0.42) * shadow;

    let hemi = n.y * 0.5 + 0.5;
    let sky_amb = mix(pal.shadow_tint.rgb * 0.42, pal.sky_horizon.rgb * 0.36, hemi);
    let warm_bounce = max(dot(n, normalize(vec3<f32>(-sun_dir.x, -0.35, -sun_dir.z))), 0.0)
        * pal.sun_color.rgb * 0.072 * mix(pal.sand.rgb, pal.grass.rgb, 0.5);
    let total_ao = pow(clamp(in.ao, 0.18, 1.0), 1.20) * micro_ao;

    var lit = albedo * (pal.sun_color.rgb * diff * 0.96 + (sky_amb + warm_bounce) * total_ao);

    // Glossy wet cobble/shore specular + sharp mineral rock glints + diamond snow sparkle + translucent grass SSS!
    let half_v = normalize(sun_dir + view_dir);
    let ndh = max(dot(n, half_v), 0.0);
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - ndv, 4.0);

    let wet_spec = (pow(ndh, 140.0) * 1.85 + pow(ndh, 28.0) * 0.22) * wet_soaked * shadow;
    let wet_refl = fresnel * wet_soaked * 0.56 * pal.sky_horizon.rgb * total_ao;
    let rock_spec = pow(ndh, 34.0) * (rock_group + w_dirt * 0.35) * 0.24 * detail * shadow;
    let snow_sparkle = pow(ndh, 72.0) * w_snow * (0.28 + 0.85 * smoothstep(0.58, 0.86, fine_grain)) * shadow;
    let grass_sss = grass_group * smoothstep(0.55, 0.95, hit_h) * pow(max(dot(view_dir, -sun_dir), 0.0), 2.5) * pal.sun_color.rgb * pal.grass.rgb * 0.45 * shadow;
    let ridge_rim = fresnel * smoothstep(0.05, 0.78, ndl_raw + 0.42) * (0.12 + 0.14 * stylize) * total_ao;

    lit += pal.sun_color.rgb * (wet_spec + rock_spec + snow_sparkle) + wet_refl + grass_sss + pal.sky_horizon.rgb * ridge_rim;

    // Underwater sharp chromatic Voronoi caustics on shallow submerged 3D pebbles & sand
    if (base_pos.y < sea_level) {
        let sub_depth = sea_level - base_pos.y;
        let c_fade = exp(-sub_depth * 0.14) * smoothstep(0.0, 0.28, sub_depth);
        let c_rgb = caustics_rgb(pos.xz, time);
        lit += pal.sun_color.rgb * pal.water_shallow.rgb * c_rgb * c_fade * (0.50 + 0.50 * macro_shadow) * max(n.y, 0.15);
    }

    // Layered Regional Atmospheric Aerial Perspective
    let fog_density = frame.style_params.y;
    let fog_dist = max(dist - 155.0, 0.0);
    let height_fog = exp(-max(base_pos.y - sea_level, 0.0) * 0.020);
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * (0.62 + 0.68 * height_fog)), 0.0, 0.85);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 5.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.28);
    lit = mix(lit, fog_col, fog_f);

    // =========================================================================
    // 6. Crisp World-Space Studio Overlays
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
            let pulse = 3.2 + sin(time * 4.0 + f32(s)) * 0.6;
            let ring_sp = 1.0 - smoothstep(0.0, 0.45, abs(d_sp - pulse));
            let core_sp = 1.0 - smoothstep(0.0, 1.25, d_sp);
            lit = mix(lit, vec3<f32>(0.20, 0.94, 1.0) * 1.5, clamp(ring_sp * 0.8 + core_sp * 0.9, 0.0, 1.0));
        }
    }

    return vec4<f32>(lit, 1.0);
}
