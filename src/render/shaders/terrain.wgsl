// High-Fidelity Stylized Procedural Terrain Shader:
// - Live Detail / Fidelity slider (0.0 silky stylized -> 1.0 ultra-crisp multi-scale rock crags, foliage tufts & strata)
// - 3-scale analytical triplanar micro-relief normal mapping + crevice micro-AO + crisp sun-catching edge highlights
// - Continuous sub-pixel biome blending (zero voxel stair-stepping)
// - Wind-oriented sand ripples & snow sastrugi aligned with GPU wind erosion direction
// - 16-tap rotated Vogel-disk PCF 4096px soft shadows + warm ground-bounce GI + glossy wet shorelines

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
    let shadow_world = in.position + out.normal * 0.45;
    out.shadow_pos = frame.light_view_proj * vec4<f32>(shadow_world, 1.0);
    return out;
}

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
    for (var i = 0; i < 4; i = i + 1) {
        v += a * vnoise(q);
        q = mat2x2<f32>(0.8, 0.6, -0.6, 0.8) * q * 2.06;
        a *= 0.5;
    }
    return v;
}

fn ridged_fbm2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.52;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        let r = 1.0 - abs(vnoise(q) * 2.0 - 1.0);
        v += a * r * r;
        q = mat2x2<f32>(0.866, 0.5, -0.5, 0.866) * q * 2.12;
        a *= 0.5;
    }
    return v;
}

fn voronoi_edge(p: vec2<f32>) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var md1 = 8.0;
    var md2 = 8.0;
    var cell_id = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = hash22(n + g);
            let r = g + o - f;
            let d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
                cell_id = o.x;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    return vec2<f32>(sqrt(md2) - sqrt(md1), cell_id);
}

fn triplanar_fbm(p: vec3<f32>, n: vec3<f32>, scale: f32) -> f32 {
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);
    return fbm2(p.yz * scale) * w.x + fbm2(p.xz * scale) * w.y + fbm2(p.xy * scale) * w.z;
}

fn triplanar_ridged(p: vec3<f32>, n: vec3<f32>, scale: f32) -> f32 {
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);
    return ridged_fbm2(p.yz * scale) * w.x + ridged_fbm2(p.xz * scale) * w.y + ridged_fbm2(p.xy * scale) * w.z;
}

// Multi-scale material-aware relief heightfield for crisp high-fidelity normal mapping & cavity micro-AO!
fn surface_relief_height(
    p: vec3<f32>,
    n: vec3<f32>,
    w_rock: f32,
    w_grass: f32,
    w_snow: f32,
    w_sand: f32,
    wind_dir: vec2<f32>,
) -> f32 {
    // 1. Chiseled angular rock crags + sharp horizontal strata shelves + fine mineral grain
    let r_coarse = triplanar_ridged(p, n, 0.14);
    let r_med = triplanar_ridged(p + vec3<f32>(11.3, 5.7, 3.1), n, 0.48);
    let r_fine = triplanar_fbm(p + vec3<f32>(29.1, 13.4, 7.9), n, 1.85);
    let strata_shelf = sin(p.y * 0.95 + r_coarse * 3.6);
    let rock_h = r_coarse * 0.55 + r_med * 0.34 + r_fine * 0.16 + smoothstep(-0.35, 0.45, strata_shelf) * 0.28;

    // 2. Crisp stylized woodland/meadow tuft clusters & organic grass clumps
    let g_clusters = ridged_fbm2(p.xz * 0.24) * 0.45 + fbm2(p.xz * 0.85) * 0.38 + vnoise(p.xz * 2.8) * 0.17;

    // 3. Wind-carved sand ripples & alpine snow sastrugi oriented to live wind direction!
    let wind_perp = vec2<f32>(-wind_dir.y, wind_dir.x);
    let along = dot(p.xz, wind_dir);
    let across = dot(p.xz, wind_perp);
    let drift_warp = fbm2(p.xz * 0.16) * 2.4;
    let sand_ripples = (sin(along * 1.45 + drift_warp) * 0.5 + 0.5) * 0.45 + fbm2(p.xz * 1.2) * 0.35;
    let snow_sastrugi = ridged_fbm2(vec2<f32>(along * 0.18, across * 0.45) + vec2<f32>(drift_warp * 0.25)) * 0.65
        + fbm2(p.xz * 0.65) * 0.35;

    return rock_h * w_rock + g_clusters * w_grass + snow_sastrugi * w_snow + sand_ripples * w_sand;
}

// 16-tap rotated Vogel-disk PCF soft shadows over 4096px shadow map
fn sample_shadow_pcf(shadow_pos: vec4<f32>, world_xz: vec2<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    let texel = 1.0 / 4096.0;
    let depth = proj.z - 0.0008;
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

fn caustics(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 0.28 + vec2<f32>(t * 0.34, t * 0.21);
    let p2 = xz * 0.37 - vec2<f32>(t * 0.27, -t * 0.30);
    let n1 = abs(vnoise(p1) * 2.0 - 1.0);
    let n2 = abs(vnoise(p2) * 2.0 - 1.0);
    return pow(clamp(1.0 - min(n1, n2), 0.0, 1.0), 3.4);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let pos = in.world_pos;
    let base_n = normalize(in.normal);
    let view_vec = frame.camera_pos.xyz - pos;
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

    // Multi-scale organic procedural fields
    let macro_var = fbm2(pos.xz * 0.020);
    let meso_var = fbm2(pos.xz * 0.072 + vec2<f32>(11.4, -7.2));
    let micro_detail = triplanar_fbm(pos, base_n, 0.26);
    let fine_grain = triplanar_fbm(pos + vec3<f32>(17.3, 4.1, 9.2), base_n, 1.15);
    let rock_crag = triplanar_ridged(pos, base_n, 0.16);
    let pebble_vor = voronoi_edge(pos.xz * 0.78);

    // =========================================================================
    // 1. Silky Continuous Sub-Pixel Biome Blending (Crisper Breaks at High Detail!)
    // =========================================================================
    let bio_jitter = (macro_var - 0.5) * 9.0 + (meso_var - 0.5) * 4.2 + (rock_crag - 0.45) * 3.5 * detail;
    let slope_up = clamp(base_n.y, 0.0, 1.0);

    let w_sand_auto = (1.0 - smoothstep(sea_level + 1.1, sea_level + 4.8, pos.y + bio_jitter * 0.32))
        * smoothstep(0.56, 0.84, slope_up);

    // At higher detail, dark exposed granite ribs poke crisply through alpine snowfields!
    let snow_alt = smoothstep(snow_line - 6.0, snow_line + 7.5, pos.y + bio_jitter);
    let snow_slope = smoothstep(0.58 + detail * 0.06, 0.84, slope_up + (micro_detail - 0.5) * 0.18 - (rock_crag - 0.5) * 0.16 * detail);
    let w_snow_auto = snow_alt * snow_slope;

    let damp_zone = (1.0 - smoothstep(sea_level + 2.0, sea_level + 24.0, pos.y)) * smoothstep(0.42, 0.74, slope_up);
    let w_moss_auto = clamp((wet * 0.55 + flow_wear * 0.45) * damp_zone + smoothstep(0.50, 0.76, meso_var) * 0.30 * damp_zone, 0.0, 0.85);

    // Steep slopes & high mountain spurs naturally expose crisp stratified rock
    let rock_slope = 1.0 - smoothstep(0.64 - detail * 0.04, 0.87, slope_up + (micro_detail - 0.5) * 0.15 - (rock_crag - 0.48) * 0.14 * detail);
    let high_crag = smoothstep(snow_line - 18.0, snow_line + 2.0, pos.y + bio_jitter * 0.65) * (1.0 - smoothstep(0.75, 0.94, slope_up));
    let w_rock_auto = clamp(max(rock_slope, high_crag * 0.95), 0.0, 1.0);

    // Talus scree & gravelly soil band at the foot of cliffs & eroded gullies
    let w_dirt_auto = smoothstep(0.55, 0.72, slope_up) * (1.0 - smoothstep(0.72, 0.88, slope_up)) * (0.48 + 0.25 * detail)
        + flow_wear * 0.42 * (1.0 - w_sand_auto);

    let w_grass_auto = max(0.0, (1.0 - w_rock_auto) * (1.0 - w_sand_auto) * (1.0 - w_snow_auto) * (1.0 - w_moss_auto * 0.55));

    // Blend smoothly with explicit painted/volcanic/sediment voxel overrides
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

    // =========================================================================
    // 2. High-Fidelity Multi-Scale Relief Normal Mapping & Cavity Micro-AO!
    // =========================================================================
    let rock_group = clamp(w_rock + w_basalt + w_dirt * 0.65, 0.0, 1.0);
    let grass_group = clamp(w_grass + w_moss, 0.0, 1.0);

    // Compute analytical 3-scale heightfield & central-difference micro-normal
    let h_c = surface_relief_height(pos, base_n, rock_group, grass_group, w_snow, w_sand, wind_dir);
    let bump_eps = mix(0.32, 0.14, detail);
    let h_x = surface_relief_height(pos + vec3<f32>(bump_eps, 0.0, 0.0), base_n, rock_group, grass_group, w_snow, w_sand, wind_dir);
    let h_y = surface_relief_height(pos + vec3<f32>(0.0, bump_eps, 0.0), base_n, rock_group, grass_group, w_snow, w_sand, wind_dir);
    let h_z = surface_relief_height(pos + vec3<f32>(0.0, 0.0, bump_eps), base_n, rock_group, grass_group, w_snow, w_sand, wind_dir);

    let grad_micro = vec3<f32>(h_x - h_c, h_y - h_c, h_z - h_c) / bump_eps;
    // Project onto surface tangent plane so micro-normal never flips geometric normal
    let tangent_grad = grad_micro - base_n * dot(grad_micro, base_n);

    // Distance LOD gently tames ultra-high frequencies past 500 units to prevent shimmering while keeping crisp mid-relief!
    let dist_lod = 1.0 / (1.0 + dist * 0.0012);
    let mat_relief = mix(0.55, 1.65, rock_group) + grass_group * 0.35;
    let wet_smooth = 1.0 - smoothstep(0.15, 0.95, wet) * 0.45;
    let normal_amp = detail * 0.68 * mat_relief * dist_lod * wet_smooth;
    let n = normalize(base_n - tangent_grad * normal_amp);

    // Crisp micro-cavity occlusion (darkens stone cracks, cliff crevices & foliage clump bases!)
    let cavity = clamp(smoothstep(0.15, 0.85, h_c), 0.0, 1.0);
    let micro_ao = mix(1.0, 0.56 + 0.44 * cavity, detail * (0.55 + 0.45 * rock_group));

    // =========================================================================
    // 3. Rich High-Fidelity Procedural Surface Albedos
    // =========================================================================
    // Grass & Woodland Carpet: distinct sunlit golden-olive meadow tips, rich emerald midtones & deep pine foliage pockets!
    let foliage_clump = ridged_fbm2(pos.xz * 0.22 + vec2<f32>(macro_var * 1.5));
    let grass_tuft = fbm2(pos.xz * 0.95);
    let wind_stroke = vnoise(pos.xz * vec2<f32>(0.65, 2.2) + wind_dir * macro_var * 3.0);
    let grass_sunlit = pal.grass.rgb * vec3<f32>(1.36, 1.22, 0.68);
    let grass_deep = pal.grass.rgb * vec3<f32>(0.54, 0.78, 0.72);
    let woodland_dark = pal.moss.rgb * vec3<f32>(0.55, 0.72, 0.68);
    let meadow_base = mix(grass_deep, grass_sunlit, smoothstep(0.24, 0.76, macro_var * 0.62 + meso_var * 0.38));
    // Layer lush forest/shrub canopy texture pockets on rolling foothills at high detail!
    let shrub_mask = smoothstep(0.46, 0.76, foliage_clump) * smoothstep(sea_level + 4.0, sea_level + 16.0, pos.y) * (1.0 - smoothstep(snow_line - 18.0, snow_line - 4.0, pos.y));
    var col_grass = mix(meadow_base, woodland_dark, shrub_mask * (0.28 + 0.34 * detail));
    col_grass *= mix(0.86, 1.18, grass_tuft * 0.65 + wind_stroke * 0.35);

    // Rock: crisp fractured granite/limestone strata + dark fissure veins + sunlit chiseled edge wear!
    let strata_warp = macro_var * 6.2 + micro_detail * 3.0 + rock_crag * 2.2;
    let strata_broad = sin(pos.y * 0.38 + strata_warp) * 0.5 + 0.5;
    let strata_sharp = smoothstep(0.32, 0.78, sin(pos.y * 1.25 + strata_warp * 1.45) * 0.5 + 0.5);
    let fissure = smoothstep(0.14, 0.52, abs(triplanar_fbm(pos * vec3<f32>(1.5, 0.85, 1.5), base_n, 0.45) * 2.0 - 1.0));
    let rock_cool = pal.rock.rgb * vec3<f32>(0.72, 0.78, 0.90);
    let rock_warm = pal.rock.rgb * vec3<f32>(1.24, 1.12, 0.95);
    let rock_edge_wear = smoothstep(0.58, 0.88, rock_crag) * detail * 0.24;
    let col_rock = (mix(rock_cool, rock_warm, strata_broad * 0.50 + strata_sharp * 0.30 + meso_var * 0.20) + vec3<f32>(rock_edge_wear))
        * (0.64 + 0.36 * fissure) * (0.80 + 0.36 * fine_grain);

    // Snow: crisp wind-carved sastrugi drifts & icy shadow crevices
    let snow_drift = triplanar_fbm(pos * vec3<f32>(0.6, 1.5, 0.6), base_n, 0.24);
    let col_snow = mix(pal.snow.rgb * vec3<f32>(0.78, 0.88, 1.05), pal.snow.rgb * 1.06, snow_drift * 0.65 + cavity * 0.35);

    // Sand & Smooth Coastal Cobbles: wind-rippled beach sand + tactile Voronoi river/shore pebbles!
    let along_wind = dot(pos.xz, wind_dir);
    let sand_ripple = sin(along_wind * 1.45 + micro_detail * 3.8) * 0.5 + 0.5;
    let pebble_mask = smoothstep(0.05, 0.24, pebble_vor.x);
    let pebble_col = mix(pal.sand.rgb * 0.62, pal.rock.rgb * 1.08, pebble_vor.y) * (0.72 + 0.28 * pebble_mask);
    let raw_sand = pal.sand.rgb * (0.88 + 0.14 * sand_ripple + 0.10 * fine_grain);
    let col_sand = mix(raw_sand, pebble_col, clamp(wet * 0.50 + flow_wear * 0.55 + detail * 0.14, 0.0, 0.78));

    // Dirt / Talus Scree: crisp gravelly debris & rocky scree fans
    let col_dirt = pal.dirt.rgb * (0.70 + 0.46 * micro_detail) * (0.76 + 0.32 * pebble_mask);

    // Moss: deep lush emerald bank moss
    let col_moss = pal.moss.rgb * (0.72 + 0.44 * fine_grain);

    // Basalt: sharp dark fractured volcanic stone
    let col_basalt = pal.basalt.rgb * (0.62 + 0.38 * fissure) * (0.76 + 0.44 * fine_grain);

    var albedo = col_grass * w_grass
        + col_rock * w_rock
        + col_snow * w_snow
        + col_sand * w_sand
        + col_dirt * w_dirt
        + col_moss * w_moss
        + col_basalt * w_basalt;

    let wear_col = mix(pebble_col * 0.82, pal.rock.rgb * 0.54, 0.44);
    albedo = mix(albedo, wear_col, flow_wear * 0.52);

    // Physically darkened wet shoreline & riverbanks
    let wet_soaked = smoothstep(0.05, 0.95, wet);
    albedo *= mix(1.0, 0.50, wet_soaked * 0.86);

    // =========================================================================
    // 4. Scenic High-Fidelity Lighting, 4K PCF Soft Shadows & Bounce GI
    // =========================================================================
    let ndl_raw = dot(n, sun_dir);
    let shadow = sample_shadow_pcf(in.shadow_pos, pos.xz);

    let pbr_diff = max(ndl_raw, 0.0);
    let styl_diff = smoothstep(-0.05, 0.52, ndl_raw) * 0.64 + smoothstep(0.36, 0.90, ndl_raw) * 0.36;
    let diff = mix(pbr_diff, styl_diff, stylize * 0.48) * shadow;

    let hemi = n.y * 0.5 + 0.5;
    let sky_amb = mix(pal.shadow_tint.rgb * 0.44, pal.sky_horizon.rgb * 0.36, hemi);
    let warm_bounce = max(dot(n, normalize(vec3<f32>(-sun_dir.x, -0.35, -sun_dir.z))), 0.0)
        * pal.sun_color.rgb * 0.068 * mix(pal.sand.rgb, pal.grass.rgb, 0.5);
    let total_ao = pow(clamp(in.ao, 0.18, 1.0), 1.24) * micro_ao;

    var lit = albedo * (pal.sun_color.rgb * diff * 0.94 + (sky_amb + warm_bounce) * total_ao);

    // Glossy wet shoreline reflections + crisp rock micro-specular + alpine snow sparkle + ridge rim light
    let half_v = normalize(sun_dir + view_dir);
    let ndh = max(dot(n, half_v), 0.0);
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - ndv, 4.0);

    let wet_spec = (pow(ndh, 120.0) * 1.55 + pow(ndh, 24.0) * 0.18) * wet_soaked * shadow;
    let wet_refl = fresnel * wet_soaked * 0.52 * pal.sky_horizon.rgb * total_ao;
    let rock_spec = pow(ndh, 26.0) * rock_group * 0.16 * detail * shadow;
    let snow_sparkle = pow(ndh, 52.0) * w_snow * (0.28 + 0.68 * smoothstep(0.58, 0.84, fine_grain)) * shadow;
    let ridge_rim = fresnel * smoothstep(0.05, 0.78, ndl_raw + 0.42) * (0.12 + 0.15 * stylize) * total_ao;

    lit += pal.sun_color.rgb * (wet_spec + rock_spec + snow_sparkle) + wet_refl + pal.sky_horizon.rgb * ridge_rim;

    // Underwater caustics on shallow submerged terrain
    if (pos.y < sea_level) {
        let sub_depth = sea_level - pos.y;
        let c_fade = exp(-sub_depth * 0.13) * smoothstep(0.0, 0.35, sub_depth);
        let c_pat = caustics(pos.xz, time);
        lit += pal.sun_color.rgb * pal.water_shallow.rgb * c_pat * c_fade * (0.55 + 0.45 * shadow) * max(n.y, 0.15);
    }

    // Layered Regional Atmospheric Aerial Perspective
    let fog_density = frame.style_params.y;
    let fog_dist = max(dist - 155.0, 0.0);
    let height_fog = exp(-max(pos.y - sea_level, 0.0) * 0.020);
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * (0.62 + 0.68 * height_fog)), 0.0, 0.85);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 5.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.28);
    lit = mix(lit, fog_col, fog_f);

    // =========================================================================
    // 5. Crisp World-Space Studio Overlays
    // =========================================================================
    if (frame.region_extra.w > 0.5) {
        let g16 = abs(fract(pos.xz / 16.0 + 0.5) - 0.5);
        let line = 1.0 - smoothstep(0.0, 0.018, min(g16.x, g16.y));
        lit = mix(lit, vec3<f32>(0.95, 0.98, 1.0), line * 0.20);
    }

    if (frame.region_extra.x > 0.5) {
        let rx = max(frame.region_rect.z, 2.0);
        let rz = max(frame.region_rect.w, 2.0);
        let nx = (pos.x - frame.region_rect.x) / rx;
        let nz = (pos.z - frame.region_rect.y) / rz;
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
        let d_cur = length(pos - frame.cursor_ring.xyz);
        let r_cur = frame.cursor_ring.w;
        let ring = 1.0 - smoothstep(0.0, max(0.35, r_cur * 0.045), abs(d_cur - r_cur));
        let dot_c = 1.0 - smoothstep(0.0, 0.65, d_cur);
        lit = mix(lit, vec3<f32>(1.0, 0.78, 0.25) * 1.4, ring * 0.85);
        lit = mix(lit, vec3<f32>(1.0, 0.98, 0.90) * 1.5, dot_c * 0.9);
    }

    for (var s = 0; s < 8; s = s + 1) {
        let sp = frame.spring_markers[s];
        if (sp.w > 0.5) {
            let d_sp = length(pos.xz - sp.xz);
            let pulse = 3.2 + sin(time * 4.0 + f32(s)) * 0.6;
            let ring_sp = 1.0 - smoothstep(0.0, 0.45, abs(d_sp - pulse));
            let core_sp = 1.0 - smoothstep(0.0, 1.25, d_sp);
            lit = mix(lit, vec3<f32>(0.20, 0.94, 1.0) * 1.5, clamp(ring_sp * 0.8 + core_sp * 0.9, 0.0, 1.0));
        }
    }

    return vec4<f32>(lit, 1.0);
}
