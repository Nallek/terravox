// High-Detail Stylized Procedural Terrain Shader:
// - Silky continuous sub-pixel biome blending (zero voxel stair-stepping along grass/rock/snow/sand!)
// - Triplanar Voronoi cellular cliff stone, river cobbles, painterly meadow grass & soft snowdrifts
// - 16-tap Vogel-disk PCF 4096px soft shadows + fake warm ground-bounce GI + glossy wet shorelines
// - Dual-layer animated underwater caustics + regional aerial perspective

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
    env_extra: vec4<f32>, // x = snow_line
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
    @location(4) mat_a: vec4<f32>, // explicit override [Grass, Rock, Snow, Sand]
    @location(5) mat_b: vec4<f32>, // explicit override [Dirt, Moss, Basalt, flow_wear]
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
    let shadow_world = in.position + out.normal * 0.48;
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

// Crisp cellular Voronoi for angular cliff stone blocks & smooth river pebbles!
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
    let edge = sqrt(md2) - sqrt(md1);
    return vec2<f32>(edge, cell_id);
}

fn triplanar_fbm(p: vec3<f32>, n: vec3<f32>, scale: f32) -> f32 {
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);
    let xy = fbm2(p.xy * scale);
    let yz = fbm2(p.yz * scale);
    let xz = fbm2(p.xz * scale);
    return yz * w.x + xz * w.y + xy * w.z;
}

fn triplanar_stone(p: vec3<f32>, n: vec3<f32>, scale: f32) -> vec2<f32> {
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);
    let xy = voronoi_edge(p.xy * scale * vec2<f32>(0.85, 1.35));
    let yz = voronoi_edge(p.yz * scale * vec2<f32>(1.35, 0.85));
    let xz = voronoi_edge(p.xz * scale);
    return yz * w.x + xz * w.y + xy * w.z;
}

// 16-tap rotated Vogel-disk PCF soft shadows over 4096px shadow map
fn sample_shadow_pcf(shadow_pos: vec4<f32>, world_xz: vec2<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    let texel = 1.0 / 4096.0;
    let depth = proj.z - 0.00085;
    let rot = hash21(world_xz * 13.7) * 6.28318;
    let golden = 2.3999632;

    var sum = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 16.0) * 2.4;
        let theta = f32(i) * golden + rot;
        let off = vec2<f32>(cos(theta), sin(theta)) * r * texel;
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + off, depth);
    }
    return sum / 16.0;
}

// Dual-layer shimmering underwater caustics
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
    let stylize = frame.style_params.x;
    let wet = clamp(in.wetness, 0.0, 1.0);
    let flow_wear = clamp(in.mat_b.w, 0.0, 1.0);

    // Multi-scale organic procedural textures
    let macro_var = fbm2(pos.xz * 0.022);
    let meso_var = fbm2(pos.xz * 0.075 + vec2<f32>(11.4, -7.2));
    let micro_detail = triplanar_fbm(pos, base_n, 0.24);
    let fine_grain = triplanar_fbm(pos + vec3<f32>(17.3, 4.1, 9.2), base_n, 0.88);
    let pebble_vor = voronoi_edge(pos.xz * 0.72);

    // =========================================================================
    // 1. Silky-Smooth Sub-Pixel Continuous Biome Blending (ZERO Stair-Stepping!)
    // =========================================================================
    let bio_jitter = (macro_var - 0.5) * 8.5 + (meso_var - 0.5) * 3.8;
    let slope_up = clamp(base_n.y, 0.0, 1.0);

    // Sand on beaches & shallow submerged coves (gentle slopes near sea_level)
    let w_sand_auto = (1.0 - smoothstep(sea_level + 1.2, sea_level + 5.2, pos.y + bio_jitter * 0.35))
        * smoothstep(0.54, 0.82, slope_up);

    // Alpine snowdrifts settling smoothly on high-altitude gentle slopes & hollows
    let snow_alt = smoothstep(snow_line - 6.5, snow_line + 8.5, pos.y + bio_jitter);
    let snow_slope = smoothstep(0.56, 0.84, slope_up + (micro_detail - 0.5) * 0.16);
    let w_snow_auto = snow_alt * snow_slope;

    // Lush emerald moss along damp sheltered banks, river corridors & lower ledges
    let damp_zone = (1.0 - smoothstep(sea_level + 2.0, sea_level + 24.0, pos.y)) * smoothstep(0.42, 0.72, slope_up);
    let w_moss_auto = clamp((wet * 0.55 + flow_wear * 0.45) * damp_zone + smoothstep(0.52, 0.76, meso_var) * 0.28 * damp_zone, 0.0, 0.85);

    // Cliff rock naturally emerges on steeper slopes & high alpine ridges
    let rock_slope = 1.0 - smoothstep(0.64, 0.86, slope_up + (micro_detail - 0.5) * 0.12);
    let high_crag = smoothstep(snow_line - 18.0, snow_line + 2.0, pos.y + bio_jitter * 0.7) * (1.0 - smoothstep(0.74, 0.93, slope_up));
    let w_rock_auto = clamp(max(rock_slope, high_crag * 0.94), 0.0, 1.0);

    // Warm scree/loam transition band between steep cliffs and rolling meadows
    let w_dirt_auto = smoothstep(0.52, 0.68, slope_up) * (1.0 - smoothstep(0.68, 0.84, slope_up)) * 0.55
        + flow_wear * 0.40 * (1.0 - w_sand_auto);

    // Rolling meadows fill all remaining gentle vegetated ground
    let w_grass_auto = max(0.0, (1.0 - w_rock_auto) * (1.0 - w_sand_auto) * (1.0 - w_snow_auto) * (1.0 - w_moss_auto * 0.6));

    // Blend smoothly with any explicit painted/volcanic/sediment voxel overrides!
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
    // 2. High-Detail Painterly Procedural Surface Albedos
    // =========================================================================
    // Grass: wind-swept painterly sunlit gold-olive highlands & deep cool emerald hollows
    let wind_stroke = vnoise(pos.xz * vec2<f32>(0.55, 1.85) + vec2<f32>(macro_var * 2.5, 0.0));
    let grass_sunlit = pal.grass.rgb * vec3<f32>(1.30, 1.18, 0.72);
    let grass_deep = pal.grass.rgb * vec3<f32>(0.72, 0.90, 0.84);
    let grass_flower = mix(grass_sunlit, vec3<f32>(0.68, 0.62, 0.28), smoothstep(0.76, 0.92, fine_grain) * 0.25);
    let col_grass = mix(grass_deep, grass_flower, smoothstep(0.28, 0.74, macro_var * 0.65 + meso_var * 0.35))
        * (0.85 + 0.26 * wind_stroke);

    // Rock: natural domain-warped stratified cliff rock + fine fracture grain (zero cartoonish polygons!)
    let strata_warp = macro_var * 6.0 + micro_detail * 2.8 + meso_var * 2.2;
    let strata_broad = sin(pos.y * 0.34 + strata_warp) * 0.5 + 0.5;
    let strata_fine = sin(pos.y * 1.15 + strata_warp * 1.55) * 0.5 + 0.5;
    let fissure = smoothstep(0.18, 0.52, abs(triplanar_fbm(pos * vec3<f32>(1.4, 0.8, 1.4), base_n, 0.42) * 2.0 - 1.0));
    let rock_cool = pal.rock.rgb * vec3<f32>(0.78, 0.83, 0.94);
    let rock_warm = pal.rock.rgb * vec3<f32>(1.18, 1.08, 0.94);
    let col_rock = mix(rock_cool, rock_warm, strata_broad * 0.55 + strata_fine * 0.25 + meso_var * 0.20)
        * (0.76 + 0.24 * fissure) * (0.84 + 0.30 * fine_grain);

    // Snow: soft powdery alpine snow with subtle cool glacial tint in micro-hollows
    let snow_drift = triplanar_fbm(pos * vec3<f32>(0.6, 1.4, 0.6), base_n, 0.22);
    let col_snow = mix(pal.snow.rgb * vec3<f32>(0.82, 0.90, 1.04), pal.snow.rgb * 1.04, snow_drift);

    // Sand & Coastal Pebbles: smooth damp shoreline sand + smooth rounded Voronoi pebbles near water
    let sand_ripple = sin(pos.x * 1.15 + pos.z * 0.95 + micro_detail * 3.8) * 0.5 + 0.5;
    let pebble_mask = smoothstep(0.06, 0.24, pebble_vor.x);
    let pebble_col = mix(pal.sand.rgb * 0.68, pal.rock.rgb * 1.05, pebble_vor.y) * (0.76 + 0.24 * pebble_mask);
    let raw_sand = pal.sand.rgb * (0.90 + 0.12 * sand_ripple + 0.08 * fine_grain);
    let col_sand = mix(raw_sand, pebble_col, clamp(wet * 0.48 + flow_wear * 0.55, 0.0, 0.72));

    // Dirt / Talus Scree: warm loamy soil + fine gravel
    let col_dirt = pal.dirt.rgb * (0.76 + 0.38 * micro_detail) * (0.84 + 0.24 * pebble_mask);

    // Moss: deep velvety damp moss
    let col_moss = pal.moss.rgb * (0.78 + 0.38 * fine_grain);

    // Basalt: dark fractured volcanic rock
    let col_basalt = pal.basalt.rgb * (0.72 + 0.28 * fissure) * (0.80 + 0.38 * fine_grain);

    var albedo = col_grass * w_grass
        + col_rock * w_rock
        + col_snow * w_snow
        + col_sand * w_sand
        + col_dirt * w_dirt
        + col_moss * w_moss
        + col_basalt * w_basalt;

    // Riverbed cobble & wet flow polish
    let wear_col = mix(pebble_col * 0.85, pal.rock.rgb * 0.58, 0.42);
    albedo = mix(albedo, wear_col, flow_wear * 0.50);

    // Soaked wet shoreline darkening (physically accurate porous darkening when wet!)
    let wet_soaked = smoothstep(0.05, 0.95, wet);
    albedo *= mix(1.0, 0.52, wet_soaked * 0.85);

    // =========================================================================
    // 3. Multi-Scale Tactile Normal Perturbation (Soft on Meadows, Crisp on Cliffs)
    // =========================================================================
    let bump_eps = 0.22;
    let gx = triplanar_fbm(pos + vec3<f32>(bump_eps, 0.0, 0.0), base_n, 0.48)
        - triplanar_fbm(pos - vec3<f32>(bump_eps, 0.0, 0.0), base_n, 0.48);
    let gy = triplanar_fbm(pos + vec3<f32>(0.0, bump_eps, 0.0), base_n, 0.48)
        - triplanar_fbm(pos - vec3<f32>(0.0, bump_eps, 0.0), base_n, 0.48);
    let gz = triplanar_fbm(pos + vec3<f32>(0.0, 0.0, bump_eps), base_n, 0.48)
        - triplanar_fbm(pos - vec3<f32>(0.0, 0.0, bump_eps), base_n, 0.48);
    let bump_strength = mix(0.32, 1.25, w_rock + w_basalt + w_dirt * 0.45) * (1.0 - wet_soaked * 0.38);
    let n = normalize(base_n - vec3<f32>(gx, gy, gz) * bump_strength * 0.48);

    // =========================================================================
    // 4. Scenic Stylized-PBR Lighting, 4K PCF Soft Shadows & Bounce GI
    // =========================================================================
    let ndl_raw = dot(n, sun_dir);
    let shadow = sample_shadow_pcf(in.shadow_pos, pos.xz);

    let pbr_diff = max(ndl_raw, 0.0);
    // Soft wrap-stylized ramp keeps shadows luminous & readable without harsh dark banding
    let styl_diff = smoothstep(-0.06, 0.56, ndl_raw) * 0.65 + smoothstep(0.38, 0.92, ndl_raw) * 0.35;
    let diff = mix(pbr_diff, styl_diff, stylize * 0.55) * shadow;

    // Hemisphere sky fill + warm ground bounce GI into shaded overhangs & valleys
    let hemi = n.y * 0.5 + 0.5;
    let sky_amb = mix(pal.shadow_tint.rgb * 0.46, pal.sky_horizon.rgb * 0.38, hemi);
    let warm_bounce = max(dot(n, normalize(vec3<f32>(-sun_dir.x, -0.35, -sun_dir.z))), 0.0)
        * pal.sun_color.rgb * 0.065 * mix(pal.sand.rgb, pal.grass.rgb, 0.5);
    let ao = pow(clamp(in.ao, 0.18, 1.0), 1.22);

    var lit = albedo * (pal.sun_color.rgb * diff * 0.90 + (sky_amb + warm_bounce) * ao);

    // Glossy wet shoreline specular & Fresnel sky sheen + alpine snow sparkle + hill rim light
    let half_v = normalize(sun_dir + view_dir);
    let ndh = max(dot(n, half_v), 0.0);
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - ndv, 4.0);

    // Wet sand & river rocks glisten like liquid glass in sunlight!
    let wet_spec = (pow(ndh, 110.0) * 1.45 + pow(ndh, 24.0) * 0.18) * wet_soaked * shadow;
    let wet_refl = fresnel * wet_soaked * 0.48 * pal.sky_horizon.rgb * ao;
    let snow_sparkle = pow(ndh, 48.0) * w_snow * (0.28 + 0.65 * smoothstep(0.60, 0.84, fine_grain)) * shadow;
    let hill_rim = fresnel * smoothstep(0.05, 0.75, ndl_raw + 0.4) * (0.11 + 0.14 * stylize) * ao;

    lit += pal.sun_color.rgb * (wet_spec + snow_sparkle) + wet_refl + pal.sky_horizon.rgb * hill_rim;

    // Shimmering underwater caustics on shallow submerged terrain & riverbeds
    if (pos.y < sea_level) {
        let sub_depth = sea_level - pos.y;
        let c_fade = exp(-sub_depth * 0.13) * smoothstep(0.0, 0.35, sub_depth);
        let c_pat = caustics(pos.xz, time);
        lit += pal.sun_color.rgb * pal.water_shallow.rgb * c_pat * c_fade * (0.55 + 0.45 * shadow) * max(n.y, 0.15);
    }

    // Layered Regional Atmospheric Aerial Perspective (gives vast scale & misty mountain depth!)
    let fog_density = frame.style_params.y;
    let fog_dist = max(dist - 145.0, 0.0);
    let height_fog = exp(-max(pos.y - sea_level, 0.0) * 0.020);
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * (0.62 + 0.68 * height_fog)), 0.0, 0.86);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 5.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.28);
    lit = mix(lit, fog_col, fog_f);

    // =========================================================================
    // 5. Crisp World-Space Studio Overlays (Region Selector, Sculpt Brush, Springs)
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
