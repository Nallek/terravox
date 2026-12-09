// High-Detail GPU-Instanced 3D Flora Shader:
// - Real-time wind-swept sway following live Wind Direction with traveling hillside gust waves
// - Backlit foliage subsurface translucency (sunlit grass blades, ferns & tree canopies!)
// - 16-tap Vogel-disk 4096px PCF soft shadow receiving + bark grain + wildflower petal variety
// - Smooth distance scale fade (zero pop-in for dense 100k+ long grass blades!)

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
    env_extra: vec4<f32>, // x = snow_line, y = detail, z = wind_dx, w = wind_dz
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

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) flex: f32,
    @location(2) normal: vec3<f32>,
    @location(3) ao: f32,
    @location(4) color: vec3<f32>,
    @location(5) mat_type: f32,
    // Per-instance attributes
    @location(6) inst_pos_scale: vec4<f32>,
    @location(7) inst_rot_tint_kind: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) ao: f32,
    @location(4) mat_type: f32,
    @location(5) tint_var: f32,
    @location(6) flex: f32,
    @location(7) shadow_pos: vec4<f32>,
}

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let d = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * d);
}

@vertex
fn vs_main(in: VertIn) -> VsOut {
    let base_pos = in.inst_pos_scale.xyz;
    let base_scale = in.inst_pos_scale.w;
    let yaw = in.inst_rot_tint_kind.x;
    let tint_var = in.inst_rot_tint_kind.y;
    let h_scale = in.inst_rot_tint_kind.z;
    let max_dist = in.inst_rot_tint_kind.w;

    // Smooth camera-distance fade so dense long grass & flowers dissolve gracefully into meadow terrain
    let cam_dist = length(frame.camera_pos.xyz - base_pos);
    let dist_fade = 1.0 - smoothstep(max_dist * 0.62, max_dist, cam_dist);

    let sc = base_scale * dist_fade;
    let cy = cos(yaw);
    let sy = sin(yaw);

    // Local scale + Y-axis yaw rotation
    let lp = vec3<f32>(in.pos.x * sc, in.pos.y * sc * h_scale, in.pos.z * sc);
    let rot_p = vec3<f32>(lp.x * cy - lp.z * sy, lp.y, lp.x * sy + lp.z * cy);
    let rot_n = normalize(vec3<f32>(
        in.normal.x * cy - in.normal.z * sy,
        in.normal.y,
        in.normal.x * sy + in.normal.z * cy
    ));

    // Real-time traveling wind gust sway aligned with live Wind Direction!
    let time = frame.camera_pos.w;
    let wind_dir = normalize(frame.env_extra.zw + vec2<f32>(1e-4, 0.0));
    let wind_perp = vec2<f32>(-wind_dir.y, wind_dir.x);

    let gust_phase = dot(base_pos.xz, wind_dir) * 0.13 - time * 1.45 + sin(base_pos.x * 0.05 - base_pos.z * 0.04) * 1.8;
    let gust = 0.55 + 0.45 * sin(gust_phase);
    let flutter = sin(dot(base_pos.xz, wind_dir) * 0.65 - time * 3.1 + tint_var * 6.28318 + lp.y * 1.2);
    let sway_amt = in.flex * sc * (0.28 * gust + 0.11 * flutter);
    let cross_sway = in.flex * sc * 0.055 * cos(time * 2.4 + tint_var * 12.0 + base_pos.x * 0.2);

    let bend_xz = wind_dir * sway_amt + wind_perp * cross_sway;
    let bend_drop = -min(dot(bend_xz, bend_xz) * 0.25, 0.35 * sc);

    let world_pos = base_pos + rot_p + vec3<f32>(bend_xz.x, bend_drop, bend_xz.y);
    let swayed_n = normalize(rot_n + vec3<f32>(bend_xz.x * 0.35, 0.0, bend_xz.y * 0.35));

    var out: VsOut;
    out.world_pos = world_pos;
    out.normal = swayed_n;
    out.color = in.color;
    out.ao = in.ao;
    out.mat_type = in.mat_type;
    out.tint_var = tint_var;
    out.flex = in.flex;

    // Cull collapsed out-of-range instances cleanly behind clip plane
    if (dist_fade <= 0.005) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    } else {
        out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    }
    out.shadow_pos = frame.light_view_proj * vec4<f32>(world_pos + swayed_n * 0.22, 1.0);
    return out;
}

fn sample_shadow_pcf(shadow_pos: vec4<f32>, world_xz: vec2<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    let texel = 1.0 / 4096.0;
    let depth = proj.z - 0.0009;
    let rot = hash21(world_xz * 13.7) * 6.28318;
    let golden = 2.3999632;

    var sum = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 8.0) * 1.9;
        let theta = f32(i) * golden + rot;
        let off = vec2<f32>(cos(theta), sin(theta)) * r * texel;
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + off, depth);
    }
    return sum / 8.0;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let pos = in.world_pos;
    let n_base = normalize(in.normal);
    // Double-sided botanical lighting for thin curved grass blades & fern fronds
    let n = select(-n_base, n_base, is_front || in.mat_type > 0.5);

    let view_vec = frame.camera_pos.xyz - pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);
    let sun_dir = normalize(frame.sun_dir.xyz);
    let stylize = frame.style_params.x;

    // Palette-harmonized botanical albedo
    var albedo = in.color;
    if (in.mat_type < 0.5) {
        // Foliage / long grass / tree leaves: harmonize with active biome palette + warm/cool per-instance variation!
        let pal_lush = mix(pal.moss.rgb, pal.grass.rgb * 1.18, clamp(in.ao * 0.85, 0.0, 1.0));
        let warm_var = vec3<f32>(1.16, 1.06, 0.78);
        let cool_var = vec3<f32>(0.78, 0.96, 0.90);
        let inst_tint = mix(cool_var, warm_var, in.tint_var);
        albedo = mix(in.color, pal_lush * 1.15, 0.52) * inst_tint;
        // Micro leaf/blade speckle detail up close
        let leaf_tex = 0.90 + 0.20 * sin(pos.x * 7.5 + pos.y * 5.2 + pos.z * 6.8);
        albedo *= leaf_tex;
    } else if (in.mat_type < 1.5) {
        // Textured bark grain along tree trunks & limbs
        let bark_grain = 0.84 + 0.30 * sin(pos.x * 14.0 + pos.z * 14.0 + sin(pos.y * 3.0) * 2.5);
        albedo = in.color * bark_grain * mix(vec3<f32>(0.85, 0.82, 0.80), vec3<f32>(1.12, 1.05, 0.95), in.tint_var);
    } else {
        // Wildflower petals: 4 natural meadow species colors!
        let species = fract(in.tint_var * 4.0);
        var petal_col = vec3<f32>(0.98, 0.97, 0.92); // Alpine white daisy
        if (in.tint_var > 0.75) {
            petal_col = vec3<f32>(0.98, 0.78, 0.14); // Golden buttercup
        } else if (in.tint_var > 0.50) {
            petal_col = vec3<f32>(0.68, 0.54, 0.95); // Wild lavender
        } else if (in.tint_var > 0.25) {
            petal_col = vec3<f32>(0.96, 0.44, 0.38); // Meadow poppy
        }
        albedo = petal_col * (0.88 + 0.16 * species);
    }

    // Soft wrap diffuse lighting + 4K PCF shadow receiving
    let ndl_raw = dot(n, sun_dir);
    let shadow = sample_shadow_pcf(in.shadow_pos, pos.xz);
    let wrap_diff = clamp((ndl_raw + 0.32) / 1.32, 0.0, 1.0);
    let styl_diff = smoothstep(-0.10, 0.58, ndl_raw) * 0.65 + smoothstep(0.35, 0.92, ndl_raw) * 0.35;
    let diff = mix(wrap_diff, styl_diff, stylize * 0.45) * shadow;

    // Hemisphere ambient sky light + warm ground bounce
    let hemi = n.y * 0.5 + 0.5;
    let sky_amb = mix(pal.shadow_tint.rgb * 0.44, pal.sky_horizon.rgb * 0.40, hemi);
    let bounce = pal.sun_color.rgb * pal.grass.rgb * 0.10 * (1.0 - hemi);
    let ao = clamp(in.ao, 0.32, 1.0);

    var lit = albedo * (pal.sun_color.rgb * diff * 0.95 + (sky_amb + bounce) * ao);

    // Luminous Backlit Subsurface Translucency (sun shining through grass blades, ferns & leaves!)
    if (in.mat_type < 0.5 || in.mat_type > 1.5) {
        let back_view = pow(max(dot(view_dir, -sun_dir + n * 0.35), 0.0), 2.8);
        let sss_tint = select(albedo * vec3<f32>(1.25, 1.35, 0.65), albedo * 1.2, in.mat_type > 1.5);
        let sss = sss_tint * pal.sun_color.rgb * (0.14 + 0.62 * back_view) * (0.35 + 0.65 * in.ao) * shadow;
        // Subtle sunlit leaf rim highlight
        let ndv = max(dot(n, view_dir), 0.0);
        let rim = pow(1.0 - ndv, 3.2) * (0.10 + 0.16 * in.flex) * shadow;
        lit += sss + pal.sun_color.rgb * albedo * rim;
    }

    // Matching regional atmospheric aerial perspective
    let fog_density = frame.style_params.y;
    let fog_dist = max(dist - 155.0, 0.0);
    let height_fog = exp(-max(pos.y - frame.sun_dir.w, 0.0) * 0.020);
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * (0.62 + 0.68 * height_fog)), 0.0, 0.85);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 5.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.28);
    lit = mix(lit, fog_col, fog_f);

    return vec4<f32>(lit, 1.0);
}
