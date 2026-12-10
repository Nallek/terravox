// High-Detail GPU-Instanced Botanical Flora & Tree Shader (v0.7.0):
// - Samples 10-layer 512x512 procedural Botanical Atlas (individual oak/maple/birch/willow leaves,
//   220+ conifer needles, sakura blossoms, palm & fern fronds, woodland berries & fissured tree bark!)
// - Alpha-cutout leaf silhouettes + double-sided backlit subsurface translucency!
// - Real-time wind-swept sway & leaf flutter following live Wind Direction
// - Receives 4096px 8-tap PCF dappled soft shadows + atmospheric perspective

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
@group(0) @binding(2) var shadow_map: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var bot_albedo_alpha: texture_2d_array<f32>;
@group(1) @binding(1) var bot_normal_sss_ao: texture_2d_array<f32>;
@group(1) @binding(2) var bot_sampler: sampler;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) flex: f32,
    @location(2) normal: vec3<f32>,
    @location(3) ao: f32,
    @location(4) color: vec3<f32>,
    @location(5) mat_type: f32, // 0=foliage(pal-tinted), 1=bark, 2=wildflower/preserve-color, 3=birch bark
    @location(6) uv_layer: vec3<f32>, // xy = UV, z = botanical texture layer (-1 = solid procedural geo)
    // Per-instance attributes
    @location(7) inst_pos_scale: vec4<f32>,
    @location(8) inst_rot_tint_kind: vec4<f32>,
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
    @location(7) uv_layer: vec3<f32>,
    @location(8) shadow_pos: vec4<f32>,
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

    let cam_dist = length(frame.camera_pos.xyz - base_pos);
    let dist_fade = 1.0 - smoothstep(max_dist * 0.65, max_dist, cam_dist);

    let sc = base_scale * dist_fade;
    let cy = cos(yaw);
    let sy = sin(yaw);

    let lp = vec3<f32>(in.pos.x * sc, in.pos.y * sc * h_scale, in.pos.z * sc);
    let rot_p = vec3<f32>(lp.x * cy - lp.z * sy, lp.y, lp.x * sy + lp.z * cy);
    let rot_n = normalize(vec3<f32>(
        in.normal.x * cy - in.normal.z * sy,
        in.normal.y,
        in.normal.x * sy + in.normal.z * cy
    ));

    // Real-time wind gust sway + individual sprig leaf flutter!
    let time = frame.camera_pos.w;
    let wind_dir = normalize(frame.env_extra.zw + vec2<f32>(1e-4, 0.0));
    let wind_perp = vec2<f32>(-wind_dir.y, wind_dir.x);

    let gust_phase = dot(base_pos.xz, wind_dir) * 0.13 - time * 1.45 + sin(base_pos.x * 0.05 - base_pos.z * 0.04) * 1.8;
    let gust = 0.55 + 0.45 * sin(gust_phase);
    let flutter = sin(dot(base_pos.xz, wind_dir) * 0.65 - time * 3.2 + tint_var * 6.28318 + lp.y * 1.3 + lp.x * 0.8);
    let sway_amt = in.flex * sc * (0.24 * gust + 0.095 * flutter);
    let cross_sway = in.flex * sc * 0.048 * cos(time * 2.5 + tint_var * 12.0 + lp.z * 1.1);

    let bend_xz = wind_dir * sway_amt + wind_perp * cross_sway;
    let bend_drop = -min(dot(bend_xz, bend_xz) * 0.22, 0.30 * sc);

    let world_pos = base_pos + rot_p + vec3<f32>(bend_xz.x, bend_drop, bend_xz.y);
    let swayed_n = normalize(rot_n + vec3<f32>(bend_xz.x * 0.25, 0.0, bend_xz.y * 0.25));

    var out: VsOut;
    out.world_pos = world_pos;
    out.normal = swayed_n;
    out.color = in.color;
    out.ao = in.ao;
    out.mat_type = in.mat_type;
    out.tint_var = tint_var;
    out.flex = in.flex;
    out.uv_layer = in.uv_layer;

    if (dist_fade <= 0.005) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    } else {
        out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    }
    out.shadow_pos = frame.light_view_proj * vec4<f32>(world_pos + swayed_n * 0.18, 1.0);
    return out;
}

fn sample_shadow_pcf(shadow_pos: vec4<f32>, world_xz: vec2<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    let texel = 1.0 / 4096.0;
    let depth = proj.z - 0.00095;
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
    let layer_f = in.uv_layer.z;
    var tex_rgb = vec3<f32>(1.0);
    var tex_sss = 0.65;
    var tex_ao = 1.0;
    var tex_n_pert = vec2<f32>(0.0);

    if (layer_f >= -0.5) {
        let layer_i = i32(round(layer_f));
        let uv = in.uv_layer.xy;
        let aa = textureSample(bot_albedo_alpha, bot_sampler, uv, layer_i);
        // Razor-sharp alpha cutout for individual oak/maple/birch leaves, conifer needles, blossoms & fronds!
        if (layer_i < 9 && aa.a < 0.42) {
            discard;
        }
        let nsa = textureSample(bot_normal_sss_ao, bot_sampler, uv, layer_i);
        tex_rgb = aa.rgb;
        tex_n_pert = (nsa.rg * 2.0 - vec2<f32>(1.0)) * 0.48;
        tex_sss = nsa.b;
        tex_ao = nsa.a;
    }

    let n_base = normalize(in.normal);
    // Double-sided botanical normal for thin leaves & grass blades
    var n = select(-n_base, n_base, is_front || in.mat_type == 1.0 || in.mat_type >= 2.5);
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t_dir = normalize(cross(up_ref, n));
    let b_dir = cross(n, t_dir);
    n = normalize(n + t_dir * tex_n_pert.x + b_dir * tex_n_pert.y);

    let view_vec = frame.camera_pos.xyz - pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);
    let sun_dir = normalize(frame.sun_dir.xyz);
    let stylize = frame.style_params.x;

    // Rich botanical albedo modulation
    var albedo = in.color;
    if (layer_f >= -0.5 && layer_f < 8.5) {
        // Textured high-detail leaf/needle/blossom/frond sprig!
        let warm_var = vec3<f32>(1.12, 1.05, 0.86);
        let cool_var = vec3<f32>(0.86, 0.98, 0.94);
        let inst_tint = mix(cool_var, warm_var, in.tint_var);
        if (in.mat_type > 1.5 && in.mat_type < 2.5) {
            // Preserve authentic species colors (Sakura pink, Autumn Crimson Maple, Red Berries!)
            albedo = tex_rgb * in.color * mix(vec3<f32>(0.92), vec3<f32>(1.10), in.tint_var);
        } else {
            // Harmonize green foliage subtly with the world palette while keeping rich botanical leaf contrast!
            let pal_shift = mix(vec3<f32>(1.0), pal.grass.rgb * 2.15, 0.20);
            albedo = tex_rgb * in.color * inst_tint * pal_shift;
        }
    } else if (in.mat_type > 0.5 && in.mat_type < 1.5) {
        // High-detail fissured wooden bark
        let bark_tint = mix(vec3<f32>(0.86, 0.84, 0.82), vec3<f32>(1.12, 1.06, 0.98), in.tint_var);
        albedo = in.color * tex_rgb * bark_tint;
    } else if (in.mat_type >= 2.5) {
        // Silver Birch iconic chalk-white peeling bark with horizontal dark lenticels!
        let lenticel = smoothstep(0.68, 0.84, sin(in.uv_layer.y * 42.0 + sin(in.uv_layer.x * 18.0) * 2.2) * 0.5 + 0.5)
            * smoothstep(0.35, 0.72, sin(in.uv_layer.x * 11.0 + in.uv_layer.y * 7.0) * 0.5 + 0.5);
        let dark_base = 1.0 - smoothstep(0.0, 0.22, in.uv_layer.y);
        let birch_col = mix(vec3<f32>(0.90, 0.89, 0.85) * (0.85 + 0.20 * tex_rgb), vec3<f32>(0.16, 0.14, 0.12), clamp(lenticel * 0.82 + dark_base * 0.75, 0.0, 0.92));
        albedo = birch_col;
        tex_sss = 0.0;
    } else if (in.mat_type > 1.5) {
        // Solid 3D botanical petals / berries / mushrooms / lupine flowers (keep authentic color!)
        albedo = in.color * mix(vec3<f32>(0.90), vec3<f32>(1.12), in.tint_var);
    } else {
        // Solid 3D grass blades / reeds / agave leaves
        let pal_lush = mix(pal.moss.rgb, pal.grass.rgb * 1.15, clamp(in.ao * 0.85, 0.0, 1.0));
        let inst_tint = mix(vec3<f32>(0.82, 0.96, 0.88), vec3<f32>(1.16, 1.06, 0.78), in.tint_var);
        albedo = mix(in.color, pal_lush * 1.12, 0.42) * inst_tint;
    }

    // Soft wrap diffuse lighting + 4K PCF shadow receiving
    let ndl_raw = dot(n, sun_dir);
    let shadow = sample_shadow_pcf(in.shadow_pos, pos.xz);
    let wrap_diff = clamp((ndl_raw + 0.34) / 1.34, 0.0, 1.0);
    let styl_diff = smoothstep(-0.08, 0.56, ndl_raw) * 0.64 + smoothstep(0.34, 0.92, ndl_raw) * 0.36;
    let diff = mix(wrap_diff, styl_diff, stylize * 0.38) * shadow;

    let hemi = n.y * 0.5 + 0.5;
    let sky_amb = mix(pal.shadow_tint.rgb * 0.45, pal.sky_horizon.rgb * 0.42, hemi);
    let bounce = pal.sun_color.rgb * pal.grass.rgb * 0.11 * (1.0 - hemi);
    let ao = clamp(in.ao * tex_ao, 0.28, 1.0);

    var lit = albedo * (pal.sun_color.rgb * diff * 0.96 + (sky_amb + bounce) * ao);

    // Luminous Backlit Subsurface Translucency (sun shining right through crisp leaves, sakura petals & grass!)
    if (tex_sss > 0.05 && (in.mat_type < 0.5 || (in.mat_type > 1.5 && in.mat_type < 2.5))) {
        let back_view = pow(max(dot(view_dir, -sun_dir + n * 0.35), 0.0), 2.6);
        let sss_boost = select(albedo * vec3<f32>(1.28, 1.35, 0.72), albedo * vec3<f32>(1.25, 1.15, 1.12), in.mat_type > 1.5);
        let sss = sss_boost * pal.sun_color.rgb * (0.14 + 0.65 * back_view) * tex_sss * (0.38 + 0.62 * ao) * shadow;
        let ndv = max(dot(n, view_dir), 0.0);
        let rim = pow(1.0 - ndv, 3.0) * (0.10 + 0.14 * in.flex) * shadow;
        // Subtle glossy leaf cuticle sheen!
        let half_v = normalize(sun_dir + view_dir);
        let leaf_spec = pow(max(dot(n, half_v), 0.0), 28.0) * 0.14 * shadow;
        lit += sss + pal.sun_color.rgb * (albedo * rim + vec3<f32>(leaf_spec));
    }

    // Matching regional atmospheric aerial perspective (crystal-clear up to 16km+ worlds!)
    let v_scale = max(frame.world_info.w, 1.0);
    let fog_density = frame.style_params.y / v_scale;
    let fog_dist = max(dist - 190.0 * v_scale, 0.0);
    let height_fog = exp(-max(pos.y - frame.sun_dir.w, 0.0) * (0.022 / v_scale));
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * (0.58 + 0.62 * height_fog)), 0.0, 0.78);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 5.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.28);
    lit = mix(lit, fog_col, fog_f);

    return vec4<f32>(lit, 1.0);
}
