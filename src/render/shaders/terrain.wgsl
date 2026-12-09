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

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) ao: f32,
    @location(2) normal: vec3<f32>,
    @location(3) wetness: f32,
    @location(4) mat_a: vec4<f32>, // [Grass, Rock, Snow, Sand]
    @location(5) mat_b: vec4<f32>, // [Dirt, Moss, Basalt, flow_wear]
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
    // Normal-offset shadow coordinate to eliminate acne cleanly
    let shadow_world = in.position + out.normal * 0.55;
    out.shadow_pos = frame.light_view_proj * vec4<f32>(shadow_world, 1.0);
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

fn fbm2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v += a * vnoise(q);
        q = mat2x2<f32>(0.8, 0.6, -0.6, 0.8) * q * 2.07;
        a *= 0.5;
    }
    return v;
}

// Triplanar procedural detail (zero UV stretch on vertical cliffs, arches & overhangs!)
fn triplanar_fbm(p: vec3<f32>, n: vec3<f32>, scale: f32) -> f32 {
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);
    let xy = fbm2(p.xy * scale);
    let yz = fbm2(p.yz * scale);
    let xz = fbm2(p.xz * scale);
    return yz * w.x + xz * w.y + xy * w.z;
}

fn sample_shadow_pcf(shadow_pos: vec4<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    let texel = 1.0 / 2048.0;
    let bias = 0.0012;
    let depth = proj.z - bias;

    var sum = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            sum += textureSampleCompareLevel(
                shadow_map,
                shadow_sampler,
                uv + vec2<f32>(f32(x), f32(y)) * texel * 1.45,
                depth
            );
        }
    }
    return sum / 9.0;
}

// Animated underwater caustics pattern
fn caustics(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 0.24 + vec2<f32>(t * 0.35, t * 0.22);
    let p2 = xz * 0.31 - vec2<f32>(t * 0.28, -t * 0.31);
    let n1 = abs(vnoise(p1) * 2.0 - 1.0);
    let n2 = abs(vnoise(p2) * 2.0 - 1.0);
    let c = pow(1.0 - min(n1, n2), 3.2);
    return clamp(c, 0.0, 1.0);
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
    let stylize = frame.style_params.x;

    // Normalize material weights
    var w_grass = in.mat_a.x;
    var w_rock = in.mat_a.y;
    var w_snow = in.mat_a.z;
    var w_sand = in.mat_a.w;
    var w_dirt = in.mat_b.x;
    var w_moss = in.mat_b.y;
    var w_basalt = in.mat_b.z;
    let flow_wear = clamp(in.mat_b.w, 0.0, 1.0);

    // High-detail slope & triplanar micro-variation
    let macro_var = fbm2(pos.xz * 0.045);
    let micro_detail = triplanar_fbm(pos, base_n, 0.28);
    let fine_grain = triplanar_fbm(pos + vec3<f32>(17.3, 4.1, 9.2), base_n, 0.95);

    // Enhance rock visibility automatically on steep cliffs & overhangs for crisp geological readability
    let cliff_steep = smoothstep(0.68, 0.38, base_n.y);
    let grass_to_rock = w_grass * cliff_steep * 0.85;
    w_grass -= grass_to_rock;
    w_rock += grass_to_rock;

    let snow_to_rock = w_snow * smoothstep(0.55, 0.28, base_n.y) * 0.78;
    w_snow -= snow_to_rock;
    w_rock += snow_to_rock;

    let total_w = max(w_grass + w_rock + w_snow + w_sand + w_dirt + w_moss + w_basalt, 1e-4);
    w_grass /= total_w;
    w_rock /= total_w;
    w_snow /= total_w;
    w_sand /= total_w;
    w_dirt /= total_w;
    w_moss /= total_w;
    w_basalt /= total_w;

    // Procedural stylized material shading per layer
    // 1. Grass: painterly warm/cool sunlit meadow patches + blade texture
    let grass_warm = pal.grass.rgb * vec3<f32>(1.24, 1.15, 0.78);
    let grass_cool = pal.grass.rgb * vec3<f32>(0.76, 0.92, 0.88);
    let col_grass = mix(grass_cool, grass_warm, smoothstep(0.3, 0.75, macro_var))
        * (0.86 + 0.26 * fine_grain);

    // 2. Rock: subtle organic geological strata + chiseled angular stone facets
    let strata_warp = macro_var * 3.8 + micro_detail * 1.9;
    let strata_fine = sin(pos.y * 0.55 + strata_warp) * 0.5 + 0.5;
    let strata_micro = sin(pos.y * 1.65 + strata_warp * 1.4) * 0.5 + 0.5;
    let strata_band = strata_fine * 0.55 + strata_micro * 0.45;
    let rock_dark = pal.rock.rgb * vec3<f32>(0.68, 0.70, 0.76);
    let rock_light = pal.rock.rgb * vec3<f32>(1.20, 1.16, 1.10);
    let col_rock = mix(rock_dark, rock_light, strata_band * 0.42 + micro_detail * 0.58)
        * (0.80 + 0.38 * fine_grain);

    // 3. Snow: crisp alpine snow with subtle cool glacial tint in micro-hollows
    let col_snow = mix(pal.snow.rgb * vec3<f32>(0.84, 0.91, 1.02), pal.snow.rgb * 1.06, micro_detail);

    // 4. Sand: warm rippled beach/riverbed sand
    let sand_ripple = sin(pos.x * 1.4 + pos.z * 1.1 + micro_detail * 4.0) * 0.5 + 0.5;
    let col_sand = pal.sand.rgb * (0.88 + 0.16 * sand_ripple + 0.10 * fine_grain);

    // 5. Dirt / Eroded Talus
    let col_dirt = pal.dirt.rgb * (0.78 + 0.40 * micro_detail);

    // 6. Moss: deep lush emerald bank moss
    let col_moss = pal.moss.rgb * (0.80 + 0.36 * fine_grain);

    // 7. Basalt: dark hexagonal/fractured volcanic stone
    let col_basalt = pal.basalt.rgb * (0.72 + 0.52 * fine_grain);

    var albedo = col_grass * w_grass
        + col_rock * w_rock
        + col_snow * w_snow
        + col_sand * w_sand
        + col_dirt * w_dirt
        + col_moss * w_moss
        + col_basalt * w_basalt;

    // Flow-wear river channel darkening & pebble sheen
    let wear_tint = mix(pal.dirt.rgb * 0.65, pal.rock.rgb * 0.55, 0.5);
    albedo = mix(albedo, wear_tint, flow_wear * 0.52);

    // Wetness darkening along shorelines & active rivers
    let wet = clamp(in.wetness, 0.0, 1.0);
    albedo *= mix(1.0, 0.56, wet * 0.85);

    // Perturb shading normal subtly using procedural micro-relief for high-detail crispness
    let bump_eps = 0.18;
    let gx = triplanar_fbm(pos + vec3<f32>(bump_eps, 0.0, 0.0), base_n, 0.55)
        - triplanar_fbm(pos - vec3<f32>(bump_eps, 0.0, 0.0), base_n, 0.55);
    let gy = triplanar_fbm(pos + vec3<f32>(0.0, bump_eps, 0.0), base_n, 0.55)
        - triplanar_fbm(pos - vec3<f32>(0.0, bump_eps, 0.0), base_n, 0.55);
    let gz = triplanar_fbm(pos + vec3<f32>(0.0, 0.0, bump_eps), base_n, 0.55)
        - triplanar_fbm(pos - vec3<f32>(0.0, 0.0, bump_eps), base_n, 0.55);
    let bump_strength = mix(0.65, 1.45, w_rock + w_basalt + w_dirt * 0.5);
    let n = normalize(base_n - vec3<f32>(gx, gy, gz) * bump_strength * 0.55);

    // Lighting: Directional Sun + PCF Soft Shadows + Stylized-PBR shading ramp
    let ndl_raw = dot(n, sun_dir);
    let shadow = sample_shadow_pcf(in.shadow_pos);

    // Blend smoothly between crisp PBR diffuse and painterly stylized stepped wrap-lighting
    let pbr_diff = max(ndl_raw, 0.0);
    let styl_diff = smoothstep(-0.04, 0.48, ndl_raw) * 0.68 + smoothstep(0.42, 0.90, ndl_raw) * 0.32;
    let diff = mix(pbr_diff, styl_diff, stylize * 0.58) * shadow;

    // Hemisphere Sky/Ground Ambient + Cool Cobalt Shadow Fill
    let hemi = n.y * 0.5 + 0.5;
    let sky_amb = mix(pal.shadow_tint.rgb * 0.48, pal.sky_horizon.rgb * 0.36, hemi);
    let bounce_sun = max(dot(n, -sun_dir), 0.0) * pal.sky_horizon.rgb * 0.10;
    let ao = pow(clamp(in.ao, 0.14, 1.0), 1.35);

    var lit = albedo * (pal.sun_color.rgb * diff * 0.92 + (sky_amb + bounce_sun) * ao);

    // Subtle specular sheen on wet stone/sand, snow sparkle, and stylized cliff rim-light
    let half_v = normalize(sun_dir + view_dir);
    let ndh = max(dot(n, half_v), 0.0);
    let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.6);

    let wet_spec = pow(ndh, 52.0) * wet * 0.75 * shadow;
    let snow_sparkle = pow(ndh, 36.0) * w_snow * (0.25 + 0.55 * smoothstep(0.62, 0.85, fine_grain)) * shadow;
    let cliff_rim = fresnel * smoothstep(0.1, 0.7, ndl_raw + 0.35) * (0.14 + 0.16 * stylize) * ao;
    lit += pal.sun_color.rgb * (wet_spec + snow_sparkle) + pal.sky_horizon.rgb * cliff_rim;

    // Underwater caustics projected onto submerged terrain
    if (pos.y < sea_level) {
        let sub_depth = sea_level - pos.y;
        let c_fade = exp(-sub_depth * 0.14) * smoothstep(0.0, 0.4, sub_depth);
        let c_pat = caustics(pos.xz, time);
        lit += pal.sun_color.rgb * pal.water_shallow.rgb * c_pat * c_fade * (0.55 + 0.45 * shadow) * max(n.y, 0.1);
    }

    // Atmospheric aerial perspective fog (keep hero terrain crisp, fade gently toward horizon)
    let fog_density = frame.style_params.y;
    let fog_dist = max(dist - 140.0, 0.0);
    let height_fog = exp(-max(pos.y - sea_level, 0.0) * 0.022);
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * (0.65 + 0.65 * height_fog)), 0.0, 0.85);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 6.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.25);
    lit = mix(lit, fog_col, fog_f);

    // =========================================================================
    // Crisp World-Space Studio Overlays (Region Selector, Sculpt Brush, Springs)
    // =========================================================================
    // 1. Optional subtle voxel/chunk grid overlay
    if (frame.region_extra.w > 0.5) {
        let g16 = abs(fract(pos.xz / 16.0 + 0.5) - 0.5);
        let line = 1.0 - smoothstep(0.0, 0.018, min(g16.x, g16.y));
        lit = mix(lit, vec3<f32>(0.95, 0.98, 1.0), line * 0.22);
    }

    // 2. Region Selection Overlay ("Select region & regenerate")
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

        // Soft translucent interior highlight
        if (d < 1.0) {
            let fill_m = select(0.10, 0.16, d < inner);
            lit = mix(lit, vec3<f32>(0.18, 0.88, 1.0), fill_m);
        }
        // Crisp glowing outer boundary ring
        let outer_ring = 1.0 - smoothstep(0.0, 0.032, abs(d - 1.0));
        // Dashed inner feather boundary ring
        let angle = atan2(nz, nx);
        let dash = step(0.0, sin(angle * 20.0 + time * 2.2));
        let inner_ring = (1.0 - smoothstep(0.0, 0.022, abs(d - inner))) * dash;

        lit = mix(lit, vec3<f32>(0.25, 0.96, 1.0) * 1.4, outer_ring * 0.92);
        lit = mix(lit, vec3<f32>(1.0, 0.82, 0.30) * 1.2, inner_ring * 0.72);
    }

    // 3. Sculpt Brush / Hover Cursor Ring
    if (frame.cursor_ring.w > 0.1) {
        let d_cur = length(pos - frame.cursor_ring.xyz);
        let r_cur = frame.cursor_ring.w;
        let ring = 1.0 - smoothstep(0.0, max(0.35, r_cur * 0.045), abs(d_cur - r_cur));
        let dot_c = 1.0 - smoothstep(0.0, 0.65, d_cur);
        lit = mix(lit, vec3<f32>(1.0, 0.78, 0.25) * 1.4, ring * 0.85);
        lit = mix(lit, vec3<f32>(1.0, 0.98, 0.90) * 1.5, dot_c * 0.9);
    }

    // 4. Water Spring Markers
    for (var s = 0; s < 8; s = s + 1) {
        let sp = frame.spring_markers[s];
        if (sp.w > 0.5) {
            let d_sp = length(pos.xz - sp.xz);
            let pulse = 2.8 + sin(time * 4.0 + f32(s)) * 0.55;
            let ring_sp = 1.0 - smoothstep(0.0, 0.45, abs(d_sp - pulse));
            let core_sp = 1.0 - smoothstep(0.0, 1.2, d_sp);
            lit = mix(lit, vec3<f32>(0.20, 0.92, 1.0) * 1.5, clamp(ring_sp * 0.8 + core_sp * 0.9, 0.0, 1.0));
        }
    }

    return vec4<f32>(lit, 1.0);
}
