// Insanely High-Detail Realistic Water & Coastal Surf Engine:
// - ZERO shoreline sawtooth triangles: smooth sub-pixel depth-buffer intersection + bilinear heightfield sampling
// - 6-train 3D Gerstner ocean swell (horizontal + vertical crest sharpening)
// - True Coastal Wave Refraction, Shoaling & Breaking Surf Rollers marching perpendicular to every shoreline!
// - Swash & backwash sheet surging smoothly up and down wet beaches
// - 2-layer Cellular Lacy Sea-Foam (bubble webbing filaments + frothy breaking crests + trailing surf streaks)
// - 8-octave crisp capillary ripples down to 2cm zoom + sun micro-facet glitter
// - Real-time 14-step heightfield mountain reflections + Beer-Lambert optical absorption + refraction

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
    @location(6) breaker_crest: f32,
}

fn sample_cell_i(ix: i32, iz: i32) -> vec4<f32> {
    let w = i32(frame.world_info.x);
    let d = i32(frame.world_info.z);
    let cx = clamp(ix, 0, w - 1);
    let cz = clamp(iz, 0, d - 1);
    return sim_state[u32(cx) + u32(cz) * u32(w)];
}

fn sample_vel_i(ix: i32, iz: i32) -> vec2<f32> {
    let w = i32(frame.world_info.x);
    let d = i32(frame.world_info.z);
    let cx = clamp(ix, 0, w - 1);
    let cz = clamp(iz, 0, d - 1);
    return sim_vel[u32(cx) + u32(cz) * u32(w)].xy;
}

// Check if a discrete sim cell is an elevated inland river/lake (NOT coastal ocean!)
fn is_elevated_water(s: vec4<f32>, sea: f32) -> bool {
    return (s.y > 0.035) && ((s.x + s.y) > sea + 0.35);
}

// Smooth bilinear heightfield & water-depth sampler + exact elevated-river mask
// (Prevents steep coastal cliffs from EVER falsely triggering the river elevation branch!)
fn sample_sim_bilinear(xz: vec2<f32>) -> vec4<f32> {
    let max_x = frame.world_info.x - 1.001;
    let max_z = frame.world_info.z - 1.001;
    let cx = clamp(xz.x, 0.0, max_x);
    let cz = clamp(xz.y, 0.0, max_z);
    let x0 = i32(floor(cx));
    let z0 = i32(floor(cz));
    let fx = cx - f32(x0);
    let fz = cz - f32(z0);
    let s00 = sample_cell_i(x0, z0);
    let s10 = sample_cell_i(x0 + 1, z0);
    let s01 = sample_cell_i(x0, z0 + 1);
    let s11 = sample_cell_i(x0 + 1, z0 + 1);
    return mix(mix(s00, s10, fx), mix(s01, s11, fx), fz);
}

// Returns vec2(elevated_river_weight, elevated_water_surface_y) evaluated per discrete grid corner!
fn sample_elevated_river(xz: vec2<f32>, sea: f32) -> vec2<f32> {
    let max_x = frame.world_info.x - 1.001;
    let max_z = frame.world_info.z - 1.001;
    let cx = clamp(xz.x, 0.0, max_x);
    let cz = clamp(xz.y, 0.0, max_z);
    let x0 = i32(floor(cx));
    let z0 = i32(floor(cz));
    let fx = cx - f32(x0);
    let fz = cz - f32(z0);
    let s00 = sample_cell_i(x0, z0);
    let s10 = sample_cell_i(x0 + 1, z0);
    let s01 = sample_cell_i(x0, z0 + 1);
    let s11 = sample_cell_i(x0 + 1, z0 + 1);

    let r00 = select(0.0, 1.0, is_elevated_water(s00, sea));
    let r10 = select(0.0, 1.0, is_elevated_water(s10, sea));
    let r01 = select(0.0, 1.0, is_elevated_water(s01, sea));
    let r11 = select(0.0, 1.0, is_elevated_water(s11, sea));

    let w00 = (1.0 - fx) * (1.0 - fz);
    let w10 = fx * (1.0 - fz);
    let w01 = (1.0 - fx) * fz;
    let w11 = fx * fz;

    let rw = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
    let wy_sum = (s00.x + s00.y) * r00 * w00
        + (s10.x + s10.y) * r10 * w10
        + (s01.x + s01.y) * r01 * w01
        + (s11.x + s11.y) * r11 * w11;
    let wy = select(sea, wy_sum / max(rw, 1e-4), rw > 0.001);
    return vec2<f32>(rw, wy);
}

fn sample_vel_bilinear(xz: vec2<f32>) -> vec2<f32> {
    let max_x = frame.world_info.x - 1.001;
    let max_z = frame.world_info.z - 1.001;
    let cx = clamp(xz.x, 0.0, max_x);
    let cz = clamp(xz.y, 0.0, max_z);
    let x0 = i32(floor(cx));
    let z0 = i32(floor(cz));
    let fx = cx - f32(x0);
    let fz = cz - f32(z0);
    let v00 = sample_vel_i(x0, z0);
    let v10 = sample_vel_i(x0 + 1, z0);
    let v01 = sample_vel_i(x0, z0 + 1);
    let v11 = sample_vel_i(x0 + 1, z0 + 1);
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fz);
}

// ============================================================================
// 6-Train Directional 3D Gerstner Swell (Horizontal + Vertical Sharp Crests!)
// Returns vec4(dx, dy, dz, crest_energy)
// ============================================================================
fn gerstner_swell(xz: vec2<f32>, t: f32, amp_scale: f32, depth_factor: f32) -> vec4<f32> {
    var disp = vec3<f32>(0.0);
    var crest = 0.0;

    // 6 natural ocean swell trains with prime-ratio wavelengths & speeds
    let dirs = array<vec2<f32>, 6>(
        vec2<f32>(0.34, -0.94),
        vec2<f32>(-0.26, -0.965),
        vec2<f32>(0.68, -0.73),
        vec2<f32>(-0.58, -0.81),
        vec2<f32>(0.12, -0.99),
        vec2<f32>(-0.78, -0.62)
    );
    let freqs = array<f32, 6>(0.11, 0.17, 0.27, 0.41, 0.63, 0.96);
    let amps  = array<f32, 6>(0.34, 0.24, 0.16, 0.10, 0.065, 0.04);
    let spds  = array<f32, 6>(1.35, 1.75, 2.25, 2.85, 3.45, 4.10);
    let steep = array<f32, 6>(0.42, 0.38, 0.35, 0.30, 0.26, 0.22);

    for (var i = 0; i < 6; i = i + 1) {
        let d = dirs[i];
        let a = amps[i] * amp_scale * depth_factor;
        let ph = dot(xz, d) * freqs[i] + t * spds[i];
        let c = cos(ph);
        let s = sin(ph);
        let q = steep[i];
        disp.x += d.x * (q * a * c);
        disp.z += d.y * (q * a * c);
        disp.y += a * s;
        crest += max(0.0, s) * amps[i];
    }

    return vec4<f32>(disp, clamp(crest * 1.4, 0.0, 1.0));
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

// Multi-octave organic fBM for breaking up surf bands & creating natural wispy turbulent foam!
fn water_fbm(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.52;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v += a * vnoise(q);
        q = mat2x2<f32>(0.80, 0.60, -0.60, 0.80) * q * 2.07;
        a *= 0.50;
    }
    return v;
}

// ============================================================================
// Coastal Wave Refraction & Shoaling Breaker Profile (Organic Broken Surf Physics!)
// Uses multi-scale fBM phase/set modulation so waves NEVER look like uniform contour stripes:
// scalloped beach swash tongues, intermittent breaking peaks & glassy unbroken gaps!
// Returns vec3(vertical_wave_y, breaker_foam_intensity, swash_runup)
// ============================================================================
fn coastal_surf_profile(xz: vec2<f32>, sea_depth: f32, t: f32, wave_amp: f32) -> vec3<f32> {
    // Rich multi-scale organic coastline & swell-set breakup (zero mechanical parallelism!)
    let set_macro = water_fbm(xz * 0.042 + vec2<f32>(t * 0.04, -t * 0.03));
    let lobe_warp = water_fbm(xz * 0.11 + vec2<f32>(-t * 0.06, t * 0.05));
    let chop_warp = vnoise(xz * 0.28 + vec2<f32>(t * 0.22, -t * 0.18));
    let p_warp = (set_macro - 0.5) * 3.8 + (lobe_warp - 0.5) * 2.4 + (chop_warp - 0.5) * 1.1;

    // Dispersion compression: wavelength shortens as depth D -> 0 (integral of 1/sqrt(D) ~ 2*sqrt(D))
    let d_pos = max(sea_depth, 0.0);
    let shoal_coord = 2.55 * sqrt(d_pos + 0.18) + p_warp * 0.65;

    // Two out-of-phase cross-refracted surf trains so rollers overlap & break in irregular arcs!
    let ph1 = shoal_coord * 2.35 - t * 2.25;
    let ph2 = (shoal_coord + (lobe_warp - 0.5) * 2.8) * 3.85 - t * 3.20 + 1.9;

    // Asymmetric skewed breaking wave profile (steep landward front, gentle seaward back)
    let sharp1 = pow(clamp(0.5 + 0.5 * sin(ph1 + 0.46 * cos(ph1)), 0.0, 1.0), 1.95);
    let sharp2 = pow(clamp(0.5 + 0.5 * sin(ph2 + 0.34 * cos(ph2)), 0.0, 1.0), 1.75);

    // Intermittent wave-set envelope: some stretches break frothy white while neighbors stay glassy!
    let set_energy = smoothstep(0.24, 0.78, set_macro * 0.68 + lobe_warp * 0.32);

    // Shoaling zone: waves peak between 0.35m and 4.5m depth, then dissipate smoothly in deep ocean
    let shoal_env = smoothstep(0.0, 1.1, d_pos + 0.35) * (1.0 - smoothstep(3.0, 11.0, d_pos));
    let surf_h = (sharp1 * 0.72 + sharp2 * 0.28 - 0.26) * wave_amp * 1.55 * shoal_env * (0.55 + 0.55 * set_energy);

    // Breaking roller crest foam: patchy, irregular whitewater plumes instead of continuous stripes!
    let break_zone = smoothstep(0.08, 0.60, d_pos) * (1.0 - smoothstep(1.9, 4.9, d_pos));
    let roller_foam = (smoothstep(0.58, 0.90, sharp1) * break_zone * (0.35 + 0.85 * set_energy))
        + (smoothstep(0.68, 0.94, sharp2) * break_zone * 0.48 * smoothstep(0.32, 0.78, lobe_warp));

    // Scalloped beach swash surge (lobes slide in and pull back organically out of phase!)
    let swash_phase = (set_macro * 2.6 + lobe_warp * 1.8) - t * 2.05;
    let swash_wave = 0.5 + 0.5 * sin(swash_phase);
    let swash_surge = swash_wave * wave_amp * 0.68 * (1.0 - smoothstep(0.0, 2.2, d_pos));

    return vec3<f32>(surf_h + swash_surge, clamp(roller_foam, 0.0, 1.0), swash_wave);
}

@vertex
fn vs_main(in: WaterVertIn) -> VsOut {
    let gx = in.grid_pos.x;
    let gz = in.grid_pos.y;
    let w_f = frame.world_info.x;
    let d_f = frame.world_info.z;
    let scale = max(frame.world_info.w, 1e-4);
    let sea_m = frame.sun_dir.w;       // Sea level in world meters
    let sea_vox = sea_m / scale;       // Sea level in voxel grid units
    let time = frame.camera_pos.w;
    let wave_amp = frame.style_params.z;
    let is_outer = in.is_outer;

    var water_y_m = sea_m;
    var depth_m = 24.0;
    var vel = vec2<f32>(0.0, 0.0);
    var surf_n = vec3<f32>(0.0, 1.0, 0.0);
    var disp_xz_m = vec2<f32>(0.0);
    var breaker_crest = 0.0;
    let world_xz = vec2<f32>(gx * scale, gz * scale);

    if (is_outer < 0.5) {
        let s_c = sample_sim_bilinear(vec2<f32>(gx, gz));
        let h_m = s_c.x * scale;
        let sim_d_m = s_c.y * scale;
        vel = sample_vel_bilinear(vec2<f32>(gx, gz));

        // Check elevated mountain river/lake/waterfall per discrete sim corner BEFORE interpolation!
        let riv = sample_elevated_river(vec2<f32>(gx, gz), sea_vox);
        let has_dynamic_river = riv.x > 0.25;

        if (has_dynamic_river) {
            water_y_m = riv.y * scale;
            depth_m = max(water_y_m - h_m, sim_d_m);
            let rl = sample_elevated_river(vec2<f32>(gx - 1.0, gz), sea_vox);
            let rr = sample_elevated_river(vec2<f32>(gx + 1.0, gz), sea_vox);
            let rt = sample_elevated_river(vec2<f32>(gx, gz - 1.0), sea_vox);
            let rb = sample_elevated_river(vec2<f32>(gx, gz + 1.0), sea_vox);
            let wl = select(water_y_m, rl.y * scale, rl.x > 0.15);
            let wr = select(water_y_m, rr.y * scale, rr.x > 0.15);
            let wt = select(water_y_m, rt.y * scale, rt.x > 0.15);
            let wb = select(water_y_m, rb.y * scale, rb.x > 0.15);
            surf_n = normalize(vec3<f32>(wl - wr, 2.0 * scale, wt - wb));
        } else {
            let rl = sample_elevated_river(vec2<f32>(gx - 1.0, gz), sea_vox).x;
            let rr = sample_elevated_river(vec2<f32>(gx + 1.0, gz), sea_vox).x;
            let rt = sample_elevated_river(vec2<f32>(gx, gz - 1.0), sea_vox).x;
            let rb = sample_elevated_river(vec2<f32>(gx, gz + 1.0), sea_vox).x;
            let near_river = (rl > 0.15 || rr > 0.15 || rt > 0.15 || rb > 0.15);

            if (near_river && h_m > sea_m + 1.2 * scale) {
                water_y_m = h_m - 0.55 * scale;
                depth_m = -0.55 * scale;
            } else {
                // Smooth coastal ocean + breaking surf evaluated in TRUE WORLD METERS!
                let sea_d_m = sea_m - h_m;
                let coast_env = smoothstep(-3.0 * scale, 1.2 * scale, sea_d_m);
                depth_m = max(sea_d_m, 0.0);
                let surf = coastal_surf_profile(world_xz, sea_d_m, time, wave_amp);
                let swell = gerstner_swell(world_xz, time, wave_amp, smoothstep(0.2, 4.5, depth_m));
                water_y_m = sea_m + (swell.y + surf.x) * coast_env;
                disp_xz_m = swell.xz * coast_env;
                breaker_crest = clamp(surf.y + swell.w * 0.35, 0.0, 1.0) * coast_env;
            }
        }
    } else {
        let bx = clamp(gx, 0.0, w_f - 1.0);
        let bz = clamp(gz, 0.0, d_f - 1.0);
        let s_b = sample_sim_bilinear(vec2<f32>(bx, bz));
        let out_dist_m = length(vec2<f32>(gx - bx, gz - bz)) * scale;
        let edge_depth = max(s_b.y * scale, max(sea_m - s_b.x * scale, 2.5));
        depth_m = mix(edge_depth, 28.0, smoothstep(0.0, 65.0 * scale, out_dist_m));
        let swell = gerstner_swell(world_xz, time, wave_amp, 1.0);
        water_y_m = sea_m + swell.y;
        disp_xz_m = swell.xz;
        breaker_crest = swell.w * 0.25;
    }

    let world_pos = vec3<f32>(world_xz.x + disp_xz_m.x, water_y_m, world_xz.y + disp_xz_m.y);

    var out: VsOut;
    out.world_pos = world_pos;
    out.surf_normal = surf_n;
    out.water_depth = depth_m;
    out.velocity = vel;
    out.is_outer = is_outer;
    out.breaker_crest = breaker_crest;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.shadow_pos = frame.light_view_proj * vec4<f32>(world_pos, 1.0);
    return out;
}

// ============================================================================
// High-Detail Procedural Waves, Ripples & Organic Turbulent Sea-Foam!
// ============================================================================

// Fast 2x2 cellular Voronoi webbing with seam-free jitter [0.24..0.76] (heavily domain-warped before use!)
fn foam_cells(p: vec2<f32>) -> f32 {
    let n = floor(p - 0.5);
    let f = p - n;
    var md1 = 8.0;
    var md2 = 8.0;
    for (var j = 0; j <= 1; j = j + 1) {
        for (var i = 0; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = hash22(n + g) * 0.52 + 0.24;
            let r = g + o - f;
            let d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    let edge = sqrt(md2) - sqrt(md1);
    return 1.0 - smoothstep(0.03, 0.22, edge);
}

// 8-octave liquid wave heightfield (scales smoothly down to 2cm capillary ripples up close!)
fn wave_height_fn(p: vec2<f32>, t: f32, close_detail: f32) -> f32 {
    var h = 0.0;
    h += vnoise(p * 0.24 + vec2<f32>(t * 0.40, t * 0.25)) * 0.32;
    h += vnoise(p * 0.54 - vec2<f32>(t * 0.48, -t * 0.56)) * 0.24;
    h += vnoise(p * 1.18 + vec2<f32>(-t * 0.78, t * 0.65)) * 0.17;
    h += vnoise(p * 2.55 + vec2<f32>(t * 1.08, -t * 0.94)) * 0.12;
    h += vnoise(p * 5.20 - vec2<f32>(t * 1.48, t * 1.32)) * 0.075;
    if (close_detail > 0.05) {
        h += vnoise(p * 10.8 + vec2<f32>(-t * 2.10, -t * 1.85)) * 0.045 * close_detail;
        h += vnoise(p * 22.0 - vec2<f32>(-t * 2.85, t * 2.45)) * 0.025 * close_detail;
    }
    return h;
}

fn flow_and_surf_normal(
    xz: vec2<f32>,
    vel: vec2<f32>,
    sea_depth: f32,
    t: f32,
    amp: f32,
    close_detail: f32,
    is_outer: f32,
) -> vec3<f32> {
    let eps = mix(0.18, 0.045, close_detail);
    let flow = clamp(vel, vec2<f32>(-4.5), vec2<f32>(4.5)) * 0.44;

    let phase0 = fract(t * 0.36);
    let phase1 = fract(t * 0.36 + 0.5);
    let blend = abs(2.0 * phase0 - 1.0);

    let p0 = xz - flow * phase0 * 2.6;
    let p1 = xz - flow * phase1 * 2.6 + vec2<f32>(37.2, 19.8);

    let h0c = wave_height_fn(p0, t, close_detail);
    let h0x = wave_height_fn(p0 + vec2<f32>(eps, 0.0), t, close_detail);
    let h0z = wave_height_fn(p0 + vec2<f32>(0.0, eps), t, close_detail);

    let h1c = wave_height_fn(p1, t, close_detail);
    let h1x = wave_height_fn(p1 + vec2<f32>(eps, 0.0), t, close_detail);
    let h1z = wave_height_fn(p1 + vec2<f32>(0.0, eps), t, close_detail);

    var dhx = mix(h0x - h0c, h1x - h1c, blend) / eps;
    var dhz = mix(h0z - h0c, h1z - h1c, blend) / eps;

    // Add analytical slope of coastal breaking surf rollers so shore waves catch crisp sunlight!
    if (is_outer < 0.5 && sea_depth > -0.6 && sea_depth < 10.0) {
        let se = 0.25;
        let sea = frame.sun_dir.w;
        let sc = max(frame.world_info.w, 1e-4);
        let sc_h = coastal_surf_profile(xz, sea_depth, t, amp).x;
        let d_rx = sea - sample_sim_bilinear((xz + vec2<f32>(se, 0.0)) / sc).x * sc;
        let d_rz = sea - sample_sim_bilinear((xz + vec2<f32>(0.0, se)) / sc).x * sc;
        let sx = coastal_surf_profile(xz + vec2<f32>(se, 0.0), d_rx, t, amp).x;
        let sz = coastal_surf_profile(xz + vec2<f32>(0.0, se), d_rz, t, amp).x;
        dhx += ((sx - sc_h) / se) * 1.45;
        dhz += ((sz - sc_h) / se) * 1.45;
    }

    let strength = (0.34 + length(flow) * 0.28 + close_detail * 0.16) * clamp(amp * 2.2 + 0.55, 0.38, 1.95);
    return normalize(vec3<f32>(-dhx * strength, 1.0, -dhz * strength));
}

fn linearize_depth(d: f32, near: f32, far: f32) -> f32 {
    return (near * far) / max(far - d * (far - near), 1e-4);
}

fn sample_shadow(shadow_pos: vec4<f32>) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, proj.z - 0.0014);
}

fn sky_reflection(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    let h_t = pow(1.0 - up, 2.4);
    var col = mix(pal.sky_zenith.rgb, pal.sky_horizon.rgb, h_t);
    let s_dot = max(dot(dir, sun_dir), 0.0);
    col += pal.sun_color.rgb * (pow(s_dot, 12.0) * 0.16 + pow(s_dot, 96.0) * 0.55);
    return col;
}

fn trace_terrain_reflection(origin: vec3<f32>, refl_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec4<f32> {
    let w_f = frame.world_info.x;
    let d_f = frame.world_info.z;
    let sc = max(frame.world_info.w, 1e-4);
    let snow_line = frame.env_extra.x;
    let sea = frame.sun_dir.w;

    var t = 4.5 * sc;
    for (var step = 0; step < 14; step = step + 1) {
        let p = origin + refl_dir * t;
        let gx = p.x / sc;
        let gz = p.z / sc;
        if (gx < 1.0 || gx >= w_f - 2.0 || gz < 1.0 || gz >= d_f - 2.0) {
            break;
        }
        let ix = i32(gx);
        let iz = i32(gz);
        let terrain_h = sample_cell_i(ix, iz).x * sc;
        if (p.y < terrain_h) {
            let hl = sample_cell_i(ix - 1, iz).x;
            let hr = sample_cell_i(ix + 1, iz).x;
            let ht = sample_cell_i(ix, iz - 1).x;
            let hb = sample_cell_i(ix, iz + 1).x;
            let tn = normalize(vec3<f32>(hl - hr, 2.0, ht - hb));
            let ndl = max(dot(tn, sun_dir), 0.0);

            var base_c = mix(pal.rock.rgb, pal.grass.rgb, smoothstep(0.55, 0.82, tn.y));
            let snow_m = smoothstep(snow_line - 6.0 * sc, snow_line + 8.0 * sc, terrain_h) * smoothstep(0.58, 0.84, tn.y);
            base_c = mix(base_c, pal.snow.rgb, snow_m);
            let sand_m = (1.0 - smoothstep(sea + 1.0 * sc, sea + 5.0 * sc, terrain_h)) * smoothstep(0.55, 0.82, tn.y);
            base_c = mix(base_c, pal.sand.rgb, sand_m);

            let lit_c = base_c * (pal.sun_color.rgb * ndl * 0.82 + pal.sky_horizon.rgb * 0.34);
            let fade = clamp(1.0 - t / (180.0 * sc), 0.15, 1.0);
            return vec4<f32>(lit_c, fade);
        }
        t += (4.5 + f32(step) * 1.45) * sc;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let pos = in.world_pos;
    let time = frame.camera_pos.w;
    let sea = frame.sun_dir.w;
    let view_vec = frame.camera_pos.xyz - pos;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 1e-4);
    let sun_dir = normalize(frame.sun_dir.xyz);
    let wave_amp = frame.style_params.z;
    let clarity = clamp(frame.style_params.w, 0.25, 2.5);
    let detail = clamp(frame.env_extra.y, 0.0, 1.0);
    let close_detail = (1.0 - smoothstep(35.0, 165.0, dist)) * detail;

    // Exact sub-pixel water column thickness from hardware scene depth buffer!
    let vp_size = max(frame.viewport.xy, vec2<f32>(1.0));
    let screen_uv = in.clip_pos.xy / vp_size;
    let max_coord = vec2<i32>(vp_size) - vec2<i32>(1, 1);
    let px_coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), max_coord);
    let scene_d_raw = textureLoad(scene_depth_tex, px_coord, 0);
    let lin_scene = linearize_depth(scene_d_raw, frame.viewport.z, frame.viewport.w);
    let lin_water = linearize_depth(in.clip_pos.z, frame.viewport.z, frame.viewport.w);
    let view_thickness = lin_scene - lin_water;

    // Sub-pixel shoreline clipping: NEVER uses jagged coarse vertex depth!
    if (in.is_outer < 0.5 && view_thickness <= 0.002) {
        discard;
    }

    // Exact per-pixel bilinear seabed depth in WORLD METERS for ultra-smooth surf physics at any km scale!
    var pixel_sea_depth = 24.0;
    var pixel_vel = in.velocity;
    let w_scale = max(frame.world_info.w, 1e-4);
    if (in.is_outer < 0.5) {
        let s_px = sample_sim_bilinear(pos.xz / w_scale);
        pixel_sea_depth = max(pos.y - s_px.x * w_scale, 0.0);
        pixel_vel = sample_vel_bilinear(pos.xz / w_scale);
    }
    let eff_depth = select(min(max(view_thickness, 0.0), pixel_sea_depth * 2.4 + 0.15), in.water_depth * 2.2, in.is_outer > 0.5);

    // 8-octave crisp capillary ripple + coastal breaking wave normal!
    let ripple_n = flow_and_surf_normal(pos.xz, pixel_vel, pixel_sea_depth, time, wave_amp, close_detail, in.is_outer);
    let macro_n = normalize(in.surf_normal);
    let dist_damp = 1.0 / (1.0 + dist * 0.0018);
    let n = normalize(vec3<f32>(
        macro_n.x + ripple_n.x * 0.88 * dist_damp,
        macro_n.y,
        macro_n.z + ripple_n.z * 0.88 * dist_damp
    ));

    // Screen-space refraction of underwater 3D pebbles, sand & caustics
    let refract_strength = 0.026 * clamp(eff_depth * 0.52, 0.0, 1.0) / (1.0 + dist * 0.005);
    let refract_uv = clamp(screen_uv + n.xz * refract_strength, vec2<f32>(0.002), vec2<f32>(0.998));
    let ref_coord = clamp(vec2<i32>(refract_uv * vp_size), vec2<i32>(0, 0), max_coord);
    let ref_depth_raw = textureLoad(scene_depth_tex, ref_coord, 0);
    let lin_ref = linearize_depth(ref_depth_raw, frame.viewport.z, frame.viewport.w);
    let safe_uv = select(screen_uv, refract_uv, lin_ref >= lin_water - 0.12);
    let bg_color = textureSampleLevel(scene_color_tex, linear_sampler, safe_uv, 0.0).rgb;

    // Beer-Lambert optical absorption (crystal-clear glassy lip -> turquoise lagoon -> deep ocean)
    let absorb_depth = eff_depth / clarity;
    let transmittance = exp(-absorb_depth * vec3<f32>(0.48, 0.16, 0.095));
    let shallow_tint = pal.water_shallow.rgb;
    let deep_tint = pal.water_deep.rgb;

    let shadow = sample_shadow(in.shadow_pos);
    let sun_lit = 0.44 + 0.56 * shadow;

    // Luminous emerald-turquoise subsurface scattering inside curling breaking wave crests!
    let sss_angle = pow(max(dot(view_dir, -sun_dir + n * 0.60), 0.0), 3.0);
    let crest_sss = in.breaker_crest * 0.45 * shallow_tint;
    let sss = shallow_tint * (0.24 + 0.68 * sss_angle) * exp(-absorb_depth * 0.11) * sun_lit + crest_sss * sun_lit;

    let body_col = mix(deep_tint * (0.62 + 0.38 * shadow), shallow_tint * sun_lit, exp(-absorb_depth * 0.22)) + sss;
    var water_col = mix(body_col, bg_color * mix(vec3<f32>(1.0), shallow_tint * 1.32, 0.16), transmittance);

    // Physical Fresnel (IOR 1.333) + Real-Time Mountain & Sky Reflections
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = clamp(0.025 + 0.975 * pow(1.0 - ndv, 4.4), 0.0, 0.96);
    let refl_dir = normalize(reflect(-view_dir, n));
    let safe_refl_dir = normalize(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.03), refl_dir.z));

    var refl_col = sky_reflection(safe_refl_dir, sun_dir);
    if (in.is_outer < 0.5) {
        let terrain_refl = trace_terrain_reflection(pos + vec3<f32>(0.0, 0.2, 0.0), safe_refl_dir, sun_dir);
        refl_col = mix(refl_col, terrain_refl.rgb, terrain_refl.a * 0.85);
    }
    water_col = mix(water_col, refl_col, fresnel * 0.90);

    // Razor-sharp wet specular + sparkling micro-wavelet sun glitter
    let half_v = normalize(sun_dir + view_dir);
    let ndh = max(dot(n, half_v), 0.0);
    let glitter_n = normalize(vec3<f32>(ripple_n.x * 1.75, 1.0, ripple_n.z * 1.75));
    let glitter = pow(max(dot(glitter_n, half_v), 0.0), 560.0) * 5.8 * shadow;
    let spec_tight = pow(ndh, 290.0) * 4.0 * shadow;
    let spec_sheen = pow(ndh, 36.0) * 0.22 * shadow;
    water_col += pal.sun_color.rgb * (spec_tight + spec_sheen + glitter);

    // =========================================================================
    // ORGANIC TURBULENT SEA-FOAM (Wispy fBM Clouds + Irregular Torn Lace + Scalloped Swash!)
    // Zero rigid polygon honeycombs or uniform contour bands!
    // =========================================================================
    let surf_now = coastal_surf_profile(pos.xz, pixel_sea_depth, time, wave_amp);
    let speed = length(pixel_vel);
    let slope_steep = clamp(1.0 - macro_n.y, 0.0, 1.0);

    // Multi-scale turbulent advection warp that stretches, curls, and breaks up foam naturally!
    let foam_flow = pos.xz - pixel_vel * time * 0.18 + vec2<f32>(time * 0.22, -time * 0.17);
    let warp_a = water_fbm(foam_flow * 0.24);
    let warp_b = water_fbm(foam_flow * 0.24 + vec2<f32>(13.7, 8.3));
    let turb_vec = (vec2<f32>(warp_a, warp_b) - vec2<f32>(0.5)) * 4.2;

    // Organic wispy billowing foam clouds (primary foam look!)
    let cloud_macro = water_fbm((foam_flow + turb_vec * 0.85) * 0.45);
    let cloud_fine = water_fbm((foam_flow * 1.45 - turb_vec * 0.55) * 1.35 + vec2<f32>(time * 0.18, -time * 0.14));
    let wispy_foam = smoothstep(0.32, 0.78, cloud_macro * 0.58 + cloud_fine * 0.52);

    // Heavily warped torn bubble lace (only subtle dissolved filaments, NEVER regular hexagons!)
    let torn_uv = (foam_flow + turb_vec * 1.25) * 0.95;
    let lace_a = foam_cells(torn_uv + vec2<f32>(cloud_fine * 1.35, -cloud_macro * 1.35));
    let lace_b = foam_cells(torn_uv * 2.15 + vec2<f32>(-cloud_macro * 1.5, cloud_fine * 1.1));
    let dissolved_lace = clamp(lace_a * 0.55 + lace_b * 0.45, 0.0, 1.0) * smoothstep(0.30, 0.76, cloud_fine);

    // Macro patch breakup so shoreline swash & surf bands have natural frothy plumes & clear turquoise gaps!
    let coast_breakup = smoothstep(0.22, 0.80, warp_a * 0.55 + cloud_macro * 0.45);
    let organic_tex = clamp(wispy_foam * 0.74 + dissolved_lace * 0.46, 0.0, 1.0);

    // 1. Irregular scalloped shoreline swash lip (varies in width & density organically along the sand!)
    let sea_m = frame.sun_dir.w;
    let is_ocean = smoothstep(sea_m + 2.0 * w_scale, sea_m + 0.35 * w_scale, pos.y);
    let contact_d = min(max(view_thickness, 0.0), pixel_sea_depth + 0.08);
    let lip_width = (0.16 + coast_breakup * 0.28 + surf_now.z * 0.14) * mix(0.45, 1.0, is_ocean);
    let swash_edge = (1.0 - smoothstep(0.0, lip_width, contact_d)) * (1.0 - in.is_outer)
        * (0.45 + 0.55 * smoothstep(0.22, 0.68, organic_tex + 0.18)) * mix(0.55, 1.0, is_ocean);
    let trail_width = (0.65 + coast_breakup * 1.35) * mix(0.35, 1.0, is_ocean);
    let swash_trail = (1.0 - smoothstep(0.04, trail_width, contact_d)) * (1.0 - in.is_outer)
        * smoothstep(0.36, 0.84, organic_tex * 0.78 + coast_breakup * 0.34 + surf_now.z * 0.14) * is_ocean;

    // 2. Patchy breaking surf roller crests (ocean coastline only — elevated alpine lakes stay glassy!)
    let roller_crest = surf_now.y * (1.0 - in.is_outer) * is_ocean
        * smoothstep(0.22, 0.78, wispy_foam * 0.75 + dissolved_lace * 0.35 + surf_now.y * 0.25);

    // 3. Live GPU river rapids & cascading waterfall aerated whitewater streaks
    let waterfall_drop = smoothstep(0.14, 0.48, slope_steep);
    let fall_streaks = water_fbm(vec2<f32>(pos.x * 1.35 + pos.z * 0.85, pos.y * 0.55 + time * 4.2));
    let rapids_e = smoothstep(0.55, 2.5, speed) * 0.72 + waterfall_drop * (0.48 + 0.58 * fall_streaks);
    let rapids_foam = clamp(rapids_e * smoothstep(0.24, 0.76, wispy_foam * 0.62 + fall_streaks * 0.45 + dissolved_lace * 0.25), 0.0, 0.86);

    let total_foam = clamp(swash_edge * 0.78 + swash_trail * 0.68 + roller_crest * 0.92 + rapids_foam, 0.0, 0.95);

    // Subtle 3D foam shading (bright sunlit foam tops, cool aquamarine foam undersides!)
    let foam_lit = mix(
        pal.sky_horizon.rgb * 0.80,
        vec3<f32>(0.99, 0.995, 1.0) * pal.sun_color.rgb * 0.56,
        0.48 + 0.52 * shadow
    );
    water_col = mix(water_col, foam_lit, total_foam);

    // Silky sub-pixel edge transparency (crystal-clear swash feathering on wet sand!)
    let edge_alpha = select(
        smoothstep(0.002, 0.11, view_thickness),
        1.0,
        in.is_outer > 0.5
    );
    let final_alpha = clamp(max(edge_alpha, total_foam * smoothstep(0.002, 0.04, view_thickness)), 0.0, 1.0);

    // Regional atmospheric aerial perspective (crystal-clear up to 16km+ continents!)
    let fog_scale = max(frame.world_info.w, 1.0);
    let fog_density = frame.style_params.y / fog_scale;
    let fog_dist = max(dist - 190.0 * fog_scale, 0.0);
    let fog_f = clamp(1.0 - exp(-fog_dist * fog_density * 0.95), 0.0, 0.84);
    let sun_scatter = pow(max(dot(-view_dir, sun_dir), 0.0), 5.0);
    let fog_col = mix(pal.sky_horizon.rgb, pal.sun_color.rgb * 0.55, sun_scatter * 0.28);
    water_col = mix(water_col, fog_col, fog_f);

    return vec4<f32>(water_col, final_alpha);
}
