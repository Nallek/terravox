// GPU Shallow-Water Pipe Model + Hydraulic Erosion + Thermal Talus Simulation
// Ping-pong compute passes over a W x D grid matching the VoxelWorld XZ footprint.

struct SimUniforms {
    width: u32,
    depth: u32,
    spring_count: u32,
    flags: u32, // bit 0: enable_erosion, bit 1: enable_thermal, bit 2: region_only, bit 3: region_is_box

    dt: f32,
    gravity: f32,
    rain_rate: f32,
    evaporation: f32,

    sediment_capacity: f32,
    erosion_rate: f32,
    deposition_rate: f32,
    thermal_rate: f32,

    talus_angle: f32,
    sea_level: f32,
    min_height: f32,
    max_height: f32,

    // Region mask: (center_x, center_z, radius_x, radius_z)
    region_rect: vec4<f32>,
    // (feather, time, pad, pad)
    region_extra: vec4<f32>,
    // Up to 16 water springs: (x, z, radius, rate)
    springs: array<vec4<f32>, 16>,
}

// Primary state per cell:
// state.x = terrain_height
// state.y = water_depth
// state.z = suspended_sediment
// state.w = rock_hardness (0.15..0.95)
//
// vel_wear per cell:
// vel_wear.x = velocity_x
// vel_wear.y = velocity_z
// vel_wear.z = cumulative_flow_wear (0..1)
// vel_wear.w = original_height (for reference / clamping extreme erosion)
//
// flux per cell:
// flux = vec4(left, right, top(-z), bottom(+z))

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> state_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> flux_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> vel_wear: array<vec4<f32>>;

fn idx(x: i32, z: i32) -> u32 {
    let cx = clamp(x, 0, i32(u.width) - 1);
    let cz = clamp(z, 0, i32(u.depth) - 1);
    return u32(cx) + u32(cz) * u.width;
}

fn region_mask(fx: f32, fz: f32) -> f32 {
    if ((u.flags & 4u) == 0u) {
        return 1.0;
    }
    let rx = max(u.region_rect.z, 2.0);
    let rz = max(u.region_rect.w, 2.0);
    let nx = (fx - u.region_rect.x) / rx;
    let nz = (fz - u.region_rect.y) / rz;
    var d: f32;
    if ((u.flags & 8u) != 0u) {
        d = max(abs(nx), abs(nz));
    } else {
        d = sqrt(nx * nx + nz * nz);
    }
    if (d >= 1.0) {
        return 0.0;
    }
    let inner = clamp(1.0 - clamp(u.region_extra.x, 0.05, 0.85), 0.0, 0.95);
    if (d <= inner) {
        return 1.0;
    }
    let t = clamp((1.0 - d) / (1.0 - inner), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Pass 1: Add rainfall, river springs, and maintain ocean sea-level boundary
@compute @workgroup_size(8, 8, 1)
fn step_inflow(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.depth) {
        return;
    }
    let i = gid.x + gid.y * u.width;
    var s = state_a[i];
    let fx = f32(gid.x);
    let fz = f32(gid.y);
    let mask = region_mask(fx, fz);

    // Rainfall
    if (u.rain_rate > 0.0 && mask > 0.001) {
        // Subtle spatial rain variation so streams naturally bifurcate
        let h_hash = fract(sin(fx * 12.9898 + fz * 78.233 + u.region_extra.y * 1.73) * 43758.5453);
        let rain_add = u.rain_rate * u.dt * mask * (0.7 + 0.6 * h_hash);
        s.y += rain_add;
    }

    // Water springs / river sources
    let sc = min(u.spring_count, 16u);
    for (var k: u32 = 0u; k < sc; k = k + 1u) {
        let sp = u.springs[k];
        let dx = fx - sp.x;
        let dz = fz - sp.y;
        let r2 = sp.z * sp.z;
        let d2 = dx * dx + dz * dz;
        if (d2 < r2) {
            let falloff = 1.0 - sqrt(d2) / max(sp.z, 0.5);
            s.y += sp.w * u.dt * falloff * falloff;
        }
    }

    // Keep open ocean edges anchored gently to sea_level
    let is_border = (gid.x <= 1u || gid.x >= u.width - 2u || gid.y <= 1u || gid.y >= u.depth - 2u);
    if (is_border) {
        let target_ocean = max(0.0, u.sea_level - s.x);
        s.y = mix(s.y, target_ocean, 0.35);
    } else if (s.x < u.sea_level) {
        // Ensure ocean basins never dry out below sea_level
        let ocean_depth = u.sea_level - s.x;
        if (s.y < ocean_depth) {
            s.y = mix(s.y, ocean_depth, 0.12);
        }
    }

    s.y = clamp(s.y, 0.0, 80.0);
    state_a[i] = s;
}

// Pass 2: Compute virtual pipe outflow flux to 4 cardinal neighbors
@compute @workgroup_size(8, 8, 1)
fn step_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.depth) {
        return;
    }
    let x = i32(gid.x);
    let z = i32(gid.y);
    let i = gid.x + gid.y * u.width;

    let s = state_a[i];
    let total_h = s.x + s.y;

    let s_l = state_a[idx(x - 1, z)];
    let s_r = state_a[idx(x + 1, z)];
    let s_t = state_a[idx(x, z - 1)];
    let s_b = state_a[idx(x, z + 1)];

    let dh_l = total_h - (s_l.x + s_l.y);
    let dh_r = total_h - (s_r.x + s_r.y);
    let dh_t = total_h - (s_t.x + s_t.y);
    let dh_b = total_h - (s_b.x + s_b.y);

    let prev = flux_buf[i];
    let accel = u.dt * u.gravity;
    let damp = 0.965;

    var fl = max(0.0, prev.x * damp + accel * dh_l);
    var fr = max(0.0, prev.y * damp + accel * dh_r);
    var ft = max(0.0, prev.z * damp + accel * dh_t);
    var fb = max(0.0, prev.w * damp + accel * dh_b);

    // Clamp zero outflow across outer boundaries when dry
    if (gid.x == 0u) { fl = 0.0; }
    if (gid.x == u.width - 1u) { fr = 0.0; }
    if (gid.y == 0u) { ft = 0.0; }
    if (gid.y == u.depth - 1u) { fb = 0.0; }

    let sum_f = fl + fr + ft + fb;
    if (sum_f > 1e-6) {
        let k = min(1.0, (s.y * 0.95) / (sum_f * u.dt + 1e-6));
        fl *= k;
        fr *= k;
        ft *= k;
        fb *= k;
    }

    flux_buf[i] = vec4<f32>(fl, fr, ft, fb);
}

// Pass 3: Update water depth, velocity, hydraulic erosion & deposition (writes into state_b)
@compute @workgroup_size(8, 8, 1)
fn step_erosion(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.depth) {
        return;
    }
    let x = i32(gid.x);
    let z = i32(gid.y);
    let i = gid.x + gid.y * u.width;

    var s = state_a[i];
    var vw = vel_wear[i];
    let f_out = flux_buf[i];

    let f_in_l = flux_buf[idx(x - 1, z)].y; // neighbor left's right flux
    let f_in_r = flux_buf[idx(x + 1, z)].x; // neighbor right's left flux
    let f_in_t = flux_buf[idx(x, z - 1)].w; // neighbor top's bottom flux
    let f_in_b = flux_buf[idx(x, z + 1)].z; // neighbor bottom's top flux

    let d_vol = u.dt * ((f_in_l + f_in_r + f_in_t + f_in_b) - (f_out.x + f_out.y + f_out.z + f_out.w));
    let d1 = s.y;
    let d2 = max(0.0, d1 + d_vol);
    let d_avg = max(0.5 * (d1 + d2), 0.02);

    // Water velocity from net horizontal flux
    let wx = 0.5 * ((f_in_l - f_out.x) + (f_out.y - f_in_r));
    let wz = 0.5 * ((f_in_t - f_out.z) + (f_out.w - f_in_b));
    let vx = clamp(wx / d_avg, -12.0, 12.0);
    let vz = clamp(wz / d_avg, -12.0, 12.0);
    let speed = sqrt(vx * vx + vz * vz);

    vw.x = mix(vw.x, vx, 0.55);
    vw.y = mix(vw.y, vz, 0.55);

    // Local terrain slope
    let h_l = state_a[idx(x - 1, z)].x;
    let h_r = state_a[idx(x + 1, z)].x;
    let h_t = state_a[idx(x, z - 1)].x;
    let h_b = state_a[idx(x, z + 1)].x;
    let dhx = (h_r - h_l) * 0.5;
    let dhz = (h_b - h_t) * 0.5;
    let grad = sqrt(dhx * dhx + dhz * dhz);
    let sin_alpha = clamp(grad / sqrt(1.0 + grad * grad), 0.04, 0.98);

    let mask = region_mask(f32(gid.x), f32(gid.y));
    let do_erosion = ((u.flags & 1u) != 0u) && (mask > 0.001);

    // Avoid eroding deep underwater ocean floor excessively
    let submerge_damp = select(1.0, 0.15, s.x < u.sea_level - 1.5);

    if (do_erosion && d2 > 0.015) {
        let depth_factor = clamp(d2 * 2.2, 0.0, 1.0);
        let cap = u.sediment_capacity * sin_alpha * speed * depth_factor * submerge_damp;
        let hardness = clamp(s.w, 0.15, 0.95);

        if (cap > s.z) {
            // Hydraulic erosion: carve terrain, add suspended sediment
            let erode = min((cap - s.z) * u.erosion_rate * (1.0 - hardness * 0.62) * u.dt * mask, 0.25);
            // Prevent digging infinite pits far below original floor
            let floor_limit = max(u.min_height, vw.w - 18.0);
            let actual_erode = min(erode, max(0.0, s.x - floor_limit));
            s.x -= actual_erode;
            s.z += actual_erode;
            vw.z = clamp(vw.z + actual_erode * 1.6, 0.0, 1.0);
        } else {
            // Sediment deposition: drop soil/sand on flats & riverbanks
            let dep = min((s.z - cap) * u.deposition_rate * u.dt * mask, s.z);
            let actual_dep = min(dep, max(0.0, u.max_height - s.x));
            s.x += actual_dep;
            s.z -= actual_dep;
        }
    }

    // Track gentle flow wear even when erosion is paused so rivers visibly wet & polish channels
    if (d2 > 0.04 && speed > 0.18 && s.x > u.sea_level - 0.5) {
        vw.z = clamp(vw.z + speed * 0.004 * u.dt, 0.0, 1.0);
    }

    // Gentle evaporation above sea level
    var final_d = d2;
    if (s.x + d2 > u.sea_level + 0.05) {
        final_d = max(0.0, d2 * (1.0 - u.evaporation * u.dt));
    }

    s.y = clamp(final_d, 0.0, 80.0);
    s.x = clamp(s.x, u.min_height, u.max_height);

    state_b[i] = s;
    vel_wear[i] = vw;
}

// Pass 4: Semi-Lagrangian sediment advection + Thermal Talus erosion (writes back into state_a)
@compute @workgroup_size(8, 8, 1)
fn step_advect_thermal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.depth) {
        return;
    }
    let x = i32(gid.x);
    let z = i32(gid.y);
    let i = gid.x + gid.y * u.width;

    var s = state_b[i];
    let vw = vel_wear[i];

    // 1. Bilinear back-trace sediment advection along velocity
    let src_x = clamp(f32(x) - vw.x * u.dt, 0.0, f32(u.width - 1u));
    let src_z = clamp(f32(z) - vw.y * u.dt, 0.0, f32(u.depth - 1u));
    let x0 = i32(floor(src_x));
    let z0 = i32(floor(src_z));
    let x1 = min(x0 + 1, i32(u.width) - 1);
    let z1 = min(z0 + 1, i32(u.depth) - 1);
    let fx = src_x - f32(x0);
    let fz = src_z - f32(z0);

    let sed00 = state_b[idx(x0, z0)].z;
    let sed10 = state_b[idx(x1, z0)].z;
    let sed01 = state_b[idx(x0, z1)].z;
    let sed11 = state_b[idx(x1, z1)].z;
    let sed_adv = mix(mix(sed00, sed10, fx), mix(sed01, sed11, fx), fz);
    s.z = clamp(sed_adv * 0.996, 0.0, 8.0);

    // 2. Thermal Erosion (talus scree slumping when slope exceeds angle of repose)
    let mask = region_mask(f32(gid.x), f32(gid.y));
    if (((u.flags & 2u) != 0u) && mask > 0.001) {
        let h_c = s.x;
        let talus = u.talus_angle * (0.7 + 0.65 * clamp(s.w, 0.15, 0.95));
        var delta_h = 0.0;

        let offsets = array<vec2<i32>, 4>(
            vec2<i32>(-1, 0),
            vec2<i32>(1, 0),
            vec2<i32>(0, -1),
            vec2<i32>(0, 1)
        );
        for (var n = 0; n < 4; n = n + 1) {
            let hn = state_b[idx(x + offsets[n].x, z + offsets[n].y)].x;
            let diff = h_c - hn;
            if (diff > talus) {
                delta_h -= (diff - talus) * 0.12;
            } else if (-diff > talus) {
                delta_h += (-diff - talus) * 0.12;
            }
        }
        s.x = clamp(h_c + delta_h * u.thermal_rate * u.dt * mask, u.min_height, u.max_height);
    }

    state_a[i] = s;
}
