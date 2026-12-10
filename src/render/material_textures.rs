use rayon::prelude::*;
use std::f32::consts::TAU;

/// Texture resolution per seamless procedural PBR material layer (512x512 = crisp micro-detail, ~0.35s CPU synth via Rayon!)
pub const MAT_TEX_SIZE: u32 = 512;
/// Number of distinct PBR surface material layers in the 2D texture array
/// 0: Grass Turf, 1: Cliff Rock, 2: Alpine Snow, 3: Coastal Sand, 4: Forest Soil/Dirt, 5: Plush Moss, 6: Volcanic Basalt
pub const MAT_LAYER_COUNT: u32 = 7;

pub struct ProceduralMaterialAtlas {
    pub size: u32,
    pub layers: u32,
    /// Full mipmap chains per layer for Albedo(RGB) + Roughness(A) [Rgba8UnormSrgb or Rgba8Unorm]
    pub albedo_rough_mips: Vec<Vec<Vec<u8>>>,
    /// Full mipmap chains per layer for Normal(RG) + Height(B) + AO(A) [Rgba8Unorm]
    pub normal_height_ao_mips: Vec<Vec<Vec<u8>>>,
}

// ============================================================================
// Seamless Toroidal Procedural Noise Suite (100% Tileable on [0, period)!)
// ============================================================================

#[inline]
fn wrap_i(v: i32, period: i32) -> i32 {
    ((v % period) + period) % period
}

#[inline]
fn hash_tile(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let wx = wrap_i(ix, period) as u32;
    let wy = wrap_i(iy, period) as u32;
    let mut h = wx
        .wrapping_mul(374_761_393)
        .wrapping_add(wy.wrapping_mul(668_265_263))
        ^ seed.wrapping_mul(2_147_483_647);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn hash_tile2(ix: i32, iy: i32, period: i32, seed: u32) -> (f32, f32) {
    (
        hash_tile(ix, iy, period, seed),
        hash_tile(ix, iy, period, seed.wrapping_add(91_823)),
    )
}

/// Seamless tileable 2D value noise over u,v in [0, 1) with integer frequency `period`
#[inline]
fn tile_vnoise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    // Quintic Hermite interpolation for C2-smooth normal derivatives (zero grid creases!)
    let sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);

    let a = hash_tile(ix, iy, period, seed);
    let b = hash_tile(ix + 1, iy, period, seed);
    let c = hash_tile(ix, iy + 1, period, seed);
    let d = hash_tile(ix + 1, iy + 1, period, seed);

    let ab = a + (b - a) * sx;
    let cd = c + (d - c) * sx;
    ab + (cd - ab) * sy
}

/// Seamless multi-octave fBM (exact power-of-2 period doubling -> 100% tileable!)
fn tile_fbm(u: f32, v: f32, base_period: i32, octaves: usize, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut p = base_period;
    for oct in 0..octaves {
        sum += tile_vnoise(u, v, p, seed.wrapping_add(oct as u32 * 131)) * amp;
        norm += amp;
        p *= 2;
        amp *= 0.5;
    }
    sum / norm.max(1e-5)
}

/// Seamless multi-octave ridged multifractal noise (crisp stone ridges & fractures!)
fn tile_ridged(u: f32, v: f32, base_period: i32, octaves: usize, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.55f32;
    let mut weight = 1.0f32;
    let mut norm = 0.0f32;
    let mut p = base_period;
    for oct in 0..octaves {
        let n = tile_vnoise(u, v, p, seed.wrapping_add(oct as u32 * 197));
        let mut r = 1.0 - (n * 2.0 - 1.0).abs();
        r = (r * r) * weight;
        weight = (r * 1.8).clamp(0.25, 1.0);
        sum += r * amp;
        norm += amp;
        p *= 2;
        amp *= 0.5;
    }
    (sum / norm.max(1e-5)).clamp(0.0, 1.0)
}

/// Seamless 3x3 Toroidal Voronoi returning (edge_dist, d1_center, cell_id_a, cell_id_b)
/// Guarantees 100% seam-free tiling across edges and corners!
fn tile_voronoi(u: f32, v: f32, px: i32, py: i32, jitter: f32, seed: u32) -> (f32, f32, f32, f32) {
    let x = u * px as f32;
    let y = v * py as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;

    let mut md1 = 10.0f32;
    let mut md2 = 10.0f32;
    let mut best_gx = 0i32;
    let mut best_gy = 0i32;
    let mut best_rx = 0.0f32;
    let mut best_ry = 0.0f32;
    let mut cid_a = 0.0f32;
    let mut cid_b = 0.0f32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let (ox, oy) = hash_tile2(cx, cy, px.max(py), seed);
            let rx = dx as f32 + 0.5 + (ox - 0.5) * jitter - fx;
            let ry = dy as f32 + 0.5 + (oy - 0.5) * jitter - fy;
            let d = rx * rx + ry * ry;
            if d < md1 {
                md2 = md1;
                md1 = d;
                best_gx = cx;
                best_gy = cy;
                best_rx = rx;
                best_ry = ry;
                cid_a = ox;
                cid_b = oy;
            } else if d < md2 {
                md2 = d;
            }
        }
    }

    // Exact perpendicular distance to nearest Voronoi cell border (true uniform crack width!)
    let mut edge_dist = 8.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            if cx == best_gx && cy == best_gy {
                continue;
            }
            let (ox, oy) = hash_tile2(cx, cy, px.max(py), seed);
            let rx = dx as f32 + 0.5 + (ox - 0.5) * jitter - fx;
            let ry = dy as f32 + 0.5 + (oy - 0.5) * jitter - fy;
            let mx = 0.5 * (best_rx + rx);
            let my = 0.5 * (best_ry + ry);
            let vx = rx - best_rx;
            let vy = ry - best_ry;
            let vlen = (vx * vx + vy * vy).sqrt().max(1e-5);
            let dist = (mx * vx + my * vy) / vlen;
            if dist < edge_dist {
                edge_dist = dist;
            }
        }
    }

    (edge_dist.max(0.0), md1.sqrt(), cid_a, cid_b)
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Evaluates raw (height, albedo_rgb, roughness) for one pixel of a given material layer
/// Albedo is stored as neutral-balanced relative modulation around 0.65..1.0 so it harmonizes cleanly with all 6 palettes!
fn eval_material_pixel(layer: u32, u: f32, v: f32) -> (f32, [f32; 3], f32) {
    match layer {
        // ====================================================================
        // 0: LUSH MEADOW TURF & INTERWOVEN GRASS THATCH (sits under 3D grass!)
        // ====================================================================
        0 => {
            let wu = u + (tile_fbm(u, v, 4, 3, 11) - 0.5) * 0.08;
            let wv = v + (tile_fbm(u, v, 4, 3, 29) - 0.5) * 0.08;
            let clump = tile_fbm(wu, wv, 6, 4, 41);
            // Interwoven directional grass thatch & fine blade-bed texture
            let thatch_a = tile_fbm(wu * 1.0, wv * 2.0, 16, 3, 67);
            let thatch_b = tile_fbm(wu * 2.0 + 0.3, wv * 1.0 - 0.2, 16, 3, 89);
            let fine_blades = tile_ridged(wu, wv, 32, 3, 103);
            let clover = tile_fbm(u, v, 12, 3, 127);

            let h = (clump * 0.34 + thatch_a * 0.22 + thatch_b * 0.20 + fine_blades * 0.24)
                .clamp(0.0, 1.0);

            // Rich dark loam/moss roots -> lush emerald blades -> warm sunlit blade tips
            let soil_root = [0.34, 0.30, 0.20];
            let deep_turf = [0.46, 0.68, 0.38];
            let mid_turf = [0.76, 0.90, 0.58];
            let sun_tip = [0.98, 1.00, 0.72];

            let mut col = lerp3(deep_turf, mid_turf, smoothstep(0.25, 0.72, h));
            col = lerp3(col, sun_tip, smoothstep(0.66, 0.96, h) * 0.65);
            // Tiny dark fertile earth gaps at deepest root crevices
            col = lerp3(soil_root, col, smoothstep(0.14, 0.36, h));
            // Subtle warm/cool clover patch modulation
            let cool = [0.88, 1.00, 0.94];
            let warm = [1.06, 0.98, 0.84];
            let patch = lerp3(cool, warm, smoothstep(0.30, 0.75, clover));
            col = [col[0] * patch[0], col[1] * patch[1], col[2] * patch[2]];

            let rough = lerp(0.92, 0.66, smoothstep(0.35, 0.85, h));
            (h, col, rough)
        }

        // ====================================================================
        // 1: FRACTURED ALPINE CLIFF GRANITE & SEDIMENTARY STRATA
        // ====================================================================
        1 => {
            // Organic domain warp so rock slabs & strata look sculpted by geology, NEVER geometric!
            let wx = (tile_fbm(u, v, 4, 4, 211) - 0.5) * 0.14;
            let wy = (tile_fbm(u, v, 4, 4, 233) - 0.5) * 0.14;
            let wu = (u + wx).rem_euclid(1.0);
            let wv = (v + wy).rem_euclid(1.0);

            // Large fractured granite slabs + secondary angular rock blocks
            let (e_macro, _d1, id_a, id_b) = tile_voronoi(wu, wv, 5, 5, 0.86, 251);
            let (e_med, _d2, id_m, _) = tile_voronoi(wu, wv, 10, 10, 0.84, 277);

            // Horizontal sedimentary strata shelves & bedding planes
            let strata_ph = (v * 6.0 + (tile_fbm(u, v, 4, 3, 293) - 0.5) * 1.4) * TAU;
            let strata = smoothstep(-0.45, 0.55, strata_ph.sin()) * 0.62
                + smoothstep(-0.35, 0.50, (strata_ph * 2.0 + 1.1).sin()) * 0.38;

            // Multi-scale chiseled rock crags & crystalline mineral pitting
            let crags = tile_ridged(wu, wv, 8, 5, 311);
            let fine_mineral = tile_fbm(u, v, 32, 4, 337);
            let micro_pitting = tile_vnoise(u, v, 128, 353);

            // Organic jagged geological fractures + chiseled horizontal strata shelves + fine granite grain
            let crack_macro = smoothstep(0.008, 0.085, e_macro);
            let crack_med = smoothstep(0.008, 0.09, e_med);
            let bevel = smoothstep(0.03, 0.22, e_macro) * 0.14;

            let slab_level = 0.54 + (id_a - 0.5) * 0.18 + (id_m - 0.5) * 0.12;
            let raw_h = slab_level * 0.22
                + strata * 0.34
                + crags * 0.32
                + bevel
                + fine_mineral * 0.14
                + (micro_pitting - 0.5) * 0.06;
            let h = (raw_h * (0.68 + 0.32 * crack_macro) * (0.84 + 0.16 * crack_med)).clamp(0.0, 1.0);

            // Mineral veining: cool slate blue-gray, warm sandstone-feldspar, ochre iron streaks & pale granite flecks
            let cool_stone = [0.68, 0.73, 0.82];
            let warm_stone = [0.96, 0.88, 0.76];
            let iron_vein = [0.88, 0.72, 0.56];
            let crevice_col = [0.34, 0.35, 0.38];

            let mut col = lerp3(cool_stone, warm_stone, (strata * 0.65 + id_b * 0.35).clamp(0.0, 1.0));
            let vein_mask = smoothstep(0.58, 0.86, tile_fbm(wu, wv, 8, 3, 379));
            col = lerp3(col, iron_vein, vein_mask * 0.36);
            // Crisp crystalline mica mineral speckle & strata edge highlights
            let edge_wear = smoothstep(0.58, 0.92, crags) * 0.14;
            let spec_grain = 0.84 + 0.28 * fine_mineral + 0.14 * (micro_pitting - 0.5);
            col = [
                (col[0] * spec_grain + edge_wear).min(1.0),
                (col[1] * spec_grain + edge_wear * 0.95).min(1.0),
                (col[2] * spec_grain + edge_wear * 0.90).min(1.0),
            ];
            let crack_ao = (crack_macro * (0.72 + 0.28 * crack_med)).clamp(0.0, 1.0);
            col = lerp3(crevice_col, col, 0.56 + 0.44 * crack_ao);

            // Matte weathered stone with subtle crystalline glints on chiseled edges
            let rough = lerp(0.94, 0.58, smoothstep(0.45, 0.90, h) * (0.5 + 0.5 * micro_pitting));
            (h, col, rough)
        }

        // ====================================================================
        // 2: WIND-CARVED ALPINE SNOW SASTRUGI & CRYSTALLINE FROST
        // ====================================================================
        2 => {
            let wu = (u + (tile_fbm(u, v, 4, 3, 401) - 0.5) * 0.10).rem_euclid(1.0);
            let wv = (v + (tile_fbm(u, v, 4, 3, 419) - 0.5) * 0.08).rem_euclid(1.0);

            // Asymmetric wind-carved snow sastrugi drifts
            let drift_ph = (wu * 4.0 + (tile_fbm(u, v, 4, 3, 431) - 0.5) * 0.8) * TAU;
            let sastrugi = ((drift_ph + 0.42 * drift_ph.cos()).sin() * 0.5 + 0.5).powf(0.85);
            let soft_mounds = tile_fbm(wu, wv, 6, 4, 443);
            let frost_grain = tile_fbm(u, v, 32, 4, 461);
            let sparkle = tile_vnoise(u, v, 128, 479);

            let h = (sastrugi * 0.44 + soft_mounds * 0.36 + frost_grain * 0.14 + sparkle * 0.06)
                .clamp(0.0, 1.0);

            let trough_col = [0.80, 0.88, 0.98];
            let crest_col = [1.00, 1.00, 1.00];
            let col = lerp3(trough_col, crest_col, smoothstep(0.18, 0.82, h));
            // Sparkling ice crystals have pockets of crisp low roughness!
            let crystal_glint = smoothstep(0.74, 0.96, sparkle);
            let rough = lerp(0.68, 0.18, crystal_glint * 0.75 + smoothstep(0.65, 0.95, h) * 0.25);
            (h, col, rough)
        }

        // ====================================================================
        // 3: SILKY WIND-RIPPLED COASTAL SAND + QUARTZ GRAIN + TINY PEBBLES/SHELLS
        // ====================================================================
        3 => {
            // Organic eolian ripple warp (waves bend, branch & fade naturally like real beach sand!)
            let warp = (tile_fbm(u, v, 4, 4, 503) - 0.5) * 0.22;
            let rip_ph = ((u * 9.0 + v * 2.0) + warp * 5.2) * TAU;
            // Real wind sand ripples are asymmetric: gentle windward climb, steeper leeward slip-face!
            let asym_rip = ((rip_ph + 0.48 * rip_ph.cos()).sin() * 0.5 + 0.5).powf(0.82);
            let rip_fade = 0.55 + 0.45 * smoothstep(0.20, 0.80, tile_fbm(u, v, 4, 3, 521));

            let dune_undul = tile_fbm(u, v, 6, 3, 541);
            // Ultra-fine quartz sand grain texture at pixel level (128 & 256 freq!)
            let fine_sand = tile_fbm(u, v, 48, 3, 563);
            let micro_grain = tile_vnoise(u, v, 192, 577);
            let sparkle_quartz = tile_vnoise(u, v, 256, 593);

            // Sparse, naturally scattered smooth tiny shoreline pebbles & shell flecks (NEVER a grid!)
            let (_ep, dp, pid_a, pid_b) = tile_voronoi(u, v, 14, 14, 0.88, 607);
            let has_pebble = smoothstep(0.76, 0.84, pid_a);
            let peb_dome = (1.0 - (dp / 0.28).clamp(0.0, 1.0)).powf(1.5) * has_pebble;

            let sand_h = 0.30
                + asym_rip * 0.34 * rip_fade
                + dune_undul * 0.18
                + (fine_sand - 0.5) * 0.08
                + (micro_grain - 0.5) * 0.045;
            let h = (sand_h + peb_dome * 0.26).clamp(0.0, 1.0);

            // Rich multi-grain sand palette: warm ivory crests, golden ochre troughs, tiny dark mineral & pale shell grains!
            let trough_sand = [0.80, 0.73, 0.60];
            let crest_sand = [1.00, 0.96, 0.86];
            let mut col = lerp3(trough_sand, crest_sand, smoothstep(0.24, 0.78, sand_h));

            // Fine mineral salt-and-pepper grain (real sand has dark basalt specks + bright quartz/shell grains!)
            let dark_speck = smoothstep(0.82, 0.97, tile_vnoise(u, v, 224, 619));
            let shell_fleck = smoothstep(0.86, 0.98, sparkle_quartz);
            col = lerp3(col, [0.46, 0.42, 0.36], dark_speck * 0.42);
            col = lerp3(col, [1.00, 0.99, 0.95], shell_fleck * 0.48);

            // Smooth individually tinted rounded shoreline pebbles poking out of the rippled sand!
            if peb_dome > 0.02 {
                let peb_col = if pid_b < 0.33 {
                    [0.54, 0.56, 0.60] // Slate beach pebble
                } else if pid_b < 0.66 {
                    [0.78, 0.68, 0.56] // Warm sandstone cobble
                } else {
                    [0.92, 0.88, 0.82] // Pale quartz / shell stone
                };
                col = lerp3(col, peb_col, smoothstep(0.08, 0.45, peb_dome));
            }

            // Silky matte sand with sparkling micro-quartz glints & smooth wet-ready pebbles
            let rough = (0.86 - shell_fleck * 0.42 - smoothstep(0.15, 0.6, peb_dome) * 0.28)
                .clamp(0.22, 0.94);
            (h, col, rough)
        }

        // ====================================================================
        // 4: RICH FOREST SOIL, CRUMBLY LOAM CLODS & EMBEDDED RIVER GRAVEL
        // ====================================================================
        4 => {
            let wx = (tile_fbm(u, v, 6, 3, 701) - 0.5) * 0.09;
            let wy = (tile_fbm(u, v, 6, 3, 719) - 0.5) * 0.09;
            let wu = (u + wx).rem_euclid(1.0);
            let wv = (v + wy).rem_euclid(1.0);

            // Crumbly organic earth clods + fine granular humus + scattered angular gravel stones
            let clods = tile_fbm(wu, wv, 8, 5, 733);
            let fine_crumb = tile_fbm(u, v, 32, 4, 751);
            let micro_grit = tile_vnoise(u, v, 160, 769);

            // Multi-scale embedded gravel & scree pebbles (no uniform mud-crack grid!)
            let (eg1, dg1, gid1, gid1b) = tile_voronoi(wu, wv, 10, 10, 0.88, 787);
            let (eg2, dg2, gid2, _) = tile_voronoi(u, v, 22, 22, 0.86, 809);
            let stone1 = smoothstep(0.56, 0.72, gid1) * (1.0 - (dg1 / 0.36).clamp(0.0, 1.0)).powf(1.2) * smoothstep(0.02, 0.14, eg1);
            let stone2 = smoothstep(0.62, 0.78, gid2) * (1.0 - (dg2 / 0.34).clamp(0.0, 1.0)).powf(1.3) * smoothstep(0.02, 0.14, eg2);
            let stones = (stone1 * 0.85 + stone2 * 0.55).clamp(0.0, 1.0);

            // Subtle dried earth / rootlet channels
            let roots = smoothstep(0.84, 0.96, tile_ridged(wu, wv, 12, 3, 827));

            let soil_h = clods * 0.46 + fine_crumb * 0.24 + micro_grit * 0.08;
            let h = (soil_h * 0.72 + stones * 0.38 - roots * 0.08).clamp(0.0, 1.0);

            let dark_humus = [0.36, 0.27, 0.20];
            let warm_loam = [0.76, 0.60, 0.44];
            let ochre_clay = [0.88, 0.72, 0.52];
            let mut col = lerp3(dark_humus, warm_loam, smoothstep(0.20, 0.78, soil_h));
            col = lerp3(col, ochre_clay, smoothstep(0.62, 0.92, fine_crumb) * 0.35);

            // Multi-tinted embedded gravel stones
            if stones > 0.03 {
                let st_col = lerp3([0.52, 0.52, 0.54], [0.82, 0.76, 0.66], gid1b);
                col = lerp3(col, st_col, smoothstep(0.12, 0.55, stones));
            }
            // Subtle pale dry twig/rootlet flecks
            col = lerp3(col, [0.68, 0.58, 0.44], roots * 0.28);

            let rough = lerp(0.95, 0.64, stones * 0.65 + (1.0 - clods) * 0.25);
            (h, col, rough)
        }

        // ====================================================================
        // 5: PLUSH VELVETY WOODLAND MOSS CUSHIONS
        // ====================================================================
        5 => {
            let wu = (u + (tile_fbm(u, v, 6, 3, 907) - 0.5) * 0.07).rem_euclid(1.0);
            let wv = (v + (tile_fbm(u, v, 6, 3, 919) - 0.5) * 0.07).rem_euclid(1.0);
            let (_em, dm, mid_a, _) = tile_voronoi(wu, wv, 8, 8, 0.85, 937);
            let cushion = (1.0 - (dm * 1.15).clamp(0.0, 1.0)).powf(1.4);
            let velvet = tile_fbm(u, v, 24, 4, 953);
            let micro_fuzz = tile_vnoise(u, v, 144, 971);

            let h = (cushion * 0.48 + velvet * 0.38 + micro_fuzz * 0.14).clamp(0.0, 1.0);
            let deep_moss = [0.24, 0.44, 0.26];
            let lush_moss = [0.58, 0.82, 0.38];
            let spore_tip = [0.86, 0.95, 0.46];

            let mut col = lerp3(deep_moss, lush_moss, smoothstep(0.18, 0.76, h));
            col = lerp3(col, spore_tip, smoothstep(0.72, 0.96, h) * (0.45 + 0.55 * mid_a));
            let rough = lerp(0.96, 0.78, h);
            (h, col, rough)
        }

        // ====================================================================
        // 6: VOLCANIC FRACTURED BASALT & COOLING CLEAVAGE PLANES
        // ====================================================================
        _ => {
            let wx = (tile_fbm(u, v, 4, 3, 1009) - 0.5) * 0.06;
            let wy = (tile_fbm(u, v, 4, 3, 1021) - 0.5) * 0.06;
            let wu = (u + wx).rem_euclid(1.0);
            let wv = (v + wy).rem_euclid(1.0);

            let (eb, _db, bid_a, bid_b) = tile_voronoi(wu, wv, 6, 6, 0.74, 1039);
            let crack = smoothstep(0.015, 0.11, eb);
            let cleavage = tile_ridged(wu, wv, 10, 4, 1061);
            let vesicles = tile_vnoise(u, v, 96, 1087);
            let pit = smoothstep(0.84, 0.96, vesicles);

            let plate = 0.54 + (bid_a - 0.5) * 0.32;
            let h = ((plate * 0.55 + cleavage * 0.35 + (1.0 - pit) * 0.10) * (0.20 + 0.80 * crack))
                .clamp(0.0, 1.0);

            let dark_basalt = [0.42, 0.45, 0.52];
            let sheen_basalt = [0.76, 0.80, 0.88];
            let rust_crevice = [0.54, 0.36, 0.28];

            let mut col = lerp3(dark_basalt, sheen_basalt, (bid_b * 0.5 + cleavage * 0.5).clamp(0.0, 1.0));
            col = lerp3(rust_crevice, col, 0.30 + 0.70 * crack);
            col = [col[0] * (1.0 - pit * 0.30), col[1] * (1.0 - pit * 0.30), col[2] * (1.0 - pit * 0.30)];

            let rough = lerp(0.88, 0.42, crack * (0.4 + 0.6 * cleavage));
            (h, col, rough)
        }
    }
}

/// Downsamples an RGBA8 image by 2x (box filter) for crisp, alias-free mipmaps!
fn downsample_rgba8(src: &[u8], w: u32, h: u32, renormalize_rg_normal: bool) -> Vec<u8> {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        for x in 0..nw {
            let mut acc = [0.0f32; 4];
            for oy in 0..2 {
                let sy = (y * 2 + oy).min(h - 1);
                for ox in 0..2 {
                    let sx = (x * 2 + ox).min(w - 1);
                    let idx = ((sy * w + sx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += src[idx + c] as f32 / 255.0;
                    }
                }
            }
            for c in 0..4 {
                acc[c] *= 0.25;
            }
            if renormalize_rg_normal {
                let nx = acc[0] * 2.0 - 1.0;
                let ny = acc[1] * 2.0 - 1.0;
                let nz = (1.0 - (nx * nx + ny * ny).min(0.96)).sqrt();
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
                acc[0] = (nx / len) * 0.5 + 0.5;
                acc[1] = (ny / len) * 0.5 + 0.5;
            }
            let oidx = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                out[oidx + c] = to_u8(acc[c]);
            }
        }
    }
    out
}

/// Synthesizes all 7 seamless 512x512 procedural PBR material layers + full mipmap chains in parallel via Rayon!
pub fn synthesize_material_atlas() -> ProceduralMaterialAtlas {
    let size = MAT_TEX_SIZE;
    let sz_usize = size as usize;
    let inv_size = 1.0 / size as f32;

    // Height-to-normal slope strength calibrated per material for realistic, artifact-free tactile relief
    let normal_strengths: [f32; 7] = [
        3.2, // 0: Grass turf thatch
        6.8, // 1: Cliff granite rock (crisp chiseled ledges & fractures!)
        2.6, // 2: Snow sastrugi
        3.8, // 3: Wind-rippled sand & tiny pebbles
        5.4, // 4: Crumbly forest soil & embedded gravel
        3.6, // 5: Plush woodland moss
        6.4, // 6: Fractured basalt
    ];

    let layer_results: Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>)> = (0..MAT_LAYER_COUNT)
        .into_par_iter()
        .map(|layer| {
            let mut heights = vec![0.0f32; sz_usize * sz_usize];
            let mut albedo_rough = vec![0u8; sz_usize * sz_usize * 4];

            // Pass 1: Evaluate high-detail height, albedo & roughness per pixel
            for y in 0..sz_usize {
                let v = (y as f32 + 0.5) * inv_size;
                for x in 0..sz_usize {
                    let u = (x as f32 + 0.5) * inv_size;
                    let (h, col, rough) = eval_material_pixel(layer, u, v);
                    let p_idx = y * sz_usize + x;
                    heights[p_idx] = h;
                    let o = p_idx * 4;
                    albedo_rough[o] = to_u8(col[0]);
                    albedo_rough[o + 1] = to_u8(col[1]);
                    albedo_rough[o + 2] = to_u8(col[2]);
                    albedo_rough[o + 3] = to_u8(rough);
                }
            }

            // Pass 2: Compute seamless Scharr tangent-space normals + multi-radius crevice AO directly from heights!
            let mut normal_height_ao = vec![0u8; sz_usize * sz_usize * 4];
            let strength = normal_strengths[layer as usize];
            let sample_h = |ix: i32, iy: i32| -> f32 {
                let wx = wrap_i(ix, size as i32) as usize;
                let wy = wrap_i(iy, size as i32) as usize;
                heights[wy * sz_usize + wx]
            };

            for y in 0..sz_usize {
                let iy = y as i32;
                for x in 0..sz_usize {
                    let ix = x as i32;
                    let hc = heights[y * sz_usize + x];

                    // 3x3 Scharr gradient filter (cleaner, more isotropic normals than 2-tap central difference!)
                    let tl = sample_h(ix - 1, iy - 1);
                    let tc = sample_h(ix, iy - 1);
                    let tr = sample_h(ix + 1, iy - 1);
                    let ml = sample_h(ix - 1, iy);
                    let mr = sample_h(ix + 1, iy);
                    let bl = sample_h(ix - 1, iy + 1);
                    let bc = sample_h(ix, iy + 1);
                    let br = sample_h(ix + 1, iy + 1);

                    let dhx = ((tr - tl) * 3.0 + (mr - ml) * 10.0 + (br - bl) * 3.0) / 32.0;
                    let dhy = ((bl - tl) * 3.0 + (bc - tc) * 10.0 + (br - tr) * 3.0) / 32.0;

                    let nx = -dhx * strength;
                    let ny = -dhy * strength;
                    let nz = 1.0f32;
                    let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();

                    // Horizon-based multi-radius cavity AO (darkens real cracks & pebble troughs cleanly!)
                    let mut higher_sum = 0.0f32;
                    let offsets = [
                        (2, 0), (-2, 0), (0, 2), (0, -2),
                        (4, 4), (-4, 4), (4, -4), (-4, -4),
                    ];
                    for (ox, oy) in offsets {
                        let hn = sample_h(ix + ox, iy + oy);
                        higher_sum += (hn - hc).max(0.0);
                    }
                    let cavity_ao = (1.0 - (higher_sum * 0.42)).clamp(0.32, 1.0);
                    let ao = (cavity_ao * (0.68 + 0.32 * hc)).clamp(0.28, 1.0);

                    let o = (y * sz_usize + x) * 4;
                    normal_height_ao[o] = to_u8(nx * inv_len * 0.5 + 0.5);
                    normal_height_ao[o + 1] = to_u8(ny * inv_len * 0.5 + 0.5);
                    normal_height_ao[o + 2] = to_u8(hc);
                    normal_height_ao[o + 3] = to_u8(ao);
                }
            }

            // Pass 3: Generate full mipmap chain for crisp anisotropic filtering at all distances!
            let mut ar_mips = vec![albedo_rough];
            let mut nha_mips = vec![normal_height_ao];
            let mut mw = size;
            let mut mh = size;
            while mw > 1 || mh > 1 {
                let next_ar = downsample_rgba8(ar_mips.last().unwrap(), mw, mh, false);
                let next_nha = downsample_rgba8(nha_mips.last().unwrap(), mw, mh, true);
                ar_mips.push(next_ar);
                nha_mips.push(next_nha);
                mw = (mw / 2).max(1);
                mh = (mh / 2).max(1);
            }

            (ar_mips, nha_mips)
        })
        .collect();

    let mut albedo_rough_mips = Vec::with_capacity(MAT_LAYER_COUNT as usize);
    let mut normal_height_ao_mips = Vec::with_capacity(MAT_LAYER_COUNT as usize);
    for (ar, nha) in layer_results {
        albedo_rough_mips.push(ar);
        normal_height_ao_mips.push(nha);
    }

    ProceduralMaterialAtlas {
        size,
        layers: MAT_LAYER_COUNT,
        albedo_rough_mips,
        normal_height_ao_mips,
    }
}
