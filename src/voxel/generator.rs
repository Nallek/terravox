use glam::{IVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::voxel::world::{Chunk, VoxelMat, VoxelWorld, CHUNK_SIZE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldPreset {
    AlpineFjord,
    Archipelago,
    CanyonHighlands,
    VolcanicCaldera,
    FlatCanvas,
}

impl WorldPreset {
    pub const ALL: [WorldPreset; 5] = [
        Self::AlpineFjord,
        Self::Archipelago,
        Self::CanyonHighlands,
        Self::VolcanicCaldera,
        Self::FlatCanvas,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::AlpineFjord => "Alpine Fjord & Peaks",
            Self::Archipelago => "Stylized Archipelago",
            Self::CanyonHighlands => "Stratified Canyons",
            Self::VolcanicCaldera => "Volcanic Caldera",
            Self::FlatCanvas => "Meadow Canvas (Sculpt)",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WorldGenParams {
    pub preset: WorldPreset,
    pub seed: u32,
    pub mountain_height: f32,
    pub roughness: f32,
    pub terrace_strength: f32,
    pub overhang_strength: f32,
    pub sea_level_ratio: f32,
    pub snow_line_ratio: f32,
}

impl Default for WorldGenParams {
    fn default() -> Self {
        Self {
            preset: WorldPreset::AlpineFjord,
            seed: 4219,
            mountain_height: 1.0,
            roughness: 0.55,
            terrace_strength: 0.25,
            overhang_strength: 0.35,
            sea_level_ratio: 0.27,
            snow_line_ratio: 0.66,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RegionShape {
    Circle,
    Box,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RegionSelection {
    pub active: bool,
    pub center: Vec3,
    pub radius_x: f32,
    pub radius_z: f32,
    /// Smooth falloff feather fraction (0.05..0.65)
    pub feather: f32,
    pub shape: RegionShape,
}

impl Default for RegionSelection {
    fn default() -> Self {
        Self {
            active: false,
            center: Vec3::new(128.0, 32.0, 128.0),
            radius_x: 42.0,
            radius_z: 42.0,
            feather: 0.32,
            shape: RegionShape::Circle,
        }
    }
}

impl RegionSelection {
    /// Returns smooth falloff weight in [0.0, 1.0] for world (x, z).
    #[inline]
    pub fn mask_at(&self, x: f32, z: f32) -> f32 {
        let rx = self.radius_x.max(2.0);
        let rz = self.radius_z.max(2.0);
        let nx = (x - self.center.x) / rx;
        let nz = (z - self.center.z) / rz;
        let d = match self.shape {
            RegionShape::Circle => (nx * nx + nz * nz).sqrt(),
            RegionShape::Box => nx.abs().max(nz.abs()),
        };
        if d >= 1.0 {
            return 0.0;
        }
        let inner = (1.0 - self.feather.clamp(0.05, 0.85)).clamp(0.0, 0.95);
        if d <= inner {
            1.0
        } else {
            let t = ((1.0 - d) / (1.0 - inner)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
    }

    pub fn aabb_voxels(&self, world: &VoxelWorld) -> (IVec3, IVec3) {
        let pad = 4;
        let min_x = ((self.center.x - self.radius_x).floor() as i32 - pad).max(0);
        let max_x = ((self.center.x + self.radius_x).ceil() as i32 + pad)
            .min(world.size_x as i32 - 1);
        let min_z = ((self.center.z - self.radius_z).floor() as i32 - pad).max(0);
        let max_z = ((self.center.z + self.radius_z).ceil() as i32 + pad)
            .min(world.size_z as i32 - 1);
        (
            IVec3::new(min_x, 0, min_z),
            IVec3::new(max_x, world.size_y as i32 - 1, max_z),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RegionStamp {
    AlpineMountain,
    VolcanoCaldera,
    MesaPlateau,
    CanyonGorge,
    LakeBasin,
    StoneArchCave,
    TerracedHills,
    CoastalIsland,
    SmoothTerrain,
    FlattenPlateau,
}

impl RegionStamp {
    pub const ALL: [RegionStamp; 10] = [
        Self::AlpineMountain,
        Self::VolcanoCaldera,
        Self::MesaPlateau,
        Self::CanyonGorge,
        Self::LakeBasin,
        Self::StoneArchCave,
        Self::TerracedHills,
        Self::CoastalIsland,
        Self::SmoothTerrain,
        Self::FlattenPlateau,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::AlpineMountain => "Mountain Peak",
            Self::VolcanoCaldera => "Volcano & Caldera",
            Self::MesaPlateau => "Stratified Mesa",
            Self::CanyonGorge => "Winding Canyon",
            Self::LakeBasin => "Lake Basin",
            Self::StoneArchCave => "3D Stone Arch / Cave",
            Self::TerracedHills => "Terraced Hills",
            Self::CoastalIsland => "Island / Atoll",
            Self::SmoothTerrain => "Smooth & Relax",
            Self::FlattenPlateau => "Flatten Plateau",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    BlendReplace,
    AddRaise,
    CarveLower,
    MaxUnion,
}

impl BlendMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::BlendReplace => "Replace (Smooth Blend)",
            Self::AddRaise => "Add / Raise",
            Self::CarveLower => "Carve / Lower",
            Self::MaxUnion => "Max / Union",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RegionStampParams {
    pub stamp: RegionStamp,
    pub seed: u32,
    pub strength: f32,
    pub roughness: f32,
    pub overhang: f32,
    pub blend_mode: BlendMode,
}

impl Default for RegionStampParams {
    fn default() -> Self {
        Self {
            stamp: RegionStamp::AlpineMountain,
            seed: 1337,
            strength: 1.0,
            roughness: 0.55,
            overhang: 0.35,
            blend_mode: BlendMode::BlendReplace,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SculptBrush {
    Raise,
    Carve,
    Smooth,
    Flatten,
    Paint,
}

impl SculptBrush {
    pub fn name(self) -> &'static str {
        match self {
            Self::Raise => "Raise",
            Self::Carve => "Carve / Cave",
            Self::Smooth => "Smooth",
            Self::Flatten => "Flatten",
            Self::Paint => "Paint Mat",
        }
    }
}

// ============================================================================
// Fast Deterministic Value-Gradient Noise (2D & 3D)
// ============================================================================

#[inline]
fn hash2(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut n = (ix.wrapping_mul(374761393))
        .wrapping_add(iz.wrapping_mul(668265263))
        .wrapping_add((seed as i32).wrapping_mul(1442695041)) as u32;
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    n ^= n >> 16;
    (n as f32) * (1.0 / 4294967295.0)
}

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut n = (ix.wrapping_mul(374761393))
        .wrapping_add(iy.wrapping_mul(668265263))
        .wrapping_add(iz.wrapping_mul(2147483647))
        .wrapping_add((seed as i32).wrapping_mul(1442695041)) as u32;
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    n ^= n >> 16;
    (n as f32) * (1.0 / 4294967295.0)
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

pub fn noise2(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = fade(x - ix as f32);
    let fz = fade(z - iz as f32);

    let a = hash2(ix, iz, seed);
    let b = hash2(ix + 1, iz, seed);
    let c = hash2(ix, iz + 1, seed);
    let d = hash2(ix + 1, iz + 1, seed);

    let ab = a + (b - a) * fx;
    let cd = c + (d - c) * fx;
    (ab + (cd - ab) * fz) * 2.0 - 1.0
}

pub fn noise3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = fade(x - ix as f32);
    let fy = fade(y - iy as f32);
    let fz = fade(z - iz as f32);

    let n000 = hash3(ix, iy, iz, seed);
    let n100 = hash3(ix + 1, iy, iz, seed);
    let n010 = hash3(ix, iy + 1, iz, seed);
    let n110 = hash3(ix + 1, iy + 1, iz, seed);
    let n001 = hash3(ix, iy, iz + 1, seed);
    let n101 = hash3(ix + 1, iy, iz + 1, seed);
    let n011 = hash3(ix, iy + 1, iz + 1, seed);
    let n111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    let c00 = n000 + (n100 - n000) * fx;
    let c10 = n010 + (n110 - n010) * fx;
    let c01 = n001 + (n101 - n001) * fx;
    let c11 = n011 + (n111 - n011) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    (c0 + (c1 - c0) * fz) * 2.0 - 1.0
}

pub fn fbm2(x: f32, z: f32, seed: u32, octaves: u32, gain: f32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        // Rotate each octave slightly to eliminate axis-aligned grid artifacts
        let rx = x * freq * 0.8 - z * freq * 0.6;
        let rz = x * freq * 0.6 + z * freq * 0.8;
        sum += noise2(rx, rz, seed.wrapping_add(o * 97)) * amp;
        norm += amp;
        amp *= gain;
        freq *= 2.03;
    }
    sum / norm.max(1e-5)
}

pub fn ridged2(x: f32, z: f32, seed: u32, octaves: u32, gain: f32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    let mut weight = 1.0f32;
    for o in 0..octaves {
        let rx = x * freq * 0.866 - z * freq * 0.5;
        let rz = x * freq * 0.5 + z * freq * 0.866;
        let n = 1.0 - noise2(rx, rz, seed.wrapping_add(o * 131)).abs();
        let ridge = (n * n * weight).clamp(0.0, 1.0);
        weight = (ridge * 1.85).clamp(0.2, 1.0);
        sum += ridge * amp;
        norm += amp;
        amp *= gain;
        freq *= 2.07;
    }
    sum / norm.max(1e-5)
}

pub fn fbm3(x: f32, y: f32, z: f32, seed: u32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        sum += noise3(x * freq, y * freq, z * freq, seed.wrapping_add(o * 71)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.02;
    }
    sum / norm.max(1e-5)
}

#[inline]
fn terrace(h: f32, step_height: f32, strength: f32) -> f32 {
    if strength <= 0.001 {
        return h;
    }
    let scaled = h / step_height;
    let base = scaled.floor();
    let frac = scaled - base;
    // Sharp cliff riser + gently sloped bench
    let smooth_step = if frac < 0.72 {
        (frac / 0.72).powf(0.45) * 0.18
    } else {
        0.18 + ((frac - 0.72) / 0.28).powf(1.6) * 0.82
    };
    let terraced = (base + smooth_step) * step_height;
    h + (terraced - h) * strength
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ============================================================================
// Full World Generation
// ============================================================================

pub fn generate_world(world: &mut VoxelWorld, params: &WorldGenParams) {
    world.sea_level = (world.size_y as f32) * params.sea_level_ratio.clamp(0.08, 0.55);
    world.undo_stack.clear();
    world.redo_stack.clear();

    let sx = world.size_x;
    let sy = world.size_y;
    let sz = world.size_z;
    let sea = world.sea_level;
    let snow_line = (sy as f32) * params.snow_line_ratio;
    let area = sx * sz;

    // 1. Precompute 2D macro heightfield + rock hardness in parallel
    let mut height_map = vec![0.0f32; area];
    let mut hardness_map = vec![0.5f32; area];
    let mut biome_basalt = vec![0.0f32; area];

    height_map
        .par_iter_mut()
        .zip(hardness_map.par_iter_mut())
        .zip(biome_basalt.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((h_out, hard_out), basalt_out))| {
            let x = (i % sx) as f32;
            let z = (i / sx) as f32;
            let nx = (x / sx as f32) * 2.0 - 1.0; // -1..1
            let nz = (z / sz as f32) * 2.0 - 1.0;
            let radial = (nx * nx + nz * nz).sqrt();

            // Domain warp for organic geology
            let wx = fbm2(nx * 2.2, nz * 2.2, params.seed.wrapping_add(11), 3, 0.5) * 0.28;
            let wz = fbm2(nx * 2.2 + 5.7, nz * 2.2 - 3.1, params.seed.wrapping_add(29), 3, 0.5) * 0.28;
            let px = nx + wx;
            let pz = nz + wz;

            let max_h = (sy as f32) * 0.88;
            let m_scale = params.mountain_height.clamp(0.3, 1.8);
            let rough = params.roughness.clamp(0.15, 0.9);

            let (mut h, basalt) = match params.preset {
                WorldPreset::AlpineFjord => {
                    // Horseshoe alpine range wrapping a deep fjord opening toward +Z/+X
                    let ridge = ridged2(px * 2.1, pz * 2.1, params.seed, 5, 0.52);
                    let detail = fbm2(px * 5.0, pz * 5.0, params.seed + 77, 4, 0.5);
                    let edge_falloff = 1.0 - smoothstep(0.65, 1.18, radial);

                    // Winding fjord channel running from center-back toward +Z/+X coast
                    let fjord_center_x = (nz * 2.3).sin() * 0.24 + 0.08;
                    let fjord_dist = (nx - fjord_center_x).abs();
                    let fjord_opening = smoothstep(-0.35, 0.65, nz);
                    let fjord_carve = (1.0 - smoothstep(0.06, 0.34, fjord_dist)) * fjord_opening;

                    // Twin dramatic peaks in the back half (-Z)
                    let peak1 = (1.0 - ((nx + 0.34).powi(2) + (nz + 0.34).powi(2)).sqrt() / 0.58)
                        .clamp(0.0, 1.0)
                        .powf(1.6);
                    let peak2 = (1.0 - ((nx - 0.38).powi(2) + (nz + 0.22).powi(2)).sqrt() / 0.50)
                        .clamp(0.0, 1.0)
                        .powf(1.7);

                    let base = sea - 8.0 + edge_falloff * 24.0;
                    let mountains = (ridge * 38.0 + (peak1 * 34.0 + peak2 * 28.0) * (0.45 + ridge * 0.75)) * m_scale;
                    let raw = base + mountains * edge_falloff + detail * (6.0 * rough) - fjord_carve * 26.0;
                    (raw, 0.0)
                }
                WorldPreset::Archipelago => {
                    let cont = fbm2(px * 2.4, pz * 2.4, params.seed, 4, 0.52);
                    let spires = ridged2(px * 3.4, pz * 3.4, params.seed + 53, 4, 0.55);
                    let edge = 1.0 - smoothstep(0.62, 1.05, radial);
                    let islands = ((cont * 0.5 + 0.5) * edge).powf(1.25);
                    let h = sea - 11.0 + islands * 32.0 + (islands * spires * 44.0 * m_scale);
                    (h, 0.0)
                }
                WorldPreset::CanyonHighlands => {
                    let plateau = fbm2(px * 1.9, pz * 1.9, params.seed, 4, 0.48) * 0.5 + 0.5;
                    let ridge = ridged2(px * 3.0, pz * 3.0, params.seed + 17, 4, 0.5);
                    // Deep meandering river canyon
                    let river_z = (nx * 3.2).sin() * 0.28 + (nx * 6.5).cos() * 0.07;
                    let dist_river = (nz - river_z).abs();
                    let canyon_cut = 1.0 - smoothstep(0.04, 0.24, dist_river);
                    let side_canyon_x = (nz * 3.5).cos() * 0.2;
                    let side_cut = (1.0 - smoothstep(0.03, 0.14, (nx - side_canyon_x).abs()))
                        * smoothstep(-0.1, 0.4, nz);
                    let cut = canyon_cut.max(side_cut * 0.85);
                    let raw = sea + 16.0 + (plateau * 26.0 + ridge * 22.0) * m_scale - cut * 34.0;
                    let h = terrace(raw, 7.5, (params.terrace_strength + 0.45).min(0.85));
                    (h, 0.0)
                }
                WorldPreset::VolcanicCaldera => {
                    let ridge = ridged2(px * 2.8, pz * 2.8, params.seed, 5, 0.55);
                    let edge = 1.0 - smoothstep(0.68, 1.08, radial);
                    let cone = (1.0 - (radial / 0.62).clamp(0.0, 1.0)).powf(1.25);
                    let crater = (1.0 - smoothstep(0.06, 0.21, radial)) * 32.0;
                    let h = sea - 8.0 + edge * 18.0 + (cone * 56.0 + ridge * 22.0 * edge) * m_scale - crater;
                    let b = smoothstep(0.45, 0.15, radial);
                    (h, b)
                }
                WorldPreset::FlatCanvas => {
                    let gentle = fbm2(nx * 2.2, nz * 2.2, params.seed, 3, 0.45) * 4.5;
                    let coast = smoothstep(0.75, 1.08, radial) * 16.0;
                    (sea + 8.5 + gentle - coast, 0.0)
                }
            };

            if params.preset != WorldPreset::CanyonHighlands {
                h = terrace(h, 9.0, params.terrace_strength);
            }

            *h_out = h.clamp(3.0, max_h);
            *hard_out = (0.3 + 0.5 * (fbm2(nx * 4.0, nz * 4.0, params.seed + 303, 3, 0.5) * 0.5 + 0.5))
                .clamp(0.15, 0.95);
            *basalt_out = basalt;
        });

    world.rock_hardness.copy_from_slice(&hardness_map);
    world.water_depth.fill(0.0);
    world.wetness.fill(0.0);
    world.flow_wear.fill(0.0);

    // 2. Populate 3D Voxel Chunks in parallel (including 3D cliff overhangs, strata ledges, & natural arch!)
    let chunks_x = world.chunks_x;
    let chunks_z = world.chunks_z;
    let overhang = params.overhang_strength;
    let seed = params.seed;
    let preset = params.preset;

    world.chunks.par_iter_mut().enumerate().for_each(|(cidx, chunk)| {
        let layer = chunks_x * chunks_z;
        let cy = cidx / layer;
        let rem = cidx % layer;
        let cz = rem / chunks_x;
        let cx = rem % chunks_x;

        let ox = cx * CHUNK_SIZE;
        let oy = cy * CHUNK_SIZE;
        let oz = cz * CHUNK_SIZE;

        for lz in 0..CHUNK_SIZE {
            let gz = oz + lz;
            for lx in 0..CHUNK_SIZE {
                let gx = ox + lx;
                let i2 = gx + gz * sx;
                let h = height_map[i2];
                let basalt_w = biome_basalt[i2];

                // Approximate local slope from heightmap neighbors
                let hx0 = height_map[gx.saturating_sub(1) + gz * sx];
                let hx1 = height_map[(gx + 1).min(sx - 1) + gz * sx];
                let hz0 = height_map[gx + gz.saturating_sub(1) * sx];
                let hz1 = height_map[gx + (gz + 1).min(sz - 1) * sx];
                let slope = (((hx1 - hx0) * 0.5).powi(2) + ((hz1 - hz0) * 0.5).powi(2)).sqrt();

                for ly in 0..CHUNK_SIZE {
                    let gy = oy + ly;
                    let y = gy as f32;
                    let lidx = Chunk::idx(lx, ly, lz);

                    // Base heightfield SDF: y - h (negative below surface, positive above)
                    let mut sdf = y - h;

                    // Add true 3D voxel overhangs & strata sculpting on steeper cliffs
                    if overhang > 0.01 && (y - h).abs() < 12.0 && slope > 0.55 {
                        let n3 = fbm3(
                            gx as f32 * 0.055,
                            y * 0.09,
                            gz as f32 * 0.055,
                            seed.wrapping_add(509),
                            3,
                        );
                        let strata = (y * 0.35).sin() * 0.35;
                        let cliff_factor = ((slope - 0.55) * 0.85).clamp(0.0, 1.0);
                        sdf += (n3 * 4.2 + strata * 1.4) * overhang * cliff_factor;
                    }

                    // For AlpineFjord, sculpt a signature natural coastal stone arch near the fjord mouth!
                    if preset == WorldPreset::AlpineFjord {
                        let arch_cx = sx as f32 * 0.60;
                        let arch_cz = sz as f32 * 0.68;
                        let arch_cy = sea + 5.5;
                        let dx = (gx as f32 - arch_cx) / 14.0;
                        let dz = (gz as f32 - arch_cz) / 8.0;
                        let dy = (y - arch_cy) / 11.0;
                        // Torus/arch bridge SDF
                        let bridge_outer = ((dx * dx + dy * dy).sqrt() - 0.88).abs() - 0.34;
                        let bridge_slab = dz.abs() - 0.65;
                        let bridge_sdf = bridge_outer.max(bridge_slab) * 9.0;
                        if y > sea - 6.0 && dy > -0.35 {
                            sdf = sdf.min(bridge_sdf);
                        }
                        // Carve clean tunnel under arch
                        let hole = ((gx as f32 - arch_cx).powi(2) / (9.0 * 9.0)
                            + (y - (sea + 2.0)).powi(2) / (7.5 * 7.5))
                        .sqrt()
                            - 1.0;
                        if (gz as f32 - arch_cz).abs() < 10.0 && hole < 0.0 {
                            sdf = sdf.max(-hole * 7.0);
                        }
                    }

                    // Keep bottom floor solid and top ceiling air
                    if gy <= 1 {
                        sdf = -4.0;
                    } else if gy >= sy - 2 {
                        sdf = 4.0;
                    }

                    chunk.sdf[lidx] = sdf.clamp(-8.0, 8.0);
                    chunk.sediment[lidx] = 0.0;
                    chunk.mat[lidx] = choose_material(y, h, slope, sea, snow_line, basalt_w, gx, gz, seed) as u8;
                }
            }
        }
        chunk.dirty = true;
    });

    world.recompute_surface_heights();
    // Initialize static water depth below sea level
    for i in 0..area {
        let wd = (world.sea_level - world.surface_height[i]).max(0.0);
        world.water_depth[i] = wd;
    }
}

#[inline]
fn choose_material(
    y: f32,
    surface_h: f32,
    slope: f32,
    sea: f32,
    snow_line: f32,
    basalt_w: f32,
    gx: usize,
    gz: usize,
    seed: u32,
) -> VoxelMat {
    let jitter = noise2(gx as f32 * 0.06, gz as f32 * 0.06, seed.wrapping_add(811)) * 3.5;

    if basalt_w > 0.45 && y > sea + 1.0 {
        if y > snow_line + 8.0 + jitter && slope < 1.1 {
            return VoxelMat::Snow;
        }
        return VoxelMat::Basalt;
    }

    // Steep slopes become exposed stratified cliff rock
    if slope > 1.25 {
        return VoxelMat::Rock;
    }

    // Underwater & beach shoreline
    if y < sea + 2.0 + jitter * 0.35 {
        return if slope > 0.85 {
            VoxelMat::Moss
        } else {
            VoxelMat::Sand
        };
    }

    // High alpine snow
    if y > snow_line + jitter {
        return if slope > 0.95 {
            VoxelMat::Rock
        } else {
            VoxelMat::Snow
        };
    }

    // Sub-alpine rock & scree transition
    if y > snow_line - 9.0 + jitter && slope > 0.72 {
        return VoxelMat::Rock;
    }

    // Lush moss near damp lowlands or steeper shady banks
    if y < sea + 6.5 && slope > 0.62 {
        return VoxelMat::Moss;
    }

    // Slight buried dirt below top surface
    if surface_h - y > 2.5 {
        return VoxelMat::Rock;
    }

    VoxelMat::Grass
}

// ============================================================================
// Region Selection & Localized Regeneration ("Put a mountain here!")
// ============================================================================

pub fn apply_region_stamp(
    world: &mut VoxelWorld,
    region: &RegionSelection,
    params: &RegionStampParams,
    snow_line_ratio: f32,
) {
    if !region.active {
        return;
    }

    let (min_v, max_v) = region.aabb_voxels(world);
    world.push_undo_for_aabb(format!("Region: {}", params.stamp.name()), min_v, max_v);

    let min_x = min_v.x as usize;
    let max_x = max_v.x as usize;
    let min_z = min_v.z as usize;
    let max_z = max_v.z as usize;
    let sy = world.size_y;
    let sea = world.sea_level;
    let snow_line = (sy as f32) * snow_line_ratio;

    // Special case: SmoothTerrain operates on existing SDF in 3D
    if params.stamp == RegionStamp::SmoothTerrain {
        smooth_region_sdf(world, region, min_x, max_x, min_z, max_z, params.strength);
        world.mark_region_dirty(min_v, max_v);
        world.recompute_surface_heights_rect(min_x, min_z, max_x, max_z);
        return;
    }

    // Sample reference center height
    let cx_i = (region.center.x.round() as usize).clamp(0, world.size_x - 1);
    let cz_i = (region.center.z.round() as usize).clamp(0, world.size_z - 1);
    let center_h = world.surface_height[world.idx_2d(cx_i, cz_i)].max(sea + 2.0);
    let avg_r = 0.5 * (region.radius_x + region.radius_z);

    // Pre-snapshot existing surface height inside the box
    let bw = max_x - min_x + 1;
    let bd = max_z - min_z + 1;
    let mut old_h = vec![0.0f32; bw * bd];
    for z in min_z..=max_z {
        for x in min_x..=max_x {
            old_h[(x - min_x) + (z - min_z) * bw] = world.surface_height[world.idx_2d(x, z)];
        }
    }

    let seed = params.seed;
    let strength = params.strength.clamp(0.2, 2.2);
    let rough = params.roughness.clamp(0.1, 1.0);
    let overhang = params.overhang.clamp(0.0, 1.0);

    // Special case: 3D Stone Arch / Cave directly modifies 3D SDF!
    if params.stamp == RegionStamp::StoneArchCave {
        let arch_len = avg_r * 0.72;
        let arch_thick = (avg_r * 0.24).clamp(4.0, 11.0);
        let arch_h = (avg_r * 0.52 * strength).clamp(10.0, (sy as f32) * 0.55);
        let base_y = center_h.max(sea - 2.0);
        let angle = (seed as f32 * 0.73) % std::f32::consts::TAU;
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        for z in min_z..=max_z {
            for x in min_x..=max_x {
                let m = region.mask_at(x as f32, z as f32);
                if m <= 0.001 {
                    continue;
                }
                let dx = x as f32 - region.center.x;
                let dz = z as f32 - region.center.z;
                // Rotate into arch local frame (u along span, v across thickness)
                let u = dx * cos_a - dz * sin_a;
                let v = dx * sin_a + dz * cos_a;

                for y in 2..(sy - 2) {
                    let yf = y as f32;
                    let cur = world.get_sdf(x as i32, y as i32, z as i32);
                    let n3 = fbm3(x as f32 * 0.08, yf * 0.08, z as f32 * 0.08, seed, 3) * 2.5 * rough;

                    let new_sdf = match params.blend_mode {
                        BlendMode::CarveLower => {
                            // Carve a sweeping 3D cavern tunnel straight through the region
                            let tunnel_r = (arch_thick * 1.15 * strength).clamp(4.0, 18.0);
                            let dy = yf - (base_y - 2.0);
                            let d_cyl = (v * v + dy * dy).sqrt() - tunnel_r + n3;
                            let d_span = u.abs() - arch_len;
                            let d_cave = d_cyl.max(d_span);
                            cur.max(-d_cave * m)
                        }
                        _ => {
                            // Build dramatic natural rock arch + tunnel underneath
                            let dy = yf - base_y;
                            let ellipse_r = ((u / arch_len).powi(2) + (dy / arch_h).powi(2)).sqrt();
                            let ring = (ellipse_r - 0.85).abs() * arch_len - arch_thick + n3;
                            let slab = v.abs() - arch_thick * 0.85 + n3 * 0.6;
                            let mut arch_sdf = ring.max(slab);
                            // Cut bottom below ground smoothly
                            if dy < -4.0 {
                                arch_sdf = arch_sdf.max(-(dy + 6.0));
                            }
                            let combined = cur.min(arch_sdf);
                            // Also carve tunnel opening beneath the arch
                            let hole_r = ((u / (arch_len * 0.56)).powi(2) + ((dy - 1.0) / (arch_h * 0.62)).powi(2)).sqrt() - 1.0;
                            let hole_sdf = (hole_r * arch_len * 0.5 + n3 * 0.5).max(v.abs() - arch_thick * 1.35);
                            let arched = combined.max(-hole_sdf);
                            cur + (arched - cur) * m
                        }
                    };

                    if (new_sdf - cur).abs() > 0.01 {
                        world.set_sdf(x, y, z, new_sdf.clamp(-8.0, 8.0));
                        if new_sdf <= 0.5 && cur > 0.0 {
                            let mat = if yf > snow_line {
                                VoxelMat::Snow
                            } else if yf < sea + 3.0 {
                                VoxelMat::Moss
                            } else {
                                VoxelMat::Rock
                            };
                            let cidx = world.chunk_index(x / CHUNK_SIZE, y / CHUNK_SIZE, z / CHUNK_SIZE);
                            let lidx = Chunk::idx(x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE);
                            world.chunks[cidx].mat[lidx] = mat as u8;
                        }
                    }
                }
            }
        }
        world.mark_region_dirty(min_v, max_v);
        world.recompute_surface_heights_rect(min_x, min_z, max_x, max_z);
        return;
    }

    // Height + 3D overhang stamps
    let mut target_h = vec![0.0f32; bw * bd];
    let mut stamp_basalt = vec![0.0f32; bw * bd];

    for z in min_z..=max_z {
        for x in min_x..=max_x {
            let li = (x - min_x) + (z - min_z) * bw;
            let oh = old_h[li];
            let m = region.mask_at(x as f32, z as f32);
            if m <= 0.0005 {
                target_h[li] = oh;
                continue;
            }

            let lx = (x as f32 - region.center.x) / region.radius_x.max(2.0); // -1..1
            let lz = (z as f32 - region.center.z) / region.radius_z.max(2.0);
            let r = (lx * lx + lz * lz).sqrt();

            // Domain warp inside stamp for organic natural look
            let wx = fbm2(lx * 2.5, lz * 2.5, seed.wrapping_add(13), 3, 0.5) * 0.22;
            let wz = fbm2(lx * 2.5 + 3.7, lz * 2.5 - 2.1, seed.wrapping_add(37), 3, 0.5) * 0.22;
            let px = lx + wx;
            let pz = lz + wz;

            let max_elev = (sy as f32) - 5.0;
            let mut basalt = 0.0f32;

            let feature_h = match params.stamp {
                RegionStamp::AlpineMountain => {
                    let cone = (1.0 - r.clamp(0.0, 1.0)).powf(1.35);
                    let ridge = ridged2(px * 2.4, pz * 2.4, seed, 5, 0.54);
                    let spur = ridged2(px * 4.5, pz * 4.5, seed + 91, 3, 0.5);
                    let peak_boost = 44.0 * strength;
                    let delta = cone * peak_boost * (0.38 + ridge * 0.72 + spur * 0.18 * rough);
                    match params.blend_mode {
                        BlendMode::AddRaise => oh + delta,
                        BlendMode::CarveLower => oh - delta * 0.7,
                        BlendMode::MaxUnion => oh.max(center_h.max(sea) + delta),
                        BlendMode::BlendReplace => sea.max(center_h - 4.0) + delta,
                    }
                }
                RegionStamp::VolcanoCaldera => {
                    let cone = (1.0 - r.clamp(0.0, 1.0)).powf(1.15);
                    let ridge = ridged2(px * 3.0, pz * 3.0, seed, 4, 0.52);
                    let crater = (1.0 - smoothstep(0.10, 0.34, r)) * (26.0 * strength);
                    let delta = cone * (48.0 * strength) * (0.72 + ridge * 0.38 * rough) - crater;
                    basalt = smoothstep(0.95, 0.25, r);
                    match params.blend_mode {
                        BlendMode::AddRaise => oh + delta,
                        BlendMode::CarveLower => oh - delta.abs() * 0.6,
                        BlendMode::MaxUnion => oh.max(sea + 4.0 + delta),
                        BlendMode::BlendReplace => sea + 2.0 + delta,
                    }
                }
                RegionStamp::MesaPlateau => {
                    let plateau_r = (px * px + pz * pz).sqrt();
                    let top_mask = 1.0 - smoothstep(0.45, 0.78, plateau_r);
                    let detail = fbm2(px * 4.5, pz * 4.5, seed, 3, 0.5) * 3.0 * rough;
                    let raw = center_h + top_mask * (28.0 * strength) + detail;
                    let h_t = terrace(raw, 6.5, 0.68);
                    match params.blend_mode {
                        BlendMode::AddRaise => oh + (h_t - center_h).max(0.0),
                        BlendMode::CarveLower => oh - (h_t - center_h).max(0.0),
                        BlendMode::MaxUnion => oh.max(h_t),
                        BlendMode::BlendReplace => h_t,
                    }
                }
                RegionStamp::CanyonGorge => {
                    let angle = (seed as f32 * 1.17) % std::f32::consts::TAU;
                    let u = lx * angle.cos() - lz * angle.sin();
                    let v = lx * angle.sin() + lz * angle.cos();
                    let meander = (u * 3.4).sin() * 0.24 + fbm2(u * 3.0, v * 3.0, seed, 3, 0.5) * 0.12;
                    let dist = (v - meander).abs();
                    let cut = (1.0 - smoothstep(0.08, 0.42, dist)) * (1.0 - smoothstep(0.75, 1.0, u.abs()));
                    let stepped = terrace(oh - cut * 28.0 * strength, 5.5, 0.45);
                    stepped.max(3.5)
                }
                RegionStamp::LakeBasin => {
                    let bowl = (1.0 - (r * r).clamp(0.0, 1.0)).powf(1.3);
                    let rim = fbm2(px * 3.5, pz * 3.5, seed, 3, 0.5) * 3.0 * rough;
                    let depth = 20.0 * strength;
                    let floor = (sea - 9.0 * strength).max(3.5);
                    let target = oh.min(sea + 1.5) - bowl * depth + rim * (1.0 - bowl);
                    match params.blend_mode {
                        BlendMode::CarveLower | BlendMode::BlendReplace => {
                            oh - bowl * (oh - floor).max(depth * 0.65) + rim * 0.4
                        }
                        _ => target.max(3.5),
                    }
                }
                RegionStamp::TerracedHills => {
                    let hills = (fbm2(px * 2.6, pz * 2.6, seed, 4, 0.5) * 0.5 + 0.5) * 26.0 * strength;
                    let raw = sea + 4.0 + hills;
                    let h_t = terrace(raw, 5.0, 0.72);
                    match params.blend_mode {
                        BlendMode::AddRaise => oh + hills * 0.5,
                        BlendMode::MaxUnion => oh.max(h_t),
                        _ => h_t,
                    }
                }
                RegionStamp::CoastalIsland => {
                    let dome = (1.0 - smoothstep(0.15, 0.92, (px * px + pz * pz).sqrt())).powf(1.2);
                    let ridge = ridged2(px * 3.2, pz * 3.2, seed, 4, 0.5);
                    let raw = sea - 7.0 + dome * (24.0 + ridge * 24.0 * rough) * strength;
                    match params.blend_mode {
                        BlendMode::MaxUnion => oh.max(raw),
                        _ => raw,
                    }
                }
                RegionStamp::FlattenPlateau => {
                    let jitter = fbm2(px * 5.0, pz * 5.0, seed, 2, 0.5) * 0.6 * rough;
                    center_h + jitter
                }
                RegionStamp::SmoothTerrain | RegionStamp::StoneArchCave => oh,
            };

            target_h[li] = (oh + (feature_h - oh) * m).clamp(3.0, max_elev);
            stamp_basalt[li] = basalt * m;
        }
    }

    // Write updated 3D SDF & materials inside the region AABB
    for z in min_z..=max_z {
        for x in min_x..=max_x {
            let m = region.mask_at(x as f32, z as f32);
            if m <= 0.0005 {
                continue;
            }
            let li = (x - min_x) + (z - min_z) * bw;
            let th = target_h[li];
            let basalt_w = stamp_basalt[li];

            let hx0 = target_h[(x - min_x).saturating_sub(1) + (z - min_z) * bw];
            let hx1 = target_h[((x - min_x) + 1).min(bw - 1) + (z - min_z) * bw];
            let hz0 = target_h[(x - min_x) + (z - min_z).saturating_sub(1) * bw];
            let hz1 = target_h[(x - min_x) + ((z - min_z) + 1).min(bd - 1) * bw];
            let slope = (((hx1 - hx0) * 0.5).powi(2) + ((hz1 - hz0) * 0.5).powi(2)).sqrt();

            for y in 2..(sy - 2) {
                let yf = y as f32;
                let cur = world.get_sdf(x as i32, y as i32, z as i32);
                let mut new_sdf = yf - th;

                if overhang > 0.01 && (yf - th).abs() < 11.0 && slope > 0.55 {
                    let n3 = fbm3(
                        x as f32 * 0.06,
                        yf * 0.095,
                        z as f32 * 0.06,
                        seed.wrapping_add(401),
                        3,
                    );
                    let strata = (yf * 0.4).sin() * 0.35;
                    let cf = ((slope - 0.55) * 0.85).clamp(0.0, 1.0);
                    new_sdf += (n3 * 3.8 + strata * 1.4) * overhang * cf;
                }

                let blended = (cur + (new_sdf - cur) * m).clamp(-8.0, 8.0);
                world.set_sdf(x, y, z, blended);

                if blended <= 1.5 && m > 0.25 {
                    let mat = choose_material(yf, th, slope, sea, snow_line, basalt_w, x, z, seed);
                    let cidx = world.chunk_index(x / CHUNK_SIZE, y / CHUNK_SIZE, z / CHUNK_SIZE);
                    let lidx = Chunk::idx(x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE);
                    world.chunks[cidx].mat[lidx] = mat as u8;
                    world.chunks[cidx].sediment[lidx] *= 1.0 - m * 0.8;
                }
            }
        }
    }

    world.mark_region_dirty(min_v, max_v);
    world.recompute_surface_heights_rect(min_x, min_z, max_x, max_z);
}

fn smooth_region_sdf(
    world: &mut VoxelWorld,
    region: &RegionSelection,
    min_x: usize,
    max_x: usize,
    min_z: usize,
    max_z: usize,
    strength: f32,
) {
    let sy = world.size_y;
    let bw = max_x - min_x + 1;
    let bd = max_z - min_z + 1;
    let mut smoothed = vec![0.0f32; bw * bd * sy];

    for y in 2..(sy - 2) {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            acc += world.get_sdf(x as i32 + dx, y as i32 + dy, z as i32 + dz);
                            cnt += 1.0;
                        }
                    }
                }
                smoothed[(x - min_x) + (z - min_z) * bw + y * bw * bd] = acc / cnt;
            }
        }
    }

    let k = (0.55 * strength).clamp(0.1, 0.95);
    for y in 2..(sy - 2) {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                let m = region.mask_at(x as f32, z as f32);
                if m <= 0.001 {
                    continue;
                }
                let cur = world.get_sdf(x as i32, y as i32, z as i32);
                let avg = smoothed[(x - min_x) + (z - min_z) * bw + y * bw * bd];
                world.set_sdf(x, y, z, (cur + (avg - cur) * m * k).clamp(-8.0, 8.0));
            }
        }
    }
}

// ============================================================================
// Granular 3D Voxel Sculpting Brush
// ============================================================================

pub fn apply_sculpt_brush(
    world: &mut VoxelWorld,
    brush: SculptBrush,
    center: Vec3,
    radius: f32,
    strength: f32,
    paint_mat: VoxelMat,
    flatten_y: f32,
) {
    let r = radius.clamp(1.5, 48.0);
    let min_v = IVec3::new(
        ((center.x - r - 1.0).floor() as i32).max(1),
        ((center.y - r - 1.0).floor() as i32).max(2),
        ((center.z - r - 1.0).floor() as i32).max(1),
    );
    let max_v = IVec3::new(
        ((center.x + r + 1.0).ceil() as i32).min(world.size_x as i32 - 2),
        ((center.y + r + 1.0).ceil() as i32).min(world.size_y as i32 - 3),
        ((center.z + r + 1.0).ceil() as i32).min(world.size_z as i32 - 2),
    );

    if min_v.x > max_v.x || min_v.y > max_v.y || min_v.z > max_v.z {
        return;
    }

    if brush == SculptBrush::Smooth {
        let mut updates = Vec::new();
        for y in min_v.y..=max_v.y {
            for z in min_v.z..=max_v.z {
                for x in min_v.x..=max_v.x {
                    let d = Vec3::new(x as f32, y as f32, z as f32).distance(center);
                    if d >= r {
                        continue;
                    }
                    let falloff = (1.0 - d / r).powi(2);
                    let mut sum = 0.0;
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            for dx in -1..=1 {
                                sum += world.get_sdf(x + dx, y + dy, z + dz);
                            }
                        }
                    }
                    let cur = world.get_sdf(x, y, z);
                    let avg = sum / 27.0;
                    updates.push((x as usize, y as usize, z as usize, cur + (avg - cur) * falloff * strength * 0.6));
                }
            }
        }
        for (x, y, z, v) in updates {
            world.set_sdf(x, y, z, v.clamp(-8.0, 8.0));
        }
    } else {
        for y in min_v.y..=max_v.y {
            for z in min_v.z..=max_v.z {
                for x in min_v.x..=max_v.x {
                    let p = Vec3::new(x as f32, y as f32, z as f32);
                    let d = p.distance(center);
                    if d >= r {
                        continue;
                    }
                    let falloff = (1.0 - d / r).powi(2);
                    let cur = world.get_sdf(x, y, z);

                    match brush {
                        SculptBrush::Raise => {
                            let next = (cur - falloff * strength * 1.4).clamp(-8.0, 8.0);
                            world.set_sdf(x as usize, y as usize, z as usize, next);
                            if next <= 0.5 && cur > 0.0 {
                                let cidx = world.chunk_index(
                                    x as usize / CHUNK_SIZE,
                                    y as usize / CHUNK_SIZE,
                                    z as usize / CHUNK_SIZE,
                                );
                                let lidx = Chunk::idx(
                                    x as usize % CHUNK_SIZE,
                                    y as usize % CHUNK_SIZE,
                                    z as usize % CHUNK_SIZE,
                                );
                                world.chunks[cidx].mat[lidx] = paint_mat as u8;
                            }
                        }
                        SculptBrush::Carve => {
                            let next = (cur + falloff * strength * 1.6).clamp(-8.0, 8.0);
                            world.set_sdf(x as usize, y as usize, z as usize, next);
                        }
                        SculptBrush::Flatten => {
                            let target_sdf = (y as f32) - flatten_y;
                            let next = cur + (target_sdf - cur) * falloff * strength * 0.45;
                            world.set_sdf(x as usize, y as usize, z as usize, next.clamp(-8.0, 8.0));
                        }
                        SculptBrush::Paint => {
                            if cur <= 1.2 {
                                let cidx = world.chunk_index(
                                    x as usize / CHUNK_SIZE,
                                    y as usize / CHUNK_SIZE,
                                    z as usize / CHUNK_SIZE,
                                );
                                let lidx = Chunk::idx(
                                    x as usize % CHUNK_SIZE,
                                    y as usize % CHUNK_SIZE,
                                    z as usize % CHUNK_SIZE,
                                );
                                world.chunks[cidx].mat[lidx] = paint_mat as u8;
                                world.chunks[cidx].dirty = true;
                            }
                        }
                        SculptBrush::Smooth => {}
                    }
                }
            }
        }
    }

    world.mark_region_dirty(min_v, max_v);
    world.recompute_surface_heights_rect(
        min_v.x as usize,
        min_v.z as usize,
        max_v.x as usize,
        max_v.z as usize,
    );
}
