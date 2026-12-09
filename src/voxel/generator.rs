use glam::{IVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::voxel::world::{Chunk, VoxelMat, VoxelWorld, CHUNK_SIZE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldPreset {
    ScenicRegion,
    AlpineFjord,
    Archipelago,
    CanyonHighlands,
    VolcanicCaldera,
    FlatCanvas,
}

impl WorldPreset {
    pub const ALL: [WorldPreset; 6] = [
        Self::ScenicRegion,
        Self::AlpineFjord,
        Self::Archipelago,
        Self::CanyonHighlands,
        Self::VolcanicCaldera,
        Self::FlatCanvas,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::ScenicRegion => "Sweeping Coastal & Alpine Region",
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
    pub detail: f32,
    pub terrace_strength: f32,
    pub overhang_strength: f32,
    pub sea_level_ratio: f32,
    pub snow_line_ratio: f32,
}

impl Default for WorldGenParams {
    fn default() -> Self {
        Self {
            preset: WorldPreset::ScenicRegion,
            seed: 4219,
            mountain_height: 1.0,
            roughness: 0.52,
            detail: 0.82,
            terrace_strength: 0.14,
            overhang_strength: 0.34,
            sea_level_ratio: 0.24,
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
    pub feather: f32,
    pub shape: RegionShape,
}

impl Default for RegionSelection {
    fn default() -> Self {
        Self {
            active: false,
            center: Vec3::new(192.0, 28.0, 192.0),
            radius_x: 56.0,
            radius_z: 56.0,
            feather: 0.35,
            shape: RegionShape::Circle,
        }
    }
}

impl RegionSelection {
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
            t * t * t * (t * (t * 6.0 - 15.0) + 10.0) // quintic smootherstep for buttery blends!
        }
    }

    pub fn aabb_voxels(&self, world: &VoxelWorld) -> (IVec3, IVec3) {
        let pad = 6;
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
            roughness: 0.48,
            overhang: 0.25,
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
// Fast Smooth Deterministic Noise (2D & 3D) with Soft Ridges (No Needle Spikes!)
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
        let rx = x * freq * 0.8 - z * freq * 0.6;
        let rz = x * freq * 0.6 + z * freq * 0.8;
        sum += noise2(rx, rz, seed.wrapping_add(o * 97)) * amp;
        norm += amp;
        amp *= gain;
        freq *= 2.02;
    }
    sum / norm.max(1e-5)
}

/// Smooth soft-ridged noise (uses sqrt(n^2 + eps) instead of sharp |n| to avoid jagged needle spikes!)
pub fn soft_ridged2(x: f32, z: f32, seed: u32, octaves: u32, gain: f32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    let mut weight = 1.0f32;
    for o in 0..octaves {
        let rx = x * freq * 0.866 - z * freq * 0.5;
        let rz = x * freq * 0.5 + z * freq * 0.866;
        let raw = noise2(rx, rz, seed.wrapping_add(o * 131));
        let soft_abs = (raw * raw + 0.035).sqrt();
        let n = (1.0 - soft_abs).clamp(0.0, 1.0);
        let ridge = (n * n * weight).clamp(0.0, 1.0);
        weight = (ridge * 1.45 + 0.22).clamp(0.22, 1.0);
        sum += ridge * amp;
        norm += amp;
        amp *= gain;
        freq *= 2.04;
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

/// Smooth natural rock-bench terracing with soft beveled transitions
#[inline]
fn smooth_terrace(h: f32, step_height: f32, strength: f32) -> f32 {
    if strength <= 0.001 {
        return h;
    }
    let scaled = h / step_height;
    let base = scaled.floor();
    let frac = scaled - base;
    let bevel = frac - (std::f32::consts::TAU * frac).sin() / std::f32::consts::TAU;
    let terraced = (base + bevel) * step_height;
    h + (terraced - h) * strength
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Blendable 3-tap polish: full smoothing at low detail, preserves crisp crags & ridges at high detail!
fn polish_heightfield(h: &mut [f32], sx: usize, sz: usize, strength: f32) {
    let k = strength.clamp(0.0, 1.0);
    if k <= 0.01 {
        return;
    }
    let mut tmp = vec![0.0f32; sx * sz];
    tmp.par_chunks_mut(sx).enumerate().for_each(|(z, row)| {
        let base = z * sx;
        for x in 0..sx {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(sx - 1);
            let avg = (h[base + xm1] + 6.0 * h[base + x] + h[base + xp1]) * 0.125;
            row[x] = h[base + x] + (avg - h[base + x]) * k;
        }
    });
    h.par_chunks_mut(sx).enumerate().for_each(|(z, row)| {
        let zm1 = z.saturating_sub(1) * sx;
        let z0 = z * sx;
        let zp1 = (z + 1).min(sz - 1) * sx;
        for x in 0..sx {
            let avg = (tmp[zm1 + x] + 6.0 * tmp[z0 + x] + tmp[zp1 + x]) * 0.125;
            row[x] = tmp[z0 + x] + (avg - tmp[z0 + x]) * k;
        }
    });
}

/// Analytical multi-scale geological micro-sculpting (chiseled rock crags, erosion rills & strata shelves)
fn apply_high_fidelity_micro_sculpt(
    h: &mut [f32],
    sx: usize,
    sz: usize,
    sea: f32,
    max_h: f32,
    detail: f32,
    seed: u32,
) {
    let d = detail.clamp(0.0, 1.0);
    if d <= 0.04 {
        return;
    }
    let src = h.to_vec();
    h.par_chunks_mut(sx).enumerate().for_each(|(z, row)| {
        let zm = z.saturating_sub(1) * sx;
        let z0 = z * sx;
        let zp = (z + 1).min(sz - 1) * sx;
        for x in 0..sx {
            let cur = src[z0 + x];
            if cur <= sea - 2.0 {
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(sx - 1);
            let dhx = (src[z0 + xp] - src[z0 + xm]) * 0.5;
            let dhz = (src[zp + x] - src[zm + x]) * 0.5;
            let slope = (dhx * dhx + dhz * dhz).sqrt();

            // Slope-guided crags & alpine erosion rills (gentle beaches stay silky, mountain spurs get crisp!)
            let above_sea = smoothstep(sea + 0.5, sea + 9.0, cur);
            let slope_m = smoothstep(0.16, 0.82, slope);

            let fx = x as f32;
            let fz = z as f32;
            // Mid-scale chiseled crag outcrops
            let crag = (soft_ridged2(fx * 0.042, fz * 0.042, seed.wrapping_add(613), 3, 0.52) - 0.38) * 3.8;
            // Fine drainage rill ribs oriented across slopes
            let rill_warp = fbm2(fx * 0.032, fz * 0.032, seed.wrapping_add(733), 2, 0.5) * 4.0;
            let rill_u = fx * 0.11 + rill_warp;
            let rill_v = fz * 0.11 - rill_warp * 0.7;
            let rills = (soft_ridged2(rill_u, rill_v, seed.wrapping_add(821), 2, 0.5) - 0.45) * 1.9;
            // Subtle crisp hillside undulation so even meadows have natural organic mounds
            let meadow_micro = fbm2(fx * 0.068, fz * 0.068, seed.wrapping_add(919), 3, 0.5) * 1.15;

            let delta = ((crag + rills) * slope_m + meadow_micro * (0.35 + 0.65 * slope_m)) * above_sea * d;
            row[x] = (cur + delta).clamp(3.0, max_h);
        }
    });
}

// ============================================================================
// Full World Generation
// ============================================================================

pub fn generate_world(world: &mut VoxelWorld, params: &WorldGenParams) {
    world.sea_level = (world.size_y as f32) * params.sea_level_ratio.clamp(0.08, 0.55);
    world.snow_line = (world.size_y as f32) * params.snow_line_ratio.clamp(0.35, 0.99);
    world.detail = params.detail.clamp(0.0, 1.0);
    world.undo_stack.clear();
    world.redo_stack.clear();

    let sx = world.size_x;
    let sy = world.size_y;
    let sz = world.size_z;
    let sea = world.sea_level;
    let area = sx * sz;

    let mut height_map = vec![0.0f32; area];
    let mut hardness_map = vec![0.5f32; area];
    let mut biome_basalt = vec![0.0f32; area];
    let mut extra_water_surface = vec![0.0f32; area]; // perched highland lakes / river channels

    height_map
        .par_iter_mut()
        .zip(hardness_map.par_iter_mut())
        .zip(biome_basalt.par_iter_mut())
        .zip(extra_water_surface.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((h_out, hard_out), basalt_out), lake_surf_out))| {
            let x = (i % sx) as f32;
            let z = (i / sx) as f32;
            let nx = (x / sx as f32) * 2.0 - 1.0; // -1..1
            let nz = (z / sz as f32) * 2.0 - 1.0;
            let radial = (nx * nx + nz * nz).sqrt();

            // Broad organic domain warp
            let wx = fbm2(nx * 1.65, nz * 1.65, params.seed.wrapping_add(11), 3, 0.5) * 0.24;
            let wz = fbm2(nx * 1.65 + 5.7, nz * 1.65 - 3.1, params.seed.wrapping_add(29), 3, 0.5) * 0.24;
            let px = nx + wx;
            let pz = nz + wz;

            let max_h = (sy as f32) * 0.88;
            let m_scale = params.mountain_height.clamp(0.35, 1.7);
            let rough = params.roughness.clamp(0.15, 0.85);

            let (mut h, basalt, lake_surf) = match params.preset {
                WorldPreset::ScenicRegion => {
                    // Grand sweeping continental coastal & alpine region:
                    // - Northern & Northwestern Cordillera: majestic snow-capped alpine range & dramatic glacial ridges
                    // - Central Valley & Rolling Foothills: lush emerald meadows, rocky escarpments & a sea-level fjord inlet
                    // - Southeastern Coastal Bay: wide golden beaches, dramatic headlands, natural sea-stacks & turquoise shallows!
                    let continent = smoothstep(0.84, -0.52, nz + nx * 0.16 + wx * 0.55);

                    // Grand Alpine Mountain Cordillera sweeping from NW (-0.8, -0.7) across N to NE (+0.75, -0.55)
                    let alpine_zone = smoothstep(0.18, -0.72, nz + wx * 0.35);
                    let ridge_macro = soft_ridged2(px * 1.75, pz * 1.75, params.seed, 5, 0.52);
                    let ridge_detail = soft_ridged2(px * 3.6, pz * 3.6, params.seed + 19, 4, 0.48);
                    let foothills_noise = fbm2(px * 2.2, pz * 2.2, params.seed + 71, 4, 0.50);
                    let micro = fbm2(px * 6.0, pz * 6.0, params.seed + 143, 3, 0.46);

                    // Signature sweeping massif peaks framing the horizon
                    let peak_nw = (1.0 - (((nx + 0.48) / 0.58).powi(2) + ((nz + 0.52) / 0.48).powi(2)).sqrt())
                        .clamp(0.0, 1.0)
                        .powf(1.45);
                    let peak_n = (1.0 - (((nx - 0.05) / 0.52).powi(2) + ((nz + 0.62) / 0.44).powi(2)).sqrt())
                        .clamp(0.0, 1.0)
                        .powf(1.4);
                    let peak_ne = (1.0 - (((nx - 0.58) / 0.50).powi(2) + ((nz + 0.38) / 0.48).powi(2)).sqrt())
                        .clamp(0.0, 1.0)
                        .powf(1.5);

                    // Sweeping coastal bay & natural winding fjord lagoon opening cleanly to the south/southeast (+Z)
                    let bay_dx = (nx - 0.12) / 0.82;
                    let bay_dz = (nz - 0.72) / 0.50;
                    let bay_dist = (bay_dx * bay_dx + bay_dz * bay_dz).sqrt();
                    let bay_carve = 1.0 - smoothstep(0.24, 0.94, bay_dist + wx * 0.42);

                    // Organic sea-level fjord inlet winding inland into the lush central valley (no floating water wall!)
                    let inlet_x = -0.14 + (nz + 0.10) * 0.36 + (nz * 3.2).sin() * 0.11 + wx * 0.15;
                    let dist_inlet = (nx - inlet_x).abs();
                    let inlet_len = smoothstep(-0.34, -0.05, nz) * (1.0 - smoothstep(0.42, 0.75, nz));
                    let valley_trough = (1.0 - smoothstep(0.03, 0.24, dist_inlet)) * smoothstep(-0.55, -0.05, nz);
                    let inlet_channel = (1.0 - smoothstep(0.015, 0.11, dist_inlet)) * inlet_len;

                    // Dramatic western & eastern rocky headlands framing the bay
                    let west_headland = (1.0 - (((nx + 0.68) / 0.42).powi(2) + ((nz - 0.32) / 0.44).powi(2)).sqrt())
                        .clamp(0.0, 1.0)
                        .powf(1.45);
                    let east_headland = (1.0 - (((nx - 0.72) / 0.38).powi(2) + ((nz - 0.22) / 0.42).powi(2)).sqrt())
                        .clamp(0.0, 1.0)
                        .powf(1.50);

                    // Picturesque offshore sea-stack islets in the sunlit bay
                    let islet1 = (1.0 - (((nx - 0.28) / 0.14).powi(2) + ((nz - 0.68) / 0.13).powi(2)).sqrt())
                        .clamp(0.0, 1.0)
                        .powf(1.35);
                    let islet2 = (1.0 - (((nx + 0.32) / 0.11).powi(2) + ((nz - 0.74) / 0.11).powi(2)).sqrt())
                        .clamp(0.0, 1.0)
                        .powf(1.45);

                    let base_land = sea - 10.5 + continent * 22.0;
                    let foothills = (foothills_noise * 0.5 + 0.5) * 16.0 * continent;
                    let range_lift = (alpine_zone * 22.0 + peak_nw * 34.0 + peak_n * 38.0 + peak_ne * 28.0)
                        * (0.34 + ridge_macro * 0.72 + ridge_detail * 0.22 * rough)
                        * m_scale;
                    let headlands = (west_headland * 26.0 + east_headland * 23.0) * (0.55 + 0.48 * ridge_detail);
                    let islets = (islet1 * 21.0 + islet2 * 16.0) * (0.62 + 0.42 * ridge_detail);

                    let mut raw = base_land + foothills + range_lift + headlands + islets + micro * (3.5 * rough);
                    raw -= bay_carve * 25.0;
                    raw -= valley_trough * 13.0 + inlet_channel * 16.5;

                    // Gently descend at the outer coastal rim so sea blends into the horizon cleanly
                    let south_ocean = smoothstep(0.82, 1.02, nz) * 18.0;
                    let side_coast = smoothstep(0.88, 1.06, nx.abs()) * 14.0 * smoothstep(-0.15, 0.55, nz);
                    raw -= south_ocean + side_coast;

                    (raw, 0.0, 0.0)
                }
                WorldPreset::AlpineFjord => {
                    let ridge = soft_ridged2(px * 1.9, pz * 1.9, params.seed, 5, 0.48);
                    let detail = fbm2(px * 4.2, pz * 4.2, params.seed + 77, 4, 0.46);
                    let edge_falloff = 1.0 - smoothstep(0.66, 1.15, radial);

                    let fjord_center_x = (nz * 2.1).sin() * 0.22 + 0.06;
                    let fjord_dist = (nx - fjord_center_x).abs();
                    let fjord_opening = smoothstep(-0.32, 0.62, nz);
                    let fjord_carve = (1.0 - smoothstep(0.07, 0.36, fjord_dist)) * fjord_opening;

                    let peak1 = (1.0 - ((nx + 0.32).powi(2) + (nz + 0.32).powi(2)).sqrt() / 0.62)
                        .clamp(0.0, 1.0)
                        .powf(1.5);
                    let peak2 = (1.0 - ((nx - 0.36).powi(2) + (nz + 0.22).powi(2)).sqrt() / 0.56)
                        .clamp(0.0, 1.0)
                        .powf(1.6);

                    let base = sea - 9.0 + edge_falloff * 24.0;
                    let mountains = (ridge * 40.0 + (peak1 * 34.0 + peak2 * 28.0) * (0.5 + ridge * 0.65)) * m_scale;
                    let raw = base + mountains * edge_falloff + detail * (4.5 * rough) - fjord_carve * 26.0;
                    (raw, 0.0, 0.0)
                }
                WorldPreset::Archipelago => {
                    let cont = fbm2(px * 2.0, pz * 2.0, params.seed, 4, 0.50);
                    let spires = soft_ridged2(px * 2.8, pz * 2.8, params.seed + 53, 5, 0.52);
                    let edge = 1.0 - smoothstep(0.66, 1.06, radial);
                    let islands = ((cont * 0.5 + 0.5) * edge).powf(1.18);
                    let h = sea - 11.0 + islands * 32.0 + (islands * spires * 56.0 * m_scale);
                    (h, 0.0, 0.0)
                }
                WorldPreset::CanyonHighlands => {
                    let plateau = fbm2(px * 1.7, pz * 1.7, params.seed, 4, 0.46) * 0.5 + 0.5;
                    let ridge = soft_ridged2(px * 2.6, pz * 2.6, params.seed + 17, 4, 0.46);
                    let river_z = (nx * 2.8).sin() * 0.28 + (nx * 5.6).cos() * 0.07;
                    let dist_river = (nz - river_z).abs();
                    let canyon_cut = 1.0 - smoothstep(0.04, 0.24, dist_river);
                    let side_canyon_x = (nz * 3.0).cos() * 0.22;
                    let side_cut = (1.0 - smoothstep(0.03, 0.15, (nx - side_canyon_x).abs()))
                        * smoothstep(-0.15, 0.45, nz);
                    let cut = canyon_cut.max(side_cut * 0.85);
                    let raw = sea + 18.0 + (plateau * 28.0 + ridge * 22.0) * m_scale - cut * 36.0;
                    let h = smooth_terrace(raw, 8.5, (params.terrace_strength + 0.52).min(0.82));
                    (h, 0.0, 0.0)
                }
                WorldPreset::VolcanicCaldera => {
                    let ridge = soft_ridged2(px * 2.5, pz * 2.5, params.seed, 5, 0.50);
                    let edge = 1.0 - smoothstep(0.68, 1.08, radial);
                    let cone = (1.0 - (radial / 0.64).clamp(0.0, 1.0)).powf(1.25);
                    let crater = (1.0 - smoothstep(0.08, 0.24, radial)) * 34.0;
                    let h = sea - 9.0 + edge * 18.0 + (cone * 58.0 + ridge * 22.0 * edge) * m_scale - crater;
                    let b = smoothstep(0.48, 0.16, radial);
                    let crater_lake = if radial < 0.20 { sea + 14.0 } else { 0.0 };
                    (h, b, crater_lake)
                }
                WorldPreset::FlatCanvas => {
                    let gentle = fbm2(nx * 1.9, nz * 1.9, params.seed, 3, 0.45) * 5.0;
                    let south_coast = smoothstep(0.55, 1.0, nz) * 18.0;
                    (sea + 10.0 + gentle - south_coast, 0.0, 0.0)
                }
            };

            if params.preset != WorldPreset::CanyonHighlands {
                h = smooth_terrace(h, 11.0, params.terrace_strength);
            }

            *h_out = h.clamp(3.0, max_h);
            *hard_out = (0.30 + 0.52 * (fbm2(nx * 3.5, nz * 3.5, params.seed + 303, 3, 0.5) * 0.5 + 0.5))
                .clamp(0.15, 0.95);
            *basalt_out = basalt;
            *lake_surf_out = lake_surf;
        });

    // Inject multi-scale geological crags & erosion rills proportional to Detail slider,
    // and apply adaptive polish (smooth at low detail, razor-crisp at high detail!)
    let max_h = (sy as f32) * 0.89;
    apply_high_fidelity_micro_sculpt(&mut height_map, sx, sz, sea, max_h, params.detail, params.seed);
    polish_heightfield(&mut height_map, sx, sz, (1.0 - params.detail * 0.72).clamp(0.12, 1.0));

    world.rock_hardness.copy_from_slice(&hardness_map);
    world.water_depth.fill(0.0);
    world.wetness.fill(0.0);
    world.flow_wear.fill(0.0);

    // 2. Populate 3D Voxel Chunks in parallel (with smooth overhangs & natural coastal sea arch!)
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

                let hx0 = height_map[gx.saturating_sub(1) + gz * sx];
                let hx1 = height_map[(gx + 1).min(sx - 1) + gz * sx];
                let hz0 = height_map[gx + gz.saturating_sub(1) * sx];
                let hz1 = height_map[gx + (gz + 1).min(sz - 1) * sx];
                let slope = (((hx1 - hx0) * 0.5).powi(2) + ((hz1 - hz0) * 0.5).powi(2)).sqrt();

                for ly in 0..CHUNK_SIZE {
                    let gy = oy + ly;
                    let y = gy as f32;
                    let lidx = Chunk::idx(lx, ly, lz);

                    let mut sdf = y - h;

                    // Gentle sculptural 3D cliff overhangs only on steep tall rock faces
                    if overhang > 0.01 && (y - h).abs() < 11.0 && slope > 0.72 {
                        let n3 = fbm3(
                            gx as f32 * 0.042,
                            y * 0.072,
                            gz as f32 * 0.042,
                            seed.wrapping_add(509),
                            3,
                        );
                        let cliff_factor = smoothstep(0.72, 1.55, slope);
                        sdf += n3 * 3.4 * overhang * cliff_factor;
                    }

                    // Natural organic rock arch carved directly into a coastal headland (only for AlpineFjord)
                    if preset == WorldPreset::AlpineFjord {
                        let (arch_cx, arch_cz, span, thick, arch_h) =
                            (sx as f32 * 0.60, sz as f32 * 0.68, 15.0, 6.5, 12.0);
                        let arch_cy = sea + 5.5;
                        let dx = (gx as f32 - arch_cx) / span;
                        let dz = (gz as f32 - arch_cz) / thick;
                        let dy = (y - arch_cy) / arch_h;
                        if dx.abs() < 1.5 && dz.abs() < 1.8 && dy > -0.6 && dy < 1.5 {
                            let n3 = fbm3(gx as f32 * 0.06, y * 0.06, gz as f32 * 0.06, seed + 901, 2) * 1.6;
                            let bridge_outer = ((dx * dx + dy * dy).sqrt() - 0.88).abs() - 0.30;
                            let bridge_slab = dz.abs() - 0.65;
                            let bridge_sdf = bridge_outer.max(bridge_slab) * 9.0 + n3;
                            if y > sea - 6.0 && dy > -0.35 {
                                sdf = smooth_min(sdf, bridge_sdf, 3.5);
                            }
                            let hole = ((gx as f32 - arch_cx).powi(2) / ((span * 0.62).powi(2))
                                + (y - (sea + 2.5)).powi(2) / ((arch_h * 0.66).powi(2)))
                            .sqrt()
                                - 1.0;
                            if (gz as f32 - arch_cz).abs() < thick * 1.4 && hole < 0.0 {
                                sdf = sdf.max(-hole * 7.0);
                            }
                        }
                    }

                    if gy <= 1 {
                        sdf = -4.0;
                    } else if gy >= sy - 2 {
                        sdf = 4.0;
                    }

                    chunk.sdf[lidx] = sdf.clamp(-8.0, 8.0);
                    chunk.sediment[lidx] = 0.0;
                    // Use Auto (0) for natural silky per-pixel biome shading; explicit Basalt for volcanic slopes!
                    chunk.mat[lidx] = if basalt_w > 0.42 && y > sea + 1.0 {
                        VoxelMat::Basalt as u8
                    } else {
                        VoxelMat::Auto as u8
                    };
                }
            }
        }
        chunk.dirty = true;
    });

    world.recompute_surface_heights();
    for i in 0..area {
        let h = world.surface_height[i];
        let ocean_d = (world.sea_level - h).max(0.0);
        let lake_d = if extra_water_surface[i] > h {
            (extra_water_surface[i] - h).max(0.0)
        } else {
            0.0
        };
        let wd = ocean_d.max(lake_d);
        world.water_depth[i] = wd;
        if wd > 0.02 {
            world.wetness[i] = 1.0;
        }
    }
}

#[inline]
fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

// ============================================================================
// Region Selection & Localized Regeneration ("Put a mountain here!")
// ============================================================================

pub fn apply_region_stamp(
    world: &mut VoxelWorld,
    region: &RegionSelection,
    params: &RegionStampParams,
    _snow_line_ratio: f32,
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

    if params.stamp == RegionStamp::SmoothTerrain {
        smooth_region_sdf(world, region, min_x, max_x, min_z, max_z, params.strength);
        world.mark_region_dirty(min_v, max_v);
        world.recompute_surface_heights_rect(min_x, min_z, max_x, max_z);
        return;
    }

    let cx_i = (region.center.x.round() as usize).clamp(0, world.size_x - 1);
    let cz_i = (region.center.z.round() as usize).clamp(0, world.size_z - 1);
    let center_h = world.surface_height[world.idx_2d(cx_i, cz_i)].max(sea + 2.0);
    let avg_r = 0.5 * (region.radius_x + region.radius_z);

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

    // Special case: 3D Stone Arch / Cave directly modifies 3D SDF
    if params.stamp == RegionStamp::StoneArchCave {
        let arch_len = avg_r * 0.72;
        let arch_thick = (avg_r * 0.24).clamp(4.5, 13.0);
        let arch_h = (avg_r * 0.52 * strength).clamp(11.0, (sy as f32) * 0.55);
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
                let u = dx * cos_a - dz * sin_a;
                let v = dx * sin_a + dz * cos_a;

                for y in 2..(sy - 2) {
                    let yf = y as f32;
                    let cur = world.get_sdf(x as i32, y as i32, z as i32);
                    let n3 = fbm3(x as f32 * 0.065, yf * 0.065, z as f32 * 0.065, seed, 3) * 2.2 * rough;

                    let new_sdf = match params.blend_mode {
                        BlendMode::CarveLower => {
                            let tunnel_r = (arch_thick * 1.15 * strength).clamp(4.0, 18.0);
                            let dy = yf - (base_y - 2.0);
                            let d_cyl = (v * v + dy * dy).sqrt() - tunnel_r + n3;
                            let d_span = u.abs() - arch_len;
                            let d_cave = d_cyl.max(d_span);
                            cur.max(-d_cave * m)
                        }
                        _ => {
                            let dy = yf - base_y;
                            let ellipse_r = ((u / arch_len).powi(2) + (dy / arch_h).powi(2)).sqrt();
                            let ring = (ellipse_r - 0.85).abs() * arch_len - arch_thick + n3;
                            let slab = v.abs() - arch_thick * 0.85 + n3 * 0.6;
                            let mut arch_sdf = ring.max(slab);
                            if dy < -4.0 {
                                arch_sdf = arch_sdf.max(-(dy + 6.0));
                            }
                            let combined = smooth_min(cur, arch_sdf, 3.0);
                            let hole_r = ((u / (arch_len * 0.56)).powi(2) + ((dy - 1.0) / (arch_h * 0.62)).powi(2)).sqrt() - 1.0;
                            let hole_sdf = (hole_r * arch_len * 0.5 + n3 * 0.5).max(v.abs() - arch_thick * 1.35);
                            let arched = combined.max(-hole_sdf);
                            cur + (arched - cur) * m
                        }
                    };

                    if (new_sdf - cur).abs() > 0.01 {
                        world.set_sdf(x, y, z, new_sdf.clamp(-8.0, 8.0));
                    }
                }
            }
        }
        world.mark_region_dirty(min_v, max_v);
        world.recompute_surface_heights_rect(min_x, min_z, max_x, max_z);
        return;
    }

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

            let lx = (x as f32 - region.center.x) / region.radius_x.max(2.0);
            let lz = (z as f32 - region.center.z) / region.radius_z.max(2.0);
            let r = (lx * lx + lz * lz).sqrt();

            let wx = fbm2(lx * 2.2, lz * 2.2, seed.wrapping_add(13), 3, 0.5) * 0.22;
            let wz = fbm2(lx * 2.2 + 3.7, lz * 2.2 - 2.1, seed.wrapping_add(37), 3, 0.5) * 0.22;
            let px = lx + wx;
            let pz = lz + wz;

            let max_elev = (sy as f32) - 6.0;
            let mut basalt = 0.0f32;

            let feature_h = match params.stamp {
                RegionStamp::AlpineMountain => {
                    let cone = (1.0 - r.clamp(0.0, 1.0)).powf(1.4);
                    let ridge = soft_ridged2(px * 2.2, pz * 2.2, seed, 5, 0.50);
                    let spur = soft_ridged2(px * 4.0, pz * 4.0, seed + 91, 3, 0.46);
                    let peak_boost = 48.0 * strength;
                    let delta = cone * peak_boost * (0.44 + ridge * 0.62 + spur * 0.14 * rough);
                    match params.blend_mode {
                        BlendMode::AddRaise => oh + delta,
                        BlendMode::CarveLower => oh - delta * 0.7,
                        BlendMode::MaxUnion => oh.max(center_h.max(sea) + delta),
                        BlendMode::BlendReplace => sea.max(center_h - 3.0) + delta,
                    }
                }
                RegionStamp::VolcanoCaldera => {
                    let cone = (1.0 - r.clamp(0.0, 1.0)).powf(1.2);
                    let ridge = soft_ridged2(px * 2.7, pz * 2.7, seed, 4, 0.48);
                    let crater = (1.0 - smoothstep(0.10, 0.34, r)) * (28.0 * strength);
                    let delta = cone * (52.0 * strength) * (0.74 + ridge * 0.32 * rough) - crater;
                    basalt = smoothstep(0.90, 0.25, r);
                    match params.blend_mode {
                        BlendMode::AddRaise => oh + delta,
                        BlendMode::CarveLower => oh - delta.abs() * 0.6,
                        BlendMode::MaxUnion => oh.max(sea + 4.0 + delta),
                        BlendMode::BlendReplace => sea + 2.0 + delta,
                    }
                }
                RegionStamp::MesaPlateau => {
                    let plateau_r = (px * px + pz * pz).sqrt();
                    let top_mask = 1.0 - smoothstep(0.45, 0.80, plateau_r);
                    let detail = fbm2(px * 4.0, pz * 4.0, seed, 3, 0.48) * 2.6 * rough;
                    let raw = center_h + top_mask * (28.0 * strength) + detail;
                    let h_t = smooth_terrace(raw, 7.5, 0.62);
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
                    let meander = (u * 3.0).sin() * 0.24 + fbm2(u * 2.8, v * 2.8, seed, 3, 0.48) * 0.12;
                    let dist = (v - meander).abs();
                    let cut = (1.0 - smoothstep(0.08, 0.44, dist)) * (1.0 - smoothstep(0.75, 1.0, u.abs()));
                    let stepped = smooth_terrace(oh - cut * 28.0 * strength, 6.0, 0.40);
                    stepped.max(3.5)
                }
                RegionStamp::LakeBasin => {
                    let bowl = (1.0 - (r * r).clamp(0.0, 1.0)).powf(1.3);
                    let rim = fbm2(px * 3.2, pz * 3.2, seed, 3, 0.48) * 2.4 * rough;
                    let depth = 20.0 * strength;
                    let floor = (sea - 10.0 * strength).max(3.5);
                    match params.blend_mode {
                        BlendMode::CarveLower | BlendMode::BlendReplace => {
                            oh - bowl * (oh - floor).max(depth * 0.65) + rim * 0.35
                        }
                        _ => (oh.min(sea + 1.5) - bowl * depth + rim * (1.0 - bowl)).max(3.5),
                    }
                }
                RegionStamp::TerracedHills => {
                    let hills = (fbm2(px * 2.4, pz * 2.4, seed, 4, 0.48) * 0.5 + 0.5) * 26.0 * strength;
                    let raw = sea + 4.0 + hills;
                    let h_t = smooth_terrace(raw, 6.0, 0.65);
                    match params.blend_mode {
                        BlendMode::AddRaise => oh + hills * 0.5,
                        BlendMode::MaxUnion => oh.max(h_t),
                        _ => h_t,
                    }
                }
                RegionStamp::CoastalIsland => {
                    let dome = (1.0 - smoothstep(0.15, 0.92, (px * px + pz * pz).sqrt())).powf(1.25);
                    let ridge = soft_ridged2(px * 2.8, pz * 2.8, seed, 4, 0.48);
                    let raw = sea - 7.0 + dome * (24.0 + ridge * 24.0 * rough) * strength;
                    match params.blend_mode {
                        BlendMode::MaxUnion => oh.max(raw),
                        _ => raw,
                    }
                }
                RegionStamp::FlattenPlateau => {
                    let jitter = fbm2(px * 4.5, pz * 4.5, seed, 2, 0.48) * 0.5 * rough;
                    center_h + jitter
                }
                RegionStamp::SmoothTerrain | RegionStamp::StoneArchCave => oh,
            };

            target_h[li] = (oh + (feature_h - oh) * m).clamp(3.0, max_elev);
            stamp_basalt[li] = basalt * m;
        }
    }

    // High-fidelity crags + gentle polish on the stamped heightfield
    apply_high_fidelity_micro_sculpt(
        &mut target_h,
        bw,
        bd,
        sea,
        (sy as f32) - 5.0,
        world.detail * params.roughness.clamp(0.25, 1.0),
        seed,
    );
    polish_heightfield(&mut target_h, bw, bd, (1.0 - world.detail * 0.7).clamp(0.15, 0.95));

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

                if overhang > 0.01 && (yf - th).abs() < 10.0 && slope > 0.72 {
                    let n3 = fbm3(
                        x as f32 * 0.045,
                        yf * 0.075,
                        z as f32 * 0.045,
                        seed.wrapping_add(401),
                        3,
                    );
                    let cf = smoothstep(0.72, 1.55, slope);
                    new_sdf += n3 * 3.2 * overhang * cf;
                }

                let blended = (cur + (new_sdf - cur) * m).clamp(-8.0, 8.0);
                world.set_sdf(x, y, z, blended);

                if blended <= 1.5 && m > 0.25 {
                    let cidx = world.chunk_index(x / CHUNK_SIZE, y / CHUNK_SIZE, z / CHUNK_SIZE);
                    let lidx = Chunk::idx(x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE);
                    world.chunks[cidx].mat[lidx] = if basalt_w > 0.42 {
                        VoxelMat::Basalt as u8
                    } else {
                        VoxelMat::Auto as u8
                    };
                    world.chunks[cidx].sediment[lidx] *= 1.0 - m * 0.8;
                }
            }
        }
    }

    world.mark_region_dirty(min_v, max_v);
    world.recompute_surface_heights_rect(min_x, min_z, max_x, max_z);
    // Reset local water depth inside the stamped region so newly raised mountains don't carry old bay water!
    for z in min_z..=max_z {
        for x in min_x..=max_x {
            let m = region.mask_at(x as f32, z as f32);
            if m > 0.01 {
                let i2 = world.idx_2d(x, z);
                let h = world.surface_height[i2];
                world.water_depth[i2] = (world.sea_level - h).max(0.0);
                world.flow_wear[i2] *= 1.0 - m;
            }
        }
    }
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

    let k = (0.60 * strength).clamp(0.1, 0.95);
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
                            if next <= 0.5 && cur > 0.0 && paint_mat != VoxelMat::Auto {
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
