use glam::{IVec3, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const CHUNK_SIZE: usize = 16;
pub const CHUNK_VOL: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoxelMat {
    /// Natural continuous procedural biome (smooth per-pixel blending in shader, zero stair-stepping)
    Auto = 0,
    Grass = 1,
    Rock = 2,
    Snow = 3,
    Sand = 4,
    Dirt = 5,
    Moss = 6,
    Basalt = 7,
}

impl VoxelMat {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Auto,
            1 => Self::Grass,
            2 => Self::Rock,
            3 => Self::Snow,
            4 => Self::Sand,
            5 => Self::Dirt,
            6 => Self::Moss,
            _ => Self::Basalt,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "Auto Biome",
            Self::Grass => "Lush Grass",
            Self::Rock => "Cliff Stone",
            Self::Snow => "Alpine Snow",
            Self::Sand => "Shore Sand",
            Self::Dirt => "Loam / Talus",
            Self::Moss => "Wet Moss",
            Self::Basalt => "Volcanic Basalt",
        }
    }

    pub const PAINTABLE: [VoxelMat; 8] = [
        VoxelMat::Auto,
        VoxelMat::Grass,
        VoxelMat::Rock,
        VoxelMat::Snow,
        VoxelMat::Sand,
        VoxelMat::Dirt,
        VoxelMat::Moss,
        VoxelMat::Basalt,
    ];
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// Signed distance field: negative = solid, positive = air
    pub sdf: Vec<f32>,
    /// Material ID (VoxelMat as u8; 0 = Auto continuous biome)
    pub mat: Vec<u8>,
    /// Sediment/deposition amount (0..1)
    pub sediment: Vec<f32>,
    #[serde(skip)]
    pub dirty: bool,
}

impl Chunk {
    pub fn new_air() -> Self {
        Self {
            sdf: vec![4.0; CHUNK_VOL],
            mat: vec![VoxelMat::Auto as u8; CHUNK_VOL],
            sediment: vec![0.0; CHUNK_VOL],
            dirty: true,
        }
    }

    #[inline]
    pub fn idx(lx: usize, ly: usize, lz: usize) -> usize {
        lx + (lz * CHUNK_SIZE) + (ly * CHUNK_SIZE * CHUNK_SIZE)
    }
}

#[derive(Clone)]
pub struct ChunkSnapshot {
    pub sdf: Vec<f32>,
    pub mat: Vec<u8>,
    pub sediment: Vec<f32>,
}

#[derive(Clone)]
pub struct UndoEntry {
    pub label: String,
    pub chunks: HashMap<usize, ChunkSnapshot>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RayHit {
    pub pos: Vec3,
    pub normal: Vec3,
    pub dist: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldResolution {
    Fast256,
    Region384,
    Epic512,
    Valley1km,
    Region2km,
    Continent4km,
    Mega8km,
    World16km,
}

impl WorldResolution {
    pub const ALL: [WorldResolution; 8] = [
        Self::Fast256,
        Self::Region384,
        Self::Epic512,
        Self::Valley1km,
        Self::Region2km,
        Self::Continent4km,
        Self::Mega8km,
        Self::World16km,
    ];

    pub fn chunk_dims(self) -> (usize, usize, usize) {
        match self {
            Self::Fast256 => (16, 6, 16),      // 256 x 96 x 256 @ 1m = 0.26 km
            Self::Region384 => (24, 7, 24),    // 384 x 112 x 384 @ 1m = 0.38 km
            Self::Epic512 => (32, 7, 32),      // 512 x 112 x 512 @ 1m = 0.51 km
            Self::Valley1km => (32, 7, 32),    // 512 x 112 x 512 @ 2m = 1.02 km (1.05 km²)
            Self::Region2km => (32, 8, 32),    // 512 x 128 x 512 @ 4m = 2.05 km (4.20 km²)
            Self::Continent4km => (32, 8, 32), // 512 x 128 x 512 @ 8m = 4.10 km (16.8 km²)
            Self::Mega8km => (32, 8, 32),      // 512 x 128 x 512 @ 16m = 8.19 km (67.1 km²)
            Self::World16km => (32, 8, 32),    // 512 x 128 x 512 @ 32m = 16.38 km (268.4 km²)
        }
    }

    pub fn voxel_scale(self) -> f32 {
        match self {
            Self::Fast256 | Self::Region384 | Self::Epic512 => 1.0,
            Self::Valley1km => 2.0,
            Self::Region2km => 4.0,
            Self::Continent4km => 8.0,
            Self::Mega8km => 16.0,
            Self::World16km => 32.0,
        }
    }

    pub fn size_km(self) -> f32 {
        let (cx, _, _) = self.chunk_dims();
        (cx * CHUNK_SIZE) as f32 * self.voxel_scale() / 1000.0
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fast256 => "0.26 km (0.07 km² • 1m/vox Fast)",
            Self::Region384 => "0.38 km (0.15 km² • 1m/vox Default)",
            Self::Epic512 => "0.51 km (0.26 km² • 1m/vox Epic)",
            Self::Valley1km => "1.02 km (1.05 km² • 2m/vox)",
            Self::Region2km => "2.05 km (4.2 km² • 4m/vox)",
            Self::Continent4km => "4.10 km (16.8 km² • 8m/vox)",
            Self::Mega8km => "8.19 km (67.1 km² • 16m/vox)",
            Self::World16km => "16.38 km (268 km² • 32m/vox Open World)",
        }
    }
}

pub struct VoxelWorld {
    pub chunks_x: usize,
    pub chunks_y: usize,
    pub chunks_z: usize,
    pub size_x: usize,
    pub size_y: usize,
    pub size_z: usize,
    pub voxel_scale: f32,
    pub sea_level: f32,
    pub snow_line: f32,
    pub detail: f32,
    pub chunks: Vec<Chunk>,

    // 2D surface fields (size_x * size_z) synced with GPU water/erosion sim
    pub surface_height: Vec<f32>,
    pub water_depth: Vec<f32>,
    pub wetness: Vec<f32>,
    pub flow_wear: Vec<f32>,
    pub rock_hardness: Vec<f32>,

    pub undo_stack: Vec<UndoEntry>,
    pub redo_stack: Vec<UndoEntry>,
}

impl VoxelWorld {
    pub fn new(resolution: WorldResolution) -> Self {
        let (cx, cy, cz) = resolution.chunk_dims();
        let size_x = cx * CHUNK_SIZE;
        let size_y = cy * CHUNK_SIZE;
        let size_z = cz * CHUNK_SIZE;
        let total_chunks = cx * cy * cz;
        let area = size_x * size_z;

        Self {
            chunks_x: cx,
            chunks_y: cy,
            chunks_z: cz,
            size_x,
            size_y,
            size_z,
            voxel_scale: resolution.voxel_scale(),
            sea_level: (size_y as f32) * 0.24,
            snow_line: (size_y as f32) * 0.68,
            detail: 0.82,
            chunks: (0..total_chunks).map(|_| Chunk::new_air()).collect(),
            surface_height: vec![0.0; area],
            water_depth: vec![0.0; area],
            wetness: vec![0.0; area],
            flow_wear: vec![0.0; area],
            rock_hardness: vec![0.5; area],
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    #[inline]
    pub fn chunk_index(&self, cx: usize, cy: usize, cz: usize) -> usize {
        cx + cz * self.chunks_x + cy * self.chunks_x * self.chunks_z
    }

    #[inline]
    pub fn chunk_coords(&self, idx: usize) -> (usize, usize, usize) {
        let layer = self.chunks_x * self.chunks_z;
        let cy = idx / layer;
        let rem = idx % layer;
        let cz = rem / self.chunks_x;
        let cx = rem % self.chunks_x;
        (cx, cy, cz)
    }

    #[inline]
    pub fn idx_2d(&self, x: usize, z: usize) -> usize {
        x + z * self.size_x
    }

    #[inline]
    pub fn get_sdf(&self, x: i32, y: i32, z: i32) -> f32 {
        if y < 0 {
            return -4.0;
        }
        if y >= self.size_y as i32 {
            return 4.0;
        }
        let cx_clamped = x.clamp(0, self.size_x as i32 - 1) as usize;
        let cy_clamped = y as usize;
        let cz_clamped = z.clamp(0, self.size_z as i32 - 1) as usize;

        let chunk_idx = self.chunk_index(
            cx_clamped / CHUNK_SIZE,
            cy_clamped / CHUNK_SIZE,
            cz_clamped / CHUNK_SIZE,
        );
        let l_idx = Chunk::idx(
            cx_clamped % CHUNK_SIZE,
            cy_clamped % CHUNK_SIZE,
            cz_clamped % CHUNK_SIZE,
        );
        self.chunks[chunk_idx].sdf[l_idx]
    }

    #[inline]
    pub fn get_mat(&self, x: i32, y: i32, z: i32) -> VoxelMat {
        let cx_clamped = x.clamp(0, self.size_x as i32 - 1) as usize;
        let cy_clamped = y.clamp(0, self.size_y as i32 - 1) as usize;
        let cz_clamped = z.clamp(0, self.size_z as i32 - 1) as usize;
        let chunk_idx = self.chunk_index(
            cx_clamped / CHUNK_SIZE,
            cy_clamped / CHUNK_SIZE,
            cz_clamped / CHUNK_SIZE,
        );
        let l_idx = Chunk::idx(
            cx_clamped % CHUNK_SIZE,
            cy_clamped % CHUNK_SIZE,
            cz_clamped % CHUNK_SIZE,
        );
        VoxelMat::from_u8(self.chunks[chunk_idx].mat[l_idx])
    }

    #[inline]
    pub fn get_sediment(&self, x: i32, y: i32, z: i32) -> f32 {
        let cx_clamped = x.clamp(0, self.size_x as i32 - 1) as usize;
        let cy_clamped = y.clamp(0, self.size_y as i32 - 1) as usize;
        let cz_clamped = z.clamp(0, self.size_z as i32 - 1) as usize;
        let chunk_idx = self.chunk_index(
            cx_clamped / CHUNK_SIZE,
            cy_clamped / CHUNK_SIZE,
            cz_clamped / CHUNK_SIZE,
        );
        let l_idx = Chunk::idx(
            cx_clamped % CHUNK_SIZE,
            cy_clamped % CHUNK_SIZE,
            cz_clamped % CHUNK_SIZE,
        );
        self.chunks[chunk_idx].sediment[l_idx]
    }

    #[inline]
    pub fn set_sdf(&mut self, x: usize, y: usize, z: usize, sdf: f32) {
        if x >= self.size_x || y >= self.size_y || z >= self.size_z {
            return;
        }
        let cidx = self.chunk_index(x / CHUNK_SIZE, y / CHUNK_SIZE, z / CHUNK_SIZE);
        let lidx = Chunk::idx(x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE);
        let chunk = &mut self.chunks[cidx];
        chunk.sdf[lidx] = sdf;
        chunk.dirty = true;
    }

    #[inline]
    pub fn set_mat(&mut self, x: usize, y: usize, z: usize, mat: VoxelMat) {
        if x >= self.size_x || y >= self.size_y || z >= self.size_z {
            return;
        }
        let cidx = self.chunk_index(x / CHUNK_SIZE, y / CHUNK_SIZE, z / CHUNK_SIZE);
        let lidx = Chunk::idx(x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE);
        let chunk = &mut self.chunks[cidx];
        chunk.mat[lidx] = mat as u8;
        chunk.dirty = true;
    }

    #[inline]
    pub fn set_sediment(&mut self, x: usize, y: usize, z: usize, sed: f32) {
        if x >= self.size_x || y >= self.size_y || z >= self.size_z {
            return;
        }
        let cidx = self.chunk_index(x / CHUNK_SIZE, y / CHUNK_SIZE, z / CHUNK_SIZE);
        let lidx = Chunk::idx(x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE);
        let chunk = &mut self.chunks[cidx];
        chunk.sediment[lidx] = sed.clamp(0.0, 1.0);
        chunk.dirty = true;
    }

    /// Trilinear SDF sample in voxel coordinates
    pub fn sample_sdf_trilinear(&self, p: Vec3) -> f32 {
        let x0 = p.x.floor() as i32;
        let y0 = p.y.floor() as i32;
        let z0 = p.z.floor() as i32;
        let fx = p.x - x0 as f32;
        let fy = p.y - y0 as f32;
        let fz = p.z - z0 as f32;

        let c000 = self.get_sdf(x0, y0, z0);
        let c100 = self.get_sdf(x0 + 1, y0, z0);
        let c010 = self.get_sdf(x0, y0 + 1, z0);
        let c110 = self.get_sdf(x0 + 1, y0 + 1, z0);
        let c001 = self.get_sdf(x0, y0, z0 + 1);
        let c101 = self.get_sdf(x0 + 1, y0, z0 + 1);
        let c011 = self.get_sdf(x0, y0 + 1, z0 + 1);
        let c111 = self.get_sdf(x0 + 1, y0 + 1, z0 + 1);

        let c00 = c000 + (c100 - c000) * fx;
        let c10 = c010 + (c110 - c010) * fx;
        let c01 = c001 + (c101 - c001) * fx;
        let c11 = c011 + (c111 - c011) * fx;

        let c0 = c00 + (c10 - c00) * fy;
        let c1 = c01 + (c11 - c01) * fy;

        c0 + (c1 - c0) * fz
    }

    /// Adaptive central-difference SDF gradient: crisp high-frequency normals at high detail, silky at low detail
    pub fn sample_gradient(&self, p: Vec3) -> Vec3 {
        let eps = 1.28 - self.detail.clamp(0.0, 1.0) * 0.64;
        let gx = self.sample_sdf_trilinear(p + Vec3::new(eps, 0.0, 0.0))
            - self.sample_sdf_trilinear(p - Vec3::new(eps, 0.0, 0.0));
        let gy = self.sample_sdf_trilinear(p + Vec3::new(0.0, eps, 0.0))
            - self.sample_sdf_trilinear(p - Vec3::new(0.0, eps, 0.0));
        let gz = self.sample_sdf_trilinear(p + Vec3::new(0.0, 0.0, eps))
            - self.sample_sdf_trilinear(p - Vec3::new(0.0, 0.0, eps));
        let g = Vec3::new(gx, gy, gz);
        if g.length_squared() > 1e-8 {
            g.normalize()
        } else {
            Vec3::Y
        }
    }

    pub fn sample_2d_bilinear(&self, field: &[f32], x: f32, z: f32) -> f32 {
        let x = x.clamp(0.0, (self.size_x - 1) as f32);
        let z = z.clamp(0.0, (self.size_z - 1) as f32);
        let x0 = x.floor() as usize;
        let z0 = z.floor() as usize;
        let x1 = (x0 + 1).min(self.size_x - 1);
        let z1 = (z0 + 1).min(self.size_z - 1);
        let fx = x - x0 as f32;
        let fz = z - z0 as f32;
        let v00 = field[self.idx_2d(x0, z0)];
        let v10 = field[self.idx_2d(x1, z0)];
        let v01 = field[self.idx_2d(x0, z1)];
        let v11 = field[self.idx_2d(x1, z1)];
        let a = v00 + (v10 - v00) * fx;
        let b = v01 + (v11 - v01) * fx;
        a + (b - a) * fz
    }

    /// Mark all chunks overlapping voxel AABB (expanded by 2 voxels for seamless border stitching) dirty
    pub fn mark_region_dirty(&mut self, min_v: IVec3, max_v: IVec3) {
        let min_cx = ((min_v.x - 2).max(0) as usize) / CHUNK_SIZE;
        let min_cy = ((min_v.y - 2).max(0) as usize) / CHUNK_SIZE;
        let min_cz = ((min_v.z - 2).max(0) as usize) / CHUNK_SIZE;

        let max_cx = (((max_v.x + 2).clamp(0, self.size_x as i32 - 1)) as usize) / CHUNK_SIZE;
        let max_cy = (((max_v.y + 2).clamp(0, self.size_y as i32 - 1)) as usize) / CHUNK_SIZE;
        let max_cz = (((max_v.z + 2).clamp(0, self.size_z as i32 - 1)) as usize) / CHUNK_SIZE;

        for cy in min_cy..=max_cy {
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    let idx = self.chunk_index(cx, cy, cz);
                    self.chunks[idx].dirty = true;
                }
            }
        }
    }

    /// Snapshot chunks intersecting an AABB for Undo
    pub fn push_undo_for_aabb(&mut self, label: impl Into<String>, min_v: IVec3, max_v: IVec3) {
        let min_cx = (min_v.x.max(0) as usize) / CHUNK_SIZE;
        let min_cy = (min_v.y.max(0) as usize) / CHUNK_SIZE;
        let min_cz = (min_v.z.max(0) as usize) / CHUNK_SIZE;

        let max_cx = ((max_v.x.clamp(0, self.size_x as i32 - 1)) as usize) / CHUNK_SIZE;
        let max_cy = ((max_v.y.clamp(0, self.size_y as i32 - 1)) as usize) / CHUNK_SIZE;
        let max_cz = ((max_v.z.clamp(0, self.size_z as i32 - 1)) as usize) / CHUNK_SIZE;

        let mut map = HashMap::new();
        for cy in min_cy..=max_cy {
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    let idx = self.chunk_index(cx, cy, cz);
                    let c = &self.chunks[idx];
                    map.insert(
                        idx,
                        ChunkSnapshot {
                            sdf: c.sdf.clone(),
                            mat: c.mat.clone(),
                            sediment: c.sediment.clone(),
                        },
                    );
                }
            }
        }
        self.undo_stack.push(UndoEntry {
            label: label.into(),
            chunks: map,
        });
        if self.undo_stack.len() > 24 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> Option<String> {
        let entry = self.undo_stack.pop()?;
        let mut redo_map = HashMap::new();
        for (idx, snap) in &entry.chunks {
            let c = &mut self.chunks[*idx];
            redo_map.insert(
                *idx,
                ChunkSnapshot {
                    sdf: c.sdf.clone(),
                    mat: c.mat.clone(),
                    sediment: c.sediment.clone(),
                },
            );
            c.sdf.clone_from(&snap.sdf);
            c.mat.clone_from(&snap.mat);
            c.sediment.clone_from(&snap.sediment);
            c.dirty = true;
        }
        let affected: Vec<usize> = entry.chunks.keys().copied().collect();
        self.mark_chunk_neighbors_dirty(&affected);
        let label = entry.label.clone();
        self.redo_stack.push(UndoEntry {
            label: entry.label,
            chunks: redo_map,
        });
        self.recompute_surface_heights();
        Some(label)
    }

    pub fn redo(&mut self) -> Option<String> {
        let entry = self.redo_stack.pop()?;
        let mut undo_map = HashMap::new();
        for (idx, snap) in &entry.chunks {
            let c = &mut self.chunks[*idx];
            undo_map.insert(
                *idx,
                ChunkSnapshot {
                    sdf: c.sdf.clone(),
                    mat: c.mat.clone(),
                    sediment: c.sediment.clone(),
                },
            );
            c.sdf.clone_from(&snap.sdf);
            c.mat.clone_from(&snap.mat);
            c.sediment.clone_from(&snap.sediment);
            c.dirty = true;
        }
        let affected: Vec<usize> = entry.chunks.keys().copied().collect();
        self.mark_chunk_neighbors_dirty(&affected);
        let label = entry.label.clone();
        self.undo_stack.push(UndoEntry {
            label: entry.label,
            chunks: undo_map,
        });
        self.recompute_surface_heights();
        Some(label)
    }

    fn mark_chunk_neighbors_dirty(&mut self, indices: &[usize]) {
        for &idx in indices {
            let (cx, cy, cz) = self.chunk_coords(idx);
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        let nz = cz as i32 + dz;
                        if nx >= 0
                            && ny >= 0
                            && nz >= 0
                            && (nx as usize) < self.chunks_x
                            && (ny as usize) < self.chunks_y
                            && (nz as usize) < self.chunks_z
                        {
                            let nidx = self.chunk_index(nx as usize, ny as usize, nz as usize);
                            self.chunks[nidx].dirty = true;
                        }
                    }
                }
            }
        }
    }

    /// Recompute the top solid surface height for every (x, z) column
    pub fn recompute_surface_heights(&mut self) {
        self.recompute_surface_heights_rect(0, 0, self.size_x - 1, self.size_z - 1);
    }

    pub fn recompute_surface_heights_rect(
        &mut self,
        min_x: usize,
        min_z: usize,
        max_x: usize,
        max_z: usize,
    ) {
        let min_x = min_x.min(self.size_x - 1);
        let max_x = max_x.min(self.size_x - 1);
        let min_z = min_z.min(self.size_z - 1);
        let max_z = max_z.min(self.size_z - 1);

        for z in min_z..=max_z {
            for x in min_x..=max_x {
                let mut h = 0.0f32;
                let mut prev_sdf = self.get_sdf(x as i32, (self.size_y - 1) as i32, z as i32);
                for y in (0..(self.size_y - 1)).rev() {
                    let cur_sdf = self.get_sdf(x as i32, y as i32, z as i32);
                    if cur_sdf <= 0.0 && prev_sdf > 0.0 {
                        let denom = prev_sdf - cur_sdf;
                        let frac = if denom.abs() > 1e-5 {
                            (-cur_sdf / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        h = y as f32 + frac;
                        break;
                    }
                    if cur_sdf <= 0.0 && y == self.size_y - 2 {
                        h = (self.size_y - 1) as f32;
                        break;
                    }
                    prev_sdf = cur_sdf;
                }
                let i2 = self.idx_2d(x, z);
                self.surface_height[i2] = h;
                // Generous damp shoreline wetness band for glossy wet sand & coastal rock
                let dist_to_sea = h - self.sea_level;
                if dist_to_sea <= 3.2 {
                    let shore_wet = (1.0 - (dist_to_sea / 3.2).clamp(0.0, 1.0)).powf(1.35);
                    self.wetness[i2] = self.wetness[i2].max(shore_wet);
                }
            }
        }
    }

    /// Apply height deltas (erosion < 0, deposition > 0) from GPU physics sim back into the 3D Voxel SDF
    pub fn apply_surface_deltas(
        &mut self,
        new_heights: &[f32],
        water_depths: &[f32],
        flow_wear: &[f32],
        region_mask: Option<(Vec3, f32)>,
    ) {
        let mut dirty_min = IVec3::new(self.size_x as i32, self.size_y as i32, self.size_z as i32);
        let mut dirty_max = IVec3::new(-1, -1, -1);
        let mut any_changed = false;

        for z in 0..self.size_z {
            for x in 0..self.size_x {
                let i2 = self.idx_2d(x, z);
                let wd = water_depths[i2].max(0.0);
                self.water_depth[i2] = wd;
                // Natural ecological recovery: active rushing water builds wear, while dried
                // gullies slowly heal so grass, moss, dirt & sand naturally recolonize!
                let incoming_wear = flow_wear[i2].clamp(0.0, 1.0);
                if wd > 0.035 {
                    self.flow_wear[i2] = incoming_wear;
                } else {
                    self.flow_wear[i2] = (self.flow_wear[i2] * 0.965).min(incoming_wear);
                }

                let old_h = self.surface_height[i2];
                let target_h = new_heights[i2].clamp(1.0, (self.size_y - 2) as f32);
                let water_wet = if wd > 0.02 {
                    1.0
                } else if target_h <= self.sea_level + 3.0 {
                    (1.0 - ((target_h - self.sea_level) / 3.0).clamp(0.0, 1.0)).powf(1.3)
                } else {
                    (self.wetness[i2] * 0.94).max(flow_wear[i2] * 0.85)
                };
                self.wetness[i2] = water_wet.clamp(0.0, 1.0);

                if let Some((center, radius)) = region_mask {
                    let dx = x as f32 - center.x;
                    let dz = z as f32 - center.z;
                    if dx * dx + dz * dz > radius * radius {
                        continue;
                    }
                }

                let delta = target_h - old_h;
                if delta.abs() < 0.018 {
                    continue;
                }

                any_changed = true;
                self.surface_height[i2] = target_h;

                let y_lo = (old_h.min(target_h) - 3.5).floor().max(1.0) as usize;
                let y_hi = (old_h.max(target_h) + 4.0)
                    .ceil()
                    .min((self.size_y - 1) as f32) as usize;

                dirty_min.x = dirty_min.x.min(x as i32);
                dirty_min.y = dirty_min.y.min(y_lo as i32);
                dirty_min.z = dirty_min.z.min(z as i32);
                dirty_max.x = dirty_max.x.max(x as i32);
                dirty_max.y = dirty_max.y.max(y_hi as i32);
                dirty_max.z = dirty_max.z.max(z as i32);

                for y in y_lo..=y_hi {
                    let cur = self.get_sdf(x as i32, y as i32, z as i32);
                    let shifted = (cur - delta).clamp(-6.0, 6.0);
                    let planar = (y as f32) - target_h;
                    let blend = 0.35;
                    let updated = cur * (1.0 - blend) + planar * blend - delta * (1.0 - blend);
                    let final_sdf = if (y as f32 - target_h).abs() < 2.5 {
                        updated.clamp(-6.0, 6.0)
                    } else {
                        shifted
                    };
                    self.set_sdf(x, y, z, final_sdf);

                    // Smoothly accumulate sediment (shader blends this softly without stair-step edges!)
                    if delta > 0.03 && (y as f32) <= target_h + 1.0 {
                        let cur_sed = self.get_sediment(x as i32, y as i32, z as i32);
                        self.set_sediment(x, y, z, (cur_sed + delta * 0.42).min(1.0));
                    }
                }
            }
        }

        if any_changed {
            self.mark_region_dirty(dirty_min, dirty_max);
        }
    }

    /// Naturally regrow grass, moss, soil & coastal sand over eroded terrain
    /// (preserves dramatic bare rock on steep carved cliffs while healing gentle valleys & deltas!)
    pub fn regrow_biomes(&mut self) {
        let sx = self.size_x;
        let sz = self.size_z;
        for z in 0..sz {
            for x in 0..sx {
                let i2 = self.idx_2d(x, z);
                let h = self.surface_height[i2];
                let xl = x.saturating_sub(1);
                let xr = (x + 1).min(sx - 1);
                let zd = z.saturating_sub(1);
                let zu = (z + 1).min(sz - 1);
                let dhx = (self.surface_height[self.idx_2d(xr, z)]
                    - self.surface_height[self.idx_2d(xl, z)])
                    * 0.5;
                let dhz = (self.surface_height[self.idx_2d(x, zu)]
                    - self.surface_height[self.idx_2d(x, zd)])
                    * 0.5;
                let slope_mag = (dhx * dhx + dhz * dhz).sqrt();

                // Gently fade bare rock flow_wear on stable slopes while keeping active stream channels natural
                let calm = (1.0 - (slope_mag * 0.55).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                self.flow_wear[i2] *= 1.0 - calm * 0.78;

                // Enrich topsoil/sediment in fertile valleys and coastal beaches so mesher & shader regrow
                // lush grass, moss, dirt & golden sand while steep cliff walls remain chiseled rock!
                let y_surf = h.round().clamp(1.0, (self.size_y - 2) as f32) as usize;
                let y_lo = y_surf.saturating_sub(2);
                let y_hi = (y_surf + 1).min(self.size_y - 1);
                for y in y_lo..=y_hi {
                    // Reset any forced bare-rock paint back to Auto biome & boost fertile topsoil on gentle slopes
                    if self.get_mat(x as i32, y as i32, z as i32) == VoxelMat::Rock && slope_mag < 0.75 {
                        self.set_mat(x, y, z, VoxelMat::Auto);
                    }
                    if slope_mag < 0.70 {
                        let cur_sed = self.get_sediment(x as i32, y as i32, z as i32);
                        let target_sed = if h < self.sea_level + 4.5 {
                            0.65 // Golden beach/delta sand
                        } else {
                            (0.45 * calm).max(cur_sed) // Fertile meadow topsoil / grass regrowth
                        };
                        self.set_sediment(x, y, z, cur_sed.max(target_sed).min(1.0));
                    }
                }
            }
        }
        for c in &mut self.chunks {
            c.dirty = true;
        }
    }

    /// Raycast from world-space origin along unit direction against the 3D voxel SDF
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<RayHit> {
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        let inv_scale = 1.0 / self.voxel_scale;
        let ro = origin * inv_scale;
        let max_t = max_dist * inv_scale;

        let bmin = Vec3::ZERO;
        let bmax = Vec3::new(
            (self.size_x - 1) as f32,
            (self.size_y - 1) as f32,
            (self.size_z - 1) as f32,
        );
        let (t_enter, t_exit) = intersect_aabb(ro, dir, bmin, bmax)?;
        if t_exit < 0.0 || t_enter > max_t {
            return None;
        }

        let mut t = t_enter.max(0.0);
        let t_end = t_exit.min(max_t);
        let mut prev_t = t;
        let mut prev_d = self.sample_sdf_trilinear(ro + dir * t);

        while t <= t_end {
            let p = ro + dir * t;
            let d = self.sample_sdf_trilinear(p);
            if d <= 0.0 {
                let mut lo = prev_t;
                let mut hi = t;
                if prev_d > 0.0 {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        if self.sample_sdf_trilinear(ro + dir * mid) <= 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                }
                let hit_p = ro + dir * hi;
                let normal = self.sample_gradient(hit_p);
                return Some(RayHit {
                    pos: hit_p * self.voxel_scale,
                    normal,
                    dist: hi * self.voxel_scale,
                });
            }
            prev_t = t;
            prev_d = d;
            t += (d * 0.65).clamp(0.25, 2.5);
        }

        None
    }

    pub fn center_world(&self) -> Vec3 {
        Vec3::new(
            self.size_x as f32 * 0.5 * self.voxel_scale,
            self.size_y as f32 * 0.30 * self.voxel_scale,
            self.size_z as f32 * 0.5 * self.voxel_scale,
        )
    }
}

fn intersect_aabb(ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3) -> Option<(f32, f32)> {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;

    for i in 0..3 {
        let o = ro[i];
        let d = rd[i];
        if d.abs() < 1e-7 {
            if o < bmin[i] || o > bmax[i] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (bmin[i] - o) * inv;
            let mut t2 = (bmax[i] - o) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some((tmin, tmax))
}
