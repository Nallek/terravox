use std::collections::{HashMap, HashSet};

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::voxel::generator::{SculptBrush, WorldGenParams};
use crate::voxel::mesher::TerrainVertex;
use crate::voxel::world::{VoxelWorld, CHUNK_SIZE};

const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

const CORNER_OFFSETS: [(i32, i32, i32); 8] = [
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
];

/// Ring 0: 1.0 m/voxel ultra-detail bubble (16x16 columns of 16m = 256m x 256m).
pub const RING0_VOXEL_M: f32 = 1.0;
pub const RING0_CHUNK_M: f32 = CHUNK_SIZE as f32 * RING0_VOXEL_M; // 16m
pub const RING0_HALF_M: f32 = 128.0; // 256m x 256m true 1m voxel detail

/// Ring 1: 4.0 m/voxel mid-range bridge (12x12 outer minus 4x4 inner = 768m x 768m).
pub const RING1_VOXEL_M: f32 = 4.0;
pub const RING1_CHUNK_M: f32 = CHUNK_SIZE as f32 * RING1_VOXEL_M; // 64m
pub const RING1_HALF_M: f32 = 384.0; // 768m x 768m mid-detail ring

/// Unique key for a streamed clipmap chunk column: (ring_id: 0 or 1, col_x, col_z)
pub type StreamColKey = (u8, i32, i32);

/// Streamed mesh payload for one vertical chunk inside a column (already in world meters!).
#[derive(Clone)]
pub struct StreamChunkMesh {
    pub col_key: StreamColKey,
    pub chunk_y: i32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
}

/// Active clipmap streaming bounds passed to renderer & shaders.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClipmapBounds {
    pub active: bool,
    pub center_x: f32,
    pub center_z: f32,
    pub outer_half: f32,
    pub ring0_half: f32,
    pub has_ring1: bool,
}

impl ClipmapBounds {
    pub fn to_uniform(self) -> [f32; 4] {
        if self.active {
            [self.center_x, self.center_z, self.outer_half, self.ring0_half]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        }
    }
}

/// Delta update emitted when streaming columns move or user sculpts 1m voxels.
#[derive(Default)]
pub struct ClipmapUpdate {
    pub remove_cols: Vec<StreamColKey>,
    pub add_cols: Vec<(StreamColKey, Vec<StreamChunkMesh>)>,
    pub bounds: ClipmapBounds,
    pub newly_built_cols: usize,
    pub active_ring0_cols: usize,
    pub active_ring1_cols: usize,
}

/// Nested Multi-Resolution Voxel Clipmap Streamer:
/// Streams true 1.0 m/voxel 3D geometry (jagged crags, sedimentary ledges, 3D overhangs & caves,
/// plus persistent 1m voxel sculpt edits) around the camera on multi-kilometre open worlds (1km - 16.4km)!
pub struct VoxelClipmapStreamer {
    pub enabled: bool,
    pub bounds: ClipmapBounds,
    loaded_cols: HashSet<StreamColKey>,
    /// Persistent 1m voxel SDF deltas from user sculpting: keyed by 1m chunk (cx, cy, cz)
    sculpt_edits: HashMap<(i32, i32, i32), Vec<f32>>,
    /// World seed + macro generation fingerprint so we invalidate cleanly when world regenerates
    last_center_c1: Option<(i32, i32)>,
}

impl Default for VoxelClipmapStreamer {
    fn default() -> Self {
        Self {
            enabled: true,
            bounds: ClipmapBounds::default(),
            loaded_cols: HashSet::new(),
            sculpt_edits: HashMap::new(),
            last_center_c1: None,
        }
    }
}

impl VoxelClipmapStreamer {
    pub fn clear(&mut self) -> ClipmapUpdate {
        let remove_cols: Vec<StreamColKey> = self.loaded_cols.drain().collect();
        self.sculpt_edits.clear();
        self.last_center_c1 = None;
        self.bounds = ClipmapBounds::default();
        ClipmapUpdate {
            remove_cols,
            add_cols: Vec::new(),
            bounds: self.bounds,
            newly_built_cols: 0,
            active_ring0_cols: 0,
            active_ring1_cols: 0,
        }
    }

    pub fn sculpt_edit_chunks(&self) -> usize {
        self.sculpt_edits.len()
    }

    /// Snap camera XZ focus to 64m (Ring-1 chunk boundary) and compute active ClipmapBounds.
    fn compute_bounds(&self, world: &VoxelWorld, focus_xz_m: Vec2) -> (ClipmapBounds, i32, i32) {
        if !self.enabled || world.voxel_scale <= 1.05 {
            return (ClipmapBounds::default(), 0, 0);
        }
        let has_ring1 = world.voxel_scale >= 7.5;
        let outer_half = if has_ring1 { RING1_HALF_M } else { RING0_HALF_M };

        let world_w_m = (world.size_x.saturating_sub(2) as f32) * world.voxel_scale;
        let world_d_m = (world.size_z.saturating_sub(2) as f32) * world.voxel_scale;
        if world_w_m < outer_half * 2.1 || world_d_m < outer_half * 2.1 {
            return (ClipmapBounds::default(), 0, 0);
        }

        // Clamp center so the active clipmap box stays neatly inside the macro continent bounds
        let margin = outer_half + RING1_CHUNK_M * 0.5;
        let clamped_x = focus_xz_m.x.clamp(margin, (world_w_m - margin).max(margin));
        let clamped_z = focus_xz_m.y.clamp(margin, (world_d_m - margin).max(margin));

        let c1x = (clamped_x / RING1_CHUNK_M).round() as i32;
        let c1z = (clamped_z / RING1_CHUNK_M).round() as i32;
        let cx_m = c1x as f32 * RING1_CHUNK_M;
        let cz_m = c1z as f32 * RING1_CHUNK_M;

        (
            ClipmapBounds {
                active: true,
                center_x: cx_m,
                center_z: cz_m,
                outer_half,
                ring0_half: RING0_HALF_M,
                has_ring1,
            },
            c1x,
            c1z,
        )
    }

    /// Synchronize streamed 1m & 4m columns around `focus_xz_m`.
    /// `max_cols_per_call == 0` builds all missing columns immediately (ideal on world load / teleport).
    pub fn update(
        &mut self,
        world: &VoxelWorld,
        gen: &WorldGenParams,
        focus_xz_m: Vec2,
        max_cols_per_call: usize,
    ) -> ClipmapUpdate {
        let (new_bounds, c1x, c1z) = self.compute_bounds(world, focus_xz_m);
        if !new_bounds.active {
            if !self.loaded_cols.is_empty() || self.bounds.active {
                let rem: Vec<StreamColKey> = self.loaded_cols.drain().collect();
                self.bounds = ClipmapBounds::default();
                self.last_center_c1 = None;
                return ClipmapUpdate {
                    remove_cols: rem,
                    bounds: self.bounds,
                    ..Default::default()
                };
            }
            return ClipmapUpdate {
                bounds: self.bounds,
                ..Default::default()
            };
        }

        // Compute desired exact column set:
        // Ring 0 (1m): 18x18 cols ([-144m..+144m]) when Ring 1 is active so it overlaps Ring 1's 128m inner edge
        // by 1 clean column (100% crack-free seam!); 16x16 cols when Ring 0 is the sole ring.
        // Ring 1 (4m): 12x12 outer ([-384m..+384m]) minus inner 4x4 ([-128m..+128m]).
        let mut desired: HashSet<StreamColKey> = HashSet::with_capacity(480);
        let r0_pad = if new_bounds.has_ring1 { 9 } else { 8 };
        let r0_min_x = c1x * 4 - r0_pad;
        let r0_max_x = c1x * 4 + r0_pad;
        let r0_min_z = c1z * 4 - r0_pad;
        let r0_max_z = c1z * 4 + r0_pad;
        for cz in r0_min_z..r0_max_z {
            for cx in r0_min_x..r0_max_x {
                desired.insert((0, cx, cz));
            }
        }
        if new_bounds.has_ring1 {
            for cz in (c1z - 6)..(c1z + 6) {
                for cx in (c1x - 6)..(c1x + 6) {
                    let in_r0 = cx >= (c1x - 2) && cx < (c1x + 2) && cz >= (c1z - 2) && cz < (c1z + 2);
                    if !in_r0 {
                        desired.insert((1, cx, cz));
                    }
                }
            }
        }

        let center_changed = self.last_center_c1 != Some((c1x, c1z));

        // Columns that fell outside the new window get evicted
        let remove_cols: Vec<StreamColKey> = self
            .loaded_cols
            .iter()
            .copied()
            .filter(|k| !desired.contains(k))
            .collect();
        for k in &remove_cols {
            self.loaded_cols.remove(k);
        }

        // When the clipmap center shifts, the feather envelope along ring borders shifts slightly too:
        // rebuild missing columns + border-ring columns so transitions stay 100% seamless!
        let mut to_build: Vec<StreamColKey> = desired
            .iter()
            .copied()
            .filter(|&k| {
                if !self.loaded_cols.contains(&k) {
                    return true;
                }
                if !center_changed {
                    return false;
                }
                // Re-feather outer perimeter columns of each ring when center moves
                match k.0 {
                    0 => {
                        k.1 <= r0_min_x + 1
                            || k.1 >= r0_max_x - 2
                            || k.2 <= r0_min_z + 1
                            || k.2 >= r0_max_z - 2
                    }
                    _ => {
                        k.1 <= c1x - 5
                            || k.1 >= c1x + 4
                            || k.2 <= c1z - 5
                            || k.2 >= c1z + 4
                    }
                }
            })
            .collect();

        // Prioritize closest columns to the camera focus first!
        to_build.sort_by(|a, b| {
            let ca = col_center_m(*a);
            let cb = col_center_m(*b);
            let da = (ca - focus_xz_m).length_squared();
            let db = (cb - focus_xz_m).length_squared();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });

        if max_cols_per_call > 0 && to_build.len() > max_cols_per_call {
            to_build.truncate(max_cols_per_call);
        }

        self.bounds = new_bounds;
        self.last_center_c1 = Some((c1x, c1z));

        // Build all queued columns in parallel across CPU cores via Rayon!
        let edits_ref = &self.sculpt_edits;
        let built: Vec<(StreamColKey, Vec<StreamChunkMesh>)> = to_build
            .par_iter()
            .map(|&col_key| {
                let chunks = build_stream_column(world, gen, new_bounds, edits_ref, col_key);
                (col_key, chunks)
            })
            .collect();

        for (k, _) in &built {
            self.loaded_cols.insert(*k);
        }

        let active_ring0_cols = self.loaded_cols.iter().filter(|k| k.0 == 0).count();
        let active_ring1_cols = self.loaded_cols.iter().filter(|k| k.0 == 1).count();
        let newly_built_cols = built.len();

        ClipmapUpdate {
            remove_cols,
            add_cols: built,
            bounds: self.bounds,
            newly_built_cols,
            active_ring0_cols,
            active_ring1_cols,
        }
    }

    /// Apply a TRUE 1-METER 3D voxel sculpt brush (Raise, Carve Cave/Overhang, Smooth) directly
    /// into the streamed Ring-0 1m voxel field and immediately re-mesh affected 1m columns!
    pub fn apply_sculpt_1m(
        &mut self,
        world: &VoxelWorld,
        gen: &WorldGenParams,
        brush: SculptBrush,
        center_world_m: Vec3,
        radius_m: f32,
        strength: f32,
    ) -> ClipmapUpdate {
        if !self.bounds.active {
            return ClipmapUpdate {
                bounds: self.bounds,
                ..Default::default()
            };
        }

        let r = radius_m.clamp(1.5, 28.0);
        let min_x = (center_world_m.x - r - 2.0).floor() as i32;
        let max_x = (center_world_m.x + r + 2.0).ceil() as i32;
        let min_y = (center_world_m.y - r - 2.0).floor() as i32;
        let max_y = (center_world_m.y + r + 2.0).ceil() as i32;
        let min_z = (center_world_m.z - r - 2.0).floor() as i32;
        let max_z = (center_world_m.z + r + 2.0).ceil() as i32;

        let mut touched_cols: HashSet<StreamColKey> = HashSet::new();
        for wz in min_z..=max_z {
            for wy in min_y..=max_y {
                for wx in min_x..=max_x {
                    let d = Vec3::new(
                        wx as f32 - center_world_m.x,
                        wy as f32 - center_world_m.y,
                        wz as f32 - center_world_m.z,
                    )
                    .length();
                    if d >= r {
                        continue;
                    }
                    let t = 1.0 - d / r;
                    let falloff = t * t * (3.0 - 2.0 * t);
                    let delta = match brush {
                        SculptBrush::Raise => -strength * 1.45 * falloff,
                        SculptBrush::Carve => strength * 1.65 * falloff,
                        SculptBrush::Smooth => {
                            // Gently damp existing edit toward 0
                            0.0
                        }
                        SculptBrush::Flatten => {
                            let target = (wy as f32) - center_world_m.y;
                            let cur = eval_nested_sdf(
                                world,
                                gen,
                                self.bounds,
                                &self.sculpt_edits,
                                wx as f32,
                                wy as f32,
                                wz as f32,
                                true,
                            );
                            (target - cur) * 0.35 * strength * falloff
                        }
                        SculptBrush::Paint => 0.0,
                    };

                    let cx = wx.div_euclid(CHUNK_SIZE as i32);
                    let cy = wy.div_euclid(CHUNK_SIZE as i32);
                    let cz = wz.div_euclid(CHUNK_SIZE as i32);
                    let lx = wx.rem_euclid(CHUNK_SIZE as i32) as usize;
                    let ly = wy.rem_euclid(CHUNK_SIZE as i32) as usize;
                    let lz = wz.rem_euclid(CHUNK_SIZE as i32) as usize;
                    let idx = lx + lz * CHUNK_SIZE + ly * CHUNK_SIZE * CHUNK_SIZE;

                    let entry = self
                        .sculpt_edits
                        .entry((cx, cy, cz))
                        .or_insert_with(|| vec![0.0; CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE]);
                    if brush == SculptBrush::Smooth {
                        entry[idx] *= 1.0 - (0.35 * strength * falloff).clamp(0.0, 0.85);
                    } else {
                        entry[idx] = (entry[idx] + delta).clamp(-32.0, 32.0);
                    }

                    // Mark this column and immediate neighbors (for border vertices)
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            let ck = (0u8, cx + dx, cz + dz);
                            if self.loaded_cols.contains(&ck) {
                                touched_cols.insert(ck);
                            }
                        }
                    }
                }
            }
        }

        let rebuild_list: Vec<StreamColKey> = touched_cols.into_iter().collect();
        let edits_ref = &self.sculpt_edits;
        let bounds = self.bounds;
        let built: Vec<(StreamColKey, Vec<StreamChunkMesh>)> = rebuild_list
            .par_iter()
            .map(|&col_key| {
                let chunks = build_stream_column(world, gen, bounds, edits_ref, col_key);
                (col_key, chunks)
            })
            .collect();

        let newly_built_cols = built.len();
        ClipmapUpdate {
            remove_cols: Vec::new(),
            add_cols: built,
            bounds: self.bounds,
            newly_built_cols,
            active_ring0_cols: self.loaded_cols.iter().filter(|k| k.0 == 0).count(),
            active_ring1_cols: self.loaded_cols.iter().filter(|k| k.0 == 1).count(),
        }
    }

    /// Evaluate the exact 1m/4m nested detail terrain surface Y and normal at world-meter (wx, wz)
    /// so streamed 1-meter grass, flowers, ferns & 3D trees sit flush on 1m cliffs and ledges!
    pub fn sample_surface_y_and_normal(
        &self,
        world: &VoxelWorld,
        gen: &WorldGenParams,
        wx: f32,
        wz: f32,
    ) -> Option<(f32, Vec3)> {
        if !self.bounds.active {
            return None;
        }
        let dx = (wx - self.bounds.center_x).abs();
        let dz = (wz - self.bounds.center_z).abs();
        let cheb = dx.max(dz);
        if cheb >= self.bounds.outer_half - 1.0 {
            return None;
        }
        let include_1m = cheb < self.bounds.ring0_half;
        let scale = world.voxel_scale;
        let macro_h = world.sample_2d_bilinear(&world.surface_height, wx / scale, wz / scale) * scale;

        // Scan downward from above the highest possible crag (+24m) to find the top exposed surface
        let y_top = (macro_h + 26.0).min((world.size_y as f32 - 2.0) * scale);
        let y_bot = (macro_h - 28.0).max(1.0);
        let step = if include_1m { 1.5 } else { 3.0 };
        let mut prev_y = y_top;
        let mut prev_d = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx, prev_y, wz, include_1m);

        let mut y = y_top - step;
        while y >= y_bot {
            let d = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx, y, wz, include_1m);
            if prev_d > 0.0 && d <= 0.0 {
                // Bisect to sub-centimeter accuracy
                let mut hi = prev_y;
                let mut lo = y;
                for _ in 0..7 {
                    let mid = 0.5 * (hi + lo);
                    let dm = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx, mid, wz, include_1m);
                    if dm <= 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let sy = 0.5 * (hi + lo);
                let eps = if include_1m { 0.85 } else { 2.5 };
                let gx = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx + eps, sy, wz, include_1m)
                    - eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx - eps, sy, wz, include_1m);
                let gy = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx, sy + eps, wz, include_1m)
                    - eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx, sy - eps, wz, include_1m);
                let gz = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx, sy, wz + eps, include_1m)
                    - eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, wx, sy, wz - eps, include_1m);
                let n = Vec3::new(gx, gy, gz).normalize_or_zero();
                return Some((sy, if n.length_squared() > 0.25 { n } else { Vec3::Y }));
            }
            prev_y = y;
            prev_d = d;
            y -= step;
        }
        None
    }

    /// Raycast directly against the high-resolution nested 1m/4m SDF for pinpoint 1-meter sculpting & spring placement!
    pub fn raycast_nested(
        &self,
        world: &VoxelWorld,
        gen: &WorldGenParams,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
    ) -> Option<Vec3> {
        if !self.bounds.active {
            return None;
        }
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        let bmin = Vec3::new(
            self.bounds.center_x - self.bounds.outer_half,
            0.0,
            self.bounds.center_z - self.bounds.outer_half,
        );
        let bmax = Vec3::new(
            self.bounds.center_x + self.bounds.outer_half,
            (world.size_y as f32) * world.voxel_scale,
            self.bounds.center_z + self.bounds.outer_half,
        );
        let (t0, t1) = intersect_aabb(origin, dir, bmin, bmax)?;
        if t1 < 0.0 || t0 > max_dist {
            return None;
        }
        let mut t = t0.max(0.0);
        let t_end = t1.min(max_dist);
        let mut prev_t = t;
        let p0 = origin + dir * t;
        let mut prev_d = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, p0.x, p0.y, p0.z, true);

        while t <= t_end {
            let p = origin + dir * t;
            let cheb = (p.x - self.bounds.center_x).abs().max((p.z - self.bounds.center_z).abs());
            let in_r0 = cheb < self.bounds.ring0_half;
            let d = eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, p.x, p.y, p.z, in_r0);
            if d <= 0.0 {
                let mut lo = prev_t;
                let mut hi = t;
                if prev_d > 0.0 {
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        let pm = origin + dir * mid;
                        if eval_nested_sdf(world, gen, self.bounds, &self.sculpt_edits, pm.x, pm.y, pm.z, in_r0) <= 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                }
                return Some(origin + dir * hi);
            }
            prev_t = t;
            prev_d = d;
            t += (d * 0.55).clamp(if in_r0 { 0.45 } else { 1.4 }, if in_r0 { 6.0 } else { 16.0 });
        }
        None
    }
}

#[inline]
fn col_center_m(col: StreamColKey) -> Vec2 {
    let chunk_m = if col.0 == 0 { RING0_CHUNK_M } else { RING1_CHUNK_M };
    Vec2::new((col.1 as f32 + 0.5) * chunk_m, (col.2 as f32 + 0.5) * chunk_m)
}

// ============================================================================
// Fast Smooth Deterministic 2D & 3D Noise for True 1-Meter Terrain Detail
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
fn smooth5(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn vnoise2(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smooth5(x - ix as f32);
    let fz = smooth5(z - iz as f32);
    let a = hash2(ix, iz, seed);
    let b = hash2(ix + 1, iz, seed);
    let c = hash2(ix, iz + 1, seed);
    let d = hash2(ix + 1, iz + 1, seed);
    (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fz
}

#[inline]
fn vnoise3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smooth5(x - ix as f32);
    let fy = smooth5(y - iy as f32);
    let fz = smooth5(z - iz as f32);

    let c000 = hash3(ix, iy, iz, seed);
    let c100 = hash3(ix + 1, iy, iz, seed);
    let c010 = hash3(ix, iy + 1, iz, seed);
    let c110 = hash3(ix + 1, iy + 1, iz, seed);
    let c001 = hash3(ix, iy, iz + 1, seed);
    let c101 = hash3(ix + 1, iy, iz + 1, seed);
    let c011 = hash3(ix, iy + 1, iz + 1, seed);
    let c111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;
    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

#[inline]
fn ridged2(x: f32, z: f32, seed: u32) -> f32 {
    let n = vnoise2(x, z, seed) * 2.0 - 1.0;
    let r = 1.0 - n.abs();
    r * r
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluate exact nested multi-resolution 3D SDF in WORLD METERS at `(wx, wy, wz)`.
/// - At `Ring 1 -> Macro` boundary: feathers smoothly to `macro_sdf` identically!
/// - At `Ring 0 -> Ring 1` boundary: feathers 1m detail smoothly to `macro_sdf + ring1_medium` identically!
/// - Inside Ring 0: genuine 1-meter jagged cliff crags, stratified ledges, 3D cliff overhangs,
///   walk-in rock grottos/caves, rocky coastal outcrops, and persistent 1m user sculpt edits!
pub fn eval_nested_sdf(
    world: &VoxelWorld,
    gen: &WorldGenParams,
    bounds: ClipmapBounds,
    sculpt_edits: &HashMap<(i32, i32, i32), Vec<f32>>,
    wx: f32,
    wy: f32,
    wz: f32,
    include_1m_detail: bool,
) -> f32 {
    let scale = world.voxel_scale;
    let inv_scale = 1.0 / scale;
    let gx = wx * inv_scale;
    let gy = wy * inv_scale;
    let gz = wz * inv_scale;

    // 1. Exact continuous trilinear Macro SDF (in world meters!)
    let macro_sdf = world.sample_sdf_trilinear(Vec3::new(gx, gy, gz)) * scale;

    if !bounds.active {
        return macro_sdf;
    }

    let dx_c = (wx - bounds.center_x).abs();
    let dz_c = (wz - bounds.center_z).abs();
    let cheb = dx_c.max(dz_c);

    // Outer transition feather -> 0.0 cleanly 10m BEFORE outer_half so Ring 1 matches Macro 100% across the apron!
    let outer_feather_w = if bounds.has_ring1 { 64.0 } else { 32.0 };
    let env_outer = 1.0 - smoothstep(bounds.outer_half - outer_feather_w, bounds.outer_half - 10.0, cheb);
    if env_outer <= 0.0005 {
        return macro_sdf;
    }

    // Fast surface-slope & altitude context from macro 2D heightfield
    let macro_h = world.sample_2d_bilinear(&world.surface_height, gx, gz) * scale;
    let sea_m = world.sea_level * scale;
    let hl = world.sample_2d_bilinear(&world.surface_height, gx - 0.75, gz);
    let hr = world.sample_2d_bilinear(&world.surface_height, gx + 0.75, gz);
    let hd = world.sample_2d_bilinear(&world.surface_height, gx, gz - 0.75);
    let hu = world.sample_2d_bilinear(&world.surface_height, gx, gz + 0.75);
    let slope = (((hr - hl) * 0.667).powi(2) + ((hu - hd) * 0.667).powi(2)).sqrt();

    let detail_amp = (0.35 + 0.65 * gen.detail.clamp(0.0, 1.0)) * (0.45 + 0.55 * gen.roughness);
    let scale_gain = ((scale / 8.0).clamp(0.45, 2.2)).powf(0.55);
    let seed = gen.seed;

    // Coastal flatness guard: keep shoreline sand beaches natural while rocky headlands & mountains get dramatic crags!
    let above_sea = smoothstep(sea_m - 6.0, sea_m + 10.0, macro_h);
    let steep_rock = smoothstep(0.16, 0.58, slope);
    let ridge_zone = smoothstep(sea_m + 18.0, sea_m + 120.0, macro_h);

    // -------------------------------------------------------------------------
    // 2. Ring-1 Mid-Frequency Relief (4m - 64m wavelengths — shared by Ring 0 & Ring 1!)
    // Adds rocky mountain spurs, ravines, stepped escarpments & rocky coastal headlands
    // -------------------------------------------------------------------------
    let wx_w = wx + (vnoise2(wx * 0.011, wz * 0.011, seed + 17) - 0.5) * 28.0;
    let wz_w = wz + (vnoise2(wx * 0.011 + 41.3, wz * 0.011 - 19.7, seed + 31) - 0.5) * 28.0;

    let spur = (ridged2(wx_w * 0.018, wz_w * 0.018, seed + 101) - 0.38) * 14.0;
    let gully = (ridged2(wx_w * 0.042, wz_w * 0.042, seed + 211) - 0.44) * 6.5;
    let headland = (vnoise2(wx * 0.024, wz * 0.024, seed + 307) - 0.5) * 7.5;

    let mid_h_offset = (spur * (0.32 + 0.85 * steep_rock + 0.45 * ridge_zone)
        + gully * (0.35 + 0.75 * steep_rock)
        + headland * (0.45 + 0.55 * above_sea))
        * detail_amp
        * scale_gain
        * env_outer;

    // Subtle 3D stratified cliff rock buttresses at 4m scale
    let strata_4m = (vnoise3(wx * 0.045, wy * 0.14, wz * 0.045, seed + 409) - 0.5)
        * 5.5
        * steep_rock
        * detail_amp
        * env_outer;

    // Remember SDF sign convention: negative = solid, positive = air!
    // Raising terrain height by +h subtracts h from SDF.
    let mut sdf = macro_sdf - mid_h_offset - strata_4m;

    // -------------------------------------------------------------------------
    // 3. Ring-0 Ultra-Detail TRUE 1-Meter 3D Voxels (Crags, Ledges, 3D Overhangs & Caves!)
    // Feathers smoothly to 0.0 over the outer 28m of Ring 0 so Ring 0 <-> Ring 1 is 100% seamless!
    // -------------------------------------------------------------------------
    if include_1m_detail {
        let env_r0 = 1.0 - smoothstep(bounds.ring0_half - 34.0, bounds.ring0_half - 6.0, cheb);
        if env_r0 > 0.001 {
            // Sharp 1m-scale alpine crags, rocky ribs, stream rills & boulders
            let crag_a = (ridged2(wx * 0.095, wz * 0.095, seed + 521) - 0.42) * 3.4;
            let crag_b = (vnoise2(wx * 0.21, wz * 0.21, seed + 613) - 0.5) * 1.45;
            let fine_h = (crag_a * (0.28 + 0.92 * steep_rock + 0.25 * ridge_zone)
                + crag_b * (0.30 + 0.70 * steep_rock))
                * detail_amp;

            // True 3D stratified granite cliff ledges & overhangs (1-meter volumetric displacement!)
            let ledge_step = ((wy * 0.32 + vnoise2(wx * 0.05, wz * 0.05, seed + 701) * 2.5).sin()) * 0.85;
            let overhang_3d = (vnoise3(wx * 0.095, wy * 0.19, wz * 0.095, seed + 811) - 0.48) * 5.2;
            let cliff_3d = (overhang_3d + ledge_step)
                * (0.25 + 0.75 * gen.overhang_strength.max(0.35))
                * smoothstep(0.14, 0.48, slope)
                * detail_amp;

            sdf -= (fine_h + cliff_3d) * env_r0;

            // True 3D Walk-In Cliff Grottos, Coastal Sea Caves & Rock Arches!
            // Only opens near steep rock faces & rocky cliffs above seabed so flat meadows stay solid.
            let near_surface = 1.0 - smoothstep(10.0, 26.0, (wy - macro_h).abs());
            let cave_zone = smoothstep(0.24, 0.56, slope) * smoothstep(sea_m - 2.0, sea_m + 6.0, wy) * near_surface;
            if cave_zone > 0.04 {
                let c1 = (vnoise3(wx * 0.048, wy * 0.075, wz * 0.048, seed + 937) - 0.5).abs();
                let c2 = (vnoise3(wx * 0.048 + 17.1, wy * 0.068 - 9.4, wz * 0.048 + 23.7, seed + 1019) - 0.5).abs();
                let tunnel = 1.0 - smoothstep(0.06, 0.18, c1.max(c2));
                if tunnel > 0.001 {
                    sdf += tunnel * 8.5 * cave_zone * (0.45 + 0.55 * gen.overhang_strength.max(0.35)) * env_r0;
                }
            }
        }

        // 4. Persistent User 1-Meter Voxel Sculpt Edits (Raise / Carve Cave / Flatten!)
        if !sculpt_edits.is_empty() {
            let edit_delta = sample_sculpt_delta_trilinear(sculpt_edits, wx, wy, wz);
            sdf += edit_delta;
        }
    }

    sdf
}

#[inline]
fn sample_sculpt_delta_trilinear(
    sculpt_edits: &HashMap<(i32, i32, i32), Vec<f32>>,
    wx: f32,
    wy: f32,
    wz: f32,
) -> f32 {
    let ix = wx.floor() as i32;
    let iy = wy.floor() as i32;
    let iz = wz.floor() as i32;
    let fx = wx - ix as f32;
    let fy = wy - iy as f32;
    let fz = wz - iz as f32;

    let get = |x: i32, y: i32, z: i32| -> f32 {
        let cx = x.div_euclid(CHUNK_SIZE as i32);
        let cy = y.div_euclid(CHUNK_SIZE as i32);
        let cz = z.div_euclid(CHUNK_SIZE as i32);
        if let Some(buf) = sculpt_edits.get(&(cx, cy, cz)) {
            let lx = x.rem_euclid(CHUNK_SIZE as i32) as usize;
            let ly = y.rem_euclid(CHUNK_SIZE as i32) as usize;
            let lz = z.rem_euclid(CHUNK_SIZE as i32) as usize;
            buf[lx + lz * CHUNK_SIZE + ly * CHUNK_SIZE * CHUNK_SIZE]
        } else {
            0.0
        }
    };

    let c000 = get(ix, iy, iz);
    let c100 = get(ix + 1, iy, iz);
    let c010 = get(ix, iy + 1, iz);
    let c110 = get(ix + 1, iy + 1, iz);
    let c001 = get(ix, iy, iz + 1);
    let c101 = get(ix + 1, iy, iz + 1);
    let c011 = get(ix, iy + 1, iz + 1);
    let c111 = get(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;
    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

/// Build and Surface-Nets-mesh all active vertical chunks in one streamed column (Ring 0 = 1m, Ring 1 = 4m).
fn build_stream_column(
    world: &VoxelWorld,
    gen: &WorldGenParams,
    bounds: ClipmapBounds,
    sculpt_edits: &HashMap<(i32, i32, i32), Vec<f32>>,
    col_key: StreamColKey,
) -> Vec<StreamChunkMesh> {
    let (ring, cx, cz) = col_key;
    let vox_m = if ring == 0 { RING0_VOXEL_M } else { RING1_VOXEL_M };
    let chunk_m = CHUNK_SIZE as f32 * vox_m;
    let include_1m = ring == 0;

    let ox_m = cx as f32 * chunk_m;
    let oz_m = cz as f32 * chunk_m;
    let scale = world.voxel_scale;
    let inv_scale = 1.0 / scale;

    // Estimate vertical height span across this column's footprint so we ONLY mesh chunks that contain terrain!
    let mut min_h = f32::INFINITY;
    let mut max_h = f32::NEG_INFINITY;
    for sz in 0..=4 {
        let wz = oz_m + (sz as f32 / 4.0) * chunk_m;
        for sx in 0..=4 {
            let wx = ox_m + (sx as f32 / 4.0) * chunk_m;
            let h = world.sample_2d_bilinear(&world.surface_height, wx * inv_scale, wz * inv_scale) * scale;
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
    }

    let pad_m = if ring == 0 { 26.0 } else { 36.0 };
    let world_max_y_m = (world.size_y as f32 - 1.0) * scale;
    let y_lo_m = (min_h - pad_m).max(0.0);
    let y_hi_m = (max_h + pad_m).min(world_max_y_m);

    let cy_min = (y_lo_m / chunk_m).floor() as i32;
    let cy_max = (y_hi_m / chunk_m).ceil() as i32;

    let mut out = Vec::with_capacity((cy_max - cy_min + 1).max(0) as usize);
    for cy in cy_min..=cy_max {
        if let Some(m) = mesh_stream_chunk(world, gen, bounds, sculpt_edits, col_key, cy, vox_m, include_1m) {
            out.push(m);
        }
    }
    out
}

/// Smooth Surface Nets mesher for one streamed 16³ clipmap chunk (1.0m or 4.0m voxel spacing!).
/// Stores NEGATIVE `ao` (`-ao`) as a zero-cost flag telling `terrain.wgsl` that this vertex belongs
/// to a streamed detail ring (NEVER discarded by the macro clip_hole!).
fn mesh_stream_chunk(
    world: &VoxelWorld,
    gen: &WorldGenParams,
    bounds: ClipmapBounds,
    sculpt_edits: &HashMap<(i32, i32, i32), Vec<f32>>,
    col_key: StreamColKey,
    cy: i32,
    vox_m: f32,
    include_1m: bool,
) -> Option<StreamChunkMesh> {
    let (_ring, cx, cz) = col_key;
    let chunk_m = CHUNK_SIZE as f32 * vox_m;
    let ox_m = cx as f32 * chunk_m;
    let oy_m = cy as f32 * chunk_m;
    let oz_m = cz as f32 * chunk_m;

    const G: usize = CHUNK_SIZE + 2; // 18
    const C: usize = CHUNK_SIZE + 1; // 17

    let mut sdf_grid = [0.0f32; G * G * G];
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;

    for ly in 0..G {
        let wy = oy_m + ly as f32 * vox_m;
        for lz in 0..G {
            let wz = oz_m + lz as f32 * vox_m;
            let row = lz * G + ly * G * G;
            for lx in 0..G {
                let wx = ox_m + lx as f32 * vox_m;
                let s = eval_nested_sdf(world, gen, bounds, sculpt_edits, wx, wy, wz, include_1m);
                sdf_grid[row + lx] = s;
                if s < min_s {
                    min_s = s;
                }
                if s > max_s {
                    max_s = s;
                }
            }
        }
    }

    if min_s >= 0.0 || max_s < 0.0 {
        return None;
    }

    #[inline]
    fn g_idx(x: usize, y: usize, z: usize) -> usize {
        x + z * G + y * G * G
    }
    #[inline]
    fn c_idx(x: usize, y: usize, z: usize) -> usize {
        x + z * C + y * C * C
    }

    let mut cell_to_vert = [u32::MAX; C * C * C];
    let mut vertices = Vec::with_capacity(384);
    let mut indices = Vec::with_capacity(1536);

    let inv_scale = 1.0 / world.voxel_scale;
    let sea_m = world.sea_level * world.voxel_scale;

    for ly in 0..C {
        for lz in 0..C {
            for lx in 0..C {
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for (i, &(dx, dy, dz)) in CORNER_OFFSETS.iter().enumerate() {
                    let v = sdf_grid[g_idx(lx + dx as usize, ly + dy as usize, lz + dz as usize)];
                    vals[i] = v;
                    if v < 0.0 {
                        mask |= 1 << i;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }

                let mut sum_pos = Vec3::ZERO;
                let mut count = 0.0f32;
                for &(a, b) in &CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ca = CORNER_OFFSETS[a];
                        let cb = CORNER_OFFSETS[b];
                        sum_pos += Vec3::new(
                            ca.0 as f32 + (cb.0 - ca.0) as f32 * t,
                            ca.1 as f32 + (cb.1 - ca.1) as f32 * t,
                            ca.2 as f32 + (cb.2 - ca.2) as f32 * t,
                        );
                        count += 1.0;
                    }
                }
                if count <= 0.0 {
                    continue;
                }
                let local_p = sum_pos / count;
                let wp = Vec3::new(
                    ox_m + (lx as f32 + local_p.x) * vox_m,
                    oy_m + (ly as f32 + local_p.y) * vox_m,
                    oz_m + (lz as f32 + local_p.z) * vox_m,
                );

                // Smooth central-difference 3D normal directly from our local SDF grid!
                let gx_d = (vals[1] + vals[3] + vals[5] + vals[7]) - (vals[0] + vals[2] + vals[4] + vals[6]);
                let gy_d = (vals[2] + vals[3] + vals[6] + vals[7]) - (vals[0] + vals[1] + vals[4] + vals[5]);
                let gz_d = (vals[4] + vals[5] + vals[6] + vals[7]) - (vals[0] + vals[1] + vals[2] + vals[3]);
                let mut normal = Vec3::new(gx_d, gy_d, gz_d).normalize_or_zero();
                if normal.length_squared() < 0.25 {
                    normal = Vec3::Y;
                }

                // Ultra-fast L1-cache 3D volumetric cavity AO directly from local sdf_grid (ZERO extra noise evals!)
                let s_here = sdf_grid[g_idx(lx + 1, ly + 1, lz + 1)];
                let s_up = sdf_grid[g_idx(lx + 1, (ly + 2).min(G - 1), lz + 1)];
                let s_lap = (sdf_grid[g_idx(lx, ly + 1, lz + 1)]
                    + sdf_grid[g_idx((lx + 2).min(G - 1), ly + 1, lz + 1)]
                    + sdf_grid[g_idx(lx + 1, ly, lz + 1)]
                    + s_up
                    + sdf_grid[g_idx(lx + 1, ly + 1, lz)]
                    + sdf_grid[g_idx(lx + 1, ly + 1, (lz + 2).min(G - 1))])
                    * (1.0 / 6.0)
                    - s_here;
                let cavity = (-s_lap / vox_m).clamp(0.0, 1.0);
                let overhang_shade = (0.35 - normal.y).clamp(0.0, 1.0) * 0.55;
                let ao = (1.0 - cavity * 0.52 - overhang_shade).clamp(0.26, 1.0);

                // Sample wetness & flow wear smoothly from macro 2D fields
                let mgx = wp.x * inv_scale;
                let mgz = wp.z * inv_scale;
                let shore_wet = (1.0 - ((wp.y - sea_m) / 3.2).clamp(0.0, 1.0)).powf(1.5);
                let wetness = world
                    .sample_2d_bilinear(&world.wetness, mgx, mgz)
                    .max(shore_wet)
                    .clamp(0.0, 1.0);
                let flow_wear = world.sample_2d_bilinear(&world.flow_wear, mgx, mgz).clamp(0.0, 1.0);

                // Seamless overlap apron: in the outer 12m overlap skirt of Ring 0 (past 130m),
                // tuck smoothly beneath Ring 1 along -normal so Ring 0 <-> Ring 1 has ZERO crack & ZERO z-fighting!
                let mut final_p = wp;
                let border_cheb = (wp.x - bounds.center_x).abs().max((wp.z - bounds.center_z).abs());
                if include_1m && bounds.has_ring1 && border_cheb > bounds.ring0_half + 1.5 {
                    let apron_t = smoothstep(bounds.ring0_half + 1.5, bounds.ring0_half + 14.0, border_cheb);
                    final_p -= normal * (apron_t * 0.85);
                } else if !include_1m && border_cheb > bounds.outer_half - 5.0 {
                    let apron_t = smoothstep(bounds.outer_half - 5.0, bounds.outer_half + 2.0, border_cheb);
                    final_p -= normal * (apron_t * 1.2);
                }

                let v_idx = vertices.len() as u32;
                vertices.push(TerrainVertex {
                    position: final_p.to_array(),
                    // NEGATIVE AO encodes "Streamed Clipmap Vertex" so shader NEVER discards it!
                    ao: -ao,
                    normal: normal.to_array(),
                    wetness,
                    mat_a: [0.0; 4], // Auto continuous biome + PBR triplanar materials!
                    mat_b: [0.0, 0.0, 0.0, flow_wear],
                });
                cell_to_vert[c_idx(lx, ly, lz)] = v_idx;
            }
        }
    }

    if vertices.is_empty() {
        return None;
    }

    // Emit watertight crack-free Surface Nets quads (exact same forward-facing scheme as mesher.rs!)
    let emit_quad = |verts: &[TerrainVertex],
                     idxs: &mut Vec<u32>,
                     c0: u32,
                     c1: u32,
                     c2: u32,
                     c3: u32,
                     positive_outward: bool| {
        let p0 = Vec3::from_array(verts[c0 as usize].position);
        let p1 = Vec3::from_array(verts[c1 as usize].position);
        let p2 = Vec3::from_array(verts[c2 as usize].position);
        let p3 = Vec3::from_array(verts[c3 as usize].position);
        let diag02 = p0.distance_squared(p2);
        let diag13 = p1.distance_squared(p3);
        if positive_outward {
            if diag02 <= diag13 {
                idxs.extend_from_slice(&[c0, c1, c2, c0, c2, c3]);
            } else {
                idxs.extend_from_slice(&[c0, c1, c3, c1, c2, c3]);
            }
        } else if diag02 <= diag13 {
            idxs.extend_from_slice(&[c0, c2, c1, c0, c3, c2]);
        } else {
            idxs.extend_from_slice(&[c0, c3, c1, c1, c3, c2]);
        }
    };

    for ly in 0..CHUNK_SIZE {
        for lz in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                let c0 = cell_to_vert[c_idx(lx, ly, lz)];
                if c0 == u32::MAX {
                    continue;
                }

                // X-axis edge
                let sx0 = sdf_grid[g_idx(lx, ly + 1, lz + 1)];
                let sx1 = sdf_grid[g_idx(lx + 1, ly + 1, lz + 1)];
                if (sx0 < 0.0) != (sx1 < 0.0) {
                    let c1 = cell_to_vert[c_idx(lx, ly + 1, lz)];
                    let c2 = cell_to_vert[c_idx(lx, ly + 1, lz + 1)];
                    let c3 = cell_to_vert[c_idx(lx, ly, lz + 1)];
                    if c1 != u32::MAX && c2 != u32::MAX && c3 != u32::MAX {
                        emit_quad(&vertices, &mut indices, c0, c1, c2, c3, sx0 < 0.0);
                    }
                }

                // Y-axis edge
                let sy0 = sdf_grid[g_idx(lx + 1, ly, lz + 1)];
                let sy1 = sdf_grid[g_idx(lx + 1, ly + 1, lz + 1)];
                if (sy0 < 0.0) != (sy1 < 0.0) {
                    let c1 = cell_to_vert[c_idx(lx, ly, lz + 1)];
                    let c2 = cell_to_vert[c_idx(lx + 1, ly, lz + 1)];
                    let c3 = cell_to_vert[c_idx(lx + 1, ly, lz)];
                    if c1 != u32::MAX && c2 != u32::MAX && c3 != u32::MAX {
                        emit_quad(&vertices, &mut indices, c0, c1, c2, c3, sy0 < 0.0);
                    }
                }

                // Z-axis edge
                let sz0 = sdf_grid[g_idx(lx + 1, ly + 1, lz)];
                let sz1 = sdf_grid[g_idx(lx + 1, ly + 1, lz + 1)];
                if (sz0 < 0.0) != (sz1 < 0.0) {
                    let c1 = cell_to_vert[c_idx(lx + 1, ly, lz)];
                    let c2 = cell_to_vert[c_idx(lx + 1, ly + 1, lz)];
                    let c3 = cell_to_vert[c_idx(lx, ly + 1, lz)];
                    if c1 != u32::MAX && c2 != u32::MAX && c3 != u32::MAX {
                        emit_quad(&vertices, &mut indices, c0, c1, c2, c3, sz0 < 0.0);
                    }
                }
            }
        }
    }

    if indices.is_empty() {
        return None;
    }

    // Recompute smooth area-weighted vertex normals from emitted triangles for razor-sharp lighting!
    let mut acc_n = vec![Vec3::ZERO; vertices.len()];
    for tri in indices.chunks_exact(3) {
        let p0 = Vec3::from_array(vertices[tri[0] as usize].position);
        let p1 = Vec3::from_array(vertices[tri[1] as usize].position);
        let p2 = Vec3::from_array(vertices[tri[2] as usize].position);
        let fn_v = (p1 - p0).cross(p2 - p0);
        acc_n[tri[0] as usize] += fn_v;
        acc_n[tri[1] as usize] += fn_v;
        acc_n[tri[2] as usize] += fn_v;
    }
    for (v, n_sum) in vertices.iter_mut().zip(acc_n.iter()) {
        if n_sum.length_squared() > 1e-8 {
            v.normal = n_sum.normalize().to_array();
        }
    }

    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for v in &vertices {
        let p = Vec3::from_array(v.position);
        aabb_min = aabb_min.min(p);
        aabb_max = aabb_max.max(p);
    }

    Some(StreamChunkMesh {
        col_key,
        chunk_y: cy,
        aabb_min: aabb_min.to_array(),
        aabb_max: aabb_max.to_array(),
        vertices,
        indices,
    })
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
