use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use rayon::prelude::*;

use crate::voxel::world::{VoxelMat, VoxelWorld, CHUNK_SIZE};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainVertex {
    pub position: [f32; 3],
    pub ao: f32,
    pub normal: [f32; 3],
    pub wetness: f32,
    /// Explicit material override weights for [Grass, Rock, Snow, Sand] (0 = use smooth Auto Biome in shader)
    pub mat_a: [f32; 4],
    /// Explicit material override weights for [Dirt, Moss, Basalt, flow_wear]
    pub mat_b: [f32; 4],
}

#[derive(Clone, Default)]
pub struct ChunkMeshData {
    pub chunk_index: usize,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    /// LOD 0: Full 16³ voxel Surface Nets resolution
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
    /// LOD 1: 8³ (step=2, ~4x fewer triangles for mid-range hills)
    pub lod1_vertices: Vec<TerrainVertex>,
    pub lod1_indices: Vec<u32>,
    /// LOD 2: 4³ (step=4, ~16x fewer triangles for distant multi-km mountains)
    pub lod2_vertices: Vec<TerrainVertex>,
    pub lod2_indices: Vec<u32>,
}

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

/// Mesh all dirty chunks in parallel using Rayon and return newly generated chunk meshes.
pub fn mesh_dirty_chunks(world: &mut VoxelWorld) -> Vec<ChunkMeshData> {
    let dirty_indices: Vec<usize> = world
        .chunks
        .iter()
        .enumerate()
        .filter_map(|(i, c)| if c.dirty { Some(i) } else { None })
        .collect();

    if dirty_indices.is_empty() {
        return Vec::new();
    }

    let meshes: Vec<ChunkMeshData> = dirty_indices
        .par_iter()
        .map(|&chunk_idx| mesh_single_chunk(world, chunk_idx))
        .collect();

    for &idx in &dirty_indices {
        world.chunks[idx].dirty = false;
    }

    meshes
}

/// Smooth Surface Nets mesher for a single chunk with crack-free border stitching and soft 3D AO.
pub fn mesh_single_chunk(world: &VoxelWorld, chunk_idx: usize) -> ChunkMeshData {
    let (cx, cy, cz) = world.chunk_coords(chunk_idx);
    let ox = (cx * CHUNK_SIZE) as i32;
    let oy = (cy * CHUNK_SIZE) as i32;
    let oz = (cz * CHUNK_SIZE) as i32;

    const G: usize = CHUNK_SIZE + 2; // 18
    const C: usize = CHUNK_SIZE + 1; // 17

    let mut sdf_grid = [0.0f32; G * G * G];
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;

    for ly in 0..G {
        let gy = oy + ly as i32;
        for lz in 0..G {
            let gz = oz + lz as i32;
            let row_base = lz * G + ly * G * G;
            for lx in 0..G {
                let gx = ox + lx as i32;
                let s = world.get_sdf(gx, gy, gz);
                sdf_grid[row_base + lx] = s;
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
        return ChunkMeshData {
            chunk_index: chunk_idx,
            ..Default::default()
        };
    }

    let mut cell_to_vert = [u32::MAX; C * C * C];
    let mut vertices = Vec::with_capacity(512);
    let mut indices = Vec::with_capacity(2048);

    #[inline]
    fn g_idx(x: usize, y: usize, z: usize) -> usize {
        x + z * G + y * G * G
    }

    #[inline]
    fn c_idx(x: usize, y: usize, z: usize) -> usize {
        x + z * C + y * C * C
    }

    let max_gx = world.size_x as i32 - 2;
    let max_gy = world.size_y as i32 - 2;
    let max_gz = world.size_z as i32 - 2;

    for ly in 0..C {
        let gy = oy + ly as i32;
        if gy > max_gy {
            continue;
        }
        for lz in 0..C {
            let gz = oz + lz as i32;
            if gz > max_gz {
                continue;
            }
            for lx in 0..C {
                let gx = ox + lx as i32;
                if gx > max_gx {
                    continue;
                }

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
                        let denom = vb - va;
                        let t = if denom.abs() > 1e-6 {
                            (-va / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let pa = Vec3::new(
                            CORNER_OFFSETS[a].0 as f32,
                            CORNER_OFFSETS[a].1 as f32,
                            CORNER_OFFSETS[a].2 as f32,
                        );
                        let pb = Vec3::new(
                            CORNER_OFFSETS[b].0 as f32,
                            CORNER_OFFSETS[b].1 as f32,
                            CORNER_OFFSETS[b].2 as f32,
                        );
                        sum_pos += pa.lerp(pb, t);
                        count += 1.0;
                    }
                }

                if count <= 0.0 {
                    continue;
                }

                let local_p = (sum_pos / count).clamp(Vec3::splat(0.02), Vec3::splat(0.98));
                let voxel_p = Vec3::new(gx as f32, gy as f32, gz as f32) + local_p;

                let normal = world.sample_gradient(voxel_p);
                let ao = compute_voxel_ao(world, voxel_p, normal);

                // Accumulate ONLY explicit material overrides (Auto = 0 leaves weights at 0 for silky shader biomes!)
                let mut explicit_w = [0.0f32; 7]; // Grass..Basalt (indices 0..6)
                let mut sed_acc = 0.0f32;
                let mut w_total = 0.0f32;
                for (i, &(dx, dy, dz)) in CORNER_OFFSETS.iter().enumerate() {
                    if vals[i] < 0.0 {
                        let w = (-vals[i]).max(0.05);
                        let m = world.get_mat(gx + dx, gy + dy, gz + dz);
                        if m != VoxelMat::Auto {
                            let idx_m = (m as usize).saturating_sub(1).min(6);
                            explicit_w[idx_m] += w;
                        }
                        sed_acc += world.get_sediment(gx + dx, gy + dy, gz + dz) * w;
                        w_total += w;
                    }
                }

                if w_total > 1e-5 {
                    for w in &mut explicit_w {
                        *w /= w_total;
                    }
                    sed_acc /= w_total;
                }

                // Ecological succession on deposited sediment:
                // - Coastal / river mouths -> golden beach sand & alluvial sandbars
                // - Gentle fertile valleys -> lush regrown grass + moss + rich topsoil
                // - Moderate talus aprons -> earthy dirt/scree transitioning into vegetation
                // - High alpine peaks -> wind-drifted snow
                if sed_acc > 0.02 {
                    let s = (sed_acc * 0.65).clamp(0.0, 0.78);
                    let slope_up = normal.y.clamp(0.0, 1.0);
                    if voxel_p.y < world.sea_level + 4.5 {
                        explicit_w[3] = (explicit_w[3] + s).min(1.0); // Sand delta / beach
                    } else if voxel_p.y > world.size_y as f32 * 0.56 && slope_up > 0.62 {
                        explicit_w[2] = (explicit_w[2] + s * 0.85).min(1.0); // Alpine snow drift
                    } else if slope_up > 0.74 {
                        // Fertile valley floor regrows lush grass, moss & topsoil!
                        explicit_w[0] = (explicit_w[0] + s * 0.62).min(1.0); // Grass
                        explicit_w[4] = (explicit_w[4] + s * 0.24).min(1.0); // Dirt
                        explicit_w[5] = (explicit_w[5] + s * 0.18).min(1.0); // Moss
                    } else if slope_up > 0.54 {
                        // Gentle talus & riverbanks: dirt + pioneering grass
                        explicit_w[4] = (explicit_w[4] + s * 0.55).min(1.0); // Dirt
                        explicit_w[0] = (explicit_w[0] + s * 0.28).min(1.0); // Grass
                    } else {
                        explicit_w[4] = (explicit_w[4] + s * 0.40).min(1.0); // Talus scree
                    }
                }

                let wetness = world.sample_2d_bilinear(&world.wetness, voxel_p.x, voxel_p.z);
                let flow_wear = world.sample_2d_bilinear(&world.flow_wear, voxel_p.x, voxel_p.z);

                let vert_idx = vertices.len() as u32;
                cell_to_vert[c_idx(lx, ly, lz)] = vert_idx;
                vertices.push(TerrainVertex {
                    position: (voxel_p * world.voxel_scale).to_array(),
                    ao,
                    normal: normal.to_array(),
                    wetness,
                    mat_a: [explicit_w[0], explicit_w[1], explicit_w[2], explicit_w[3]],
                    mat_b: [explicit_w[4], explicit_w[5], explicit_w[6], flow_wear],
                });
            }
        }
    }

    for ly in 0..CHUNK_SIZE {
        let gy = oy + ly as i32;
        if gy >= max_gy {
            continue;
        }
        for lz in 0..CHUNK_SIZE {
            let gz = oz + lz as i32;
            if gz >= max_gz {
                continue;
            }
            for lx in 0..CHUNK_SIZE {
                let gx = ox + lx as i32;
                if gx >= max_gx {
                    continue;
                }

                let c0 = cell_to_vert[c_idx(lx, ly, lz)];
                if c0 == u32::MAX {
                    continue;
                }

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

    let (lod1_vertices, lod1_indices) = mesh_chunk_coarse_lod(world, ox, oy, oz, 2);
    let (lod2_vertices, lod2_indices) = mesh_chunk_coarse_lod(world, ox, oy, oz, 4);

    let sc = world.voxel_scale;
    let aabb_min = [ox as f32 * sc, oy as f32 * sc, oz as f32 * sc];
    let aabb_max = [
        (ox + CHUNK_SIZE as i32 + 2) as f32 * sc,
        (oy + CHUNK_SIZE as i32 + 2) as f32 * sc,
        (oz + CHUNK_SIZE as i32 + 2) as f32 * sc,
    ];

    ChunkMeshData {
        chunk_index: chunk_idx,
        aabb_min,
        aabb_max,
        vertices,
        indices,
        lod1_vertices,
        lod1_indices,
        lod2_vertices,
        lod2_indices,
    }
}

/// Fast coarse Surface Nets LOD generator (step = 2 -> LOD1 4x lighter; step = 4 -> LOD2 16x lighter!)
/// Includes a tiny downward boundary skirt offset so LOD transitions stay watertight with zero pinholes!
fn mesh_chunk_coarse_lod(
    world: &VoxelWorld,
    ox: i32,
    oy: i32,
    oz: i32,
    step: usize,
) -> (Vec<TerrainVertex>, Vec<u32>) {
    let n = CHUNK_SIZE / step; // 8 for step=2, 4 for step=4
    let g = n + 2;
    let c = n + 1;
    let s_i = step as i32;

    let mut sdf_grid = vec![0.0f32; g * g * g];
    let g_idx = |x: usize, y: usize, z: usize| x + z * g + y * g * g;
    let c_idx = |x: usize, y: usize, z: usize| x + z * c + y * c * c;

    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;
    for ly in 0..g {
        let gy = oy + ly as i32 * s_i;
        for lz in 0..g {
            let gz = oz + lz as i32 * s_i;
            for lx in 0..g {
                let gx = ox + lx as i32 * s_i;
                let s = world.get_sdf(gx, gy, gz);
                sdf_grid[g_idx(lx, ly, lz)] = s;
                if s < min_s { min_s = s; }
                if s > max_s { max_s = s; }
            }
        }
    }
    if min_s >= 0.0 || max_s < 0.0 {
        return (Vec::new(), Vec::new());
    }

    let mut cell_to_vert = vec![u32::MAX; c * c * c];
    let mut vertices = Vec::with_capacity(128);
    let mut indices = Vec::with_capacity(512);

    let max_gx = world.size_x as i32 - s_i - 1;
    let max_gy = world.size_y as i32 - s_i - 1;
    let max_gz = world.size_z as i32 - s_i - 1;

    for ly in 0..c {
        let gy = oy + ly as i32 * s_i;
        if gy > max_gy { continue; }
        for lz in 0..c {
            let gz = oz + lz as i32 * s_i;
            if gz > max_gz { continue; }
            for lx in 0..c {
                let gx = ox + lx as i32 * s_i;
                if gx > max_gx { continue; }

                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for (i, &(dx, dy, dz)) in CORNER_OFFSETS.iter().enumerate() {
                    let v = sdf_grid[g_idx(lx + dx as usize, ly + dy as usize, lz + dz as usize)];
                    vals[i] = v;
                    if v < 0.0 { mask |= 1 << i; }
                }
                if mask == 0 || mask == 255 { continue; }

                let mut sum_pos = Vec3::ZERO;
                let mut count = 0.0f32;
                for &(a, b) in &CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let denom = vb - va;
                        let t = if denom.abs() > 1e-6 { (-va / denom).clamp(0.0, 1.0) } else { 0.5 };
                        let pa = Vec3::new(CORNER_OFFSETS[a].0 as f32, CORNER_OFFSETS[a].1 as f32, CORNER_OFFSETS[a].2 as f32);
                        let pb = Vec3::new(CORNER_OFFSETS[b].0 as f32, CORNER_OFFSETS[b].1 as f32, CORNER_OFFSETS[b].2 as f32);
                        sum_pos += pa.lerp(pb, t);
                        count += 1.0;
                    }
                }
                if count <= 0.0 { continue; }

                let local_p = (sum_pos / count).clamp(Vec3::splat(0.02), Vec3::splat(0.98)) * (step as f32);
                let mut voxel_p = Vec3::new(gx as f32, gy as f32, gz as f32) + local_p;

                // Subtle boundary tuck prevents hairline gaps where LOD0 meets LOD1/LOD2
                let is_border = lx == 0 || lz == 0 || lx >= n || lz >= n;
                if is_border {
                    voxel_p.y -= 0.14 * (step as f32);
                }

                let normal = world.sample_gradient(voxel_p);
                let ao = compute_voxel_ao(world, voxel_p, normal);

                let mut explicit_w = [0.0f32; 7];
                let m = world.get_mat(voxel_p.x.round() as i32, voxel_p.y.round() as i32, voxel_p.z.round() as i32);
                if m != VoxelMat::Auto {
                    explicit_w[(m as usize).saturating_sub(1).min(6)] = 1.0;
                }
                let wetness = world.sample_2d_bilinear(&world.wetness, voxel_p.x, voxel_p.z);
                let flow_wear = world.sample_2d_bilinear(&world.flow_wear, voxel_p.x, voxel_p.z);

                let vert_idx = vertices.len() as u32;
                cell_to_vert[c_idx(lx, ly, lz)] = vert_idx;
                vertices.push(TerrainVertex {
                    position: (voxel_p * world.voxel_scale).to_array(),
                    ao,
                    normal: normal.to_array(),
                    wetness,
                    mat_a: [explicit_w[0], explicit_w[1], explicit_w[2], explicit_w[3]],
                    mat_b: [explicit_w[4], explicit_w[5], explicit_w[6], flow_wear],
                });
            }
        }
    }

    for ly in 0..n {
        if oy + ly as i32 * s_i >= max_gy { continue; }
        for lz in 0..n {
            if oz + lz as i32 * s_i >= max_gz { continue; }
            for lx in 0..n {
                if ox + lx as i32 * s_i >= max_gx { continue; }
                let c0 = cell_to_vert[c_idx(lx, ly, lz)];
                if c0 == u32::MAX { continue; }

                let sx0 = sdf_grid[g_idx(lx, ly + 1, lz + 1)];
                let sx1 = sdf_grid[g_idx(lx + 1, ly + 1, lz + 1)];
                if (sx0 < 0.0) != (sx1 < 0.0) {
                    let (c1, c2, c3) = (cell_to_vert[c_idx(lx, ly + 1, lz)], cell_to_vert[c_idx(lx, ly + 1, lz + 1)], cell_to_vert[c_idx(lx, ly, lz + 1)]);
                    if c1 != u32::MAX && c2 != u32::MAX && c3 != u32::MAX {
                        emit_quad(&vertices, &mut indices, c0, c1, c2, c3, sx0 < 0.0);
                    }
                }
                let sy0 = sdf_grid[g_idx(lx + 1, ly, lz + 1)];
                let sy1 = sdf_grid[g_idx(lx + 1, ly + 1, lz + 1)];
                if (sy0 < 0.0) != (sy1 < 0.0) {
                    let (c1, c2, c3) = (cell_to_vert[c_idx(lx, ly, lz + 1)], cell_to_vert[c_idx(lx + 1, ly, lz + 1)], cell_to_vert[c_idx(lx + 1, ly, lz)]);
                    if c1 != u32::MAX && c2 != u32::MAX && c3 != u32::MAX {
                        emit_quad(&vertices, &mut indices, c0, c1, c2, c3, sy0 < 0.0);
                    }
                }
                let sz0 = sdf_grid[g_idx(lx + 1, ly + 1, lz)];
                let sz1 = sdf_grid[g_idx(lx + 1, ly + 1, lz + 1)];
                if (sz0 < 0.0) != (sz1 < 0.0) {
                    let (c1, c2, c3) = (cell_to_vert[c_idx(lx + 1, ly, lz)], cell_to_vert[c_idx(lx + 1, ly + 1, lz)], cell_to_vert[c_idx(lx, ly + 1, lz)]);
                    if c1 != u32::MAX && c2 != u32::MAX && c3 != u32::MAX {
                        emit_quad(&vertices, &mut indices, c0, c1, c2, c3, sz0 < 0.0);
                    }
                }
            }
        }
    }

    (vertices, indices)
}

#[inline]
fn emit_quad(
    verts: &[TerrainVertex],
    indices: &mut Vec<u32>,
    c0: u32,
    c1: u32,
    c2: u32,
    c3: u32,
    positive_outward: bool,
) {
    let p0 = Vec3::from_array(verts[c0 as usize].position);
    let p1 = Vec3::from_array(verts[c1 as usize].position);
    let p2 = Vec3::from_array(verts[c2 as usize].position);
    let p3 = Vec3::from_array(verts[c3 as usize].position);

    let diag02 = p0.distance_squared(p2);
    let diag13 = p1.distance_squared(p3);

    if positive_outward {
        if diag02 <= diag13 {
            indices.extend_from_slice(&[c0, c1, c2, c0, c2, c3]);
        } else {
            indices.extend_from_slice(&[c0, c1, c3, c1, c2, c3]);
        }
    } else if diag02 <= diag13 {
        indices.extend_from_slice(&[c0, c2, c1, c0, c3, c2]);
    } else {
        indices.extend_from_slice(&[c0, c3, c1, c1, c3, c2]);
    }
}

/// Soft multi-scale 3D SDF ambient occlusion probe
fn compute_voxel_ao(world: &VoxelWorld, p: Vec3, n: Vec3) -> f32 {
    let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let tangent = n.cross(up).normalize_or_zero();
    let bitangent = n.cross(tangent).normalize_or_zero();

    let dirs = [
        n,
        (n + tangent * 0.65).normalize(),
        (n - tangent * 0.65).normalize(),
        (n + bitangent * 0.65).normalize(),
        (n - bitangent * 0.65).normalize(),
    ];

    let mut occ = 0.0f32;
    let steps = [(2.0f32, 0.34f32), (4.5f32, 0.25f32), (9.0f32, 0.16f32)];
    for &(dist, weight) in &steps {
        for &d in &dirs {
            let s = world.sample_sdf_trilinear(p + d * dist);
            let expected = dist * 0.72;
            let deficit = ((expected - s) / expected).clamp(0.0, 1.0);
            occ += deficit * weight * 0.2;
        }
    }

    (1.0 - occ * 1.05).clamp(0.24, 1.0)
}
