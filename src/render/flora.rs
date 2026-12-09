use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use rayon::prelude::*;
use std::f32::consts::TAU;

use crate::voxel::world::{VoxelMat, VoxelWorld};

/// High-detail procedural 3D botanical vertex with wind flexibility, baked AO & material tag
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct FloraVertex {
    pub pos: [f32; 3],
    pub flex: f32,
    pub normal: [f32; 3],
    pub ao: f32,
    pub color: [f32; 3],
    /// 0.0 = foliage/grass/leaves (palette-tinted + SSS), 1.0 = wood bark, 2.0 = wildflower petals
    pub mat_type: f32,
}

impl FloraVertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FloraVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 28,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 44,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }
}

/// Compact 32-byte GPU instance data for millions of blades & thousands of trees
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct FloraInstance {
    /// [world_x, world_y, world_z, uniform_scale]
    pub pos_scale: [f32; 4],
    /// [yaw_rad, tint_var (0..1), height_scale, max_draw_dist]
    pub rot_tint_kind: [f32; 4],
}

impl FloraInstance {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FloraInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

pub struct FloraMeshData {
    pub vertices: Vec<FloraVertex>,
    pub indices: Vec<u32>,
}

pub struct FloraScatterData {
    pub long_grass: Vec<FloraInstance>,
    pub wildflowers: Vec<FloraInstance>,
    pub ferns: Vec<FloraInstance>,
    pub pines: Vec<FloraInstance>,
    pub broadleaf_trees: Vec<FloraInstance>,
}

// ============================================================================
// Deterministic Fast Spatial Hash & 2D Value Noise (for natural botanical groves)
// ============================================================================

#[inline]
fn hash2(x: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374761393)
        ^ (z as u32).wrapping_mul(668265263)
        ^ seed.wrapping_mul(2147483647);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x45d9f3b);
    x = (x ^ (x >> 16)).wrapping_mul(0x45d9f3b);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn vnoise2(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let a = hash2(ix, iz, seed);
    let b = hash2(ix + 1, iz, seed);
    let c = hash2(ix, iz + 1, seed);
    let d = hash2(ix + 1, iz + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

fn fbm2(x: f32, z: f32, seed: u32) -> f32 {
    vnoise2(x, z, seed) * 0.58
        + vnoise2(x * 2.07 + 13.4, z * 2.07 - 7.1, seed + 17) * 0.28
        + vnoise2(x * 4.31 - 5.2, z * 4.31 + 19.8, seed + 37) * 0.14
}

// ============================================================================
// Procedural 3D Botanical Mesh Builders
// ============================================================================

/// Helper: add a curved, tapered 3D botanical blade/ribbon (4 vertical segments + pointed tip)
fn push_curved_blade(
    verts: &mut Vec<FloraVertex>,
    indices: &mut Vec<u32>,
    base: Vec3,
    yaw: f32,
    height: f32,
    base_width: f32,
    arch_dist: f32,
    droop_tip: f32,
    root_col: [f32; 3],
    tip_col: [f32; 3],
    mat_type: f32,
    flex_scale: f32,
) {
    let segs = 4usize;
    let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
    let right = Vec3::new(-dir.z, 0.0, dir.x);
    let v_start = verts.len() as u32;

    for s in 0..segs {
        let t = s as f32 / segs as f32;
        let w = base_width * (1.0 - t * 0.78);
        let fwd = arch_dist * (t * t);
        let y = height * t - droop_tip * (t * t * t);
        let center = base + dir * fwd + Vec3::Y * y;

        // Smooth outward-arched normal so curved blades catch warm sunlight naturally
        let n_up = (Vec3::Y * 0.72 + dir * (0.35 + t * 0.45)).normalize();
        let n_l = (n_up - right * 0.28).normalize();
        let n_r = (n_up + right * 0.28).normalize();

        let col = [
            root_col[0] + (tip_col[0] - root_col[0]) * t,
            root_col[1] + (tip_col[1] - root_col[1]) * t,
            root_col[2] + (tip_col[2] - root_col[2]) * t,
        ];
        let ao = 0.44 + 0.56 * t.sqrt();
        let flex = (t * t) * flex_scale;

        verts.push(FloraVertex {
            pos: (center - right * (w * 0.5)).to_array(),
            flex,
            normal: n_l.to_array(),
            ao,
            color: col,
            mat_type,
        });
        verts.push(FloraVertex {
            pos: (center + right * (w * 0.5)).to_array(),
            flex,
            normal: n_r.to_array(),
            ao,
            color: col,
            mat_type,
        });
    }

    // Pointed blade apex vertex
    let tip_pos = base + dir * arch_dist + Vec3::Y * (height - droop_tip);
    let tip_n = (Vec3::Y * 0.62 + dir * 0.78).normalize();
    verts.push(FloraVertex {
        pos: tip_pos.to_array(),
        flex: flex_scale,
        normal: tip_n.to_array(),
        ao: 1.0,
        color: tip_col,
        mat_type,
    });

    for s in 0..(segs - 1) {
        let b = v_start + (s * 2) as u32;
        indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
    }
    let last_pair = v_start + ((segs - 1) * 2) as u32;
    let tip_idx = last_pair + 2;
    indices.extend_from_slice(&[last_pair, last_pair + 1, tip_idx]);
}

/// Helper: add a tapered multi-ring organic wooden trunk or branch segment
fn push_branch_tube(
    verts: &mut Vec<FloraVertex>,
    indices: &mut Vec<u32>,
    p0: Vec3,
    p1: Vec3,
    bend: Vec3,
    r0: f32,
    r1: f32,
    rings: usize,
    sides: usize,
    col_bottom: [f32; 3],
    col_top: [f32; 3],
    flex_lo: f32,
    flex_hi: f32,
) {
    let axis = (p1 - p0).normalize_or_zero();
    let up_ref = if axis.y.abs() > 0.92 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let u_vec = axis.cross(up_ref).normalize();
    let v_vec = axis.cross(u_vec).normalize();
    let v_start = verts.len() as u32;

    for r in 0..=rings {
        let t = r as f32 / rings as f32;
        // Quadratic Bezier slight organic bend
        let inv = 1.0 - t;
        let mid = (p0 + p1) * 0.5 + bend;
        let c = p0 * (inv * inv) + mid * (2.0 * inv * t) + p1 * (t * t);
        let flare = if r == 0 { 1.32 } else { 1.0 };
        let rad = (r0 + (r1 - r0) * t) * flare;
        let col = [
            col_bottom[0] + (col_top[0] - col_bottom[0]) * t,
            col_bottom[1] + (col_top[1] - col_bottom[1]) * t,
            col_bottom[2] + (col_top[2] - col_bottom[2]) * t,
        ];
        let ao = 0.52 + 0.36 * t;
        let flex = flex_lo + (flex_hi - flex_lo) * (t * t);

        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * TAU;
            let rib = 1.0 + 0.08 * (ang * 3.0 + t * 4.0).sin();
            let radial = (u_vec * ang.cos() + v_vec * ang.sin()).normalize();
            let pos = c + radial * (rad * rib);
            verts.push(FloraVertex {
                pos: pos.to_array(),
                flex,
                normal: radial.to_array(),
                ao,
                color: col,
                mat_type: 1.0, // Bark
            });
        }
    }

    for r in 0..rings {
        let row0 = v_start + (r * sides) as u32;
        let row1 = row0 + sides as u32;
        for s in 0..sides {
            let ns = (s + 1) % sides;
            let a = row0 + s as u32;
            let b = row0 + ns as u32;
            let c = row1 + s as u32;
            let d = row1 + ns as u32;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
}

/// Helper: add a sculpted multi-faceted organic foliage cluster puff (for broadleaf canopies & shrubs)
fn push_foliage_cluster(
    verts: &mut Vec<FloraVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    radii: Vec3,
    crown_center: Vec3,
    seed: u32,
    flex: f32,
) {
    let lat_steps = 5usize;
    let lon_steps = 8usize;
    let v_start = verts.len() as u32;

    for lat in 0..=lat_steps {
        let v = lat as f32 / lat_steps as f32;
        let phi = v * std::f32::consts::PI;
        let sin_p = phi.sin();
        let cos_p = phi.cos();

        for lon in 0..lon_steps {
            let u = lon as f32 / lon_steps as f32;
            let theta = u * TAU;
            let dir = Vec3::new(sin_p * theta.cos(), cos_p, sin_p * theta.sin());

            // Sculpt organic leafy lumpiness so canopies look botanical, never plastic spheres!
            let bump = 0.84
                + 0.24 * (theta * 3.0 + phi * 2.0 + seed as f32 * 0.7).sin()
                + 0.14 * (theta * 5.0 - phi * 3.0 + seed as f32 * 1.3).cos();
            // Slightly flatten bottom of canopy boughs
            let y_sq = if dir.y < 0.0 { 0.76 } else { 1.04 };
            let local = Vec3::new(dir.x * radii.x, dir.y * radii.y * y_sq, dir.z * radii.z) * bump;
            let pos = center + local;

            // Outward spherical canopy normal blends local & crown direction for gorgeous sunlit volume!
            let crown_n = (pos - crown_center).normalize_or_zero();
            let normal = (dir * 0.45 + crown_n * 0.55 + Vec3::Y * 0.15).normalize();

            // Sunlit outer top -> rich shaded inner underside
            let sun_h = ((pos.y - crown_center.y) / (radii.y * 2.2) + 0.5).clamp(0.0, 1.0);
            let out_f = (crown_n.dot(dir) * 0.5 + 0.5).clamp(0.0, 1.0);
            let ao = (0.42 + 0.38 * out_f + 0.20 * sun_h).clamp(0.38, 1.0);

            let dark = [0.11, 0.27, 0.12];
            let bright = [0.36, 0.62, 0.22];
            let t = (sun_h * 0.65 + out_f * 0.35).clamp(0.0, 1.0);
            let col = [
                dark[0] + (bright[0] - dark[0]) * t,
                dark[1] + (bright[1] - dark[1]) * t,
                dark[2] + (bright[2] - dark[2]) * t,
            ];

            verts.push(FloraVertex {
                pos: pos.to_array(),
                flex: flex * (0.65 + 0.35 * out_f),
                normal: normal.to_array(),
                ao,
                color: col,
                mat_type: 0.0,
            });
        }
    }

    for lat in 0..lat_steps {
        let row0 = v_start + (lat * lon_steps) as u32;
        let row1 = row0 + lon_steps as u32;
        for lon in 0..lon_steps {
            let nlon = (lon + 1) % lon_steps;
            let a = row0 + lon as u32;
            let b = row0 + nlon as u32;
            let c = row1 + lon as u32;
            let d = row1 + nlon as u32;
            indices.extend_from_slice(&[a, c, d, a, d, b]);
        }
    }
}

/// Mesh 0: High-Detail 18-Blade Curved Long Grass & Meadow Tuft Clump
pub fn build_long_grass_mesh() -> FloraMeshData {
    let mut vertices = Vec::with_capacity(220);
    let mut indices = Vec::with_capacity(420);

    let blade_count = 18u32;
    for i in 0..blade_count {
        let r0 = hash_u32(i * 31 + 7);
        let r1 = hash_u32(i * 73 + 19);
        let r2 = hash_u32(i * 113 + 41);

        let ang = (i as f32 / blade_count as f32) * TAU + (r0 - 0.5) * 0.42;
        let radial = 0.06 + r1 * 0.34;
        let base = Vec3::new(ang.cos() * radial, -0.05, ang.sin() * radial);

        // Tall graceful inner blades + slightly shorter arched outer blades
        let height = 0.55 + r2 * 0.72 + (1.0 - radial) * 0.25;
        let width = 0.075 + r1 * 0.045;
        let arch = 0.22 + r0 * 0.34;
        let droop = 0.08 + r2 * 0.14;

        let root_col = [0.22, 0.38, 0.15];
        let tip_col = [
            0.66 + r0 * 0.24,
            0.84 + r1 * 0.14,
            0.30 + r2 * 0.12,
        ];

        push_curved_blade(
            &mut vertices,
            &mut indices,
            base,
            ang + (r1 - 0.5) * 0.5,
            height,
            width,
            arch,
            droop,
            root_col,
            tip_col,
            0.0,
            1.0,
        );
    }

    FloraMeshData { vertices, indices }
}

/// Mesh 1: High-Detail Wildflower & Clover Cluster (leafy tuft + 4 arched 3D 6-petal blossoms!)
pub fn build_wildflower_mesh() -> FloraMeshData {
    let mut vertices = Vec::with_capacity(240);
    let mut indices = Vec::with_capacity(420);

    // 8 lush basal grass/clover leaves
    for i in 0..8u32 {
        let r0 = hash_u32(i * 53 + 11);
        let ang = (i as f32 / 8.0) * TAU + (r0 - 0.5) * 0.35;
        let base = Vec3::new(ang.cos() * 0.14, -0.04, ang.sin() * 0.14);
        push_curved_blade(
            &mut vertices,
            &mut indices,
            base,
            ang,
            0.42 + r0 * 0.28,
            0.085,
            0.24 + r0 * 0.14,
            0.09,
            [0.20, 0.36, 0.14],
            [0.54, 0.78, 0.28],
            0.0,
            0.85,
        );
    }

    // 4 slender flower stems topped with 3D cupped 6-petal blossoms!
    for f in 0..4u32 {
        let r0 = hash_u32(f * 97 + 23);
        let r1 = hash_u32(f * 131 + 59);
        let ang = (f as f32 / 4.0) * TAU + 0.4 + r0 * 0.5;
        let rad = 0.08 + r1 * 0.20;
        let stem_base = Vec3::new(ang.cos() * rad, -0.04, ang.sin() * rad);
        let stem_h = 0.72 + r0 * 0.46;
        let arch = 0.18 + r1 * 0.18;
        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());

        push_curved_blade(
            &mut vertices,
            &mut indices,
            stem_base,
            ang,
            stem_h,
            0.045,
            arch,
            0.04,
            [0.24, 0.40, 0.16],
            [0.46, 0.70, 0.26],
            0.0,
            1.05,
        );

        let head = stem_base + dir * arch + Vec3::Y * (stem_h - 0.03);
        let center_idx = vertices.len() as u32;
        // Golden sunlit stamen center
        vertices.push(FloraVertex {
            pos: (head + Vec3::Y * 0.035).to_array(),
            flex: 1.05,
            normal: [0.0, 1.0, 0.0],
            ao: 0.92,
            color: [1.0, 0.82, 0.20],
            mat_type: 1.0, // Keep golden center warm regardless of petal tint
        });

        let petals = 6u32;
        let p_rad = 0.15 + r1 * 0.06;
        for p in 0..petals {
            let pang = (p as f32 / petals as f32) * TAU + r0 * 2.0;
            let pd = Vec3::new(pang.cos(), 0.22, pang.sin()).normalize();
            let pr = Vec3::new(-pang.sin(), 0.0, pang.cos());
            let base_i = vertices.len() as u32;

            let p_l = head + pd * (p_rad * 0.52) - pr * (p_rad * 0.34);
            let p_r = head + pd * (p_rad * 0.52) + pr * (p_rad * 0.34);
            let p_tip = head + pd * p_rad + Vec3::Y * 0.04;
            let pn = (Vec3::Y * 0.8 + pd * 0.35).normalize();

            vertices.push(FloraVertex {
                pos: p_l.to_array(),
                flex: 1.05,
                normal: pn.to_array(),
                ao: 0.90,
                color: [0.95, 0.94, 0.92],
                mat_type: 2.0, // Wildflower petal (tinted per instance in shader!)
            });
            vertices.push(FloraVertex {
                pos: p_r.to_array(),
                flex: 1.05,
                normal: pn.to_array(),
                ao: 0.90,
                color: [0.95, 0.94, 0.92],
                mat_type: 2.0,
            });
            vertices.push(FloraVertex {
                pos: p_tip.to_array(),
                flex: 1.08,
                normal: pn.to_array(),
                ao: 1.0,
                color: [1.0, 0.99, 0.98],
                mat_type: 2.0,
            });
            indices.extend_from_slice(&[center_idx, base_i, base_i + 1, base_i, base_i + 2, base_i + 1]);
        }
    }

    FloraMeshData { vertices, indices }
}

/// Mesh 2: High-Detail 3D Woodland Fern & Coastal Bush (11 arching scalloped fronds + leafy heart)
pub fn build_fern_shrub_mesh() -> FloraMeshData {
    let mut vertices = Vec::with_capacity(320);
    let mut indices = Vec::with_capacity(580);

    // 11 gracefully arched outer & inner fern fronds (rich deep woodland fern greens!)
    let fronds = 13u32;
    for i in 0..fronds {
        let r0 = hash_u32(i * 47 + 13);
        let r1 = hash_u32(i * 89 + 29);
        let inner = i >= 8;
        let ang = if inner {
            ((i - 8) as f32 / 5.0) * TAU + 0.35 + r0 * 0.4
        } else {
            (i as f32 / 8.0) * TAU + (r0 - 0.5) * 0.32
        };

        let len = if inner { 0.85 + r1 * 0.25 } else { 1.18 + r1 * 0.42 };
        let h = if inner { 0.94 + r0 * 0.22 } else { 0.68 + r0 * 0.24 };
        let w = if inner { 0.34 } else { 0.46 };

        push_curved_blade(
            &mut vertices,
            &mut indices,
            Vec3::new(ang.cos() * 0.08, -0.05, ang.sin() * 0.08),
            ang,
            h,
            w,
            len,
            0.28 + r1 * 0.16,
            [0.08, 0.22, 0.10],
            [0.26 + r0 * 0.10, 0.50 + r1 * 0.10, 0.18],
            0.0,
            0.68,
        );
    }

    // Add 3 rich deep-green nestled leafy shrub puffs near the base for lush volume
    for b in 0..3u32 {
        let ang = (b as f32 / 3.0) * TAU + 0.5;
        let c = Vec3::new(ang.cos() * 0.30, 0.34, ang.sin() * 0.30);
        push_foliage_cluster(
            &mut vertices,
            &mut indices,
            c,
            Vec3::new(0.42, 0.30, 0.42),
            Vec3::new(0.0, 0.22, 0.0),
            b * 19 + 5,
            0.35,
        );
    }

    FloraMeshData { vertices, indices }
}

/// Mesh 3: High-Detail Multi-Tiered Alpine Conifer / Pine Tree (bark trunk + 7 scalloped drooping bough layers!)
pub fn build_alpine_pine_mesh() -> FloraMeshData {
    let mut vertices = Vec::with_capacity(950);
    let mut indices = Vec::with_capacity(1800);

    let total_h = 10.5f32;
    // Tapered slightly curved wood trunk with flared roots
    push_branch_tube(
        &mut vertices,
        &mut indices,
        Vec3::new(0.0, -0.45, 0.0),
        Vec3::new(0.08, total_h * 0.92, -0.06),
        Vec3::new(0.16, 0.0, 0.10),
        0.44,
        0.07,
        5,
        7,
        [0.20, 0.13, 0.08],
        [0.32, 0.21, 0.13],
        0.0,
        0.18,
    );

    // 9 densely overlapping layered tiers of organically drooping, scalloped evergreen boughs!
    let tiers = 9usize;
    for tier in 0..tiers {
        let tf = tier as f32 / (tiers - 1) as f32; // 0 = bottom wide boughs, 1 = sharp spruce spire top
        let y_base = 1.9 + tf * (total_h - 2.35);
        let tier_rad = (1.0 - tf * 0.84) * 2.95 + 0.22;
        let branches = if tier < 3 { 9usize } else if tier < 6 { 8 } else if tier < 8 { 6 } else { 5 };
        let tier_rot = tier as f32 * 0.71;

        for b in 0..branches {
            let r0 = hash_u32((tier * 37 + b * 17 + 11) as u32);
            let r1 = hash_u32((tier * 59 + b * 23 + 31) as u32);
            let ang = tier_rot + (b as f32 / branches as f32) * TAU + (r0 - 0.5) * 0.26;
            let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
            let right = Vec3::new(-dir.z, 0.0, dir.x);

            let b_len = tier_rad * (0.86 + r1 * 0.26);
            let droop = (1.0 - tf * 0.62) * (0.62 + r0 * 0.32);
            let b_width = b_len * 0.58;
            let b_thick = 0.26 + (1.0 - tf) * 0.20;

            let p_root = Vec3::new(0.0, y_base + 0.24, 0.0);
            let p_mid = dir * (b_len * 0.52) + Vec3::Y * (y_base + 0.14 - droop * 0.35);
            let p_tip = dir * b_len + Vec3::Y * (y_base - droop);
            let p_top = p_mid + Vec3::Y * b_thick;
            let p_bot = p_mid - Vec3::Y * (b_thick * 0.55);
            let p_left = p_mid - right * (b_width * 0.52) - Vec3::Y * (droop * 0.18);
            let p_right = p_mid + right * (b_width * 0.52) - Vec3::Y * (droop * 0.18);

            let v0 = vertices.len() as u32;
            // Rich evergreen palette (deep shadowed cedar inner -> crisp alpine spruce outer tips)
            let inner_col = [0.06, 0.19, 0.12];
            let mid_col = [0.11, 0.31 + tf * 0.07, 0.17];
            let tip_col = [0.20 + tf * 0.08, 0.44 + tf * 0.10, 0.20 + r0 * 0.04];
            let flex_mid = (0.14 + tf * 0.20) * 0.6;
            let flex_tip = 0.18 + tf * 0.26;

            let n_up = (Vec3::Y * 0.82 + dir * 0.45).normalize();
            let n_l = (Vec3::Y * 0.45 + dir * 0.35 - right * 0.72).normalize();
            let n_r = (Vec3::Y * 0.45 + dir * 0.35 + right * 0.72).normalize();
            let n_tip = (Vec3::Y * 0.48 + dir * 0.85).normalize();
            let n_bot = (-Vec3::Y * 0.85 + dir * 0.25).normalize();

            vertices.push(FloraVertex { pos: p_root.to_array(), flex: flex_mid * 0.3, normal: n_up.to_array(), ao: 0.38, color: inner_col, mat_type: 0.0 });
            vertices.push(FloraVertex { pos: p_top.to_array(), flex: flex_mid, normal: n_up.to_array(), ao: 0.88 + tf * 0.10, color: mid_col, mat_type: 0.0 });
            vertices.push(FloraVertex { pos: p_left.to_array(), flex: flex_mid * 1.15, normal: n_l.to_array(), ao: 0.72, color: mid_col, mat_type: 0.0 });
            vertices.push(FloraVertex { pos: p_right.to_array(), flex: flex_mid * 1.15, normal: n_r.to_array(), ao: 0.72, color: mid_col, mat_type: 0.0 });
            vertices.push(FloraVertex { pos: p_tip.to_array(), flex: flex_tip, normal: n_tip.to_array(), ao: 1.0, color: tip_col, mat_type: 0.0 });
            vertices.push(FloraVertex { pos: p_bot.to_array(), flex: flex_mid, normal: n_bot.to_array(), ao: 0.36, color: inner_col, mat_type: 0.0 });

            indices.extend_from_slice(&[
                v0, v0 + 2, v0 + 1,
                v0, v0 + 1, v0 + 3,
                v0 + 1, v0 + 2, v0 + 4,
                v0 + 1, v0 + 4, v0 + 3,
                v0, v0 + 5, v0 + 2,
                v0, v0 + 3, v0 + 5,
                v0 + 5, v0 + 4, v0 + 2,
                v0 + 5, v0 + 3, v0 + 4,
            ]);
        }
    }

    // Crisp tapered evergreen needle leader spire at the very top (matching spruce color!)
    let spire_v0 = vertices.len() as u32;
    let spire_top = Vec3::new(0.08, total_h + 0.55, -0.06);
    let spire_base_y = total_h - 0.75;
    vertices.push(FloraVertex {
        pos: spire_top.to_array(),
        flex: 0.34,
        normal: [0.0, 1.0, 0.0],
        ao: 1.0,
        color: [0.24, 0.48, 0.22],
        mat_type: 0.0,
    });
    for s in 0..5u32 {
        let a = (s as f32 / 5.0) * TAU;
        let d = Vec3::new(a.cos(), 0.0, a.sin());
        vertices.push(FloraVertex {
            pos: (Vec3::new(0.06, spire_base_y, -0.05) + d * 0.42).to_array(),
            flex: 0.26,
            normal: (d * 0.75 + Vec3::Y * 0.65).normalize().to_array(),
            ao: 0.78,
            color: [0.14, 0.35, 0.18],
            mat_type: 0.0,
        });
    }
    for s in 0..5u32 {
        let a = spire_v0 + 1 + s;
        let b = spire_v0 + 1 + ((s + 1) % 5);
        indices.extend_from_slice(&[spire_v0, b, a]);
    }

    FloraMeshData { vertices, indices }
}

/// Mesh 4: High-Detail Stylized Broadleaf Meadow / Oak Tree (branching trunk + 16 organic leafy bough clusters!)
pub fn build_broadleaf_tree_mesh() -> FloraMeshData {
    let mut vertices = Vec::with_capacity(1400);
    let mut indices = Vec::with_capacity(2600);

    let trunk_top = Vec3::new(0.28, 3.9, 0.14);
    // Main organic curving wood trunk with flared roots
    push_branch_tube(
        &mut vertices,
        &mut indices,
        Vec3::new(0.0, -0.5, 0.0),
        trunk_top,
        Vec3::new(-0.35, 0.0, 0.22),
        0.58,
        0.30,
        5,
        8,
        [0.24, 0.16, 0.10],
        [0.34, 0.23, 0.15],
        0.0,
        0.10,
    );

    // 5 primary woody limbs forking out into the lush canopy
    let crown_center = Vec3::new(0.2, 6.2, 0.1);
    let limb_specs = [
        (Vec3::new(1.85, 5.7, 0.85), Vec3::new(0.4, 0.3, 0.2), 1.65),
        (Vec3::new(-1.75, 5.9, 1.05), Vec3::new(-0.3, 0.4, 0.3), 1.72),
        (Vec3::new(-0.95, 5.6, -1.75), Vec3::new(-0.2, 0.3, -0.4), 1.60),
        (Vec3::new(1.45, 5.8, -1.45), Vec3::new(0.3, 0.35, -0.3), 1.55),
        (Vec3::new(0.15, 7.2, 0.25), Vec3::new(0.2, 0.2, -0.2), 1.85),
    ];

    for (idx, &(end_p, bend, rad)) in limb_specs.iter().enumerate() {
        let start_p = trunk_top * 0.88 + Vec3::new(0.0, -0.25, 0.0);
        push_branch_tube(
            &mut vertices,
            &mut indices,
            start_p,
            end_p,
            bend,
            0.24,
            0.10,
            3,
            6,
            [0.28, 0.19, 0.12],
            [0.36, 0.25, 0.16],
            0.08,
            0.22,
        );

        // Main leafy bough cluster at limb tip + 2 overlapping sub-clusters for rich stylized depth!
        push_foliage_cluster(
            &mut vertices,
            &mut indices,
            end_p + Vec3::Y * 0.45,
            Vec3::new(rad, rad * 0.78, rad),
            crown_center,
            (idx * 17 + 3) as u32,
            0.26,
        );
        let side_ang = idx as f32 * 1.25 + 0.6;
        let off1 = Vec3::new(side_ang.cos() * rad * 0.58, 0.35, side_ang.sin() * rad * 0.58);
        push_foliage_cluster(
            &mut vertices,
            &mut indices,
            end_p + off1,
            Vec3::new(rad * 0.72, rad * 0.62, rad * 0.72),
            crown_center,
            (idx * 31 + 11) as u32,
            0.30,
        );
        let off2 = Vec3::new(-side_ang.sin() * rad * 0.48, 0.65, side_ang.cos() * rad * 0.48);
        push_foliage_cluster(
            &mut vertices,
            &mut indices,
            end_p + off2,
            Vec3::new(rad * 0.64, rad * 0.58, rad * 0.64),
            crown_center,
            (idx * 43 + 29) as u32,
            0.32,
        );
    }

    // Sunlit crown crest puff
    push_foliage_cluster(
        &mut vertices,
        &mut indices,
        Vec3::new(0.25, 8.2, 0.15),
        Vec3::new(1.75, 1.35, 1.75),
        crown_center,
        77,
        0.34,
    );

    FloraMeshData { vertices, indices }
}

// ============================================================================
// Ecological World Flora Scatterer (Rayon-Parallel, Respects Biomes & Erosion!)
// ============================================================================

/// Generates ecologically realistic GPU instances for long grass, wildflowers, ferns & trees
/// directly from the live 3D voxel world!
pub fn scatter_world_flora(world: &VoxelWorld, density: f32) -> FloraScatterData {
    let density = density.clamp(0.0, 1.5);
    if density <= 0.01 {
        return FloraScatterData {
            long_grass: Vec::new(),
            wildflowers: Vec::new(),
            ferns: Vec::new(),
            pines: Vec::new(),
            broadleaf_trees: Vec::new(),
        };
    }

    let sx = world.size_x;
    let sz = world.size_z;
    let scale = world.voxel_scale;
    let sea = world.sea_level;
    let snow = world.snow_line;
    let detail_boost = 0.65 + 0.35 * world.detail.clamp(0.0, 1.0);
    let eff_density = density * detail_boost;

    // Helper closure to evaluate exact surface height & normal at floating voxel (fx, fz)
    let sample_ground = |fx: f32, fz: f32| -> Option<(f32, Vec3, f32, f32, f32, VoxelMat)> {
        if fx < 3.0 || fz < 3.0 || fx >= (sx - 4) as f32 || fz >= (sz - 4) as f32 {
            return None;
        }
        let h = world.sample_2d_bilinear(&world.surface_height, fx, fz);
        if h <= sea + 0.75 || h >= (world.size_y - 4) as f32 {
            return None;
        }
        let wd = world.sample_2d_bilinear(&world.water_depth, fx, fz);
        if wd > 0.10 {
            return None;
        }
        let hl = world.sample_2d_bilinear(&world.surface_height, fx - 1.0, fz);
        let hr = world.sample_2d_bilinear(&world.surface_height, fx + 1.0, fz);
        let hd = world.sample_2d_bilinear(&world.surface_height, fx, fz - 1.0);
        let hu = world.sample_2d_bilinear(&world.surface_height, fx, fz + 1.0);
        let n = Vec3::new(hl - hr, 2.0, hd - hu).normalize();
        let wet = world.sample_2d_bilinear(&world.wetness, fx, fz);
        let wear = world.sample_2d_bilinear(&world.flow_wear, fx, fz);
        let mat = world.get_mat(fx.round() as i32, (h - 0.5).round() as i32, fz.round() as i32);
        Some((h, n, wet, wear, wd, mat))
    };

    // 1. Parallel scatter of Dense Swaying Long Grass + Wildflowers + Woodland Ferns (cell stride ~1.0-1.25 voxels)
    // Process rows in parallel with Rayon so scattering 120,000+ instances takes < 12 ms!
    let rows: Vec<(Vec<FloraInstance>, Vec<FloraInstance>, Vec<FloraInstance>)> = (4..(sz - 4))
        .into_par_iter()
        .map(|gz| {
            let mut row_grass = Vec::with_capacity(380);
            let mut row_flowers = Vec::with_capacity(70);
            let mut row_ferns = Vec::with_capacity(30);

            for gx in 4..(sx - 4) {
                let fz0 = gz as f32;
                let fx0 = gx as f32;
                let h_rough = world.surface_height[world.idx_2d(gx, gz)];
                // Fast early-out for underwater ocean & high snow peaks
                if h_rough < sea + 1.4 || h_rough > snow + 2.0 {
                    continue;
                }

                // Macro ecological zone noises
                let grove_n = fbm2(fx0 * 0.022, fz0 * 0.022, 101);
                let meadow_n = fbm2(fx0 * 0.048, fz0 * 0.048, 211);
                let flower_n = fbm2(fx0 * 0.065, fz0 * 0.065, 307);

                // Up to 2 dense grass tufts per fertile square voxel cell (scaled by eff_density!)
                let sub_slots = if eff_density > 0.85 { 2 } else { 1 };
                for sub in 0..sub_slots {
                    let sseed = 401 + sub as u32 * 97;
                    let r_keep = hash2(gx as i32, gz as i32, sseed);
                    let jx = hash2(gx as i32, gz as i32, sseed + 13);
                    let jz = hash2(gx as i32, gz as i32, sseed + 29);
                    let fx = fx0 + jx;
                    let fz = fz0 + jz;

                    let Some((h, n, wet, _wear, _wd, mat)) = sample_ground(fx, fz) else {
                        continue;
                    };
                    if matches!(mat, VoxelMat::Rock | VoxelMat::Snow | VoxelMat::Basalt | VoxelMat::Sand) {
                        continue;
                    }
                    // Fertile grass zone: above beach sand, below alpine snowline, gentle-to-moderate slope
                    let above_sand = ((h - (sea + 2.6)) / 3.2).clamp(0.0, 1.0);
                    let below_snow = (((snow - 2.0) - h) / 7.5).clamp(0.0, 1.0);
                    let slope_ok = ((n.y - 0.68) / 0.22).clamp(0.0, 1.0);
                    let prob = above_sand * below_snow * slope_ok * (0.42 + 0.58 * meadow_n) * eff_density * 0.72;

                    if r_keep < prob {
                        let yaw = hash2(gx as i32, gz as i32, sseed + 47) * TAU;
                        let tint = hash2(gx as i32, gz as i32, sseed + 61);
                        let sc = 0.78 + hash2(gx as i32, gz as i32, sseed + 79) * 0.62;
                        let h_sc = 0.75 + meadow_n * 0.55 + wet * 0.25;
                        row_grass.push(FloraInstance {
                            pos_scale: [fx * scale, (h - 0.08) * scale, fz * scale, sc],
                            rot_tint_kind: [yaw, tint, h_sc, 165.0],
                        });
                    }
                }

                // Sunlit wildflower patches in lush meadows
                let r_fl = hash2(gx as i32, gz as i32, 709);
                if flower_n > 0.56 && r_fl < 0.22 * eff_density {
                    let fx = fx0 + hash2(gx as i32, gz as i32, 719);
                    let fz = fz0 + hash2(gx as i32, gz as i32, 733);
                    if let Some((h, n, _wet, _wear, _wd, mat)) = sample_ground(fx, fz) {
                        if !matches!(mat, VoxelMat::Rock | VoxelMat::Snow | VoxelMat::Sand | VoxelMat::Basalt)
                            && h > sea + 4.0
                            && h < snow - 5.0
                            && n.y > 0.78
                        {
                            let yaw = hash2(gx as i32, gz as i32, 743) * TAU;
                            let tint = hash2(gx as i32, gz as i32, 757);
                            let sc = 0.85 + hash2(gx as i32, gz as i32, 769) * 0.55;
                            row_flowers.push(FloraInstance {
                                pos_scale: [fx * scale, (h - 0.06) * scale, fz * scale, sc],
                                rot_tint_kind: [yaw, tint, 1.0, 145.0],
                            });
                        }
                    }
                }

                // Lush woodland ferns & coastal shrubs (favor groves, damp valleys & rock borders!)
                let r_fn = hash2(gx as i32, gz as i32, 821);
                if (grove_n > 0.48 || meadow_n > 0.62) && r_fn < 0.065 * eff_density {
                    let fx = fx0 + hash2(gx as i32, gz as i32, 829);
                    let fz = fz0 + hash2(gx as i32, gz as i32, 839);
                    if let Some((h, n, wet, wear, _wd, mat)) = sample_ground(fx, fz) {
                        if !matches!(mat, VoxelMat::Snow | VoxelMat::Basalt)
                            && h > sea + 2.8
                            && h < snow - 3.0
                            && n.y > 0.66
                        {
                            let damp_bonus = 0.55 + wet * 0.45 + wear * 0.35;
                            if r_fn < 0.055 * eff_density * damp_bonus {
                                let yaw = hash2(gx as i32, gz as i32, 853) * TAU;
                                let tint = hash2(gx as i32, gz as i32, 863);
                                let sc = 0.72 + hash2(gx as i32, gz as i32, 877) * 0.78;
                                row_ferns.push(FloraInstance {
                                    pos_scale: [fx * scale, (h - 0.08) * scale, fz * scale, sc],
                                    rot_tint_kind: [yaw, tint, 0.9 + tint * 0.25, 220.0],
                                });
                            }
                        }
                    }
                }
            }
            (row_grass, row_flowers, row_ferns)
        })
        .collect();

    let mut long_grass = Vec::new();
    let mut wildflowers = Vec::new();
    let mut ferns = Vec::new();
    for (mut g, mut f, mut fn_v) in rows {
        long_grass.append(&mut g);
        wildflowers.append(&mut f);
        ferns.append(&mut fn_v);
    }

    // Cap grass at a smooth budget (160k) if epic 512x512 world is active
    if long_grass.len() > 160_000 {
        let step = (long_grass.len() as f32 / 160_000.0).ceil() as usize;
        long_grass = long_grass.into_iter().step_by(step.max(1)).collect();
    }

    // 2. High-Detail Trees: Poisson-jittered 4.5-voxel grid -> natural forest groves & open glades!
    let mut pines = Vec::with_capacity(2200);
    let mut broadleaf_trees = Vec::with_capacity(1400);
    let tree_cell = 4.6f32;
    let nx = ((sx as f32 - 12.0) / tree_cell) as i32;
    let nz = ((sz as f32 - 12.0) / tree_cell) as i32;

    for tz in 0..nz {
        for tx in 0..nx {
            let jx = hash2(tx, tz, 911);
            let jz = hash2(tx, tz, 929);
            let fx = 6.0 + (tx as f32 + jx * 0.85) * tree_cell;
            let fz = 6.0 + (tz as f32 + jz * 0.85) * tree_cell;

            let Some((h, n, wet, _wear, _wd, mat)) = sample_ground(fx, fz) else {
                continue;
            };
            if matches!(mat, VoxelMat::Rock | VoxelMat::Sand | VoxelMat::Snow | VoxelMat::Basalt) {
                continue;
            }
            // Trees grow in sheltered valleys, rolling foothills & alpine treeline (avoid steep bare cliffs!)
            if h < sea + 4.2 || h > snow + 1.5 || n.y < 0.72 {
                continue;
            }

            // Natural forest clustering with sunny meadow clearings!
            let forest_n = fbm2(fx * 0.024, fz * 0.024, 101);
            let sub_clump = vnoise2(fx * 0.075, fz * 0.075, 521);
            let alt_frac = ((h - (sea + 4.0)) / (snow - sea).max(12.0)).clamp(0.0, 1.0);
            let treeline_fade = (1.0 - ((alt_frac - 0.72) / 0.30).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let forest_prob = ((forest_n - 0.36) / 0.34).clamp(0.0, 1.0)
                * (0.45 + 0.55 * sub_clump)
                * treeline_fade
                * (0.65 + wet * 0.35)
                * eff_density;

            let r_tree = hash2(tx, tz, 947);
            if r_tree < forest_prob * 0.74 {
                let yaw = hash2(tx, tz, 967) * TAU;
                let tint = hash2(tx, tz, 977);
                let sz_r = hash2(tx, tz, 991);
                // Smaller wind-hardened conifers near high treeline, grand tall trees in warm valleys
                let alt_scale = 1.0 - alt_frac * 0.32;
                let sc = (0.68 + sz_r * 0.58) * alt_scale;
                let h_sc = 0.85 + hash2(tx, tz, 1009) * 0.36;

                // Lower warm valleys favor broadleaf oaks; mid/high slopes favor alpine conifers!
                let pine_bias = (alt_frac * 1.25 + (1.0 - sub_clump) * 0.35).clamp(0.18, 0.95);
                let sp_r = hash2(tx, tz, 1019);
                let inst = FloraInstance {
                    pos_scale: [fx * scale, (h - 0.25) * scale, fz * scale, sc],
                    rot_tint_kind: [yaw, tint, h_sc, 900.0],
                };
                if sp_r < pine_bias {
                    pines.push(inst);
                } else {
                    broadleaf_trees.push(inst);
                }
            }
        }
    }

    FloraScatterData {
        long_grass,
        wildflowers,
        ferns,
        pines,
        broadleaf_trees,
    }
}
