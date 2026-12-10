use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

use crate::voxel::clipmap::VoxelClipmapStreamer;
use crate::voxel::generator::WorldGenParams;
use crate::voxel::world::{VoxelMat, VoxelWorld};

/// High-detail procedural 3D botanical vertex with UV + botanical texture array layer!
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct FloraVertex {
    pub pos: [f32; 3],
    pub flex: f32,
    pub normal: [f32; 3],
    pub ao: f32,
    pub color: [f32; 3],
    /// 0.0 = palette-harmonized foliage/grass, 1.0 = fissured bark, 2.0 = preserve species color (sakura/maple/flowers/berries/mushrooms), 3.0 = silver birch bark
    pub mat_type: f32,
    /// [u, v, botanical_tex_layer] where layer < 0.0 = solid 3D geometry, 0..8 = alpha-cutout sprigs/fronds, 9 = seamless bark
    pub uv_layer: [f32; 3],
}

impl FloraVertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FloraVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32 },
                wgpu::VertexAttribute { offset: 16, shader_location: 2, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 28, shader_location: 3, format: wgpu::VertexFormat::Float32 },
                wgpu::VertexAttribute { offset: 32, shader_location: 4, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 44, shader_location: 5, format: wgpu::VertexFormat::Float32 },
                wgpu::VertexAttribute { offset: 48, shader_location: 6, format: wgpu::VertexFormat::Float32x3 },
            ],
        }
    }
}

/// Compact 32-byte GPU instance data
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
                wgpu::VertexAttribute { offset: 0, shader_location: 7, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 16, shader_location: 8, format: wgpu::VertexFormat::Float32x4 },
            ],
        }
    }
}

pub struct FloraMeshData {
    pub vertices: Vec<FloraVertex>,
    pub indices: Vec<u32>,
}

/// 10 Distinct High-Detail Procedural Tree Species
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeSpecies {
    EnglishOak = 0,
    AlpineSpruce = 1,
    SilverBirch = 2,
    WeepingWillow = 3,
    CherryBlossom = 4,
    CoastRedwood = 5,
    CoconutPalm = 6,
    JapaneseMaple = 7,
    MediterraneanCypress = 8,
    HighlandTwistedPine = 9,
}

impl TreeSpecies {
    pub const ALL: [TreeSpecies; 10] = [
        Self::EnglishOak,
        Self::AlpineSpruce,
        Self::SilverBirch,
        Self::WeepingWillow,
        Self::CherryBlossom,
        Self::CoastRedwood,
        Self::CoconutPalm,
        Self::JapaneseMaple,
        Self::MediterraneanCypress,
        Self::HighlandTwistedPine,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::EnglishOak => "Ancient English Oak",
            Self::AlpineSpruce => "Alpine Blue Spruce",
            Self::SilverBirch => "Silver Birch",
            Self::WeepingWillow => "Weeping Willow",
            Self::CherryBlossom => "Japanese Cherry Blossom",
            Self::CoastRedwood => "Giant Coast Redwood",
            Self::CoconutPalm => "Coastal Coconut Palm",
            Self::JapaneseMaple => "Autumn Japanese Maple",
            Self::MediterraneanCypress => "Mediterranean Cypress",
            Self::HighlandTwistedPine => "Highland Twisted Pine",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::EnglishOak => "01_english_oak",
            Self::AlpineSpruce => "02_alpine_spruce",
            Self::SilverBirch => "03_silver_birch",
            Self::WeepingWillow => "04_weeping_willow",
            Self::CherryBlossom => "05_cherry_blossom",
            Self::CoastRedwood => "06_coast_redwood",
            Self::CoconutPalm => "07_coconut_palm",
            Self::JapaneseMaple => "08_japanese_maple",
            Self::MediterraneanCypress => "09_mediterranean_cypress",
            Self::HighlandTwistedPine => "10_highland_twisted_pine",
        }
    }
}

/// 10 Distinct High-Detail Assorted Foliage & Ground-Cover Species
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoliageSpecies {
    TallMeadowGrass = 0,
    WoodlandLadyFern = 1,
    WildflowerBouquet = 2,
    ForestBerryBush = 3,
    RiverCattailsReeds = 4,
    BroadleafHostas = 5,
    CoastalDuneOats = 6,
    AlpineLavender = 7,
    ForestMushrooms = 8,
    HighlandAgave = 9,
}

impl FoliageSpecies {
    pub const ALL: [FoliageSpecies; 10] = [
        Self::TallMeadowGrass,
        Self::WoodlandLadyFern,
        Self::WildflowerBouquet,
        Self::ForestBerryBush,
        Self::RiverCattailsReeds,
        Self::BroadleafHostas,
        Self::CoastalDuneOats,
        Self::AlpineLavender,
        Self::ForestMushrooms,
        Self::HighlandAgave,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::TallMeadowGrass => "Tall Meadow Grass & Seed Plumes",
            Self::WoodlandLadyFern => "Woodland Lady Fern",
            Self::WildflowerBouquet => "Wildflower & Lupine Bouquet",
            Self::ForestBerryBush => "Forest Berry Shrub",
            Self::RiverCattailsReeds => "Riverbank Cattails & Reeds",
            Self::BroadleafHostas => "Broadleaf Forest Hostas",
            Self::CoastalDuneOats => "Coastal Sea Oats & Dune Grass",
            Self::AlpineLavender => "Alpine Flowering Lavender",
            Self::ForestMushrooms => "Forest Floor Mushrooms & Moss",
            Self::HighlandAgave => "Highland Succulent Agave",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::TallMeadowGrass => "01_tall_meadow_grass",
            Self::WoodlandLadyFern => "02_woodland_lady_fern",
            Self::WildflowerBouquet => "03_wildflower_bouquet",
            Self::ForestBerryBush => "04_forest_berry_bush",
            Self::RiverCattailsReeds => "05_river_cattails_reeds",
            Self::BroadleafHostas => "06_broadleaf_hostas",
            Self::CoastalDuneOats => "07_coastal_dune_oats",
            Self::AlpineLavender => "08_alpine_lavender",
            Self::ForestMushrooms => "09_forest_mushrooms",
            Self::HighlandAgave => "10_highland_agave",
        }
    }
}

/// All 20 procedural species layers (0..10 foliage, 10..20 trees) for live worlds & botanical showcases!
pub const TOTAL_FLORA_LAYERS: usize = 20;

pub fn build_all_flora_meshes() -> Vec<(FloraMeshData, bool, &'static str)> {
    let mut out = Vec::with_capacity(TOTAL_FLORA_LAYERS);
    // 0..10: Assorted Foliage (ferns, berry bushes & hostas cast shadows too!)
    for sp in FoliageSpecies::ALL {
        let cast_shadow = matches!(
            sp,
            FoliageSpecies::WoodlandLadyFern
                | FoliageSpecies::ForestBerryBush
                | FoliageSpecies::RiverCattailsReeds
                | FoliageSpecies::BroadleafHostas
                | FoliageSpecies::HighlandAgave
        );
        out.push((build_foliage_mesh(sp), cast_shadow, sp.name()));
    }
    // 10..20: 10 Detailed Tree Species (all cast crisp dappled leaf shadows!)
    for sp in TreeSpecies::ALL {
        out.push((build_tree_mesh(sp), true, sp.name()));
    }
    out
}

pub struct FloraScatterData {
    /// One Vec<FloraInstance> per layer (0..10 = FoliageSpecies, 10..20 = TreeSpecies)
    pub layers: Vec<Vec<FloraInstance>>,
}

// ============================================================================
// Deterministic Fast Spatial Hash & 2D Noise
// ============================================================================

#[inline]
fn hash2(x: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (z as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_147_483_647);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x45d9_f3b);
    x = (x ^ (x >> 16)).wrapping_mul(0x45d9_f3b);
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
// High-Detail Botanical Geometry Primitives
// ============================================================================

/// Add a curved, tapered 3D solid blade/stem (for long grass, sea oats, cattail blades, hosta leaves, agave!)
#[allow(clippy::too_many_arguments)]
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
    v_fold: f32,
) {
    let segs = 5usize;
    let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
    let right = Vec3::new(-dir.z, 0.0, dir.x);
    let v_start = verts.len() as u32;

    for s in 0..segs {
        let t = s as f32 / segs as f32;
        let w = base_width * (1.0 - t * 0.80);
        let fwd = arch_dist * (t * t);
        let y = height * t - droop_tip * (t * t * t);
        let center = base + dir * fwd + Vec3::Y * y;

        let n_up = (Vec3::Y * 0.72 + dir * (0.35 + t * 0.45)).normalize();
        let n_l = (n_up - right * 0.35).normalize();
        let n_r = (n_up + right * 0.35).normalize();

        let col = [
            root_col[0] + (tip_col[0] - root_col[0]) * t,
            root_col[1] + (tip_col[1] - root_col[1]) * t,
            root_col[2] + (tip_col[2] - root_col[2]) * t,
        ];
        let ao = 0.46 + 0.54 * t.sqrt();
        let flex = (t * t) * flex_scale;
        let lift = Vec3::Y * (v_fold * w);

        verts.push(FloraVertex {
            pos: (center - right * (w * 0.5) + lift).to_array(),
            flex,
            normal: n_l.to_array(),
            ao,
            color: col,
            mat_type,
            uv_layer: [0.0, 1.0 - t, -1.0],
        });
        verts.push(FloraVertex {
            pos: center.to_array(),
            flex,
            normal: n_up.to_array(),
            ao: ao * 0.94,
            color: [col[0] * 0.94, col[1] * 0.96, col[2] * 0.92],
            mat_type,
            uv_layer: [0.5, 1.0 - t, -1.0],
        });
        verts.push(FloraVertex {
            pos: (center + right * (w * 0.5) + lift).to_array(),
            flex,
            normal: n_r.to_array(),
            ao,
            color: col,
            mat_type,
            uv_layer: [1.0, 1.0 - t, -1.0],
        });
    }

    let tip_pos = base + dir * arch_dist + Vec3::Y * (height - droop_tip);
    let tip_n = (Vec3::Y * 0.62 + dir * 0.78).normalize();
    verts.push(FloraVertex {
        pos: tip_pos.to_array(),
        flex: flex_scale,
        normal: tip_n.to_array(),
        ao: 1.0,
        color: tip_col,
        mat_type,
        uv_layer: [0.5, 0.0, -1.0],
    });

    for s in 0..(segs - 1) {
        let b = v_start + (s * 3) as u32;
        indices.extend_from_slice(&[
            b, b + 1, b + 3, b + 1, b + 4, b + 3,
            b + 1, b + 2, b + 4, b + 2, b + 5, b + 4,
        ]);
    }
    let lp = v_start + ((segs - 1) * 3) as u32;
    let tip = lp + 3;
    indices.extend_from_slice(&[lp, lp + 1, tip, lp + 1, lp + 2, tip]);
}

/// Add a tapered curved wooden trunk/limb with UVs mapped onto seamless Bark Layer 9 (or Birch Bark mat_type 3.0!)
#[allow(clippy::too_many_arguments)]
fn push_bark_tube(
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
    root_flare: f32,
    mat_type: f32,
    uv_v_scale: f32,
) {
    let axis = (p1 - p0).normalize_or_zero();
    let up_ref = if axis.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
    let u_vec = axis.cross(up_ref).normalize();
    let v_vec = axis.cross(u_vec).normalize();
    let v_start = verts.len() as u32;
    let ring_stride = sides + 1;

    for r in 0..=rings {
        let t = r as f32 / rings as f32;
        let inv = 1.0 - t;
        let mid = (p0 + p1) * 0.5 + bend;
        let c = p0 * (inv * inv) + mid * (2.0 * inv * t) + p1 * (t * t);
        let flare = if r == 0 {
            root_flare
        } else if r == 1 {
            1.0 + (root_flare - 1.0) * 0.35
        } else {
            1.0
        };
        let rad = (r0 + (r1 - r0) * t) * flare;
        let col = [
            col_bottom[0] + (col_top[0] - col_bottom[0]) * t,
            col_bottom[1] + (col_top[1] - col_bottom[1]) * t,
            col_bottom[2] + (col_top[2] - col_bottom[2]) * t,
        ];
        let ao = 0.50 + 0.38 * t;
        let flex = flex_lo + (flex_hi - flex_lo) * (t * t);

        for s in 0..=sides {
            let u_frac = s as f32 / sides as f32;
            let ang = u_frac * TAU;
            // Fluted root buttresses near base of trunks
            let buttress = if root_flare > 1.15 {
                1.0 + 0.16 * (1.0 - t).powi(2) * (ang * 5.0).sin()
            } else {
                1.0 + 0.05 * (ang * 3.0 + t * 4.0).sin()
            };
            let radial = (u_vec * ang.cos() + v_vec * ang.sin()).normalize();
            let pos = c + radial * (rad * buttress);
            verts.push(FloraVertex {
                pos: pos.to_array(),
                flex,
                normal: radial.to_array(),
                ao,
                color: col,
                mat_type,
                uv_layer: [u_frac * 2.0, t * uv_v_scale, 9.0],
            });
        }
    }

    for r in 0..rings {
        let row0 = v_start + (r * ring_stride) as u32;
        let row1 = row0 + ring_stride as u32;
        for s in 0..sides {
            let a = row0 + s as u32;
            let b = row0 + s as u32 + 1;
            let c = row1 + s as u32;
            let d = row1 + s as u32 + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
}

/// Add a 3D curved, V-arched alpha-cutout Botanical Leaf/Needle/Blossom/Frond Sprig Card!
/// Built as a 3x3 curved mesh (not a flat quad!) so leaf clusters have rich 3D volume from every camera angle!
#[allow(clippy::too_many_arguments)]
fn push_sprig_card(
    verts: &mut Vec<FloraVertex>,
    indices: &mut Vec<u32>,
    origin: Vec3,
    fwd: Vec3,
    up_hint: Vec3,
    length: f32,
    width: f32,
    droop: f32,
    cup: f32,
    crown_center: Vec3,
    tint: [f32; 3],
    mat_type: f32,
    tex_layer: f32,
    flex_base: f32,
    flex_tip: f32,
) {
    let f = fwd.normalize_or_zero();
    let f = if f.length_squared() < 0.5 { Vec3::X } else { f };
    let r = f.cross(up_hint).normalize_or_zero();
    let r = if r.length_squared() < 0.5 { Vec3::Z } else { r };
    let u = r.cross(f).normalize();

    let v_start = verts.len() as u32;
    let segs_l = 3usize;
    let segs_w = 2usize;

    for il in 0..=segs_l {
        let tl = il as f32 / segs_l as f32; // 0 = twig base, 1 = sprig tip
        let flex = flex_base + (flex_tip - flex_base) * (tl * tl);
        for iw in 0..=segs_w {
            let tw = iw as f32 / segs_w as f32; // 0..1 across width
            let sx = (tw - 0.5) * width;
            // Gentle 3D camber arch along length + V-cup across width
            let arch_y = (tl * (1.0 - tl) * 0.45 * length) - droop * (tl * tl) + cup * (sx.abs() * 0.45);
            let pos = origin + f * (tl * length) + r * sx + u * arch_y;

            // Outward spherical canopy normal blends card normal + crown outward direction for gorgeous backlit shading!
            let crown_n = (pos - crown_center).normalize_or_zero();
            let card_n = (u * 0.72 + f * 0.25 + r * ((tw - 0.5) * 0.45)).normalize();
            let normal = (card_n * 0.42 + crown_n * 0.58 + Vec3::Y * 0.14).normalize();

            let out_f = (crown_n.dot(Vec3::Y) * 0.35 + 0.65).clamp(0.35, 1.0);
            let ao = (0.48 + 0.34 * tl + 0.22 * out_f).clamp(0.40, 1.0);

            verts.push(FloraVertex {
                pos: pos.to_array(),
                flex,
                normal: normal.to_array(),
                ao,
                color: tint,
                mat_type,
                uv_layer: [tw, 1.0 - tl, tex_layer],
            });
        }
    }

    let w_stride = (segs_w + 1) as u32;
    for il in 0..segs_l {
        let r0 = v_start + (il as u32) * w_stride;
        let r1 = r0 + w_stride;
        for iw in 0..segs_w {
            let a = r0 + iw as u32;
            let b = a + 1;
            let c = r1 + iw as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
}

/// Add a dense 3D starburst rosette of 6 intersecting curved leaf/blossom sprigs at a branch tip!
#[allow(clippy::too_many_arguments)]
fn push_sprig_cluster(
    verts: &mut Vec<FloraVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    crown_center: Vec3,
    count: usize,
    radius: f32,
    droop: f32,
    tint: [f32; 3],
    mat_type: f32,
    tex_layer: f32,
    flex: f32,
    seed: u32,
) {
    for i in 0..count {
        let r0 = hash_u32(seed + i as u32 * 41 + 7);
        let r1 = hash_u32(seed + i as u32 * 73 + 19);
        let r2 = hash_u32(seed + i as u32 * 107 + 31);
        let yaw = (i as f32 / count as f32) * TAU + (r0 - 0.5) * 0.7;
        let pitch = -0.25 + r1 * 0.95;
        let fwd = Vec3::new(yaw.cos() * pitch.cos(), pitch.sin(), yaw.sin() * pitch.cos()).normalize();
        let roll = (r2 - 0.5) * 1.1;
        let up_hint = Vec3::new(roll.sin() * 0.6, roll.cos().abs().max(0.4), roll.sin() * 0.4).normalize();
        let len = radius * (0.85 + r1 * 0.35);
        let wid = len * (0.82 + r2 * 0.28);
        let origin = center - fwd * (len * 0.22);
        let shade = 0.86 + 0.26 * r0;
        let c = [tint[0] * shade, tint[1] * shade, tint[2] * shade];

        push_sprig_card(
            verts,
            indices,
            origin,
            fwd,
            up_hint,
            len,
            wid,
            droop * len,
            0.18,
            crown_center,
            c,
            mat_type,
            tex_layer,
            flex * 0.55,
            flex,
        );
    }
}

/// Add a small solid 3D ellipsoid (for coconuts, mushroom caps, cattail heads, flower centers!)
#[allow(clippy::too_many_arguments)]
fn push_ellipsoid(
    verts: &mut Vec<FloraVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    radii: Vec3,
    col_bot: [f32; 3],
    col_top: [f32; 3],
    mat_type: f32,
    flex: f32,
    lat_steps: usize,
    lon_steps: usize,
) {
    let v_start = verts.len() as u32;
    for lat in 0..=lat_steps {
        let v = lat as f32 / lat_steps as f32;
        let phi = v * PI;
        let sp = phi.sin();
        let cp = phi.cos();
        let t_h = 1.0 - v;
        let col = [
            col_bot[0] + (col_top[0] - col_bot[0]) * t_h,
            col_bot[1] + (col_top[1] - col_bot[1]) * t_h,
            col_bot[2] + (col_top[2] - col_bot[2]) * t_h,
        ];
        for lon in 0..lon_steps {
            let theta = (lon as f32 / lon_steps as f32) * TAU;
            let dir = Vec3::new(sp * theta.cos(), cp, sp * theta.sin());
            let pos = center + Vec3::new(dir.x * radii.x, dir.y * radii.y, dir.z * radii.z);
            verts.push(FloraVertex {
                pos: pos.to_array(),
                flex,
                normal: dir.to_array(),
                ao: 0.62 + 0.38 * t_h,
                color: col,
                mat_type,
                uv_layer: [0.5, 0.5, -1.0],
            });
        }
    }
    for lat in 0..lat_steps {
        let r0 = v_start + (lat * lon_steps) as u32;
        let r1 = r0 + lon_steps as u32;
        for lon in 0..lon_steps {
            let nl = (lon + 1) % lon_steps;
            let a = r0 + lon as u32;
            let b = r0 + nl as u32;
            let c = r1 + lon as u32;
            let d = r1 + nl as u32;
            indices.extend_from_slice(&[a, c, d, a, d, b]);
        }
    }
}

// ============================================================================
// 10 HIGH-DETAIL PROCEDURAL TREE SPECIES BUILDERS!
// ============================================================================

pub fn build_tree_mesh(species: TreeSpecies) -> FloraMeshData {
    let mut v = Vec::with_capacity(2800);
    let mut idx = Vec::with_capacity(5400);

    match species {
        // 1. ANCIENT ENGLISH OAK: Gnarled buttressed trunk, spreading limbs + dense lobed-leaf sprig clouds!
        TreeSpecies::EnglishOak => {
            let bark_b = [0.24, 0.17, 0.12];
            let bark_t = [0.34, 0.25, 0.18];
            let fork = Vec3::new(0.25, 3.8, 0.15);
            push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.5, 0.0), fork, Vec3::new(-0.35, 0.0, 0.22), 0.78, 0.44, 6, 9, bark_b, bark_t, 0.0, 0.06, 1.48, 1.0, 2.5);

            // 6 heavy spreading primary oak limbs + 18 secondary sub-branches!
            let crown_c = Vec3::new(0.2, 6.6, 0.1);
            let limbs = [
                (Vec3::new(2.9, 6.1, 1.3), Vec3::new(0.6, 0.5, 0.2)),
                (Vec3::new(-2.8, 6.3, 1.6), Vec3::new(-0.5, 0.6, 0.3)),
                (Vec3::new(-1.8, 5.9, -2.7), Vec3::new(-0.4, 0.5, -0.5)),
                (Vec3::new(2.4, 6.2, -2.2), Vec3::new(0.5, 0.5, -0.4)),
                (Vec3::new(0.3, 7.9, 1.5), Vec3::new(0.2, 0.3, 0.4)),
                (Vec3::new(-0.4, 8.2, -1.2), Vec3::new(-0.2, 0.3, -0.3)),
            ];
            for (li, &(end_p, bend)) in limbs.iter().enumerate() {
                let start_p = fork + Vec3::new(0.0, -0.35 + (li as f32 % 3.0) * 0.18, 0.0);
                push_bark_tube(&mut v, &mut idx, start_p, end_p, bend, 0.32, 0.13, 4, 7, bark_b, bark_t, 0.05, 0.14, 1.0, 1.0, 2.0);
                // 3 secondary boughs per limb -> crisp oak leaf sprig clouds!
                for sb in 0..3u32 {
                    let ang = li as f32 * 1.15 + sb as f32 * 2.1;
                    let sub_dir = Vec3::new(ang.cos() * 1.45, 0.85 + sb as f32 * 0.35, ang.sin() * 1.45);
                    let sub_end = end_p + sub_dir;
                    push_bark_tube(&mut v, &mut idx, end_p * 0.85 + start_p * 0.15, sub_end, Vec3::Y * 0.25, 0.14, 0.05, 3, 5, bark_b, bark_t, 0.12, 0.22, 1.0, 1.0, 1.5);
                    push_sprig_cluster(&mut v, &mut idx, sub_end, crown_c, 7, 2.35, 0.24, [1.0, 1.0, 1.0], 0.0, 0.0, 0.28, (li * 100 + sb as usize * 31) as u32);
                }
                push_sprig_cluster(&mut v, &mut idx, end_p + Vec3::Y * 0.4, crown_c, 6, 2.45, 0.20, [1.05, 1.04, 0.96], 0.0, 0.0, 0.25, (li * 197 + 13) as u32);
            }
            push_sprig_cluster(&mut v, &mut idx, Vec3::new(0.2, 9.2, 0.1), crown_c, 8, 2.55, 0.18, [1.12, 1.10, 0.96], 0.0, 0.0, 0.32, 999);
        }

        // 2. ALPINE BLUE SPRUCE / CONIFER: Tall resinous conifer with 12 whorls of real needle-spray boughs!
        TreeSpecies::AlpineSpruce => {
            let bark_b = [0.22, 0.14, 0.09];
            let bark_t = [0.32, 0.20, 0.13];
            let total_h = 12.2f32;
            push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.08, total_h - 0.5, -0.06), Vec3::new(0.14, 0.0, 0.08), 0.46, 0.06, 7, 8, bark_b, bark_t, 0.0, 0.18, 1.38, 1.0, 4.0);

            let crown_c = Vec3::new(0.0, total_h * 0.45, 0.0);
            let whorls = 12usize;
            for w in 0..whorls {
                let wf = w as f32 / (whorls - 1) as f32;
                let y = 1.85 + wf * (total_h - 2.35);
                let tier_len = (1.0 - wf * 0.85) * 3.45 + 0.42;
                let b_count = if w < 4 { 7 } else if w < 8 { 6 } else { 5 };
                let rot_off = w as f32 * 0.78;

                for b in 0..b_count {
                    let r0 = hash_u32((w * 53 + b * 19 + 11) as u32);
                    let r1 = hash_u32((w * 89 + b * 31 + 29) as u32);
                    let ang = rot_off + (b as f32 / b_count as f32) * TAU + (r0 - 0.5) * 0.32;
                    let dir = Vec3::new(ang.cos(), -0.22 + wf * 0.38, ang.sin()).normalize();
                    let len = tier_len * (0.86 + r1 * 0.28);
                    let p0 = Vec3::new(0.0, y, 0.0);
                    let p1 = p0 + dir * (len * 0.65);

                    if w < 7 {
                        push_bark_tube(&mut v, &mut idx, p0, p1, Vec3::new(0.0, -0.22 * (1.0 - wf), 0.0), 0.10 * (1.0 - wf * 0.6), 0.03, 2, 4, bark_b, bark_t, 0.04, 0.14, 1.0, 1.0, 1.0);
                    }
                    // Layered crossing needle-spray cards along each spruce bough!
                    let tint = [0.82 + wf * 0.16, 0.98 + wf * 0.10, 0.96 + r0 * 0.12];
                    push_sprig_card(&mut v, &mut idx, p0 + dir * 0.15, dir, Vec3::Y, len, len * 0.74, 0.28 * len * (1.0 - wf * 0.6), 0.22, crown_c, tint, 0.0, 1.0, 0.05 + wf * 0.08, 0.18 + wf * 0.20);
                    // Tilted lateral sub-spray for rich 3D needle volume from side angles!
                    let right = dir.cross(Vec3::Y).normalize_or_zero();
                    let up_tilt = (Vec3::Y + right * 0.65).normalize();
                    push_sprig_card(&mut v, &mut idx, p0 + dir * (len * 0.22), (dir + Vec3::Y * 0.18).normalize(), up_tilt, len * 0.82, len * 0.62, 0.22 * len, 0.16, crown_c, tint, 0.0, 1.0, 0.08 + wf * 0.08, 0.22 + wf * 0.20);
                }
            }
            // Crisp vertical needle spire at apex!
            for s in 0..3u32 {
                let a = (s as f32 / 3.0) * TAU;
                push_sprig_card(&mut v, &mut idx, Vec3::new(0.08, total_h - 1.4, -0.06), Vec3::Y, Vec3::new(a.cos(), 0.0, a.sin()), 2.1, 1.15, 0.0, 0.12, crown_c, [0.95, 1.08, 1.05], 0.0, 1.0, 0.22, 0.38);
            }
        }

        // 3. SILVER BIRCH: Graceful twin chalk-white black-lenticel trunks + airy fluttering diamond-leaf sprigs!
        TreeSpecies::SilverBirch => {
            let crown_c = Vec3::new(0.2, 7.6, 0.0);
            let stems = [
                (Vec3::new(-0.18, -0.4, -0.10), Vec3::new(-0.75, 10.6, -0.45), Vec3::new(-0.55, 0.0, 0.35), 0.28f32),
                (Vec3::new(0.22, -0.4, 0.14), Vec3::new(1.05, 9.4, 0.55), Vec3::new(0.45, 0.0, -0.25), 0.22f32),
            ];
            for (si, &(p0, p1, bend, r0)) in stems.iter().enumerate() {
                push_bark_tube(&mut v, &mut idx, p0, p1, bend, r0, 0.045, 8, 8, [0.95, 0.94, 0.90], [0.98, 0.98, 0.95], 0.0, 0.24, 1.25, 3.0, 4.5);
                for b in 0..9u32 {
                    let tf = 0.36 + (b as f32 / 8.0) * 0.60;
                    let inv = 1.0 - tf;
                    let mid = (p0 + p1) * 0.5 + bend;
                    let bp = p0 * (inv * inv) + mid * (2.0 * inv * tf) + p1 * (tf * tf);
                    let ang = (b as f32 * 2.15) + si as f32 * 1.4;
                    let len = (1.0 - tf * 0.55) * 2.35 + 0.65;
                    let tip = bp + Vec3::new(ang.cos() * len, len * 0.58, ang.sin() * len);
                    push_bark_tube(&mut v, &mut idx, bp, tip, Vec3::Y * 0.35, 0.055 * (1.0 - tf * 0.4), 0.018, 3, 5, [0.35, 0.28, 0.22], [0.28, 0.22, 0.18], 0.10, 0.28, 1.0, 1.0, 1.5);
                    push_sprig_cluster(&mut v, &mut idx, tip, crown_c, 6, 1.85, 0.32, [1.05, 1.08, 0.92], 0.0, 2.0, 0.36, (si * 200 + b as usize * 37) as u32);
                }
                push_sprig_cluster(&mut v, &mut idx, p1, crown_c, 6, 1.95, 0.24, [1.10, 1.12, 0.94], 0.0, 2.0, 0.40, (si * 311 + 7) as u32);
            }
        }

        // 4. WEEPING WILLOW: Stout furrowed leaning trunk + umbrella limbs + 100+ cascading drooping leaf curtains!
        TreeSpecies::WeepingWillow => {
            let bark_b = [0.24, 0.19, 0.14];
            let bark_t = [0.34, 0.28, 0.21];
            let fork = Vec3::new(0.55, 3.9, 0.20);
            push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.5, 0.0), fork, Vec3::new(0.45, 0.0, -0.20), 0.72, 0.42, 6, 9, bark_b, bark_t, 0.0, 0.06, 1.42, 1.0, 2.5);

            let crown_c = Vec3::new(0.5, 5.8, 0.2);
            let limbs = 7usize;
            for l in 0..limbs {
                let ang = (l as f32 / limbs as f32) * TAU + 0.3;
                let reach = 3.2 + hash_u32(l as u32 * 47) * 1.1;
                let end_p = fork + Vec3::new(ang.cos() * reach, 2.2 + hash_u32(l as u32 * 83) * 0.9, ang.sin() * reach);
                push_bark_tube(&mut v, &mut idx, fork, end_p, Vec3::new(ang.cos() * 0.4, 1.1, ang.sin() * 0.4), 0.28, 0.09, 4, 6, bark_b, bark_t, 0.06, 0.16, 1.0, 1.0, 2.0);

                // Lush canopy top sprigs
                push_sprig_cluster(&mut v, &mut idx, end_p + Vec3::Y * 0.4, crown_c, 5, 2.1, 0.38, [0.94, 1.04, 0.92], 0.0, 2.0, 0.28, (l * 131 + 5) as u32);

                // Hang 12 long cascading willow curtain streamers off each arching limb!
                for c_idx in 0..12u32 {
                    let r0 = hash_u32((l * 71 + c_idx as usize * 19 + 3) as u32);
                    let r1 = hash_u32((l * 109 + c_idx as usize * 29 + 11) as u32);
                    let t_limb = 0.42 + (c_idx as f32 / 11.0) * 0.58;
                    let side_a = ang + (r0 - 0.5) * 1.2;
                    let hang_origin = fork.lerp(end_p, t_limb) + Vec3::new(side_a.cos() * (0.4 + r1 * 1.2), 0.55 + r0 * 0.5, side_a.sin() * (0.4 + r1 * 1.2));
                    let curtain_len = (hang_origin.y - 0.55).clamp(2.2, 5.2) * (0.72 + r1 * 0.32);
                    let out_dir = Vec3::new(side_a.cos(), 0.0, side_a.sin()).normalize();
                    // Hanging straight down (`fwd = -Y`) with wide feathery willow curtains!
                    push_sprig_card(&mut v, &mut idx, hang_origin, Vec3::new(out_dir.x * 0.14, -1.0, out_dir.z * 0.14).normalize(), out_dir, curtain_len, 1.35 + r0 * 0.55, 0.0, 0.12, crown_c, [0.95 + r0 * 0.12, 1.05, 0.90], 0.0, 3.0, 0.08, 0.55);
                }
            }
            push_sprig_cluster(&mut v, &mut idx, Vec3::new(0.55, 7.6, 0.20), crown_c, 7, 2.4, 0.35, [1.02, 1.08, 0.94], 0.0, 2.0, 0.30, 888);
        }

        // 5. JAPANESE CHERRY BLOSSOM (SAKURA): Sculptural leaning dark trunk + clouds of blush-pink 5-petal blossoms!
        TreeSpecies::CherryBlossom => {
            let bark_b = [0.22, 0.15, 0.15];
            let bark_t = [0.30, 0.20, 0.20];
            let fork = Vec3::new(0.75, 3.1, 0.18);
            push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.45, 0.0), fork, Vec3::new(0.55, 0.0, -0.25), 0.52, 0.30, 6, 8, bark_b, bark_t, 0.0, 0.08, 1.38, 1.0, 2.5);

            let crown_c = Vec3::new(0.7, 5.6, 0.15);
            let limbs = [
                (Vec3::new(3.1, 4.9, 1.2), Vec3::new(0.5, 0.6, 0.2)),
                (Vec3::new(-1.8, 5.4, 1.7), Vec3::new(-0.4, 0.6, 0.4)),
                (Vec3::new(-1.5, 4.8, -1.9), Vec3::new(-0.3, 0.5, -0.4)),
                (Vec3::new(2.4, 5.2, -1.8), Vec3::new(0.4, 0.6, -0.3)),
                (Vec3::new(0.8, 6.9, 0.4), Vec3::new(0.3, 0.4, 0.2)),
            ];
            for (li, &(end_p, bend)) in limbs.iter().enumerate() {
                push_bark_tube(&mut v, &mut idx, fork, end_p, bend, 0.22, 0.08, 4, 6, bark_b, bark_t, 0.06, 0.16, 1.0, 1.0, 1.8);
                for sb in 0..3u32 {
                    let a = li as f32 * 1.3 + sb as f32 * 2.05;
                    let sub_p = end_p + Vec3::new(a.cos() * 1.25, 0.55 + sb as f32 * 0.25, a.sin() * 1.25);
                    push_bark_tube(&mut v, &mut idx, end_p, sub_p, Vec3::Y * 0.2, 0.09, 0.035, 2, 5, bark_b, bark_t, 0.14, 0.22, 1.0, 1.0, 1.2);
                    // mat_type = 2.0 preserves pure delicate blush-pink sakura petal tones!
                    push_sprig_cluster(&mut v, &mut idx, sub_p, crown_c, 7, 2.25, 0.22, [1.0, 1.0, 1.0], 2.0, 4.0, 0.30, (li * 137 + sb as usize * 29) as u32);
                }
                push_sprig_cluster(&mut v, &mut idx, end_p + Vec3::Y * 0.3, crown_c, 6, 2.30, 0.18, [1.04, 1.02, 1.04], 2.0, 4.0, 0.28, (li * 211 + 9) as u32);
            }
            push_sprig_cluster(&mut v, &mut idx, Vec3::new(0.75, 7.6, 0.20), crown_c, 8, 2.40, 0.16, [1.05, 1.04, 1.05], 2.0, 4.0, 0.32, 777);
        }

        // 6. GIANT COAST REDWOOD: Colossal fluted cinnamon-red trunk + high-altitude flat evergreen bough fans!
        TreeSpecies::CoastRedwood => {
            let bark_b = [0.42, 0.19, 0.12];
            let bark_t = [0.54, 0.25, 0.15];
            let total_h = 17.5f32;
            push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.6, 0.0), Vec3::new(0.10, total_h - 0.6, 0.05), Vec3::new(0.18, 0.0, -0.10), 0.96, 0.12, 9, 10, bark_b, bark_t, 0.0, 0.12, 1.55, 1.0, 6.5);

            let crown_c = Vec3::new(0.0, total_h * 0.72, 0.0);
            // High soaring crown starting at 42% up the monumental trunk!
            let whorls = 11usize;
            for w in 0..whorls {
                let wf = w as f32 / (whorls - 1) as f32;
                let y = total_h * 0.42 + wf * (total_h * 0.56);
                let tier_len = (1.0 - wf * 0.78) * 3.8 + 0.55;
                let b_count = if w < 5 { 7 } else { 5 };
                for b in 0..b_count {
                    let r0 = hash_u32((w * 61 + b * 23 + 7) as u32);
                    let ang = w as f32 * 0.85 + (b as f32 / b_count as f32) * TAU + (r0 - 0.5) * 0.35;
                    let dir = Vec3::new(ang.cos(), -0.12 + wf * 0.22, ang.sin()).normalize();
                    let len = tier_len * (0.82 + r0 * 0.32);
                    let p0 = Vec3::new(0.0, y, 0.0);
                    let p1 = p0 + dir * (len * 0.72);
                    push_bark_tube(&mut v, &mut idx, p0, p1, Vec3::Y * -0.18, 0.14 * (1.0 - wf * 0.6), 0.04, 2, 5, bark_b, bark_t, 0.04, 0.12, 1.0, 1.0, 1.2);
                    let tint = [0.76 + wf * 0.12, 0.92 + wf * 0.08, 0.76];
                    push_sprig_card(&mut v, &mut idx, p0 + dir * 0.4, dir, Vec3::Y, len, len * 0.82, 0.18 * len, 0.14, crown_c, tint, 0.0, 1.0, 0.06, 0.18 + wf * 0.12);
                    push_sprig_card(&mut v, &mut idx, p0 + dir * (len * 0.35), (dir + Vec3::Y * 0.14).normalize(), (Vec3::Y + dir.cross(Vec3::Y) * 0.5).normalize(), len * 0.78, len * 0.65, 0.14 * len, 0.12, crown_c, tint, 0.0, 1.0, 0.08, 0.20 + wf * 0.12);
                }
            }
            push_sprig_cluster(&mut v, &mut idx, Vec3::new(0.10, total_h - 0.2, 0.05), crown_c, 6, 1.85, 0.15, [0.88, 1.0, 0.82], 0.0, 1.0, 0.24, 606);
        }

        // 7. COASTAL COCONUT PALM: Gracefully curved ringed trunk + 16 arching pinnate palm fronds + coconuts!
        TreeSpecies::CoconutPalm => {
            let crown_p = Vec3::new(1.85, 9.6, 0.55);
            push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.5, 0.0), crown_p, Vec3::new(1.55, 0.35, 0.40), 0.38, 0.18, 12, 8, [0.36, 0.28, 0.20], [0.46, 0.38, 0.28], 0.0, 0.24, 1.32, 1.0, 6.0);

            // Cluster of 5 glossy brown coconuts nestled right under the frond crown!
            for c_i in 0..5u32 {
                let a = (c_i as f32 / 5.0) * TAU + 0.4;
                let cp = crown_p + Vec3::new(a.cos() * 0.32, -0.32 - (c_i % 2) as f32 * 0.12, a.sin() * 0.32);
                push_ellipsoid(&mut v, &mut idx, cp, Vec3::new(0.19, 0.23, 0.19), [0.24, 0.14, 0.07], [0.40, 0.25, 0.13], 2.0, 0.22, 4, 6);
            }

            // 16 gracefully arching pinnate serrated palm fronds (lower drooping + upper sunlit arching!)
            for f_i in 0..16u32 {
                let upper = f_i >= 9;
                let ring_n = if upper { 7.0 } else { 9.0 };
                let idx_r = if upper { (f_i - 9) as f32 } else { f_i as f32 };
                let r0 = hash_u32(f_i * 53 + 11);
                let ang = (idx_r / ring_n) * TAU + if upper { 0.35 } else { 0.0 } + (r0 - 0.5) * 0.22;
                let pitch = if upper { 0.48 + r0 * 0.24 } else { 0.05 + r0 * 0.22 };
                let fwd = Vec3::new(ang.cos() * pitch.cos(), pitch.sin(), ang.sin() * pitch.cos()).normalize();
                let len = if upper { 3.6 + r0 * 0.6 } else { 4.3 + r0 * 0.7 };
                let droop = if upper { 1.45 } else { 2.35 };
                let tint = if upper { [1.05, 1.08, 0.92] } else { [0.88, 0.96, 0.84] };
                push_sprig_card(&mut v, &mut idx, crown_p, fwd, Vec3::Y, len, 1.85, droop, -0.32, crown_p, tint, 0.0, 6.0, 0.22, 0.52);
            }
        }

        // 8. AUTUMN JAPANESE MAPLE: Sinuous sculptural multi-stemmed trunk + layered scarlet/amber 7-lobed maple sprigs!
        TreeSpecies::JapaneseMaple => {
            let bark_b = [0.26, 0.17, 0.14];
            let bark_t = [0.36, 0.24, 0.19];
            let crown_c = Vec3::new(0.1, 4.6, 0.0);
            let stems = [
                (Vec3::new(0.0, -0.4, 0.0), Vec3::new(1.75, 4.2, 0.85), Vec3::new(0.65, 0.5, 0.2)),
                (Vec3::new(-0.1, -0.4, 0.05), Vec3::new(-1.85, 4.6, 0.65), Vec3::new(-0.70, 0.4, 0.3)),
                (Vec3::new(0.05, -0.4, -0.1), Vec3::new(-0.35, 5.2, -1.65), Vec3::new(0.1, 0.5, -0.6)),
            ];
            for (si, &(p0, p1, bend)) in stems.iter().enumerate() {
                push_bark_tube(&mut v, &mut idx, p0, p1, bend, 0.30, 0.09, 6, 7, bark_b, bark_t, 0.0, 0.14, 1.32, 1.0, 2.2);
                for b in 0..4u32 {
                    let a = si as f32 * 2.1 + b as f32 * 1.55;
                    let sub_p = p1 + Vec3::new(a.cos() * 1.45, 0.45 + b as f32 * 0.28, a.sin() * 1.45);
                    push_bark_tube(&mut v, &mut idx, p0.lerp(p1, 0.72), sub_p, Vec3::Y * 0.25, 0.10, 0.035, 3, 5, bark_b, bark_t, 0.10, 0.22, 1.0, 1.0, 1.2);
                    // Preserve fiery crimson/vermilion/amber Japanese maple leaf colors (mat_type = 2.0, layer = 5.0)!
                    push_sprig_cluster(&mut v, &mut idx, sub_p, crown_c, 7, 1.95, 0.22, [1.05, 1.0, 0.98], 2.0, 5.0, 0.30, (si * 173 + b as usize * 31) as u32);
                }
                push_sprig_cluster(&mut v, &mut idx, p1 + Vec3::Y * 0.3, crown_c, 6, 2.05, 0.18, [1.08, 1.02, 0.98], 2.0, 5.0, 0.28, (si * 241 + 11) as u32);
            }
        }

        // 9. MEDITERRANEAN CYPRESS: Tall slender flame-shaped column of tightly packed aromatic dark needle sprays!
        TreeSpecies::MediterraneanCypress => {
            let total_h = 13.0f32;
            push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.45, 0.0), Vec3::new(0.0, total_h - 0.8, 0.0), Vec3::ZERO, 0.26, 0.05, 6, 7, [0.24, 0.18, 0.13], [0.32, 0.24, 0.18], 0.0, 0.16, 1.22, 1.0, 4.0);

            let crown_c = Vec3::new(0.0, total_h * 0.5, 0.0);
            let tiers = 16usize;
            for t in 0..tiers {
                let tf = t as f32 / (tiers - 1) as f32;
                let y = 1.15 + tf * (total_h - 1.55);
                // Iconic slender candle/flame silhouette!
                let env = ((tf + 0.08).powf(0.45) * (1.0 - tf * 0.92).powf(0.75) * 2.15).clamp(0.18, 1.0);
                let rad = 1.45 * env;
                let count = if tf < 0.75 { 6 } else { 4 };
                for b in 0..count {
                    let r0 = hash_u32((t * 47 + b * 17 + 5) as u32);
                    let ang = t as f32 * 0.72 + (b as f32 / count as f32) * TAU + (r0 - 0.5) * 0.3;
                    // Tightly upturned aromatic cypress sprays!
                    let fwd = Vec3::new(ang.cos() * 0.45, 0.89, ang.sin() * 0.45).normalize();
                    let orig = Vec3::new(ang.cos() * rad * 0.28, y, ang.sin() * rad * 0.28);
                    let len = rad * 1.45 + 0.55;
                    let tint = [0.68 + tf * 0.14, 0.86 + tf * 0.12, 0.72 + r0 * 0.08];
                    push_sprig_card(&mut v, &mut idx, orig, fwd, Vec3::new(ang.cos(), 0.2, ang.sin()).normalize(), len, rad * 1.15 + 0.35, 0.06, 0.20, crown_c, tint, 0.0, 1.0, 0.05 + tf * 0.12, 0.14 + tf * 0.22);
                }
            }
        }

        // 10. HIGHLAND TWISTED PINE (KRUMMHOLZ / BONSAI): Dramatic wind-sculpted gnarled cliff pine with flat needle pads!
        TreeSpecies::HighlandTwistedPine => {
            let bark_b = [0.30, 0.22, 0.18];
            let bark_t = [0.42, 0.31, 0.24];
            let mid_p = Vec3::new(1.55, 2.6, 0.45);
            let top_p = Vec3::new(0.45, 5.2, -0.35);
            push_bark_tube(&mut v, &mut idx, Vec3::new(-0.35, -0.45, 0.0), mid_p, Vec3::new(1.25, -0.4, 0.65), 0.50, 0.30, 6, 8, bark_b, bark_t, 0.0, 0.06, 1.52, 1.0, 2.2);
            push_bark_tube(&mut v, &mut idx, mid_p, top_p, Vec3::new(0.65, 0.3, -0.85), 0.30, 0.12, 6, 7, bark_b, bark_t, 0.06, 0.14, 1.0, 1.0, 2.0);

            let crown_c = Vec3::new(1.2, 4.2, 0.0);
            // Sculpted asymmetric bonsai-style horizontal cloud pads of dense highland pine needles!
            let pads = [
                (mid_p, Vec3::new(3.6, 2.4, 1.3), 1.95f32),
                (mid_p + Vec3::new(-0.2, 0.8, -0.2), Vec3::new(-1.8, 3.6, -1.6), 1.75),
                (top_p, Vec3::new(2.5, 4.9, -1.2), 1.85),
                (top_p, Vec3::new(-0.8, 5.8, 1.3), 1.65),
                (top_p, Vec3::new(0.6, 6.4, -0.3), 2.15),
            ];
            for (pi, &(bp, ep, pad_r)) in pads.iter().enumerate() {
                push_bark_tube(&mut v, &mut idx, bp, ep, Vec3::new(0.0, -0.35, 0.0), 0.16, 0.05, 4, 6, bark_b, bark_t, 0.06, 0.14, 1.0, 1.0, 1.5);
                // Flat layered horizontal pine needle cloud-pad!
                for k in 0..8u32 {
                    let r0 = hash_u32((pi * 67 + k as usize * 23 + 7) as u32);
                    let ang = (k as f32 / 8.0) * TAU + r0 * 0.45;
                    let fwd = Vec3::new(ang.cos(), 0.10 + r0 * 0.18, ang.sin()).normalize();
                    push_sprig_card(&mut v, &mut idx, ep - fwd * 0.25, fwd, Vec3::Y, pad_r * (0.85 + r0 * 0.28), pad_r * 0.80, 0.16 * pad_r, 0.18, crown_c, [0.84 + r0 * 0.14, 0.98, 0.88], 0.0, 1.0, 0.10, 0.22);
                }
            }
        }
    }

    FloraMeshData { vertices: v, indices: idx }
}

// ============================================================================
// 10 HIGH-DETAIL ASSORTED FOLIAGE & GROUND-COVER BUILDERS!
// ============================================================================

pub fn build_foliage_mesh(species: FoliageSpecies) -> FloraMeshData {
    let mut v = Vec::with_capacity(650);
    let mut idx = Vec::with_capacity(1200);

    match species {
        // 1. TALL MEADOW GRASS & GOLDEN FEATHERY SEED PLUMES
        FoliageSpecies::TallMeadowGrass => {
            for i in 0..22u32 {
                let r0 = hash_u32(i * 31 + 7);
                let r1 = hash_u32(i * 73 + 19);
                let r2 = hash_u32(i * 113 + 41);
                let ang = (i as f32 / 22.0) * TAU + (r0 - 0.5) * 0.38;
                let rad = 0.04 + r1 * 0.36;
                let base = Vec3::new(ang.cos() * rad, -0.05, ang.sin() * rad);
                let h = 0.62 + r2 * 0.85 + (1.0 - rad) * 0.25;
                let w = 0.072 + r1 * 0.042;
                let arch = 0.24 + r0 * 0.38;
                push_curved_blade(
                    &mut v, &mut idx, base, ang + (r1 - 0.5) * 0.45, h, w, arch, 0.10 + r2 * 0.16,
                    [0.18, 0.36, 0.13], [0.64 + r0 * 0.22, 0.84 + r1 * 0.12, 0.28 + r2 * 0.12],
                    0.0, 1.0, 0.18,
                );
            }
            // 4 slender tall golden-wheat seed-plume stalks rising above the grass!
            for s in 0..4u32 {
                let r0 = hash_u32(s * 83 + 5);
                let ang = (s as f32 / 4.0) * TAU + 0.5 + r0 * 0.6;
                let base = Vec3::new(ang.cos() * 0.14, -0.04, ang.sin() * 0.14);
                let h = 1.38 + r0 * 0.38;
                let arch = 0.28 + r0 * 0.18;
                push_curved_blade(&mut v, &mut idx, base, ang, h, 0.035, arch, 0.08, [0.32, 0.46, 0.18], [0.84, 0.78, 0.42], 2.0, 1.15, 0.0);
                let tip = base + Vec3::new(ang.cos() * arch, h - 0.10, ang.sin() * arch);
                push_ellipsoid(&mut v, &mut idx, tip, Vec3::new(0.055, 0.19, 0.055), [0.76, 0.66, 0.34], [0.98, 0.90, 0.58], 2.0, 1.15, 4, 6);
            }
        }

        // 2. WOODLAND LADY FERN: 16 gracefully arching doubly-pinnate serrated alpha-cutout fern fronds!
        FoliageSpecies::WoodlandLadyFern => {
            let crown_c = Vec3::new(0.0, 0.45, 0.0);
            for i in 0..16u32 {
                let inner = i >= 10;
                let n = if inner { 6.0 } else { 10.0 };
                let k = if inner { (i - 10) as f32 } else { i as f32 };
                let r0 = hash_u32(i * 47 + 13);
                let r1 = hash_u32(i * 89 + 29);
                let ang = (k / n) * TAU + if inner { 0.32 } else { 0.0 } + (r0 - 0.5) * 0.26;
                let pitch = if inner { 0.72 + r1 * 0.24 } else { 0.28 + r1 * 0.24 };
                let fwd = Vec3::new(ang.cos() * pitch.cos(), pitch.sin(), ang.sin() * pitch.cos()).normalize();
                let len = if inner { 1.15 + r0 * 0.28 } else { 1.65 + r0 * 0.42 };
                let droop = if inner { 0.38 } else { 0.85 };
                push_sprig_card(&mut v, &mut idx, Vec3::new(ang.cos() * 0.06, -0.02, ang.sin() * 0.06), fwd, Vec3::Y, len, len * 0.52, droop, -0.18, crown_c, [0.92 + r0 * 0.14, 1.04, 0.90], 0.0, 7.0, 0.08, 0.68);
            }
        }

        // 3. WILDFLOWER & LUPINE BOUQUET: Lush meadow leaves + daisies, buttercups, poppies & tall violet lupine spires!
        FoliageSpecies::WildflowerBouquet => {
            for i in 0..12u32 {
                let r0 = hash_u32(i * 53 + 11);
                let ang = (i as f32 / 12.0) * TAU + (r0 - 0.5) * 0.35;
                push_curved_blade(&mut v, &mut idx, Vec3::new(ang.cos() * 0.14, -0.04, ang.sin() * 0.14), ang, 0.55 + r0 * 0.35, 0.09, 0.28 + r0 * 0.16, 0.10, [0.16, 0.34, 0.12], [0.48, 0.74, 0.24], 0.0, 0.85, 0.15);
            }
            // 3 tall purple Lupine flower spires!
            for l in 0..3u32 {
                let r0 = hash_u32(l * 79 + 17);
                let ang = (l as f32 / 3.0) * TAU + 0.3 + r0 * 0.4;
                let base = Vec3::new(ang.cos() * 0.16, -0.04, ang.sin() * 0.16);
                let h = 1.25 + r0 * 0.32;
                let arch = 0.16 + r0 * 0.10;
                push_curved_blade(&mut v, &mut idx, base, ang, h, 0.045, arch, 0.03, [0.18, 0.38, 0.14], [0.36, 0.58, 0.22], 0.0, 0.95, 0.0);
                // Tiered blossom whorls along the spire!
                for w in 0..6u32 {
                    let tf = w as f32 / 5.0;
                    let wy = h * (0.58 + tf * 0.40);
                    let w_rad = (1.0 - tf * 0.65) * 0.11 + 0.035;
                    let c = base + Vec3::new(ang.cos() * arch * (0.55 + tf * 0.45), wy, ang.sin() * arch * (0.55 + tf * 0.45));
                    push_ellipsoid(&mut v, &mut idx, c, Vec3::new(w_rad, 0.085, w_rad), [0.46, 0.26, 0.86], [0.84, 0.68, 1.0], 2.0, 0.95 + tf * 0.15, 4, 6);
                }
            }
            // 5 cupped 6-petal daisies, golden buttercups & coral poppies!
            let petal_pal = [[0.99, 0.98, 0.94], [0.99, 0.80, 0.14], [0.96, 0.34, 0.28], [0.99, 0.98, 0.94], [0.98, 0.72, 0.84]];
            for f in 0..5u32 {
                let r0 = hash_u32(f * 97 + 23);
                let ang = (f as f32 / 5.0) * TAU + 0.7;
                let base = Vec3::new(ang.cos() * 0.24, -0.04, ang.sin() * 0.24);
                let h = 0.78 + r0 * 0.40;
                let arch = 0.22 + r0 * 0.14;
                push_curved_blade(&mut v, &mut idx, base, ang, h, 0.04, arch, 0.04, [0.20, 0.38, 0.14], [0.42, 0.66, 0.22], 0.0, 1.0, 0.0);
                let head = base + Vec3::new(ang.cos() * arch, h - 0.03, ang.sin() * arch);
                push_ellipsoid(&mut v, &mut idx, head + Vec3::Y * 0.02, Vec3::new(0.055, 0.04, 0.055), [0.92, 0.66, 0.08], [1.0, 0.88, 0.22], 2.0, 1.0, 3, 6);
                let p_col = petal_pal[f as usize];
                for p in 0..6u32 {
                    let pa = (p as f32 / 6.0) * TAU + r0 * 2.0;
                    let pd = Vec3::new(pa.cos(), 0.20, pa.sin()).normalize();
                    let pr = Vec3::new(-pa.sin(), 0.0, pa.cos());
                    let b0 = v.len() as u32;
                    let prd = 0.16 + r0 * 0.05;
                    let pn = (Vec3::Y * 0.82 + pd * 0.35).normalize();
                    for &(pt, ao) in &[(head, 0.78), (head + pd * prd * 0.55 - pr * prd * 0.36, 0.92), (head + pd * prd * 0.55 + pr * prd * 0.36, 0.92), (head + pd * prd + Vec3::Y * 0.03, 1.0)] {
                        v.push(FloraVertex { pos: pt.to_array(), flex: 1.05, normal: pn.to_array(), ao, color: p_col, mat_type: 2.0, uv_layer: [0.5, 0.5, -1.0] });
                    }
                    idx.extend_from_slice(&[b0, b0 + 1, b0 + 2, b0 + 1, b0 + 3, b0 + 2]);
                }
            }
        }

        // 4. FOREST BERRY SHRUB: Woody branched shrub bursting with textured leaf & red-berry sprigs (layer 8)!
        FoliageSpecies::ForestBerryBush => {
            let crown_c = Vec3::new(0.0, 0.95, 0.0);
            for b in 0..6u32 {
                let a = (b as f32 / 6.0) * TAU + 0.3;
                let r0 = hash_u32(b * 61 + 9);
                let end_p = Vec3::new(a.cos() * (0.75 + r0 * 0.45), 0.85 + r0 * 0.55, a.sin() * (0.75 + r0 * 0.45));
                push_bark_tube(&mut v, &mut idx, Vec3::new(0.0, -0.1, 0.0), end_p, Vec3::new(a.cos() * 0.25, 0.15, a.sin() * 0.25), 0.08, 0.025, 3, 5, [0.24, 0.17, 0.12], [0.32, 0.22, 0.16], 0.0, 0.18, 1.0, 1.0, 1.2);
                push_sprig_cluster(&mut v, &mut idx, end_p, crown_c, 5, 1.25, 0.22, [1.0, 1.0, 1.0], 2.0, 8.0, 0.30, b * 89 + 17);
            }
            push_sprig_cluster(&mut v, &mut idx, Vec3::new(0.0, 1.25, 0.0), crown_c, 6, 1.35, 0.18, [1.04, 1.04, 1.0], 2.0, 8.0, 0.32, 555);
        }

        // 5. RIVERBANK CATTAILS & TALL REEDS: Slender sword blades + velvety brown cylindrical cattail spikes!
        FoliageSpecies::RiverCattailsReeds => {
            for i in 0..16u32 {
                let r0 = hash_u32(i * 41 + 11);
                let ang = (i as f32 / 16.0) * TAU + (r0 - 0.5) * 0.35;
                let base = Vec3::new(ang.cos() * (0.06 + r0 * 0.26), -0.06, ang.sin() * (0.06 + r0 * 0.26));
                push_curved_blade(&mut v, &mut idx, base, ang, 1.45 + r0 * 0.85, 0.085, 0.26 + r0 * 0.30, 0.14, [0.14, 0.32, 0.13], [0.44, 0.68, 0.24], 0.0, 0.95, 0.22);
            }
            // 5 tall stiff cattail stalks with velvety chocolate-brown cigar spikes + golden pollen needle tips!
            for c in 0..5u32 {
                let r0 = hash_u32(c * 71 + 19);
                let ang = (c as f32 / 5.0) * TAU + 0.4;
                let base = Vec3::new(ang.cos() * (0.08 + r0 * 0.16), -0.05, ang.sin() * (0.08 + r0 * 0.16));
                let h = 1.75 + r0 * 0.55;
                let top = base + Vec3::new(ang.cos() * 0.16, h, ang.sin() * 0.16);
                push_bark_tube(&mut v, &mut idx, base, top, Vec3::new(ang.cos() * 0.06, 0.0, ang.sin() * 0.06), 0.032, 0.018, 4, 5, [0.20, 0.38, 0.16], [0.46, 0.60, 0.26], 0.0, 0.72, 1.0, 2.0, 1.0);
                // Velvety dark brown cattail head!
                let head_c = base.lerp(top, 0.80);
                push_ellipsoid(&mut v, &mut idx, head_c, Vec3::new(0.068, 0.24, 0.068), [0.24, 0.12, 0.06], [0.38, 0.20, 0.10], 2.0, 0.68, 6, 8);
            }
        }

        // 6. BROADLEAF FOREST HOSTAS: Sculptural rosette of 14 glossy, ribbed arching broad leaves!
        FoliageSpecies::BroadleafHostas => {
            for i in 0..14u32 {
                let inner = i >= 9;
                let n = if inner { 5.0 } else { 9.0 };
                let k = if inner { (i - 9) as f32 } else { i as f32 };
                let r0 = hash_u32(i * 59 + 13);
                let ang = (k / n) * TAU + if inner { 0.4 } else { 0.0 } + (r0 - 0.5) * 0.25;
                let h = if inner { 0.92 + r0 * 0.22 } else { 0.66 + r0 * 0.24 };
                let arch = if inner { 0.55 } else { 1.05 + r0 * 0.25 };
                let w = if inner { 0.44 } else { 0.58 + r0 * 0.12 };
                push_curved_blade(&mut v, &mut idx, Vec3::new(ang.cos() * 0.06, -0.03, ang.sin() * 0.06), ang, h, w, arch, 0.28 + r0 * 0.16, [0.10, 0.28, 0.14], [0.34 + r0 * 0.12, 0.64 + r0 * 0.10, 0.26], 0.0, 0.55, 0.28);
            }
        }

        // 7. COASTAL SEA OATS & DUNE GRASS: Gracefully wind-swept olive-gold beach dune blades!
        FoliageSpecies::CoastalDuneOats => {
            for i in 0..24u32 {
                let r0 = hash_u32(i * 37 + 3);
                let r1 = hash_u32(i * 79 + 17);
                let ang = (i as f32 / 24.0) * TAU + (r0 - 0.5) * 0.55;
                let base = Vec3::new(ang.cos() * (0.04 + r1 * 0.28), -0.05, ang.sin() * (0.04 + r1 * 0.28));
                let h = 0.85 + r0 * 0.85;
                let arch = 0.55 + r1 * 0.55;
                push_curved_blade(&mut v, &mut idx, base, ang, h, 0.062, arch, 0.34 + r0 * 0.24, [0.36, 0.44, 0.22], [0.88, 0.80, 0.48], 2.0, 1.15, 0.14);
            }
        }

        // 8. ALPINE FLOWERING LAVENDER: Dense aromatic bush of woody stems topped with 18 fragrant purple flower spikes!
        FoliageSpecies::AlpineLavender => {
            for i in 0..18u32 {
                let r0 = hash_u32(i * 43 + 11);
                let r1 = hash_u32(i * 83 + 29);
                let ang = (i as f32 / 18.0) * TAU + (r0 - 0.5) * 0.32;
                let rad = 0.05 + r1 * 0.26;
                let base = Vec3::new(ang.cos() * rad, -0.03, ang.sin() * rad);
                let h = 0.82 + r0 * 0.46;
                let arch = 0.22 + rad * 0.85;
                // Silver-green aromatic foliage stem
                push_curved_blade(&mut v, &mut idx, base, ang, h * 0.72, 0.055, arch * 0.65, 0.05, [0.22, 0.36, 0.26], [0.46, 0.60, 0.48], 2.0, 0.72, 0.12);
                // Fragrant violet-purple lavender flower spike at tip!
                for k in 0..3u32 {
                    let kt = k as f32 / 2.0;
                    let fc = base + Vec3::new(ang.cos() * arch * (0.68 + kt * 0.32), h * (0.72 + kt * 0.26), ang.sin() * arch * (0.68 + kt * 0.32));
                    let wr = (1.0 - kt * 0.42) * 0.075;
                    push_ellipsoid(&mut v, &mut idx, fc, Vec3::new(wr, 0.095, wr), [0.38, 0.20, 0.72], [0.76, 0.54, 0.98], 2.0, 0.88 + kt * 0.14, 4, 6);
                }
            }
        }

        // 9. FOREST FLOOR MUSHROOMS & MOSSY LOG CLUSTER: Sculpted toadstools, golden chanterelles & mossy twigs!
        FoliageSpecies::ForestMushrooms => {
            // Mossy fallen wood chunk base
            push_bark_tube(&mut v, &mut idx, Vec3::new(-0.55, 0.08, -0.18), Vec3::new(0.55, 0.16, 0.22), Vec3::new(0.0, 0.10, -0.08), 0.24, 0.18, 5, 8, [0.24, 0.18, 0.12], [0.30, 0.24, 0.16], 0.0, 0.0, 1.0, 1.0, 1.5);
            // Tiny emerald moss blades around base
            for m in 0..10u32 {
                let a = (m as f32 / 10.0) * TAU;
                let r = 0.22 + hash_u32(m * 37) * 0.35;
                push_curved_blade(&mut v, &mut idx, Vec3::new(a.cos() * r, -0.02, a.sin() * r), a, 0.28 + hash_u32(m * 71) * 0.18, 0.06, 0.14, 0.05, [0.14, 0.34, 0.14], [0.42, 0.70, 0.24], 0.0, 0.35, 0.12);
            }
            // 9 sculpted 3D woodland mushrooms (crimson-white spotted toadstools & warm golden chanterelles!)
            let mush_specs: [(f32, f32, f32, f32, bool); 9] = [
                (0.05, 0.05, 0.62, 0.32, true),
                (-0.28, 0.22, 0.48, 0.24, true),
                (0.32, -0.16, 0.42, 0.22, true),
                (-0.18, -0.26, 0.34, 0.17, false),
                (0.24, 0.28, 0.38, 0.19, false),
                (-0.42, -0.05, 0.28, 0.15, false),
                (0.45, 0.08, 0.26, 0.14, true),
                (0.02, -0.36, 0.30, 0.16, false),
                (-0.08, 0.38, 0.25, 0.14, true),
            ];
            for &(mx, mz, mh, cap_r, is_red) in &mush_specs {
                let stem_top = Vec3::new(mx + mx * 0.15, mh, mz + mz * 0.15);
                push_bark_tube(&mut v, &mut idx, Vec3::new(mx, -0.02, mz), stem_top, Vec3::new(mx * 0.08, 0.0, mz * 0.08), cap_r * 0.24, cap_r * 0.16, 4, 7, [0.84, 0.78, 0.68], [0.96, 0.92, 0.84], 0.0, 0.08, 1.2, 2.0, 1.0);
                // Cream underside gills
                push_ellipsoid(&mut v, &mut idx, stem_top - Vec3::Y * 0.01, Vec3::new(cap_r * 0.94, cap_r * 0.16, cap_r * 0.94), [0.82, 0.76, 0.66], [0.95, 0.90, 0.80], 2.0, 0.08, 4, 9);
                // Sculpted dome mushroom cap!
                let (c_bot, c_top) = if is_red {
                    ([0.74, 0.14, 0.10], [0.96, 0.32, 0.18]) // Vibrant woodland amanita red
                } else {
                    ([0.78, 0.48, 0.12], [0.98, 0.76, 0.28]) // Golden chanterelle amber
                };
                push_ellipsoid(&mut v, &mut idx, stem_top + Vec3::Y * (cap_r * 0.24), Vec3::new(cap_r, cap_r * 0.56, cap_r), c_bot, c_top, 2.0, 0.08, 6, 10);
            }
        }

        // 10. HIGHLAND SUCCULENT AGAVE: Sculptural coastal/canyon rosette of 20 thick fleshy blue-green blades!
        FoliageSpecies::HighlandAgave => {
            for i in 0..20u32 {
                let tier = if i < 9 { 0 } else if i < 16 { 1 } else { 2 };
                let (n, k) = match tier {
                    0 => (9.0, i as f32),
                    1 => (7.0, (i - 9) as f32),
                    _ => (4.0, (i - 16) as f32),
                };
                let r0 = hash_u32(i * 61 + 7);
                let ang = (k / n) * TAU + tier as f32 * 0.45 + (r0 - 0.5) * 0.16;
                let (h, arch, w, droop) = match tier {
                    0 => (0.58 + r0 * 0.14, 1.25 + r0 * 0.18, 0.30, 0.16),
                    1 => (0.98 + r0 * 0.18, 0.82 + r0 * 0.14, 0.26, 0.08),
                    _ => (1.28 + r0 * 0.16, 0.28 + r0 * 0.10, 0.22, 0.02),
                };
                push_curved_blade(
                    &mut v, &mut idx, Vec3::new(ang.cos() * 0.05, -0.02, ang.sin() * 0.05),
                    ang, h, w, arch, droop,
                    [0.18, 0.36, 0.34], [0.54, 0.76, 0.68],
                    2.0, 0.14, 0.42,
                );
            }
        }
    }

    FloraMeshData { vertices: v, indices: idx }
}

// ============================================================================
// Ecological World Flora Scatterer (Uses our New High-Detail Trees & Foliage!)
// ============================================================================

pub fn scatter_world_flora(world: &VoxelWorld, density: f32) -> FloraScatterData {
    let c = world.center_world();
    scatter_world_flora_centered(world, density, glam::Vec2::new(c.x, c.z), None)
}

/// Dual-Tier Open-World Flora Scatterer (works cleanly from 0.26 km up to 16.4 km / 268 km² worlds!):
/// - Tier 1: Region-wide 10-species forests carpeting valleys, foothills & coastlines to the horizon
/// - Tier 2: Ultra-dense 1-meter physical-scale ground-flora bubble (~220 m radius around camera focus)
///   that sits flush on the nested 1m/4m voxel clipmap whenever active!
pub fn scatter_world_flora_centered(
    world: &VoxelWorld,
    density: f32,
    focus_xz_m: glam::Vec2,
    clipmap_ctx: Option<(&VoxelClipmapStreamer, &WorldGenParams)>,
) -> FloraScatterData {
    let mut layers: Vec<Vec<FloraInstance>> = (0..TOTAL_FLORA_LAYERS).map(|_| Vec::new()).collect();
    let density = density.clamp(0.0, 1.5);
    if density <= 0.01 {
        return FloraScatterData { layers };
    }

    let sx = world.size_x;
    let sz = world.size_z;
    let scale = world.voxel_scale;
    let world_w_m = sx as f32 * scale;
    let world_d_m = sz as f32 * scale;
    let sea = world.sea_level;
    let snow = world.snow_line;
    let detail_boost = 0.65 + 0.35 * world.detail.clamp(0.0, 1.0);
    let eff_density = density * detail_boost;

    let sample_ground = |fx: f32, fz: f32| -> Option<(f32, Vec3, f32, f32, f32, VoxelMat)> {
        if fx < 3.0 || fz < 3.0 || fx >= (sx - 4) as f32 || fz >= (sz - 4) as f32 {
            return None;
        }
        let mut h = world.sample_2d_bilinear(&world.surface_height, fx, fz);
        if h <= sea + 0.65 || h >= (world.size_y - 4) as f32 {
            return None;
        }
        let wd = world.sample_2d_bilinear(&world.water_depth, fx, fz);
        if wd > 0.12 {
            return None;
        }
        let hl = world.sample_2d_bilinear(&world.surface_height, fx - 1.0, fz);
        let hr = world.sample_2d_bilinear(&world.surface_height, fx + 1.0, fz);
        let hd = world.sample_2d_bilinear(&world.surface_height, fx, fz - 1.0);
        let hu = world.sample_2d_bilinear(&world.surface_height, fx, fz + 1.0);
        let mut n = Vec3::new(hl - hr, 2.0, hd - hu).normalize();
        if let Some((clipmap, gen)) = clipmap_ctx {
            if let Some((sy_m, sn)) = clipmap.sample_surface_y_and_normal(world, gen, fx * scale, fz * scale) {
                h = sy_m / scale;
                n = sn;
                if h <= sea + 0.45 {
                    return None;
                }
            }
        }
        let wet = world.sample_2d_bilinear(&world.wetness, fx, fz);
        let wear = world.sample_2d_bilinear(&world.flow_wear, fx, fz);
        let mat = world.get_mat(fx.round() as i32, (h - 0.5).round() as i32, fz.round() as i32);
        Some((h, n, wet, wear, wd, mat))
    };

    // 1. TIER 2: Camera-Centered High-Detail Ground Foliage Bubble (true 1-meter physical spacing!)
    // On small worlds (< 560m), covers the entire map; on 1km..16km worlds, streams a 220m radius bubble around camera!
    let bubble_r = if world_w_m <= 560.0 { world_w_m } else { 220.0 };
    let min_mx = ((focus_xz_m.x - bubble_r).max(4.0 * scale)).floor() as i32;
    let max_mx = ((focus_xz_m.x + bubble_r).min(world_w_m - 4.0 * scale)).ceil() as i32;
    let min_mz = ((focus_xz_m.y - bubble_r).max(4.0 * scale)).floor() as i32;
    let max_mz = ((focus_xz_m.y + bubble_r).min(world_d_m - 4.0 * scale)).ceil() as i32;

    if max_mz > min_mz && max_mx > min_mx {
        let row_results: Vec<[Vec<FloraInstance>; 10]> = (min_mz..max_mz)
            .into_par_iter()
            .map(|mz| {
                let mut r: [Vec<FloraInstance>; 10] = Default::default();
                let wz0 = mz as f32;
                let dz_b = wz0 - focus_xz_m.y;
                for mx in min_mx..max_mx {
                    let wx0 = mx as f32;
                    let dx_b = wx0 - focus_xz_m.x;
                    if world_w_m > 560.0 && (dx_b * dx_b + dz_b * dz_b) > bubble_r * bubble_r {
                        continue;
                    }
                    let fx0 = wx0 / scale;
                    let fz0 = wz0 / scale;
                    let gx = (fx0 as usize).min(sx - 1);
                    let gz = (fz0 as usize).min(sz - 1);
                    let h_rough = world.surface_height[world.idx_2d(gx, gz)];
                    if h_rough < sea + 1.0 || h_rough > snow + 2.0 {
                        continue;
                    }
                    let grove_n = fbm2(fx0 * 0.022, fz0 * 0.022, 101);
                    let meadow_n = fbm2(fx0 * 0.048, fz0 * 0.048, 211);
                    let flower_n = fbm2(fx0 * 0.065, fz0 * 0.065, 307);

                    // Tall Meadow Grass (Layer 0)
                    let sub_slots = if eff_density > 0.85 { 2 } else { 1 };
                    for sub in 0..sub_slots {
                        let sseed = 401 + sub as u32 * 97;
                        let r_keep = hash2(mx, mz, sseed);
                        let wx = wx0 + hash2(mx, mz, sseed + 13);
                        let wz = wz0 + hash2(mx, mz, sseed + 29);
                        let fx = wx / scale;
                        let fz = wz / scale;
                        let Some((h, n, wet, _wear, _wd, mat)) = sample_ground(fx, fz) else { continue; };
                        if matches!(mat, VoxelMat::Rock | VoxelMat::Snow | VoxelMat::Basalt | VoxelMat::Sand) { continue; }

                        let above_sand = ((h - (sea + 2.6)) / 3.2).clamp(0.0, 1.0);
                        let below_snow = (((snow - 2.0) - h) / 7.5).clamp(0.0, 1.0);
                        let slope_ok = ((n.y - 0.68) / 0.22).clamp(0.0, 1.0);
                        let prob = above_sand * below_snow * slope_ok * (0.42 + 0.58 * meadow_n) * eff_density * 0.64;
                        if r_keep < prob {
                            let yaw = hash2(mx, mz, sseed + 47) * TAU;
                            let tint = hash2(mx, mz, sseed + 61);
                            let sc = 0.78 + hash2(mx, mz, sseed + 79) * 0.58;
                            let h_sc = 0.74 + meadow_n * 0.52 + wet * 0.22;
                            r[FoliageSpecies::TallMeadowGrass as usize].push(FloraInstance {
                                pos_scale: [wx, h * scale - 0.08, wz, sc],
                                rot_tint_kind: [yaw, tint, h_sc, 165.0],
                            });
                        }
                    }

                    // Coastal Sea Oats & Dune Grass along upper beach rim (Layer 6)
                    let r_dune = hash2(mx, mz, 613);
                    if h_rough > sea + 1.4 && h_rough < sea + 4.4 && r_dune < 0.14 * eff_density {
                        let wx = wx0 + hash2(mx, mz, 617);
                        let wz = wz0 + hash2(mx, mz, 619);
                        if let Some((h, n, _wet, _wear, _wd, _mat)) = sample_ground(wx / scale, wz / scale) {
                            if h > sea + 1.6 && h < sea + 4.2 && n.y > 0.74 {
                                let yaw = hash2(mx, mz, 631) * TAU;
                                let tint = hash2(mx, mz, 641);
                                r[FoliageSpecies::CoastalDuneOats as usize].push(FloraInstance {
                                    pos_scale: [wx, h * scale - 0.08, wz, 0.85 + tint * 0.45],
                                    rot_tint_kind: [yaw, tint, 0.9 + tint * 0.3, 155.0],
                                });
                            }
                        }
                    }

                    // Wildflowers & Lupines (Layer 2) + Alpine Lavender (Layer 7)
                    let r_fl = hash2(mx, mz, 709);
                    if flower_n > 0.56 && r_fl < 0.18 * eff_density {
                        let wx = wx0 + hash2(mx, mz, 719);
                        let wz = wz0 + hash2(mx, mz, 733);
                        if let Some((h, n, _wet, _wear, _wd, mat)) = sample_ground(wx / scale, wz / scale) {
                            if !matches!(mat, VoxelMat::Rock | VoxelMat::Snow | VoxelMat::Sand | VoxelMat::Basalt) && h > sea + 4.0 && h < snow - 4.0 && n.y > 0.78 {
                                let yaw = hash2(mx, mz, 743) * TAU;
                                let tint = hash2(mx, mz, 757);
                                let sc = 0.82 + hash2(mx, mz, 769) * 0.52;
                                if h > sea + 14.0 && tint > 0.62 {
                                    r[FoliageSpecies::AlpineLavender as usize].push(FloraInstance {
                                        pos_scale: [wx, h * scale - 0.06, wz, sc],
                                        rot_tint_kind: [yaw, tint, 1.0, 155.0],
                                    });
                                } else {
                                    r[FoliageSpecies::WildflowerBouquet as usize].push(FloraInstance {
                                        pos_scale: [wx, h * scale - 0.06, wz, sc],
                                        rot_tint_kind: [yaw, tint, 1.0, 155.0],
                                    });
                                }
                            }
                        }
                    }

                    // Woodland Ferns, Berry Bushes, Hostas, Mushrooms & River Cattails
                    let r_fn = hash2(mx, mz, 821);
                    if r_fn < 0.065 * eff_density {
                        let wx = wx0 + hash2(mx, mz, 829);
                        let wz = wz0 + hash2(mx, mz, 839);
                        if let Some((h, n, wet, wear, _wd, mat)) = sample_ground(wx / scale, wz / scale) {
                            if !matches!(mat, VoxelMat::Snow | VoxelMat::Basalt) && h > sea + 1.2 && h < snow - 3.0 && n.y > 0.66 {
                                let yaw = hash2(mx, mz, 853) * TAU;
                                let tint = hash2(mx, mz, 863);
                                let pick = hash2(mx, mz, 877);
                                if (wet > 0.55 || wear > 0.35) && h < sea + 10.0 && pick < 0.45 {
                                    r[FoliageSpecies::RiverCattailsReeds as usize].push(FloraInstance {
                                        pos_scale: [wx, h * scale - 0.08, wz, 0.85 + tint * 0.40],
                                        rot_tint_kind: [yaw, tint, 1.0, 195.0],
                                    });
                                } else if h > sea + 3.5 && grove_n > 0.44 {
                                    if pick < 0.46 {
                                        r[FoliageSpecies::WoodlandLadyFern as usize].push(FloraInstance {
                                            pos_scale: [wx, h * scale - 0.06, wz, 0.78 + tint * 0.55],
                                            rot_tint_kind: [yaw, tint, 1.0, 210.0],
                                        });
                                    } else if pick < 0.70 {
                                        r[FoliageSpecies::ForestBerryBush as usize].push(FloraInstance {
                                            pos_scale: [wx, h * scale - 0.08, wz, 0.85 + tint * 0.55],
                                            rot_tint_kind: [yaw, tint, 1.0, 260.0],
                                        });
                                    } else if pick < 0.86 {
                                        r[FoliageSpecies::BroadleafHostas as usize].push(FloraInstance {
                                            pos_scale: [wx, h * scale - 0.05, wz, 0.78 + tint * 0.45],
                                            rot_tint_kind: [yaw, tint, 1.0, 190.0],
                                        });
                                    } else {
                                        r[FoliageSpecies::ForestMushrooms as usize].push(FloraInstance {
                                            pos_scale: [wx, h * scale - 0.03, wz, 0.75 + tint * 0.40],
                                            rot_tint_kind: [yaw, tint, 1.0, 130.0],
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                r
            })
            .collect();

        for mut rr in row_results {
            for l in 0..10 {
                layers[l].append(&mut rr[l]);
            }
        }
    }
    if layers[0].len() > 125_000 {
        let step = (layers[0].len() as f32 / 125_000.0).ceil() as usize;
        layers[0] = layers[0].iter().copied().step_by(step.max(1)).collect();
    }

    // 2. TIER 1: Region-Wide 10-Species Forests (scales draw distance cleanly up to 16km open worlds!)
    let tree_cell = 5.4f32; // Voxel-grid cell spacing (keeps ~3,500-7,000 trees smoothly across 0.26km..16.4km!)
    let tree_draw_dist = (world_w_m * 1.65).max(1100.0);
    // Slightly larger visual tree scale on huge 8km/16km continents so forests read clearly across km-wide valleys!
    let macro_tree_boost = scale.powf(0.32).clamp(1.0, 2.8);
    let nx = ((sx as f32 - 12.0) / tree_cell) as i32;
    let nz = ((sz as f32 - 12.0) / tree_cell) as i32;

    for tz in 0..nz {
        for tx in 0..nx {
            let fx = 6.0 + (tx as f32 + hash2(tx, tz, 911) * 0.85) * tree_cell;
            let fz = 6.0 + (tz as f32 + hash2(tx, tz, 929) * 0.85) * tree_cell;
            let Some((h, n, wet, wear, _wd, mat)) = sample_ground(fx, fz) else { continue; };
            if matches!(mat, VoxelMat::Rock | VoxelMat::Snow | VoxelMat::Basalt) { continue; }
            if h < sea + 2.8 || h > snow + 2.0 || n.y < 0.70 { continue; }

            let forest_n = fbm2(fx * 0.024, fz * 0.024, 101);
            let sub_clump = vnoise2(fx * 0.075, fz * 0.075, 521);
            let alt_frac = ((h - (sea + 3.0)) / (snow - sea).max(12.0)).clamp(0.0, 1.0);
            let treeline_fade = (1.0 - ((alt_frac - 0.75) / 0.28).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            let forest_prob = ((forest_n - 0.35) / 0.34).clamp(0.0, 1.0)
                * (0.45 + 0.55 * sub_clump)
                * treeline_fade
                * (0.65 + wet * 0.35)
                * eff_density;

            if hash2(tx, tz, 947) < forest_prob * 0.72 {
                let yaw = hash2(tx, tz, 967) * TAU;
                let tint = hash2(tx, tz, 977);
                let sz_r = hash2(tx, tz, 991);
                let alt_scale = 1.0 - alt_frac * 0.28;
                let sc = (0.72 + sz_r * 0.54) * alt_scale * macro_tree_boost;
                let h_sc = 0.88 + hash2(tx, tz, 1009) * 0.28;
                let sp_r = hash2(tx, tz, 1019);

                let tree_sp = if alt_frac > 0.68 {
                    if sp_r < 0.72 { TreeSpecies::AlpineSpruce } else { TreeSpecies::HighlandTwistedPine }
                } else if (wet > 0.45 || wear > 0.28) && alt_frac < 0.35 && sp_r < 0.38 {
                    TreeSpecies::WeepingWillow
                } else if alt_frac < 0.38 {
                    if sp_r < 0.32 {
                        TreeSpecies::EnglishOak
                    } else if sp_r < 0.58 {
                        TreeSpecies::SilverBirch
                    } else if sp_r < 0.76 {
                        TreeSpecies::AlpineSpruce
                    } else if sp_r < 0.88 {
                        TreeSpecies::CherryBlossom
                    } else {
                        TreeSpecies::JapaneseMaple
                    }
                } else if sp_r < 0.52 {
                    TreeSpecies::AlpineSpruce
                } else if sp_r < 0.70 {
                    TreeSpecies::CoastRedwood
                } else if sp_r < 0.86 {
                    TreeSpecies::SilverBirch
                } else {
                    TreeSpecies::EnglishOak
                };

                let inst = FloraInstance {
                    pos_scale: [fx * scale, h * scale - 0.32 * macro_tree_boost, fz * scale, sc],
                    rot_tint_kind: [yaw, tint, h_sc, tree_draw_dist],
                };
                layers[10 + tree_sp as usize].push(inst);
            }
        }
    }

    FloraScatterData { layers }
}
