use std::io::Write;
use std::path::Path;

use glam::Vec3;
use serde_json::{json, Value};

use crate::render::palette::{ColorPalette, PaletteUniform};
use crate::voxel::mesher::{mesh_single_chunk, TerrainVertex};
use crate::voxel::world::VoxelWorld;

#[derive(Debug, Clone, Copy)]
pub struct GlbExportOptions {
    pub chunked_nodes: bool,
    pub include_water: bool,
    pub center_origin: bool,
    pub scale: f32,
}

impl Default for GlbExportOptions {
    fn default() -> Self {
        Self {
            chunked_nodes: true,
            include_water: true,
            center_origin: true,
            scale: 1.0,
        }
    }
}

pub struct GlbExportStats {
    pub mesh_nodes: usize,
    pub total_triangles: usize,
    pub file_bytes: usize,
}

/// Export the current voxel world (and optional water surface) to a standard binary glTF 2.0 (.glb) file.
pub fn export_glb(
    world: &VoxelWorld,
    palette: ColorPalette,
    opts: GlbExportOptions,
    path: &Path,
) -> Result<GlbExportStats, String> {
    let pal = palette.to_uniform();
    let offset = if opts.center_origin {
        Vec3::new(
            world.size_x as f32 * 0.5 * world.voxel_scale,
            world.sea_level * world.voxel_scale,
            world.size_z as f32 * 0.5 * world.voxel_scale,
        )
    } else {
        Vec3::ZERO
    };

    let mut bin: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut total_triangles = 0usize;

    let append_bytes = |bin: &mut Vec<u8>, bytes: &[u8], target: u32, bvs: &mut Vec<Value>| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let byte_offset = bin.len();
        bin.extend_from_slice(bytes);
        let bv_idx = bvs.len();
        bvs.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": bytes.len(),
            "target": target
        }));
        bv_idx
    };

    let mut add_mesh_node = |name: String,
                             positions: &[[f32; 3]],
                             normals: &[[f32; 3]],
                             colors: &[[f32; 4]],
                             indices: &[u32],
                             material_idx: usize| {
        if positions.is_empty() || indices.is_empty() {
            return;
        }
        total_triangles += indices.len() / 3;

        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];
        for p in positions {
            for k in 0..3 {
                pmin[k] = pmin[k].min(p[k]);
                pmax[k] = pmax[k].max(p[k]);
            }
        }

        let bv_pos = append_bytes(&mut bin, bytemuck::cast_slice(positions), 34962, &mut buffer_views);
        let acc_pos = accessors.len();
        accessors.push(json!({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": positions.len(),
            "type": "VEC3",
            "min": pmin,
            "max": pmax
        }));

        let bv_nrm = append_bytes(&mut bin, bytemuck::cast_slice(normals), 34962, &mut buffer_views);
        let acc_nrm = accessors.len();
        accessors.push(json!({
            "bufferView": bv_nrm,
            "componentType": 5126,
            "count": normals.len(),
            "type": "VEC3"
        }));

        let bv_col = append_bytes(&mut bin, bytemuck::cast_slice(colors), 34962, &mut buffer_views);
        let acc_col = accessors.len();
        accessors.push(json!({
            "bufferView": bv_col,
            "componentType": 5126,
            "count": colors.len(),
            "type": "VEC4"
        }));

        let bv_idx = append_bytes(&mut bin, bytemuck::cast_slice(indices), 34963, &mut buffer_views);
        let acc_idx = accessors.len();
        accessors.push(json!({
            "bufferView": bv_idx,
            "componentType": 5125,
            "count": indices.len(),
            "type": "SCALAR"
        }));

        let mesh_idx = meshes.len();
        meshes.push(json!({
            "name": name,
            "primitives": [{
                "attributes": {
                    "POSITION": acc_pos,
                    "NORMAL": acc_nrm,
                    "COLOR_0": acc_col
                },
                "indices": acc_idx,
                "material": material_idx
            }]
        }));
        nodes.push(json!({
            "name": name,
            "mesh": mesh_idx
        }));
    };

    // 1. Terrain geometry (chunked or merged)
    if opts.chunked_nodes {
        for chunk_idx in 0..world.chunks.len() {
            let cm = mesh_single_chunk(world, chunk_idx);
            if cm.vertices.is_empty() || cm.indices.is_empty() {
                continue;
            }
            let (cx, cy, cz) = world.chunk_coords(chunk_idx);
            let (pos, nrm, col) = convert_terrain_verts(&cm.vertices, &pal, offset, opts.scale);
            add_mesh_node(
                format!("Terrain_Chunk_{}_{}_{}", cx, cy, cz),
                &pos,
                &nrm,
                &col,
                &cm.indices,
                0,
            );
        }
    } else {
        let mut all_pos = Vec::new();
        let mut all_nrm = Vec::new();
        let mut all_col = Vec::new();
        let mut all_idx = Vec::new();
        for chunk_idx in 0..world.chunks.len() {
            let cm = mesh_single_chunk(world, chunk_idx);
            if cm.vertices.is_empty() || cm.indices.is_empty() {
                continue;
            }
            let base = all_pos.len() as u32;
            let (pos, nrm, col) = convert_terrain_verts(&cm.vertices, &pal, offset, opts.scale);
            all_pos.extend_from_slice(&pos);
            all_nrm.extend_from_slice(&nrm);
            all_col.extend_from_slice(&col);
            all_idx.extend(cm.indices.iter().map(|i| i + base));
        }
        add_mesh_node(
            "Terrain_Merged".to_string(),
            &all_pos,
            &all_nrm,
            &all_col,
            &all_idx,
            0,
        );
    }

    // 2. Optional Water Surface Mesh (built cleanly from active wet cells)
    if opts.include_water {
        let (w_pos, w_nrm, w_col, w_idx) = build_water_export_mesh(world, &pal, offset, opts.scale);
        add_mesh_node("Water_Surface".to_string(), &w_pos, &w_nrm, &w_col, &w_idx, 1);
    }

    if nodes.is_empty() {
        return Err("No geometry to export".into());
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let node_indices: Vec<usize> = (0..nodes.len()).collect();
    let gltf_json = json!({
        "asset": {
            "version": "2.0",
            "generator": "Terravox Procedural Voxel Terrain Studio"
        },
        "scene": 0,
        "scenes": [{
            "name": "Terravox_World",
            "nodes": node_indices
        }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [
            {
                "name": "Terravox_Stylized_Terrain",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.86
                },
                "doubleSided": false
            },
            {
                "name": "Terravox_Water",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.08
                },
                "alphaMode": "BLEND",
                "doubleSided": true
            }
        ],
        "buffers": [{
            "byteLength": bin.len()
        }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });

    let mut json_bytes = serde_json::to_vec(&gltf_json).map_err(|e| e.to_string())?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_length = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut file = std::fs::File::create(path).map_err(|e| e.to_string())?;

    // GLB Header: magic "glTF", version 2, total length
    file.write_all(&0x46546C67u32.to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&2u32.to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&(total_length as u32).to_le_bytes()).map_err(|e| e.to_string())?;

    // JSON Chunk
    file.write_all(&(json_bytes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&0x4E4F534Au32.to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&json_bytes).map_err(|e| e.to_string())?;

    // BIN Chunk
    file.write_all(&(bin.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&0x004E4942u32.to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&bin).map_err(|e| e.to_string())?;

    Ok(GlbExportStats {
        mesh_nodes: meshes.len(),
        total_triangles,
        file_bytes: total_length,
    })
}

fn convert_terrain_verts(
    verts: &[TerrainVertex],
    pal: &PaletteUniform,
    offset: Vec3,
    scale: f32,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 4]>) {
    let mut pos = Vec::with_capacity(verts.len());
    let mut nrm = Vec::with_capacity(verts.len());
    let mut col = Vec::with_capacity(verts.len());

    let p_grass = Vec3::new(pal.grass[0], pal.grass[1], pal.grass[2]);
    let p_rock = Vec3::new(pal.rock[0], pal.rock[1], pal.rock[2]);
    let p_snow = Vec3::new(pal.snow[0], pal.snow[1], pal.snow[2]);
    let p_sand = Vec3::new(pal.sand[0], pal.sand[1], pal.sand[2]);
    let p_dirt = Vec3::new(pal.dirt[0], pal.dirt[1], pal.dirt[2]);
    let p_moss = Vec3::new(pal.moss[0], pal.moss[1], pal.moss[2]);
    let p_basalt = Vec3::new(pal.basalt[0], pal.basalt[1], pal.basalt[2]);

    for v in verts {
        let p = (Vec3::from_array(v.position) - offset) * scale;
        let n = Vec3::from_array(v.normal).normalize_or_zero();
        pos.push(p.to_array());
        nrm.push(if n.length_squared() > 0.5 { n.to_array() } else { [0.0, 1.0, 0.0] });

        let mut w_grass = v.mat_a[0];
        let mut w_rock = v.mat_a[1];
        let mut w_snow = v.mat_a[2];
        let w_sand = v.mat_a[3];
        let w_dirt = v.mat_b[0];
        let w_moss = v.mat_b[1];
        let w_basalt = v.mat_b[2];
        let flow = v.mat_b[3];

        // Match shader cliff-rock slope transition
        let steep = ((0.68 - n.y) / (0.68 - 0.38)).clamp(0.0, 1.0);
        let g2r = w_grass * steep * 0.85;
        w_grass -= g2r;
        w_rock += g2r;
        let s2r = w_snow * ((0.55 - n.y) / (0.55 - 0.28)).clamp(0.0, 1.0) * 0.78;
        w_snow -= s2r;
        w_rock += s2r;

        let sum = (w_grass + w_rock + w_snow + w_sand + w_dirt + w_moss + w_basalt).max(1e-4);
        let mut c = (p_grass * w_grass
            + p_rock * w_rock
            + p_snow * w_snow
            + p_sand * w_sand
            + p_dirt * w_dirt
            + p_moss * w_moss
            + p_basalt * w_basalt)
            / sum;

        // Bake subtle flow wear, wetness, and 3D AO directly into linear glTF COLOR_0
        c = c.lerp(p_dirt * 0.65, flow * 0.45);
        c *= 1.0 - v.wetness.clamp(0.0, 1.0) * 0.35;
        c *= 0.45 + 0.55 * v.ao.clamp(0.15, 1.0);
        col.push([c.x.clamp(0.0, 1.0), c.y.clamp(0.0, 1.0), c.z.clamp(0.0, 1.0), 1.0]);
    }

    (pos, nrm, col)
}

fn build_water_export_mesh(
    world: &VoxelWorld,
    pal: &PaletteUniform,
    offset: Vec3,
    scale: f32,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 4]>, Vec<u32>) {
    let sx = world.size_x;
    let sz = world.size_z;
    let mut grid_to_vert = vec![u32::MAX; sx * sz];
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut col = Vec::new();
    let mut idx = Vec::new();

    let shallow = Vec3::new(pal.water_shallow[0], pal.water_shallow[1], pal.water_shallow[2]);
    let deep = Vec3::new(pal.water_deep[0], pal.water_deep[1], pal.water_deep[2]);

    let water_y_at = |x: usize, z: usize| -> (f32, f32) {
        let i = world.idx_2d(x, z);
        let h = world.surface_height[i];
        let d = world.water_depth[i].max((world.sea_level - h).max(0.0));
        (h + d, d)
    };

    for z in 0..(sz - 1) {
        for x in 0..(sx - 1) {
            let (_, d00) = water_y_at(x, z);
            let (_, d10) = water_y_at(x + 1, z);
            let (_, d01) = water_y_at(x, z + 1);
            let (_, d11) = water_y_at(x + 1, z + 1);

            if d00 < 0.03 && d10 < 0.03 && d01 < 0.03 && d11 < 0.03 {
                continue;
            }

            let corners = [(x, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)];
            let mut v_ids = [0u32; 4];
            for (k, &(cx, cz)) in corners.iter().enumerate() {
                let gi = world.idx_2d(cx, cz);
                if grid_to_vert[gi] == u32::MAX {
                    let (wy, wd) = water_y_at(cx, cz);
                    let p = (Vec3::new(cx as f32, wy, cz as f32) * world.voxel_scale - offset) * scale;

                    let (wl, _) = water_y_at(cx.saturating_sub(1), cz);
                    let (wr, _) = water_y_at((cx + 1).min(sx - 1), cz);
                    let (wt, _) = water_y_at(cx, cz.saturating_sub(1));
                    let (wb, _) = water_y_at(cx, (cz + 1).min(sz - 1));
                    let n = Vec3::new(wl - wr, 2.0, wt - wb).normalize();

                    let depth_t = (1.0 - (-wd * 0.14).exp()).clamp(0.0, 1.0);
                    let c = shallow.lerp(deep, depth_t);
                    let alpha = (0.52 + 0.42 * depth_t).clamp(0.35, 0.94);

                    let vid = pos.len() as u32;
                    grid_to_vert[gi] = vid;
                    pos.push(p.to_array());
                    nrm.push(n.to_array());
                    col.push([c.x, c.y, c.z, alpha]);
                }
                v_ids[k] = grid_to_vert[gi];
            }
            idx.extend_from_slice(&[v_ids[0], v_ids[2], v_ids[1], v_ids[1], v_ids[2], v_ids[3]]);
        }
    }

    (pos, nrm, col, idx)
}
