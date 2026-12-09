use std::path::Path;
use serde::{Deserialize, Serialize};

use crate::render::renderer::VisualParams;
use crate::sim::gpu_water::PhysicsParams;
use crate::voxel::generator::{RegionSelection, RegionStampParams, WorldGenParams};
use crate::voxel::world::{Chunk, VoxelWorld, WorldResolution};

#[derive(Serialize, Deserialize)]
pub struct ProjectFile {
    pub version: u32,
    pub resolution: WorldResolution,
    pub sea_level: f32,
    pub world_gen: WorldGenParams,
    pub visual: VisualParams,
    pub physics: PhysicsParams,
    pub region: RegionSelection,
    pub stamp: RegionStampParams,
    pub surface_height: Vec<f32>,
    pub water_depth: Vec<f32>,
    pub wetness: Vec<f32>,
    pub flow_wear: Vec<f32>,
    pub rock_hardness: Vec<f32>,
    /// Quantized SDF (i16 * 1/1024) + material u8 per chunk for compact fast project files
    pub chunks_sdf_q: Vec<Vec<i16>>,
    pub chunks_mat: Vec<Vec<u8>>,
}

pub fn save_project(
    path: &Path,
    resolution: WorldResolution,
    world: &VoxelWorld,
    world_gen: &WorldGenParams,
    visual: &VisualParams,
    physics: &PhysicsParams,
    region: &RegionSelection,
    stamp: &RegionStampParams,
) -> Result<(), String> {
    let chunks_sdf_q: Vec<Vec<i16>> = world
        .chunks
        .iter()
        .map(|c| {
            c.sdf
                .iter()
                .map(|&v| (v.clamp(-16.0, 16.0) * 1024.0).round() as i16)
                .collect()
        })
        .collect();
    let chunks_mat: Vec<Vec<u8>> = world.chunks.iter().map(|c| c.mat.clone()).collect();

    let proj = ProjectFile {
        version: 1,
        resolution,
        sea_level: world.sea_level,
        world_gen: *world_gen,
        visual: visual.clone(),
        physics: physics.clone(),
        region: *region,
        stamp: *stamp,
        surface_height: world.surface_height.clone(),
        water_depth: world.water_depth.clone(),
        wetness: world.wetness.clone(),
        flow_wear: world.flow_wear.clone(),
        rock_hardness: world.rock_hardness.clone(),
        chunks_sdf_q,
        chunks_mat,
    };

    let bytes = serde_json::to_vec(&proj).map_err(|e| e.to_string())?;
    std::fs::write(path, bytes).map_err(|e| e.to_string())
}

pub fn load_project(path: &Path) -> Result<(ProjectFile, VoxelWorld), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let proj: ProjectFile = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;

    let mut world = VoxelWorld::new(proj.resolution);
    world.sea_level = proj.sea_level;
    world.snow_line = (world.size_y as f32) * proj.world_gen.snow_line_ratio;
    if proj.surface_height.len() == world.surface_height.len() {
        world.surface_height.clone_from(&proj.surface_height);
        world.water_depth.clone_from(&proj.water_depth);
        world.wetness.clone_from(&proj.wetness);
        world.flow_wear.clone_from(&proj.flow_wear);
        world.rock_hardness.clone_from(&proj.rock_hardness);
    }

    for (i, chunk) in world.chunks.iter_mut().enumerate() {
        if let (Some(sdf_q), Some(mat)) = (proj.chunks_sdf_q.get(i), proj.chunks_mat.get(i)) {
            if sdf_q.len() == chunk.sdf.len() && mat.len() == chunk.mat.len() {
                for (dst, &q) in chunk.sdf.iter_mut().zip(sdf_q.iter()) {
                    *dst = (q as f32) / 1024.0;
                }
                chunk.mat.clone_from(mat);
                chunk.dirty = true;
            }
        }
    }

    let _ = Chunk::idx(0, 0, 0);
    Ok((proj, world))
}
