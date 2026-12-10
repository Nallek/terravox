mod export;
mod render;
mod sim;
mod ui;
mod voxel;

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::{IVec3, Vec2, Vec3};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::export::glb::{export_glb, GlbExportOptions};
use crate::export::project::{load_project, save_project};
use crate::render::camera::Camera;
use crate::render::renderer::{SceneRenderer, VisualParams};
use crate::sim::gpu_water::{GpuWaterSim, PhysicsParams, WaterSpring};
use crate::ui::studio_ui::{build_studio_ui, InteractionTool, StudioUiState};
use crate::voxel::clipmap::VoxelClipmapStreamer;
use crate::voxel::generator::{
    apply_region_stamp, apply_sculpt_brush, generate_world, BlendMode, RegionSelection,
    RegionStamp, RegionStampParams, WorldGenParams,
};
use crate::voxel::mesher::mesh_dirty_chunks;
use crate::voxel::world::{VoxelWorld, WorldResolution};

fn main() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("terravox=info,wgpu=warn,naga=warn"),
    )
    .init();

    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--verify-render") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("verify_out"));
        if let Err(e) = run_headless_verification(&out_dir) {
            eprintln!("Verification render failed: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--record-showcase") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("showcase_out"));
        if let Err(e) = run_showcase_capture(&out_dir) {
            eprintln!("Showcase capture failed: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--record-botanical-showcase") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("botanical_out"));
        if let Err(e) = run_botanical_showcase(&out_dir) {
            eprintln!("Botanical showcase failed: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--benchmark-scale") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("scale_bench_out"));
        if let Err(e) = run_scale_benchmark(&out_dir) {
            eprintln!("Scale benchmark failed: {}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--benchmark-clipmap") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("clipmap_bench_out"));
        if let Err(e) = run_clipmap_benchmark(&out_dir) {
            eprintln!("Clipmap benchmark failed: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let event_loop = EventLoop::new().expect("Failed to create winit event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = TerravoxApp::default();
    event_loop.run_app(&mut app).expect("Event loop error");
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

struct StudioEngine {
    resolution: WorldResolution,
    world: VoxelWorld,
    world_gen: WorldGenParams,
    region: RegionSelection,
    stamp_params: RegionStampParams,
    physics: PhysicsParams,
    visual: VisualParams,
    ui_state: StudioUiState,
    camera: Camera,
    sim: GpuWaterSim,
    renderer: SceneRenderer,
    clipmap: VoxelClipmapStreamer,

    // Input state
    cursor_px: Vec2,
    last_cursor_px: Vec2,
    left_down: bool,
    right_down: bool,
    middle_down: bool,
    modifiers: ModifiersState,
    keys_down: HashSet<KeyCode>,
    hover_hit: Option<Vec3>,
    sculpt_flatten_y: f32,
    sculpt_stroke_active: bool,
    region_drag_anchor: Option<Vec3>,

    // Timing & sim sync
    start_time: Instant,
    last_frame: Instant,
    fps_smooth: f32,
    frames_since_voxel_sync: u32,
    last_flora_focus: Vec2,
}

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

impl StudioEngine {
    fn from_loaded(
        resolution: WorldResolution,
        world: VoxelWorld,
        world_gen: WorldGenParams,
        sim: GpuWaterSim,
        renderer: SceneRenderer,
        width: u32,
        height: u32,
    ) -> Self {
        let aspect = (width as f32) / (height.max(1) as f32);
        let world_extent = (world.size_x.max(world.size_z) as f32) * world.voxel_scale;
        let center_w = world.center_world();
        let mut camera = Camera::new(center_w, aspect);
        camera.configure_for_world(world_extent);
        camera.yaw = 0.42;
        camera.pitch = 0.34;
        camera.distance = (world_extent * 0.78).max(260.0);

        let mut region = RegionSelection::default();
        region.center = Vec3::new(
            world.size_x as f32 * 0.52,
            world.sea_level,
            world.size_z as f32 * 0.48,
        );
        region.radius_x = 54.0;
        region.radius_z = 54.0;
        region.active = true;

        let mut physics = PhysicsParams::default();
        physics.springs = GpuWaterSim::auto_place_mountain_springs(&world);

        Self {
            resolution,
            world,
            world_gen,
            region,
            stamp_params: RegionStampParams::default(),
            physics,
            visual: VisualParams::default(),
            ui_state: StudioUiState::default(),
            camera,
            sim,
            renderer,
            clipmap: VoxelClipmapStreamer::default(),
            cursor_px: Vec2::ZERO,
            last_cursor_px: Vec2::ZERO,
            left_down: false,
            right_down: false,
            middle_down: false,
            modifiers: ModifiersState::empty(),
            keys_down: HashSet::new(),
            hover_hit: None,
            sculpt_flatten_y: 30.0,
            sculpt_stroke_active: false,
            region_drag_anchor: None,
            start_time: Instant::now(),
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            frames_since_voxel_sync: 0,
            last_flora_focus: Vec2::new(center_w.x, center_w.z),
        }
    }

    fn reset_camera(&mut self) {
        let world_extent = (self.world.size_x.max(self.world.size_z) as f32) * self.world.voxel_scale;
        self.camera.configure_for_world(world_extent);
        self.camera.target = self.world.center_world();
        self.camera.yaw = 0.42;
        self.camera.pitch = 0.34;
        self.camera.distance = world_extent * 0.78;
    }

    fn rebuild_world(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, new_res: Option<WorldResolution>) {
        if let Some(res) = new_res {
            self.resolution = res;
            self.world = VoxelWorld::new(res);
            self.sim = GpuWaterSim::new(device, self.world.size_x as u32, self.world.size_z as u32);
            self.renderer.rebuild_for_world(device, &self.world, &self.sim);
            self.reset_camera();
        }
        let t0 = Instant::now();
        generate_world(&mut self.world, &self.world_gen);
        let meshes = mesh_dirty_chunks(&mut self.world);
        self.renderer.upload_chunk_meshes(device, &meshes);
        let center_w = self.world.center_world();
        self.last_flora_focus = Vec2::new(center_w.x, center_w.z);
        let _ = self.clipmap.clear();
        self.renderer.clear_clipmap();
        if self.world.voxel_scale > 1.05 && self.clipmap.enabled {
            let upd = self
                .clipmap
                .update(&self.world, &self.world_gen, self.last_flora_focus, 0);
            self.renderer.apply_clipmap_update(device, &upd);
        }
        self.renderer.rebuild_flora_with_clipmap(
            device,
            &self.world,
            self.visual.flora_density,
            self.last_flora_focus,
            if self.clipmap.bounds.active {
                Some((&self.clipmap, &self.world_gen))
            } else {
                None
            },
        );
        self.sim.upload_from_world(queue, &self.world, true);
        self.physics.springs = GpuWaterSim::auto_place_mountain_springs(&self.world);

        self.region.center = Vec3::new(
            self.world.size_x as f32 * 0.5,
            self.world.sea_level,
            self.world.size_z as f32 * 0.5,
        );
        let km = self.resolution.size_km();
        self.ui_state.status_message = format!(
            "Generated '{}' ({:.2}×{:.2} km / {:.1} km², {}×{}×{}) in {:.0} ms",
            self.world_gen.preset.name(),
            km,
            km,
            km * km,
            self.world.size_x,
            self.world.size_y,
            self.world.size_z,
            t0.elapsed().as_secs_f32() * 1000.0
        );
    }

    fn regenerate_region(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, run_erosion: bool) {
        if !self.region.active {
            return;
        }
        let t0 = Instant::now();
        apply_region_stamp(
            &mut self.world,
            &self.region,
            &self.stamp_params,
            self.world_gen.snow_line_ratio,
        );
        let meshes = mesh_dirty_chunks(&mut self.world);
        self.renderer.upload_chunk_meshes(device, &meshes);
        self.renderer
            .rebuild_flora(device, &self.world, self.visual.flora_density);
        self.sim
            .upload_from_world(queue, &self.world, self.physics.physics_enabled);

        if run_erosion {
            let mut local_phys = self.physics.clone();
            local_phys.enable_hydraulic_erosion = true;
            local_phys.enable_thermal_erosion = true;
            local_phys.simulate_region_only = true;
            local_phys.rain_rate = local_phys.rain_rate.max(0.085);
            self.sim
                .step(device, queue, &self.world, &local_phys, &self.region, 65);
            let max_r = self.region.radius_x.max(self.region.radius_z) + 4.0;
            self.sim
                .sync_to_world(device, queue, &mut self.world, Some((self.region.center, max_r)));
            let emeshes = mesh_dirty_chunks(&mut self.world);
            self.renderer.upload_chunk_meshes(device, &emeshes);
            self.renderer
                .rebuild_flora(device, &self.world, self.visual.flora_density);
        }

        self.ui_state.status_message = format!(
            "Regenerated region as '{}'{} in {:.0} ms",
            self.stamp_params.stamp.name(),
            if run_erosion { " + local erosion" } else { "" },
            t0.elapsed().as_secs_f32() * 1000.0
        );
    }

    fn update_and_render(&mut self, gpu: &mut GpuState) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.1);
        self.last_frame = now;
        let inst_fps = 1.0 / dt;
        self.fps_smooth = self.fps_smooth * 0.92 + inst_fps * 0.08;
        let elapsed = (now - self.start_time).as_secs_f32();

        // Keyboard WASD/QE camera flight
        let mut fwd = 0.0;
        let mut right = 0.0;
        let mut up = 0.0;
        if self.keys_down.contains(&KeyCode::KeyW) {
            fwd += 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyS) {
            fwd -= 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyD) {
            right += 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyA) {
            right -= 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyE) {
            up += 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyQ) {
            up -= 1.0;
        }
        if fwd != 0.0 || right != 0.0 || up != 0.0 {
            self.camera.move_wasd(fwd, right, up, dt);
        }

        // Stream Nested 1m + 4m Voxel Clipmap + 1m ground flora bubble around camera focus on multi-km worlds!
        let world_extent = (self.world.size_x.max(self.world.size_z) as f32) * self.world.voxel_scale;
        let cam_xz = Vec2::new(self.camera.target.x, self.camera.target.z);
        let mut clipmap_changed = false;
        if self.world.voxel_scale > 1.05 {
            let upd = self.clipmap.update(&self.world, &self.world_gen, cam_xz, 8);
            if upd.newly_built_cols > 0 || !upd.remove_cols.is_empty() {
                self.renderer.apply_clipmap_update(&gpu.device, &upd);
                clipmap_changed = true;
            }
        }
        if world_extent > 560.0 && self.visual.show_flora {
            if (cam_xz - self.last_flora_focus).length() > 55.0 || (clipmap_changed && (cam_xz - self.last_flora_focus).length() > 24.0) {
                self.last_flora_focus = cam_xz;
                self.renderer.rebuild_flora_with_clipmap(
                    &gpu.device,
                    &self.world,
                    self.visual.flora_density,
                    cam_xz,
                    if self.clipmap.bounds.active {
                        Some((&self.clipmap, &self.world_gen))
                    } else {
                        None
                    },
                );
            }
        }

        // GPU Shallow-Water + Hydraulic/Thermal Erosion Simulation step
        if self.physics.physics_enabled && self.physics.running {
            self.sim.step(
                &gpu.device,
                &gpu.queue,
                &self.world,
                &self.physics,
                &self.region,
                self.physics.substeps_per_frame,
            );
            self.frames_since_voxel_sync += 1;
            if !self.physics.flow_only_no_erosion
                && self.physics.auto_sync_voxels
                && (self.physics.enable_hydraulic_erosion
                    || self.physics.enable_thermal_erosion
                    || self.physics.enable_wind_erosion)
                && self.frames_since_voxel_sync >= 14
            {
                self.frames_since_voxel_sync = 0;
                let r_mask = if self.physics.simulate_region_only && self.region.active {
                    Some((
                        self.region.center,
                        self.region.radius_x.max(self.region.radius_z) + 4.0,
                    ))
                } else {
                    None
                };
                self.sim
                    .sync_to_world(&gpu.device, &gpu.queue, &mut self.world, r_mask);
                let meshes = mesh_dirty_chunks(&mut self.world);
                self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
                if self.sim.total_steps % 24 == 0 {
                    self.renderer
                        .rebuild_flora(&gpu.device, &self.world, self.visual.flora_density);
                }
            }
        }

        // Run egui frame
        let raw_input = gpu.egui_winit.take_egui_input(&gpu.window);
        let undo_label = self.world.undo_stack.last().map(|u| u.label.clone());
        let redo_label = self.world.redo_stack.last().map(|u| u.label.clone());

        let mut actions = Default::default();
        let total_tris_display = self.renderer.total_triangles + self.renderer.streamed_triangles;
        let clipmap_active = self.clipmap.bounds.active;
        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            actions = build_studio_ui(
                ctx,
                &mut self.ui_state,
                self.resolution,
                &mut self.world_gen,
                &mut self.region,
                &mut self.stamp_params,
                &mut self.physics,
                &mut self.visual,
                &mut self.world.sea_level,
                self.world.size_y as f32,
                self.fps_smooth,
                total_tris_display,
                self.sim.total_steps,
                &mut self.clipmap.enabled,
                clipmap_active,
                undo_label.as_deref(),
                redo_label.as_deref(),
            );
        });
        gpu.egui_winit
            .handle_platform_output(&gpu.window, full_output.platform_output);

        // Execute UI actions
        if let Some(res) = actions.change_resolution {
            self.rebuild_world(&gpu.device, &gpu.queue, Some(res));
        } else if actions.generate_world {
            self.rebuild_world(&gpu.device, &gpu.queue, None);
        }

        if actions.regenerate_region {
            self.regenerate_region(&gpu.device, &gpu.queue, false);
        }
        if actions.regenerate_region_with_erosion {
            self.regenerate_region(&gpu.device, &gpu.queue, true);
        }

        if let Some(enable_phys) = actions.toggle_physics_mode {
            self.physics.physics_enabled = enable_phys;
            if enable_phys {
                if self.physics.springs.is_empty() {
                    self.physics.springs = GpuWaterSim::auto_place_mountain_springs(&self.world);
                }
                self.sim.upload_from_world(&gpu.queue, &self.world, false);
                self.physics.running = true;
                self.ui_state.status_message =
                    "GPU Physics Simulation ENABLED: live shallow-water rivers, hydraulic & thermal erosion active!"
                        .to_string();
            } else {
                // Sync static ocean plane back to water buffer cleanly
                self.sim.upload_from_world(&gpu.queue, &self.world, false);
                self.ui_state.status_message =
                    "Fast Non-Physics Procedural Mode active (instant sculpting & region stamps)."
                        .to_string();
            }
        }

        if actions.step_wind_burst > 0 {
            let mut wind_phys = self.physics.clone();
            wind_phys.physics_enabled = true;
            wind_phys.enable_hydraulic_erosion = false;
            wind_phys.enable_thermal_erosion = false;
            wind_phys.enable_wind_erosion = true;
            wind_phys.rain_rate = 0.0;
            self.sim.step(
                &gpu.device,
                &gpu.queue,
                &self.world,
                &wind_phys,
                &self.region,
                actions.step_wind_burst,
            );
            let r_mask = if self.physics.simulate_region_only && self.region.active {
                Some((
                    self.region.center,
                    self.region.radius_x.max(self.region.radius_z) + 4.0,
                ))
            } else {
                None
            };
            self.sim
                .sync_to_world(&gpu.device, &gpu.queue, &mut self.world, r_mask);
            let meshes = mesh_dirty_chunks(&mut self.world);
            self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
            self.ui_state.status_message = format!(
                "Ran +{} GPU Aeolian Wind Erosion steps ({:.0}° wind)",
                actions.step_wind_burst, self.physics.wind_azimuth_deg
            );
        }

        if actions.step_physics_burst > 0 {
            let mut burst_phys = self.physics.clone();
            burst_phys.physics_enabled = true;
            if burst_phys.springs.is_empty() {
                burst_phys.springs = GpuWaterSim::auto_place_mountain_springs(&self.world);
            }
            self.sim.step(
                &gpu.device,
                &gpu.queue,
                &self.world,
                &burst_phys,
                &self.region,
                actions.step_physics_burst,
            );
            let r_mask = if self.physics.simulate_region_only && self.region.active {
                Some((
                    self.region.center,
                    self.region.radius_x.max(self.region.radius_z) + 4.0,
                ))
            } else {
                None
            };
            self.sim
                .sync_to_world(&gpu.device, &gpu.queue, &mut self.world, r_mask);
            let meshes = mesh_dirty_chunks(&mut self.world);
            self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
            self.ui_state.status_message = format!(
                "Ran +{} GPU erosion & water steps (total: {})",
                actions.step_physics_burst, self.sim.total_steps
            );
        }

        if actions.bake_physics_to_voxels {
            self.sim
                .sync_to_world(&gpu.device, &gpu.queue, &mut self.world, None);
            let meshes = mesh_dirty_chunks(&mut self.world);
            self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
            self.renderer
                .rebuild_flora(&gpu.device, &self.world, self.visual.flora_density);
            self.ui_state.status_message =
                "Baked GPU eroded surface & flow wear into 3D voxel chunks!".to_string();
        }

        if actions.regrow_biomes {
            self.world.push_undo_for_aabb(
                "Regrow Biomes",
                glam::IVec3::ZERO,
                glam::IVec3::new(
                    self.world.size_x as i32 - 1,
                    self.world.size_y as i32 - 1,
                    self.world.size_z as i32 - 1,
                ),
            );
            self.sim
                .sync_to_world(&gpu.device, &gpu.queue, &mut self.world, None);
            self.world.regrow_biomes();
            let meshes = mesh_dirty_chunks(&mut self.world);
            self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
            self.renderer
                .rebuild_flora(&gpu.device, &self.world, self.visual.flora_density);
            self.ui_state.status_message =
                "Regrew natural grass, moss, fertile soil, trees & long grass over eroded valleys!"
                    .to_string();
        }

        if actions.clipmap_toggled {
            let upd = self.clipmap.update(&self.world, &self.world_gen, cam_xz, 0);
            self.renderer.apply_clipmap_update(&gpu.device, &upd);
            self.renderer.rebuild_flora_with_clipmap(
                &gpu.device,
                &self.world,
                self.visual.flora_density,
                cam_xz,
                if self.clipmap.bounds.active {
                    Some((&self.clipmap, &self.world_gen))
                } else {
                    None
                },
            );
            self.ui_state.status_message = if self.clipmap.bounds.active {
                "Nested 1m + 4m Voxel Streaming ENABLED (256m 1m cliffs/caves + 768m 4m bridge)!".to_string()
            } else {
                "Nested 1m Voxel Streaming disabled (macro continent LOD only).".to_string()
            };
        }

        if actions.rebuild_flora {
            self.renderer.rebuild_flora_with_clipmap(
                &gpu.device,
                &self.world,
                self.visual.flora_density,
                cam_xz,
                if self.clipmap.bounds.active {
                    Some((&self.clipmap, &self.world_gen))
                } else {
                    None
                },
            );
        }

        if actions.reset_water_sim || actions.sea_level_changed {
            self.world.recompute_surface_heights();
            self.sim.upload_from_world(&gpu.queue, &self.world, false);
            if actions.sea_level_changed {
                self.renderer
                    .rebuild_flora(&gpu.device, &self.world, self.visual.flora_density);
            }
            if actions.reset_water_sim {
                self.ui_state.status_message = "Reset water & erosion state to current voxel terrain.".to_string();
            }
        }

        if actions.auto_place_springs {
            self.physics.springs = GpuWaterSim::auto_place_mountain_springs(&self.world);
            self.ui_state.status_message = format!(
                "Placed {} alpine mountain springs!",
                self.physics.springs.len()
            );
        }
        if actions.clear_springs {
            self.physics.springs.clear();
            self.ui_state.status_message = "Cleared all water springs.".to_string();
        }

        if actions.undo {
            if let Some(lbl) = self.world.undo() {
                let meshes = mesh_dirty_chunks(&mut self.world);
                self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
                self.renderer
                    .rebuild_flora(&gpu.device, &self.world, self.visual.flora_density);
                self.sim
                    .upload_from_world(&gpu.queue, &self.world, self.physics.physics_enabled);
                self.ui_state.status_message = format!("Undid: {}", lbl);
            }
        }
        if actions.redo {
            if let Some(lbl) = self.world.redo() {
                let meshes = mesh_dirty_chunks(&mut self.world);
                self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
                self.renderer
                    .rebuild_flora(&gpu.device, &self.world, self.visual.flora_density);
                self.sim
                    .upload_from_world(&gpu.queue, &self.world, self.physics.physics_enabled);
                self.ui_state.status_message = format!("Redid: {}", lbl);
            }
        }

        if actions.reset_camera {
            self.reset_camera();
        }

        if actions.export_glb {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("glTF Binary", &["glb"])
                .set_file_name("terravox_world.glb")
                .save_file()
            {
                if self.physics.physics_enabled {
                    self.sim
                        .sync_to_world(&gpu.device, &gpu.queue, &mut self.world, None);
                }
                match export_glb(
                    &self.world,
                    self.visual.palette,
                    self.ui_state.export_opts,
                    &path,
                ) {
                    Ok(stats) => {
                        self.ui_state.status_message = format!(
                            "Exported {} ({} nodes, {:.1}k tris, {:.2} MB)",
                            path.file_name().unwrap_or_default().to_string_lossy(),
                            stats.mesh_nodes,
                            stats.total_triangles as f32 / 1000.0,
                            stats.file_bytes as f32 / (1024.0 * 1024.0)
                        );
                    }
                    Err(e) => {
                        self.ui_state.status_message = format!("GLB export error: {}", e);
                    }
                }
            }
        }

        if actions.save_project {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Terravox Project", &["terravox"])
                .set_file_name("world.terravox")
                .save_file()
            {
                match save_project(
                    &path,
                    self.resolution,
                    &self.world,
                    &self.world_gen,
                    &self.visual,
                    &self.physics,
                    &self.region,
                    &self.stamp_params,
                ) {
                    Ok(()) => {
                        self.ui_state.status_message = format!(
                            "Saved project: {}",
                            path.file_name().unwrap_or_default().to_string_lossy()
                        );
                    }
                    Err(e) => self.ui_state.status_message = format!("Save error: {}", e),
                }
            }
        }

        if actions.load_project {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Terravox Project", &["terravox"])
                .pick_file()
            {
                match load_project(&path) {
                    Ok((proj, loaded_world)) => {
                        self.resolution = proj.resolution;
                        self.world = loaded_world;
                        self.world_gen = proj.world_gen;
                        self.visual = proj.visual;
                        self.physics = proj.physics;
                        self.region = proj.region;
                        self.stamp_params = proj.stamp;
                        self.sim = GpuWaterSim::new(
                            &gpu.device,
                            self.world.size_x as u32,
                            self.world.size_z as u32,
                        );
                        self.renderer
                            .rebuild_for_world(&gpu.device, &self.world, &self.sim);
                        let meshes = mesh_dirty_chunks(&mut self.world);
                        self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
                        self.sim
                            .upload_from_world(&gpu.queue, &self.world, self.physics.physics_enabled);
                        self.reset_camera();
                        self.ui_state.status_message = format!(
                            "Loaded project: {}",
                            path.file_name().unwrap_or_default().to_string_lossy()
                        );
                    }
                    Err(e) => self.ui_state.status_message = format!("Load error: {}", e),
                }
            }
        }

        if actions.save_screenshot {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("PNG Image", &["png"])
                .set_file_name("terravox_render.png")
                .save_file()
            {
                match self.renderer.render_to_png(
                    &gpu.device,
                    &gpu.queue,
                    &path,
                    &self.camera,
                    &self.world,
                    &self.visual,
                    &self.region,
                    &self.physics.springs,
                    elapsed,
                ) {
                    Ok(()) => {
                        self.ui_state.status_message = format!(
                            "Saved screenshot: {}",
                            path.file_name().unwrap_or_default().to_string_lossy()
                        );
                    }
                    Err(e) => self.ui_state.status_message = format!("Screenshot error: {}", e),
                }
            }
        }

        // Acquire swapchain frame & render 3D scene + egui overlay
        let frame = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(e) => {
                log::warn!("Surface acquire error: {:?}", e);
                return;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Main Frame Encoder"),
            });

        let scale = self.world.voxel_scale;
        let sculpt_in_1m = self.clipmap.bounds.active
            && self.hover_hit.map_or(false, |h| {
                (h.x - self.clipmap.bounds.center_x)
                    .abs()
                    .max((h.z - self.clipmap.bounds.center_z).abs())
                    < self.clipmap.bounds.ring0_half - 2.0
            });
        let cursor_ring = match (self.hover_hit, self.ui_state.tool) {
            (Some(hit), InteractionTool::Sculpt) => {
                let r_m = if sculpt_in_1m {
                    self.ui_state.brush_radius
                } else {
                    self.ui_state.brush_radius * scale
                };
                [hit.x, hit.y, hit.z, r_m]
            }
            (Some(hit), InteractionTool::PlaceSpring) => {
                [hit.x, hit.y, hit.z, self.physics.spring_radius * scale]
            }
            (Some(hit), InteractionTool::RegionSelect) => [hit.x, hit.y, hit.z, 2.2 * scale],
            _ => [0.0; 4],
        };

        self.renderer.render(
            &mut encoder,
            &gpu.queue,
            &view,
            &self.camera,
            &self.world,
            &self.visual,
            &self.region,
            cursor_ring,
            &self.physics.springs,
            elapsed,
        );

        // Render egui HUD on top of the tone-mapped 3D scene
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.config.width, gpu.config.height],
            pixels_per_point: gpu.window.scale_factor() as f32,
        };
        let tris = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }
        gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut rpass_static, &tris, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        gpu.queue.submit(Some(encoder.finish()));
        frame.present();
    }

    fn update_hover_raycast(&mut self, viewport: Vec2) {
        let (ro, rd) = self.camera.screen_to_ray(self.cursor_px, viewport);
        let max_d = ((self.world.size_x.max(self.world.size_z) as f32) * self.world.voxel_scale * 4.5)
            .max(1800.0);
        self.hover_hit = self
            .clipmap
            .raycast_nested(&self.world, &self.world_gen, ro, rd, max_d)
            .or_else(|| self.world.raycast(ro, rd, max_d).map(|h| h.pos));
    }

    fn handle_left_pointer_action(&mut self, gpu: &GpuState, is_initial_click: bool) {
        let vp = Vec2::new(gpu.config.width as f32, gpu.config.height as f32);
        let (ro, rd) = self.camera.screen_to_ray(self.cursor_px, vp);
        let max_d = ((self.world.size_x.max(self.world.size_z) as f32) * self.world.voxel_scale * 4.5)
            .max(1800.0);
        let hit = self
            .clipmap
            .raycast_nested(&self.world, &self.world_gen, ro, rd, max_d)
            .or_else(|| self.world.raycast(ro, rd, max_d).map(|h| h.pos));
        self.hover_hit = hit;

        let Some(p_world) = hit else {
            return;
        };
        // Convert world-meter ray hit -> voxel grid coordinates for editing & GPU sim!
        let p = p_world / self.world.voxel_scale;

        match self.ui_state.tool {
            InteractionTool::RegionSelect => {
                if is_initial_click {
                    self.region_drag_anchor = Some(p);
                    self.region.center = p;
                    self.region.active = true;
                } else if let Some(anchor) = self.region_drag_anchor {
                    let dx = (p.x - anchor.x).abs();
                    let dz = (p.z - anchor.z).abs();
                    let r = (dx * dx + dz * dz).sqrt().clamp(12.0, 120.0);
                    if self.region.shape == crate::voxel::generator::RegionShape::Box {
                        self.region.radius_x = dx.clamp(10.0, 120.0);
                        self.region.radius_z = dz.clamp(10.0, 120.0);
                    } else {
                        self.region.radius_x = r;
                        self.region.radius_z = r;
                    }
                }
            }
            InteractionTool::Sculpt => {
                // On multi-km worlds inside Ring-0 (256x256m), sculpt TRUE 1-METER 3D voxels & caves directly!
                let in_ring0 = self.clipmap.bounds.active
                    && (p_world.x - self.clipmap.bounds.center_x)
                        .abs()
                        .max((p_world.z - self.clipmap.bounds.center_z).abs())
                        < self.clipmap.bounds.ring0_half - 2.0;
                if in_ring0 {
                    let upd = self.clipmap.apply_sculpt_1m(
                        &self.world,
                        &self.world_gen,
                        self.ui_state.brush,
                        p_world,
                        self.ui_state.brush_radius,
                        self.ui_state.brush_strength,
                    );
                    self.renderer.apply_clipmap_update(&gpu.device, &upd);
                    if is_initial_click {
                        self.ui_state.status_message = format!(
                            "1-Meter Voxel Sculpt ({}) on {:.1}km world ({} edited 1m chunks)",
                            self.ui_state.brush.name(),
                            self.resolution.size_km(),
                            self.clipmap.sculpt_edit_chunks()
                        );
                    }
                } else {
                    if is_initial_click {
                        self.sculpt_flatten_y = p.y;
                        let r = self.ui_state.brush_radius + 24.0;
                        let min_v = IVec3::new(
                            (p.x - r) as i32,
                            0,
                            (p.z - r) as i32,
                        );
                        let max_v = IVec3::new(
                            (p.x + r) as i32,
                            self.world.size_y as i32 - 1,
                            (p.z + r) as i32,
                        );
                        self.world.push_undo_for_aabb(
                            format!("Sculpt: {}", self.ui_state.brush.name()),
                            min_v,
                            max_v,
                        );
                        self.sculpt_stroke_active = true;
                    }
                    apply_sculpt_brush(
                        &mut self.world,
                        self.ui_state.brush,
                        p,
                        self.ui_state.brush_radius,
                        self.ui_state.brush_strength,
                        self.ui_state.paint_mat,
                        self.sculpt_flatten_y,
                    );
                    let meshes = mesh_dirty_chunks(&mut self.world);
                    self.renderer.upload_chunk_meshes(&gpu.device, &meshes);
                }
            }
            InteractionTool::PlaceSpring => {
                if is_initial_click {
                    if self.physics.springs.len() >= 16 {
                        self.physics.springs.remove(0);
                    }
                    self.physics.springs.push(WaterSpring {
                        x: p.x,
                        z: p.z,
                        radius: self.physics.spring_radius,
                        rate: self.physics.spring_flow_rate,
                    });
                    if !self.physics.physics_enabled {
                        self.physics.physics_enabled = true;
                        self.physics.running = true;
                        self.sim.upload_from_world(&gpu.queue, &self.world, false);
                    }
                    let mode_tag = if self.physics.flow_only_no_erosion {
                        "Flow-Only (No Terrain Erosion — fills lakes, streams & waterfalls)"
                    } else {
                        "Hydraulic Erosion Active"
                    };
                    self.ui_state.status_message = format!(
                        "Spawned water source at ({:.0}m, {:.0}m) — {}!",
                        p_world.x, p_world.z, mode_tag
                    );
                }
            }
            InteractionTool::OrbitOnly => {}
        }
    }
}

struct StartupLoader {
    stage: usize,
    /// Render the stage label for 1 frame before blocking on its work so the user always sees live progress!
    presented_stage: bool,
    gpu_name: String,
    start_time: Instant,
    resolution: WorldResolution,
    world: Option<VoxelWorld>,
    world_gen: WorldGenParams,
    initial_meshes: Vec<crate::voxel::mesher::ChunkMeshData>,
    sim: Option<GpuWaterSim>,
    renderer: Option<SceneRenderer>,
}

impl StartupLoader {
    fn new(gpu_name: String) -> Self {
        Self {
            stage: 0,
            presented_stage: false,
            gpu_name,
            start_time: Instant::now(),
            resolution: WorldResolution::Region384,
            world: None,
            world_gen: WorldGenParams::default(),
            initial_meshes: Vec::new(),
            sim: None,
            renderer: None,
        }
    }

    fn stage_info(&self) -> (f32, &'static str) {
        match self.stage {
            0 => (0.14, "Generating 16.5M-voxel regional world (384×112×384)..."),
            1 => (0.34, "Meshing smooth Surface Nets chunks (Rayon parallel)..."),
            2 => (0.52, "Compiling GPU shallow-water, hydraulic & wind compute shaders..."),
            3 => (0.72, "Synthesizing 512px PBR Material & Botanical Leaf Texture Arrays..."),
            4 => (0.90, "Scattering 100k+ swaying 3D grass, wildflowers & 10-species forests..."),
            _ => (1.00, "Launching Terravox Studio..."),
        }
    }

    fn render_loading_screen(&self, gpu: &mut GpuState) {
        let frame = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(_) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let (progress, label) = self.stage_info();
        let elapsed = self.start_time.elapsed().as_secs_f32();
        let raw_input = gpu.egui_winit.take_egui_input(&gpu.window);

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            let mut style = (*ctx.style()).clone();
            style.visuals = egui::Visuals::dark();
            ctx.set_style(style);

            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(10, 14, 22)))
                .show(ctx, |ui| {
                    let avail = ui.available_size();
                    ui.add_space((avail.y * 0.28).max(40.0));
                    ui.vertical_centered(|ui| {
                        ui.label(
                            egui::RichText::new("TERRAVOX STUDIO")
                                .strong()
                                .size(34.0)
                                .color(egui::Color32::from_rgb(76, 226, 244)),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "Version {}  •  {}",
                                APP_VERSION, self.gpu_name
                            ))
                            .size(13.0)
                            .color(egui::Color32::from_rgb(148, 168, 188)),
                        );

                        ui.add_space(28.0);
                        egui::Frame::NONE
                            .fill(egui::Color32::from_rgb(18, 25, 38))
                            .stroke(egui::Stroke::new(
                                1.0_f32,
                                egui::Color32::from_rgba_unmultiplied(76, 226, 244, 55),
                            ))
                            .corner_radius(egui::CornerRadius::same(12))
                            .inner_margin(egui::Margin::same(22))
                            .show(ui, |ui| {
                                ui.set_width(500.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(label)
                                            .size(13.5)
                                            .color(egui::Color32::from_rgb(232, 242, 248)),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{:.0}%",
                                                    progress * 100.0
                                                ))
                                                .strong()
                                                .size(13.5)
                                                .color(egui::Color32::from_rgb(76, 226, 244)),
                                            );
                                        },
                                    );
                                });
                                ui.add_space(10.0);
                                ui.add(
                                    egui::ProgressBar::new(progress)
                                        .desired_width(500.0)
                                        .desired_height(12.0)
                                        .fill(egui::Color32::from_rgb(38, 198, 222))
                                        .animate(true),
                                );

                                ui.add_space(14.0);
                                let steps = [
                                    "1. Generate 384×112×384 3D Voxel SDF Region",
                                    "2. Mesh Smooth Surface Nets Chunks",
                                    "3. Compile GPU Water, Hydraulic & Wind Compute Pipelines",
                                    "4. Synthesize 512px PBR Materials, Botanical Sprigs & Shaders",
                                    "5. Scatter 100k+ Swaying Grass, Foliage & 10-Species Forests",
                                ];
                                for (idx, text) in steps.iter().enumerate() {
                                    let (prefix, col) = if idx < self.stage {
                                        ("[OK]", egui::Color32::from_rgb(80, 232, 162))
                                    } else if idx == self.stage {
                                        ("[..]", egui::Color32::from_rgb(76, 226, 244))
                                    } else {
                                        ("[  ]", egui::Color32::from_rgb(95, 110, 128))
                                    };
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(prefix).monospace().size(12.0).color(col),
                                        );
                                        ui.label(
                                            egui::RichText::new(*text).size(12.0).color(col),
                                        );
                                    });
                                }

                                ui.add_space(10.0);
                                ui.label(
                                    egui::RichText::new(format!("Elapsed: {:.1}s", elapsed))
                                        .size(11.5)
                                        .color(egui::Color32::from_rgb(115, 132, 150)),
                                );
                            });
                    });
                });
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Loading Screen Encoder"),
            });
        let tris = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.config.width, gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        for (id, img_delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, img_delta);
        }
        gpu.egui_renderer
            .update_buffers(&gpu.device, &gpu.queue, &mut encoder, &tris, &screen_desc);
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Loading Screen Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.04,
                            g: 0.055,
                            b: 0.086,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut rpass_static, &tris, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }
        gpu.queue.submit(Some(encoder.finish()));
        frame.present();
    }

    fn advance(&mut self, gpu: &GpuState) -> Option<StudioEngine> {
        match self.stage {
            0 => {
                let mut world = VoxelWorld::new(self.resolution);
                generate_world(&mut world, &self.world_gen);
                self.world = Some(world);
                self.stage = 1;
                self.presented_stage = false;
                None
            }
            1 => {
                if let Some(world) = self.world.as_mut() {
                    self.initial_meshes = mesh_dirty_chunks(world);
                }
                self.stage = 2;
                self.presented_stage = false;
                None
            }
            2 => {
                let world = self.world.as_ref().unwrap();
                let mut sim = GpuWaterSim::new(&gpu.device, world.size_x as u32, world.size_z as u32);
                sim.upload_from_world(&gpu.queue, world, true);
                self.sim = Some(sim);
                self.stage = 3;
                self.presented_stage = false;
                None
            }
            3 => {
                let world = self.world.as_ref().unwrap();
                let sim = self.sim.as_ref().unwrap();
                let mut renderer = SceneRenderer::new_without_flora(
                    &gpu.device,
                    &gpu.queue,
                    gpu.config.format,
                    gpu.config.width,
                    gpu.config.height,
                    world,
                    sim,
                );
                renderer.upload_chunk_meshes(&gpu.device, &self.initial_meshes);
                self.initial_meshes.clear();
                self.renderer = Some(renderer);
                self.stage = 4;
                self.presented_stage = false;
                None
            }
            4 => {
                let world = self.world.take().unwrap();
                let sim = self.sim.take().unwrap();
                let mut renderer = self.renderer.take().unwrap();
                renderer.rebuild_flora(&gpu.device, &world, 1.0);
                self.stage = 5;
                log::info!(
                    "Terravox Studio v{} loaded in {:.2}s",
                    APP_VERSION,
                    self.start_time.elapsed().as_secs_f32()
                );
                Some(StudioEngine::from_loaded(
                    self.resolution,
                    world,
                    self.world_gen.clone(),
                    sim,
                    renderer,
                    gpu.config.width,
                    gpu.config.height,
                ))
            }
            _ => None,
        }
    }
}

#[derive(Default)]
struct TerravoxApp {
    gpu: Option<GpuState>,
    loader: Option<StartupLoader>,
    engine: Option<StudioEngine>,
}

impl ApplicationHandler for TerravoxApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let title = format!(
            "Terravox Studio v{} — Procedural Voxel Terrain, Water & 3D Flora",
            APP_VERSION
        );
        let attrs = Window::default_attributes()
            .with_title(title)
            .with_inner_size(PhysicalSize::new(1480, 900));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12),
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create wgpu surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("Failed to find GPU adapter");

        let gpu_name = adapter.get_info().name.clone();
        log::info!("Using GPU: {:?}", gpu_name);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("Terravox Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))
        .expect("Failed to request GPU device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let egui_ctx = egui::Context::default();
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        self.gpu = Some(GpuState {
            window,
            surface,
            device,
            queue,
            config,
            egui_ctx,
            egui_winit,
            egui_renderer,
        });
        self.loader = Some(StartupLoader::new(gpu_name));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        // While loading, keep window responsive, handle resize/close, and render live progress screen!
        if self.engine.is_none() {
            match event {
                WindowEvent::CloseRequested => {
                    event_loop.exit();
                }
                WindowEvent::Resized(new_size) => {
                    if new_size.width > 0 && new_size.height > 0 {
                        gpu.config.width = new_size.width;
                        gpu.config.height = new_size.height;
                        gpu.surface.configure(&gpu.device, &gpu.config);
                    }
                }
                WindowEvent::RedrawRequested => {
                    if let Some(loader) = self.loader.as_mut() {
                        if !loader.presented_stage {
                            loader.render_loading_screen(gpu);
                            loader.presented_stage = true;
                        } else {
                            if let Some(engine) = loader.advance(gpu) {
                                self.engine = Some(engine);
                                self.loader = None;
                            } else {
                                loader.render_loading_screen(gpu);
                                loader.presented_stage = true;
                            }
                        }
                        gpu.window.request_redraw();
                    }
                }
                _ => {}
            }
            return;
        }

        let Some(engine) = self.engine.as_mut() else {
            return;
        };

        let egui_resp = gpu.egui_winit.on_window_event(&gpu.window, &event);
        let egui_wants_pointer = egui_resp.consumed || gpu.egui_ctx.is_pointer_over_area();
        let egui_wants_kb = gpu.egui_ctx.wants_keyboard_input();

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                    engine
                        .renderer
                        .resize(&gpu.device, new_size.width, new_size.height, &engine.sim);
                    engine.camera.aspect = new_size.width as f32 / new_size.height as f32;
                }
            }
            WindowEvent::ModifiersChanged(m) => {
                engine.modifiers = m.state();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if !egui_wants_kb {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        match event.state {
                            ElementState::Pressed => {
                                engine.keys_down.insert(code);
                                if code == KeyCode::KeyR && !event.repeat {
                                    engine.regenerate_region(&gpu.device, &gpu.queue, false);
                                } else if code == KeyCode::Space && !event.repeat {
                                    if engine.physics.physics_enabled {
                                        engine.physics.running = !engine.physics.running;
                                    }
                                } else if code == KeyCode::KeyZ
                                    && engine.modifiers.control_key()
                                    && !event.repeat
                                {
                                    if let Some(lbl) = engine.world.undo() {
                                        let meshes = mesh_dirty_chunks(&mut engine.world);
                                        engine.renderer.upload_chunk_meshes(&gpu.device, &meshes);
                                        engine.sim.upload_from_world(
                                            &gpu.queue,
                                            &engine.world,
                                            engine.physics.physics_enabled,
                                        );
                                        engine.ui_state.status_message = format!("Undid: {}", lbl);
                                    }
                                } else if code == KeyCode::KeyY
                                    && engine.modifiers.control_key()
                                    && !event.repeat
                                {
                                    if let Some(lbl) = engine.world.redo() {
                                        let meshes = mesh_dirty_chunks(&mut engine.world);
                                        engine.renderer.upload_chunk_meshes(&gpu.device, &meshes);
                                        engine.sim.upload_from_world(
                                            &gpu.queue,
                                            &engine.world,
                                            engine.physics.physics_enabled,
                                        );
                                        engine.ui_state.status_message = format!("Redid: {}", lbl);
                                    }
                                }
                            }
                            ElementState::Released => {
                                engine.keys_down.remove(&code);
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        if pressed && !egui_wants_pointer {
                            engine.left_down = true;
                            engine.handle_left_pointer_action(gpu, true);
                        } else if !pressed {
                            if engine.sculpt_stroke_active {
                                engine.sculpt_stroke_active = false;
                                engine.sim.upload_from_world(
                                    &gpu.queue,
                                    &engine.world,
                                    engine.physics.physics_enabled,
                                );
                            }
                            engine.region_drag_anchor = None;
                            engine.left_down = false;
                        }
                    }
                    MouseButton::Right => {
                        engine.right_down = pressed && !egui_wants_pointer;
                    }
                    MouseButton::Middle => {
                        engine.middle_down = pressed && !egui_wants_pointer;
                    }
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cur = Vec2::new(position.x as f32, position.y as f32);
                let delta = cur - engine.last_cursor_px;
                engine.cursor_px = cur;
                engine.last_cursor_px = cur;

                if engine.right_down {
                    if engine.modifiers.shift_key() {
                        engine.camera.pan(delta.x, delta.y);
                    } else {
                        engine.camera.orbit(delta.x, delta.y);
                    }
                } else if engine.middle_down {
                    engine.camera.pan(delta.x, delta.y);
                } else if engine.left_down && !egui_wants_pointer {
                    if engine.ui_state.tool == InteractionTool::OrbitOnly {
                        engine.camera.orbit(delta.x, delta.y);
                    } else {
                        engine.handle_left_pointer_action(gpu, false);
                    }
                } else if !egui_wants_pointer {
                    let vp = Vec2::new(gpu.config.width as f32, gpu.config.height as f32);
                    engine.update_hover_raycast(vp);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !egui_wants_pointer {
                    let scroll = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.04,
                    };
                    let world_extent =
                        (engine.world.size_x.max(engine.world.size_z) as f32) * engine.world.voxel_scale;
                    engine.camera.zoom_clamped(scroll, (world_extent * 1.45).max(1600.0));
                }
            }
            WindowEvent::RedrawRequested => {
                engine.update_and_render(gpu);
                gpu.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}

/// Headless GPU verification mode: renders 3 showcases + exports a valid GLB file!
fn run_headless_verification(out_dir: &PathBuf) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let width = 1280u32;
    let height = 720u32;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No GPU adapter found".to_string())?;

    println!("Headless GPU: {}", adapter.get_info().name);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("Headless Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| e.to_string())?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut world = VoxelWorld::new(WorldResolution::Region384);
    let world_gen = WorldGenParams::default();

    let t0 = Instant::now();
    generate_world(&mut world, &world_gen);
    let gen_ms = t0.elapsed().as_secs_f32() * 1000.0;

    let mut sim = GpuWaterSim::new(&device, world.size_x as u32, world.size_z as u32);
    sim.upload_from_world(&queue, &world, true);

    let mut renderer = SceneRenderer::new(&device, &queue, format, width, height, &world, &sim);
    let t1 = Instant::now();
    let meshes = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &meshes);
    let mesh_ms = t1.elapsed().as_secs_f32() * 1000.0;
    println!(
        "World 256x96x256 generated in {:.1} ms, Surface Nets meshed in {:.1} ms ({} tris)",
        gen_ms, mesh_ms, renderer.total_triangles
    );

    let visual = VisualParams::default();
    let mut camera = Camera::new(world.center_world(), width as f32 / height as f32);
    camera.yaw = 0.56;
    camera.pitch = 0.44;
    camera.distance = 220.0;

    let mut region = RegionSelection::default();
    region.active = false;

    // 1. Non-physics procedural Alpine Fjord & Stone Arch
    let p1 = out_dir.join("01_procedural_fjord.png");
    renderer.render_to_png(&device, &queue, &p1, &camera, &world, &visual, &region, &[], 1.8)?;
    println!("Saved {}", p1.display());

    // Ultra close-up material & shoreline verification at 100% Detail!
    let mut vis_hi = visual.clone();
    vis_hi.detail = 1.0;

    // Close-up A: Steep cliff rock face at 100% detail
    let mut rock_pt = Vec3::new(140.0, 42.0, 120.0);
    let mut best_rock = 0.0f32;
    for z in (30..world.size_z - 30).step_by(3) {
        for x in (30..world.size_x - 30).step_by(3) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if h > world.sea_level + 10.0 && h < world.snow_line + 4.0 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let s = (hx * hx + hz * hz).sqrt();
                if s > best_rock {
                    best_rock = s;
                    rock_pt = Vec3::new(x as f32, h, z as f32);
                }
            }
        }
    }
    let mut c_rock = camera.clone();
    c_rock.target = rock_pt;
    c_rock.yaw = 0.4;
    c_rock.pitch = 0.35;
    c_rock.distance = 22.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("verify_closeup_rock.png"), &c_rock, &world, &vis_hi, &region, &[], 2.0)?;

    // Close-up B: Meadow grass at 100% detail
    let mut grass_pt = Vec3::new(128.0, world.sea_level + 12.0, 145.0);
    let mut best_grass = 999.0f32;
    for z in (40..world.size_z - 40).step_by(3) {
        for x in (40..world.size_x - 40).step_by(3) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if h > world.sea_level + 8.0 && h < world.snow_line - 12.0 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let s = (hx * hx + hz * hz).sqrt();
                if s < best_grass {
                    best_grass = s;
                    grass_pt = Vec3::new(x as f32, h, z as f32);
                }
            }
        }
    }
    let mut c_grass = camera.clone();
    c_grass.target = grass_pt;
    c_grass.yaw = 0.2;
    c_grass.pitch = 0.52;
    c_grass.distance = 18.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("verify_closeup_grass.png"), &c_grass, &world, &vis_hi, &region, &[], 2.4)?;

    // Close-up C: Sandy beach & organic surf waves at 100% detail
    let mut beach_pt = Vec3::new(128.0, world.sea_level, 195.0);
    let mut best_beach = 999.0f32;
    for z in (40..world.size_z - 35).step_by(2) {
        for x in (40..world.size_x - 40).step_by(2) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if (h - world.sea_level).abs() < 0.7 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let s = (hx * hx + hz * hz).sqrt();
                if s < best_beach {
                    best_beach = s;
                    beach_pt = Vec3::new(x as f32, world.sea_level, z as f32);
                }
            }
        }
    }
    let mut c_beach = camera.clone();
    c_beach.target = beach_pt;
    c_beach.yaw = 0.15;
    c_beach.pitch = 0.62;
    c_beach.distance = 22.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("verify_closeup_sand_surf.png"), &c_beach, &world, &vis_hi, &region, &[], 2.8)?;

    // Close-up D: Steep rocky coastal cliff meeting ocean (verify ZERO sawtooth water spikes!)
    let mut cliff_water_pt = beach_pt;
    let mut best_cw = 0.0f32;
    for z in (35..world.size_z - 35).step_by(2) {
        for x in (35..world.size_x - 35).step_by(2) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if (h - world.sea_level).abs() < 1.2 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let s = (hx * hx + hz * hz).sqrt();
                if s > best_cw {
                    best_cw = s;
                    cliff_water_pt = Vec3::new(x as f32, world.sea_level + 1.0, z as f32);
                }
            }
        }
    }
    let mut c_cw = camera.clone();
    c_cw.target = cliff_water_pt;
    c_cw.yaw = 0.55;
    c_cw.pitch = 0.50;
    c_cw.distance = 20.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("verify_closeup_cliff_water.png"), &c_cw, &world, &vis_hi, &region, &[], 2.8)?;

    // Close-up E: Meadow & Forest Grove showing 3D swaying long grass, wildflowers, ferns & trees!
    let mut c_forest = camera.clone();
    c_forest.target = grass_pt + Vec3::new(0.0, 2.5, 0.0);
    c_forest.yaw = 0.35;
    c_forest.pitch = 0.24;
    c_forest.distance = 28.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("verify_closeup_forest.png"), &c_forest, &world, &vis_hi, &region, &[], 2.4)?;
    println!("Saved 5 ultra-closeup material, shoreline & 3D flora verification shots!");

    // 2. Select a region & "Put a Volcano/Mountain Peak here!"
    region.active = true;
    region.center = Vec3::new(150.0, world.sea_level, 138.0);
    region.radius_x = 40.0;
    region.radius_z = 40.0;
    region.feather = 0.30;
    let stamp = RegionStampParams {
        stamp: RegionStamp::AlpineMountain,
        seed: 777,
        strength: 1.35,
        roughness: 0.65,
        overhang: 0.45,
        blend_mode: BlendMode::MaxUnion,
    };
    let t2 = Instant::now();
    apply_region_stamp(&mut world, &region, &stamp, world_gen.snow_line_ratio);
    let rmeshes = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &rmeshes);
    renderer.rebuild_flora(&device, &world, visual.flora_density);
    sim.upload_from_world(&queue, &world, false);
    println!(
        "Region Mountain regeneration + dirty chunk remesh: {:.1} ms ({} dirty chunks)",
        t2.elapsed().as_secs_f32() * 1000.0,
        rmeshes.len()
    );

    let p2 = out_dir.join("02_region_mountain_stamp.png");
    renderer.render_to_png(&device, &queue, &p2, &camera, &world, &visual, &region, &[], 3.2)?;
    println!("Saved {}", p2.display());

    // 3. GPU Physics Simulation: Rainfall + Alpine Springs + Hydraulic/Thermal Erosion + Flowing Rivers!
    region.active = false;
    let mut physics = PhysicsParams::default();
    physics.physics_enabled = true;
    physics.rain_rate = 0.065;
    physics.erosion_rate = 0.55;
    physics.springs = GpuWaterSim::auto_place_mountain_springs(&world);
    let t3 = Instant::now();
    sim.step(&device, &queue, &world, &physics, &region, 200);
    sim.sync_to_world(&device, &queue, &mut world, None);
    let emeshes = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &emeshes);
    renderer.rebuild_flora(&device, &world, visual.flora_density);
    println!(
        "200 GPU shallow-water + erosion steps + voxel sync in {:.1} ms",
        t3.elapsed().as_secs_f32() * 1000.0
    );

    let p3 = out_dir.join("03_physics_erosion_rivers.png");
    renderer.render_to_png(
        &device,
        &queue,
        &p3,
        &camera,
        &world,
        &visual,
        &region,
        &physics.springs,
        5.0,
    )?;
    println!("Saved {}", p3.display());

    // 4. Verify Binary glTF 2.0 (.glb) Export!
    let glb_path = out_dir.join("terravox_sample.glb");
    let stats = export_glb(&world, visual.palette, GlbExportOptions::default(), &glb_path)?;
    println!(
        "Exported {} ({} mesh nodes, {} tris, {:.2} MB)",
        glb_path.display(),
        stats.mesh_nodes,
        stats.total_triangles,
        stats.file_bytes as f32 / (1024.0 * 1024.0)
    );

    Ok(())
}

/// Full showcase generator: 6 high-res screenshots, 2 animated clip frame sequences, and web-ready GLB!
fn run_showcase_capture(out_dir: &PathBuf) -> Result<(), String> {
    use crate::render::palette::ColorPalette;
    use crate::voxel::generator::WorldPreset;

    let frames_orbit_dir = out_dir.join("frames_orbit");
    let frames_phys_dir = out_dir.join("frames_physics");
    let frames_wind_dir = out_dir.join("frames_wind");
    let frames_surf_dir = out_dir.join("frames_surf");
    std::fs::create_dir_all(&frames_orbit_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&frames_phys_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&frames_wind_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&frames_surf_dir).map_err(|e| e.to_string())?;

    let width = 1280u32;
    let height = 720u32;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No GPU adapter found".to_string())?;

    println!("Showcase GPU: {}", adapter.get_info().name);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("Showcase Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| e.to_string())?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut world = VoxelWorld::new(WorldResolution::Region384);
    let mut world_gen = WorldGenParams::default();
    let t0 = Instant::now();
    generate_world(&mut world, &world_gen);
    let gen_ms = t0.elapsed().as_secs_f32() * 1000.0;

    let mut sim = GpuWaterSim::new(&device, world.size_x as u32, world.size_z as u32);
    sim.upload_from_world(&queue, &world, true);

    let mut renderer = SceneRenderer::new(&device, &queue, format, width, height, &world, &sim);
    let t1 = Instant::now();
    let meshes = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &meshes);
    let mesh_ms = t1.elapsed().as_secs_f32() * 1000.0;
    println!(
        "Region 384x112x384 (16.5M voxels) generated in {:.1} ms, Surface Nets meshed in {:.1} ms ({} tris)",
        gen_ms, mesh_ms, renderer.total_triangles
    );

    let mut visual = VisualParams::default();
    visual.detail = 0.90;
    let mut camera = Camera::new(
        Vec3::new(192.0, 32.0, 185.0),
        width as f32 / height as f32,
    );
    camera.yaw = 0.36;
    camera.pitch = 0.30;
    camera.distance = 265.0;

    let mut region = RegionSelection::default();
    region.active = false;

    // Render 3-Level Detail Slider Comparison (same camera angle, varying geometry + shader fidelity!)
    let mut c_detail = camera.clone();
    c_detail.target = Vec3::new(195.0, 34.0, 170.0);
    c_detail.yaw = 0.28;
    c_detail.pitch = 0.24;
    c_detail.distance = 190.0;
    for &(d_val, fname) in &[
        (0.15f32, "detail_015_smooth.png"),
        (0.55f32, "detail_055_balanced.png"),
        (1.00f32, "detail_100_high_fidelity.png"),
    ] {
        let mut dg = WorldGenParams::default();
        dg.detail = d_val;
        generate_world(&mut world, &dg);
        let dm = mesh_dirty_chunks(&mut world);
        renderer.upload_chunk_meshes(&device, &dm);
        sim.upload_from_world(&queue, &world, true);
        visual.detail = d_val;
        renderer.render_to_png(&device, &queue, &out_dir.join(fname), &c_detail, &world, &visual, &region, &[], 2.2)?;
        println!("Rendered {} (detail={:.2})", fname, d_val);
    }

    // Regenerate Hero High-Fidelity World (detail = 0.90)
    world_gen = WorldGenParams::default();
    world_gen.detail = 0.90;
    visual.detail = 0.90;
    generate_world(&mut world, &world_gen);
    let mh = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &mh);
    sim.upload_from_world(&queue, &world, true);

    // Shot 1: Hero High-Fidelity Sweeping Coastal & Alpine Region
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("01_alpine_fjord.png"),
        &camera,
        &world,
        &visual,
        &region,
        &[],
        2.0,
    )?;
    println!("Rendered 01_alpine_fjord.png (High-Fidelity Regional)");

    // Ultra Close-Up 1: Shoreline Surf, Breaking Waves, Lacy Cellular Foam & 3D Wet Pebbles!
    // Find an exact beachfront point where surface_height crosses sea_level cleanly
    let mut shore_pt = Vec3::new(260.0, world.sea_level, 290.0);
    'find_shore: for z in (235..340).step_by(2) {
        for x in (220..315).step_by(2) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if (h - world.sea_level).abs() < 0.6 {
                shore_pt = Vec3::new(x as f32, world.sea_level + 0.5, z as f32);
                break 'find_shore;
            }
        }
    }
    let mut c_shore = Camera::new(shore_pt, width as f32 / height as f32);
    c_shore.yaw = 0.25;
    c_shore.pitch = 0.36;
    c_shore.distance = 28.0;
    let mut vis_surf = visual.clone();
    vis_surf.detail = 1.0;
    vis_surf.wave_height = 0.34;
    vis_surf.sun_azimuth_deg = 32.0;
    vis_surf.sun_elevation_deg = 26.0;
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("closeup_shoreline_surf.png"),
        &c_shore,
        &world,
        &vis_surf,
        &region,
        &[],
        2.4,
    )?;
    println!("Rendered closeup_shoreline_surf.png at {:?}", shore_pt);

    // Clip 4: 90-frame (3s @ 30fps) Close-Up Animated Surf, Breaking Rollers & Lacy Swash Foam!
    for f in 0..90u32 {
        let mut cs = c_shore.clone();
        cs.yaw = 0.16 + (f as f32 / 90.0) * 0.28;
        cs.pitch = 0.32 + (f as f32 / 90.0 * std::f32::consts::PI).sin() * 0.05;
        let fp = frames_surf_dir.join(format!("frame_{:04}.png", f));
        renderer.render_to_png(
            &device,
            &queue,
            &fp,
            &cs,
            &world,
            &vis_surf,
            &region,
            &[],
            f as f32 * 0.045,
        )?;
    }
    println!("Rendered 90 close-up surf wave frames");

    // Ultra Close-Up 2: Steep Rocky Cliff + Meadow Hillside showing true 3D Triplanar POM & Micro-Self-Shadowing!
    let mut cliff_pt = Vec3::new(190.0, 52.0, 120.0);
    let mut best_slope = 0.0f32;
    for z in (65..185).step_by(3) {
        for x in (110..270).step_by(3) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if h > world.sea_level + 14.0 && h < world.snow_line + 8.0 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let sl = (hx * hx + hz * hz).sqrt();
                if sl > best_slope {
                    best_slope = sl;
                    cliff_pt = Vec3::new(x as f32, h, z as f32);
                }
            }
        }
    }
    let mut c_cliff = Camera::new(cliff_pt, width as f32 / height as f32);
    c_cliff.yaw = 0.35;
    c_cliff.pitch = 0.24;
    c_cliff.distance = 32.0;
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("closeup_cliff_pom.png"),
        &c_cliff,
        &world,
        &vis_surf,
        &region,
        &[],
        2.0,
    )?;
    println!("Rendered closeup_cliff_pom.png at {:?}", cliff_pt);

    // Ultra Close-Up 3: High-Detail 3D Forest, Swaying Long Grass, Wildflowers & Woodland Ferns!
    let mut meadow_pt = Vec3::new(225.0, world.sea_level + 12.0, 215.0);
    let mut best_meadow = 999.0f32;
    for z in (120..260).step_by(4) {
        for x in (110..275).step_by(4) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if h > world.sea_level + 8.0 && h < world.snow_line - 12.0 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let sl = (hx * hx + hz * hz).sqrt();
                if sl < best_meadow {
                    best_meadow = sl;
                    meadow_pt = Vec3::new(x as f32, h + 2.2, z as f32);
                }
            }
        }
    }
    let mut c_forest = Camera::new(meadow_pt, width as f32 / height as f32);
    c_forest.yaw = 0.42;
    c_forest.pitch = 0.22;
    c_forest.distance = 26.0;
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("closeup_forest_flora.png"),
        &c_forest,
        &world,
        &vis_surf,
        &region,
        &[],
        2.6,
    )?;
    println!("Rendered closeup_forest_flora.png at {:?}", meadow_pt);

    // Clip 1: 120-frame (4s @ 30fps) sweeping aerial showcase flyover across bay, stone arch, highland lake & alpine peaks!
    for f in 0..120u32 {
        let t = f as f32 / 120.0;
        let angle = t * std::f32::consts::TAU;
        let mut c = camera.clone();
        c.target = Vec3::new(192.0 + angle.sin() * 18.0, 32.0, 188.0 + angle.cos() * 12.0);
        c.yaw = 0.36 + t * std::f32::consts::TAU;
        c.pitch = 0.28 + angle.sin() * 0.06;
        c.distance = 258.0 + (angle * 2.0).cos() * 18.0;
        let fp = frames_orbit_dir.join(format!("frame_{:04}.png", f));
        renderer.render_to_png(&device, &queue, &fp, &c, &world, &visual, &region, &[], f as f32 * 0.05)?;
    }
    println!("Rendered 120 regional flyover frames");

    // Shot 2 & Clip 2: Region Mountain Regeneration right in the central meadow valley -> GPU Physics Erosion & Rivers!
    region.active = true;
    region.center = Vec3::new(242.0, world.sea_level, 178.0);
    region.radius_x = 58.0;
    region.radius_z = 58.0;
    region.feather = 0.36;

    for f in 0..24u32 {
        let mut c = camera.clone();
        c.yaw = 0.30 + (f as f32 / 150.0) * 0.42;
        c.pitch = 0.31;
        c.distance = 255.0;
        let fp = frames_phys_dir.join(format!("frame_{:04}.png", f));
        renderer.render_to_png(&device, &queue, &fp, &c, &world, &visual, &region, &[], f as f32 * 0.06)?;
    }

    let stamp = RegionStampParams {
        stamp: RegionStamp::AlpineMountain,
        seed: 777,
        strength: 1.25,
        roughness: 0.56,
        overhang: 0.30,
        blend_mode: BlendMode::AddRaise,
    };
    let t_stamp = Instant::now();
    apply_region_stamp(&mut world, &region, &stamp, world_gen.snow_line_ratio);
    let rmeshes = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &rmeshes);
    renderer.rebuild_flora(&device, &world, visual.flora_density);
    sim.upload_from_world(&queue, &world, true);
    println!(
        "Region Mountain regeneration + dirty remesh: {:.1} ms ({} dirty chunks)",
        t_stamp.elapsed().as_secs_f32() * 1000.0,
        rmeshes.len()
    );

    let mut c_stamp = camera.clone();
    c_stamp.yaw = 0.38;
    c_stamp.pitch = 0.31;
    c_stamp.distance = 255.0;
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("02_region_mountain.png"),
        &c_stamp,
        &world,
        &visual,
        &region,
        &[],
        3.0,
    )?;
    println!("Rendered 02_region_mountain.png");

    for f in 24..48u32 {
        let mut c = camera.clone();
        c.yaw = 0.30 + (f as f32 / 150.0) * 0.42;
        c.pitch = 0.31;
        c.distance = 255.0;
        let fp = frames_phys_dir.join(format!("frame_{:04}.png", f));
        renderer.render_to_png(&device, &queue, &fp, &c, &world, &visual, &region, &[], f as f32 * 0.06)?;
    }

    // Frames 48..150: Activate GPU Physics (Rain + Mountain Springs + Balanced Hydraulic & Thermal Erosion)!
    region.active = false;
    let mut physics = PhysicsParams::default();
    physics.physics_enabled = true;
    physics.rain_rate = 0.024;
    physics.erosion_rate = 0.20;
    physics.deposition_rate = 0.38;
    physics.thermal_rate = 0.24;
    physics.springs = GpuWaterSim::auto_place_mountain_springs(&world);

    for f in 48..150u32 {
        sim.step(&device, &queue, &world, &physics, &region, 2);
        if (f - 48) % 6 == 0 {
            sim.sync_to_world(&device, &queue, &mut world, None);
            let em = mesh_dirty_chunks(&mut world);
            renderer.upload_chunk_meshes(&device, &em);
        }
        let mut c = camera.clone();
        c.yaw = 0.30 + (f as f32 / 150.0) * 0.42;
        c.pitch = 0.31 + ((f - 48) as f32 / 102.0) * 0.05;
        c.distance = 255.0 - ((f - 48) as f32 / 102.0) * 20.0;
        let fp = frames_phys_dir.join(format!("frame_{:04}.png", f));
        renderer.render_to_png(
            &device,
            &queue,
            &fp,
            &c,
            &world,
            &visual,
            &region,
            &physics.springs,
            f as f32 * 0.06,
        )?;
    }
    sim.sync_to_world(&device, &queue, &mut world, None);
    let em = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &em);

    let mut c_phys = camera.clone();
    c_phys.yaw = 0.62;
    c_phys.pitch = 0.34;
    c_phys.distance = 235.0;
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("03_physics_erosion_rivers.png"),
        &c_phys,
        &world,
        &visual,
        &region,
        &physics.springs,
        9.0,
    )?;
    println!("Rendered 03_physics_erosion_rivers.png + 150 physics frames");

    // Shot 4: Close-up Golden-Hour Water Reflections, Coastal Bay & Snow-Capped Alpine Horizon!
    world_gen = WorldGenParams::default();
    generate_world(&mut world, &world_gen);
    let m_close = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &m_close);
    renderer.rebuild_flora(&device, &world, visual.flora_density);
    sim.upload_from_world(&queue, &world, true);
    visual = VisualParams::default();
    visual.sun_azimuth_deg = 24.0;
    visual.sun_elevation_deg = 18.0;
    let mut c_cove = camera.clone();
    c_cove.target = Vec3::new(192.0, 28.0, 175.0);
    c_cove.yaw = 0.14;
    c_cove.pitch = 0.16;
    c_cove.distance = 225.0;
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("04_coastal_arch_water.png"),
        &c_cove,
        &world,
        &visual,
        &region,
        &[],
        3.6,
    )?;
    println!("Rendered 04_coastal_arch_water.png (Golden-Hour Water Reflections & Alpine Bay)");

    // Shot 5 + Clip 3: GPU Aeolian Wind Erosion Timelapse on Stratified Red Canyon!
    world_gen = WorldGenParams {
        preset: WorldPreset::CanyonHighlands,
        seed: 2048,
        mountain_height: 1.22,
        detail: 0.92,
        terrace_strength: 0.54,
        overhang_strength: 0.38,
        sea_level_ratio: 0.25,
        snow_line_ratio: 0.99,
        ..Default::default()
    };
    generate_world(&mut world, &world_gen);
    let m5 = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &m5);
    renderer.rebuild_flora(&device, &world, 0.28);
    sim.upload_from_world(&queue, &world, true);
    visual.palette = ColorPalette::RedCanyon;
    visual.detail = 0.92;
    visual.sun_azimuth_deg = 28.0;
    visual.sun_elevation_deg = 21.0;
    visual.wind_azimuth_deg = 32.0;
    camera.target = Vec3::new(192.0, 38.0, 192.0);
    camera.yaw = 0.65;
    camera.pitch = 0.38;
    camera.distance = 255.0;

    let mut wind_phys = PhysicsParams::default();
    wind_phys.physics_enabled = true;
    wind_phys.enable_hydraulic_erosion = false;
    wind_phys.enable_thermal_erosion = true;
    wind_phys.enable_wind_erosion = true;
    wind_phys.rain_rate = 0.0;
    wind_phys.thermal_rate = 0.14;
    wind_phys.wind_azimuth_deg = 32.0;
    wind_phys.wind_strength = 1.65;
    wind_phys.wind_erosion_rate = 0.65;
    wind_phys.wind_deposition_rate = 0.72;

    for f in 0..105u32 {
        if f >= 12 {
            sim.step(&device, &queue, &world, &wind_phys, &region, 3);
            if (f - 12) % 3 == 0 {
                sim.sync_to_world(&device, &queue, &mut world, None);
                let wm = mesh_dirty_chunks(&mut world);
                renderer.upload_chunk_meshes(&device, &wm);
            }
        }
        let mut cw = camera.clone();
        cw.yaw = 0.56 + (f as f32 / 105.0) * 0.36;
        let fp = frames_wind_dir.join(format!("frame_{:04}.png", f));
        renderer.render_to_png(&device, &queue, &fp, &cw, &world, &visual, &region, &[], f as f32 * 0.05)?;
    }
    sim.sync_to_world(&device, &queue, &mut world, None);
    let wm_final = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &wm_final);
    renderer.render_to_png(&device, &queue, &out_dir.join("05_red_canyon.png"), &camera, &world, &visual, &region, &[], 5.2)?;
    println!("Rendered 05_red_canyon.png + 105 GPU Wind Erosion frames");

    // Shot 6: Tropical Lagoon Archipelago
    world_gen = WorldGenParams {
        preset: WorldPreset::Archipelago,
        seed: 5510,
        mountain_height: 1.0,
        terrace_strength: 0.14,
        overhang_strength: 0.26,
        sea_level_ratio: 0.29,
        snow_line_ratio: 0.98,
        ..Default::default()
    };
    generate_world(&mut world, &world_gen);
    let m6 = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &m6);
    renderer.rebuild_flora(&device, &world, 1.0);
    sim.upload_from_world(&queue, &world, true);
    visual.palette = ColorPalette::TropicalAtoll;
    visual.sun_azimuth_deg = 40.0;
    visual.sun_elevation_deg = 28.0;
    camera.target = Vec3::new(192.0, 30.0, 192.0);
    camera.yaw = 0.56;
    camera.pitch = 0.30;
    camera.distance = 245.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("06_tropical_archipelago.png"), &camera, &world, &visual, &region, &[], 4.0)?;
    println!("Rendered 06_tropical_archipelago.png");

    // Export a crisp lightweight web-ready 3D GLB of the new Sweeping Coastal & Alpine Region for interactive <model-viewer>!
    let mut web_world = VoxelWorld::new(WorldResolution::Fast256);
    let web_gen = WorldGenParams::default();
    generate_world(&mut web_world, &web_gen);
    let web_glb = out_dir.join("terravox_showcase_web.glb");
    let stats = export_glb(
        &web_world,
        ColorPalette::AlpineMeadow,
        GlbExportOptions {
            chunked_nodes: false,
            include_water: true,
            center_origin: true,
            scale: 0.08,
        },
        &web_glb,
    )?;
    println!(
        "Exported web 3D GLB: {} ({} tris, {:.2} MB)",
        web_glb.display(),
        stats.total_triangles,
        stats.file_bytes as f32 / (1024.0 * 1024.0)
    );

    Ok(())
}

/// Dedicated High-Detail Botanical & PBR Material Showcase Renderer:
/// 1. 10-Tree High-Detail Arboretum (full lineup + 10 individual portraits + 90-frame wind-sway clip)
/// 2. 10-Foliage Assorted Ground-Cover Garden (full lineup + 10 macro close-ups + 90-frame sway clip)
/// 3. 4 Close-Up PBR Material Realism Macro Shots (Sand, Fractured Cliff Rock, Forest Soil, Snow/Moss)
fn run_botanical_showcase(out_dir: &PathBuf) -> Result<(), String> {
    use crate::render::flora::{FloraInstance, FoliageSpecies, TreeSpecies, TOTAL_FLORA_LAYERS};
    use crate::voxel::world::VoxelMat;

    let trees_dir = out_dir.join("trees");
    let foliage_dir = out_dir.join("foliage");
    let mats_dir = out_dir.join("materials");
    let frames_trees = out_dir.join("frames_trees");
    let frames_foliage = out_dir.join("frames_foliage");
    for d in [&trees_dir, &foliage_dir, &mats_dir, &frames_trees, &frames_foliage] {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }

    let width = 1280u32;
    let height = 720u32;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No GPU adapter found".to_string())?;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("Botanical Showcase Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| e.to_string())?;

    let t_start = Instant::now();
    // Build a sunlit, gently undulating botanical terrace world (Fast256) with dedicated material zones!
    let mut world = VoxelWorld::new(WorldResolution::Fast256);
    world.sea_level = 16.0;
    world.snow_line = 78.0;
    world.detail = 1.0;

    let sx = world.size_x;
    let sy = world.size_y;
    let sz = world.size_z;
    for z in 0..sz {
        for x in 0..sx {
            let dx = x as f32 - 128.0;
            let dz = z as f32 - 128.0;
            // Smooth elevated botanical meadow plateau (y ~ 26) with gentle distant scenic backdrop hills!
            let back_hill = ((-((dz + 72.0) * 0.032).powi(2)).exp())
                * (18.0 + 9.0 * (dx * 0.06).sin().abs() + 6.0 * (dx * 0.11 + 1.2).cos());
            let gentle = 0.65 * (dx * 0.045).sin() * (dz * 0.045).cos();
            let dist_edge = (dx * dx + dz * dz).sqrt();
            let island_drop = ((dist_edge - 96.0) * 0.45).max(0.0);
            let h = (26.0 + gentle + back_hill - island_drop).clamp(6.0, 84.0);
            let i2 = world.idx_2d(x, z);
            world.surface_height[i2] = h;
            world.wetness[i2] = if h < world.sea_level + 2.2 { 0.85 } else { 0.0 };
            for y in 0..sy {
                let sdf = (y as f32 - h).clamp(-6.0, 6.0);
                world.set_sdf(x, y, z, sdf);
                world.set_mat(x, y, z, VoxelMat::Auto);
            }
        }
    }

    // Paint 4 dedicated sculpted material showcase pads at z=172 for close-up PBR Sand, Rock, Forest Soil & Snow/Basalt!
    let mat_pads: [(f32, f32, VoxelMat); 4] = [
        (78.0, 174.0, VoxelMat::Sand),
        (112.0, 174.0, VoxelMat::Rock),
        (146.0, 174.0, VoxelMat::Dirt),
        (180.0, 174.0, VoxelMat::Snow),
    ];
    for &(px, pz, mat) in &mat_pads {
        for z in ((pz - 14.0) as usize)..=((pz + 14.0) as usize) {
            for x in ((px - 14.0) as usize)..=((px + 14.0) as usize) {
                let r = ((x as f32 - px).powi(2) + (z as f32 - pz).powi(2)).sqrt();
                if r < 13.5 {
                    let bump = if mat == VoxelMat::Rock {
                        ((1.0 - r / 13.5).max(0.0)).powf(1.3) * 7.5
                            + (x as f32 * 0.35).sin() * (z as f32 * 0.35).cos() * 1.1
                    } else {
                        ((1.0 - r / 13.5).max(0.0)).powf(1.5) * 2.4
                            + (x as f32 * 0.25).sin() * 0.45
                    };
                    let i2 = world.idx_2d(x, z);
                    let nh = 26.0 + bump;
                    world.surface_height[i2] = nh;
                    if mat == VoxelMat::Sand && z > (pz + 3.0) as usize {
                        world.wetness[i2] = ((z as f32 - pz - 3.0) / 10.0).clamp(0.0, 0.75);
                    }
                    for y in 20..42 {
                        world.set_sdf(x, y, z, (y as f32 - nh).clamp(-6.0, 6.0));
                        world.set_mat(x, y, z, mat);
                    }
                }
            }
        }
    }

    let mut sim = GpuWaterSim::new(&device, world.size_x as u32, world.size_z as u32);
    sim.upload_from_world(&queue, &world, true);

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = SceneRenderer::new_without_flora(&device, &queue, format, width, height, &world, &sim);
    let meshes = mesh_dirty_chunks(&mut world);
    renderer.upload_chunk_meshes(&device, &meshes);
    println!(
        "Botanical Showcase Studio (with 512px PBR Material & Botanical Atlases) initialized in {:.2}s!",
        t_start.elapsed().as_secs_f32()
    );

    let mut visual = VisualParams::default();
    visual.detail = 1.0;
    visual.sun_azimuth_deg = 48.0;
    visual.sun_elevation_deg = 28.0;
    visual.fog_density = 0.00045;
    visual.show_flora = true;

    let mut region = RegionSelection::default();
    region.active = false;
    let aspect = width as f32 / height as f32;

    // =========================================================================
    // PART 1: 4 ULTRA CLOSE-UP PBR MATERIAL REALISM SHOTS (Sand, Rock, Soil, Snow)
    // =========================================================================
    let empty_flora: Vec<Vec<FloraInstance>> = (0..TOTAL_FLORA_LAYERS).map(|_| Vec::new()).collect();
    renderer.set_custom_flora(&device, &empty_flora);
    let mat_names = ["mat_sand_ripples.png", "mat_cliff_rock.png", "mat_forest_soil.png", "mat_snow_sastrugi.png"];
    for (idx, &(px, pz, mat)) in mat_pads.iter().enumerate() {
        let h_c = world.sample_2d_bilinear(&world.surface_height, px, pz);
        let mut cam = Camera::new(Vec3::new(px, h_c - 0.5, pz), aspect);
        cam.yaw = 0.35;
        cam.pitch = if mat == VoxelMat::Rock { 0.38 } else { 0.56 };
        cam.distance = if mat == VoxelMat::Rock { 15.0 } else { 11.5 };
        renderer.render_to_png(&device, &queue, &mats_dir.join(mat_names[idx]), &cam, &world, &visual, &region, &[], 1.5)?;
    }
    println!("Rendered 4 close-up 512px PBR material realism shots!");

    // =========================================================================
    // PART 2: 10 HIGH-DETAIL PROCEDURAL TREE SPECIES SHOWCASE!
    // =========================================================================
    // Place all 10 species in 2 clean sunlit amphitheater rows (5 front, 5 staggered back) + subtle grass tufts around roots
    let mut tree_layers: Vec<Vec<FloraInstance>> = (0..TOTAL_FLORA_LAYERS).map(|_| Vec::new()).collect();
    let mut tree_positions = Vec::with_capacity(10);
    for (i, sp) in TreeSpecies::ALL.iter().enumerate() {
        let row = i / 5;
        let col = i % 5;
        let tx = 88.0 + col as f32 * 20.0 + if row == 1 { 4.5 } else { 0.0 };
        let tz = 114.0 + row as f32 * 22.0;
        let ty = world.sample_2d_bilinear(&world.surface_height, tx, tz);
        tree_positions.push((tx, ty, tz, *sp));
        let sc = if *sp == TreeSpecies::CoastRedwood { 0.88 } else { 1.05 };
        tree_layers[10 + *sp as usize].push(FloraInstance {
            pos_scale: [tx, ty - 0.25, tz, sc],
            rot_tint_kind: [0.35 + i as f32 * 0.42, 0.50, 1.0, 900.0],
        });
        // Add a gentle ring of meadow grass around each tree base for grounded realism
        for g in 0..14u32 {
            let a = (g as f32 / 14.0) * std::f32::consts::TAU;
            let rad = 1.6 + (g % 3) as f32 * 1.1;
            let gx = tx + a.cos() * rad;
            let gz = tz + a.sin() * rad;
            let gy = world.sample_2d_bilinear(&world.surface_height, gx, gz);
            tree_layers[FoliageSpecies::TallMeadowGrass as usize].push(FloraInstance {
                pos_scale: [gx, gy - 0.06, gz, 0.72 + (g % 4) as f32 * 0.10],
                rot_tint_kind: [a, (g as f32) / 14.0, 0.75, 220.0],
            });
        }
    }
    renderer.set_custom_flora(&device, &tree_layers);

    // Grand 10-Tree Botanical Arboretum Lineup Panorama (all 10 species framed with breathing room!)
    let mut cam_trees = Camera::new(Vec3::new(131.5, 31.5, 125.0), aspect);
    cam_trees.yaw = 0.02;
    cam_trees.pitch = 0.22;
    cam_trees.distance = 80.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("trees_showcase_lineup.png"), &cam_trees, &world, &visual, &region, &[], 2.0)?;

    // 10 Individual Studio Portraits (one crisp close-up for EVERY tree species!)
    for &(tx, ty, tz, sp) in &tree_positions {
        let (target_h, dist) = match sp {
            TreeSpecies::CoastRedwood => (7.8, 22.0),
            TreeSpecies::AlpineSpruce | TreeSpecies::MediterraneanCypress => (6.0, 18.0),
            TreeSpecies::SilverBirch | TreeSpecies::CoconutPalm => (5.2, 16.5),
            TreeSpecies::JapaneseMaple | TreeSpecies::HighlandTwistedPine => (3.5, 13.5),
            _ => (4.6, 16.0),
        };
        // Isolate the single hero tree so background trees don't clutter its silhouette!
        let mut solo_layers: Vec<Vec<FloraInstance>> = (0..TOTAL_FLORA_LAYERS).map(|_| Vec::new()).collect();
        solo_layers[10 + sp as usize].push(FloraInstance {
            pos_scale: [tx, ty - 0.25, tz, 1.0],
            rot_tint_kind: [0.35, 0.50, 1.0, 900.0],
        });
        for g in 0..22u32 {
            let a = (g as f32 / 22.0) * std::f32::consts::TAU;
            let rad = 1.4 + (g % 4) as f32 * 0.85;
            let gx = tx + a.cos() * rad;
            let gz = tz + a.sin() * rad;
            let gy = world.sample_2d_bilinear(&world.surface_height, gx, gz);
            solo_layers[FoliageSpecies::TallMeadowGrass as usize].push(FloraInstance {
                pos_scale: [gx, gy - 0.06, gz, 0.68 + (g % 3) as f32 * 0.12],
                rot_tint_kind: [a, (g as f32) / 22.0, 0.70, 220.0],
            });
        }
        renderer.set_custom_flora(&device, &solo_layers);

        let mut c_solo = Camera::new(Vec3::new(tx, ty + target_h, tz), aspect);
        c_solo.yaw = 0.26;
        c_solo.pitch = 0.14;
        c_solo.distance = dist;
        renderer.render_to_png(&device, &queue, &trees_dir.join(format!("{}.png", sp.slug())), &c_solo, &world, &visual, &region, &[], 2.2)?;
    }
    println!("Rendered 10 individual tree portraits + arboretum lineup!");

    // 90-Frame Animated Wind-Sway Arboretum Flyby Clip (all 10 trees swaying together!)
    renderer.set_custom_flora(&device, &tree_layers);
    for f in 0..90u32 {
        let t = f as f32 / 90.0;
        let mut cf = cam_trees.clone();
        cf.yaw = -0.34 + t * 0.68;
        cf.pitch = 0.20 + (t * std::f32::consts::PI).sin() * 0.06;
        cf.distance = 66.0 - (t * std::f32::consts::PI).sin() * 12.0;
        renderer.render_to_png(&device, &queue, &frames_trees.join(format!("frame_{:04}.png", f)), &cf, &world, &visual, &region, &[], f as f32 * 0.05)?;
    }

    // =========================================================================
    // PART 3: 10 HIGH-DETAIL ASSORTED FOLIAGE & GROUND-COVER SHOWCASE!
    // =========================================================================
    let mut fol_layers: Vec<Vec<FloraInstance>> = (0..TOTAL_FLORA_LAYERS).map(|_| Vec::new()).collect();
    let mut fol_positions = Vec::with_capacity(10);
    for (i, sp) in FoliageSpecies::ALL.iter().enumerate() {
        let row = i / 5;
        let col = i % 5;
        let fx = 114.0 + col as f32 * 7.2 + if row == 1 { 1.8 } else { 0.0 };
        let fz = 122.0 + row as f32 * 7.5;
        let fy = world.sample_2d_bilinear(&world.surface_height, fx, fz);
        fol_positions.push((fx, fy, fz, *sp));
        // Arrange a natural 5-plant cluster per foliage species!
        let offsets = [(0.0f32, 0.0f32, 1.15f32), (1.05, 0.45, 0.92), (-0.95, 0.65, 0.88), (0.55, -0.95, 0.95), (-0.75, -0.70, 0.85)];
        for (oi, &(ox, oz, sc)) in offsets.iter().enumerate() {
            let px = fx + ox;
            let pz = fz + oz;
            let py = world.sample_2d_bilinear(&world.surface_height, px, pz);
            fol_layers[*sp as usize].push(FloraInstance {
                pos_scale: [px, py - 0.05, pz, sc],
                rot_tint_kind: [oi as f32 * 1.25 + i as f32 * 0.4, (oi as f32) * 0.22, 1.0, 260.0],
            });
        }
    }
    renderer.set_custom_flora(&device, &fol_layers);

    // Grand 10-Foliage Botanical Garden Panorama!
    let mut cam_fol = Camera::new(Vec3::new(129.0, 27.0, 126.0), aspect);
    cam_fol.yaw = 0.05;
    cam_fol.pitch = 0.36;
    cam_fol.distance = 26.0;
    renderer.render_to_png(&device, &queue, &out_dir.join("foliage_showcase_lineup.png"), &cam_fol, &world, &visual, &region, &[], 2.0)?;

    // 10 Individual Macro Close-Up Portraits (one per foliage species!)
    for &(fx, fy, fz, sp) in &fol_positions {
        let mut solo_f: Vec<Vec<FloraInstance>> = (0..TOTAL_FLORA_LAYERS).map(|_| Vec::new()).collect();
        let offsets = [(0.0f32, 0.0f32, 1.20f32), (0.95, 0.35, 0.95), (-0.85, 0.55, 0.90), (0.45, -0.85, 0.95), (-0.65, -0.60, 0.85)];
        for (oi, &(ox, oz, sc)) in offsets.iter().enumerate() {
            let px = fx + ox;
            let pz = fz + oz;
            let py = world.sample_2d_bilinear(&world.surface_height, px, pz);
            solo_f[sp as usize].push(FloraInstance {
                pos_scale: [px, py - 0.05, pz, sc],
                rot_tint_kind: [oi as f32 * 1.35, (oi as f32) * 0.22, 1.0, 260.0],
            });
        }
        renderer.set_custom_flora(&device, &solo_f);
        let mut c_solo = Camera::new(Vec3::new(fx, fy + 0.72, fz), aspect);
        c_solo.yaw = 0.32;
        c_solo.pitch = 0.34;
        c_solo.distance = if matches!(sp, FoliageSpecies::ForestMushrooms) { 3.8 } else { 5.4 };
        renderer.render_to_png(&device, &queue, &foliage_dir.join(format!("{}.png", sp.slug())), &c_solo, &world, &visual, &region, &[], 2.2)?;
    }
    println!("Rendered 10 individual foliage macro portraits + garden lineup!");

    // 90-Frame Animated Wind-Sway Foliage Garden Clip!
    renderer.set_custom_flora(&device, &fol_layers);
    for f in 0..90u32 {
        let t = f as f32 / 90.0;
        let mut cf = cam_fol.clone();
        cf.yaw = -0.35 + t * 0.70;
        cf.pitch = 0.34 + (t * std::f32::consts::PI).sin() * 0.08;
        cf.distance = 24.0 - (t * std::f32::consts::PI).sin() * 5.0;
        renderer.render_to_png(&device, &queue, &frames_foliage.join(format!("frame_{:04}.png", f)), &cf, &world, &visual, &region, &[], f as f32 * 0.05)?;
    }
    println!("Completed FULL Botanical & Material Showcase Capture!");
    Ok(())
}

/// Multi-Kilometre Scale GPU FPS Benchmark (4km, 8km, 16km) + Non-Eroding Water Sources (Lakes, Streams & Waterfalls)!
fn run_scale_benchmark(out_dir: &PathBuf) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let width = 1440u32;
    let height = 810u32;
    let aspect = width as f32 / height as f32;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No GPU adapter found".to_string())?;
    println!("=== TERRAVOX v{} MULTI-KM SCALE & WATER-SOURCE BENCHMARK ===", APP_VERSION);
    println!("GPU: {} ({}x{})", adapter.get_info().name, width, height);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("Scale Benchmark Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| e.to_string())?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let offscreen_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Benchmark RT"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let offscreen_view = offscreen_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let world_gen = WorldGenParams::default();
    let visual = VisualParams::default();
    let mut region = RegionSelection::default();
    region.active = false;

    let bench_frames = |renderer: &SceneRenderer,
                        cam: &Camera,
                        world: &VoxelWorld,
                        springs: &[WaterSpring],
                        n_frames: u32|
     -> (f32, f32) {
        // Warmup 3 frames
        for w in 0..3u32 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.render(&mut enc, &queue, &offscreen_view, cam, world, &visual, &region, [0.0; 4], springs, 1.0 + w as f32 * 0.016);
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }
        let t0 = Instant::now();
        for f in 0..n_frames {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.render(&mut enc, &queue, &offscreen_view, cam, world, &visual, &region, [0.0; 4], springs, 2.0 + f as f32 * 0.016);
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0 / (n_frames as f32);
        (ms, 1000.0 / ms.max(0.001))
    };

    // Reuse one SceneRenderer across world resolutions (rebuilt via rebuild_for_world)
    let mut init_world = VoxelWorld::new(WorldResolution::Continent4km);
    let mut init_sim = GpuWaterSim::new(&device, init_world.size_x as u32, init_world.size_z as u32);
    let mut renderer = SceneRenderer::new_without_flora(&device, &queue, format, width, height, &init_world, &init_sim);

    for (idx, res) in [
        WorldResolution::Continent4km,
        WorldResolution::Mega8km,
        WorldResolution::World16km,
    ]
    .iter()
    .enumerate()
    {
        let mut world = if idx == 0 {
            std::mem::replace(&mut init_world, VoxelWorld::new(WorldResolution::Fast256))
        } else {
            VoxelWorld::new(*res)
        };
        let t_gen = Instant::now();
        generate_world(&mut world, &world_gen);
        let gen_ms = t_gen.elapsed().as_secs_f32() * 1000.0;

        let t_mesh = Instant::now();
        let meshes = mesh_dirty_chunks(&mut world);
        let mesh_ms = t_mesh.elapsed().as_secs_f32() * 1000.0;

        let mut sim = if idx == 0 {
            std::mem::replace(&mut init_sim, GpuWaterSim::new(&device, 16, 16))
        } else {
            GpuWaterSim::new(&device, world.size_x as u32, world.size_z as u32)
        };
        sim.upload_from_world(&queue, &world, true);
        if idx > 0 {
            renderer.rebuild_for_world(&device, &world, &sim);
        }
        renderer.upload_chunk_meshes(&device, &meshes);
        renderer.rebuild_flora(&device, &world, 1.0);

        let extent = (world.size_x.max(world.size_z) as f32) * world.voxel_scale;
        let km = res.size_km();

        // Sweeping scenic continent flyover camera
        let mut cam_aerial = Camera::new(world.center_world(), aspect);
        cam_aerial.configure_for_world(extent);
        cam_aerial.yaw = 0.56;
        cam_aerial.pitch = 0.28;
        cam_aerial.distance = extent * 0.56;

        let (aerial_ms, aerial_fps) = bench_frames(&renderer, &cam_aerial, &world, &[], 30);

        // Find a scenic low-altitude coastal meadow for close-up ground-level FPS + flora streaming test!
        let mut shore_pt = world.center_world();
        let mut best_score = -1.0f32;
        for z in (70..world.size_z - 70).step_by(4) {
            for x in (70..world.size_x - 70).step_by(4) {
                let h = world.surface_height[world.idx_2d(x, z)];
                if h > world.sea_level + 1.4 && h < world.sea_level + 8.5 {
                    let hx = (world.surface_height[world.idx_2d(x + 2, z)]
                        - world.surface_height[world.idx_2d(x - 2, z)])
                        .abs();
                    let hz = (world.surface_height[world.idx_2d(x, z + 2)]
                        - world.surface_height[world.idx_2d(x, z - 2)])
                        .abs();
                    let flat = 1.0 - (hx + hz) * 0.15;
                    let score = flat + (if h < world.sea_level + 4.5 { 0.4 } else { 0.0 });
                    if score > best_score {
                        best_score = score;
                        shore_pt = Vec3::new(
                            x as f32 * world.voxel_scale,
                            h * world.voxel_scale,
                            z as f32 * world.voxel_scale,
                        );
                    }
                }
            }
        }
        renderer.rebuild_flora_around(&device, &world, 1.0, Vec2::new(shore_pt.x, shore_pt.z));
        let mut cam_ground = Camera::new(shore_pt + Vec3::new(0.0, 2.5, 0.0), aspect);
        cam_ground.configure_for_world(extent);
        cam_ground.yaw = 0.72;
        cam_ground.pitch = 0.22;
        cam_ground.distance = 36.0;

        let (ground_ms, ground_fps) = bench_frames(&renderer, &cam_ground, &world, &[], 30);

        println!(
            "[{:<13}] {:5.2}x{:<5.2} km ({:6.1} km²) | Gen: {:5.0}ms | 3-LOD Mesh: {:5.0}ms | Aerial: {:4.1}ms ({:5.1} FPS) | Ground: {:4.1}ms ({:5.1} FPS) | LOD0 Tris: {:.1}k",
            format!("{:?}", res),
            km,
            km,
            km * km,
            gen_ms,
            mesh_ms,
            aerial_ms,
            aerial_fps,
            ground_ms,
            ground_fps,
            renderer.total_triangles as f32 / 1000.0
        );

        if *res == WorldResolution::Continent4km {
            renderer.rebuild_flora(&device, &world, 1.0);
            renderer.render_to_png(
                &device,
                &queue,
                &out_dir.join("bench_4km_aerial.png"),
                &cam_aerial,
                &world,
                &visual,
                &region,
                &[],
                2.5,
            )?;
        } else if *res == WorldResolution::World16km {
            renderer.rebuild_flora(&device, &world, 1.0);
            renderer.render_to_png(
                &device,
                &queue,
                &out_dir.join("bench_16km_aerial.png"),
                &cam_aerial,
                &world,
                &visual,
                &region,
                &[],
                3.2,
            )?;
            renderer.rebuild_flora_around(&device, &world, 1.0, Vec2::new(shore_pt.x, shore_pt.z));
            renderer.render_to_png(
                &device,
                &queue,
                &out_dir.join("bench_16km_closeup_shore.png"),
                &cam_ground,
                &world,
                &visual,
                &region,
                &[],
                3.4,
            )?;
        }
    }

    // =========================================================================
    // NON-ERODING WATER SOURCES DEMO: Elevated Alpine Lake -> Stream -> Waterfall!
    // =========================================================================
    let mut wf_world = VoxelWorld::new(WorldResolution::Region384);
    generate_world(&mut wf_world, &world_gen);

    // Sculpt a scenic highland rocky amphitheater & crater lake basin with ONE dramatic cliff spillway
    // overlooking the lower valley lagoon (so non-eroding water sources fill the elevated alpine lake
    // cleanly inside its rim, then overflow ONLY through the cliff gorge as a streaming waterfall!).
    let bx = 196i32;
    let bz = 186i32;
    let rim_h = wf_world.sea_level + 42.0;
    let basin_floor = wf_world.sea_level + 27.0;
    let lower_pool_x = 196i32;
    let lower_pool_z = 248i32;
    for z in 105..295i32 {
        for x in 110..285i32 {
            let dx = (x - bx) as f32;
            let dz = (z - bz) as f32;
            let dist = (dx * dx + dz * dz).sqrt();
            let cur_h = wf_world.surface_height[wf_world.idx_2d(x as usize, z as usize)];
            let mut target_h = cur_h;

            // Elevated rocky mountain plateau with a high protective caldera rim & deep lake bowl
            if dist < 56.0 {
                let rim_t = (1.0 - dist / 56.0).clamp(0.0, 1.0);
                let mesa_blend = rim_t * rim_t * (3.0 - 2.0 * rim_t);
                // Raised rocky caldera ring peaking at dist ~ 26..36, deep bowl inside dist < 24
                let ring_bump = (-((dist - 29.0) / 10.0).powi(2)).exp() * 5.5;
                let bowl = (1.0 - (dist / 23.0).clamp(0.0, 1.0)).powf(1.55);
                let h_mesa = (rim_h + ring_bump) - bowl * (rim_h - basin_floor);
                target_h = cur_h * (1.0 - mesa_blend) + h_mesa * mesa_blend;
            }
            // Carve ONE dramatic cliff spillway gorge on the +Z south cliff face (z = 200..236)
            if dz > 12.0 && dz < 48.0 && dx.abs() < 10.5 {
                let chan_w = (1.0 - (dx.abs() / 10.5)).powf(1.7);
                if dz < 29.0 {
                    // Spillway sill 8m below the outer rim so lake stays neatly contained & overflows here!
                    let sill_h = basin_floor + 5.8 - (dz - 12.0).max(0.0) * 0.10;
                    target_h = target_h.min(target_h * (1.0 - chan_w) + sill_h * chan_w);
                } else {
                    // Sheer rocky waterfall cliff drop into lower valley plunge pool!
                    let plunge_t = ((dz - 29.0) / 19.0).clamp(0.0, 1.0);
                    let drop_curve = plunge_t * plunge_t * (3.0 - 2.0 * plunge_t);
                    let plunge_h = (basin_floor + 4.1) * (1.0 - drop_curve) + (wf_world.sea_level + 2.5) * drop_curve;
                    target_h = target_h.min(target_h * (1.0 - chan_w) + plunge_h * chan_w);
                }
            }
            // Lower valley plunge pool & meandering outlet channel toward ocean
            let pdx = (x - lower_pool_x) as f32;
            let pdz = (z - lower_pool_z) as f32;
            let pdist = (pdx * pdx + pdz * pdz).sqrt();
            if pdist < 22.0 {
                let pb = (1.0 - pdist / 22.0).powf(1.4);
                let pool_h = wf_world.sea_level + 2.0;
                target_h = target_h * (1.0 - pb) + pool_h * pb;
            }

            if (target_h - cur_h).abs() > 0.05 {
                for y in 1..(wf_world.size_y - 1) {
                    let sdf = (y as f32) - target_h;
                    wf_world.set_sdf(x as usize, y, z as usize, sdf.clamp(-6.0, 6.0));
                }
            }
        }
    }
    wf_world.recompute_surface_heights();
    for c in &mut wf_world.chunks {
        c.dirty = true;
    }

    let original_heights = wf_world.surface_height.clone();

    let mut wf_sim = GpuWaterSim::new(&device, wf_world.size_x as u32, wf_world.size_z as u32);
    wf_sim.upload_from_world(&queue, &wf_world, true);
    renderer.rebuild_for_world(&device, &wf_world, &wf_sim);
    let wf_meshes = mesh_dirty_chunks(&mut wf_world);
    renderer.upload_chunk_meshes(&device, &wf_meshes);
    renderer.rebuild_flora(&device, &wf_world, 1.0);

    // Spawn a balanced non-eroding mountain spring inside the elevated caldera basin!
    let mut flow_phys = PhysicsParams::default();
    flow_phys.physics_enabled = true;
    flow_phys.running = true;
    flow_phys.flow_only_no_erosion = true;
    flow_phys.springs = vec![
        WaterSpring {
            x: bx as f32,
            z: bz as f32 - 3.0,
            radius: 5.5,
            rate: 2.35,
        },
    ];

    // Step 460 shallow-water substeps — water fills the elevated caldera lake, overflows ONLY the rocky
    // spillway gorge, plunges down the cliff face as a whitewater waterfall, and feeds the lower lagoon!
    wf_sim.step(&device, &queue, &wf_world, &flow_phys, &region, 460);

    // Verify ZERO terrain erosion occurred!
    let mut verify_world = VoxelWorld::new(WorldResolution::Region384);
    verify_world.surface_height = original_heights.clone();
    wf_sim.sync_to_world(&device, &queue, &mut verify_world, None);
    let max_terrain_delta = original_heights
        .iter()
        .zip(verify_world.surface_height.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_water_depth = verify_world
        .water_depth
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    println!(
        "[Non-Eroding Water Sources] 460 flow steps | Max terrain erosion delta: {:.6} m (ZERO carving!) | Peak water depth: {:.2} m",
        max_terrain_delta, max_water_depth
    );

    let mut cam_wf = Camera::new(Vec3::new(bx as f32, wf_world.sea_level + 22.0, bz as f32 + 24.0), aspect);
    cam_wf.configure_for_world(wf_world.size_x as f32);
    cam_wf.yaw = 0.28;
    cam_wf.pitch = 0.36;
    cam_wf.distance = 115.0;

    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("bench_non_eroding_waterfall_lake.png"),
        &cam_wf,
        &wf_world,
        &visual,
        &region,
        &flow_phys.springs,
        4.0,
    )?;
    println!("Saved all scale & waterfall verification renders to {}", out_dir.display());
    Ok(())
}

/// Nested Multi-Resolution 1m + 4m Voxel Clipmap Benchmark & Visual Verification on 16.38 x 16.38 km (268.4 km²)!
fn run_clipmap_benchmark(out_dir: &PathBuf) -> Result<(), String> {
    use crate::voxel::generator::SculptBrush;

    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let width = 1440u32;
    let height = 810u32;
    let aspect = width as f32 / height as f32;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::DX12),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No GPU adapter found".to_string())?;
    println!("=== TERRAVOX v{} NESTED 1m+4m VOXEL STREAMING BENCHMARK (16.38 x 16.38 km / 268.4 km²) ===", APP_VERSION);
    println!("GPU: {} ({}x{})", adapter.get_info().name, width, height);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("Clipmap Benchmark Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| e.to_string())?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let offscreen_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Clipmap Bench RT"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let offscreen_view = offscreen_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut world = VoxelWorld::new(WorldResolution::World16km);
    let mut world_gen = WorldGenParams::default();
    world_gen.detail = 1.0;
    world_gen.roughness = 0.65;
    world_gen.overhang_strength = 0.68;

    let t_gen = Instant::now();
    generate_world(&mut world, &world_gen);
    let gen_ms = t_gen.elapsed().as_secs_f32() * 1000.0;

    let t_mesh = Instant::now();
    let meshes = mesh_dirty_chunks(&mut world);
    let mesh_ms = t_mesh.elapsed().as_secs_f32() * 1000.0;

    let mut sim = GpuWaterSim::new(&device, world.size_x as u32, world.size_z as u32);
    sim.upload_from_world(&queue, &world, true);
    let mut renderer = SceneRenderer::new_without_flora(&device, &queue, format, width, height, &world, &sim);
    renderer.upload_chunk_meshes(&device, &meshes);

    let mut visual = VisualParams::default();
    visual.detail = 1.0;
    let mut region = RegionSelection::default();
    region.active = false;

    let extent = (world.size_x.max(world.size_z) as f32) * world.voxel_scale;
    let scale = world.voxel_scale;
    println!(
        "Macro 16.38x16.38 km (268.4 km²) generated in {:.0} ms, 3-LOD meshed in {:.0} ms ({:.1}k macro tris)",
        gen_ms,
        mesh_ms,
        renderer.total_triangles as f32 / 1000.0
    );

    let bench_frames = |renderer: &SceneRenderer, cam: &Camera, world: &VoxelWorld, n_frames: u32| -> (f32, f32) {
        for w in 0..3u32 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.render(&mut enc, &queue, &offscreen_view, cam, world, &visual, &region, [0.0; 4], &[], 1.0 + w as f32 * 0.016);
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }
        let t0 = Instant::now();
        for f in 0..n_frames {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.render(&mut enc, &queue, &offscreen_view, cam, world, &visual, &region, [0.0; 4], &[], 2.0 + f as f32 * 0.016);
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0 / (n_frames as f32);
        (ms, 1000.0 / ms.max(0.001))
    };

    // Find a dramatic SUNLIT STEEP ALPINE MOUNTAIN CLIFF on the 16.38 km continent!
    let sun_dir = visual.sun_direction();
    let sun_xz = Vec2::new(sun_dir.x, sun_dir.z).normalize_or_zero();
    let mut cliff_pt = world.center_world();
    let mut cliff_facing = sun_xz;
    let mut best_cliff = 0.0f32;
    for z in (70..world.size_z - 70).step_by(2) {
        for x in (70..world.size_x - 70).step_by(2) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if h > world.sea_level + 8.0 && h < world.snow_line + 4.0 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let slope = (hx * hx + hz * hz).sqrt() * 0.5;
                let facing = Vec2::new(-hx, -hz).normalize_or_zero();
                let sun_align = facing.dot(sun_xz);
                if slope > 0.28 && sun_align > 0.45 {
                    let score = slope * (0.5 + sun_align);
                    if score > best_cliff {
                        best_cliff = score;
                        cliff_pt = Vec3::new(x as f32 * scale, h * scale, z as f32 * scale);
                        cliff_facing = facing;
                    }
                }
            }
        }
    }
    if cliff_facing.length_squared() < 0.25 {
        cliff_facing = Vec2::new(0.6, 0.8);
    }

    // 1. Stream full Nested 1m (256x256m) + 4m (768x768m) Clipmap right on the 16.38 km mountain cliff!
    let mut clipmap = VoxelClipmapStreamer::default();
    let t_clip = Instant::now();
    let upd = clipmap.update(&world, &world_gen, Vec2::new(cliff_pt.x, cliff_pt.z), 0);
    renderer.apply_clipmap_update(&device, &upd);
    let clip_build_ms = t_clip.elapsed().as_secs_f32() * 1000.0;
    renderer.rebuild_flora_with_clipmap(
        &device,
        &world,
        1.0,
        Vec2::new(cliff_pt.x, cliff_pt.z),
        Some((&clipmap, &world_gen)),
    );
    println!(
        "[Clipmap Initial Build] Ring0 (1m, {} cols) + Ring1 (4m, {} cols) built in {:.0} ms ({:.1}k streamed tris)",
        upd.active_ring0_cols,
        upd.active_ring1_cols,
        clip_build_ms,
        renderer.streamed_triangles as f32 / 1000.0
    );

    // Query exact 1m cliff surface Y so camera frames the 1-meter jagged cliff face dramatically!
    let cliff_y = clipmap
        .sample_surface_y_and_normal(&world, &world_gen, cliff_pt.x, cliff_pt.z)
        .map(|(y, _)| y)
        .unwrap_or(cliff_pt.y);
    let look_yaw = cliff_facing.x.atan2(cliff_facing.y);

    // Shot 1: Dramatic SUNLIT close-up of 1-meter jagged rocky crags, stratified ledges & overhangs on the 16.38 km world!
    // Remember Camera::eye() = target + (cos(pitch)*sin(yaw), sin(pitch), cos(pitch)*cos(yaw)) * distance,
    // so yaw = atan2(facing.x, facing.y) places the camera downhill looking directly back at the sunlit cliff face!
    let mut cam_cliff = Camera::new(Vec3::new(cliff_pt.x, cliff_y + 4.0, cliff_pt.z), aspect);
    cam_cliff.configure_for_world(extent);
    cam_cliff.yaw = look_yaw + 0.25;
    cam_cliff.pitch = 0.24;
    cam_cliff.distance = 86.0;

    let (cliff_ms, cliff_fps) = bench_frames(&renderer, &cam_cliff, &world, 30);
    println!(
        "[16.38 km 1m Cliff Close-Up] {:.2} ms ({:.1} FPS) | Total Active Tris: {:.1}k",
        cliff_ms,
        cliff_fps,
        (renderer.total_triangles + renderer.streamed_triangles) as f32 / 1000.0
    );
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("v090_16km_1m_cliff_crags.png"),
        &cam_cliff,
        &world,
        &visual,
        &region,
        &[],
        2.4,
    )?;

    // Shot 2: Seamless Ring-0 (1m) -> Ring-1 (4m) -> Macro (32m) Transition Panorama on the 16.38 km continent!
    let mut cam_trans = Camera::new(Vec3::new(cliff_pt.x, cliff_y + 18.0, cliff_pt.z), aspect);
    cam_trans.configure_for_world(extent);
    cam_trans.yaw = look_yaw + 0.42;
    cam_trans.pitch = 0.32;
    cam_trans.distance = 310.0;
    let (trans_ms, trans_fps) = bench_frames(&renderer, &cam_trans, &world, 30);
    println!(
        "[16.38 km Ring0->Ring1->Macro] {:.2} ms ({:.1} FPS)",
        trans_ms, trans_fps
    );
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("v090_16km_seamless_transition.png"),
        &cam_trans,
        &world,
        &visual,
        &region,
        &[],
        2.6,
    )?;

    // Shot 3: Live TRUE 1-METER 3D Cave & Stone Arch Sculpting right on the 16.38 km (268 km²) mountainside!
    let t_sculpt = Instant::now();
    let inward = Vec3::new(-cliff_facing.x, 0.0, -cliff_facing.y).normalize_or_zero();
    let cave_entry = Vec3::new(cliff_pt.x, cliff_y - 2.0, cliff_pt.z);
    for step in 0..5 {
        let p_c = cave_entry + inward * (step as f32 * 4.5) - Vec3::Y * (step as f32 * 0.4);
        let su = clipmap.apply_sculpt_1m(&world, &world_gen, SculptBrush::Carve, p_c, 8.5, 2.2);
        renderer.apply_clipmap_update(&device, &su);
    }
    // Add a sculpted rocky eyebrow arch above the cave mouth!
    let arch_pt = cave_entry + Vec3::new(cliff_facing.x * 2.0, 9.5, cliff_facing.y * 2.0);
    let su_arch = clipmap.apply_sculpt_1m(&world, &world_gen, SculptBrush::Raise, arch_pt, 7.0, 1.35);
    renderer.apply_clipmap_update(&device, &su_arch);
    let sculpt_ms = t_sculpt.elapsed().as_secs_f32() * 1000.0;
    println!(
        "[1m 3D Cave Sculpt on 16.38 km World] Carved walk-in cave + rock arch in {:.0} ms ({} edited 1m chunks)",
        sculpt_ms,
        clipmap.sculpt_edit_chunks()
    );
    let mut cam_cave = Camera::new(cave_entry + Vec3::Y * 2.0, aspect);
    cam_cave.configure_for_world(extent);
    cam_cave.yaw = look_yaw + 0.14;
    cam_cave.pitch = 0.12;
    cam_cave.distance = 36.0;
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("v090_16km_1m_sculpted_cave.png"),
        &cam_cave,
        &world,
        &visual,
        &region,
        &[],
        2.8,
    )?;

    // Measure incremental streaming speed when flying 64m across the 16.38 km continent (8-col smooth frame slice)!
    let t_inc = Instant::now();
    let inc_upd = clipmap.update(&world, &world_gen, Vec2::new(cliff_pt.x + 64.0, cliff_pt.z), 8);
    renderer.apply_clipmap_update(&device, &inc_upd);
    let inc_ms = t_inc.elapsed().as_secs_f32() * 1000.0;
    println!(
        "[Incremental Fly-Step Streaming] 8-column frame slice updated in {:.1} ms ({} cols rebuilt)",
        inc_ms, inc_upd.newly_built_cols
    );

    // Shot 4: Ground-level SUNLIT 1-meter rocky coastal headland & cove on the 16.38 km world (camera over open water!)
    let mut cove_pt = world.center_world();
    let mut cove_dir = sun_xz;
    let mut best_cove = -1.0f32;
    for z in (70..world.size_z - 70).step_by(3) {
        for x in (70..world.size_x - 70).step_by(3) {
            let h = world.surface_height[world.idx_2d(x, z)];
            if h > world.sea_level + 0.4 && h < world.sea_level + 2.4 {
                let hx = world.surface_height[world.idx_2d(x + 1, z)] - world.surface_height[world.idx_2d(x - 1, z)];
                let hz = world.surface_height[world.idx_2d(x, z + 1)] - world.surface_height[world.idx_2d(x, z - 1)];
                let slope = (hx * hx + hz * hz).sqrt() * 0.5;
                let seaward = Vec2::new(-hx, -hz).normalize_or_zero();
                let sun_align = seaward.dot(sun_xz);
                // Check open ocean 4 grid cells (128m) seaward so camera has a clean unobstructed bay view!
                let sx_o = (x as f32 + seaward.x * 4.0).clamp(2.0, world.size_x as f32 - 3.0) as usize;
                let sz_o = (z as f32 + seaward.y * 4.0).clamp(2.0, world.size_z as f32 - 3.0) as usize;
                let h_sea = world.surface_height[world.idx_2d(sx_o, sz_o)];
                if h_sea < world.sea_level - 1.5 && slope > 0.10 && slope < 0.48 && sun_align > 0.25 {
                    let score = slope + sun_align * 0.6;
                    if score > best_cove {
                        best_cove = score;
                        cove_pt = Vec3::new(x as f32 * scale, world.sea_level * scale + 6.0, z as f32 * scale);
                        cove_dir = seaward;
                    }
                }
            }
        }
    }
    let _ = clipmap.clear();
    renderer.clear_clipmap();
    let cove_upd = clipmap.update(&world, &world_gen, Vec2::new(cove_pt.x, cove_pt.z), 0);
    renderer.apply_clipmap_update(&device, &cove_upd);
    renderer.rebuild_flora_with_clipmap(
        &device,
        &world,
        1.0,
        Vec2::new(cove_pt.x, cove_pt.z),
        Some((&clipmap, &world_gen)),
    );
    let mut cam_cove = Camera::new(cove_pt + Vec3::Y * 5.0, aspect);
    cam_cove.configure_for_world(extent);
    cam_cove.yaw = cove_dir.x.atan2(cove_dir.y) + 0.18;
    cam_cove.pitch = 0.26;
    cam_cove.distance = 92.0;
    let (cove_ms, cove_fps) = bench_frames(&renderer, &cam_cove, &world, 30);
    println!(
        "[16.38 km 1m Coastal Cove + Surf + Flora] {:.2} ms ({:.1} FPS)",
        cove_ms, cove_fps
    );
    renderer.render_to_png(
        &device,
        &queue,
        &out_dir.join("v090_16km_coastal_cove.png"),
        &cam_cove,
        &world,
        &visual,
        &region,
        &[],
        3.2,
    )?;

    println!("Saved all v0.9.0 Nested 1m+4m Clipmap verification renders to {}", out_dir.display());
    Ok(())
}
