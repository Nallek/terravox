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
}

impl StudioEngine {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let resolution = WorldResolution::Region384;
        let mut world = VoxelWorld::new(resolution);
        let world_gen = WorldGenParams::default();
        generate_world(&mut world, &world_gen);

        let mut sim = GpuWaterSim::new(device, world.size_x as u32, world.size_z as u32);
        sim.upload_from_world(queue, &world, true);

        let mut renderer =
            SceneRenderer::new(device, surface_format, width, height, &world, &sim);
        let initial_meshes = mesh_dirty_chunks(&mut world);
        renderer.upload_chunk_meshes(device, &initial_meshes);

        let aspect = (width as f32) / (height.max(1) as f32);
        let mut camera = Camera::new(world.center_world(), aspect);
        camera.yaw = 0.42;
        camera.pitch = 0.34;
        camera.distance = 295.0;

        let mut region = RegionSelection::default();
        region.center = Vec3::new(world.size_x as f32 * 0.52, world.sea_level, world.size_z as f32 * 0.48);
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
        }
    }

    fn reset_camera(&mut self) {
        self.camera.target = self.world.center_world();
        self.camera.yaw = 0.42;
        self.camera.pitch = 0.34;
        self.camera.distance = (self.world.size_x as f32) * 0.78;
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
        self.renderer
            .rebuild_flora(device, &self.world, self.visual.flora_density);
        self.sim.upload_from_world(queue, &self.world, true);
        self.physics.springs = GpuWaterSim::auto_place_mountain_springs(&self.world);

        self.region.center = Vec3::new(
            self.world.size_x as f32 * 0.5,
            self.world.sea_level,
            self.world.size_z as f32 * 0.5,
        );
        self.ui_state.status_message = format!(
            "Generated '{}' ({}×{}×{}) in {:.0} ms",
            self.world_gen.preset.name(),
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
            if self.physics.auto_sync_voxels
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
                self.renderer.total_triangles,
                self.sim.total_steps,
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

        if actions.rebuild_flora {
            self.renderer
                .rebuild_flora(&gpu.device, &self.world, self.visual.flora_density);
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

        let cursor_ring = match (self.hover_hit, self.ui_state.tool) {
            (Some(hit), InteractionTool::Sculpt) => {
                [hit.x, hit.y, hit.z, self.ui_state.brush_radius]
            }
            (Some(hit), InteractionTool::PlaceSpring) => [hit.x, hit.y, hit.z, 4.5],
            (Some(hit), InteractionTool::RegionSelect) => [hit.x, hit.y, hit.z, 2.2],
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
        self.hover_hit = self.world.raycast(ro, rd, 1800.0).map(|h| h.pos);
    }

    fn handle_left_pointer_action(&mut self, gpu: &GpuState, is_initial_click: bool) {
        let vp = Vec2::new(gpu.config.width as f32, gpu.config.height as f32);
        let (ro, rd) = self.camera.screen_to_ray(self.cursor_px, vp);
        let hit = self.world.raycast(ro, rd, 1800.0).map(|h| h.pos);
        self.hover_hit = hit;

        let Some(p) = hit else {
            return;
        };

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
            InteractionTool::PlaceSpring => {
                if is_initial_click {
                    if self.physics.springs.len() >= 16 {
                        self.physics.springs.remove(0);
                    }
                    self.physics.springs.push(WaterSpring {
                        x: p.x,
                        z: p.z,
                        radius: 4.5,
                        rate: 0.85,
                    });
                    if !self.physics.physics_enabled {
                        self.physics.physics_enabled = true;
                        self.physics.running = true;
                        self.sim.upload_from_world(&gpu.queue, &self.world, false);
                    }
                    self.ui_state.status_message = format!(
                        "Placed water spring at ({:.0}, {:.0}) — Physics active!",
                        p.x, p.z
                    );
                }
            }
            InteractionTool::OrbitOnly => {}
        }
    }
}

#[derive(Default)]
struct TerravoxApp {
    gpu: Option<GpuState>,
    engine: Option<StudioEngine>,
}

impl ApplicationHandler for TerravoxApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Terravox Studio — Procedural Voxel Terrain & GPU Water")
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

        log::info!("Using GPU: {:?}", adapter.get_info().name);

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

        let engine = StudioEngine::new(&device, &queue, format, config.width, config.height);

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
        self.engine = Some(engine);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let (Some(gpu), Some(engine)) = (self.gpu.as_mut(), self.engine.as_mut()) else {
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
                    engine.camera.zoom(scroll);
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

    let mut renderer = SceneRenderer::new(&device, format, width, height, &world, &sim);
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

    let mut renderer = SceneRenderer::new(&device, format, width, height, &world, &sim);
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
