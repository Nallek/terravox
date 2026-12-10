use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::voxel::generator::{RegionSelection, RegionShape};
use crate::voxel::world::VoxelWorld;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WaterSpring {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub rate: f32,
}

fn default_spring_flow() -> f32 {
    1.8
}
fn default_spring_radius() -> f32 {
    3.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsParams {
    /// Master toggle: false = Fast Non-Physics mode, true = Live GPU Physics Simulation
    pub physics_enabled: bool,
    pub running: bool,
    /// Non-eroding realistic water flow mode: fills elevated lakes, streams & waterfalls with ZERO terrain carving!
    #[serde(default)]
    pub flow_only_no_erosion: bool,
    pub enable_hydraulic_erosion: bool,
    pub enable_thermal_erosion: bool,
    pub enable_wind_erosion: bool,
    pub simulate_region_only: bool,
    pub substeps_per_frame: u32,
    pub dt: f32,
    pub gravity: f32,
    pub rain_rate: f32,
    pub evaporation: f32,
    pub sediment_capacity: f32,
    pub erosion_rate: f32,
    pub deposition_rate: f32,
    pub thermal_rate: f32,
    pub talus_angle: f32,
    pub wind_azimuth_deg: f32,
    pub wind_strength: f32,
    pub wind_erosion_rate: f32,
    pub wind_deposition_rate: f32,
    pub auto_sync_voxels: bool,
    #[serde(default = "default_spring_flow")]
    pub spring_flow_rate: f32,
    #[serde(default = "default_spring_radius")]
    pub spring_radius: f32,
    pub springs: Vec<WaterSpring>,
}

impl Default for PhysicsParams {
    fn default() -> Self {
        Self {
            physics_enabled: false,
            running: true,
            flow_only_no_erosion: false,
            enable_hydraulic_erosion: true,
            enable_thermal_erosion: true,
            enable_wind_erosion: true,
            simulate_region_only: false,
            substeps_per_frame: 3,
            dt: 0.08,
            gravity: 9.8,
            rain_rate: 0.026,
            evaporation: 0.014,
            sediment_capacity: 1.65,
            erosion_rate: 0.22,
            deposition_rate: 0.36,
            thermal_rate: 0.28,
            talus_angle: 1.25,
            wind_azimuth_deg: 35.0,
            wind_strength: 1.20,
            wind_erosion_rate: 0.42,
            wind_deposition_rate: 0.55,
            auto_sync_voxels: true,
            spring_flow_rate: 1.8,
            spring_radius: 3.5,
            springs: Vec::new(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SimUniforms {
    width: u32,
    depth: u32,
    spring_count: u32,
    flags: u32,

    dt: f32,
    gravity: f32,
    rain_rate: f32,
    evaporation: f32,

    sediment_capacity: f32,
    erosion_rate: f32,
    deposition_rate: f32,
    thermal_rate: f32,

    talus_angle: f32,
    sea_level: f32,
    min_height: f32,
    max_height: f32,

    region_rect: [f32; 4],
    region_extra: [f32; 4],
    wind_params: [f32; 4],
    wind_extra: [f32; 4],
    springs: [[f32; 4]; 16],
}

pub struct GpuWaterSim {
    pub width: u32,
    pub depth: u32,
    uniform_buf: wgpu::Buffer,
    pub state_a: wgpu::Buffer,
    state_b: wgpu::Buffer,
    flux_buf: wgpu::Buffer,
    pub vel_wear: wgpu::Buffer,
    wind_buf: wgpu::Buffer,
    readback_state: wgpu::Buffer,
    readback_vel: wgpu::Buffer,

    bind_group: wgpu::BindGroup,

    pipe_inflow: wgpu::ComputePipeline,
    pipe_flux: wgpu::ComputePipeline,
    pipe_erosion: wgpu::ComputePipeline,
    pipe_advect: wgpu::ComputePipeline,
    pipe_wind_erode: wgpu::ComputePipeline,
    pipe_wind_advect: wgpu::ComputePipeline,

    pub total_steps: u64,
    sim_time: f32,
}

impl GpuWaterSim {
    pub fn new(device: &wgpu::Device, width: u32, depth: u32) -> Self {
        let cell_count = (width * depth) as usize;
        let vec4_bytes = (cell_count * std::mem::size_of::<[f32; 4]>()) as u64;

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim Uniforms"),
            size: std::mem::size_of::<SimUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let storage_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;

        let state_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim State A"),
            size: vec4_bytes,
            usage: storage_usage,
            mapped_at_creation: false,
        });
        let state_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim State B"),
            size: vec4_bytes,
            usage: storage_usage,
            mapped_at_creation: false,
        });
        let flux_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim Flux"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vel_wear = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim Velocity & Wear"),
            size: vec4_bytes,
            usage: storage_usage,
            mapped_at_creation: false,
        });
        let wind_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim Wind Aeolian Buffer"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let readback_state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim Readback State"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let readback_vel = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim Readback VelWear"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sim Compute BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Sim Compute BG"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: state_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: flux_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: vel_wear.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wind_buf.as_entire_binding(),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Hydraulic, Thermal & Wind Erosion Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../render/shaders/erosion_sim.wgsl").into(),
            ),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sim Compute Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipe_inflow = make_pipe("step_inflow");
        let pipe_flux = make_pipe("step_flux");
        let pipe_erosion = make_pipe("step_erosion");
        let pipe_advect = make_pipe("step_advect_thermal");
        let pipe_wind_erode = make_pipe("step_wind_erode");
        let pipe_wind_advect = make_pipe("step_wind_advect");

        Self {
            width,
            depth,
            uniform_buf,
            state_a,
            state_b,
            flux_buf,
            vel_wear,
            wind_buf,
            readback_state,
            readback_vel,
            bind_group,
            pipe_inflow,
            pipe_flux,
            pipe_erosion,
            pipe_advect,
            pipe_wind_erode,
            pipe_wind_advect,
            total_steps: 0,
            sim_time: 0.0,
        }
    }

    pub fn upload_from_world(
        &mut self,
        queue: &wgpu::Queue,
        world: &VoxelWorld,
        preserve_dynamic_water: bool,
    ) {
        let count = world.size_x * world.size_z;
        let mut state_data = Vec::with_capacity(count);
        let mut vel_data = Vec::with_capacity(count);
        let zeros = vec![[0.0f32; 4]; count];

        for i in 0..count {
            let h = world.surface_height[i];
            let wd = if preserve_dynamic_water {
                world.water_depth[i].max((world.sea_level - h).max(0.0))
            } else {
                (world.sea_level - h).max(0.0)
            };
            let hard = world.rock_hardness[i];
            state_data.push([h, wd, 0.0, hard]);
            vel_data.push([0.0, 0.0, world.flow_wear[i], h]);
        }

        queue.write_buffer(&self.state_a, 0, bytemuck::cast_slice(&state_data));
        queue.write_buffer(&self.state_b, 0, bytemuck::cast_slice(&state_data));
        queue.write_buffer(&self.vel_wear, 0, bytemuck::cast_slice(&vel_data));
        queue.write_buffer(&self.flux_buf, 0, bytemuck::cast_slice(&zeros));
        queue.write_buffer(&self.wind_buf, 0, bytemuck::cast_slice(&zeros));
        if !preserve_dynamic_water {
            self.total_steps = 0;
        }
    }

    pub fn auto_place_mountain_springs(world: &VoxelWorld) -> Vec<WaterSpring> {
        let mut peaks: Vec<(f32, f32, f32)> = Vec::new();
        let step = 14usize;
        let margin = 24usize;
        for z in (margin..(world.size_z.saturating_sub(margin))).step_by(step) {
            for x in (margin..(world.size_x.saturating_sub(margin))).step_by(step) {
                let h = world.surface_height[world.idx_2d(x, z)];
                if h > world.sea_level + 18.0 {
                    peaks.push((h, x as f32, z as f32));
                }
            }
        }
        peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut springs = Vec::new();
        for &(_h, x, z) in &peaks {
            let p = Vec2::new(x, z);
            if springs
                .iter()
                .all(|s: &WaterSpring| Vec2::new(s.x, s.z).distance(p) > 64.0)
            {
                springs.push(WaterSpring {
                    x,
                    z,
                    radius: 5.0,
                    rate: 0.72,
                });
                if springs.len() >= 3 {
                    break;
                }
            }
        }
        springs
    }

    pub fn step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &VoxelWorld,
        params: &PhysicsParams,
        region: &RegionSelection,
        substeps: u32,
    ) {
        if substeps == 0 {
            return;
        }

        let mut flags = 0u32;
        let flow_only = params.flow_only_no_erosion;
        if !flow_only && params.enable_hydraulic_erosion {
            flags |= 1;
        }
        if !flow_only && params.enable_thermal_erosion {
            flags |= 2;
        }
        if params.simulate_region_only && region.active {
            flags |= 4;
        }
        if region.shape == RegionShape::Box {
            flags |= 8;
        }
        if !flow_only && params.enable_wind_erosion {
            flags |= 16;
        }

        let mut springs_arr = [[0.0f32; 4]; 16];
        let spring_count = params.springs.len().min(16);
        for (i, sp) in params.springs.iter().take(16).enumerate() {
            springs_arr[i] = [sp.x, sp.z, sp.radius, sp.rate];
        }

        let wind_rad = params.wind_azimuth_deg.to_radians();
        let wind_dx = wind_rad.cos();
        let wind_dz = wind_rad.sin();

        let wg_x = (self.width + 7) / 8;
        let wg_y = (self.depth + 7) / 8;

        self.sim_time += params.dt * substeps as f32;
        let uniforms = SimUniforms {
            width: self.width,
            depth: self.depth,
            spring_count: spring_count as u32,
            flags,
            dt: params.dt,
            gravity: params.gravity,
            rain_rate: if flow_only { 0.0 } else { params.rain_rate },
            evaporation: if flow_only {
                (params.evaporation * 0.28).min(0.004)
            } else {
                params.evaporation
            },
            sediment_capacity: params.sediment_capacity,
            erosion_rate: if flow_only { 0.0 } else { params.erosion_rate },
            deposition_rate: if flow_only { 0.0 } else { params.deposition_rate },
            thermal_rate: if flow_only { 0.0 } else { params.thermal_rate },
            talus_angle: params.talus_angle,
            sea_level: world.sea_level,
            min_height: 2.0,
            max_height: (world.size_y as f32) - 4.0,
            region_rect: [
                region.center.x,
                region.center.z,
                region.radius_x,
                region.radius_z,
            ],
            region_extra: [region.feather, self.sim_time, 0.0, 0.0],
            wind_params: [
                wind_dx,
                wind_dz,
                params.wind_strength,
                if flow_only { 0.0 } else { params.wind_erosion_rate },
            ],
            wind_extra: [
                if flow_only { 0.0 } else { params.wind_deposition_rate },
                0.0,
                0.0,
                0.0,
            ],
            springs: springs_arr,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Sim Compute Encoder"),
        });

        for _ in 0..substeps {
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Sim Step"),
                    timestamp_writes: None,
                });
                cpass.set_bind_group(0, &self.bind_group, &[]);

                cpass.set_pipeline(&self.pipe_inflow);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);

                cpass.set_pipeline(&self.pipe_flux);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);

                cpass.set_pipeline(&self.pipe_erosion);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);

                cpass.set_pipeline(&self.pipe_advect);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);

                if params.enable_wind_erosion {
                    cpass.set_pipeline(&self.pipe_wind_erode);
                    cpass.dispatch_workgroups(wg_x, wg_y, 1);

                    cpass.set_pipeline(&self.pipe_wind_advect);
                    cpass.dispatch_workgroups(wg_x, wg_y, 1);
                }
            }
            self.total_steps += 1;
        }

        queue.submit(Some(encoder.finish()));
    }

    pub fn sync_to_world(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &mut VoxelWorld,
        region_mask: Option<(glam::Vec3, f32)>,
    ) {
        let cell_count = (self.width * self.depth) as usize;
        let bytes = (cell_count * std::mem::size_of::<[f32; 4]>()) as u64;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Sim Readback Encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.state_a, 0, &self.readback_state, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.vel_wear, 0, &self.readback_vel, 0, bytes);
        queue.submit(Some(encoder.finish()));

        let s_slice = self.readback_state.slice(..);
        let v_slice = self.readback_vel.slice(..);

        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        s_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        v_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });

        device.poll(wgpu::Maintain::Wait);
        if rx1.recv().ok().and_then(|r| r.ok()).is_some()
            && rx2.recv().ok().and_then(|r| r.ok()).is_some()
        {
            let s_data = s_slice.get_mapped_range();
            let v_data = v_slice.get_mapped_range();
            let states: &[[f32; 4]] = bytemuck::cast_slice(&s_data);
            let vels: &[[f32; 4]] = bytemuck::cast_slice(&v_data);

            let mut new_heights = Vec::with_capacity(cell_count);
            let mut water_depths = Vec::with_capacity(cell_count);
            let mut flow_wear = Vec::with_capacity(cell_count);

            for i in 0..cell_count {
                new_heights.push(states[i][0]);
                water_depths.push(states[i][1]);
                flow_wear.push(vels[i][2]);
            }

            drop(s_data);
            drop(v_data);
            self.readback_state.unmap();
            self.readback_vel.unmap();

            world.apply_surface_deltas(&new_heights, &water_depths, &flow_wear, region_mask);
        }
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
