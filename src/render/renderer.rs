use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::render::botanical_textures::synthesize_botanical_atlas;
use crate::render::camera::Camera;
use crate::render::flora::{
    build_all_flora_meshes, scatter_world_flora, scatter_world_flora_centered, FloraInstance,
    FloraMeshData, FloraVertex,
};
use crate::render::material_textures::synthesize_material_atlas;
use crate::render::palette::{ColorPalette, PaletteUniform};
use crate::sim::gpu_water::{GpuWaterSim, WaterSpring};
use crate::voxel::clipmap::{ClipmapBounds, ClipmapUpdate, StreamColKey, VoxelClipmapStreamer};
use crate::voxel::generator::{RegionSelection, RegionShape, WorldGenParams};
use crate::voxel::mesher::{ChunkMeshData, TerrainVertex};
use crate::voxel::world::VoxelWorld;

const SHADOW_MAP_SIZE: u32 = 4096;

fn default_true() -> bool {
    true
}
fn default_flora_density() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualParams {
    pub palette: ColorPalette,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub stylization: f32,
    pub detail: f32,
    pub wind_azimuth_deg: f32,
    pub fog_density: f32,
    pub wave_height: f32,
    pub water_clarity: f32,
    pub show_water: bool,
    pub infinite_ocean: bool,
    pub show_chunk_grid: bool,
    #[serde(default = "default_true")]
    pub show_flora: bool,
    #[serde(default = "default_flora_density")]
    pub flora_density: f32,
}

impl Default for VisualParams {
    fn default() -> Self {
        Self {
            palette: ColorPalette::AlpineMeadow,
            sun_azimuth_deg: 42.0,
            sun_elevation_deg: 24.0,
            stylization: 0.58,
            detail: 0.84,
            wind_azimuth_deg: 35.0,
            fog_density: 0.00072,
            wave_height: 0.24,
            water_clarity: 1.25,
            show_water: true,
            infinite_ocean: true,
            show_chunk_grid: false,
            show_flora: true,
            flora_density: 1.0,
        }
    }
}

impl VisualParams {
    pub fn sun_direction(&self) -> Vec3 {
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elevation_deg.clamp(4.0, 86.0).to_radians();
        Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos()).normalize()
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    world_info: [f32; 4],
    style_params: [f32; 4],
    region_rect: [f32; 4],
    region_extra: [f32; 4],
    cursor_ring: [f32; 4],
    viewport: [f32; 4],
    env_extra: [f32; 4],
    clip_hole: [f32; 4],
    spring_markers: [[f32; 4]; 8],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WaterVertex {
    grid_pos: [f32; 2],
    is_outer: f32,
}

pub struct LodMeshBuffers {
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub index_count: u32,
}

pub struct GpuChunkMesh {
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub center: Vec3,
    pub lod0: LodMeshBuffers,
    pub lod1: Option<LodMeshBuffers>,
    pub lod2: Option<LodMeshBuffers>,
}

pub struct GpuStreamChunk {
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub center: Vec3,
    pub buf: LodMeshBuffers,
}

struct GpuFloraLayer {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    inst_buf: Option<wgpu::Buffer>,
    inst_count: u32,
    cast_shadow: bool,
}

struct ScreenTargets {
    width: u32,
    height: u32,
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    hdr_copy_tex: wgpu::Texture,
    hdr_copy_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_copy_tex: wgpu::Texture,
    depth_copy_view: wgpu::TextureView,
    tonemap_bg: wgpu::BindGroup,
}

pub struct SceneRenderer {
    surface_format: wgpu::TextureFormat,
    frame_buf: wgpu::Buffer,
    palette_buf: wgpu::Buffer,

    shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,

    shared_bg: wgpu::BindGroup,
    shadow_pass_bg: wgpu::BindGroup,
    material_bg: wgpu::BindGroup,
    botanical_bg: wgpu::BindGroup,
    water_bgl: wgpu::BindGroupLayout,
    water_bg: wgpu::BindGroup,
    tonemap_bgl: wgpu::BindGroupLayout,

    shadow_pipe: wgpu::RenderPipeline,
    flora_shadow_pipe: wgpu::RenderPipeline,
    sky_pipe: wgpu::RenderPipeline,
    terrain_pipe: wgpu::RenderPipeline,
    flora_pipe: wgpu::RenderPipeline,
    water_pipe: wgpu::RenderPipeline,
    tonemap_pipe: wgpu::RenderPipeline,

    targets: ScreenTargets,
    chunk_meshes: Vec<Option<GpuChunkMesh>>,
    stream_cols: HashMap<StreamColKey, Vec<GpuStreamChunk>>,
    clipmap_bounds: ClipmapBounds,
    flora_layers: Vec<GpuFloraLayer>,

    water_inner_vb: wgpu::Buffer,
    water_inner_ib: wgpu::Buffer,
    water_inner_indices: u32,
    water_outer_vb: wgpu::Buffer,
    water_outer_ib: wgpu::Buffer,
    water_outer_indices: u32,

    pub total_triangles: usize,
    pub streamed_triangles: usize,
}

impl SceneRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        world: &VoxelWorld,
        sim: &GpuWaterSim,
    ) -> Self {
        let mut renderer = Self::new_without_flora(
            device,
            queue,
            surface_format,
            width,
            height,
            world,
            sim,
        );
        renderer.rebuild_flora(device, world, 1.0);
        renderer
    }

    pub fn new_without_flora(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        world: &VoxelWorld,
        sim: &GpuWaterSim,
    ) -> Self {
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Frame Uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_pal = ColorPalette::AlpineMeadow.to_uniform();
        let palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Palette Uniforms"),
            contents: bytemuck::bytes_of(&init_pal),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Shadow Map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow Comparison Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Linear Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Shared Bind Group 0: FrameUniforms + PaletteUniform + Shadow Map + Shadow Sampler
        let shared_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shared Render BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let shared_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shared Render BG"),
            layout: &shared_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: palette_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        // Water Bind Group 1: sim_state, sim_vel, scene_color_copy, scene_depth_copy, linear_sampler
        let water_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Water BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tonemap BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let targets = create_screen_targets(
            device,
            width.max(1),
            height.max(1),
            &tonemap_bgl,
            &linear_sampler,
        );

        let water_bg = create_water_bg(
            device,
            &water_bgl,
            sim,
            &targets.hdr_copy_view,
            &targets.depth_copy_view,
            &linear_sampler,
        );

        // Shaders & Pipelines
        let terrain_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as wgpu::BufferAddress,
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
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let shadow_pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow Pass BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shadow_pass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow Pass BG"),
            layout: &shadow_pass_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Shadow Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadow.wgsl").into()),
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Shadow PL"),
            bind_group_layouts: &[&shadow_pass_bgl],
            push_constant_ranges: &[],
        });
        let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Shadow Pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_main"),
                buffers: &[terrain_vbuf_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shadow_shader,
                entry_point: Some("fs_main"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        // Shared 2D Texture Array Bind Group Layout (used for both Terrain PBR Materials & Botanical Foliage Atlas!)
        let tex_array_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Texture Array PBR BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Material Aniso Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let bot_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Botanical Aniso Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let mat_atlas = synthesize_material_atlas();
        let mat_ar_view = upload_mip_tex_array(
            device,
            queue,
            "Terrain Material Albedo/Roughness",
            mat_atlas.size,
            &mat_atlas.albedo_rough_mips,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let mat_nha_view = upload_mip_tex_array(
            device,
            queue,
            "Terrain Material Normal/Height/AO",
            mat_atlas.size,
            &mat_atlas.normal_height_ao_mips,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let material_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Terrain Material BG"),
            layout: &tex_array_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&mat_ar_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mat_nha_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&mat_sampler) },
            ],
        });

        let bot_atlas = synthesize_botanical_atlas();
        let bot_aa_view = upload_mip_tex_array(
            device,
            queue,
            "Botanical Albedo/Alpha",
            bot_atlas.size,
            &bot_atlas.albedo_alpha_mips,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let bot_nsa_view = upload_mip_tex_array(
            device,
            queue,
            "Botanical Normal/SSS/AO",
            bot_atlas.size,
            &bot_atlas.normal_sss_ao_mips,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let botanical_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Botanical Atlas BG"),
            layout: &tex_array_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&bot_aa_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bot_nsa_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&bot_sampler) },
            ],
        });

        let flora_shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Flora Shadow Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/flora_shadow.wgsl").into()),
        });
        let flora_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Flora Shadow PL"),
            bind_group_layouts: &[&shadow_pass_bgl, &tex_array_bgl],
            push_constant_ranges: &[],
        });
        let flora_shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Flora Shadow Pipeline"),
            layout: Some(&flora_shadow_pl),
            vertex: wgpu::VertexState {
                module: &flora_shadow_shader,
                entry_point: Some("vs_main"),
                buffers: &[FloraVertex::desc(), FloraInstance::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &flora_shadow_shader,
                entry_point: Some("fs_main"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sky Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
        });
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sky PL"),
            bind_group_layouts: &[&shared_bgl],
            push_constant_ranges: &[],
        });
        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Sky Pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let terrain_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Terrain & Flora PBR PL"),
            bind_group_layouts: &[&shared_bgl, &tex_array_bgl],
            push_constant_ranges: &[],
        });

        let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Terrain Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/terrain.wgsl").into()),
        });
        let terrain_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Terrain Pipeline"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &terrain_shader,
                entry_point: Some("vs_main"),
                buffers: &[terrain_vbuf_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &terrain_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let flora_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Flora Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/flora.wgsl").into()),
        });
        let flora_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Flora Pipeline"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &flora_shader,
                entry_point: Some("vs_main"),
                buffers: &[FloraVertex::desc(), FloraInstance::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &flora_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Water Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/water.wgsl").into()),
        });
        let water_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Water PL"),
            bind_group_layouts: &[&shared_bgl, &water_bgl],
            push_constant_ranges: &[],
        });
        let water_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Water Pipeline"),
            layout: Some(&water_pl),
            vertex: wgpu::VertexState {
                module: &water_shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<WaterVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: 8,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32,
                        },
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &water_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let tonemap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tonemap Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/tonemap.wgsl").into()),
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tonemap PL"),
            bind_group_layouts: &[&tonemap_bgl],
            push_constant_ranges: &[],
        });
        let tonemap_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tonemap Pipeline"),
            layout: Some(&tonemap_pl),
            vertex: wgpu::VertexState {
                module: &tonemap_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let (water_inner_vb, water_inner_ib, water_inner_indices) =
            build_inner_water_grid(device, world.size_x, world.size_z);
        let (water_outer_vb, water_outer_ib, water_outer_indices) =
            build_outer_ocean_skirt(device, world.size_x as f32, world.size_z as f32);

        let chunk_meshes = (0..world.chunks.len()).map(|_| None).collect();

        let make_flora_layer = |mesh: FloraMeshData, cast_shadow: bool, label: &str| -> GpuFloraLayer {
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&mesh.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            GpuFloraLayer {
                vb,
                ib,
                index_count: mesh.indices.len() as u32,
                inst_buf: None,
                inst_count: 0,
                cast_shadow,
            }
        };
        let flora_layers: Vec<GpuFloraLayer> = build_all_flora_meshes()
            .into_iter()
            .map(|(mesh, cast_shadow, label)| make_flora_layer(mesh, cast_shadow, label))
            .collect();

        Self {
            surface_format,
            frame_buf,
            palette_buf,
            shadow_tex,
            shadow_view,
            shadow_sampler,
            linear_sampler,
            shared_bg,
            shadow_pass_bg,
            material_bg,
            botanical_bg,
            water_bgl,
            water_bg,
            tonemap_bgl,
            shadow_pipe,
            flora_shadow_pipe,
            sky_pipe,
            terrain_pipe,
            flora_pipe,
            water_pipe,
            tonemap_pipe,
            targets,
            chunk_meshes,
            stream_cols: HashMap::new(),
            clipmap_bounds: ClipmapBounds::default(),
            flora_layers,
            water_inner_vb,
            water_inner_ib,
            water_inner_indices,
            water_outer_vb,
            water_outer_ib,
            water_outer_indices,
            total_triangles: 0,
            streamed_triangles: 0,
        }
    }

    pub fn clear_clipmap(&mut self) {
        self.stream_cols.clear();
        self.clipmap_bounds = ClipmapBounds::default();
        self.streamed_triangles = 0;
    }

    pub fn apply_clipmap_update(&mut self, device: &wgpu::Device, update: &ClipmapUpdate) {
        self.clipmap_bounds = update.bounds;
        for k in &update.remove_cols {
            if let Some(old_chunks) = self.stream_cols.remove(k) {
                for ch in old_chunks {
                    self.streamed_triangles = self
                        .streamed_triangles
                        .saturating_sub(ch.buf.index_count as usize / 3);
                }
            }
        }
        for (k, meshes) in &update.add_cols {
            if let Some(old_chunks) = self.stream_cols.remove(k) {
                for ch in old_chunks {
                    self.streamed_triangles = self
                        .streamed_triangles
                        .saturating_sub(ch.buf.index_count as usize / 3);
                }
            }
            let mut gpu_chunks = Vec::with_capacity(meshes.len());
            for m in meshes {
                if m.vertices.is_empty() || m.indices.is_empty() {
                    continue;
                }
                let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Stream Clipmap VB"),
                    contents: bytemuck::cast_slice(&m.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Stream Clipmap IB"),
                    contents: bytemuck::cast_slice(&m.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let ic = m.indices.len() as u32;
                self.streamed_triangles += ic as usize / 3;
                let aabb_min = Vec3::from_array(m.aabb_min);
                let aabb_max = Vec3::from_array(m.aabb_max);
                gpu_chunks.push(GpuStreamChunk {
                    aabb_min,
                    aabb_max,
                    center: (aabb_min + aabb_max) * 0.5,
                    buf: LodMeshBuffers {
                        vertex_buf,
                        index_buf,
                        index_count: ic,
                    },
                });
            }
            self.stream_cols.insert(*k, gpu_chunks);
        }
    }

    pub fn rebuild_flora(&mut self, device: &wgpu::Device, world: &VoxelWorld, density: f32) {
        let scatter = scatter_world_flora(world, density);
        self.set_custom_flora(device, &scatter.layers);
    }

    pub fn rebuild_flora_around(
        &mut self,
        device: &wgpu::Device,
        world: &VoxelWorld,
        density: f32,
        focus_xz_m: glam::Vec2,
    ) {
        let scatter = scatter_world_flora_centered(world, density, focus_xz_m, None);
        self.set_custom_flora(device, &scatter.layers);
    }

    pub fn rebuild_flora_with_clipmap(
        &mut self,
        device: &wgpu::Device,
        world: &VoxelWorld,
        density: f32,
        focus_xz_m: glam::Vec2,
        clipmap: Option<(&VoxelClipmapStreamer, &WorldGenParams)>,
    ) {
        let scatter = scatter_world_flora_centered(world, density, focus_xz_m, clipmap);
        self.set_custom_flora(device, &scatter.layers);
    }

    pub fn set_custom_flora(&mut self, device: &wgpu::Device, layers: &[Vec<FloraInstance>]) {
        for (idx, layer) in self.flora_layers.iter_mut().enumerate() {
            let insts = layers.get(idx).map(|v| v.as_slice()).unwrap_or(&[]);
            layer.inst_count = insts.len() as u32;
            if insts.is_empty() {
                layer.inst_buf = None;
            } else {
                layer.inst_buf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Flora Instance Buffer"),
                    contents: bytemuck::cast_slice(insts),
                    usage: wgpu::BufferUsages::VERTEX,
                }));
            }
        }
    }

    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        sim: &GpuWaterSim,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width == w && self.targets.height == h {
            return;
        }
        self.targets =
            create_screen_targets(device, w, h, &self.tonemap_bgl, &self.linear_sampler);
        self.water_bg = create_water_bg(
            device,
            &self.water_bgl,
            sim,
            &self.targets.hdr_copy_view,
            &self.targets.depth_copy_view,
            &self.linear_sampler,
        );
    }

    pub fn rebuild_for_world(&mut self, device: &wgpu::Device, world: &VoxelWorld, sim: &GpuWaterSim) {
        self.chunk_meshes = (0..world.chunks.len()).map(|_| None).collect();
        self.total_triangles = 0;
        self.clear_clipmap();
        let (ivb, iib, ic) = build_inner_water_grid(device, world.size_x, world.size_z);
        self.water_inner_vb = ivb;
        self.water_inner_ib = iib;
        self.water_inner_indices = ic;
        let (ovb, oib, oc) = build_outer_ocean_skirt(device, world.size_x as f32, world.size_z as f32);
        self.water_outer_vb = ovb;
        self.water_outer_ib = oib;
        self.water_outer_indices = oc;
        self.water_bg = create_water_bg(
            device,
            &self.water_bgl,
            sim,
            &self.targets.hdr_copy_view,
            &self.targets.depth_copy_view,
            &self.linear_sampler,
        );
    }

    pub fn upload_chunk_meshes(&mut self, device: &wgpu::Device, meshes: &[ChunkMeshData]) {
        let upload_lod = |verts: &[TerrainVertex], idxs: &[u32], label: &str| -> Option<LodMeshBuffers> {
            if verts.is_empty() || idxs.is_empty() {
                return None;
            }
            let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(idxs),
                usage: wgpu::BufferUsages::INDEX,
            });
            Some(LodMeshBuffers {
                vertex_buf,
                index_buf,
                index_count: idxs.len() as u32,
            })
        };

        for m in meshes {
            if m.chunk_index >= self.chunk_meshes.len() {
                continue;
            }
            if let Some(old) = &self.chunk_meshes[m.chunk_index] {
                self.total_triangles = self
                    .total_triangles
                    .saturating_sub(old.lod0.index_count as usize / 3);
            }
            let Some(lod0) = upload_lod(&m.vertices, &m.indices, "Chunk LOD0") else {
                self.chunk_meshes[m.chunk_index] = None;
                continue;
            };
            let lod1 = upload_lod(&m.lod1_vertices, &m.lod1_indices, "Chunk LOD1");
            let lod2 = upload_lod(&m.lod2_vertices, &m.lod2_indices, "Chunk LOD2");
            let aabb_min = Vec3::from_array(m.aabb_min);
            let aabb_max = Vec3::from_array(m.aabb_max);
            self.total_triangles += lod0.index_count as usize / 3;
            self.chunk_meshes[m.chunk_index] = Some(GpuChunkMesh {
                aabb_min,
                aabb_max,
                center: (aabb_min + aabb_max) * 0.5,
                lod0,
                lod1,
                lod2,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        camera: &Camera,
        world: &VoxelWorld,
        visual: &VisualParams,
        region: &RegionSelection,
        cursor_ring: [f32; 4],
        springs: &[WaterSpring],
        time: f32,
    ) {
        let vp = camera.view_proj();
        let inv_vp = vp.inverse();
        let sun_dir = visual.sun_direction();
        let eye = camera.eye();
        let frustum = camera.frustum_planes();

        // Camera-Adaptive Texel-Snapped 4K Shadow Frustum:
        // Keeps crisp 8cm dappled shadows up close on 4km continents AND widens smoothly when zoomed out!
        let world_extent = (world.size_x.max(world.size_z) as f32) * world.voxel_scale;
        let world_center = Vec3::new(
            world.size_x as f32 * 0.5 * world.voxel_scale,
            world.size_y as f32 * 0.4 * world.voxel_scale,
            world.size_z as f32 * 0.5 * world.voxel_scale,
        );
        let full_radius = world_extent * 0.72;
        let adaptive_radius = (camera.distance * 1.75).clamp(165.0, full_radius);
        let focus = if adaptive_radius >= full_radius * 0.85 {
            world_center
        } else {
            // Snap shadow center in world space to coarse texel increments to prevent shadow swimming!
            let snap = (adaptive_radius * 2.0 / SHADOW_MAP_SIZE as f32) * 8.0;
            Vec3::new(
                (camera.target.x / snap).round() * snap,
                (camera.target.y / snap).round() * snap,
                (camera.target.z / snap).round() * snap,
            )
        };
        let radius = adaptive_radius;
        let light_pos = focus + sun_dir * (radius * 2.0).max(world.size_y as f32 * world.voxel_scale * 2.2);
        let light_view = Mat4::look_at_rh(light_pos, focus, Vec3::Y);
        let light_proj = Mat4::orthographic_rh(
            -radius,
            radius,
            -radius,
            radius,
            10.0,
            (radius * 4.6).max(world_extent * 1.8),
        );
        let light_vp = light_proj * light_view;

        // Distance thresholds for 3-level Chunk LOD (scales gracefully with world voxel scale!)
        let lod1_dist = 280.0 * world.voxel_scale.sqrt();
        let lod2_dist = 720.0 * world.voxel_scale.sqrt();

        let mut spring_markers = [[0.0f32; 4]; 8];
        for (i, sp) in springs.iter().take(8).enumerate() {
            spring_markers[i] = [sp.x * world.voxel_scale, 0.0, sp.z * world.voxel_scale, 1.0];
        }

        let frame_u = FrameUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            camera_pos: [camera.eye().x, camera.eye().y, camera.eye().z, time],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, world.sea_level * world.voxel_scale],
            world_info: [
                world.size_x as f32,
                world.size_y as f32,
                world.size_z as f32,
                world.voxel_scale,
            ],
            style_params: [
                visual.stylization,
                visual.fog_density,
                visual.wave_height,
                visual.water_clarity,
            ],
            region_rect: [
                region.center.x * world.voxel_scale,
                region.center.z * world.voxel_scale,
                region.radius_x * world.voxel_scale,
                region.radius_z * world.voxel_scale,
            ],
            region_extra: [
                if region.active { 1.0 } else { 0.0 },
                region.feather,
                if region.shape == RegionShape::Box { 1.0 } else { 0.0 },
                if visual.show_chunk_grid { 1.0 } else { 0.0 },
            ],
            cursor_ring,
            viewport: [
                self.targets.width as f32,
                self.targets.height as f32,
                camera.near,
                camera.far,
            ],
            env_extra: [
                world.snow_line * world.voxel_scale,
                visual.detail.clamp(0.0, 1.0),
                visual.wind_azimuth_deg.to_radians().cos(),
                visual.wind_azimuth_deg.to_radians().sin(),
            ],
            clip_hole: self.clipmap_bounds.to_uniform(),
            spring_markers,
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_u));

        let pal_u: PaletteUniform = visual.palette.to_uniform();
        queue.write_buffer(&self.palette_buf, 0, bytemuck::bytes_of(&pal_u));

        // 1. Directional Shadow Map Pass
        {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Shadow Pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            spass.set_pipeline(&self.shadow_pipe);
            spass.set_bind_group(0, &self.shadow_pass_bg, &[]);
            let shadow_cull_r = radius * 1.55;
            let clip_active = self.clipmap_bounds.active;
            let hole_min_x = self.clipmap_bounds.center_x - self.clipmap_bounds.outer_half + 1.0;
            let hole_max_x = self.clipmap_bounds.center_x + self.clipmap_bounds.outer_half - 1.0;
            let hole_min_z = self.clipmap_bounds.center_z - self.clipmap_bounds.outer_half + 1.0;
            let hole_max_z = self.clipmap_bounds.center_z + self.clipmap_bounds.outer_half - 1.0;

            // Cast crisp 1m & 4m shadows from streamed nested clipmap chunks!
            if clip_active {
                for chunks in self.stream_cols.values() {
                    for ch in chunks {
                        if (ch.center - focus).length() > shadow_cull_r {
                            continue;
                        }
                        spass.set_vertex_buffer(0, ch.buf.vertex_buf.slice(..));
                        spass.set_index_buffer(ch.buf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        spass.draw_indexed(0..ch.buf.index_count, 0, 0..1);
                    }
                }
            }
            for mesh in self.chunk_meshes.iter().flatten() {
                // Skip macro chunks completely outside shadow frustum or fully inside the streamed detail hole!
                if (mesh.center - focus).length() > shadow_cull_r {
                    continue;
                }
                if clip_active
                    && mesh.aabb_min.x >= hole_min_x
                    && mesh.aabb_max.x <= hole_max_x
                    && mesh.aabb_min.z >= hole_min_z
                    && mesh.aabb_max.z <= hole_max_z
                {
                    continue;
                }
                let d_eye = (mesh.center - eye).length();
                let buf = if d_eye > lod2_dist {
                    mesh.lod2.as_ref().or(mesh.lod1.as_ref()).unwrap_or(&mesh.lod0)
                } else if d_eye > lod1_dist * 0.75 {
                    mesh.lod1.as_ref().unwrap_or(&mesh.lod0)
                } else {
                    &mesh.lod0
                };
                spass.set_vertex_buffer(0, buf.vertex_buf.slice(..));
                spass.set_index_buffer(buf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                spass.draw_indexed(0..buf.index_count, 0, 0..1);
            }
            if visual.show_flora {
                spass.set_pipeline(&self.flora_shadow_pipe);
                spass.set_bind_group(0, &self.shadow_pass_bg, &[]);
                spass.set_bind_group(1, &self.botanical_bg, &[]);
                for layer in &self.flora_layers {
                    if layer.cast_shadow && layer.inst_count > 0 {
                        if let Some(ibuf) = &layer.inst_buf {
                            spass.set_vertex_buffer(0, layer.vb.slice(..));
                            spass.set_vertex_buffer(1, ibuf.slice(..));
                            spass.set_index_buffer(layer.ib.slice(..), wgpu::IndexFormat::Uint32);
                            spass.draw_indexed(0..layer.index_count, 0, 0..layer.inst_count);
                        }
                    }
                }
            }
        }

        // 2. Opaque HDR Pass: Sky Dome + Stylized Voxel Terrain
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Opaque Terrain & Sky Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.1,
                            g: 0.2,
                            b: 0.35,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // Sky dome
            rpass.set_pipeline(&self.sky_pipe);
            rpass.set_bind_group(0, &self.shared_bg, &[]);
            rpass.draw(0..3, 0..1);

            // Stylized voxel terrain chunks with 6-plane View-Frustum Culling + Nested 1m/4m Clipmap + 3-Level Macro LOD!
            rpass.set_pipeline(&self.terrain_pipe);
            rpass.set_bind_group(0, &self.shared_bg, &[]);
            rpass.set_bind_group(1, &self.material_bg, &[]);
            let clip_active = self.clipmap_bounds.active;
            let hole_min_x = self.clipmap_bounds.center_x - self.clipmap_bounds.outer_half + 1.0;
            let hole_max_x = self.clipmap_bounds.center_x + self.clipmap_bounds.outer_half - 1.0;
            let hole_min_z = self.clipmap_bounds.center_z - self.clipmap_bounds.outer_half + 1.0;
            let hole_max_z = self.clipmap_bounds.center_z + self.clipmap_bounds.outer_half - 1.0;

            // 2a. Streamed Ring-0 (1m/voxel) & Ring-1 (4m/voxel) high-detail chunks around camera!
            if clip_active {
                for chunks in self.stream_cols.values() {
                    for ch in chunks {
                        if !Camera::aabb_visible(&frustum, ch.aabb_min, ch.aabb_max) {
                            continue;
                        }
                        rpass.set_vertex_buffer(0, ch.buf.vertex_buf.slice(..));
                        rpass.set_index_buffer(ch.buf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..ch.buf.index_count, 0, 0..1);
                    }
                }
            }
            // 2b. Macro continent chunks (skipping chunks fully inside streamed detail hole; straddling chunks discard in FS!)
            for mesh in self.chunk_meshes.iter().flatten() {
                if !Camera::aabb_visible(&frustum, mesh.aabb_min, mesh.aabb_max) {
                    continue;
                }
                if clip_active
                    && mesh.aabb_min.x >= hole_min_x
                    && mesh.aabb_max.x <= hole_max_x
                    && mesh.aabb_min.z >= hole_min_z
                    && mesh.aabb_max.z <= hole_max_z
                {
                    continue;
                }
                let d_eye = (mesh.center - eye).length();
                let buf = if d_eye > lod2_dist {
                    mesh.lod2.as_ref().or(mesh.lod1.as_ref()).unwrap_or(&mesh.lod0)
                } else if d_eye > lod1_dist {
                    mesh.lod1.as_ref().unwrap_or(&mesh.lod0)
                } else {
                    &mesh.lod0
                };
                rpass.set_vertex_buffer(0, buf.vertex_buf.slice(..));
                rpass.set_index_buffer(buf.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..buf.index_count, 0, 0..1);
            }

            // High-detail GPU-instanced 3D Trees & Assorted Botanical Foliage (10-layer 512x512 Botanical Atlas!)
            if visual.show_flora {
                rpass.set_pipeline(&self.flora_pipe);
                rpass.set_bind_group(0, &self.shared_bg, &[]);
                rpass.set_bind_group(1, &self.botanical_bg, &[]);
                for layer in &self.flora_layers {
                    if layer.inst_count > 0 {
                        if let Some(ibuf) = &layer.inst_buf {
                            rpass.set_vertex_buffer(0, layer.vb.slice(..));
                            rpass.set_vertex_buffer(1, ibuf.slice(..));
                            rpass.set_index_buffer(layer.ib.slice(..), wgpu::IndexFormat::Uint32);
                            rpass.draw_indexed(0..layer.index_count, 0, 0..layer.inst_count);
                        }
                    }
                }
            }
        }

        // 3. Copy HDR color + depth for Water Refraction & Beer-Lambert Depth Absorption, then draw Water
        if visual.show_water {
            let ext = wgpu::Extent3d {
                width: self.targets.width,
                height: self.targets.height,
                depth_or_array_layers: 1,
            };
            encoder.copy_texture_to_texture(
                self.targets.hdr_tex.as_image_copy(),
                self.targets.hdr_copy_tex.as_image_copy(),
                ext,
            );
            encoder.copy_texture_to_texture(
                self.targets.depth_tex.as_image_copy(),
                self.targets.depth_copy_tex.as_image_copy(),
                ext,
            );

            let mut wpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Realistic Water Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            wpass.set_pipeline(&self.water_pipe);
            wpass.set_bind_group(0, &self.shared_bg, &[]);
            wpass.set_bind_group(1, &self.water_bg, &[]);

            // Dynamic interior water surface (rivers, lakes, cascades, coast)
            wpass.set_vertex_buffer(0, self.water_inner_vb.slice(..));
            wpass.set_index_buffer(self.water_inner_ib.slice(..), wgpu::IndexFormat::Uint32);
            wpass.draw_indexed(0..self.water_inner_indices, 0, 0..1);

            // Optional infinite horizon ocean skirt
            if visual.infinite_ocean {
                wpass.set_vertex_buffer(0, self.water_outer_vb.slice(..));
                wpass.set_index_buffer(self.water_outer_ib.slice(..), wgpu::IndexFormat::Uint32);
                wpass.draw_indexed(0..self.water_outer_indices, 0, 0..1);
            }
        }

        // 4. Fullscreen ACES Filmic Tone Mapping Pass into final swapchain/screenshot target
        {
            let mut tpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Tonemap Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            tpass.set_pipeline(&self.tonemap_pipe);
            tpass.set_bind_group(0, &self.targets.tonemap_bg, &[]);
            tpass.draw(0..3, 0..1);
        }
    }

    /// Render a clean PNG screenshot offscreen at the current viewport dimensions (for CLI or UI snapshot!)
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &std::path::Path,
        camera: &Camera,
        world: &VoxelWorld,
        visual: &VisualParams,
        region: &RegionSelection,
        springs: &[WaterSpring],
        time: f32,
    ) -> Result<(), String> {
        let w = self.targets.width;
        let h = self.targets.height;

        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Screenshot Output Tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let bytes_per_pixel = 4u32;
        let unpadded_row = w * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = ((unpadded_row + align - 1) / align) * align;

        let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Screenshot Readback Buffer"),
            size: (padded_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Screenshot Encoder"),
        });
        self.render(
            &mut encoder,
            queue,
            &out_view,
            camera,
            world,
            visual,
            region,
            [0.0; 4],
            springs,
            time,
        );
        encoder.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("{:?}", e))?;

        let raw = slice.get_mapped_range();
        let is_bgra = matches!(
            self.surface_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let src_row = &raw[(y * padded_row) as usize..(y * padded_row + unpadded_row) as usize];
            let dst_row = &mut rgba[(y * unpadded_row) as usize..((y + 1) * unpadded_row) as usize];
            if is_bgra {
                for x in 0..w as usize {
                    dst_row[x * 4] = src_row[x * 4 + 2];
                    dst_row[x * 4 + 1] = src_row[x * 4 + 1];
                    dst_row[x * 4 + 2] = src_row[x * 4];
                    dst_row[x * 4 + 3] = 255;
                }
            } else {
                dst_row.copy_from_slice(src_row);
            }
        }
        drop(raw);
        read_buf.unmap();

        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let mut png_enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        png_enc.set_color(png::ColorType::Rgba);
        png_enc.set_depth(png::BitDepth::Eight);
        let mut writer = png_enc.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(&rgba).map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn create_screen_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    tonemap_bgl: &wgpu::BindGroupLayout,
    linear_sampler: &wgpu::Sampler,
) -> ScreenTargets {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };

    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("HDR Scene Color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&Default::default());

    let hdr_copy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("HDR Scene Copy"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let hdr_copy_view = hdr_copy_tex.create_view(&Default::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Scene Depth"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());

    let depth_copy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Scene Depth Copy"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let depth_copy_view = depth_copy_tex.create_view(&Default::default());

    let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Tonemap BG"),
        layout: tonemap_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
        ],
    });

    ScreenTargets {
        width,
        height,
        hdr_tex,
        hdr_view,
        hdr_copy_tex,
        hdr_copy_view,
        depth_tex,
        depth_view,
        depth_copy_tex,
        depth_copy_view,
        tonemap_bg,
    }
}

fn create_water_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sim: &GpuWaterSim,
    hdr_copy_view: &wgpu::TextureView,
    depth_copy_view: &wgpu::TextureView,
    linear_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Water BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: sim.state_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sim.vel_wear.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(hdr_copy_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(depth_copy_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
        ],
    })
}

/// High-density inner water mesh (subdivided up to ~512x512) for razor-smooth 3D Gerstner & surf rollers
fn build_inner_water_grid(
    device: &wgpu::Device,
    size_x: usize,
    size_z: usize,
) -> (wgpu::Buffer, wgpu::Buffer, u32) {
    let sub = if size_x <= 256 { 2usize } else { 1usize };
    let nx = ((size_x - 1) * sub + 1).max(2);
    let nz = ((size_z - 1) * sub + 1).max(2);
    // For 384/512 worlds, cap density around 512x512 (~0.75 voxel spacing) for crisp 3D surf waves at 60 FPS!
    let gx_count = if sub == 1 && size_x <= 384 { 512usize } else { nx };
    let gz_count = if sub == 1 && size_z <= 384 { 512usize } else { nz };

    let max_x = (size_x - 1) as f32;
    let max_z = (size_z - 1) as f32;

    let mut verts = Vec::with_capacity(gx_count * gz_count);
    for iz in 0..gz_count {
        let fz = (iz as f32 / (gz_count - 1) as f32) * max_z;
        for ix in 0..gx_count {
            let fx = (ix as f32 / (gx_count - 1) as f32) * max_x;
            verts.push(WaterVertex {
                grid_pos: [fx, fz],
                is_outer: 0.0,
            });
        }
    }
    let mut indices = Vec::with_capacity((gx_count - 1) * (gz_count - 1) * 6);
    for z in 0..(gz_count - 1) {
        for x in 0..(gx_count - 1) {
            let i00 = (x + z * gx_count) as u32;
            let i10 = (x + 1 + z * gx_count) as u32;
            let i01 = (x + (z + 1) * gx_count) as u32;
            let i11 = (x + 1 + (z + 1) * gx_count) as u32;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }

    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Water Inner VB"),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Water Inner IB"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    (vb, ib, indices.len() as u32)
}

/// Builds a seamless subdivided skirt extending 1400 units past the voxel bounds for infinite horizon ocean
fn build_outer_ocean_skirt(
    device: &wgpu::Device,
    w: f32,
    d: f32,
) -> (wgpu::Buffer, wgpu::Buffer, u32) {
    let pad = 5200.0;
    let ring = 120.0;
    let xs = [-pad, -ring, 0.0, w - 1.0, w - 1.0 + ring, w - 1.0 + pad];
    let zs = [-pad, -ring, 0.0, d - 1.0, d - 1.0 + ring, d - 1.0 + pad];
    let cols = xs.len() as u32;
    let mut verts = Vec::with_capacity(xs.len() * zs.len());
    for &z in &zs {
        for &x in &xs {
            verts.push(WaterVertex {
                grid_pos: [x, z],
                is_outer: 1.0,
            });
        }
    }

    // Skip center rectangle (rx == 2 && rz == 2) covered by the high-res inner water grid
    let mut indices = Vec::new();
    for rz in 0..(cols - 1) {
        for rx in 0..(cols - 1) {
            if rx == 2 && rz == 2 {
                continue;
            }
            let i00 = rx + rz * cols;
            let i10 = (rx + 1) + rz * cols;
            let i01 = rx + (rz + 1) * cols;
            let i11 = (rx + 1) + (rz + 1) * cols;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }

    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Water Outer VB"),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Water Outer IB"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    (vb, ib, indices.len() as u32)
}

/// Uploads a multi-layer mipmapped 2D texture array directly to GPU VRAM
fn upload_mip_tex_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: u32,
    layers_mips: &[Vec<Vec<u8>>],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    let layer_count = layers_mips.len() as u32;
    let mip_count = layers_mips.first().map(|m| m.len() as u32).unwrap_or(1);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layer_count,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    for (layer_idx, mips) in layers_mips.iter().enumerate() {
        let mut mw = size;
        let mut mh = size;
        for (mip_level, data) in mips.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer_idx as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw * 4),
                    rows_per_image: Some(mh),
                },
                wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
            );
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }
    }

    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}
