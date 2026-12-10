use egui::{Color32, CornerRadius, RichText, Stroke, Vec2 as EguiVec2};

use crate::export::glb::GlbExportOptions;
use crate::render::palette::ColorPalette;
use crate::render::renderer::VisualParams;
use crate::sim::gpu_water::PhysicsParams;
use crate::voxel::generator::{
    BlendMode, RegionSelection, RegionShape, RegionStamp, RegionStampParams, SculptBrush,
    WorldGenParams, WorldPreset,
};
use crate::voxel::world::{VoxelMat, WorldResolution};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionTool {
    RegionSelect,
    Sculpt,
    PlaceSpring,
    OrbitOnly,
}

impl InteractionTool {
    pub fn name(self) -> &'static str {
        match self {
            Self::RegionSelect => "Region Select",
            Self::Sculpt => "Voxel Sculpt",
            Self::PlaceSpring => "Water Spring",
            Self::OrbitOnly => "Camera Only",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudioTab {
    Region,
    World,
    Physics,
    Sculpt,
    StyleExport,
}

#[derive(Default)]
pub struct UiActions {
    pub generate_world: bool,
    pub change_resolution: Option<WorldResolution>,
    pub regenerate_region: bool,
    pub regenerate_region_with_erosion: bool,
    pub toggle_physics_mode: Option<bool>,
    pub step_physics_burst: u32,
    pub step_wind_burst: u32,
    pub bake_physics_to_voxels: bool,
    pub regrow_biomes: bool,
    pub reset_water_sim: bool,
    pub auto_place_springs: bool,
    pub clear_springs: bool,
    pub undo: bool,
    pub redo: bool,
    pub export_glb: bool,
    pub save_project: bool,
    pub load_project: bool,
    pub save_screenshot: bool,
    pub sea_level_changed: bool,
    pub rebuild_flora: bool,
    pub reset_camera: bool,
    pub clipmap_toggled: bool,
}

pub struct StudioUiState {
    pub active_tab: StudioTab,
    pub tool: InteractionTool,
    pub brush: SculptBrush,
    pub brush_radius: f32,
    pub brush_strength: f32,
    pub paint_mat: VoxelMat,
    pub export_opts: GlbExportOptions,
    pub status_message: String,
    pub panel_collapsed: bool,
}

impl Default for StudioUiState {
    fn default() -> Self {
        Self {
            active_tab: StudioTab::Region,
            tool: InteractionTool::RegionSelect,
            brush: SculptBrush::Raise,
            brush_radius: 10.0,
            brush_strength: 0.75,
            paint_mat: VoxelMat::Auto,
            export_opts: GlbExportOptions::default(),
            status_message: "Left-drag on terrain to select a region, then click Regenerate!"
                .to_string(),
            panel_collapsed: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_studio_ui(
    ctx: &egui::Context,
    ui_state: &mut StudioUiState,
    resolution: WorldResolution,
    world_gen: &mut WorldGenParams,
    region: &mut RegionSelection,
    stamp_params: &mut RegionStampParams,
    physics: &mut PhysicsParams,
    visual: &mut VisualParams,
    sea_level: &mut f32,
    max_y: f32,
    fps: f32,
    triangles: usize,
    sim_steps: u64,
    clipmap_enabled: &mut bool,
    clipmap_active: bool,
    undo_label: Option<&str>,
    redo_label: Option<&str>,
) -> UiActions {
    let mut actions = UiActions::default();

    // Apply sleek dark studio styling
    let mut style = (*ctx.style()).clone();
    style.visuals.window_fill = Color32::from_rgba_unmultiplied(15, 19, 27, 236);
    style.visuals.panel_fill = Color32::from_rgba_unmultiplied(14, 18, 26, 232);
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(28, 35, 48);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(39, 52, 72);
    style.visuals.widgets.active.bg_fill = Color32::from_rgb(26, 132, 152);
    style.visuals.selection.bg_fill = Color32::from_rgb(24, 146, 168);
    style.visuals.window_corner_radius = CornerRadius::same(8);
    ctx.set_style(style);

    // =========================================================================
    // Top Studio Bar
    // =========================================================================
    egui::TopBottomPanel::top("top_bar")
        .exact_height(38.0)
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    RichText::new("TERRAVOX")
                        .strong()
                        .size(15.0)
                        .color(Color32::from_rgb(80, 224, 240)),
                );
                ui.label(
                    RichText::new(format!("STUDIO v{}", env!("CARGO_PKG_VERSION")))
                        .size(11.0)
                        .color(Color32::from_rgb(155, 175, 195)),
                );
                ui.separator();

                // Tool quick-select pills
                for tool in [
                    InteractionTool::RegionSelect,
                    InteractionTool::Sculpt,
                    InteractionTool::PlaceSpring,
                    InteractionTool::OrbitOnly,
                ] {
                    let selected = ui_state.tool == tool;
                    let btn = egui::Button::new(
                        RichText::new(tool.name()).size(12.0).color(if selected {
                            Color32::WHITE
                        } else {
                            Color32::LIGHT_GRAY
                        }),
                    )
                    .fill(if selected {
                        Color32::from_rgb(24, 134, 156)
                    } else {
                        Color32::from_rgb(28, 35, 48)
                    });
                    if ui.add(btn).clicked() {
                        ui_state.tool = tool;
                        match tool {
                            InteractionTool::RegionSelect => ui_state.active_tab = StudioTab::Region,
                            InteractionTool::Sculpt => ui_state.active_tab = StudioTab::Sculpt,
                            InteractionTool::PlaceSpring => ui_state.active_tab = StudioTab::Physics,
                            InteractionTool::OrbitOnly => {}
                        }
                    }
                }

                ui.separator();

                // Master Physics Mode Toggle Pill
                let phys_on = physics.physics_enabled;
                let phys_text = if phys_on {
                    "PHYSICS SIM: ON"
                } else {
                    "MODE: FAST PROCEDURAL"
                };
                let phys_btn = egui::Button::new(RichText::new(phys_text).strong().size(12.0))
                    .fill(if phys_on {
                        Color32::from_rgb(22, 138, 96)
                    } else {
                        Color32::from_rgb(48, 56, 72)
                    });
                if ui
                    .add(phys_btn)
                    .on_hover_text("Toggle GPU hydraulic/thermal erosion & live flowing water")
                    .clicked()
                {
                    actions.toggle_physics_mode = Some(!phys_on);
                }

                ui.separator();

                // Undo / Redo
                let undo_btn = ui.add_enabled(undo_label.is_some(), egui::Button::new("Undo"));
                if undo_btn
                    .on_hover_text(undo_label.unwrap_or("Nothing to undo (Ctrl+Z)"))
                    .clicked()
                {
                    actions.undo = true;
                }
                let redo_btn = ui.add_enabled(redo_label.is_some(), egui::Button::new("Redo"));
                if redo_btn
                    .on_hover_text(redo_label.unwrap_or("Nothing to redo (Ctrl+Y)"))
                    .clicked()
                {
                    actions.redo = true;
                }

                if ui.button("Reset Cam").clicked() {
                    actions.reset_camera = true;
                }

                ui.separator();
                ui.label(RichText::new("Detail").size(12.0).color(Color32::from_rgb(255, 206, 105)));
                if ui
                    .add(
                        egui::Slider::new(&mut visual.detail, 0.0..=1.0)
                            .show_value(false)
                            .fixed_decimals(2),
                    )
                    .on_hover_text("Live Surface & Geometry Fidelity (0 = Smooth Stylized, 1 = Ultra High-Fidelity)")
                    .changed()
                {
                    world_gen.detail = visual.detail;
                }
                ui.label(
                    RichText::new(format!("{:.0}%", visual.detail * 100.0))
                        .monospace()
                        .size(11.5)
                        .color(Color32::from_rgb(255, 206, 105)),
                );

                // Right-aligned live performance stats
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button(if ui_state.panel_collapsed { "Show Panel" } else { "Hide Panel" })
                        .clicked()
                    {
                        ui_state.panel_collapsed = !ui_state.panel_collapsed;
                    }
                    ui.separator();
                    let km = resolution.size_km();
                    let lod_tag = if clipmap_active { " • 1m Stream" } else { "" };
                    ui.label(
                        RichText::new(format!(
                            "{:.0} FPS  |  {:.2}×{:.2} km ({:.1} km²{})  |  {:.1}k tris  |  Sim: {}",
                            fps,
                            km,
                            km,
                            km * km,
                            lod_tag,
                            triangles as f32 / 1000.0,
                            sim_steps
                        ))
                        .monospace()
                        .size(11.5)
                        .color(Color32::from_rgb(175, 210, 224)),
                    );
                });
            });
        });

    // =========================================================================
    // Bottom Status & Controls Hint Bar
    // =========================================================================
    egui::TopBottomPanel::bottom("bottom_bar")
        .exact_height(26.0)
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    RichText::new(&ui_state.status_message)
                        .size(11.5)
                        .color(Color32::from_rgb(155, 230, 240)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(
                            "Right-Drag: Orbit  |  Mid/Shift+Right: Pan  |  Scroll: Zoom  |  WASD: Fly  |  R: Regen Region",
                        )
                        .size(11.0)
                        .color(Color32::GRAY),
                    );
                });
            });
        });

    if ui_state.panel_collapsed {
        return actions;
    }

    // =========================================================================
    // Left Studio Inspector Panel
    // =========================================================================
    egui::SidePanel::left("studio_panel")
        .default_width(316.0)
        .resizable(true)
        .show(ctx, |ui| {
            // Tab strip
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let tabs = [
                    (StudioTab::Region, "Region"),
                    (StudioTab::World, "World"),
                    (StudioTab::Physics, "Physics"),
                    (StudioTab::Sculpt, "Sculpt"),
                    (StudioTab::StyleExport, "Style / GLB"),
                ];
                for (tab, label) in tabs {
                    let sel = ui_state.active_tab == tab;
                    if ui
                        .selectable_label(
                            sel,
                            RichText::new(label).strong().size(12.5).color(if sel {
                                Color32::WHITE
                            } else {
                                Color32::LIGHT_GRAY
                            }),
                        )
                        .clicked()
                    {
                        ui_state.active_tab = tab;
                    }
                }
            });
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| match ui_state.active_tab {
                StudioTab::Region => {
                    ui.heading("Region Regenerator");
                    ui.label(
                        RichText::new(
                            "Left-click & drag anywhere on the terrain to draw a selection, pick a feature below, and regenerate only that region.",
                        )
                        .size(11.5)
                        .color(Color32::LIGHT_GRAY),
                    );
                    ui.add_space(6.0);

                    ui.horizontal(|ui| {
                        ui.checkbox(&mut region.active, "Selection Active");
                        if ui.button("Center").clicked() {
                            region.active = true;
                        }
                        if ui.button("Clear").clicked() {
                            region.active = false;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Shape:");
                        ui.selectable_value(&mut region.shape, RegionShape::Circle, "Circle");
                        ui.selectable_value(&mut region.shape, RegionShape::Box, "Box");
                    });

                    ui.add(egui::Slider::new(&mut region.radius_x, 8.0..=120.0).text("Radius X"));
                    ui.add(egui::Slider::new(&mut region.radius_z, 8.0..=120.0).text("Radius Z"));
                    ui.add(
                        egui::Slider::new(&mut region.feather, 0.05..=0.65).text("Edge Feather"),
                    );

                    ui.separator();
                    ui.label(RichText::new("Feature Preset (\"Put a ... here\")").strong());
                    ui.add_space(4.0);

                    egui::Grid::new("stamp_grid")
                        .num_columns(2)
                        .spacing([6.0, 6.0])
                        .show(ui, |ui| {
                            for (i, &st) in RegionStamp::ALL.iter().enumerate() {
                                let selected = stamp_params.stamp == st;
                                let btn = egui::Button::new(RichText::new(st.name()).size(11.5))
                                    .min_size(EguiVec2::new(136.0, 26.0))
                                    .fill(if selected {
                                        Color32::from_rgb(24, 138, 160)
                                    } else {
                                        Color32::from_rgb(30, 38, 52)
                                    })
                                    .stroke(if selected {
                                        Stroke::new(1.5_f32, Color32::from_rgb(100, 235, 250))
                                    } else {
                                        Stroke::NONE
                                    });
                                if ui.add(btn).clicked() {
                                    stamp_params.stamp = st;
                                }
                                if i % 2 == 1 {
                                    ui.end_row();
                                }
                            }
                        });

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.label("Seed:");
                        ui.add(egui::DragValue::new(&mut stamp_params.seed).speed(1));
                        if ui.button("Randomize").clicked() {
                            stamp_params.seed = stamp_params
                                .seed
                                .wrapping_mul(1664525)
                                .wrapping_add(1013904223)
                                % 99999;
                        }
                    });

                    ui.add(
                        egui::Slider::new(&mut stamp_params.strength, 0.25..=2.0)
                            .text("Strength / Height"),
                    );
                    ui.add(
                        egui::Slider::new(&mut stamp_params.roughness, 0.1..=1.0)
                            .text("Detail Roughness"),
                    );
                    ui.add(
                        egui::Slider::new(&mut stamp_params.overhang, 0.0..=1.0)
                            .text("3D Cliff Overhangs"),
                    );

                    egui::ComboBox::from_label("Blend Mode")
                        .selected_text(stamp_params.blend_mode.name())
                        .show_ui(ui, |ui| {
                            for bm in [
                                BlendMode::BlendReplace,
                                BlendMode::AddRaise,
                                BlendMode::CarveLower,
                                BlendMode::MaxUnion,
                            ] {
                                ui.selectable_value(&mut stamp_params.blend_mode, bm, bm.name());
                            }
                        });

                    ui.add_space(10.0);
                    let regen_btn = egui::Button::new(
                        RichText::new("Regenerate Selected Region (R)")
                            .strong()
                            .size(13.5),
                    )
                    .min_size(EguiVec2::new(ui.available_width(), 34.0))
                    .fill(Color32::from_rgb(24, 152, 174));
                    if ui.add_enabled(region.active, regen_btn).clicked() {
                        actions.regenerate_region = true;
                    }

                    ui.add_space(4.0);
                    let regen_erode_btn = egui::Button::new(
                        RichText::new("Regenerate + Local Erosion Burst").size(12.5),
                    )
                    .min_size(EguiVec2::new(ui.available_width(), 28.0))
                    .fill(Color32::from_rgb(26, 122, 92));
                    if ui.add_enabled(region.active, regen_erode_btn).clicked() {
                        actions.regenerate_region_with_erosion = true;
                    }
                }

                StudioTab::World => {
                    ui.heading("World Generator");
                    ui.add_space(4.0);

                    egui::ComboBox::from_label("World Scale / Size")
                        .selected_text(resolution.label())
                        .show_ui(ui, |ui| {
                            for res in WorldResolution::ALL {
                                if ui.selectable_label(resolution == res, res.label()).clicked()
                                    && resolution != res
                                {
                                    actions.change_resolution = Some(res);
                                }
                            }
                        });
                    let km = resolution.size_km();
                    ui.label(
                        RichText::new(format!(
                            "Active region: {:.2} × {:.2} km ({:.2} km²) • Frustum Culled + 3-Tier Chunk LOD",
                            km,
                            km,
                            km * km
                        ))
                        .size(11.0)
                        .color(Color32::from_rgb(120, 220, 235)),
                    );
                    if resolution.voxel_scale() > 1.05 {
                        if ui
                            .checkbox(
                                clipmap_enabled,
                                RichText::new("Nested 1m + 4m Voxel Streaming (True 1m Cliffs & Caves)")
                                    .strong()
                                    .color(Color32::from_rgb(120, 245, 195)),
                            )
                            .on_hover_text(
                                "Streams a 256×256m Ring-0 (1m/voxel) + 768×768m Ring-1 (4m/voxel) high-detail bubble around the camera with true 1m crags, 3D overhangs, caves, and 1m sculpting!",
                            )
                            .changed()
                        {
                            actions.clipmap_toggled = true;
                        }
                    }

                    egui::ComboBox::from_label("World Preset")
                        .selected_text(world_gen.preset.name())
                        .show_ui(ui, |ui| {
                            for p in WorldPreset::ALL {
                                ui.selectable_value(&mut world_gen.preset, p, p.name());
                            }
                        });

                    ui.horizontal(|ui| {
                        ui.label("World Seed:");
                        ui.add(egui::DragValue::new(&mut world_gen.seed).speed(1));
                        if ui.button("Random").clicked() {
                            world_gen.seed = world_gen
                                .seed
                                .wrapping_mul(1103515245)
                                .wrapping_add(12345)
                                % 99999;
                        }
                    });

                    ui.add(
                        egui::Slider::new(&mut world_gen.mountain_height, 0.35..=1.65)
                            .text("Relief Height"),
                    );
                    ui.add(
                        egui::Slider::new(&mut world_gen.roughness, 0.15..=0.9)
                            .text("Terrain Roughness"),
                    );
                    if ui
                        .add(
                            egui::Slider::new(&mut world_gen.detail, 0.0..=1.0)
                                .text("Fidelity / Detail"),
                        )
                        .changed()
                    {
                        visual.detail = world_gen.detail;
                    }
                    ui.add(
                        egui::Slider::new(&mut world_gen.terrace_strength, 0.0..=0.85)
                            .text("Stylized Terracing"),
                    );
                    ui.add(
                        egui::Slider::new(&mut world_gen.overhang_strength, 0.0..=0.95)
                            .text("3D Cliff Overhangs"),
                    );
                    ui.add(
                        egui::Slider::new(&mut world_gen.sea_level_ratio, 0.12..=0.48)
                            .text("Sea Level Ratio"),
                    );
                    ui.add(
                        egui::Slider::new(&mut world_gen.snow_line_ratio, 0.35..=0.92)
                            .text("Snow Line"),
                    );

                    ui.add_space(10.0);
                    let gen_btn =
                        egui::Button::new(RichText::new("Generate New World").strong().size(13.5))
                            .min_size(EguiVec2::new(ui.available_width(), 34.0))
                            .fill(Color32::from_rgb(24, 152, 174));
                    if ui.add(gen_btn).clicked() {
                        actions.generate_world = true;
                    }

                    ui.separator();
                    ui.label(RichText::new("Live Sea Level").strong());
                    if ui
                        .add(egui::Slider::new(sea_level, 4.0..=(max_y * 0.65)).text("Water Y"))
                        .changed()
                    {
                        actions.sea_level_changed = true;
                    }
                }

                StudioTab::Physics => {
                    ui.heading("GPU Physics & Water Sim");
                    ui.label(
                        RichText::new(
                            "Switch seamlessly between fast non-physics procedural sculpting and real-time GPU shallow-water + hydraulic & thermal erosion.",
                        )
                        .size(11.5)
                        .color(Color32::LIGHT_GRAY),
                    );
                    ui.add_space(6.0);

                    let mut enabled = physics.physics_enabled;
                    if ui
                        .checkbox(&mut enabled, RichText::new("Enable Physics Simulation").strong())
                        .changed()
                    {
                        actions.toggle_physics_mode = Some(enabled);
                    }

                    ui.horizontal(|ui| {
                        let play_label = if physics.running { "Pause Sim" } else { "Resume Sim" };
                        if ui
                            .add_enabled(physics.physics_enabled, egui::Button::new(play_label))
                            .clicked()
                        {
                            physics.running = !physics.running;
                        }
                        if ui.button("Erosion Burst (+40)").clicked() {
                            actions.step_physics_burst = 40;
                        }
                    });

                    ui.horizontal(|ui| {
                        if ui
                            .button("Bake to 3D Voxels")
                            .on_hover_text("Apply current eroded surface heights to voxel SDF chunks")
                            .clicked()
                        {
                            actions.bake_physics_to_voxels = true;
                        }
                        if ui.button("Reset Water").clicked() {
                            actions.reset_water_sim = true;
                        }
                    });
                    if ui
                        .button(
                            RichText::new("Regrow Biomes (Grass / Sand / Soil)")
                                .color(Color32::from_rgb(130, 235, 155)),
                        )
                        .clicked()
                    {
                        actions.regrow_biomes = true;
                    }

                    ui.separator();
                    ui.checkbox(&mut physics.enable_hydraulic_erosion, "Hydraulic Erosion (Rivers)");
                    ui.checkbox(&mut physics.enable_thermal_erosion, "Thermal Erosion (Talus Scree)");
                    ui.checkbox(&mut physics.enable_wind_erosion, "Wind Erosion (Aeolian Dunes & Scour)");
                    ui.checkbox(&mut physics.auto_sync_voxels, "Live Carve 3D Voxel Mesh");
                    ui.checkbox(
                        &mut physics.simulate_region_only,
                        "Lock Simulation to Selected Region",
                    );

                    ui.add_space(4.0);
                    ui.add(
                        egui::Slider::new(&mut physics.substeps_per_frame, 1..=12)
                            .text("GPU Substeps / Frame"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.rain_rate, 0.0..=0.18).text("Rainfall Rate"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.evaporation, 0.001..=0.08)
                            .text("Evaporation"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.erosion_rate, 0.05..=1.5)
                            .text("Hydraulic Erosion"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.deposition_rate, 0.05..=1.2)
                            .text("Sediment Deposit"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.sediment_capacity, 0.5..=6.0)
                            .text("Carry Capacity"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.thermal_rate, 0.0..=1.2)
                            .text("Talus Landslide"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.talus_angle, 0.4..=2.2)
                            .text("Angle of Repose"),
                    );

                    ui.separator();
                    ui.label(RichText::new("Aeolian Wind Erosion (GPU)").strong());
                    if ui
                        .add(
                            egui::Slider::new(&mut physics.wind_azimuth_deg, 0.0..=360.0)
                                .text("Wind Direction (°)"),
                        )
                        .changed()
                    {
                        visual.wind_azimuth_deg = physics.wind_azimuth_deg;
                    }
                    ui.add(
                        egui::Slider::new(&mut physics.wind_strength, 0.1..=2.5)
                            .text("Wind Speed"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.wind_erosion_rate, 0.05..=1.5)
                            .text("Wind Abrasion"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.wind_deposition_rate, 0.05..=1.5)
                            .text("Dune / Drift Deposit"),
                    );
                    if ui.button("Wind Erosion Burst (+80 Steps)").clicked() {
                        actions.step_wind_burst = 80;
                    }

                    ui.separator();
                    ui.label(
                        RichText::new(format!("Water Sources / Springs ({})", physics.springs.len()))
                            .strong()
                            .color(Color32::from_rgb(110, 226, 250)),
                    );
                    ui.checkbox(
                        &mut physics.flow_only_no_erosion,
                        RichText::new("Flow-Only Water Sources (No Terrain Erosion)")
                            .strong()
                            .color(Color32::from_rgb(125, 240, 200)),
                    )
                    .on_hover_text(
                        "Water sources simulate realistic gravity flow to form elevated lakes, winding streams, and cascading waterfalls with ZERO terrain carving!",
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.spring_flow_rate, 0.25..=4.5)
                            .text("Source Flow Rate"),
                    );
                    ui.add(
                        egui::Slider::new(&mut physics.spring_radius, 1.5..=8.0)
                            .text("Source Radius"),
                    );
                    ui.horizontal(|ui| {
                        if ui.button("Auto Mountain Springs").clicked() {
                            actions.auto_place_springs = true;
                        }
                        if ui.button("Clear All").clicked() {
                            actions.clear_springs = true;
                        }
                    });
                    let spawn_btn = egui::Button::new(
                        RichText::new("Spawn Non-Eroding Water Source (Click Terrain)")
                            .strong()
                            .size(12.0),
                    )
                    .min_size(EguiVec2::new(ui.available_width(), 28.0))
                    .fill(Color32::from_rgb(24, 136, 168));
                    if ui.add(spawn_btn).clicked() {
                        physics.flow_only_no_erosion = true;
                        ui_state.tool = InteractionTool::PlaceSpring;
                        ui_state.status_message =
                            "Click any mountain basin or cliff to spawn a non-eroding water source (elevated lakes, streams & waterfalls)!".to_string();
                    }
                    if ui
                        .button("Click Terrain to Place Erosive River Spring...")
                        .clicked()
                    {
                        physics.flow_only_no_erosion = false;
                        ui_state.tool = InteractionTool::PlaceSpring;
                    }
                }

                StudioTab::Sculpt => {
                    ui.heading("Granular 3D Voxel Sculpt");
                    ui.label(
                        RichText::new(
                            "Left-click & drag directly on terrain or cliffs. Carve digs true 3D caves, tunnels, and overhangs!",
                        )
                        .size(11.5)
                        .color(Color32::LIGHT_GRAY),
                    );
                    ui.add_space(6.0);

                    if ui_state.tool != InteractionTool::Sculpt {
                        if ui.button("Activate Sculpt Tool").clicked() {
                            ui_state.tool = InteractionTool::Sculpt;
                        }
                    }

                    ui.horizontal_wrapped(|ui| {
                        for b in [
                            SculptBrush::Raise,
                            SculptBrush::Carve,
                            SculptBrush::Smooth,
                            SculptBrush::Flatten,
                            SculptBrush::Paint,
                        ] {
                            ui.selectable_value(&mut ui_state.brush, b, b.name());
                        }
                    });

                    ui.add(
                        egui::Slider::new(&mut ui_state.brush_radius, 2.0..=36.0)
                            .text("Brush Radius"),
                    );
                    ui.add(
                        egui::Slider::new(&mut ui_state.brush_strength, 0.1..=2.0)
                            .text("Brush Strength"),
                    );

                    ui.separator();
                    ui.label(RichText::new("Voxel Material (Raise / Paint)").strong());
                    ui.horizontal_wrapped(|ui| {
                        for mat in VoxelMat::PAINTABLE {
                            ui.selectable_value(&mut ui_state.paint_mat, mat, mat.name());
                        }
                    });
                }

                StudioTab::StyleExport => {
                    ui.heading("Stylized Look & Lighting");
                    egui::ComboBox::from_label("Art Palette")
                        .selected_text(visual.palette.name())
                        .show_ui(ui, |ui| {
                            for p in ColorPalette::ALL {
                                ui.selectable_value(&mut visual.palette, p, p.name());
                            }
                        });

                    ui.add(
                        egui::Slider::new(&mut visual.sun_azimuth_deg, 0.0..=360.0)
                            .text("Sun Azimuth"),
                    );
                    ui.add(
                        egui::Slider::new(&mut visual.sun_elevation_deg, 8.0..=82.0)
                            .text("Sun Elevation"),
                    );
                    ui.add(
                        egui::Slider::new(&mut visual.stylization, 0.0..=1.0)
                            .text("Stylized Shading"),
                    );
                    if ui
                        .add(
                            egui::Slider::new(&mut visual.detail, 0.0..=1.0)
                                .text("Surface Fidelity"),
                        )
                        .changed()
                    {
                        world_gen.detail = visual.detail;
                    }
                    ui.add(
                        egui::Slider::new(&mut visual.fog_density, 0.0..=0.004)
                            .text("Atmosphere Fog"),
                    );

                    ui.separator();
                    ui.label(RichText::new("3D Flora, Long Grass & Trees").strong());
                    ui.checkbox(&mut visual.show_flora, "Render 3D Grass, Flowers & Trees");
                    if ui
                        .add(
                            egui::Slider::new(&mut visual.flora_density, 0.0..=1.5)
                                .text("Flora Density"),
                        )
                        .changed()
                    {
                        actions.rebuild_flora = true;
                    }

                    ui.separator();
                    ui.label(RichText::new("Realistic Water Look").strong());
                    ui.checkbox(&mut visual.show_water, "Render Water");
                    ui.checkbox(&mut visual.infinite_ocean, "Infinite Horizon Ocean");
                    ui.checkbox(&mut visual.show_chunk_grid, "Show 16×16 Chunk Grid");
                    ui.add(
                        egui::Slider::new(&mut visual.wave_height, 0.0..=0.8)
                            .text("Wave Swell"),
                    );
                    ui.add(
                        egui::Slider::new(&mut visual.water_clarity, 0.3..=2.4)
                            .text("Water Clarity"),
                    );

                    ui.separator();
                    ui.heading("Export for Other Projects");
                    ui.checkbox(
                        &mut ui_state.export_opts.chunked_nodes,
                        "Chunked glTF Nodes (Godot/Unity/Unreal/Bevy)",
                    );
                    ui.checkbox(
                        &mut ui_state.export_opts.include_water,
                        "Include Water Surface Mesh",
                    );
                    ui.checkbox(
                        &mut ui_state.export_opts.center_origin,
                        "Center World Origin at Sea Level",
                    );
                    ui.add(
                        egui::Slider::new(&mut ui_state.export_opts.scale, 0.1..=10.0)
                            .text("Export Scale"),
                    );

                    ui.add_space(6.0);
                    let exp_btn = egui::Button::new(
                        RichText::new("Export Binary glTF (.glb)...").strong().size(13.0),
                    )
                    .min_size(EguiVec2::new(ui.available_width(), 34.0))
                    .fill(Color32::from_rgb(28, 142, 102));
                    if ui.add(exp_btn).clicked() {
                        actions.export_glb = true;
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Save Project...").clicked() {
                            actions.save_project = true;
                        }
                        if ui.button("Load Project...").clicked() {
                            actions.load_project = true;
                        }
                        if ui.button("Screenshot...").clicked() {
                            actions.save_screenshot = true;
                        }
                    });
                }
            });
        });

    actions
}
