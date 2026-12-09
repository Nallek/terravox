# Terravox Studio

**High-detail stylized procedural voxel terrain studio** written in **Rust** (`wgpu` + `egui` + `rayon`), featuring localized region regeneration ("put a mountain here"), dual non-physics & GPU-accelerated shallow-water/erosion physics modes, realistic depth-refracted water, and universal **glTF 2.0 / GLB** export for Godot, Unity, Unreal, Blender, and Bevy.

🌐 **Live Interactive Showcase (Videos, Gallery & 3D GLB Viewer):** [https://nallek.github.io/terravox/](https://nallek.github.io/terravox/)

![Terravox Alpine Fjord](docs/media/01_alpine_fjord.png)

## Key Features

- **Chunked 3D Voxel SDF + Parallel Smooth Surface Nets**: Supports true 3D overhangs, cliffs, caves, and natural stone arches (things heightmaps cannot represent) with baked 3D voxel ambient occlusion and sub-50ms dirty-chunk re-meshing.
- **Interactive Region Selection & Regeneration**: Click and drag a feathered Circle or Box region directly on the terrain and regenerate *only that area* as a **Mountain Peak**, **Volcano & Caldera**, **Stratified Mesa**, **Winding Canyon**, **Lake Basin**, **3D Stone Arch / Cave**, **Terraced Hills**, **Island / Atoll**, **Smooth**, or **Flatten** — with full Undo/Redo (`Ctrl+Z` / `Ctrl+Y`).
- **Dual Workflow — Fast Non-Physics + Live GPU Physics**:
  - **Non-Physics Procedural Mode**: Instant analytical noise, domain-warped ridges, terracing, and sculpting.
  - **GPU Physics Mode (WGSL Compute)**: Real-time Shallow-Water Pipe Model + Hydraulic Erosion & Sediment Transport + Thermal Talus Landslides + interactive Mountain Water Springs, with optional region-locked simulation and live carving back into the 3D voxel SDF.
- **Realistic Water & High-Detail Stylized Shading**:
  - Triplanar procedural rock strata, painterly grass variation, snow sparkle, 2048px PCF directional shadows, underwater caustics, and 5 curated art palettes.
  - Screen-space depth refraction, Beer-Lambert optical absorption (turquoise shallows → deep ocean), dual-phase flow-advected river normals, shoreline lapping foam, and velocity-driven rapids/waterfall whitewater foam.
- **Game-Ready Export**:
  - Binary **glTF 2.0 (`.glb`)** with optional chunked nodes (`Terrain_Chunk_X_Y_Z`) or merged mesh, baked linear vertex colors (`COLOR_0`), smooth normals, and a separate translucent `Water_Surface` mesh.
  - Native `.terravox` editable project save/load and PNG screenshot export.

## Performance (RTX 3060 Ti, 256 × 96 × 256 Voxels / 6.3M Voxels)

| Operation | Time |
| --- | --- |
| Full 3D Voxel SDF World Generation | **~46 ms** |
| Parallel Surface Nets Meshing + 3D AO (~295k tris) | **~129 ms** |
| Localized Region Mountain Regeneration + Dirty Remesh | **~40 ms** |
| 200 GPU Shallow-Water + Hydraulic/Thermal Erosion Steps + Voxel Sync | **~215 ms** |

## Running Locally

```bash
cargo run --release
```

### Controls
- **Left-Drag**: Draw Region Selection / 3D Voxel Sculpt / Place Water Spring (depending on active tool)
- **Right-Drag**: Orbit camera (`Shift + Right-Drag` or **Middle-Drag** to pan)
- **Scroll**: Zoom
- **WASD / Q / E**: Fly camera
- **R**: Regenerate selected region
- **Space**: Pause / Resume GPU physics simulation
- **Ctrl+Z / Ctrl+Y**: Undo / Redo

### Headless CLI Render & Showcase Export

```bash
# Render verification shots + sample .glb
cargo run --release -- --verify-render ./verify_out

# Render full 6-shot gallery + turntable/physics frames + web .glb
cargo run --release -- --record-showcase ./showcase_out
```
