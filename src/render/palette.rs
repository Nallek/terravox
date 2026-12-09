use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorPalette {
    AlpineMeadow,
    NordicFjord,
    RedCanyon,
    VolcanicHighlands,
    TropicalAtoll,
}

#[inline]
fn srgb(r: f32, g: f32, b: f32) -> [f32; 4] {
    [r.powf(2.2), g.powf(2.2), b.powf(2.2), 1.0]
}

impl ColorPalette {
    pub const ALL: [ColorPalette; 5] = [
        Self::AlpineMeadow,
        Self::NordicFjord,
        Self::RedCanyon,
        Self::VolcanicHighlands,
        Self::TropicalAtoll,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::AlpineMeadow => "Alpine Meadow (Painterly)",
            Self::NordicFjord => "Nordic Fjord",
            Self::RedCanyon => "Red Canyon Oasis",
            Self::VolcanicHighlands => "Volcanic Highlands",
            Self::TropicalAtoll => "Tropical Lagoon",
        }
    }

    pub fn to_uniform(self) -> PaletteUniform {
        match self {
            // Rich Ghibli / Breath of the Wild painterly alpine harmony (natural olive-emerald, warm limestone, turquoise bay)
            Self::AlpineMeadow => PaletteUniform {
                grass: srgb(0.28, 0.46, 0.20),
                rock: srgb(0.42, 0.43, 0.46),
                snow: srgb(0.93, 0.96, 1.00),
                sand: srgb(0.84, 0.76, 0.58),
                dirt: srgb(0.46, 0.36, 0.25),
                moss: srgb(0.18, 0.36, 0.19),
                basalt: srgb(0.22, 0.23, 0.27),
                water_shallow: srgb(0.10, 0.64, 0.68),
                water_deep: srgb(0.03, 0.17, 0.36),
                sky_zenith: srgb(0.16, 0.44, 0.84),
                sky_horizon: srgb(0.76, 0.88, 0.97),
                sun_color: [2.65, 2.28, 1.78, 1.0],
                shadow_tint: srgb(0.24, 0.34, 0.54),
            },
            Self::NordicFjord => PaletteUniform {
                grass: srgb(0.24, 0.37, 0.22),
                rock: srgb(0.32, 0.35, 0.40),
                snow: srgb(0.91, 0.94, 0.99),
                sand: srgb(0.58, 0.54, 0.47),
                dirt: srgb(0.37, 0.30, 0.23),
                moss: srgb(0.16, 0.31, 0.21),
                basalt: srgb(0.18, 0.20, 0.25),
                water_shallow: srgb(0.09, 0.44, 0.52),
                water_deep: srgb(0.02, 0.12, 0.25),
                sky_zenith: srgb(0.13, 0.28, 0.54),
                sky_horizon: srgb(0.68, 0.80, 0.90),
                sun_color: [2.40, 2.18, 1.92, 1.0],
                shadow_tint: srgb(0.20, 0.29, 0.48),
            },
            Self::RedCanyon => PaletteUniform {
                grass: srgb(0.44, 0.47, 0.24),
                rock: srgb(0.72, 0.36, 0.21),
                snow: srgb(0.93, 0.88, 0.80),
                sand: srgb(0.86, 0.66, 0.42),
                dirt: srgb(0.60, 0.37, 0.23),
                moss: srgb(0.24, 0.42, 0.23),
                basalt: srgb(0.33, 0.23, 0.20),
                water_shallow: srgb(0.10, 0.66, 0.64),
                water_deep: srgb(0.04, 0.24, 0.36),
                sky_zenith: srgb(0.18, 0.46, 0.84),
                sky_horizon: srgb(0.95, 0.82, 0.68),
                sun_color: [2.75, 2.24, 1.62, 1.0],
                shadow_tint: srgb(0.36, 0.26, 0.42),
            },
            Self::VolcanicHighlands => PaletteUniform {
                grass: srgb(0.31, 0.44, 0.19),
                rock: srgb(0.30, 0.30, 0.34),
                snow: srgb(0.90, 0.93, 0.97),
                sand: srgb(0.32, 0.31, 0.33),
                dirt: srgb(0.38, 0.30, 0.24),
                moss: srgb(0.31, 0.46, 0.17),
                basalt: srgb(0.16, 0.17, 0.20),
                water_shallow: srgb(0.08, 0.56, 0.64),
                water_deep: srgb(0.02, 0.14, 0.30),
                sky_zenith: srgb(0.15, 0.29, 0.54),
                sky_horizon: srgb(0.84, 0.72, 0.63),
                sun_color: [2.65, 2.08, 1.54, 1.0],
                shadow_tint: srgb(0.22, 0.24, 0.40),
            },
            Self::TropicalAtoll => PaletteUniform {
                grass: srgb(0.22, 0.54, 0.22),
                rock: srgb(0.45, 0.44, 0.41),
                snow: srgb(0.94, 0.96, 0.98),
                sand: srgb(0.92, 0.85, 0.66),
                dirt: srgb(0.52, 0.38, 0.24),
                moss: srgb(0.15, 0.45, 0.22),
                basalt: srgb(0.23, 0.24, 0.27),
                water_shallow: srgb(0.10, 0.82, 0.80),
                water_deep: srgb(0.02, 0.22, 0.50),
                sky_zenith: srgb(0.11, 0.49, 0.90),
                sky_horizon: srgb(0.74, 0.92, 0.99),
                sun_color: [2.68, 2.38, 1.90, 1.0],
                shadow_tint: srgb(0.18, 0.36, 0.56),
            },
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PaletteUniform {
    pub grass: [f32; 4],
    pub rock: [f32; 4],
    pub snow: [f32; 4],
    pub sand: [f32; 4],
    pub dirt: [f32; 4],
    pub moss: [f32; 4],
    pub basalt: [f32; 4],
    pub water_shallow: [f32; 4],
    pub water_deep: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub sun_color: [f32; 4],
    pub shadow_tint: [f32; 4],
}
