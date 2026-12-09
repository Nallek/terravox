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
            Self::AlpineMeadow => "Alpine Meadow (Stylized)",
            Self::NordicFjord => "Nordic Fjord",
            Self::RedCanyon => "Red Canyon Oasis",
            Self::VolcanicHighlands => "Volcanic Highlands",
            Self::TropicalAtoll => "Tropical Lagoon",
        }
    }

    pub fn to_uniform(self) -> PaletteUniform {
        match self {
            Self::AlpineMeadow => PaletteUniform {
                grass: srgb(0.25, 0.51, 0.21),
                rock: srgb(0.41, 0.43, 0.48),
                snow: srgb(0.92, 0.96, 1.00),
                sand: srgb(0.84, 0.75, 0.54),
                dirt: srgb(0.48, 0.35, 0.23),
                moss: srgb(0.18, 0.42, 0.21),
                basalt: srgb(0.21, 0.22, 0.27),
                water_shallow: srgb(0.11, 0.69, 0.72),
                water_deep: srgb(0.04, 0.20, 0.42),
                sky_zenith: srgb(0.18, 0.48, 0.88),
                sky_horizon: srgb(0.76, 0.89, 0.98),
                sun_color: [2.42, 2.14, 1.72, 1.0],
                shadow_tint: srgb(0.24, 0.35, 0.56),
            },
            Self::NordicFjord => PaletteUniform {
                grass: srgb(0.27, 0.44, 0.26),
                rock: srgb(0.31, 0.35, 0.41),
                snow: srgb(0.90, 0.94, 0.99),
                sand: srgb(0.58, 0.55, 0.48),
                dirt: srgb(0.38, 0.31, 0.24),
                moss: srgb(0.18, 0.36, 0.24),
                basalt: srgb(0.18, 0.21, 0.26),
                water_shallow: srgb(0.11, 0.48, 0.56),
                water_deep: srgb(0.03, 0.13, 0.27),
                sky_zenith: srgb(0.14, 0.31, 0.58),
                sky_horizon: srgb(0.66, 0.79, 0.89),
                sun_color: [2.25, 2.10, 1.92, 1.0],
                shadow_tint: srgb(0.21, 0.31, 0.50),
            },
            Self::RedCanyon => PaletteUniform {
                grass: srgb(0.52, 0.56, 0.24),
                rock: srgb(0.75, 0.36, 0.20),
                snow: srgb(0.94, 0.89, 0.80),
                sand: srgb(0.88, 0.67, 0.40),
                dirt: srgb(0.64, 0.38, 0.22),
                moss: srgb(0.27, 0.49, 0.25),
                basalt: srgb(0.34, 0.23, 0.20),
                water_shallow: srgb(0.12, 0.70, 0.68),
                water_deep: srgb(0.05, 0.28, 0.39),
                sky_zenith: srgb(0.19, 0.48, 0.86),
                sky_horizon: srgb(0.96, 0.82, 0.66),
                sun_color: [2.65, 2.18, 1.56, 1.0],
                shadow_tint: srgb(0.38, 0.27, 0.44),
            },
            Self::VolcanicHighlands => PaletteUniform {
                grass: srgb(0.35, 0.50, 0.18),
                rock: srgb(0.30, 0.30, 0.34),
                snow: srgb(0.89, 0.92, 0.96),
                sand: srgb(0.34, 0.32, 0.34),
                dirt: srgb(0.39, 0.31, 0.24),
                moss: srgb(0.37, 0.54, 0.17),
                basalt: srgb(0.17, 0.17, 0.20),
                water_shallow: srgb(0.09, 0.58, 0.66),
                water_deep: srgb(0.03, 0.16, 0.34),
                sky_zenith: srgb(0.16, 0.30, 0.56),
                sky_horizon: srgb(0.84, 0.71, 0.62),
                sun_color: [2.55, 2.02, 1.48, 1.0],
                shadow_tint: srgb(0.23, 0.25, 0.42),
            },
            Self::TropicalAtoll => PaletteUniform {
                grass: srgb(0.24, 0.66, 0.22),
                rock: srgb(0.46, 0.45, 0.42),
                snow: srgb(0.94, 0.96, 0.98),
                sand: srgb(0.93, 0.86, 0.64),
                dirt: srgb(0.55, 0.40, 0.24),
                moss: srgb(0.16, 0.54, 0.24),
                basalt: srgb(0.24, 0.25, 0.28),
                water_shallow: srgb(0.12, 0.86, 0.84),
                water_deep: srgb(0.03, 0.27, 0.58),
                sky_zenith: srgb(0.12, 0.52, 0.94),
                sky_horizon: srgb(0.74, 0.93, 0.99),
                sun_color: [2.55, 2.30, 1.85, 1.0],
                shadow_tint: srgb(0.19, 0.38, 0.58),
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
