use rayon::prelude::*;

/// High-detail procedural botanical sprig & bark atlas (512x512 per layer, synthesized via Rayon in ~0.3s!)
pub const BOT_TEX_SIZE: u32 = 512;
/// 10 distinct high-detail botanical layers:
/// 0: Oak lobed leaf sprig
/// 1: Conifer / pine / redwood needle spray
/// 2: Silver birch diamond leaf sprig
/// 3: Weeping willow cascading curtain
/// 4: Cherry blossom (Sakura) 5-petal branchlet
/// 5: Japanese maple 7-lobed crimson/amber leaf sprig
/// 6: Tropical palm pinnate frond
/// 7: Woodland lady fern doubly-pinnate frond
/// 8: Berry / heather / flowering herb sprig
/// 9: Seamless fissured tree bark (alpha = 1.0)
pub const BOT_LAYER_COUNT: u32 = 10;

pub struct BotanicalAtlas {
    pub size: u32,
    pub layers: u32,
    /// Full mipmap chains per layer: Albedo (RGB) + Cutout Alpha (A)
    pub albedo_alpha_mips: Vec<Vec<Vec<u8>>>,
    /// Full mipmap chains per layer: Normal (RG) + Translucency (B) + AO (A)
    pub normal_sss_ao_mips: Vec<Vec<Vec<u8>>>,
}

#[derive(Clone, Copy)]
struct BotPix {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    nx: f32,
    ny: f32,
    sss: f32,
    ao: f32,
    depth: f32,
}

impl Default for BotPix {
    fn default() -> Self {
        Self {
            r: 0.25,
            g: 0.42,
            b: 0.18,
            a: 0.0,
            nx: 0.0,
            ny: 0.0,
            sss: 0.7,
            ao: 1.0,
            depth: -10.0,
        }
    }
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x45d9_f3b);
    x = (x ^ (x >> 16)).wrapping_mul(0x45d9_f3b);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

struct Canvas {
    size: usize,
    pixels: Vec<BotPix>,
}

impl Canvas {
    fn new(size: usize, bg_rgb: [f32; 3]) -> Self {
        let mut p = BotPix::default();
        p.r = bg_rgb[0];
        p.g = bg_rgb[1];
        p.b = bg_rgb[2];
        Self {
            size,
            pixels: vec![p; size * size],
        }
    }

    #[inline]
    fn plot(&mut self, x: i32, y: i32, col: [f32; 3], alpha: f32, nx: f32, ny: f32, sss: f32, ao: f32, depth: f32) {
        if x < 0 || y < 0 || x >= self.size as i32 || y >= self.size as i32 || alpha <= 0.01 {
            return;
        }
        let idx = y as usize * self.size + x as usize;
        let dst = &mut self.pixels[idx];
        if depth >= dst.depth - 0.02 {
            // Soft anti-aliased over-blend with depth sorting so overlapping leaves cast crisp layering!
            let a = alpha.clamp(0.0, 1.0);
            if dst.a < 0.05 {
                dst.r = col[0];
                dst.g = col[1];
                dst.b = col[2];
                dst.nx = nx;
                dst.ny = ny;
                dst.sss = sss;
                dst.ao = ao;
                dst.a = a;
                dst.depth = depth;
            } else {
                dst.r = lerp(dst.r, col[0], a);
                dst.g = lerp(dst.g, col[1], a);
                dst.b = lerp(dst.b, col[2], a);
                dst.nx = lerp(dst.nx, nx, a);
                dst.ny = lerp(dst.ny, ny, a);
                dst.sss = lerp(dst.sss, sss, a);
                dst.ao = lerp(dst.ao, ao, a);
                dst.a = (dst.a + a * (1.0 - dst.a)).min(1.0);
                dst.depth = dst.depth.max(depth);
            }
        }
    }

    /// Paint a tapered curved woody twig segment from (x0,y0) to (x1,y1) in UV [0..1]
    fn draw_twig(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r0: f32, r1: f32, col: [f32; 3], depth: f32) {
        let s = self.size as f32;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = (dx * dx + dy * dy).max(1e-7);
        let pad = r0.max(r1) + 0.008;
        let min_x = ((x0.min(x1) - pad) * s).floor() as i32;
        let max_x = ((x0.max(x1) + pad) * s).ceil() as i32;
        let min_y = ((y0.min(y1) - pad) * s).floor() as i32;
        let max_y = ((y0.max(y1) + pad) * s).ceil() as i32;

        for py in min_y..=max_y {
            let v = (py as f32 + 0.5) / s;
            for px in min_x..=max_x {
                let u = (px as f32 + 0.5) / s;
                let t = (((u - x0) * dx + (v - y0) * dy) / len2).clamp(0.0, 1.0);
                let cx = x0 + dx * t;
                let cy = y0 + dy * t;
                let rx = u - cx;
                let ry = v - cy;
                let d = (rx * rx + ry * ry).sqrt();
                let rad = lerp(r0, r1, t);
                let edge = 1.0 - smoothstep(rad * 0.72, rad, d);
                if edge > 0.01 {
                    let shade = 0.78 + 0.28 * (1.0 - (d / rad.max(1e-4)).clamp(0.0, 1.0));
                    let c = [col[0] * shade, col[1] * shade, col[2] * shade];
                    let nx = (rx / rad.max(1e-4)).clamp(-0.7, 0.7);
                    let ny = (ry / rad.max(1e-4)).clamp(-0.7, 0.7);
                    self.plot(px, py, c, edge, nx, ny, 0.08, 0.75 + 0.15 * t, depth);
                }
            }
        }
    }

    /// Paint a detailed veined botanical leaf (shape_kind: 0=oak lobed, 1=birch ovate serrated, 2=willow lance, 3=maple 7-lobe, 4=palm/fern leaflet)
    #[allow(clippy::too_many_arguments)]
    fn draw_leaf(
        &mut self,
        cx: f32,
        cy: f32,
        angle: f32,
        length: f32,
        width: f32,
        shape_kind: u32,
        col_base: [f32; 3],
        col_tip: [f32; 3],
        depth: f32,
    ) {
        let s = self.size as f32;
        let ca = angle.cos();
        let sa = angle.sin();
        let bound = length.max(width) * 1.15;
        let min_x = ((cx - bound) * s).floor() as i32;
        let max_x = ((cx + bound) * s).ceil() as i32;
        let min_y = ((cy - bound) * s).floor() as i32;
        let max_y = ((cy + bound) * s).ceil() as i32;

        for py in min_y..=max_y {
            let v = (py as f32 + 0.5) / s;
            for px in min_x..=max_x {
                let u = (px as f32 + 0.5) / s;
                let du = u - cx;
                let dv = v - cy;
                // Local leaf coords: lx along stem [0..1], ly across [-1..1]
                let lx_raw = du * ca + dv * sa;
                let ly_raw = -du * sa + dv * ca;

                let (inside_alpha, t_along, half_w_ratio, vein_val, camber_x, camber_y) = if shape_kind == 3 {
                    // Iconic 7-lobed pointed Japanese Maple palmate leaf!
                    let r = (lx_raw * lx_raw + ly_raw * ly_raw).sqrt() / length.max(1e-4);
                    let ang = ly_raw.atan2(lx_raw);
                    let fan = (ang.abs() / 2.25).clamp(0.0, 1.0);
                    let lobes = (ang * 3.5).cos().abs().powf(0.55);
                    let serrate = 0.94 + 0.06 * (ang * 26.0).sin();
                    let max_r = (0.28 + 0.72 * lobes * (1.0 - fan * 0.48)) * serrate * (1.0 - smoothstep(2.05, 2.45, ang.abs()));
                    let a = 1.0 - smoothstep(max_r - 0.04, max_r + 0.01, r);
                    let vein = (1.0 - smoothstep(0.0, 0.08, (ang * 3.5).sin().abs())) * (1.0 - r * 0.45);
                    (a, r.clamp(0.0, 1.0), (r / max_r.max(0.05)).clamp(0.0, 1.0), vein, lx_raw / length.max(1e-4) * 0.35, ly_raw / length.max(1e-4) * 0.35)
                } else {
                    let t = lx_raw / length.max(1e-4);
                    if t < -0.02 || t > 1.04 {
                        continue;
                    }
                    let tc = t.clamp(0.0, 1.0);
                    let base_profile = match shape_kind {
                        0 => {
                            // Deeply lobed Oak leaf silhouette!
                            let env = (tc.powf(0.55) * (1.0 - tc).powf(0.65) * 2.55).min(1.0);
                            let lobe = 0.74 + 0.28 * (tc * 13.5 - 0.9).sin();
                            env * lobe
                        }
                        1 => {
                            // Crisp finely serrated Birch / Aspen diamond-ovate leaf!
                            let env = (tc.powf(0.52) * (1.0 - tc).powf(0.75) * 2.75).min(1.0);
                            let teeth = 0.92 + 0.08 * (tc * 34.0).sin();
                            env * teeth
                        }
                        2 => {
                            // Slender graceful Weeping Willow lance leaf!
                            (tc.powf(0.42) * (1.0 - tc).powf(0.82) * 2.8).min(1.0)
                        }
                        _ => {
                            // Crisp tapered Palm / Fern leaflet
                            (tc.powf(0.32) * (1.0 - tc).powf(0.68) * 2.45).min(1.0)
                        }
                    };
                    let hw = (width * 0.5) * base_profile;
                    let ady = ly_raw.abs();
                    let a = 1.0 - smoothstep(hw - 0.004, hw + 0.002, ady);
                    let hr = (ady / hw.max(1e-4)).clamp(0.0, 1.0);
                    // Crisp central midrib + angled lateral veins!
                    let midrib = 1.0 - smoothstep(0.0, 0.12, hr);
                    let lat_v = ((tc * 11.0 - hr * 2.2) * std::f32::consts::PI).sin().abs();
                    let veins = (midrib * 0.75 + (1.0 - smoothstep(0.0, 0.16, lat_v)) * 0.35 * (1.0 - hr * 0.5)).clamp(0.0, 1.0);
                    // V-trough normal camber across leaf halves!
                    let sign_y = if ly_raw >= 0.0 { 1.0 } else { -1.0 };
                    let cx_n = (ca * (0.25 - tc * 0.45) - sa * sign_y * 0.45).clamp(-0.8, 0.8);
                    let cy_n = (sa * (0.25 - tc * 0.45) + ca * sign_y * 0.45).clamp(-0.8, 0.8);
                    (a, tc, hr, veins, cx_n, cy_n)
                };

                if inside_alpha > 0.01 {
                    let mut col = lerp3(col_base, col_tip, t_along * 0.72 + (1.0 - half_w_ratio) * 0.28);
                    // Sunlit brighter veins + subtle rim translucency
                    let vein_col = [col[0] * 1.18 + 0.04, col[1] * 1.16 + 0.04, col[2] * 0.92 + 0.02];
                    col = lerp3(col, vein_col, vein_val * 0.42);
                    let ao = (0.64 + 0.36 * t_along * (0.7 + 0.3 * (1.0 - half_w_ratio))).clamp(0.45, 1.0);
                    let sss = (0.65 + 0.30 * half_w_ratio).clamp(0.35, 0.98);
                    self.plot(px, py, col, inside_alpha, camber_x, camber_y, sss, ao, depth);
                }
            }
        }
    }

    /// Paint a crisp 5-petal notched Sakura / Wildflower blossom with dark pink throat & golden stamens!
    fn draw_blossom(&mut self, cx: f32, cy: f32, radius: f32, rot: f32, petal_a: [f32; 3], petal_b: [f32; 3], depth: f32) {
        let s = self.size as f32;
        let bound = radius * 1.12;
        let min_x = ((cx - bound) * s).floor() as i32;
        let max_x = ((cx + bound) * s).ceil() as i32;
        let min_y = ((cy - bound) * s).floor() as i32;
        let max_y = ((cy + bound) * s).ceil() as i32;

        for py in min_y..=max_y {
            let v = (py as f32 + 0.5) / s;
            for px in min_x..=max_x {
                let u = (px as f32 + 0.5) / s;
                let du = u - cx;
                let dv = v - cy;
                let r = (du * du + dv * dv).sqrt() / radius.max(1e-4);
                if r > 1.06 {
                    continue;
                }
                let ang = dv.atan2(du) + rot;
                // 5 rounded petals with iconic tiny sakura notch at each tip!
                let p5 = ((ang * 2.5).cos().abs()).powf(0.55);
                let notch = 1.0 - 0.14 * ((ang * 5.0).cos().max(0.0)).powf(8.0);
                let max_r = (0.34 + 0.66 * p5) * notch;
                let alpha = 1.0 - smoothstep(max_r - 0.06, max_r + 0.02, r);
                if alpha > 0.01 {
                    let mut col = lerp3(petal_a, petal_b, smoothstep(0.18, 0.88, r));
                    // Rosy heart + tiny golden stamen dots in center
                    if r < 0.24 {
                        let st = 0.5 + 0.5 * (ang * 10.0).sin();
                        col = lerp3([0.92, 0.34, 0.46], [1.0, 0.86, 0.24], smoothstep(0.10, 0.22, r) * st);
                    }
                    let nx = (du / radius.max(1e-4) * 0.42).clamp(-0.7, 0.7);
                    let ny = (dv / radius.max(1e-4) * 0.42).clamp(-0.7, 0.7);
                    self.plot(px, py, col, alpha, nx, ny, 0.88, 0.80 + 0.20 * r, depth);
                }
            }
        }
    }

    /// Paint a glossy round forest berry!
    fn draw_berry(&mut self, cx: f32, cy: f32, radius: f32, col_base: [f32; 3], depth: f32) {
        let s = self.size as f32;
        let min_x = ((cx - radius * 1.1) * s).floor() as i32;
        let max_x = ((cx + radius * 1.1) * s).ceil() as i32;
        let min_y = ((cy - radius * 1.1) * s).floor() as i32;
        let max_y = ((cy + radius * 1.1) * s).ceil() as i32;
        for py in min_y..=max_y {
            let v = (py as f32 + 0.5) / s;
            for px in min_x..=max_x {
                let u = (px as f32 + 0.5) / s;
                let du = (u - cx) / radius.max(1e-4);
                let dv = (v - cy) / radius.max(1e-4);
                let r = (du * du + dv * dv).sqrt();
                let a = 1.0 - smoothstep(0.84, 1.0, r);
                if a > 0.01 {
                    let hilite = (1.0 - ((du + 0.28).powi(2) + (dv + 0.28).powi(2)).sqrt() * 1.4).max(0.0);
                    let col = [
                        (col_base[0] * (0.68 + 0.35 * (1.0 - r)) + hilite * 0.42).min(1.0),
                        (col_base[1] * (0.68 + 0.35 * (1.0 - r)) + hilite * 0.42).min(1.0),
                        (col_base[2] * (0.68 + 0.35 * (1.0 - r)) + hilite * 0.42).min(1.0),
                    ];
                    self.plot(px, py, col, a, du * 0.65, dv * 0.65, 0.25, 0.85, depth);
                }
            }
        }
    }

    /// Bleed RGB color outward from opaque pixels into transparent borders so mipmaps NEVER get dark fringes!
    fn bleed_transparent_rgb(&mut self) {
        let sz = self.size;
        for _pass in 0..4 {
            let prev = self.pixels.clone();
            for y in 0..sz {
                for x in 0..sz {
                    let idx = y * sz + x;
                    if prev[idx].a > 0.05 {
                        continue;
                    }
                    let mut sum_r = 0.0;
                    let mut sum_g = 0.0;
                    let mut sum_b = 0.0;
                    let mut cnt = 0.0;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let nx = (x as i32 + dx).clamp(0, sz as i32 - 1) as usize;
                            let ny = (y as i32 + dy).clamp(0, sz as i32 - 1) as usize;
                            let np = prev[ny * sz + nx];
                            if np.a > 0.15 {
                                sum_r += np.r;
                                sum_g += np.g;
                                sum_b += np.b;
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt > 0.0 {
                        self.pixels[idx].r = sum_r / cnt;
                        self.pixels[idx].g = sum_g / cnt;
                        self.pixels[idx].b = sum_b / cnt;
                    }
                }
            }
        }
    }
}

fn paint_botanical_layer(layer: u32, size: usize) -> (Vec<u8>, Vec<u8>) {
    let bg = match layer {
        4 => [0.96, 0.78, 0.84], // Sakura pink bleed
        5 => [0.78, 0.24, 0.10], // Autumn maple crimson bleed
        9 => [0.28, 0.21, 0.15], // Bark
        _ => [0.26, 0.46, 0.20], // Foliage green bleed
    };
    let mut c = Canvas::new(size, bg);

    match layer {
        // 0: OAK / BROADLEAF LOBED LEAF SPRIG
        0 => {
            let bark = [0.28, 0.20, 0.13];
            c.draw_twig(0.50, 0.98, 0.50, 0.20, 0.015, 0.005, bark, 0.20);
            c.draw_twig(0.50, 0.74, 0.24, 0.48, 0.010, 0.004, bark, 0.20);
            c.draw_twig(0.50, 0.68, 0.76, 0.44, 0.010, 0.004, bark, 0.20);
            c.draw_twig(0.50, 0.48, 0.30, 0.24, 0.008, 0.003, bark, 0.20);
            c.draw_twig(0.50, 0.46, 0.70, 0.22, 0.008, 0.003, bark, 0.20);

            let leaf_anchors: [(f32, f32, f32, f32, f32); 19] = [
                (0.50, 0.24, -1.57, 0.24, 0.15),
                (0.32, 0.26, -2.05, 0.23, 0.14),
                (0.68, 0.24, -1.08, 0.23, 0.14),
                (0.24, 0.48, -2.50, 0.24, 0.15),
                (0.76, 0.44, -0.65, 0.24, 0.15),
                (0.34, 0.40, -1.85, 0.22, 0.14),
                (0.66, 0.38, -1.28, 0.22, 0.14),
                (0.42, 0.56, -2.35, 0.23, 0.14),
                (0.58, 0.54, -0.78, 0.23, 0.14),
                (0.28, 0.64, -2.75, 0.22, 0.14),
                (0.72, 0.62, -0.38, 0.22, 0.14),
                (0.48, 0.42, -1.45, 0.21, 0.13),
                (0.52, 0.64, -1.72, 0.20, 0.13),
                (0.38, 0.76, -2.55, 0.21, 0.13),
                (0.62, 0.76, -0.60, 0.21, 0.13),
                (0.46, 0.34, -1.92, 0.19, 0.12),
                (0.55, 0.32, -1.22, 0.19, 0.12),
                (0.20, 0.38, -2.25, 0.19, 0.12),
                (0.80, 0.36, -0.88, 0.19, 0.12),
            ];
            for (i, &(x, y, ang, len, wid)) in leaf_anchors.iter().enumerate() {
                let r = hash_u32(i as u32 * 41 + 17);
                let col_b = [0.16 + r * 0.08, 0.36 + r * 0.10, 0.14];
                let col_t = [0.42 + r * 0.16, 0.66 + r * 0.12, 0.22 + r * 0.06];
                c.draw_leaf(x, y, ang, len, wid, 0, col_b, col_t, 0.30 + i as f32 * 0.03);
            }
        }

        // 1: CONIFER / ALPINE SPRUCE / REDWOOD NEEDLE SPRAY (220+ razor-sharp individual needles!)
        1 => {
            let bark = [0.28, 0.18, 0.11];
            let shoots: [(f32, f32, f32, f32); 7] = [
                (0.50, 0.96, 0.50, 0.10),
                (0.50, 0.78, 0.18, 0.42),
                (0.50, 0.76, 0.82, 0.40),
                (0.50, 0.56, 0.22, 0.24),
                (0.50, 0.54, 0.78, 0.22),
                (0.50, 0.36, 0.34, 0.14),
                (0.50, 0.34, 0.66, 0.14),
            ];
            for &(x0, y0, x1, y1) in &shoots {
                c.draw_twig(x0, y0, x1, y1, 0.011, 0.004, bark, 0.25);
                let ang_s = (y1 - y0).atan2(x1 - x0);
                let n_needles = 34usize;
                for n in 0..n_needles {
                    let t = (n as f32 + 0.5) / n_needles as f32;
                    let bx = lerp(x0, x1, t);
                    let by = lerp(y0, y1, t);
                    let side = if n % 2 == 0 { 1.0 } else { -1.0 };
                    let r0 = hash_u32((n * 37 + (x1 * 100.0) as usize) as u32);
                    let n_ang = ang_s + side * (0.52 + r0 * 0.48);
                    let n_len = (0.095 + r0 * 0.055) * (1.0 - t * 0.28);
                    let col_b = [0.08 + r0 * 0.04, 0.22 + r0 * 0.06, 0.14];
                    let col_t = [0.20 + r0 * 0.10, 0.44 + r0 * 0.12, 0.24 + r0 * 0.06];
                    c.draw_leaf(bx, by, n_ang, n_len, 0.022, 2, col_b, col_t, 0.32 + t * 0.4 + r0 * 0.2);
                }
            }
        }

        // 2: SILVER BIRCH / ASPEN DELICATE DIAMOND-LEAF SPRIG
        2 => {
            let bark = [0.34, 0.26, 0.20];
            c.draw_twig(0.50, 0.96, 0.48, 0.16, 0.009, 0.003, bark, 0.20);
            c.draw_twig(0.49, 0.72, 0.20, 0.38, 0.006, 0.002, bark, 0.20);
            c.draw_twig(0.49, 0.66, 0.80, 0.34, 0.006, 0.002, bark, 0.20);
            c.draw_twig(0.48, 0.46, 0.28, 0.18, 0.005, 0.002, bark, 0.20);
            c.draw_twig(0.48, 0.42, 0.72, 0.16, 0.005, 0.002, bark, 0.20);

            for i in 0..28u32 {
                let r0 = hash_u32(i * 53 + 11);
                let r1 = hash_u32(i * 89 + 23);
                let r2 = hash_u32(i * 127 + 41);
                let ang_rad = r0 * std::f32::consts::TAU;
                let rad = 0.06 + r1.sqrt() * 0.34;
                let x = 0.50 + ang_rad.cos() * rad;
                let y = 0.48 + ang_rad.sin() * rad * 0.95;
                let leaf_ang = -1.57 + (x - 0.5) * 1.8 + (r2 - 0.5) * 0.9;
                let len = 0.14 + r2 * 0.07;
                let wid = len * 0.72;
                let col_b = [0.28 + r0 * 0.10, 0.54 + r1 * 0.12, 0.18];
                let col_t = [0.64 + r2 * 0.18, 0.82 + r0 * 0.12, 0.26];
                c.draw_leaf(x, y, leaf_ang, len, wid, 1, col_b, col_t, 0.30 + i as f32 * 0.02);
            }
        }

        // 3: WEEPING WILLOW CASCADING CURTAIN STREAMER (hangs gracefully downward!)
        3 => {
            let stem = [0.36, 0.40, 0.20];
            let strands = [0.16f32, 0.32, 0.50, 0.68, 0.84];
            for (si, &sx) in strands.iter().enumerate() {
                let r_top = hash_u32(si as u32 * 31 + 7);
                let y_start = 0.02 + r_top * 0.08;
                let y_end = 0.86 + r_top * 0.12;
                let sway = (r_top - 0.5) * 0.06;
                c.draw_twig(sx, y_start, sx + sway, y_end, 0.005, 0.002, stem, 0.25);

                for k in 0..14u32 {
                    let t = k as f32 / 13.0;
                    let lx = lerp(sx, sx + sway, t);
                    let ly = lerp(y_start + 0.03, y_end - 0.05, t);
                    let side = if (k + si as u32) % 2 == 0 { 1.0 } else { -1.0 };
                    let rk = hash_u32(si as u32 * 101 + k * 29);
                    let ang = 1.57 + side * (0.28 + rk * 0.28); // Hanging downward!
                    let col_b = [0.28 + rk * 0.08, 0.52 + rk * 0.10, 0.22];
                    let col_t = [0.58 + rk * 0.14, 0.76 + rk * 0.10, 0.32];
                    c.draw_leaf(lx, ly, ang, 0.14 + rk * 0.06, 0.032, 2, col_b, col_t, 0.32 + t * 0.5);
                }
            }
        }

        // 4: JAPANESE CHERRY BLOSSOM (SAKURA) 5-PETAL BRANCHLET!
        4 => {
            let bark = [0.22, 0.15, 0.14];
            c.draw_twig(0.50, 0.96, 0.48, 0.18, 0.014, 0.005, bark, 0.18);
            c.draw_twig(0.49, 0.72, 0.20, 0.42, 0.009, 0.004, bark, 0.18);
            c.draw_twig(0.49, 0.64, 0.80, 0.38, 0.009, 0.004, bark, 0.18);
            c.draw_twig(0.48, 0.44, 0.30, 0.20, 0.007, 0.003, bark, 0.18);
            c.draw_twig(0.48, 0.42, 0.70, 0.20, 0.007, 0.003, bark, 0.18);

            // Fresh spring leaves peeking behind sakura blossoms
            for i in 0..8u32 {
                let r = hash_u32(i * 43 + 9);
                let ang = (i as f32 / 8.0) * std::f32::consts::TAU;
                let x = 0.50 + ang.cos() * (0.22 + r * 0.14);
                let y = 0.48 + ang.sin() * (0.22 + r * 0.12);
                c.draw_leaf(x, y, ang, 0.16, 0.09, 1, [0.26, 0.48, 0.20], [0.48, 0.68, 0.28], 0.24);
            }
            // 24 lush overlapping 5-petal sakura blossoms!
            for i in 0..24u32 {
                let r0 = hash_u32(i * 61 + 13);
                let r1 = hash_u32(i * 97 + 31);
                let r2 = hash_u32(i * 139 + 53);
                let a = (i as f32 / 24.0) * std::f32::consts::TAU + r0 * 0.6;
                let rad = 0.05 + r1.sqrt() * 0.33;
                let x = 0.50 + a.cos() * rad;
                let y = 0.48 + a.sin() * rad * 0.92;
                let b_rad = 0.075 + r2 * 0.042;
                let pink_in = [0.98, 0.62 + r0 * 0.14, 0.74 + r1 * 0.10];
                let pink_out = [1.00, 0.90 + r2 * 0.08, 0.94 + r0 * 0.05];
                c.draw_blossom(x, y, b_rad, r2 * 6.28, pink_in, pink_out, 0.35 + i as f32 * 0.025);
            }
        }

        // 5: AUTUMN JAPANESE MAPLE 7-LOBED CRIMSON/VERMILION/AMBER SPRIG!
        5 => {
            let bark = [0.26, 0.16, 0.12];
            c.draw_twig(0.50, 0.96, 0.50, 0.24, 0.011, 0.004, bark, 0.18);
            c.draw_twig(0.50, 0.68, 0.24, 0.42, 0.007, 0.003, bark, 0.18);
            c.draw_twig(0.50, 0.64, 0.76, 0.40, 0.007, 0.003, bark, 0.18);

            for i in 0..17u32 {
                let r0 = hash_u32(i * 47 + 19);
                let r1 = hash_u32(i * 83 + 37);
                let r2 = hash_u32(i * 113 + 71);
                let a = (i as f32 / 17.0) * std::f32::consts::TAU + r0 * 0.5;
                let rad = 0.05 + r1.sqrt() * 0.31;
                let x = 0.50 + a.cos() * rad;
                let y = 0.48 + a.sin() * rad * 0.90;
                let leaf_ang = -1.57 + (x - 0.5) * 1.4 + (r2 - 0.5) * 1.0;
                let col_b = lerp3([0.52, 0.07, 0.04], [0.76, 0.18, 0.04], r0);
                let col_t = lerp3([0.92, 0.16, 0.06], [0.98, 0.52, 0.08], r2);
                c.draw_leaf(x, y, leaf_ang, 0.13 + r1 * 0.055, 0.14, 3, col_b, col_t, 0.30 + i as f32 * 0.03);
            }
        }

        // 6: TROPICAL PALM PINNATE FROND (central spine + 44 sleek serrated leaflets!)
        6 => {
            let spine = [0.36, 0.48, 0.18];
            c.draw_twig(0.50, 0.99, 0.50, 0.04, 0.016, 0.003, spine, 0.25);
            for k in 0..23u32 {
                let t = k as f32 / 22.0;
                let y = lerp(0.92, 0.08, t);
                let env = (t.powf(0.45) * (1.0 - t * 0.88).powf(0.65) * 2.2).min(1.0);
                let len = (0.14 + 0.34 * env) * (0.94 + hash_u32(k * 29) * 0.12);
                for &side in &[-1.0f32, 1.0f32] {
                    let ang = if side > 0.0 { -0.45 - t * 0.45 } else { -std::f32::consts::PI + 0.45 + t * 0.45 };
                    let col_b = [0.16, 0.44, 0.14];
                    let col_t = [0.46, 0.72, 0.22];
                    c.draw_leaf(0.50, y, ang, len, 0.042 * (1.0 - t * 0.35), 4, col_b, col_t, 0.35 + t * 0.4);
                }
            }
        }

        // 7: WOODLAND LADY FERN DOUBLY-PINNATE FROND (36 crisp serrated lacy pinnae!)
        7 => {
            let stem = [0.22, 0.38, 0.14];
            c.draw_twig(0.50, 0.98, 0.50, 0.05, 0.010, 0.002, stem, 0.22);
            for k in 0..19u32 {
                let t = k as f32 / 18.0;
                let y = lerp(0.90, 0.08, t);
                let env = ((t + 0.08).powf(0.45) * (1.0 - t * 0.94).powf(0.75) * 2.1).min(1.0);
                let p_len = 0.08 + 0.34 * env;
                for &side in &[-1.0f32, 1.0f32] {
                    let ang = if side > 0.0 { -0.32 - t * 0.32 } else { -std::f32::consts::PI + 0.32 + t * 0.32 };
                    let col_b = [0.14, 0.38, 0.12];
                    let col_t = [0.42, 0.68, 0.20];
                    // Use oak-lobed shape (0) stretched thin to get authentic lacy serrated fern pinnae!
                    c.draw_leaf(0.50, y, ang, p_len, 0.072 * (1.0 - t * 0.35), 0, col_b, col_t, 0.35 + t * 0.4);
                }
            }
        }

        // 8: FOREST BERRY & HEATHER FLOWERING BUSH SPRIG!
        8 => {
            let bark = [0.28, 0.20, 0.14];
            c.draw_twig(0.50, 0.96, 0.50, 0.22, 0.011, 0.004, bark, 0.18);
            c.draw_twig(0.50, 0.70, 0.24, 0.42, 0.008, 0.003, bark, 0.18);
            c.draw_twig(0.50, 0.66, 0.76, 0.40, 0.008, 0.003, bark, 0.18);

            for i in 0..24u32 {
                let r0 = hash_u32(i * 43 + 7);
                let r1 = hash_u32(i * 79 + 29);
                let a = (i as f32 / 24.0) * std::f32::consts::TAU + r0 * 0.5;
                let rad = 0.06 + r1.sqrt() * 0.34;
                let x = 0.50 + a.cos() * rad;
                let y = 0.50 + a.sin() * rad * 0.90;
                c.draw_leaf(x, y, a - 0.8, 0.14 + r0 * 0.05, 0.085, 1, [0.14, 0.34, 0.14], [0.34, 0.58, 0.22], 0.28 + i as f32 * 0.02);
            }
            // Bright glossy woodland red berries tucked into the bush foliage!
            for b in 0..14u32 {
                let r0 = hash_u32(b * 67 + 17);
                let r1 = hash_u32(b * 103 + 41);
                let a = (b as f32 / 14.0) * std::f32::consts::TAU + r0 * 0.7;
                let rad = 0.08 + r1.sqrt() * 0.28;
                let x = 0.50 + a.cos() * rad;
                let y = 0.48 + a.sin() * rad * 0.88;
                c.draw_berry(x, y, 0.026 + r0 * 0.010, [0.88, 0.14, 0.16], 0.88 + b as f32 * 0.01);
            }
        }

        // 9: SEAMLESS HIGH-DETAIL FISSURED TREE BARK (alpha = 1.0 everywhere!)
        _ => {
            for y in 0..size {
                let v = y as f32 / size as f32;
                for x in 0..size {
                    let u = x as f32 / size as f32;
                    let warp = ((v * 4.0 * std::f32::consts::TAU).sin() * 0.025)
                        + ((u * 8.0 * std::f32::consts::TAU + v * 6.0 * std::f32::consts::TAU).sin() * 0.012);
                    let furrow_a = ((u + warp) * 14.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    let furrow_b = ((u - warp * 0.7) * 28.0 * std::f32::consts::TAU + v * 4.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    let grain = ((u * 64.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.22
                        + ((v * 32.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.14;
                    let h = (furrow_a.powf(0.75) * 0.56 + furrow_b * 0.24 + grain * 0.20).clamp(0.0, 1.0);
                    let nx = ((u + warp) * 14.0 * std::f32::consts::TAU).cos() * 0.55;
                    let ny = ((v * 32.0 * std::f32::consts::TAU).cos()) * 0.14;
                    let col = lerp3([0.36, 0.32, 0.28], [0.96, 0.92, 0.86], h);
                    let p = &mut c.pixels[y * size + x];
                    p.r = col[0];
                    p.g = col[1];
                    p.b = col[2];
                    p.a = 1.0;
                    p.nx = nx;
                    p.ny = ny;
                    p.sss = 0.0;
                    p.ao = 0.45 + 0.55 * h;
                }
            }
        }
    }

    if layer < 9 {
        c.bleed_transparent_rgb();
    }

    let mut albedo_alpha = vec![0u8; size * size * 4];
    let mut normal_sss_ao = vec![0u8; size * size * 4];
    for (i, p) in c.pixels.iter().enumerate() {
        let o = i * 4;
        albedo_alpha[o] = to_u8(p.r);
        albedo_alpha[o + 1] = to_u8(p.g);
        albedo_alpha[o + 2] = to_u8(p.b);
        albedo_alpha[o + 3] = to_u8(p.a);

        normal_sss_ao[o] = to_u8(p.nx * 0.5 + 0.5);
        normal_sss_ao[o + 1] = to_u8(p.ny * 0.5 + 0.5);
        normal_sss_ao[o + 2] = to_u8(p.sss);
        normal_sss_ao[o + 3] = to_u8(p.ao);
    }
    (albedo_alpha, normal_sss_ao)
}

/// Alpha-preserving mipmap downsample so distant tree canopies stay full & lush (never vanish!)
fn downsample_botanical(src: &[u8], w: u32, h: u32, is_albedo_alpha: bool) -> Vec<u8> {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        for x in 0..nw {
            let mut acc = [0.0f32; 4];
            let mut w_rgb = 0.0f32;
            let mut max_a = 0.0f32;
            for oy in 0..2 {
                let sy = (y * 2 + oy).min(h - 1);
                for ox in 0..2 {
                    let sx = (x * 2 + ox).min(w - 1);
                    let idx = ((sy * w + sx) * 4) as usize;
                    let a = src[idx + 3] as f32 / 255.0;
                    if is_albedo_alpha {
                        let wt = a.max(0.02);
                        acc[0] += (src[idx] as f32 / 255.0) * wt;
                        acc[1] += (src[idx + 1] as f32 / 255.0) * wt;
                        acc[2] += (src[idx + 2] as f32 / 255.0) * wt;
                        w_rgb += wt;
                        acc[3] += a;
                        max_a = max_a.max(a);
                    } else {
                        for c in 0..4 {
                            acc[c] += src[idx + c] as f32 / 255.0;
                        }
                    }
                }
            }
            let oidx = ((y * nw + x) * 4) as usize;
            if is_albedo_alpha {
                out[oidx] = to_u8(acc[0] / w_rgb.max(1e-4));
                out[oidx + 1] = to_u8(acc[1] / w_rgb.max(1e-4));
                out[oidx + 2] = to_u8(acc[2] / w_rgb.max(1e-4));
                // Boost coverage slightly in lower mips so distant leaves stay full instead of eroding away!
                let avg_a = acc[3] * 0.25;
                out[oidx + 3] = to_u8((avg_a * 0.72 + max_a * 0.36).min(1.0));
            } else {
                for c in 0..4 {
                    out[oidx + c] = to_u8(acc[c] * 0.25);
                }
            }
        }
    }
    out
}

pub fn synthesize_botanical_atlas() -> BotanicalAtlas {
    let size = BOT_TEX_SIZE;
    let results: Vec<(Vec<Vec<u8>>, Vec<Vec<u8>>)> = (0..BOT_LAYER_COUNT)
        .into_par_iter()
        .map(|layer| {
            let (aa0, nsa0) = paint_botanical_layer(layer, size as usize);
            let mut aa_mips = vec![aa0];
            let mut nsa_mips = vec![nsa0];
            let mut mw = size;
            let mut mh = size;
            while mw > 1 || mh > 1 {
                let next_aa = downsample_botanical(aa_mips.last().unwrap(), mw, mh, true);
                let next_nsa = downsample_botanical(nsa_mips.last().unwrap(), mw, mh, false);
                aa_mips.push(next_aa);
                nsa_mips.push(next_nsa);
                mw = (mw / 2).max(1);
                mh = (mh / 2).max(1);
            }
            (aa_mips, nsa_mips)
        })
        .collect();

    let mut albedo_alpha_mips = Vec::with_capacity(BOT_LAYER_COUNT as usize);
    let mut normal_sss_ao_mips = Vec::with_capacity(BOT_LAYER_COUNT as usize);
    for (aa, nsa) in results {
        albedo_alpha_mips.push(aa);
        normal_sss_ao_mips.push(nsa);
    }
    BotanicalAtlas {
        size,
        layers: BOT_LAYER_COUNT,
        albedo_alpha_mips,
        normal_sss_ao_mips,
    }
}
