use glam::{Mat4, Vec2, Vec3, Vec4};

#[derive(Debug, Clone)]
pub struct Camera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera {
    pub fn new(target: Vec3, aspect: f32) -> Self {
        Self {
            target,
            yaw: 0.68,
            pitch: 0.56,
            distance: 215.0,
            fov_y: 46.0_f32.to_radians(),
            aspect: aspect.max(0.1),
            near: 0.5,
            far: 2400.0,
        }
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.yaw.sin() * cp,
            self.pitch.sin(),
            self.yaw.cos() * cp,
        ) * self.distance;
        self.target + offset
    }

    pub fn forward(&self) -> Vec3 {
        (self.target - self.eye()).normalize_or_zero()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or_zero()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or_zero()
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, Vec3::Y)
    }

    pub fn proj_matrix(&self) -> Mat4 {
        Mat4::perspective_rh(self.fov_y, self.aspect.max(0.1), self.near, self.far)
    }

    pub fn view_proj(&self) -> Mat4 {
        self.proj_matrix() * self.view_matrix()
    }

    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        self.yaw -= delta_x * 0.0055;
        self.pitch = (self.pitch + delta_y * 0.0055).clamp(0.06, 1.48);
    }

    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let scale = self.distance * 0.0014;
        let right = self.right();
        let fwd_xz = Vec3::new(self.forward().x, 0.0, self.forward().z).normalize_or_zero();
        self.target -= right * (delta_x * scale);
        self.target += fwd_xz * (delta_y * scale);
    }

    pub fn configure_for_world(&mut self, world_extent_m: f32) {
        self.near = (world_extent_m * 0.00025).clamp(0.4, 2.0);
        self.far = (world_extent_m * 4.5).max(3200.0);
    }

    pub fn zoom_clamped(&mut self, scroll_delta: f32, max_dist: f32) {
        let factor = (1.0 - scroll_delta * 0.11).clamp(0.5, 1.8);
        self.distance = (self.distance * factor).clamp(12.0, max_dist.max(720.0));
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        self.zoom_clamped(scroll_delta, 4800.0);
    }

    pub fn move_wasd(&mut self, fwd: f32, right: f32, up: f32, dt: f32) {
        let speed = (self.distance * 0.78).clamp(22.0, 1400.0) * dt;
        let f = Vec3::new(self.forward().x, 0.0, self.forward().z).normalize_or_zero();
        let r = self.right();
        self.target += (f * fwd + r * right + Vec3::Y * up) * speed;
    }

    /// Extract 6 normalized Gribb-Hartmann view frustum planes (ax + by + cz + d >= 0 inside)
    pub fn frustum_planes(&self) -> [Vec4; 6] {
        let m = self.view_proj();
        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);
        let raw = [
            r3 + r0, // Left
            r3 - r0, // Right
            r3 + r1, // Bottom
            r3 - r1, // Top
            r2,      // Near (wgpu [0..1] depth!)
            r3 - r2, // Far
        ];
        raw.map(|p| {
            let len = p.truncate().length().max(1e-6);
            p / len
        })
    }

    /// Fast AABB vs 6-plane frustum intersection test (returns false only if completely outside!)
    pub fn aabb_visible(planes: &[Vec4; 6], min: Vec3, max: Vec3) -> bool {
        for p in planes {
            let px = if p.x >= 0.0 { max.x } else { min.x };
            let py = if p.y >= 0.0 { max.y } else { min.y };
            let pz = if p.z >= 0.0 { max.z } else { min.z };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }

    /// Convert pixel cursor coordinates (0..width, 0..height) to a world-space ray (origin, unit dir)
    pub fn screen_to_ray(&self, cursor_px: Vec2, viewport_size: Vec2) -> (Vec3, Vec3) {
        let ndc_x = (cursor_px.x / viewport_size.x.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (cursor_px.y / viewport_size.y.max(1.0)) * 2.0;

        let inv_vp = self.view_proj().inverse();
        let near_p = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_p = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);

        let near_w = near_p.truncate() / near_p.w.max(1e-6);
        let far_w = far_p.truncate() / far_p.w.max(1e-6);
        let dir = (far_w - near_w).normalize_or_zero();
        (self.eye(), dir)
    }
}
