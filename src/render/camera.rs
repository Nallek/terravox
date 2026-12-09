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

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (1.0 - scroll_delta * 0.11).clamp(0.5, 1.8);
        self.distance = (self.distance * factor).clamp(18.0, 720.0);
    }

    pub fn move_wasd(&mut self, fwd: f32, right: f32, up: f32, dt: f32) {
        let speed = (self.distance * 0.72).clamp(25.0, 260.0) * dt;
        let f = Vec3::new(self.forward().x, 0.0, self.forward().z).normalize_or_zero();
        let r = self.right();
        self.target += (f * fwd + r * right + Vec3::Y * up) * speed;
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
