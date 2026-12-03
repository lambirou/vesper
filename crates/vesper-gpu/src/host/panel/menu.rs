//! Interactive Tilde (`~`) Vesper Control Center menu — dark neutral graphite aesthetic
//! with smooth micro-animations and exact optical text alignment.

use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HWND, POINT as WIN_POINT};
use windows::Win32::Graphics::Gdi::ScreenToClient;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_LBUTTON, VK_OEM_3, VK_RETURN, VK_RIGHT, VK_TAB, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::draw2d::{Canvas, ease_out_cubic, lerp_rgb, smooth_exp};
use super::font::Weight;
use super::{
    BORDER, BORDER_BRIGHT, BUILD_TAG, CRIMSON, CRIMSON_BORDER, CRIMSON_FILL, CRIMSON_SOFT, DIM, DIVIDER, GREEN,
    GraphCeiling, HudCorner, HudMode, HudScale, HudSettings, MENU_H, MENU_W, MUTED, ORANGE, RED, SURFACE,
    SURFACE_ACTIVE, SURFACE_HOVER, SURFACE_RAISED, Snapshot, TRACK, WELL_BG, WHITE, client_rect_px,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MenuTab {
    Overlay,
    Lighting,
    Pacing,
    Lab,
}

impl MenuTab {
    const fn index(self) -> usize {
        match self {
            MenuTab::Overlay => 0,
            MenuTab::Lighting => 1,
            MenuTab::Pacing => 2,
            MenuTab::Lab => 3,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveSlider {
    AmbientLevel,
    AmbientFloor,
    AmbientAir,
    AmbientReflect,
    AmbientShade,
    TexStageMs,
    TexStageMb,
    RamFloorGb,
    MouseSens,
}

#[derive(Clone, Copy)]
struct Rect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Rect {
    const fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    fn contains(self, px: i32, py: i32) -> bool {
        px >= self.x as i32
            && py >= self.y as i32
            && px < (self.x + self.w) as i32
            && py < (self.y + self.h) as i32
    }
}

const MAX_ROWS: usize = 7;

/// Smooth spring/exponential animation state for menu transitions & controls.
struct MenuAnim {
    started: Instant,
    last_step: Instant,
    last_pulse: Instant,
    open_t: f32,
    tab_pos: f32,
    focus_pos: f32,
    seg_pos: [f32; MAX_ROWS],
    toggle_t: [f32; MAX_ROWS],
    slider_hot: [f32; MAX_ROWS],
    pulse_phase: f32,
}

impl MenuAnim {
    fn new(now: Instant) -> Self {
        Self {
            started: now,
            last_step: now,
            last_pulse: now,
            open_t: 1.0,
            tab_pos: 0.0,
            focus_pos: 0.0,
            seg_pos: [0.0; MAX_ROWS],
            toggle_t: [0.0; MAX_ROWS],
            slider_hot: [0.0; MAX_ROWS],
            pulse_phase: 1.0,
        }
    }

    fn snap_for_tab(&mut self, tab: MenuTab, focus_row: usize, hud: &HudSettings) {
        self.open_t = 1.0;
        self.tab_pos = tab.index() as f32;
        self.focus_pos = focus_row as f32;
        self.seg_pos = target_seg_positions(tab, hud);
        self.toggle_t = target_toggle_states(tab);
        self.slider_hot = [0.0; MAX_ROWS];
    }

    fn snap_controls_only(&mut self, tab: MenuTab, hud: &HudSettings) {
        self.seg_pos = target_seg_positions(tab, hud);
        self.toggle_t = target_toggle_states(tab);
        self.slider_hot = [0.0; MAX_ROWS];
    }

    fn step(
        &mut self,
        now: Instant,
        tab: MenuTab,
        focus_row: usize,
        hud: &HudSettings,
        hover_pt: Option<(i32, i32)>,
        active_slider: Option<ActiveSlider>,
    ) -> bool {
        let dt = (now - self.last_step).as_secs_f32().clamp(0.001, 0.08);
        self.last_step = now;
        self.pulse_phase = (now - self.started).as_secs_f32() * 2.4;

        let mut moved = false;
        let (ot, m) = smooth_exp(self.open_t, 1.0, 18.0, dt);
        self.open_t = ot;
        moved |= m;

        let (tp, m) = smooth_exp(self.tab_pos, tab.index() as f32, 20.0, dt);
        self.tab_pos = tp;
        moved |= m;

        let (fp, m) = smooth_exp(self.focus_pos, focus_row as f32, 22.0, dt);
        self.focus_pos = fp;
        moved |= m;

        let seg_targets = target_seg_positions(tab, hud);
        let tog_targets = target_toggle_states(tab);
        for i in 0..MAX_ROWS {
            let (sp, m1) = smooth_exp(self.seg_pos[i], seg_targets[i], 20.0, dt);
            let (tt, m2) = smooth_exp(self.toggle_t[i], tog_targets[i], 18.0, dt);
            self.seg_pos[i] = sp;
            self.toggle_t[i] = tt;
            moved |= m1 || m2;

            let y = row_y(i);
            let is_drag = slider_for_row(tab, i).is_some_and(|s| active_slider == Some(s));
            let is_hot = hover_pt.is_some_and(|(hx, hy)| slider_track_hit_rect(y).contains(hx, hy));
            let tgt = if is_drag { 1.0 } else if is_hot { 0.55 } else { 0.0 };
            let (hl, m3) = smooth_exp(self.slider_hot[i], tgt, 16.0, dt);
            self.slider_hot[i] = hl;
            moved |= m3;
        }

        if moved || now.duration_since(self.last_pulse) >= Duration::from_millis(50) {
            self.last_pulse = now;
            true
        } else {
            false
        }
    }
}

fn slider_for_row(tab: MenuTab, row: usize) -> Option<ActiveSlider> {
    match (tab, row) {
        (MenuTab::Lighting, 1) => Some(ActiveSlider::AmbientLevel),
        (MenuTab::Lighting, 2) => Some(ActiveSlider::AmbientFloor),
        (MenuTab::Lighting, 3) => Some(ActiveSlider::AmbientAir),
        (MenuTab::Lighting, 4) => Some(ActiveSlider::AmbientReflect),
        (MenuTab::Lighting, 5) => Some(ActiveSlider::AmbientShade),
        (MenuTab::Pacing, 1) => Some(ActiveSlider::TexStageMs),
        (MenuTab::Pacing, 2) => Some(ActiveSlider::TexStageMb),
        (MenuTab::Pacing, 4) => Some(ActiveSlider::RamFloorGb),
        (MenuTab::Lab, 2) => Some(ActiveSlider::MouseSens),
        _ => None,
    }
}

fn target_seg_positions(tab: MenuTab, hud: &HudSettings) -> [f32; MAX_ROWS] {
    let mut out = [0.0; MAX_ROWS];
    match tab {
        MenuTab::Overlay => {
            out[0] = match hud.mode {
                HudMode::Off => 0.0,
                HudMode::Basic => 1.0,
                HudMode::Advanced => 2.0,
            };
            out[1] = match hud.corner {
                HudCorner::TopLeft => 0.0,
                HudCorner::TopRight => 1.0,
                HudCorner::BottomLeft => 2.0,
                HudCorner::BottomRight => 3.0,
            };
            out[2] = match hud.ceiling {
                GraphCeiling::Ms50 => 0.0,
                GraphCeiling::Ms100 => 1.0,
                GraphCeiling::Ms200 => 2.0,
            };
            out[3] = if hud.target_fps >= 60 { 1.0 } else { 0.0 };
            out[4] = match hud.scale {
                HudScale::Auto => 0.0,
                HudScale::X1 => 1.0,
                HudScale::X2 => 2.0,
            };
        }
        MenuTab::Pacing => {
            out[0] = pacing_preset_idx() as f32;
        }
        MenuTab::Lab => {
            out[5] = speed_preset_idx() as f32;
        }
        MenuTab::Lighting => {}
    }
    out
}

fn target_toggle_states(tab: MenuTab) -> [f32; MAX_ROWS] {
    let mut out = [0.0; MAX_ROWS];
    let f = |b: bool| if b { 1.0 } else { 0.0 };
    match tab {
        MenuTab::Lighting => {
            out[0] = f(crate::ambient::live_state().enabled);
        }
        MenuTab::Pacing => {
            out[3] = f(crate::live_controls::tex_catchup());
        }
        MenuTab::Lab => {
            out[0] = f(crate::live_controls::tearing_enabled());
            out[1] = f(crate::live_controls::kbm_enabled());
            out[3] = f(crate::live_controls::mouse_invert_y());
            out[4] = f(crate::draw::live_indirect_clamp());
        }
        MenuTab::Overlay => {
            out[5] = f(super::super::telemetry::stream_diag_enabled());
        }
    }
    out
}

pub(super) struct MenuState {
    pub(super) open: bool,
    pub(super) tab: MenuTab,
    focus_row: usize,
    active_slider: Option<ActiveSlider>,
    hover_pt: Option<(i32, i32)>,
    was_lbutton: bool,
    was_tilde: bool,
    was_esc: bool,
    was_tab: bool,
    was_up: bool,
    was_down: bool,
    was_left: bool,
    was_right: bool,
    was_enter: bool,
    last_repeat: Instant,
    anim: MenuAnim,
}

impl MenuState {
    pub(super) fn new() -> Self {
        let now = Instant::now();
        Self {
            open: false,
            tab: MenuTab::Overlay,
            focus_row: 0,
            active_slider: None,
            hover_pt: None,
            was_lbutton: false,
            was_tilde: false,
            was_esc: false,
            was_tab: false,
            was_up: false,
            was_down: false,
            was_left: false,
            was_right: false,
            was_enter: false,
            last_repeat: now,
            anim: MenuAnim::new(now),
        }
    }

    #[cfg(test)]
    pub(super) fn snap_animations(&mut self, hud: &HudSettings) {
        self.anim.snap_for_tab(self.tab, self.focus_row, hud);
    }

    pub(super) fn open_offset_y(&self) -> i32 {
        let ease = ease_out_cubic(self.anim.open_t);
        ((1.0 - ease) * 6.0).round() as i32
    }

    fn rows_in_tab(&self) -> usize {
        match self.tab {
            MenuTab::Overlay => 7,
            MenuTab::Lighting => 7,
            MenuTab::Pacing => 6,
            MenuTab::Lab => 7,
        }
    }

    pub(super) fn poll(
        &mut self,
        hwnd: isize,
        win_size: (u32, u32),
        scale: u32,
        hud: &mut HudSettings,
    ) -> bool {
        if !is_foreground() {
            self.was_tilde = false;
            self.was_lbutton = false;
            self.active_slider = None;
            if self.open {
                self.open = false;
                crate::live_controls::set_menu_open(false);
                return true;
            }
            return false;
        }

        let mut dirty = false;
        let tilde = key_down(i32::from(VK_OEM_3));
        if tilde && !self.was_tilde {
            self.open = !self.open;
            self.active_slider = None;
            crate::live_controls::set_menu_open(self.open);
            if self.open {
                self.anim.snap_for_tab(self.tab, self.focus_row, hud);
                self.anim.open_t = 0.0;
                self.anim.last_step = Instant::now();
            }
            dirty = true;
        }
        self.was_tilde = tilde;

        if !self.open {
            self.was_esc = false;
            self.was_lbutton = false;
            self.active_slider = None;
            return dirty;
        }

        let esc = key_down(i32::from(VK_ESCAPE));
        if esc && !self.was_esc {
            self.open = false;
            self.active_slider = None;
            crate::live_controls::set_menu_open(false);
            self.was_esc = esc;
            return true;
        }
        self.was_esc = esc;

        let tab_k = key_down(i32::from(VK_TAB));
        if tab_k && !self.was_tab {
            self.tab = match self.tab {
                MenuTab::Overlay => MenuTab::Lighting,
                MenuTab::Lighting => MenuTab::Pacing,
                MenuTab::Pacing => MenuTab::Lab,
                MenuTab::Lab => MenuTab::Overlay,
            };
            self.focus_row = 0;
            self.anim.snap_controls_only(self.tab, hud);
            dirty = true;
        }
        self.was_tab = tab_k;

        let up_k = key_down(i32::from(VK_UP));
        if up_k && !self.was_up {
            let n = self.rows_in_tab();
            self.focus_row = if self.focus_row == 0 { n - 1 } else { self.focus_row - 1 };
            dirty = true;
        }
        self.was_up = up_k;

        let down_k = key_down(i32::from(VK_DOWN));
        if down_k && !self.was_down {
            self.focus_row = (self.focus_row + 1) % self.rows_in_tab();
            dirty = true;
        }
        self.was_down = down_k;

        let left_k = key_down(i32::from(VK_LEFT));
        let right_k = key_down(i32::from(VK_RIGHT));
        let enter_k = key_down(i32::from(VK_RETURN));
        let repeat_ok = self.last_repeat.elapsed().as_millis() >= 90;
        let step_dir: i32 = if (left_k && !self.was_left) || (left_k && repeat_ok) {
            self.last_repeat = Instant::now();
            -1
        } else if (right_k && !self.was_right) || (right_k && repeat_ok) {
            self.last_repeat = Instant::now();
            1
        } else if enter_k && !self.was_enter {
            1
        } else {
            0
        };
        self.was_left = left_k;
        self.was_right = right_k;
        self.was_enter = enter_k;

        if step_dir != 0 {
            self.apply_key_step(step_dir, hud);
            dirty = true;
        }

        let lbtn = key_down(i32::from(VK_LBUTTON));
        let clicked = lbtn && !self.was_lbutton;
        if let Some((lx, ly)) = menu_cursor_logical(hwnd, win_size, scale, self.open_offset_y()) {
            if self.hover_pt != Some((lx, ly)) {
                self.hover_pt = Some((lx, ly));
                dirty = true;
            }
            if !lbtn {
                if self.active_slider.is_some() {
                    self.active_slider = None;
                    dirty = true;
                }
            } else if clicked {
                if self.handle_click(lx, ly, hud) {
                    dirty = true;
                }
            } else if let Some(slider) = self.active_slider
                && apply_slider_drag(slider, lx)
            {
                dirty = true;
            }
        } else if !lbtn && self.active_slider.is_some() {
            self.active_slider = None;
            dirty = true;
        }
        self.was_lbutton = lbtn;

        if self.open
            && self.anim.step(
                Instant::now(),
                self.tab,
                self.focus_row,
                hud,
                self.hover_pt,
                self.active_slider,
            )
        {
            dirty = true;
        }

        dirty
    }

    fn apply_key_step(&mut self, dir: i32, hud: &mut HudSettings) {
        match (self.tab, self.focus_row) {
            (MenuTab::Overlay, 0) => {
                let order = [HudMode::Off, HudMode::Basic, HudMode::Advanced];
                let idx = order.iter().position(|&m| m == hud.mode).unwrap_or(1) as i32;
                hud.mode = order[((idx + dir).rem_euclid(3)) as usize];
            }
            (MenuTab::Overlay, 1) => {
                let order = [HudCorner::TopLeft, HudCorner::TopRight, HudCorner::BottomLeft, HudCorner::BottomRight];
                let idx = order.iter().position(|&c| c == hud.corner).unwrap_or(0) as i32;
                hud.corner = order[((idx + dir).rem_euclid(4)) as usize];
            }
            (MenuTab::Overlay, 2) => {
                let order = [GraphCeiling::Ms50, GraphCeiling::Ms100, GraphCeiling::Ms200];
                let idx = order.iter().position(|&c| c == hud.ceiling).unwrap_or(1) as i32;
                hud.ceiling = order[((idx + dir).rem_euclid(3)) as usize];
            }
            (MenuTab::Overlay, 3) => hud.target_fps = if hud.target_fps == 30 { 60 } else { 30 },
            (MenuTab::Overlay, 4) => {
                let order = [HudScale::Auto, HudScale::X1, HudScale::X2];
                let idx = order.iter().position(|&s| s == hud.scale).unwrap_or(0) as i32;
                hud.scale = order[((idx + dir).rem_euclid(3)) as usize];
            }
            (MenuTab::Overlay, 5) => {
                let cur = super::super::telemetry::stream_diag_enabled();
                super::super::telemetry::set_stream_diag_enabled(!cur);
            }
            (MenuTab::Overlay, 6) => {
                *hud = HudSettings::default();
                super::super::telemetry::set_stream_diag_enabled(false);
            }

            (MenuTab::Lighting, 0) => {
                let cur = crate::ambient::live_state().enabled;
                crate::ambient::set_live_enabled(!cur);
            }
            (MenuTab::Lighting, 1) => {
                let cur = crate::ambient::live_state().level;
                crate::ambient::set_live_level((cur + dir as f32 * 0.05).clamp(0.0, 2.0));
            }
            (MenuTab::Lighting, 2) => {
                let cur = crate::ambient::live_state().floor;
                crate::ambient::set_live_floor((cur + dir as f32 * 0.02).clamp(0.0, 0.5));
            }
            (MenuTab::Lighting, 3) => {
                let cur = crate::ambient::live_state().air;
                crate::ambient::set_live_air((cur + dir as f32 * 0.05).clamp(0.0, 1.5));
            }
            (MenuTab::Lighting, 4) => {
                let cur = crate::ambient::live_state().reflect;
                crate::ambient::set_live_reflect((cur + dir as f32 * 0.1).clamp(0.0, 3.0));
            }
            (MenuTab::Lighting, 5) => {
                let cur = crate::ambient::live_state().shade;
                crate::ambient::set_live_shade((cur + dir as f32 * 0.05).clamp(0.0, 2.5));
            }
            (MenuTab::Lighting, 6) => crate::ambient::reset_live(),

            (MenuTab::Pacing, 0) => {
                let idx = pacing_preset_idx() as i32;
                apply_pacing_preset(((idx + dir).rem_euclid(3)) as usize);
            }
            (MenuTab::Pacing, 1) => {
                let cur = crate::live_controls::tex_stage_ms() as i32;
                crate::live_controls::set_tex_stage_ms((cur + dir * 2).clamp(4, 250) as u64);
            }
            (MenuTab::Pacing, 2) => {
                let cur = crate::live_controls::tex_stage_mb() as i32;
                crate::live_controls::set_tex_stage_mb((cur + dir * 8).clamp(0, 256) as u64);
            }
            (MenuTab::Pacing, 3) => {
                crate::live_controls::set_tex_catchup(!crate::live_controls::tex_catchup());
            }
            (MenuTab::Pacing, 4) => {
                let cur = crate::live_controls::pressure_free_mb() as i32;
                crate::live_controls::set_pressure_free_mb((cur + dir * 256).clamp(1536, 4096) as u64);
            }
            (MenuTab::Pacing, 5) => crate::live_controls::reset_pacing_defaults(),

            (MenuTab::Lab, 0) => crate::live_controls::set_tearing_enabled(!crate::live_controls::tearing_enabled()),
            (MenuTab::Lab, 1) => crate::live_controls::set_kbm_enabled(!crate::live_controls::kbm_enabled()),
            (MenuTab::Lab, 2) => {
                let cur = crate::live_controls::mouse_sens();
                crate::live_controls::set_mouse_sens((cur + dir as f32 * 0.1).clamp(0.2, 3.0));
            }
            (MenuTab::Lab, 3) => crate::live_controls::set_mouse_invert_y(!crate::live_controls::mouse_invert_y()),
            (MenuTab::Lab, 4) => crate::draw::set_live_indirect_clamp(!crate::draw::live_indirect_clamp()),
            (MenuTab::Lab, 5) => {
                let idx = speed_preset_idx() as i32;
                let next = ((idx + dir).rem_euclid(SPEED_PRESETS.len() as i32)) as usize;
                crate::live_controls::set_time_scale(SPEED_PRESETS[next]);
            }
            (MenuTab::Lab, 6) => {
                *hud = HudSettings::default();
                super::super::telemetry::set_stream_diag_enabled(false);
                crate::ambient::reset_live();
                crate::live_controls::reset_defaults();
            }
            _ => {}
        }
    }

    fn handle_click(&mut self, lx: i32, ly: i32, hud: &mut HudSettings) -> bool {
        if close_btn_rect().contains(lx, ly) {
            self.open = false;
            self.active_slider = None;
            crate::live_controls::set_menu_open(false);
            return true;
        }
        for (i, tab) in [MenuTab::Overlay, MenuTab::Lighting, MenuTab::Pacing, MenuTab::Lab].iter().enumerate() {
            let r = tab_rect(i);
            if r.contains(lx, ly) {
                if self.tab != *tab {
                    self.tab = *tab;
                    self.focus_row = 0;
                    self.active_slider = None;
                    self.anim.snap_controls_only(self.tab, hud);
                }
                return true;
            }
        }

        match self.tab {
            MenuTab::Overlay => {
                if let Some(idx) = hit_seg(lx, ly, row_y(0), 3) {
                    hud.mode = [HudMode::Off, HudMode::Basic, HudMode::Advanced][idx];
                    self.focus_row = 0;
                    return true;
                }
                if let Some(idx) = hit_seg(lx, ly, row_y(1), 4) {
                    hud.corner = [HudCorner::TopLeft, HudCorner::TopRight, HudCorner::BottomLeft, HudCorner::BottomRight][idx];
                    self.focus_row = 1;
                    return true;
                }
                if let Some(idx) = hit_seg(lx, ly, row_y(2), 3) {
                    hud.ceiling = [GraphCeiling::Ms50, GraphCeiling::Ms100, GraphCeiling::Ms200][idx];
                    self.focus_row = 2;
                    return true;
                }
                if let Some(idx) = hit_seg(lx, ly, row_y(3), 2) {
                    hud.target_fps = [30, 60][idx];
                    self.focus_row = 3;
                    return true;
                }
                if let Some(idx) = hit_seg(lx, ly, row_y(4), 3) {
                    hud.scale = [HudScale::Auto, HudScale::X1, HudScale::X2][idx];
                    self.focus_row = 4;
                    return true;
                }
                if toggle_rect(row_y(5)).contains(lx, ly) {
                    let cur = super::super::telemetry::stream_diag_enabled();
                    super::super::telemetry::set_stream_diag_enabled(!cur);
                    self.focus_row = 5;
                    return true;
                }
                if reset_btn_rect(row_y(6)).contains(lx, ly) {
                    *hud = HudSettings::default();
                    super::super::telemetry::set_stream_diag_enabled(false);
                    self.focus_row = 6;
                    return true;
                }
            }
            MenuTab::Lighting => {
                if toggle_rect(row_y(0)).contains(lx, ly) {
                    crate::ambient::set_live_enabled(!crate::ambient::live_state().enabled);
                    self.focus_row = 0;
                    return true;
                }
                let sliders = [
                    (1, ActiveSlider::AmbientLevel, 0.0f32, 2.0f32, 0.05f32, crate::ambient::live_state().level),
                    (2, ActiveSlider::AmbientFloor, 0.0, 0.5, 0.02, crate::ambient::live_state().floor),
                    (3, ActiveSlider::AmbientAir, 0.0, 1.5, 0.05, crate::ambient::live_state().air),
                    (4, ActiveSlider::AmbientReflect, 0.0, 3.0, 0.1, crate::ambient::live_state().reflect),
                    (5, ActiveSlider::AmbientShade, 0.0, 2.5, 0.05, crate::ambient::live_state().shade),
                ];
                for &(row, id, min, max, step, cur) in &sliders {
                    let y = row_y(row);
                    if slider_minus_rect(y).contains(lx, ly) {
                        set_slider_val(id, (cur - step).clamp(min, max));
                        self.focus_row = row;
                        return true;
                    }
                    if slider_plus_rect(y).contains(lx, ly) {
                        set_slider_val(id, (cur + step).clamp(min, max));
                        self.focus_row = row;
                        return true;
                    }
                    if slider_track_hit_rect(y).contains(lx, ly) {
                        self.active_slider = Some(id);
                        self.focus_row = row;
                        apply_slider_drag(id, lx);
                        return true;
                    }
                }
                if reset_btn_rect(row_y(6)).contains(lx, ly) {
                    crate::ambient::reset_live();
                    self.focus_row = 6;
                    return true;
                }
            }
            MenuTab::Pacing => {
                if let Some(idx) = hit_seg(lx, ly, row_y(0), 3) {
                    apply_pacing_preset(idx);
                    self.focus_row = 0;
                    return true;
                }
                let sliders = [
                    (1, ActiveSlider::TexStageMs, 4.0f32, 250.0f32, 2.0f32, crate::live_controls::tex_stage_ms() as f32),
                    (2, ActiveSlider::TexStageMb, 0.0, 256.0, 8.0, crate::live_controls::tex_stage_mb() as f32),
                    (
                        4,
                        ActiveSlider::RamFloorGb,
                        1.5,
                        4.0,
                        0.25,
                        crate::live_controls::pressure_free_mb() as f32 / 1024.0,
                    ),
                ];
                for &(row, id, min, max, step, cur) in &sliders {
                    let y = row_y(row);
                    if slider_minus_rect(y).contains(lx, ly) {
                        set_slider_val(id, (cur - step).clamp(min, max));
                        self.focus_row = row;
                        return true;
                    }
                    if slider_plus_rect(y).contains(lx, ly) {
                        set_slider_val(id, (cur + step).clamp(min, max));
                        self.focus_row = row;
                        return true;
                    }
                    if slider_track_hit_rect(y).contains(lx, ly) {
                        self.active_slider = Some(id);
                        self.focus_row = row;
                        apply_slider_drag(id, lx);
                        return true;
                    }
                }
                if toggle_rect(row_y(3)).contains(lx, ly) {
                    crate::live_controls::set_tex_catchup(!crate::live_controls::tex_catchup());
                    self.focus_row = 3;
                    return true;
                }
                if reset_btn_rect(row_y(5)).contains(lx, ly) {
                    crate::live_controls::reset_pacing_defaults();
                    self.focus_row = 5;
                    return true;
                }
            }
            MenuTab::Lab => {
                if toggle_rect(row_y(0)).contains(lx, ly) {
                    crate::live_controls::set_tearing_enabled(!crate::live_controls::tearing_enabled());
                    self.focus_row = 0;
                    return true;
                }
                if toggle_rect(row_y(1)).contains(lx, ly) {
                    crate::live_controls::set_kbm_enabled(!crate::live_controls::kbm_enabled());
                    self.focus_row = 1;
                    return true;
                }
                let y = row_y(2);
                let sens = crate::live_controls::mouse_sens();
                if slider_minus_rect(y).contains(lx, ly) {
                    crate::live_controls::set_mouse_sens((sens - 0.1).clamp(0.2, 3.0));
                    self.focus_row = 2;
                    return true;
                }
                if slider_plus_rect(y).contains(lx, ly) {
                    crate::live_controls::set_mouse_sens((sens + 0.1).clamp(0.2, 3.0));
                    self.focus_row = 2;
                    return true;
                }
                if slider_track_hit_rect(y).contains(lx, ly) {
                    self.active_slider = Some(ActiveSlider::MouseSens);
                    self.focus_row = 2;
                    apply_slider_drag(ActiveSlider::MouseSens, lx);
                    return true;
                }
                if toggle_rect(row_y(3)).contains(lx, ly) {
                    crate::live_controls::set_mouse_invert_y(!crate::live_controls::mouse_invert_y());
                    self.focus_row = 3;
                    return true;
                }
                if wide_toggle_rect(row_y(4)).contains(lx, ly) {
                    crate::draw::set_live_indirect_clamp(!crate::draw::live_indirect_clamp());
                    self.focus_row = 4;
                    return true;
                }
                if let Some(idx) = hit_seg(lx, ly, row_y(5), SPEED_PRESETS.len()) {
                    crate::live_controls::set_time_scale(SPEED_PRESETS[idx]);
                    self.focus_row = 5;
                    return true;
                }
                if reset_btn_rect(row_y(6)).contains(lx, ly) {
                    *hud = HudSettings::default();
                    super::super::telemetry::set_stream_diag_enabled(false);
                    crate::ambient::reset_live();
                    crate::live_controls::reset_defaults();
                    self.focus_row = 6;
                    return true;
                }
            }
        }
        false
    }
}

const SPEED_PRESETS: [f32; 5] = [1.0, 1.5, 2.0, 3.0, 4.0];

fn speed_preset_idx() -> usize {
    let cur = crate::live_controls::time_scale();
    SPEED_PRESETS
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - cur).abs().total_cmp(&(*b - cur).abs()))
        .map_or(0, |(i, _)| i)
}

fn pacing_preset_idx() -> usize {
    let ms = crate::live_controls::tex_stage_ms();
    let catchup = crate::live_controls::tex_catchup();
    if !catchup && ms <= 16 {
        0
    } else if !catchup && ms <= 48 {
        1
    } else {
        2
    }
}

fn apply_pacing_preset(idx: usize) {
    match idx {
        0 => {
            crate::live_controls::set_tex_stage_ms(12);
            crate::live_controls::set_tex_stage_mb(48);
            crate::live_controls::set_tex_catchup(false);
            crate::live_controls::set_pressure_free_mb(2560);
        }
        1 => {
            crate::live_controls::set_tex_stage_ms(35);
            crate::live_controls::set_tex_stage_mb(96);
            crate::live_controls::set_tex_catchup(false);
            crate::live_controls::set_pressure_free_mb(2560);
        }
        _ => {
            crate::live_controls::set_tex_stage_ms(250);
            crate::live_controls::set_tex_stage_mb(0);
            crate::live_controls::set_tex_catchup(true);
            crate::live_controls::set_pressure_free_mb(1536);
        }
    }
}

fn slider_spec(id: ActiveSlider) -> (f32, f32) {
    match id {
        ActiveSlider::AmbientLevel => (0.0, 2.0),
        ActiveSlider::AmbientFloor => (0.0, 0.5),
        ActiveSlider::AmbientAir => (0.0, 1.5),
        ActiveSlider::AmbientReflect => (0.0, 3.0),
        ActiveSlider::AmbientShade => (0.0, 2.5),
        ActiveSlider::TexStageMs => (4.0, 250.0),
        ActiveSlider::TexStageMb => (0.0, 256.0),
        ActiveSlider::RamFloorGb => (1.5, 4.0),
        ActiveSlider::MouseSens => (0.2, 3.0),
    }
}

fn set_slider_val(id: ActiveSlider, val: f32) {
    match id {
        ActiveSlider::AmbientLevel => crate::ambient::set_live_level(val),
        ActiveSlider::AmbientFloor => crate::ambient::set_live_floor(val),
        ActiveSlider::AmbientAir => crate::ambient::set_live_air(val),
        ActiveSlider::AmbientReflect => crate::ambient::set_live_reflect(val),
        ActiveSlider::AmbientShade => crate::ambient::set_live_shade(val),
        ActiveSlider::TexStageMs => crate::live_controls::set_tex_stage_ms(val.round().clamp(4.0, 250.0) as u64),
        ActiveSlider::TexStageMb => {
            let mb = val.round().clamp(0.0, 256.0) as u64;
            crate::live_controls::set_tex_stage_mb(if mb < 4 { 0 } else { mb.clamp(8, 256) });
        }
        ActiveSlider::RamFloorGb => {
            let mib = (val * 1024.0).round().clamp(1536.0, 4096.0) as u64;
            crate::live_controls::set_pressure_free_mb(mib);
        }
        ActiveSlider::MouseSens => crate::live_controls::set_mouse_sens(val),
    }
}

fn apply_slider_drag(id: ActiveSlider, lx: i32) -> bool {
    let (min, max) = slider_spec(id);
    let track = slider_track_rect(0);
    let t = ((lx - track.x as i32) as f32 / track.w as f32).clamp(0.0, 1.0);
    let raw = min + (max - min) * t;
    let stepped = match id {
        ActiveSlider::TexStageMs => (raw / 2.0).round() * 2.0,
        ActiveSlider::TexStageMb => (raw / 8.0).round() * 8.0,
        ActiveSlider::RamFloorGb => (raw * 4.0).round() / 4.0,
        _ => (raw * 100.0).round() / 100.0,
    };
    set_slider_val(id, stepped.clamp(min, max));
    true
}

// ---------------------------------------------------------------------------
// Layout Geometry (568 × 544) — Clean Flat Architectural Rows (No Nested Boxes)
// ---------------------------------------------------------------------------

const TAB_BAR_X: u32 = 16;
const TAB_BAR_Y: u32 = 64;
const TAB_BAR_W: u32 = MENU_W - 32; // 536
const TAB_BAR_H: u32 = 34;
const TAB_SLOT_W: u32 = (TAB_BAR_W - 6) / 4; // 132

const fn close_btn_rect() -> Rect {
    Rect::new(MENU_W - 44, 15, 28, 28)
}

const fn tab_rect(i: usize) -> Rect {
    Rect::new(TAB_BAR_X + 3 + i as u32 * TAB_SLOT_W, TAB_BAR_Y + 3, TAB_SLOT_W, TAB_BAR_H - 6)
}

const fn row_y(row: usize) -> u32 {
    110 + row as u32 * 54
}

const fn seg_group_rect(y: u32) -> Rect {
    Rect::new(272, y + 10, 276, 30)
}

fn hit_seg(lx: i32, ly: i32, y: u32, count: usize) -> Option<usize> {
    let g = seg_group_rect(y);
    if !g.contains(lx, ly) || count == 0 {
        return None;
    }
    let idx = ((lx - g.x as i32) as usize * count) / g.w as usize;
    Some(idx.min(count - 1))
}

const fn toggle_rect(y: u32) -> Rect {
    Rect::new(476, y + 11, 72, 28)
}

const fn wide_toggle_rect(y: u32) -> Rect {
    Rect::new(422, y + 11, 126, 28)
}

const fn slider_minus_rect(y: u32) -> Rect {
    Rect::new(272, y + 13, 24, 24)
}

const fn slider_track_rect(y: u32) -> Rect {
    Rect::new(304, y + 22, 152, 6)
}

const fn slider_track_hit_rect(y: u32) -> Rect {
    Rect::new(300, y + 9, 160, 32)
}

const fn slider_plus_rect(y: u32) -> Rect {
    Rect::new(464, y + 13, 24, 24)
}

const fn reset_btn_rect(y: u32) -> Rect {
    Rect::new(364, y + 10, 184, 30)
}

pub(super) fn menu_origin(win_size: (u32, u32), scale: u32, offset_y_logical: i32) -> (u32, u32) {
    let mw = MENU_W * scale;
    let mh = MENU_H * scale;
    let base_y = win_size.1.saturating_sub(mh) / 2;
    let y = (base_y as i32 + offset_y_logical * scale as i32).max(0) as u32;
    (win_size.0.saturating_sub(mw) / 2, y)
}

fn menu_cursor_logical(hwnd: isize, win_size: (u32, u32), scale: u32, offset_y: i32) -> Option<(i32, i32)> {
    let (cw, ch) = client_rect_px(hwnd)?;
    if cw == 0 || ch == 0 || win_size.0 == 0 || win_size.1 == 0 {
        return None;
    }
    let mut pt = WIN_POINT::default();
    // SAFETY: valid initialized POINT.
    if unsafe { windows::Win32::UI::WindowsAndMessaging::GetCursorPos(&mut pt) }.is_err() {
        return None;
    }
    // SAFETY: maps screen cursor coordinates into window client coordinates.
    if !unsafe { ScreenToClient(HWND(hwnd as *mut _), &mut pt) }.as_bool() {
        return None;
    }
    let bx = (pt.x as f32 * win_size.0 as f32 / cw as f32).round() as i32;
    let by = (pt.y as f32 * win_size.1 as f32 / ch as f32).round() as i32;
    let (ox, oy) = menu_origin(win_size, scale, offset_y);
    let lx = (bx - ox as i32) / scale as i32;
    let ly = (by - oy as i32) / scale as i32;
    Some((lx, ly))
}

fn key_down(vk: i32) -> bool {
    // SAFETY: plain async key query.
    unsafe { GetAsyncKeyState(vk) < 0 }
}

fn is_foreground() -> bool {
    let mut process = 0;
    // SAFETY: plain queries; room for process id.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

pub(super) fn paint_menu(menu: &MenuState, hud: &HudSettings, snap: Option<&Snapshot>) -> Canvas {
    let mut c = Canvas::new(MENU_W, MENU_H, WELL_BG);
    c.draw_graphite_shell(MENU_W, MENU_H, 12.0, SURFACE, BORDER);

    // Header (mathematically centered on shared optical axes)
    let hdr_cy = 29.0f32;
    c.draw_vesper_mark(16, 16, 26);
    let title_cy = 23.0f32;
    let end_v = c.txt_tracked_mid(52.0, title_cy, Weight::Bold, 14, 1.5, WHITE, "VESPER");
    let tag_x = end_v.ceil() as u32 + 10;
    let tag_w = c.measure_txt(Weight::Medium, 9, BUILD_TAG).ceil() as u32 + 14;
    let tag_y = (title_cy - 8.5).round() as u32;
    c.rounded_rect_fill(tag_x, tag_y, tag_w, 17, 4.0, SURFACE_RAISED, 1.0);
    c.rounded_rect_stroke(tag_x, tag_y, tag_w, 17, 4.0, BORDER, 1.0);
    c.txt_center_mid(tag_x as f32 + tag_w as f32 * 0.5, title_cy, Weight::Medium, 9, MUTED, BUILD_TAG);
    c.txt_mid(52.0, 38.5, Weight::Regular, 10, DIM, "Live Runtime & Visual Controls");

    // Live FPS telemetry badge (strictly aligned with close button on `hdr_cy`)
    let close_r = close_btn_rect();
    if let Some(s) = snap {
        let ts = crate::live_controls::time_scale();
        let badge = if (ts - 1.0).abs() > 0.01 {
            format!("{:.1} FPS · {:.1}ms · {:.1}x", s.fps, s.frame_ms, ts)
        } else {
            format!("{:.1} FPS · {:.1}ms", s.fps, s.frame_ms)
        };
        let bw = c.measure_tabular(Weight::SemiBold, 10, &badge).ceil() as u32 + 26;
        let bx = close_r.x.saturating_sub(bw + 10);
        let by = (hdr_cy - 13.0).round() as u32;
        let col = super::fps_color(s.fps);
        c.rounded_rect_fill(bx, by, bw, 26, 6.0, WELL_BG, 1.0);
        c.rounded_rect_stroke(bx, by, bw, 26, 6.0, DIVIDER, 1.0);
        c.draw_status_dot(bx as f32 + 11.0, hdr_cy, col, menu.anim.pulse_phase);
        c.txt_tabular_mid(bx as f32 + 19.0, hdr_cy, Weight::SemiBold, 10, col, &badge);
    }

    // Close [×] button
    let close_hot = menu.hover_pt.is_some_and(|(hx, hy)| close_r.contains(hx, hy));
    c.rounded_rect_fill(
        close_r.x,
        close_r.y,
        close_r.w,
        close_r.h,
        6.0,
        if close_hot { CRIMSON_FILL } else { SURFACE_RAISED },
        1.0,
    );
    c.rounded_rect_stroke(
        close_r.x,
        close_r.y,
        close_r.w,
        close_r.h,
        6.0,
        if close_hot { CRIMSON } else { BORDER },
        1.0,
    );
    let cx = close_r.x as f32 + close_r.w as f32 * 0.5;
    let cy = close_r.y as f32 + close_r.h as f32 * 0.5;
    let x_col = if close_hot { CRIMSON_SOFT } else { MUTED };
    c.line_aa(cx - 4.0, cy - 4.0, cx + 4.0, cy + 4.0, 1.5, x_col, 1.0);
    c.line_aa(cx + 4.0, cy - 4.0, cx - 4.0, cy + 4.0, 1.5, x_col, 1.0);

    // Unified recessed Pill-Nav Tab Bar matching VesperLauncher.exe TitleBar
    c.rounded_rect_fill(TAB_BAR_X, TAB_BAR_Y, TAB_BAR_W, TAB_BAR_H, 8.0, WELL_BG, 1.0);
    c.rounded_rect_stroke(TAB_BAR_X, TAB_BAR_Y, TAB_BAR_W, TAB_BAR_H, 8.0, DIVIDER, 1.0);

    let tabs = [
        (MenuTab::Overlay, "Overlay"),
        (MenuTab::Lighting, "Lighting"),
        (MenuTab::Pacing, "Pacing"),
        (MenuTab::Lab, "Controls"),
    ];
    for (i, &(tab, _)) in tabs.iter().enumerate() {
        let r = tab_rect(i);
        let is_hover = menu.hover_pt.is_some_and(|(hx, hy)| r.contains(hx, hy));
        if is_hover && menu.tab != tab {
            c.rounded_rect_fill(r.x, r.y, r.w, r.h, 6.0, SURFACE_RAISED, 0.9);
        }
    }
    let active_x = (TAB_BAR_X + 3) as f32 + menu.anim.tab_pos * TAB_SLOT_W as f32;
    let active_y = (TAB_BAR_Y + 3) as f32;
    let active_w = TAB_SLOT_W as f32;
    let active_h = (TAB_BAR_H - 6) as f32;
    c.rounded_rect_fill_f(active_x, active_y, active_w, active_h, 6.0, CRIMSON_FILL, 1.0);
    c.rounded_rect_stroke_f(active_x, active_y, active_w, active_h, 6.0, CRIMSON_BORDER, 0.95);

    let tab_cy = TAB_BAR_Y as f32 + TAB_BAR_H as f32 * 0.5;
    for (i, &(tab, lbl)) in tabs.iter().enumerate() {
        let r = tab_rect(i);
        let active = menu.tab == tab;
        let hovered = menu.hover_pt.is_some_and(|(hx, hy)| r.contains(hx, hy));
        let col = if active {
            CRIMSON_SOFT
        } else if hovered {
            lerp_rgb(MUTED, WHITE, 0.55)
        } else {
            MUTED
        };
        c.txt_center_mid(
            r.x as f32 + r.w as f32 * 0.5,
            tab_cy,
            if active { Weight::SemiBold } else { Weight::Medium },
            11,
            col,
            lbl,
        );
    }

    // Flat architectural setting list (clean hairline dividers, no nested boxes)
    let row_count = menu.rows_in_tab();
    for row in 1..row_count {
        let sep_y = row_y(row) - 2;
        c.rect(20, sep_y, MENU_W - 40, 1, DIVIDER);
    }

    // Smoothly gliding subtle focus surface with hairline border
    let fy = 110.0 + menu.anim.focus_pos * 54.0;
    c.rounded_rect_fill_f(16.0, fy, (MENU_W - 32) as f32, 50.0, 8.0, SURFACE_RAISED, 1.0);
    c.rounded_rect_stroke_f(16.0, fy, (MENU_W - 32) as f32, 50.0, 8.0, CRIMSON_BORDER, 0.55);

    match menu.tab {
        MenuTab::Overlay => {
            draw_row_text(&mut c, 0, menu.focus_row == 0, "HUD Mode", "F3 cycles telemetry modes anytime");
            let mode_idx = match hud.mode {
                HudMode::Off => 0,
                HudMode::Basic => 1,
                HudMode::Advanced => 2,
            };
            draw_segmented(&mut c, row_y(0), &["Off", "Basic", "Advanced"], mode_idx, menu.anim.seg_pos[0], menu.hover_pt);

            draw_row_text(&mut c, 1, menu.focus_row == 1, "HUD Corner", "Anchor corner with 16px margin");
            let corner_idx = match hud.corner {
                HudCorner::TopLeft => 0,
                HudCorner::TopRight => 1,
                HudCorner::BottomLeft => 2,
                HudCorner::BottomRight => 3,
            };
            draw_segmented(&mut c, row_y(1), &["Top-L", "Top-R", "Bot-L", "Bot-R"], corner_idx, menu.anim.seg_pos[1], menu.hover_pt);

            draw_row_text(&mut c, 2, menu.focus_row == 2, "Graph Ceiling", "Vertical frame-time chart ceiling");
            let ceil_idx = match hud.ceiling {
                GraphCeiling::Ms50 => 0,
                GraphCeiling::Ms100 => 1,
                GraphCeiling::Ms200 => 2,
            };
            draw_segmented(&mut c, row_y(2), &["50ms", "100ms", "200ms"], ceil_idx, menu.anim.seg_pos[2], menu.hover_pt);

            draw_row_text(&mut c, 3, menu.focus_row == 3, "Target Reference", "Dashed target frame pace guide");
            let tgt_idx = if hud.target_fps >= 60 { 1 } else { 0 };
            draw_segmented(&mut c, row_y(3), &["30 FPS", "60 FPS"], tgt_idx, menu.anim.seg_pos[3], menu.hover_pt);

            draw_row_text(&mut c, 4, menu.focus_row == 4, "UI Scale", "2x auto-activates at 4K displays");
            let scale_idx = match hud.scale {
                HudScale::Auto => 0,
                HudScale::X1 => 1,
                HudScale::X2 => 2,
            };
            draw_segmented(&mut c, row_y(4), &["Auto", "1x", "2x"], scale_idx, menu.anim.seg_pos[4], menu.hover_pt);

            draw_row_text(
                &mut c,
                5,
                menu.focus_row == 5,
                "Streaming Feed",
                "Live DirectStorage archives & texture queue",
            );
            draw_toggle(&mut c, row_y(5), menu.anim.toggle_t[5], menu.hover_pt);

            draw_row_text(&mut c, 6, menu.focus_row == 6, "Defaults", "Restore clean HUD configuration");
            draw_action_button(&mut c, row_y(6), "Reset Overlay Defaults", menu.hover_pt);
        }
        MenuTab::Lighting => {
            let st = crate::ambient::live_state();
            draw_row_text(&mut c, 0, menu.focus_row == 0, "Ambient Stand-In", "Live D3D12 indirect estimate");
            draw_toggle(&mut c, row_y(0), menu.anim.toggle_t[0], menu.hover_pt);

            draw_row_text(&mut c, 1, menu.focus_row == 1, "Ambient Strength", "Scene diffuse lift (default 0.80)");
            draw_slider(&mut c, row_y(1), st.level, 0.0, 2.0, menu.hover_pt, menu.anim.slider_hot[1]);

            draw_row_text(&mut c, 2, menu.focus_row == 2, "Interior Floor", "Minimum dark-room ambient lift");
            draw_slider(&mut c, row_y(2), st.floor, 0.0, 0.5, menu.hover_pt, menu.anim.slider_hot[2]);

            draw_row_text(&mut c, 3, menu.focus_row == 3, "Air Scatter", "Atmospheric volume veil multiple");
            draw_slider(&mut c, row_y(3), st.air, 0.0, 1.5, menu.hover_pt, menu.anim.slider_hot[3]);

            draw_row_text(&mut c, 4, menu.focus_row == 4, "Reflection Clamp", "Caps specular bounce energy");
            draw_slider(&mut c, row_y(4), st.reflect, 0.0, 3.0, menu.hover_pt, menu.anim.slider_hot[4]);

            draw_row_text(&mut c, 5, menu.focus_row == 5, "Crease Shade", "Ambient occlusion contact shadow");
            draw_slider(&mut c, row_y(5), st.shade, 0.0, 2.5, menu.hover_pt, menu.anim.slider_hot[5]);

            draw_row_text(&mut c, 6, menu.focus_row == 6, "Lighting Defaults", "Restore calibrated startup values");
            draw_action_button(&mut c, row_y(6), "Reset Lighting Defaults", menu.hover_pt);
        }
        MenuTab::Pacing => {
            draw_row_text(&mut c, 0, menu.focus_row == 0, "Pacing Preset", "Instant anti-stutter streaming profile");
            draw_segmented(&mut c, row_y(0), &["Ultra 12ms", "Smooth 35ms", "Stock"], pacing_preset_idx(), menu.anim.seg_pos[0], menu.hover_pt);

            let stage_ms = crate::live_controls::tex_stage_ms();
            let ms_lbl = format!("{stage_ms}ms");
            draw_row_text(&mut c, 1, menu.focus_row == 1, "Tex Stage Cap", "Max CPU ms/frame for textures");
            draw_slider_fmt(
                &mut c,
                row_y(1),
                (stage_ms as f32).clamp(4.0, 250.0),
                4.0,
                250.0,
                &ms_lbl,
                menu.hover_pt,
                menu.anim.slider_hot[1],
            );

            let stage_mb = crate::live_controls::tex_stage_mb();
            let mb_lbl = if stage_mb == 0 { String::from("Auto") } else { format!("{stage_mb}MB") };
            draw_row_text(&mut c, 2, menu.focus_row == 2, "Tex Budget/Frame", "MB/frame ceiling (0 = Auto)");
            draw_slider_fmt(
                &mut c,
                row_y(2),
                (stage_mb as f32).clamp(0.0, 256.0),
                0.0,
                256.0,
                &mb_lbl,
                menu.hover_pt,
                menu.anim.slider_hot[2],
            );

            draw_row_text(&mut c, 3, menu.focus_row == 3, "Backlog 3x Catchup", "Off prevents 750ms upload stalls");
            draw_toggle(&mut c, row_y(3), menu.anim.toggle_t[3], menu.hover_pt);

            let floor_gb = crate::live_controls::pressure_free_mb() as f32 / 1024.0;
            let gb_lbl = format!("{floor_gb:.2}GB");
            draw_row_text(&mut c, 4, menu.focus_row == 4, "RAM Trim Floor", "Free RAM threshold before swap");
            draw_slider_fmt(
                &mut c,
                row_y(4),
                floor_gb.clamp(1.5, 4.0),
                1.5,
                4.0,
                &gb_lbl,
                menu.hover_pt,
                menu.anim.slider_hot[4],
            );

            draw_row_text(&mut c, 5, menu.focus_row == 5, "Pacing Defaults", "Restore startup pacing switches");
            draw_action_button(&mut c, row_y(5), "Reset Pacing Defaults", menu.hover_pt);
        }
        MenuTab::Lab => {
            draw_row_text(&mut c, 0, menu.focus_row == 0, "Allow Tearing", "Borderless low-latency present");
            draw_toggle(&mut c, row_y(0), menu.anim.toggle_t[0], menu.hover_pt);

            draw_row_text(&mut c, 1, menu.focus_row == 1, "PC KBM Input", "Mouse look + LMB/RMB triggers");
            draw_toggle(&mut c, row_y(1), menu.anim.toggle_t[1], menu.hover_pt);

            let sens = crate::live_controls::mouse_sens();
            draw_row_text(&mut c, 2, menu.focus_row == 2, "Mouse Sensitivity", "Right-stick look multiplier");
            draw_slider(&mut c, row_y(2), sens, 0.2, 3.0, menu.hover_pt, menu.anim.slider_hot[2]);

            draw_row_text(&mut c, 3, menu.focus_row == 3, "Invert Mouse Y", "Flip vertical camera pitch");
            draw_toggle(&mut c, row_y(3), menu.anim.toggle_t[3], menu.hover_pt);

            let clamp = crate::draw::live_indirect_clamp();
            draw_row_text(&mut c, 4, menu.focus_row == 4, "Indirect Arg Clamp", "Unsafe off can corrupt skin");
            draw_safety_toggle(&mut c, row_y(4), clamp, menu.anim.toggle_t[4], menu.hover_pt);

            draw_row_text(&mut c, 5, menu.focus_row == 5, "Game Speed", "Skip intro & cutscenes faster");
            draw_segmented(&mut c, row_y(5), &["1x", "1.5x", "2x", "3x", "4x"], speed_preset_idx(), menu.anim.seg_pos[5], menu.hover_pt);

            draw_row_text(&mut c, 6, menu.focus_row == 6, "All Live Settings", "Restore all tabs to startup state");
            draw_action_button(&mut c, row_y(6), "Reset All Defaults", menu.hover_pt);
        }
    }

    // Crisp footer divider + keycap hints
    c.rect(1, 500, MENU_W - 2, 1, DIVIDER);
    draw_footer_hints(&mut c);

    if menu.anim.open_t < 0.995 {
        let dim = (1.0 - ease_out_cubic(menu.anim.open_t)) * 0.30;
        c.fill_rect_alpha(0, 0, MENU_W, MENU_H, WELL_BG, dim);
    }

    c
}

fn draw_row_text(c: &mut Canvas, row: usize, focused: bool, title: &str, subtitle: &str) {
    let y = row_y(row) as f32;
    c.txt_mid(28.0, y + 17.5, Weight::SemiBold, 12, if focused { WHITE } else { [224, 224, 230] }, title);
    c.txt_mid(28.0, y + 34.0, Weight::Regular, 10, DIM, subtitle);
}

fn draw_segmented(
    c: &mut Canvas,
    y: u32,
    labels: &[&str],
    active: usize,
    anim_pos: f32,
    hover: Option<(i32, i32)>,
) {
    let g = seg_group_rect(y);
    c.rounded_rect_fill(g.x, g.y, g.w, g.h, 6.0, WELL_BG, 1.0);
    c.rounded_rect_stroke(g.x, g.y, g.w, g.h, 6.0, DIVIDER, 1.0);
    let n = labels.len().max(1);
    let cell_w = (g.w - 4) as f32 / n as f32;

    for i in 0..n {
        let cx = (g.x + 2) as f32 + i as f32 * cell_w;
        let r = Rect::new(cx.round() as u32, g.y + 2, cell_w.round() as u32, g.h - 4);
        if i != active && hover.is_some_and(|(hx, hy)| r.contains(hx, hy)) {
            c.rounded_rect_fill(r.x, r.y, r.w, r.h, 4.5, SURFACE_HOVER, 0.9);
        }
    }

    // Gliding Studio Crimson tinted active pill matching Launcher segmented controls
    let px = (g.x + 2) as f32 + anim_pos.clamp(0.0, (n - 1) as f32) * cell_w;
    let py = (g.y + 2) as f32;
    let ph = (g.h - 4) as f32;
    c.rounded_rect_fill_f(px, py, cell_w, ph, 4.5, CRIMSON_FILL, 1.0);
    c.rounded_rect_stroke_f(px, py, cell_w, ph, 4.5, CRIMSON_BORDER, 0.95);

    let cy = g.y as f32 + g.h as f32 * 0.5;
    for (i, &lbl) in labels.iter().enumerate() {
        let cx = (g.x + 2) as f32 + (i as f32 + 0.5) * cell_w;
        let is_active = i == active;
        let col = if is_active { CRIMSON_SOFT } else { MUTED };
        c.txt_center_mid(
            cx,
            cy,
            if is_active { Weight::SemiBold } else { Weight::Medium },
            10,
            col,
            lbl,
        );
    }
}

fn draw_toggle(c: &mut Canvas, y: u32, t: f32, hover: Option<(i32, i32)>) {
    let r = toggle_rect(y);
    let t = t.clamp(0.0, 1.0);
    let hot = hover.is_some_and(|(hx, hy)| r.contains(hx, hy));
    let fill = lerp_rgb(SURFACE_RAISED, CRIMSON, t);
    let border = if hot {
        lerp_rgb(BORDER_BRIGHT, CRIMSON_SOFT, t)
    } else {
        lerp_rgb(BORDER, CRIMSON, t * 0.9)
    };
    c.rounded_rect_fill(r.x, r.y, r.w, r.h, 14.0, fill, 1.0);
    c.rounded_rect_stroke(r.x, r.y, r.w, r.h, 14.0, border, 1.0);

    let left_x = r.x as f32 + 14.0;
    let right_x = (r.x + r.w) as f32 - 14.0;
    let knob_x = left_x + (right_x - left_x) * t;
    let cy = r.y as f32 + r.h as f32 * 0.5;
    let knob_col = lerp_rgb([138, 144, 158], WHITE, t);
    c.circle_aa(knob_x, cy, 8.0, knob_col, 1.0);

    if t > 0.35 {
        c.txt_mid_alpha(r.x as f32 + 14.0, cy, Weight::SemiBold, 10, WHITE, ((t - 0.35) / 0.65).min(1.0), "ON");
    }
    if t < 0.65 {
        c.txt_mid_alpha((r.x + r.w) as f32 - 33.0, cy, Weight::SemiBold, 10, MUTED, ((0.65 - t) / 0.65).min(1.0), "OFF");
    }
}

fn draw_safety_toggle(c: &mut Canvas, y: u32, safe_on: bool, t: f32, hover: Option<(i32, i32)>) {
    let r = wide_toggle_rect(y);
    let t = t.clamp(0.0, 1.0);
    let hot = hover.is_some_and(|(hx, hy)| r.contains(hx, hy));
    let fill = lerp_rgb(CRIMSON_FILL, [16, 38, 28], t);
    let accent = lerp_rgb(RED, GREEN, t);
    let border = if hot && !safe_on { ORANGE } else { accent };
    c.rounded_rect_fill(r.x, r.y, r.w, r.h, 6.0, fill, 1.0);
    c.rounded_rect_stroke(r.x, r.y, r.w, r.h, 6.0, border, 0.85);
    let lbl = if safe_on { "SAFE · ON" } else { "UNSAFE · OFF" };
    let tw = c.measure_txt(Weight::SemiBold, 10, lbl);
    let group_w = 11.0 + tw;
    let start_x = r.x as f32 + (r.w as f32 - group_w) * 0.5;
    let cy = r.y as f32 + r.h as f32 * 0.5;
    c.circle_aa(start_x + 2.8, cy, 2.8, accent, 1.0);
    c.txt_mid(start_x + 11.0, cy, Weight::SemiBold, 10, accent, lbl);
}

fn draw_slider(c: &mut Canvas, y: u32, val: f32, min: f32, max: f32, hover: Option<(i32, i32)>, hot_t: f32) {
    let vstr = format!("{val:.2}");
    draw_slider_fmt(c, y, val, min, max, &vstr, hover, hot_t);
}

#[allow(clippy::too_many_arguments)]
fn draw_slider_fmt(
    c: &mut Canvas,
    y: u32,
    val: f32,
    min: f32,
    max: f32,
    vstr: &str,
    hover: Option<(i32, i32)>,
    hot_t: f32,
) {
    let minus = slider_minus_rect(y);
    let plus = slider_plus_rect(y);
    let track = slider_track_rect(y);

    for (r, is_plus) in [(minus, false), (plus, true)] {
        let hot = hover.is_some_and(|(hx, hy)| r.contains(hx, hy));
        c.rounded_rect_fill(r.x, r.y, r.w, r.h, 5.0, if hot { SURFACE_HOVER } else { WELL_BG }, 1.0);
        c.rounded_rect_stroke(r.x, r.y, r.w, r.h, 5.0, if hot { CRIMSON_BORDER } else { BORDER }, 1.0);
        let cx = r.x as f32 + r.w as f32 * 0.5;
        let cy = r.y as f32 + r.h as f32 * 0.5;
        let col = if hot { WHITE } else { MUTED };
        c.line_aa(cx - 4.0, cy, cx + 4.0, cy, 1.4, col, 1.0);
        if is_plus {
            c.line_aa(cx, cy - 4.0, cx, cy + 4.0, 1.4, col, 1.0);
        }
    }

    // Track + Studio Crimson active fill & thumb (matching Launcher .vesper-slider)
    c.rounded_rect_fill(track.x, track.y, track.w, track.h, 3.0, TRACK, 1.0);
    let t = ((val - min) / (max - min).max(1e-4)).clamp(0.0, 1.0);
    let fill_w = (t * track.w as f32).max(4.0);
    c.rounded_rect_fill_f(
        track.x as f32,
        track.y as f32,
        fill_w.min(track.w as f32),
        track.h as f32,
        3.0,
        CRIMSON,
        1.0,
    );

    let thumb_x = track.x as f32 + t * track.w as f32;
    let thumb_y = track.y as f32 + track.h as f32 * 0.5;
    let outer_r = 6.2 + hot_t * 1.1;
    c.circle_aa(thumb_x, thumb_y, outer_r, WHITE, 1.0);
    c.circle_aa(thumb_x, thumb_y, outer_r - 1.8, CRIMSON, 1.0);

    // Tabular value pill
    c.rounded_rect_fill(494, y + 12, 54, 26, 5.0, WELL_BG, 1.0);
    c.rounded_rect_stroke(494, y + 12, 54, 26, 5.0, DIVIDER, 1.0);
    c.txt_center_mid(521.0, y as f32 + 25.0, Weight::SemiBold, 10, WHITE, vstr);
}

fn draw_action_button(c: &mut Canvas, y: u32, label: &str, hover: Option<(i32, i32)>) {
    let r = reset_btn_rect(y);
    let hot = hover.is_some_and(|(hx, hy)| r.contains(hx, hy));
    c.rounded_rect_fill(r.x, r.y, r.w, r.h, 6.0, if hot { SURFACE_ACTIVE } else { SURFACE_RAISED }, 1.0);
    c.rounded_rect_stroke(r.x, r.y, r.w, r.h, 6.0, if hot { CRIMSON_BORDER } else { BORDER_BRIGHT }, 1.0);
    c.txt_center_mid(r.x as f32 + r.w as f32 * 0.5, r.y as f32 + r.h as f32 * 0.5, Weight::SemiBold, 10, if hot { CRIMSON_SOFT } else { WHITE }, label);
}

fn draw_footer_hints(c: &mut Canvas) {
    let items = [
        ("~", "Menu"),
        ("Tab", "Switch Tab"),
        ("F3", "Cycle HUD"),
        ("F2", "Mouse Look"),
    ];
    let mut total_w = 0.0f32;
    let mut widths = [(0.0f32, 0.0f32); 4];
    for (i, &(k, desc)) in items.iter().enumerate() {
        let kw = (c.measure_txt(Weight::SemiBold, 9, k) + 12.0).max(20.0);
        let dw = c.measure_txt(Weight::Medium, 10, desc);
        widths[i] = (kw, dw);
        total_w += kw + 6.0 + dw;
        if i + 1 < items.len() {
            total_w += 22.0;
        }
    }
    let mut x = (MENU_W as f32 - total_w) * 0.5;
    let cy = 522.0f32;
    let ky = (cy - 9.0).round() as u32;
    for (i, &(k, desc)) in items.iter().enumerate() {
        let (kw, dw) = widths[i];
        let kwi = kw.ceil() as u32;
        c.rounded_rect_fill(x.round() as u32, ky, kwi, 18, 4.0, SURFACE_RAISED, 1.0);
        c.rounded_rect_stroke(x.round() as u32, ky, kwi, 18, 4.0, BORDER, 1.0);
        c.txt_center_mid(x + kw * 0.5, cy, Weight::SemiBold, 9, WHITE, k);
        c.txt_mid(x + kw + 6.0, cy, Weight::Medium, 10, DIM, desc);
        x += kw + 6.0 + dw + 22.0;
    }
}
