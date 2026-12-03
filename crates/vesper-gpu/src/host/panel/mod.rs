//! Vesper DX12 telemetry HUD (`Basic` & `Advanced` modes; `F3` cycles) and
//! interactive runtime tuning menu (`~` toggles).

mod draw2d;
mod font;
mod menu;

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Media::Audio::{
    IAudioSessionControl2, IAudioSessionManager2, IMMDeviceEnumerator, ISimpleAudioVolume,
    MMDeviceEnumerator, eConsole, eRender,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
};
use windows::core::Interface;
use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F3};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetClientRect, GetForegroundWindow, GetWindowThreadProcessId};

use self::draw2d::{Canvas, auto_scale, bpp, encode, lerp_rgb, smooth_exp};
use self::font::Weight;
use self::menu::{MenuState, menu_origin, paint_menu};
use super::{Host, HostList, transition};

const EVERY: Duration = Duration::from_millis(125);
const ANIM_INTERVAL: Duration = Duration::from_millis(33);
const HISTORY: usize = 180;
const UPLOADS: usize = 4;

/// Build version + short git hash injected by `build.rs` (e.g. `v0.5.0 · 710a73f`).
pub(super) const BUILD_TAG: &str = env!("VESPER_BUILD_TAG");

pub(super) const BASIC_W: u32 = 412;
pub(super) const BASIC_H: u32 = 156;
pub(super) const ADV_W: u32 = 532;
pub(super) const ADV_H: u32 = 432;
pub(super) const MENU_W: u32 = 568;
pub(super) const MENU_H: u32 = 544;
const BENCH_CARD_W: u32 = 568;
const BENCH_CARD_H: u32 = 200;
const PLAY_LOAD_W: u32 = 620;
const PLAY_LOAD_H: u32 = 264;
const PLAY_CORNER_W: u32 = 412;
const PLAY_CORNER_H: u32 = 128;
const STREAM_DIAG_W: u32 = 412;
const STREAM_DIAG_H: u32 = 204;

// Canonical Vesper Launcher Root Design Language — Carbon-Graphite + Studio Crimson (sRGB).
pub(super) const WELL_BG: [u8; 3] = [8, 9, 11];
pub(super) const SURFACE: [u8; 3] = [16, 18, 22];
pub(super) const SURFACE_RAISED: [u8; 3] = [22, 25, 31];
pub(super) const SURFACE_HOVER: [u8; 3] = [29, 33, 41];
pub(super) const SURFACE_ACTIVE: [u8; 3] = [36, 18, 22];
pub(super) const BORDER: [u8; 3] = [34, 38, 46];
pub(super) const DIVIDER: [u8; 3] = [26, 30, 38];
pub(super) const BORDER_BRIGHT: [u8; 3] = [56, 62, 74];
pub(super) const TRACK: [u8; 3] = [29, 33, 41];
pub(super) const WHITE: [u8; 3] = [242, 243, 245];
pub(super) const MUTED: [u8; 3] = [156, 161, 172];
pub(super) const DIM: [u8; 3] = [101, 107, 120];

// Studio Crimson brand accent tokens (matching VesperLauncher.exe).
pub(super) const CRIMSON: [u8; 3] = [220, 62, 66];
pub(super) const CRIMSON_SOFT: [u8; 3] = [244, 122, 126];
pub(super) const CRIMSON_FILL: [u8; 3] = [36, 18, 22];
pub(super) const CRIMSON_BORDER: [u8; 3] = [108, 38, 42];

// Semantic measurement scale (Emerald -> Amber -> Orange -> Error Red).
pub(super) const GREEN: [u8; 3] = [46, 194, 126];
pub(super) const YELLOW: [u8; 3] = [229, 165, 10];
pub(super) const ORANGE: [u8; 3] = [251, 146, 60];
pub(super) const RED: [u8; 3] = [240, 82, 82];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HudMode {
    Off,
    Basic,
    Advanced,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HudCorner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GraphCeiling {
    Ms50,
    Ms100,
    Ms200,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HudScale {
    Auto,
    X1,
    X2,
}

pub(super) struct HudSettings {
    pub(super) mode: HudMode,
    pub(super) corner: HudCorner,
    pub(super) ceiling: GraphCeiling,
    pub(super) target_fps: u32,
    pub(super) scale: HudScale,
}

impl Default for HudSettings {
    fn default() -> Self {
        Self {
            mode: if asked() { HudMode::Basic } else { HudMode::Off },
            corner: HudCorner::TopLeft,
            ceiling: GraphCeiling::Ms100,
            target_fps: 30,
            scale: HudScale::Auto,
        }
    }
}

impl HudSettings {
    fn effective_scale(&self, height: u32) -> u32 {
        match self.scale {
            HudScale::Auto => auto_scale(height),
            HudScale::X1 => 1,
            HudScale::X2 => 2,
        }
    }

    fn ceiling_ms(&self) -> f32 {
        match self.ceiling {
            GraphCeiling::Ms50 => 50.0,
            GraphCeiling::Ms100 => 100.0,
            GraphCeiling::Ms200 => 200.0,
        }
    }

    fn dims(&self) -> (u32, u32) {
        match self.mode {
            HudMode::Advanced => (ADV_W, ADV_H),
            HudMode::Basic | HudMode::Off => (BASIC_W, BASIC_H),
        }
    }
}

/// Smoothly interpolated visual state for HUD meters and subtle live pulse.
struct HudAnim {
    started: Instant,
    last_step: Instant,
    last_pulse_paint: Instant,
    seeded: bool,
    gpu_frac: f32,
    vram_frac: f32,
    ram_frac: f32,
    cores_pct: Vec<f32>,
    pulse_phase: f32,
}

impl HudAnim {
    fn new(now: Instant) -> Self {
        Self {
            started: now,
            last_step: now,
            last_pulse_paint: now,
            seeded: false,
            gpu_frac: 0.0,
            vram_frac: 0.0,
            ram_frac: 0.0,
            cores_pct: Vec::new(),
            pulse_phase: 0.9,
        }
    }

    #[cfg(test)]
    fn from_snapshot(s: &Snapshot) -> Self {
        let now = Instant::now();
        let vram_used = s.vram_local.map_or(0.0, |(u, _)| gib(u));
        let vram_bud = s.vram_local.map_or(16.0, |(_, b)| gib(b).max(1.0));
        Self {
            started: now,
            last_step: now,
            last_pulse_paint: now,
            seeded: true,
            gpu_frac: (s.gpu_pct as f32 / 100.0).clamp(0.0, 1.0),
            vram_frac: (vram_used / vram_bud) as f32,
            ram_frac: (s.proc_ram_gb / s.sys_ram_total_gb.max(1.0)) as f32,
            cores_pct: s.cores_pct.clone(),
            pulse_phase: 1.0,
        }
    }

    fn step(&mut self, now: Instant, snap: &Snapshot) -> bool {
        let dt = (now - self.last_step).as_secs_f32().clamp(0.001, 0.1);
        self.last_step = now;
        self.pulse_phase = (now - self.started).as_secs_f32() * 2.4;

        let target_gpu = (snap.gpu_pct as f32 / 100.0).clamp(0.0, 1.0);
        let vram_used = snap.vram_local.map_or(0.0, |(u, _)| gib(u));
        let vram_bud = snap.vram_local.map_or(16.0, |(_, b)| gib(b).max(1.0));
        let target_vram = (vram_used / vram_bud) as f32;
        let target_ram = (snap.proc_ram_gb / snap.sys_ram_total_gb.max(1.0)) as f32;

        if !self.seeded {
            self.gpu_frac = target_gpu;
            self.vram_frac = target_vram;
            self.ram_frac = target_ram;
            self.cores_pct = snap.cores_pct.clone();
            self.seeded = true;
            return true;
        }

        let mut moved = false;
        let (g, m0) = smooth_exp(self.gpu_frac, target_gpu, 10.0, dt);
        let (v, m1) = smooth_exp(self.vram_frac, target_vram, 10.0, dt);
        let (r, m2) = smooth_exp(self.ram_frac, target_ram, 10.0, dt);
        self.gpu_frac = g;
        self.vram_frac = v;
        self.ram_frac = r;
        moved |= m0 || m1 || m2;

        if self.cores_pct.len() != snap.cores_pct.len() {
            self.cores_pct = snap.cores_pct.clone();
            moved = true;
        } else {
            for (cur, &tgt) in self.cores_pct.iter_mut().zip(&snap.cores_pct) {
                let (nv, m) = smooth_exp(*cur, tgt, 12.0, dt);
                *cur = nv;
                moved |= m;
            }
        }

        if moved || now.duration_since(self.last_pulse_paint) >= ANIM_INTERVAL {
            self.last_pulse_paint = now;
            true
        } else {
            false
        }
    }
}

fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VESPER_PANEL"))
}

fn f3_pressed() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: plain async key query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0;
    // SAFETY: plain queries; room for process id.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

pub(super) fn client_rect_px(hwnd: isize) -> Option<(u32, u32)> {
    let mut r = RECT::default();
    // SAFETY: plain window client query.
    if unsafe { GetClientRect(hwnd as _, &mut r) } == 0 {
        return None;
    }
    Some(((r.right - r.left).max(0) as u32, (r.bottom - r.top).max(0) as u32))
}

fn process_private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

fn cpu_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let mut raw = [0u8; 48];
            for (i, leaf) in (0x8000_0002u32..=0x8000_0004).enumerate() {
                let r = std::arch::x86_64::__cpuid(leaf);
                raw[i * 16..i * 16 + 4].copy_from_slice(&r.eax.to_le_bytes());
                raw[i * 16 + 4..i * 16 + 8].copy_from_slice(&r.ebx.to_le_bytes());
                raw[i * 16 + 8..i * 16 + 12].copy_from_slice(&r.ecx.to_le_bytes());
                raw[i * 16 + 12..i * 16 + 16].copy_from_slice(&r.edx.to_le_bytes());
            }
            let s = String::from_utf8_lossy(&raw);
            let clean = s
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .replace("8-Core Processor", "")
                .replace("16-Core Processor", "")
                .replace("12-Core Processor", "")
                .replace("6-Core Processor", "")
                .replace("Processor", "");
            clean.split_whitespace().collect::<Vec<_>>().join(" ")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            "CPU".to_owned()
        }
    })
}

fn gpu_info(host: &Host) -> (String, Option<u64>) {
    let Some(adapter) = host.adapter.as_ref() else {
        return ("GPU".to_owned(), None);
    };
    // SAFETY: plain DXGI descriptor query.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return ("GPU".to_owned(), None);
    };
    let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..end]).trim().to_owned();
    (if name.is_empty() { "GPU".to_owned() } else { name }, Some(desc.DedicatedVideoMemory as u64))
}

fn system_memory() -> (u64, u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain sized query.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return (0, 0, 0, 0);
    }
    (
        m.ullTotalPhys.saturating_sub(m.ullAvailPhys),
        m.ullTotalPhys,
        m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile),
        m.ullTotalPageFile,
    )
}

#[derive(Default)]
struct CpuMeter {
    prev: Vec<(i64, i64)>,
    total_pct: f32,
    cores_pct: Vec<f32>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SysProcPerfInfo {
    idle: i64,
    kernel: i64,
    user: i64,
    dpc: i64,
    interrupt: i64,
    interrupt_count: u32,
    _pad: u32,
}

impl CpuMeter {
    fn sample(&mut self) {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        type NtQuery = unsafe extern "system" fn(u32, *mut u8, u32, *mut u32) -> i32;
        static FN: OnceLock<Option<NtQuery>> = OnceLock::new();
        let query = *FN.get_or_init(|| unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            if ntdll.is_null() {
                return None;
            }
            let p = GetProcAddress(ntdll, c"NtQuerySystemInformation".as_ptr().cast())?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, NtQuery>(p))
        });
        let Some(query) = query else { return };
        let n = std::thread::available_parallelism().map_or(8, |n| n.get()).min(64);
        let mut buf = vec![SysProcPerfInfo::default(); n];
        let mut ret = 0u32;
        let status = unsafe {
            query(8, buf.as_mut_ptr().cast(), (buf.len() * size_of::<SysProcPerfInfo>()) as u32, &mut ret)
        };
        if status < 0 {
            return;
        }
        let count = (ret as usize / size_of::<SysProcPerfInfo>()).min(buf.len());
        if count == 0 {
            return;
        }
        let now: Vec<(i64, i64)> = buf[..count].iter().map(|p| (p.idle, p.kernel + p.user)).collect();
        if self.prev.len() == count {
            self.cores_pct.clear();
            let mut sum = 0.0f32;
            for (&(pi, pt), &(ni, nt)) in self.prev.iter().zip(&now) {
                let busy = busy_pct((pi, pt), (ni, nt));
                self.cores_pct.push(busy);
                sum += busy;
            }
            self.total_pct = sum / count as f32;
        }
        self.prev = now;
    }
}

#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);
const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, COPY_BACK, PREPARING};
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let record_ns = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let record_ns = 0;
        Counters([
            super::worked(),
            get(&CARD_CLOCK_US[0]),
            get(&CARD_CLOCK_US[1]),
            get(&CARD_CLOCK_US[2]),
            get(&PREPARING[3]),
            get(&COPY_BACK[0]),
            get(&COPY_BACK[1]),
            get(&crate::shadow::CARD_STATS[0]),
            crate::draw::dropped_now(),
            record_ns,
            crate::draw::drawn(),
        ])
    }

    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

pub(super) struct Snapshot {
    pub(super) fps: f64,
    pub(super) frame_ms: f64,
    pub(super) gpu_ms: f64,
    pub(super) gpu_pct: u32,
    pub(super) submit_ms: f64,
    pub(super) low1_fps: f64,
    pub(super) max_ms: f64,
    pub(super) draws: u64,
    pub(super) dropped: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) gpu_name: String,
    pub(super) vram_local: Option<(u64, u64)>,
    pub(super) vram_dedicated: Option<u64>,
    pub(super) vram_shared: Option<u64>,
    pub(super) vram_rt_gb: f64,
    pub(super) vram_tex_gb: f64,
    pub(super) vram_buf_gb: f64,
    pub(super) vram_bvh_gb: f64,
    pub(super) vram_other: Option<u64>,
    pub(super) cpu_name: String,
    pub(super) cpu_pct: f32,
    pub(super) cores_pct: Vec<f32>,
    pub(super) proc_ram_gb: f64,
    pub(super) sys_ram_used_gb: f64,
    pub(super) sys_ram_total_gb: f64,
    pub(super) sys_commit_gb: f64,
    pub(super) inplace_regions: usize,
    pub(super) inplace_mb: u64,
    pub(super) coalesced_barriers: f32,
    pub(super) history_ms: Vec<f32>,
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn display_gib(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "N/A".to_owned(), |n| format!("{:.1}", gib(n)))
}

#[cfg(test)]
fn video_memory_lines(
    local: Option<(u64, u64)>,
    dedicated: Option<u64>,
    shared: Option<u64>,
) -> [String; 2] {
    [
        format!(
            "LOCAL {} | BUDGET {} GiB",
            display_gib(local.map(|s| s.0)),
            display_gib(local.map(|s| s.1)),
        ),
        format!("DED CAP {} | SHARED {} GiB", display_gib(dedicated), display_gib(shared)),
    ]
}

// ---------------------------------------------------------------------------
// Unified Semantic Measurement Color Coding (Green -> Yellow -> Orange -> Red)
// ---------------------------------------------------------------------------

pub(super) fn fps_color(fps: f64) -> [u8; 3] {
    if fps >= 28.0 {
        GREEN
    } else if fps >= 18.0 {
        YELLOW
    } else if fps >= 10.0 {
        ORANGE
    } else {
        RED
    }
}

pub(super) fn frametime_color(ms: f32) -> [u8; 3] {
    if ms <= 35.0 {
        GREEN
    } else if ms <= 55.0 {
        YELLOW
    } else if ms <= 90.0 {
        ORANGE
    } else {
        RED
    }
}

pub(super) fn load_color(pct: f32) -> [u8; 3] {
    if pct < 60.0 {
        GREEN
    } else if pct < 78.0 {
        YELLOW
    } else if pct < 90.0 {
        ORANGE
    } else {
        RED
    }
}

/// Cohesive tonal VRAM palette derived from current VRAM budget pressure.
/// Gives immediate health readability (Green/Yellow/Orange/Red) AND clear category separation.
fn vram_tonal_palette(pressure_pct: f32) -> ([u8; 3], [[u8; 3]; 5]) {
    let base = load_color(pressure_pct);
    let dark = [24, 24, 30];
    let tones = [
        base,                      // RT  (100% — brightest)
        lerp_rgb(dark, base, 0.72), // TEX (72%)
        lerp_rgb(dark, base, 0.48), // BUF (48%)
        lerp_rgb(dark, base, 0.30), // BVH (30%)
        [78, 78, 88],              // OTH (neutral slate)
    ];
    (base, tones)
}

fn trunc(s: &str, max: usize) -> String {
    if s.len() <= max { s.to_owned() } else { s[..max].to_owned() }
}

fn frame_stats_ms(hist: &[f32]) -> (f32, f32, f32) {
    if hist.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut s: Vec<f32> = hist.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let min = s[0];
    let med = s[s.len() / 2];
    let p95 = s[(s.len() * 95 / 100).min(s.len() - 1)];
    (min, med, p95)
}

/// Shared optically aligned header bar used by Basic HUD, Advanced HUD, and Bench Card.
/// Every element (emblem, VESPER, build tag, mode pill, shortcut hint) sits on the exact same `cy`.
#[allow(clippy::too_many_arguments)]
fn draw_hud_header(
    c: &mut Canvas,
    w: u32,
    header_h: u32,
    mark_size: u32,
    mode_label: &str,
    dot_color: [u8; 3],
    pulse_phase: f32,
    right_hint: &str,
) {
    let cy = header_h as f32 * 0.5;
    let mx = 14u32;
    let my = ((cy - mark_size as f32 * 0.5).round()).max(2.0) as u32;
    c.draw_vesper_mark(mx, my, mark_size);

    let end_brand = c.txt_tracked_mid(
        (mx + mark_size + 8) as f32,
        cy,
        Weight::Bold,
        12,
        1.4,
        WHITE,
        "VESPER",
    );

    // Build stamp cleanly separated by a quiet dot on the exact same optical centerline
    let build_x = end_brand + 8.0;
    let end_build = c.txt_mid(build_x, cy, Weight::Medium, 10, DIM, BUILD_TAG);

    // Compact mode pill (strictly centered on `cy`)
    let pw = c.measure_tracked(Weight::SemiBold, 9, 0.5, mode_label).ceil() as u32 + 24;
    let px = (end_build.ceil() as u32 + 10).min(w.saturating_sub(pw + 108));
    let ph = 18u32;
    let py = (cy - ph as f32 * 0.5).round() as u32;
    c.rounded_rect_fill(px, py, pw, ph, 4.0, SURFACE_RAISED, 1.0);
    c.rounded_rect_stroke(px, py, pw, ph, 4.0, BORDER, 1.0);
    c.draw_status_dot(px as f32 + 9.0, cy, dot_color, pulse_phase);
    c.txt_tracked_mid(px as f32 + 16.0, cy, Weight::SemiBold, 9, 0.5, MUTED, mode_label);

    if !right_hint.is_empty() {
        c.txt_right_mid((w - 14) as f32, cy, Weight::Medium, 10, DIM, right_hint);
    }

    // Crisp 1px full-width architectural divider
    c.rect(1, header_h, w - 2, 1, DIVIDER);
}

#[allow(clippy::too_many_arguments)]
fn paint_bench_loading(
    scene_num: u32,
    total_scenes: u32,
    title: &str,
    detail: &str,
    progress_pct: u32,
    elapsed_secs: u64,
    phys_free_mb: u64,
    shimmer_phase: f32,
) -> Canvas {
    let mut c = Canvas::new(BENCH_CARD_W, BENCH_CARD_H, WELL_BG);
    c.draw_graphite_shell(BENCH_CARD_W, BENCH_CARD_H, 10.0, SURFACE, BORDER);

    let badge = if scene_num > 0 && total_scenes > 0 {
        format!("SCENE {scene_num}/{total_scenes}")
    } else {
        "BENCHMARK".to_owned()
    };
    draw_hud_header(&mut c, BENCH_CARD_W, 44, 22, &badge, CRIMSON, shimmer_phase * 3.0, "");

    // Title + bold tabular percentage
    c.txt_mid(20.0, 68.0, Weight::SemiBold, 15, WHITE, title);
    let pct_str = format!("{}%", progress_pct.min(100));
    c.txt_right_tabular_mid((BENCH_CARD_W - 20) as f32, 68.0, Weight::Bold, 20, CRIMSON_SOFT, &pct_str);
    c.txt_mid(20.0, 91.0, Weight::Regular, 11, MUTED, detail);

    // Segmented Studio Crimson progress bar over Carbon-Graphite well (matching Launcher)
    let bar_x = 20u32;
    let bar_y = 112u32;
    let bar_w = BENCH_CARD_W - 40;
    let bar_h = 26u32;
    c.rounded_rect_fill(bar_x, bar_y, bar_w, bar_h, 6.0, WELL_BG, 1.0);
    c.rounded_rect_stroke(bar_x, bar_y, bar_w, bar_h, 6.0, DIVIDER, 1.0);
    let frac = (progress_pct.min(100) as f32) / 100.0;
    let shimmer = (shimmer_phase * 0.55).fract();
    c.draw_segmented_bar(bar_x + 4, bar_y + 4, bar_w - 8, bar_h - 8, 52, frac, CRIMSON, TRACK, Some(shimmer));

    // Clean hairline footer
    c.rect(1, 154, BENCH_CARD_W - 2, 1, DIVIDER);
    let cy_foot = 177.0f32;
    let footer_left = format!("ELAPSED {elapsed_secs}s   ·   FREE RAM {phys_free_mb} MB");
    c.txt_mid(20.0, cy_foot, Weight::Medium, 10, MUTED, &footer_left);

    let pill = "TELEMETRY PAUSED";
    let pw = c.measure_tracked(Weight::SemiBold, 9, 0.5, pill).ceil() as u32 + 24;
    let px = BENCH_CARD_W - pw - 20;
    let py = (cy_foot - 10.0).round() as u32;
    c.rounded_rect_fill(px, py, pw, 20, 4.0, [30, 24, 16], 1.0);
    c.rounded_rect_stroke(px, py, pw, 20, 4.0, ORANGE, 0.65);
    c.circle_aa(px as f32 + 10.0, cy_foot, 2.3, ORANGE, 1.0);
    c.txt_tracked_mid(px as f32 + 17.0, cy_foot, Weight::SemiBold, 9, 0.5, ORANGE, pill);
    c
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.bytes().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch as char);
    }
    out
}

/// Live data-streaming view model passed to [`paint_play_loading`].
struct PlayLoadView<'a> {
    snap: &'a super::telemetry::LoadingTelemetrySnapshot,
    mb_per_sec: f64,
    vram_used_gb: f64,
    vram_budget_gb: f64,
    proc_ram_gb: f64,
    shimmer_phase: f32,
}

fn fmt_bytes_short(bytes: u64) -> String {
    if bytes >= (1u64 << 30) {
        format!("{:.2} GiB", gib(bytes))
    } else if bytes >= (1u64 << 20) {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= (1u64 << 10) {
        format!("{} KiB", bytes >> 10)
    } else {
        format!("{bytes} B")
    }
}

fn play_load_phase_and_progress(
    s: &super::telemetry::LoadingTelemetrySnapshot,
) -> (&'static str, &'static str, f32, u32) {
    let total_pso = s.pipelines_loaded.saturating_add(s.pipelines_made);
    let (phase_title, phase_detail) = if total_pso < 100 && s.bytes_read < (64 << 20) {
        (
            "Initializing D3D12 Runtime",
            "Opening DirectStorage archives & binding base shader pipeline cache...",
        )
    } else if s.pipelines_early_target > 0
        && s.pipelines_early < s.pipelines_early_target
        && total_pso < 9_800
    {
        (
            "Pre-warming Boot Pipelines",
            "Hydrating early ISA pipelines from Vesper cache ahead of scene load...",
        )
    } else if total_pso >= 24_500 {
        (
            "Finalizing 3D World Scene",
            "Compiling late render passes & preparing initial gameplay frame...",
        )
    } else {
        (
            "Streaming World Assets",
            "Reading RPF archives via DirectStorage & hydrating world pipelines...",
        )
    };

    // Authentic progress computed from real pipeline hydration + early pipeline ratio +
    // streamed bytes (capped at 99% until 3D gameplay actually latches).
    let pso_frac = (total_pso as f32 / 26_200.0).clamp(0.0, 1.0);
    let early_frac = if s.pipelines_early_target > 0 {
        (s.pipelines_early as f32 / s.pipelines_early_target as f32).clamp(0.0, 1.0)
    } else {
        pso_frac
    };
    let io_frac = (s.bytes_read as f32 / (4.0 * 1024.0 * 1024.0 * 1024.0)).clamp(0.0, 1.0);
    let raw_frac = (pso_frac * 0.65 + early_frac * 0.25 + io_frac * 0.10).clamp(0.02, 0.99);
    let pct = (raw_frac * 100.0).round() as u32;
    (phase_title, phase_detail, raw_frac, pct)
}

fn paint_play_loading(v: &PlayLoadView<'_>) -> Canvas {
    let mut c = Canvas::new(PLAY_LOAD_W, PLAY_LOAD_H, WELL_BG);
    c.draw_graphite_shell(PLAY_LOAD_W, PLAY_LOAD_H, 10.0, SURFACE, BORDER);

    draw_hud_header(
        &mut c,
        PLAY_LOAD_W,
        44,
        22,
        "STREAMING",
        CRIMSON,
        v.shimmer_phase * 3.0,
        "~ Menu · F3 Peek",
    );

    let s = v.snap;
    let total_pso = s.pipelines_loaded.saturating_add(s.pipelines_made);
    let (phase_title, phase_detail, raw_frac, pct) = play_load_phase_and_progress(s);

    c.txt_mid(20.0, 68.0, Weight::SemiBold, 15, WHITE, phase_title);
    let pct_str = format!("{pct}%");
    c.txt_right_tabular_mid(
        (PLAY_LOAD_W - 20) as f32,
        68.0,
        Weight::Bold,
        20,
        CRIMSON_SOFT,
        &pct_str,
    );
    c.txt_mid(20.0, 91.0, Weight::Regular, 11, MUTED, phase_detail);

    // Segmented Studio Crimson progress bar with travelling light sheen
    let bar_x = 20u32;
    let bar_y = 110u32;
    let bar_w = PLAY_LOAD_W - 40;
    let bar_h = 26u32;
    c.rounded_rect_fill(bar_x, bar_y, bar_w, bar_h, 6.0, WELL_BG, 1.0);
    c.rounded_rect_stroke(bar_x, bar_y, bar_w, bar_h, 6.0, DIVIDER, 1.0);
    let shimmer = (v.shimmer_phase * 0.55).fract();
    c.draw_segmented_bar(
        bar_x + 4,
        bar_y + 4,
        bar_w - 8,
        bar_h - 8,
        56,
        raw_frac,
        CRIMSON,
        TRACK,
        Some(shimmer),
    );

    // 4-column inline live data-streaming strip (1px vertical hairlines, zero nested boxes)
    let streamed_val = if s.bytes_read >= (1u64 << 30) {
        format!("{:.2} GiB", gib(s.bytes_read))
    } else {
        format!("{} MiB", s.bytes_read >> 20)
    };
    let rate_sub = if v.mb_per_sec >= 1.0 {
        format!("{:.0} MB/s live", v.mb_per_sec)
    } else {
        format!("{} reads", fmt_commas(s.reads_done))
    };
    let rate_col = if v.mb_per_sec >= 100.0 { GREEN } else { MUTED };

    let pso_val = fmt_commas(total_pso);
    let pso_sub = if s.pipelines_early_target > 0 {
        format!(
            "{} / {} early",
            fmt_commas(s.pipelines_early),
            fmt_commas(s.pipelines_early_target)
        )
    } else {
        format!("{} made live", fmt_commas(s.pipelines_made))
    };

    let sh_total = s.shaders_cached.saturating_add(s.shaders_translated);
    let sh_val = fmt_commas(sh_total);
    let (sh_sub, sh_col) = if s.shaders_translated == 0 {
        ("100% cached".to_owned(), GREEN)
    } else {
        (format!("{} translated", fmt_commas(s.shaders_translated)), YELLOW)
    };

    let mem_val = if v.vram_budget_gb > 0.1 {
        format!("{:.1} / {:.1}G", v.vram_used_gb, v.vram_budget_gb)
    } else {
        format!("{:.1}G VRAM", v.vram_used_gb)
    };
    let mem_sub = format!("RAM {:.1} GiB", v.proc_ram_gb);

    let cols = [
        (20u32, "STREAMED", streamed_val, rate_sub, rate_col),
        (170u32, "PIPELINES", pso_val, pso_sub, MUTED),
        (332u32, "SHADERS", sh_val, sh_sub, sh_col),
        (466u32, "VRAM / RAM", mem_val, mem_sub, MUTED),
    ];
    for (idx, (cx, lbl, val, sub, sub_col)) in cols.iter().enumerate() {
        if idx > 0 {
            c.rect(cx.saturating_sub(12), 154, 1, 46, DIVIDER);
        }
        c.txt_tracked_mid(*cx as f32, 160.0, Weight::SemiBold, 8, 0.7, DIM, lbl);
        c.txt_tabular_mid(*cx as f32, 178.0, Weight::SemiBold, 13, WHITE, val);
        c.txt_mid(*cx as f32, 195.0, Weight::Medium, 10, *sub_col, sub);
    }

    // Clean hairline footer
    c.rect(1, 218, PLAY_LOAD_W - 2, 1, DIVIDER);
    let cy_foot = 241.0f32;
    let active_rpf = if s.last_archive.is_empty() {
        "initializing..."
    } else {
        s.last_archive.as_str()
    };
    let footer_left = format!(
        "ARCHIVE {}   ·   {} READS   ·   ELAPSED {}s",
        trunc(active_rpf, 22),
        fmt_commas(s.reads_done),
        s.elapsed_secs
    );
    c.txt_mid(20.0, cy_foot, Weight::Medium, 10, MUTED, &footer_left);

    let pill = "AUDIO MUTED";
    let pw = c.measure_tracked(Weight::SemiBold, 9, 0.5, pill).ceil() as u32 + 24;
    let px = PLAY_LOAD_W - pw - 20;
    let py = (cy_foot - 10.0).round() as u32;
    c.rounded_rect_fill(px, py, pw, 20, 4.0, SURFACE_RAISED, 1.0);
    c.rounded_rect_stroke(px, py, pw, 20, 4.0, BORDER, 1.0);
    c.circle_aa(px as f32 + 10.0, cy_foot, 2.3, CRIMSON_SOFT, 1.0);
    c.txt_tracked_mid(px as f32 + 17.0, cy_foot, Weight::SemiBold, 9, 0.5, MUTED, pill);
    c
}

/// Compact corner streaming widget used during boot when stock intro cutscenes
/// and manual prompts are left visible (`PlayLoadingMode::Corner`).
fn paint_play_loading_corner(v: &PlayLoadView<'_>) -> Canvas {
    let mut c = Canvas::new(PLAY_CORNER_W, PLAY_CORNER_H, WELL_BG);
    c.draw_graphite_shell(PLAY_CORNER_W, PLAY_CORNER_H, 10.0, SURFACE, BORDER);

    draw_hud_header(
        &mut c,
        PLAY_CORNER_W,
        32,
        18,
        "STREAMING",
        CRIMSON,
        v.shimmer_phase * 3.0,
        "~ Menu · F3 Hide",
    );

    let s = v.snap;
    let total_pso = s.pipelines_loaded.saturating_add(s.pipelines_made);
    let (phase_title, _phase_detail, raw_frac, pct) = play_load_phase_and_progress(s);

    c.txt_mid(14.0, 46.5, Weight::SemiBold, 12, WHITE, phase_title);
    let pct_str = format!("{pct}%");
    c.txt_right_tabular_mid(
        (PLAY_CORNER_W - 14) as f32,
        46.5,
        Weight::Bold,
        14,
        CRIMSON_SOFT,
        &pct_str,
    );

    let bar_x = 14u32;
    let bar_y = 58u32;
    let bar_w = PLAY_CORNER_W - 28;
    let bar_h = 14u32;
    c.rounded_rect_fill(bar_x, bar_y, bar_w, bar_h, 4.0, WELL_BG, 1.0);
    c.rounded_rect_stroke(bar_x, bar_y, bar_w, bar_h, 4.0, DIVIDER, 1.0);
    let shimmer = (v.shimmer_phase * 0.55).fract();
    c.draw_segmented_bar(
        bar_x + 3,
        bar_y + 3,
        bar_w - 6,
        bar_h - 6,
        44,
        raw_frac,
        CRIMSON,
        TRACK,
        Some(shimmer),
    );

    c.rect(1, 79, PLAY_CORNER_W - 2, 1, DIVIDER);

    let streamed_val = fmt_bytes_short(s.bytes_read);
    let rate_sub = if v.mb_per_sec >= 1.0 {
        format!("{:.0} MB/s", v.mb_per_sec)
    } else if !s.last_archive.is_empty() {
        trunc(&s.last_archive, 13).to_owned()
    } else {
        format!("{} rds", fmt_commas(s.reads_done))
    };
    let rate_col = if v.mb_per_sec >= 100.0 { GREEN } else { MUTED };

    let pso_val = fmt_commas(total_pso);
    let pso_sub = if s.pipelines_early_target > 0 {
        format!("{}/{}", fmt_commas(s.pipelines_early), fmt_commas(s.pipelines_early_target))
    } else {
        format!("{} live", fmt_commas(s.pipelines_made))
    };

    let sh_total = s.shaders_cached.saturating_add(s.shaders_translated);
    let sh_val = fmt_commas(sh_total);
    let (sh_sub, sh_col) = if s.shaders_translated == 0 {
        ("100% cached".to_owned(), GREEN)
    } else {
        (format!("{} tr", fmt_commas(s.shaders_translated)), YELLOW)
    };

    let mem_val = if v.vram_budget_gb > 0.1 {
        format!("{:.1}/{:.1}G", v.vram_used_gb, v.vram_budget_gb)
    } else {
        format!("{:.1}G", v.vram_used_gb)
    };
    let mem_sub = format!("{}s elapsed", s.elapsed_secs);

    let cols = [
        (14u32, "STREAMED", streamed_val, rate_sub, rate_col),
        (118u32, "PIPELINES", pso_val, pso_sub, MUTED),
        (216u32, "SHADERS", sh_val, sh_sub, sh_col),
        (314u32, "VRAM", mem_val, mem_sub, MUTED),
    ];
    for (idx, (cx, lbl, val, sub, sub_col)) in cols.iter().enumerate() {
        if idx > 0 {
            c.rect(cx.saturating_sub(10), 86, 1, 34, DIVIDER);
        }
        c.txt_tracked_mid(*cx as f32, 91.0, Weight::SemiBold, 7, 0.7, DIM, lbl);
        c.txt_tabular_mid(*cx as f32, 104.5, Weight::SemiBold, 11, WHITE, val);
        c.txt_mid(*cx as f32, 117.0, Weight::Medium, 9, *sub_col, sub);
    }
    c
}

/// Live in-game DirectStorage & texture streaming diagnostics view model.
struct StreamDiagView<'a> {
    snap: &'a super::telemetry::LoadingTelemetrySnapshot,
    archives: &'a [super::telemetry::StreamArchiveEntry],
    mb_per_sec: f64,
    reads_per_sec: f64,
    tex_queued: u64,
    tex_dropped: u64,
    now: Instant,
    shimmer_phase: f32,
}

fn paint_stream_diag(v: &StreamDiagView<'_>) -> Canvas {
    let mut c = Canvas::new(STREAM_DIAG_W, STREAM_DIAG_H, WELL_BG);
    c.draw_graphite_shell(STREAM_DIAG_W, STREAM_DIAG_H, 10.0, SURFACE, BORDER);

    let active_io = v.mb_per_sec >= 0.5 || v.reads_per_sec >= 1.0 || v.tex_queued > 0;
    let header_dot = if active_io { GREEN } else { CRIMSON };
    draw_hud_header(
        &mut c,
        STREAM_DIAG_W,
        32,
        18,
        "STREAMING",
        header_dot,
        v.shimmer_phase * 3.0,
        "~ Overlay",
    );

    let s = v.snap;
    let total_pso = s.pipelines_loaded.saturating_add(s.pipelines_made);

    let io_val = if v.mb_per_sec >= 1.0 {
        format!("{:.0} MB/s", v.mb_per_sec)
    } else if v.mb_per_sec >= 0.05 {
        format!("{:.1} MB/s", v.mb_per_sec)
    } else {
        "Idle".to_owned()
    };
    let io_sub = format!("{:.0} rds/s", v.reads_per_sec);
    let io_col = if v.mb_per_sec >= 10.0 {
        GREEN
    } else if active_io {
        WHITE
    } else {
        MUTED
    };

    let total_val = fmt_bytes_short(s.bytes_read);
    let total_sub = format!("{} rds", fmt_commas(s.reads_done));

    let tex_val = format!("{} qd", fmt_commas(v.tex_queued));
    let tex_col = if v.tex_queued >= 64 {
        ORANGE
    } else if v.tex_queued > 0 {
        YELLOW
    } else {
        GREEN
    };
    let tex_sub = format!("{} drop", fmt_commas(v.tex_dropped));
    let tex_sub_col = if v.tex_dropped > 0 { ORANGE } else { MUTED };

    let pso_val = fmt_commas(total_pso);
    let pso_sub = if s.pipelines_made > 0 {
        format!("{} live", fmt_commas(s.pipelines_made))
    } else {
        "100% cached".to_owned()
    };
    let pso_sub_col = if s.pipelines_made > 0 { YELLOW } else { GREEN };

    let cols = [
        (14u32, "LIVE I/O", io_val, io_col, io_sub, MUTED),
        (118u32, "TOTAL I/O", total_val, WHITE, total_sub, MUTED),
        (216u32, "TEX QUEUE", tex_val, tex_col, tex_sub, tex_sub_col),
        (314u32, "PIPELINES", pso_val, WHITE, pso_sub, pso_sub_col),
    ];
    for (idx, (cx, lbl, val, val_col, sub, sub_col)) in cols.iter().enumerate() {
        if idx > 0 {
            c.rect(cx.saturating_sub(10), 40, 1, 34, DIVIDER);
        }
        c.txt_tracked_mid(*cx as f32, 45.0, Weight::SemiBold, 7, 0.7, DIM, lbl);
        c.txt_tabular_mid(*cx as f32, 58.5, Weight::SemiBold, 11, *val_col, val);
        c.txt_mid(*cx as f32, 71.0, Weight::Medium, 9, *sub_col, sub);
    }

    c.rect(1, 80, STREAM_DIAG_W - 2, 1, DIVIDER);
    c.txt_tracked_mid(14.0, 93.0, Weight::SemiBold, 8, 0.7, DIM, "ACTIVE DIRECTSTORAGE ARCHIVES");
    c.txt_right_mid(292.0, 93.0, Weight::SemiBold, 8, DIM, "LAST");
    c.txt_right_mid((STREAM_DIAG_W - 14) as f32, 93.0, Weight::SemiBold, 8, DIM, "TOTAL");

    if v.archives.is_empty() {
        c.txt_center_mid(
            STREAM_DIAG_W as f32 * 0.5,
            148.0,
            Weight::Regular,
            10,
            DIM,
            "Waiting for DirectStorage asset reads...",
        );
    } else {
        for (i, entry) in v.archives.iter().take(5).enumerate() {
            let cy = 112.0 + i as f32 * 18.0;
            let age = v.now.saturating_duration_since(entry.last_at).as_secs_f32();
            let (dot_col, name_col, burst_col) = if age <= 1.2 {
                (GREEN, WHITE, GREEN)
            } else if age <= 5.0 {
                (CRIMSON_SOFT, WHITE, MUTED)
            } else {
                (DIM, MUTED, DIM)
            };
            c.circle_aa(18.0, cy, 2.3, dot_col, 1.0);
            c.txt_mid(
                27.0,
                cy,
                if age <= 1.2 { Weight::SemiBold } else { Weight::Regular },
                10,
                name_col,
                &trunc(&entry.archive, 24),
            );
            let burst = if entry.last_bytes > 0 {
                format!("+{}", fmt_bytes_short(entry.last_bytes))
            } else {
                "open".to_owned()
            };
            c.txt_right_tabular_mid(292.0, cy, Weight::Medium, 10, burst_col, &burst);
            c.txt_right_tabular_mid(
                (STREAM_DIAG_W - 14) as f32,
                cy,
                Weight::SemiBold,
                10,
                if age <= 5.0 { WHITE } else { MUTED },
                &fmt_bytes_short(entry.total_bytes),
            );
        }
    }
    c
}

/// Mutes or unmutes ONLY this `vesper.exe` process's Windows WASAPI render
/// audio sessions so background game audio cannot bleed while the Vesper
/// loading screen is displayed. Restores full volume on gameplay start & exit.
fn set_process_audio_muted(mute: bool) {
    // SAFETY: Standard Windows COM / WASAPI read-and-mute on the current PID only.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let Ok(enumerator): windows::core::Result<IMMDeviceEnumerator> =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
        else {
            return;
        };
        let Ok(device) = enumerator.GetDefaultAudioEndpoint(eRender, eConsole) else {
            return;
        };
        let Ok(mgr) = device.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None) else {
            return;
        };
        let Ok(sessions) = mgr.GetSessionEnumerator() else {
            return;
        };
        let Ok(count) = sessions.GetCount() else {
            return;
        };
        let my_pid = GetCurrentProcessId();
        for i in 0..count {
            let Ok(ctrl) = sessions.GetSession(i) else {
                continue;
            };
            let Ok(ctrl2) = ctrl.cast::<IAudioSessionControl2>() else {
                continue;
            };
            if let Ok(pid) = ctrl2.GetProcessId()
                && pid == my_pid
                && let Ok(vol) = ctrl.cast::<ISimpleAudioVolume>()
            {
                let _ = vol.SetMute(mute, std::ptr::null());
            }
        }
    }
}

fn paint_basic_hud(s: &Snapshot, cfg: &HudSettings, anim: &HudAnim) -> Canvas {
    let mut c = Canvas::new(BASIC_W, BASIC_H, WELL_BG);
    c.draw_graphite_shell(BASIC_W, BASIC_H, 10.0, SURFACE, BORDER);

    let fps_col = fps_color(s.fps);
    draw_hud_header(&mut c, BASIC_W, 34, 18, "BASIC", fps_col, anim.pulse_phase, "~ Menu · F3");

    // Performance hero row (clean typographic grid — zero nested boxes)
    let fps_txt = format!("{:.1}", s.fps);
    let end_fps = c.txt_tabular_mid(14.0, 58.0, Weight::Bold, 28, fps_col, &fps_txt);
    let info_x = (end_fps + 8.0).max(84.0);
    c.txt_tracked_mid(info_x, 50.0, Weight::SemiBold, 8, 0.8, DIM, "FPS");
    c.txt_tabular_mid(info_x, 65.0, Weight::SemiBold, 13, WHITE, &format!("{:.1} ms", s.frame_ms));

    // Inline right stats with quiet 1px vertical separator
    c.rect(176, 44, 1, 28, DIVIDER);
    let min_ms_raw = s.history_ms.iter().copied().fold(f32::INFINITY, f32::min);
    let peak_fps = if min_ms_raw.is_finite() && min_ms_raw > 0.1 {
        1000.0 / f64::from(min_ms_raw)
    } else {
        s.fps
    };
    let (_, _, p95_ms) = frame_stats_ms(&s.history_ms);
    let stats = [
        (190.0f32, "1% LOW", format!("{:.1}", s.low1_fps), fps_color(s.low1_fps)),
        (264.0f32, "PEAK", format!("{:.1}", peak_fps.max(s.fps)), fps_color(peak_fps.max(s.fps))),
        (334.0f32, "P95", format!("{:.1}ms", p95_ms), frametime_color(p95_ms)),
    ];
    for (sx, lbl, val, col) in stats {
        c.txt_tracked_mid(sx, 50.0, Weight::SemiBold, 8, 0.7, DIM, lbl);
        c.txt_tabular_mid(sx, 65.0, Weight::SemiBold, 12, col, &val);
    }

    // Full-width clean frame-time curve
    c.draw_sparkline(
        14,
        82,
        BASIC_W - 28,
        38,
        &s.history_ms,
        None,
        cfg.ceiling_ms(),
        cfg.target_fps,
        anim.pulse_phase,
        frametime_color,
    );

    // Compact bottom system strip (clean inline meters — zero clunky nested boxes)
    let vram_used_g = s.vram_local.map_or(0.0, |(u, _)| gib(u));
    let vram_pct = (anim.vram_frac * 100.0).clamp(0.0, 100.0);
    let ram_pct = (anim.ram_frac * 100.0).clamp(0.0, 100.0);
    let strip = [
        (14u32, 86u32, "GPU", format!("{}%", s.gpu_pct), anim.gpu_frac, load_color(s.gpu_pct as f32)),
        (110u32, 92u32, "VRAM", format!("{:.1}G", vram_used_g), anim.vram_frac, load_color(vram_pct)),
        (212u32, 88u32, "RAM", format!("{:.1}G", s.proc_ram_gb), anim.ram_frac, load_color(ram_pct)),
        (310u32, 88u32, "RES", format!("{}×{}", s.width, s.height), 1.0, MUTED),
    ];
    for (x, w, lbl, val, fill_t, col) in strip {
        c.txt_tracked_mid(x as f32, 134.0, Weight::SemiBold, 8, 0.5, DIM, lbl);
        c.txt_right_tabular_mid((x + w) as f32, 134.0, Weight::SemiBold, 10, WHITE, &val);
        c.rounded_rect_fill(x, 144, w, 2, 1.0, TRACK, 1.0);
        let fw = ((w as f32) * fill_t.clamp(0.0, 1.0)).round() as u32;
        if fw >= 2 {
            c.rounded_rect_fill(x, 144, fw, 2, 1.0, col, 1.0);
        }
    }

    c
}

fn paint_advanced_hud(s: &Snapshot, cfg: &HudSettings, anim: &HudAnim) -> Canvas {
    let mut c = Canvas::new(ADV_W, ADV_H, WELL_BG);
    c.draw_graphite_shell(ADV_W, ADV_H, 10.0, SURFACE, BORDER);

    let fps_col = fps_color(s.fps);
    draw_hud_header(&mut c, ADV_W, 38, 20, "ADVANCED", fps_col, anim.pulse_phase, "~ Menu · F3");

    // -----------------------------------------------------------------------
    // Section 1: Frame Pace & Timing (Image 1 top telemetry strip + curve)
    // -----------------------------------------------------------------------
    let fps_txt = format!("{:.1}", s.fps);
    let end_fps = c.txt_tabular_mid(16.0, 66.0, Weight::Bold, 31, fps_col, &fps_txt);
    let ms_x = (end_fps + 9.0).max(94.0);
    c.txt_tracked_mid(ms_x, 57.0, Weight::SemiBold, 8, 0.8, DIM, "FPS");
    c.txt_tabular_mid(ms_x, 73.0, Weight::SemiBold, 14, WHITE, &format!("{:.1} ms", s.frame_ms));

    // 3 clean inline metric columns separated by subtle 1px vertical hairlines (NO nested boxes!)
    let metrics = [
        (194u32, "GPU TIME", format!("{:.1} ms", s.gpu_ms), frametime_color(s.gpu_ms as f32)),
        (302u32, "CPU SUBMIT", format!("{:.1} ms", s.submit_ms), frametime_color(s.submit_ms as f32)),
        (414u32, "1% LOW / MAX", format!("{:.0}f · {:.0}m", s.low1_fps, s.max_ms), fps_color(s.low1_fps)),
    ];
    for (mx, lbl, val, col) in metrics {
        c.rect(mx.saturating_sub(12), 51, 1, 30, DIVIDER);
        c.txt_tracked_mid(mx as f32, 57.0, Weight::SemiBold, 8, 0.7, DIM, lbl);
        c.txt_tabular_mid(mx as f32, 73.0, Weight::SemiBold, 13, col, &val);
    }

    // Single unified frame-time curve (clean, lockstep 1 sample/frame, zero desynced overlay lines)
    c.draw_sparkline(
        16,
        92,
        ADV_W - 32,
        92,
        &s.history_ms,
        None,
        cfg.ceiling_ms(),
        cfg.target_fps,
        anim.pulse_phase,
        frametime_color,
    );
    // Clean matte Carbon-Graphite scale pill in top-right (never collides with curve spikes)
    let scale_lbl = format!("0–{:.0}ms", cfg.ceiling_ms());
    let sw = c.measure_txt(Weight::Medium, 9, &scale_lbl).ceil() as u32 + 10;
    let sx = (ADV_W - 24).saturating_sub(sw);
    let sy = 98u32;
    c.rounded_rect_fill(sx, sy, sw, 14, 3.0, SURFACE, 0.92);
    c.rounded_rect_stroke(sx, sy, sw, 14, 3.0, BORDER, 0.9);
    c.txt_center_mid(sx as f32 + sw as f32 * 0.5, sy as f32 + 7.0, Weight::Medium, 9, MUTED, &scale_lbl);

    // Hairline divider
    c.rect(1, 194, ADV_W - 2, 1, DIVIDER);

    // -----------------------------------------------------------------------
    // Section 2: GPU & Smart Semantically Color-Coded VRAM
    // -----------------------------------------------------------------------
    let gpu_cy = 212.0;
    c.txt_tracked_mid(16.0, gpu_cy, Weight::SemiBold, 9, 0.8, DIM, "GPU");
    c.txt_mid(46.0, gpu_cy, Weight::SemiBold, 12, WHITE, &trunc(&s.gpu_name, 34));

    let res_str = format!("  ·  {}×{}", s.width, s.height);
    let res_w = c.measure_txt(Weight::Medium, 10, &res_str);
    c.txt_right_mid((ADV_W - 16) as f32, gpu_cy, Weight::Medium, 10, MUTED, &res_str);
    let busy_str = format!("{}% busy", s.gpu_pct);
    c.txt_right_tabular_mid(
        (ADV_W - 16) as f32 - res_w,
        gpu_cy,
        Weight::SemiBold,
        10,
        load_color(s.gpu_pct as f32),
        &busy_str,
    );

    // Smart semantic tonal VRAM bar (cohesive Green/Yellow/Orange/Red health ramp!)
    let bar_x = 16u32;
    let bar_w = ADV_W - 32;
    let local_g = s.vram_local.map_or(0.0, |(u, _)| gib(u));
    let budget_g = s.vram_local.map_or(16.0, |(_, b)| gib(b).max(1.0));
    let other_g = s.vram_other.map_or(0.0, gib);
    let vram_pct = ((local_g / budget_g) * 100.0).clamp(0.0, 100.0) as f32;
    let (vram_col, vram_tones) = vram_tonal_palette(vram_pct);
    let segs = [
        ((s.vram_rt_gb / budget_g) as f32, vram_tones[0]),
        ((s.vram_tex_gb / budget_g) as f32, vram_tones[1]),
        ((s.vram_buf_gb / budget_g) as f32, vram_tones[2]),
        ((s.vram_bvh_gb / budget_g) as f32, vram_tones[3]),
        ((other_g / budget_g) as f32, vram_tones[4]),
    ];
    c.draw_segmented_stacked_bar(bar_x, 228, bar_w, 12, 60, &segs, TRACK);

    // VRAM usage summary + capacity
    let sum_cy = 252.0;
    let used_str = format!("{} / {} GiB", display_gib(s.vram_local.map(|v| v.0)), display_gib(s.vram_local.map(|v| v.1)));
    let end_used = c.txt_tabular_mid(16.0, sum_cy, Weight::SemiBold, 11, WHITE, &used_str);
    c.txt_tabular_mid(end_used + 8.0, sum_cy, Weight::SemiBold, 10, vram_col, &format!("{:.0}%", vram_pct));
    let cap_str = format!(
        "DED {}  ·  SHARED {} GiB",
        display_gib(s.vram_dedicated),
        display_gib(s.vram_shared)
    );
    c.txt_right_tabular_mid((ADV_W - 16) as f32, sum_cy, Weight::Medium, 10, DIM, &cap_str);

    // Breakdown legend with matching tonal swatches
    let leg_cy = 272.0f32;
    let vram_items = [
        ("RT", format!("{:.1}G", s.vram_rt_gb), vram_tones[0]),
        ("TEX", format!("{:.1}G", s.vram_tex_gb), vram_tones[1]),
        ("BUF", format!("{:.1}G", s.vram_buf_gb), vram_tones[2]),
        ("BVH", format!("{:.1}G", s.vram_bvh_gb), vram_tones[3]),
        ("OTH", format!("{}G", display_gib(s.vram_other)), vram_tones[4]),
    ];
    let mut lx = 16.0f32;
    for (lbl, val, col) in vram_items {
        c.rounded_rect_fill(lx.round() as u32, (leg_cy - 3.5).round() as u32, 7, 7, 1.5, col, 1.0);
        let e1 = c.txt_mid(lx + 11.0, leg_cy, Weight::SemiBold, 9, DIM, lbl);
        c.txt_tabular_mid(e1 + 4.0, leg_cy, Weight::Medium, 10, MUTED, &val);
        lx += 102.0;
    }

    // Hairline divider
    c.rect(1, 288, ADV_W - 2, 1, DIVIDER);

    // -----------------------------------------------------------------------
    // Section 3: CPU & System Memory
    // -----------------------------------------------------------------------
    let cpu_cy = 306.0;
    c.txt_tracked_mid(16.0, cpu_cy, Weight::SemiBold, 9, 0.8, DIM, "CPU");
    c.txt_mid(46.0, cpu_cy, Weight::SemiBold, 12, WHITE, &trunc(&s.cpu_name, 38));
    c.txt_right_tabular_mid(
        (ADV_W - 16) as f32,
        cpu_cy,
        Weight::SemiBold,
        12,
        load_color(s.cpu_pct),
        &format!("{:.0}%", s.cpu_pct),
    );

    // Smoothly animated per-core bars (semantic Green -> Yellow -> Orange -> Red!)
    let core_slice = if anim.cores_pct.len() == s.cores_pct.len() && !anim.cores_pct.is_empty() {
        &anim.cores_pct
    } else {
        &s.cores_pct
    };
    let cores = core_slice.len().clamp(1, 32);
    let area_x = 16u32;
    let area_w = ADV_W - 32;
    let gap = 3.0f32;
    let pitch = (area_w as f32 + gap) / cores as f32;
    let bh = 22u32;
    let by = 321u32;
    for (i, &pct) in core_slice.iter().take(cores).enumerate() {
        let bx0 = (area_x as f32 + i as f32 * pitch).round() as u32;
        let bx1 = if i + 1 == cores {
            area_x + area_w
        } else {
            (area_x as f32 + (i as f32 + 1.0) * pitch - gap).round() as u32
        };
        let cw = bx1.saturating_sub(bx0).max(3);
        c.rounded_rect_fill(bx0, by, cw, bh, 2.0, TRACK, 1.0);
        let fh = ((pct / 100.0) * bh as f32).round() as u32;
        if fh > 0 {
            let fh = fh.min(bh);
            let col = load_color(pct);
            c.rounded_rect_fill(bx0, by + bh - fh, cw, fh, 2.0, col, 0.90);
        }
    }

    // Memory readout row
    let mem_cy = 359.0;
    let sys_ram_pct = ((s.sys_ram_used_gb / s.sys_ram_total_gb.max(1.0)) * 100.0) as f32;
    c.txt_tracked_mid(16.0, mem_cy, Weight::SemiBold, 9, 0.8, DIM, "MEM");
    let e_proc = c.txt_tabular_mid(46.0, mem_cy, Weight::SemiBold, 10, WHITE, &format!("{:.1} GiB", s.proc_ram_gb));
    let e_tag = c.txt_mid(e_proc + 5.0, mem_cy, Weight::Regular, 10, DIM, "proc  ·  sys");
    let e_sys = c.txt_tabular_mid(
        e_tag + 5.0,
        mem_cy,
        Weight::SemiBold,
        10,
        load_color(sys_ram_pct),
        &format!("{:.1}/{:.1} GiB", s.sys_ram_used_gb, s.sys_ram_total_gb),
    );
    let _ = e_sys;
    c.txt_right_tabular_mid((ADV_W - 16) as f32, mem_cy, Weight::Medium, 10, DIM, &format!("CMT {:.1} GiB", s.sys_commit_gb));

    // Hairline divider
    c.rect(1, 376, ADV_W - 2, 1, DIVIDER);

    // -----------------------------------------------------------------------
    // Section 4: Translator Pipeline Footer (clean 4-column inline strip)
    // -----------------------------------------------------------------------
    let tear_on = crate::live_controls::tearing_enabled();
    let clamp_on = crate::draw::live_indirect_clamp();
    let drop_col = if s.dropped == 0 {
        WHITE
    } else if s.dropped < 200 {
        YELLOW
    } else {
        ORANGE
    };
    let foot_cols = [
        (16u32, "DRAWS / DROP", format!("{} / {}", s.draws, s.dropped), drop_col),
        (146u32, "IN-PLACE", format!("{} rgn · {}M", s.inplace_regions, s.inplace_mb), GREEN),
        (284u32, "BARRIERS", format!("{:.0} / frame", s.coalesced_barriers), WHITE),
    ];
    for (fx, lbl, val, col) in foot_cols {
        if fx > 16 {
            c.rect(fx - 12, 389, 1, 28, DIVIDER);
        }
        c.txt_tracked_mid(fx as f32, 395.0, Weight::SemiBold, 8, 0.7, DIM, lbl);
        c.txt_tabular_mid(fx as f32, 411.0, Weight::SemiBold, 11, col, &val);
    }
    // Clean inline runtime status indicators (no neon pill stack)
    c.rect(390, 389, 1, 28, DIVIDER);
    c.txt_tracked_mid(402.0, 395.0, Weight::SemiBold, 8, 0.7, DIM, "RUNTIME");
    let tear_col = if tear_on { GREEN } else { DIM };
    c.circle_aa(405.5, 411.0, 2.5, tear_col, 1.0);
    c.txt_mid(412.0, 411.0, Weight::SemiBold, 10, if tear_on { WHITE } else { MUTED }, if tear_on { "TEAR" } else { "VSYNC" });
    let clamp_col = if clamp_on { GREEN } else { RED };
    c.circle_aa(466.5, 411.0, 2.5, clamp_col, 1.0);
    c.txt_mid(473.0, 411.0, Weight::SemiBold, 10, if clamp_on { WHITE } else { RED }, if clamp_on { "CLAMP" } else { "OFF" });

    c
}

/// GPU upload ring + card copy target for a single overlay surface.
struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    w: u32,
    h: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    uploaded: bool,
}

// SAFETY: free-threaded resources updated only under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32, (logical_w, logical_h): (u32, u32)) -> Option<Buffers> {
        let w = logical_w * scale;
        let h = logical_h * scale;
        let pitch = (w * bpp(format)? as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(h);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain committed default buffer creation.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        Some(Buffers { format, scale, w, h, pitch, uploads, card: card?, turn: 0, fresh: false, uploaded: false })
    }

    fn write(&mut self, canvas: &Canvas) {
        let picture = canvas.pack(self.scale, self.format, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: mapped upload buffer sized for `picture.len()`, card uses previous turn slots.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }

    unsafe fn record_copy(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (dst_x, dst_y): (u32, u32),
        (win_w, win_h): (u32, u32),
    ) {
        if dst_x >= win_w || dst_y >= win_h {
            return;
        }
        unsafe {
            if std::mem::take(&mut self.fresh) {
                if self.uploaded {
                    list.ResourceBarrier(&[transition(
                        &self.card,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                list.CopyResource(&self.card, &self.uploads[self.turn].0);
                list.ResourceBarrier(&[transition(
                    &self.card,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                self.uploaded = true;
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: self.format,
                            Width: self.w,
                            Height: self.h,
                            Depth: 1,
                            RowPitch: self.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: self.w.min(win_w - dst_x),
                bottom: self.h.min(win_h - dst_y),
                back: 1,
            };
            if part.right > 0 && part.bottom > 0 {
                list.CopyTextureRegion(&to, dst_x, dst_y, 0, &from, Some(&part));
            }
        }
    }
}

/// Persistent full-screen static matte charcoal backdrop texture (`COPY_SOURCE`).
struct BenchBg {
    format: DXGI_FORMAT,
    w: u32,
    h: u32,
    row_pitch: u32,
    upload: ID3D12Resource,
    tex: ID3D12Resource,
    uploaded: bool,
}

// SAFETY: free-threaded D3D12 resources touched only under the presenter's lock.
unsafe impl Send for BenchBg {}

impl BenchBg {
    fn new(host: &Host, format: DXGI_FORMAT, w: u32, h: u32) -> Option<Self> {
        let px_bytes = bpp(format)?;
        let row_pitch = (w * px_bytes as u32).next_multiple_of(256);
        let bytes = u64::from(row_pitch) * u64::from(h);
        let (upload, mapped) = host.upload_buffer(bytes)?;
        let mut px = [0u8; 8];
        let row_stride = row_pitch as usize;
        let mut row_buf = vec![0u8; row_stride];
        let denom = (h.saturating_sub(1)).max(1) as f32;
        for y in 0..h {
            let t = y as f32 / denom;
            let lift = (1.0 - (t - 0.5).abs() * 2.0).clamp(0.0, 1.0);
            // Deep obsidian charcoal (#050608 edges -> #08090B center, visibly darker than #101216 cards)
            let r = (5.0 + lift * 3.0).round() as u8;
            let g = (6.0 + lift * 3.0).round() as u8;
            let b = (8.0 + lift * 3.0).round() as u8;
            encode(format, [r, g, b], &mut px[..px_bytes]);
            for x in 0..(w as usize) {
                let off = x * px_bytes;
                row_buf[off..off + px_bytes].copy_from_slice(&px[..px_bytes]);
            }
            // SAFETY: mapped upload buffer has `row_stride * h` valid bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row_buf.as_ptr(),
                    mapped.add((y as usize) * row_stride),
                    row_stride,
                );
            }
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: plain committed default 2D texture in COPY_DEST initial state.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut tex,
                )
                .ok()?;
        }
        Some(Self {
            format,
            w,
            h,
            row_pitch,
            upload,
            tex: tex?,
            uploaded: false,
        })
    }

    unsafe fn record_fill(&mut self, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource) {
        unsafe {
            if !self.uploaded {
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: self.format,
                                Width: self.w,
                                Height: self.h,
                                Depth: 1,
                                RowPitch: self.row_pitch,
                            },
                        },
                    },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.ResourceBarrier(&[transition(
                    &self.tex,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                self.uploaded = true;
            }
            list.CopyResource(back, &self.tex);
        }
    }
}

/// Presenter HUD & interactive Vesper control menu controller.
pub(super) struct Panel {
    since: Instant,
    started: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    before: Counters,
    history: VecDeque<f32>,
    cpu: CpuMeter,
    last_size: (u32, u32),
    snap: Option<Snapshot>,
    settings: HudSettings,
    hud_anim: HudAnim,
    menu: MenuState,
    was_active_gameplay: bool,
    hud_dirty: bool,
    menu_dirty: bool,
    hud_buffers: Option<Buffers>,
    menu_buffers: Option<Buffers>,
    bench_bg: Option<BenchBg>,
    bench_card: Option<Buffers>,
    bench_last_paint: Instant,
    play_load_card: Option<Buffers>,
    play_load_last_paint: Instant,
    stream_diag_card: Option<Buffers>,
    stream_diag_last_paint: Instant,
    stream_rate_bytes: u64,
    stream_rate_reads: u64,
    stream_rate_at: Instant,
    stream_mb_per_sec: f64,
    stream_reads_per_sec: f64,
    loading_audio_muted: bool,
    last_audio_enforce: Instant,
    loading_peek: bool,
    hud_failed: bool,
    menu_failed: bool,
    bench_failed: bool,
    stream_diag_failed: bool,
}

impl Drop for Panel {
    fn drop(&mut self) {
        if self.loading_audio_muted {
            set_process_audio_muted(false);
            self.loading_audio_muted = false;
        }
    }
}

impl Panel {
    pub(super) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            started: now,
            frames: 0,
            last: now,
            worst: 0.0,
            before: Counters::default(),
            history: VecDeque::with_capacity(HISTORY),
            cpu: CpuMeter::default(),
            last_size: (1920, 1080),
            snap: None,
            settings: HudSettings::default(),
            hud_anim: HudAnim::new(now),
            menu: MenuState::new(),
            was_active_gameplay: false,
            hud_dirty: false,
            menu_dirty: false,
            hud_buffers: None,
            menu_buffers: None,
            bench_bg: None,
            bench_card: None,
            bench_last_paint: now - Duration::from_secs(1),
            play_load_card: None,
            play_load_last_paint: now - Duration::from_secs(1),
            stream_diag_card: None,
            stream_diag_last_paint: now - Duration::from_secs(1),
            stream_rate_bytes: 0,
            stream_rate_reads: 0,
            stream_rate_at: now,
            stream_mb_per_sec: 0.0,
            stream_reads_per_sec: 0.0,
            loading_audio_muted: false,
            last_audio_enforce: now - Duration::from_secs(1),
            loading_peek: false,
            hud_failed: false,
            menu_failed: false,
            bench_failed: false,
            stream_diag_failed: false,
        }
    }

    fn update_stream_rates(&mut self, bytes_read: u64, reads_done: u64) {
        let rate_dt = self.stream_rate_at.elapsed().as_secs_f64();
        if rate_dt >= 0.45 {
            let delta_bytes = bytes_read.saturating_sub(self.stream_rate_bytes);
            let delta_reads = reads_done.saturating_sub(self.stream_rate_reads);
            let instant_mbs = (delta_bytes as f64) / (1024.0 * 1024.0) / rate_dt;
            let instant_rps = (delta_reads as f64) / rate_dt;
            self.stream_mb_per_sec = if delta_bytes == 0 && self.stream_mb_per_sec < 0.25 {
                0.0
            } else if self.stream_mb_per_sec < 0.5 {
                instant_mbs
            } else {
                self.stream_mb_per_sec * 0.55 + instant_mbs * 0.45
            };
            self.stream_reads_per_sec = if delta_reads == 0 && self.stream_reads_per_sec < 0.5 {
                0.0
            } else if self.stream_reads_per_sec < 1.0 {
                instant_rps
            } else {
                self.stream_reads_per_sec * 0.55 + instant_rps * 0.45
            };
            self.stream_rate_bytes = bytes_read;
            self.stream_rate_reads = reads_done;
            self.stream_rate_at = Instant::now();
        }
    }

    pub(super) fn frame(&mut self, hwnd: isize, line: bool) {
        if f3_pressed() {
            if super::telemetry::play_loading_active() {
                self.loading_peek = !self.loading_peek;
                super::telemetry::set_play_loading_peeked(self.loading_peek);
            } else {
                self.settings.mode = match self.settings.mode {
                    HudMode::Off => HudMode::Basic,
                    HudMode::Basic => HudMode::Advanced,
                    HudMode::Advanced => HudMode::Off,
                };
                self.hud_dirty = true;
            }
        }
        let scale = self.settings.effective_scale(self.last_size.1);
        if self.menu.poll(hwnd, self.last_size, scale, &mut self.settings) {
            self.menu_dirty = true;
            self.hud_dirty = true;
        }

        let need_sample = self.settings.mode != HudMode::Off || self.menu.open;
        if !need_sample {
            self.frames = 0;
            return;
        }

        let now = Instant::now();
        if self.settings.mode != HudMode::Off
            && let Some(snap) = self.snap.as_ref()
            && self.hud_anim.step(now, snap)
        {
            self.hud_dirty = true;
        }

        let active = super::telemetry::in_active_gameplay();
        if !active {
            if self.was_active_gameplay {
                let trim = (super::telemetry::MENU_PAUSE_STREAK_MIN as usize)
                    .saturating_sub(1)
                    .min(self.history.len());
                self.history.truncate(self.history.len() - trim);
                self.hud_dirty = true;
            }
            self.was_active_gameplay = false;
            (self.since, self.last, self.frames, self.worst, self.before) =
                (now, now, 0, 0.0, Counters::now());
            return;
        }
        if !self.was_active_gameplay {
            self.was_active_gameplay = true;
            (self.since, self.last, self.frames, self.worst, self.before) =
                (now, now, 0, 0.0, Counters::now());
            self.cpu.sample();
            return;
        }

        let dt_ms = (now - self.last).as_secs_f64() * 1e3;
        if self.frames == 0 && now - self.last > 4 * EVERY {
            (self.since, self.last, self.worst, self.before) = (now, now, 0.0, Counters::now());
            self.frames = 0;
            self.cpu.sample();
        } else {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back(dt_ms as f32);
            self.worst = self.worst.max(dt_ms);
            self.last = now;
        }
        self.frames += 1;

        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        self.cpu.sample();
        let frames = f64::from(self.frames);
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;

        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let fps = 1e3 / ms.max(0.001);
        let idle = (c[1] / 1e3).min(ms);
        let gpu_ms = (ms - idle).max(0.0);
        let gpu_pct = ((gpu_ms / ms.max(0.001)) * 100.0).clamp(0.0, 100.0).round() as u32;
        let submit_ms = c[0] / 1e3;

        let low1_fps = if !self.history.is_empty() {
            let mut sorted: Vec<f32> = self.history.iter().copied().collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let idx = (sorted.len() * 99 / 100).min(sorted.len() - 1);
            1e3 / f64::from(sorted[idx]).max(0.001)
        } else {
            fps
        };

        let private = process_private_bytes();
        let [local, shared] = host.sample_video_memory();
        let all_tex = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
        let filled_tex = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let rt_bytes = all_tex.saturating_sub(filled_tex);
        let pool_bytes = crate::pool::memory()[0] << 20;
        let tex_bytes = filled_tex.max(pool_bytes) + crate::tiles::given_total();
        let [buf_bytes, bvh_bytes] = crate::shadow::vram_breakdown();
        let known = rt_bytes + tex_bytes + buf_bytes + bvh_bytes;
        let other = local.map(|s| s.CurrentUsage.saturating_sub(known));
        let (sys_used, sys_total, sys_commit, _) = system_memory();
        let (gpu_name, dedicated) = gpu_info(host);
        let (inplace_regions, inplace_mb) = crate::port::live_stats();

        self.snap = Some(Snapshot {
            fps,
            frame_ms: ms,
            gpu_ms,
            gpu_pct,
            submit_ms,
            low1_fps,
            max_ms: self.worst,
            draws: c[10].round() as u64,
            dropped: c[8].round() as u64,
            width: self.last_size.0,
            height: self.last_size.1,
            gpu_name,
            vram_local: local.map(|s| (s.CurrentUsage, s.Budget)),
            vram_dedicated: dedicated,
            vram_shared: shared.map(|s| s.CurrentUsage),
            vram_rt_gb: gib(rt_bytes),
            vram_tex_gb: gib(tex_bytes),
            vram_buf_gb: gib(buf_bytes),
            vram_bvh_gb: gib(bvh_bytes),
            vram_other: other,
            cpu_name: cpu_name().to_owned(),
            cpu_pct: self.cpu.total_pct,
            cores_pct: self.cpu.cores_pct.clone(),
            proc_ram_gb: gib(private),
            sys_ram_used_gb: gib(sys_used),
            sys_ram_total_gb: gib(sys_total),
            sys_commit_gb: gib(sys_commit),
            inplace_regions,
            inplace_mb,
            coalesced_barriers: super::rec::last_coalesced(),
            history_ms: self.history.iter().copied().collect(),
        });
        self.hud_dirty = true;
        if self.menu.open {
            self.menu_dirty = true;
        }
        (self.since, self.frames, self.worst) = (now, 0, 0.0);
    }

    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        self.last_size = (width, height);
        let scale = self.settings.effective_scale(height);

        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();

        let bench_loading = super::telemetry::bench_loading_active();
        let play_mode = super::telemetry::play_loading_mode();
        let play_fullscreen =
            play_mode == super::telemetry::PlayLoadingMode::FullScreen && !self.loading_peek;
        let play_corner =
            play_mode == super::telemetry::PlayLoadingMode::Corner && !self.loading_peek;
        let any_fullscreen_loading = (bench_loading || play_fullscreen) && !self.bench_failed;

        // Silence background game audio ONLY while an opaque full-screen Vesper
        // loading cover is active; re-check every 250ms to catch late XAudio2
        // session creation, and unconditionally restore full audio once cleared.
        if any_fullscreen_loading {
            if !self.loading_audio_muted
                || self.last_audio_enforce.elapsed() >= Duration::from_millis(250)
            {
                set_process_audio_muted(true);
                self.loading_audio_muted = true;
                self.last_audio_enforce = Instant::now();
            }
        } else if self.loading_audio_muted {
            set_process_audio_muted(false);
            self.loading_audio_muted = false;
        }

        // 0. Full-screen opaque Vesper loading screen (Benchmark or Skip-Intro Play)
        if any_fullscreen_loading && !self.bench_failed {
            if self
                .bench_bg
                .as_ref()
                .is_none_or(|bg| (bg.format, bg.w, bg.h) != (format, width, height))
            {
                std::mem::forget(self.bench_bg.take());
                self.bench_bg = BenchBg::new(host, format, width, height);
            }
            if bench_loading {
                if self
                    .bench_card
                    .as_ref()
                    .is_none_or(|b| (b.format, b.scale) != (format, scale))
                {
                    std::mem::forget(self.bench_card.take());
                    self.bench_card = Buffers::new(host, format, scale, (BENCH_CARD_W, BENCH_CARD_H));
                    self.bench_last_paint = Instant::now() - Duration::from_secs(1);
                }
                if let (Some(bg), Some(card)) = (&mut self.bench_bg, &mut self.bench_card) {
                    // SAFETY: open copy list, backbuffer in COPY_DEST, bg.tex in COPY_SOURCE.
                    unsafe { bg.record_fill(&list.list, back) };
                    if self.bench_last_paint.elapsed() >= ANIM_INTERVAL {
                        self.bench_last_paint = Instant::now();
                        let (snum, stotal, title, detail, pct, elapsed, _ver) =
                            super::telemetry::bench_status_snapshot();
                        let free_mb = super::telemetry::sample_os_health()
                            .map(|h| h.phys_free_mb)
                            .unwrap_or(0);
                        let canvas = paint_bench_loading(
                            snum,
                            stotal,
                            &title,
                            &detail,
                            pct,
                            elapsed,
                            free_mb,
                            self.started.elapsed().as_secs_f32(),
                        );
                        card.write(&canvas);
                    }
                    let dst_x = width.saturating_sub(card.w) / 2;
                    let dst_y = height.saturating_sub(card.h) / 2;
                    // SAFETY: open copy list with valid backbuffer and card buffer.
                    unsafe { card.record_copy(&list.list, back, (dst_x, dst_y), (width, height)) };
                    return;
                } else {
                    self.bench_failed = true;
                }
            } else if play_fullscreen {
                if self.play_load_card.as_ref().is_none_or(|b| {
                    (b.format, b.scale, b.w, b.h)
                        != (format, scale, PLAY_LOAD_W * scale, PLAY_LOAD_H * scale)
                }) {
                    std::mem::forget(self.play_load_card.take());
                    self.play_load_card =
                        Buffers::new(host, format, scale, (PLAY_LOAD_W, PLAY_LOAD_H));
                    self.play_load_last_paint = Instant::now() - Duration::from_secs(1);
                }
                if let (Some(bg), Some(card)) = (&mut self.bench_bg, &mut self.play_load_card) {
                    // SAFETY: open copy list, backbuffer in COPY_DEST, bg.tex in COPY_SOURCE.
                    unsafe { bg.record_fill(&list.list, back) };
                    let need_paint = self.play_load_last_paint.elapsed() >= ANIM_INTERVAL;
                    let card_w = card.w;
                    let card_h = card.h;
                    if need_paint {
                        self.play_load_last_paint = Instant::now();
                        let snap = super::telemetry::loading_telemetry_snapshot();
                        self.update_stream_rates(snap.bytes_read, snap.reads_done);
                        let [local, _] = host.sample_video_memory();
                        let (vram_used_gb, vram_budget_gb) = local
                            .map(|s| (gib(s.CurrentUsage), gib(s.Budget)))
                            .unwrap_or((0.0, 0.0));
                        let proc_ram_gb = gib(process_private_bytes());
                        let view = PlayLoadView {
                            snap: &snap,
                            mb_per_sec: self.stream_mb_per_sec,
                            vram_used_gb,
                            vram_budget_gb,
                            proc_ram_gb,
                            shimmer_phase: self.started.elapsed().as_secs_f32(),
                        };
                        let canvas = paint_play_loading(&view);
                        if let Some(card) = &mut self.play_load_card {
                            card.write(&canvas);
                        }
                    }
                    if let Some(card) = &mut self.play_load_card {
                        let dst_x = width.saturating_sub(card_w) / 2;
                        let dst_y = height.saturating_sub(card_h) / 2;
                        // SAFETY: open copy list with valid backbuffer and card buffer.
                        unsafe {
                            card.record_copy(&list.list, back, (dst_x, dst_y), (width, height))
                        };
                    }

                    // Allow `~` Vesper Control Center to open cleanly even during loading.
                    if self.menu.open && !self.menu_failed {
                        if self
                            .menu_buffers
                            .as_ref()
                            .is_none_or(|b| (b.format, b.scale) != (format, scale))
                        {
                            std::mem::forget(self.menu_buffers.take());
                            self.menu_buffers = Buffers::new(host, format, scale, (MENU_W, MENU_H));
                            self.menu_failed = self.menu_buffers.is_none();
                            self.menu_dirty = true;
                        }
                        if let Some(buf) = &mut self.menu_buffers {
                            if std::mem::take(&mut self.menu_dirty) {
                                let canvas = paint_menu(&self.menu, &self.settings, self.snap.as_ref());
                                buf.write(&canvas);
                            }
                            let origin = menu_origin((width, height), scale, self.menu.open_offset_y());
                            // SAFETY: open copy list with valid backbuffer and menu buffer.
                            unsafe { buf.record_copy(&list.list, back, origin, (width, height)) };
                        }
                    }
                    return;
                } else {
                    self.bench_failed = true;
                }
            }
        }

        let margin = 16 * scale;
        let mut primary_corner_h: u32 = 0;

        // 0b. Compact corner streaming widget when stock intro/slideshows stay visible
        if play_corner && !self.bench_failed {
            if self.play_load_card.as_ref().is_none_or(|b| {
                (b.format, b.scale, b.w, b.h)
                    != (format, scale, PLAY_CORNER_W * scale, PLAY_CORNER_H * scale)
            }) {
                std::mem::forget(self.play_load_card.take());
                self.play_load_card =
                    Buffers::new(host, format, scale, (PLAY_CORNER_W, PLAY_CORNER_H));
                self.play_load_last_paint = Instant::now() - Duration::from_secs(1);
            }
            if self.play_load_card.is_some() {
                if self.play_load_last_paint.elapsed() >= ANIM_INTERVAL {
                    self.play_load_last_paint = Instant::now();
                    let snap = super::telemetry::loading_telemetry_snapshot();
                    self.update_stream_rates(snap.bytes_read, snap.reads_done);
                    let [local, _] = host.sample_video_memory();
                    let (vram_used_gb, vram_budget_gb) = local
                        .map(|s| (gib(s.CurrentUsage), gib(s.Budget)))
                        .unwrap_or((0.0, 0.0));
                    let proc_ram_gb = gib(process_private_bytes());
                    let view = PlayLoadView {
                        snap: &snap,
                        mb_per_sec: self.stream_mb_per_sec,
                        vram_used_gb,
                        vram_budget_gb,
                        proc_ram_gb,
                        shimmer_phase: self.started.elapsed().as_secs_f32(),
                    };
                    let canvas = paint_play_loading_corner(&view);
                    if let Some(card) = &mut self.play_load_card {
                        card.write(&canvas);
                    }
                }
                if let Some(card) = &mut self.play_load_card {
                    let dst_x = match self.settings.corner {
                        HudCorner::TopLeft | HudCorner::BottomLeft => margin,
                        HudCorner::TopRight | HudCorner::BottomRight => {
                            width.saturating_sub(card.w + margin)
                        }
                    };
                    let dst_y = match self.settings.corner {
                        HudCorner::TopLeft | HudCorner::TopRight => margin,
                        HudCorner::BottomLeft | HudCorner::BottomRight => {
                            height.saturating_sub(card.h + margin)
                        }
                    };
                    // SAFETY: open copy list with valid backbuffer and card buffer.
                    unsafe { card.record_copy(&list.list, back, (dst_x, dst_y), (width, height)) };
                    primary_corner_h = card.h;
                }
            }
        }

        // 1. HUD overlay
        if self.settings.mode != HudMode::Off
            && !self.hud_failed
            && let Some(snap) = self.snap.as_ref()
        {
            let dims = self.settings.dims();
            if self.hud_buffers.as_ref().is_none_or(|b| {
                (b.format, b.scale, b.w, b.h) != (format, scale, dims.0 * scale, dims.1 * scale)
            }) {
                std::mem::forget(self.hud_buffers.take());
                self.hud_buffers = Buffers::new(host, format, scale, dims);
                self.hud_failed = self.hud_buffers.is_none();
                self.hud_dirty = true;
            }
            if let Some(buf) = &mut self.hud_buffers {
                if std::mem::take(&mut self.hud_dirty) {
                    let canvas = match self.settings.mode {
                        HudMode::Advanced => paint_advanced_hud(snap, &self.settings, &self.hud_anim),
                        HudMode::Basic | HudMode::Off => paint_basic_hud(snap, &self.settings, &self.hud_anim),
                    };
                    buf.write(&canvas);
                }
                let dst_x = match self.settings.corner {
                    HudCorner::TopLeft | HudCorner::BottomLeft => margin,
                    HudCorner::TopRight | HudCorner::BottomRight => width.saturating_sub(buf.w + margin),
                };
                let dst_y = match self.settings.corner {
                    HudCorner::TopLeft | HudCorner::TopRight => margin,
                    HudCorner::BottomLeft | HudCorner::BottomRight => height.saturating_sub(buf.h + margin),
                };
                // SAFETY: open copy list with valid backbuffer and card buffer.
                unsafe { buf.record_copy(&list.list, back, (dst_x, dst_y), (width, height)) };
                primary_corner_h = primary_corner_h.max(buf.h);
            }
        }

        // 1b. Live DirectStorage & texture streaming diagnostics feed (toggleable in `~` Overlay)
        if super::telemetry::stream_diag_enabled() && !self.stream_diag_failed {
            if self.stream_diag_card.as_ref().is_none_or(|b| {
                (b.format, b.scale, b.w, b.h)
                    != (format, scale, STREAM_DIAG_W * scale, STREAM_DIAG_H * scale)
            }) {
                std::mem::forget(self.stream_diag_card.take());
                self.stream_diag_card =
                    Buffers::new(host, format, scale, (STREAM_DIAG_W, STREAM_DIAG_H));
                self.stream_diag_failed = self.stream_diag_card.is_none();
                self.stream_diag_last_paint = Instant::now() - Duration::from_secs(1);
            }
            if self.stream_diag_card.is_some() {
                if self.stream_diag_last_paint.elapsed() >= Duration::from_millis(125) {
                    let now = Instant::now();
                    self.stream_diag_last_paint = now;
                    let snap = super::telemetry::loading_telemetry_snapshot();
                    self.update_stream_rates(snap.bytes_read, snap.reads_done);
                    let archives = super::telemetry::recent_stream_archives(5);
                    let (tex_queued, tex_dropped) = super::telemetry::bench_texture_queue();
                    let view = StreamDiagView {
                        snap: &snap,
                        archives: &archives,
                        mb_per_sec: self.stream_mb_per_sec,
                        reads_per_sec: self.stream_reads_per_sec,
                        tex_queued,
                        tex_dropped,
                        now,
                        shimmer_phase: self.started.elapsed().as_secs_f32(),
                    };
                    let canvas = paint_stream_diag(&view);
                    if let Some(card) = &mut self.stream_diag_card {
                        card.write(&canvas);
                    }
                }
                if let Some(card) = &mut self.stream_diag_card {
                    let gap = 10 * scale;
                    let stack_h = if primary_corner_h > 0 {
                        primary_corner_h + gap
                    } else {
                        0
                    };
                    let fits_stacked = margin + stack_h + card.h + margin <= height;
                    let (dst_x, dst_y) = if fits_stacked {
                        let x = match self.settings.corner {
                            HudCorner::TopLeft | HudCorner::BottomLeft => margin,
                            HudCorner::TopRight | HudCorner::BottomRight => {
                                width.saturating_sub(card.w + margin)
                            }
                        };
                        let y = match self.settings.corner {
                            HudCorner::TopLeft | HudCorner::TopRight => margin + stack_h,
                            HudCorner::BottomLeft | HudCorner::BottomRight => {
                                height.saturating_sub(margin + stack_h + card.h)
                            }
                        };
                        (x, y)
                    } else {
                        // If tall Advanced HUD leaves no vertical room, dock in the opposite corner.
                        let x = match self.settings.corner {
                            HudCorner::TopLeft | HudCorner::BottomLeft => {
                                width.saturating_sub(card.w + margin)
                            }
                            HudCorner::TopRight | HudCorner::BottomRight => margin,
                        };
                        let y = match self.settings.corner {
                            HudCorner::TopLeft | HudCorner::TopRight => margin,
                            HudCorner::BottomLeft | HudCorner::BottomRight => {
                                height.saturating_sub(card.h + margin)
                            }
                        };
                        (x, y)
                    };
                    // SAFETY: open copy list with valid backbuffer and streaming card buffer.
                    unsafe { card.record_copy(&list.list, back, (dst_x, dst_y), (width, height)) };
                }
            }
        }

        // 2. Centered Vesper menu (zero GPU uploads when closed)
        if self.menu.open && !self.menu_failed {
            if self.menu_buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
                std::mem::forget(self.menu_buffers.take());
                self.menu_buffers = Buffers::new(host, format, scale, (MENU_W, MENU_H));
                self.menu_failed = self.menu_buffers.is_none();
                self.menu_dirty = true;
            }
            if let Some(buf) = &mut self.menu_buffers {
                if std::mem::take(&mut self.menu_dirty) {
                    let canvas = paint_menu(&self.menu, &self.settings, self.snap.as_ref());
                    buf.write(&canvas);
                }
                let origin = menu_origin((width, height), scale, self.menu.open_offset_y());
                // SAFETY: open copy list with valid backbuffer and card buffer.
                unsafe { buf.record_copy(&list.list, back, origin, (width, height)) };
            }
        }
    }
}

fn busy_pct((pi, pt): (i64, i64), (ni, nt): (i64, i64)) -> f32 {
    let span = nt - pt;
    if span <= 0 {
        return 0.0;
    }
    let di = (ni - pi).clamp(0, span) as f32;
    ((1.0 - di / span as f32) * 100.0).clamp(0.0, 100.0)
}

#[cfg(test)]
mod tests {
    use super::draw2d::encode;
    use super::font::glyph;
    use super::*;

    fn sample_snapshot() -> Snapshot {
        Snapshot {
            fps: 22.8,
            frame_ms: 43.9,
            gpu_ms: 34.2,
            gpu_pct: 78,
            submit_ms: 19.8,
            low1_fps: 15.2,
            max_ms: 68.4,
            draws: 3984,
            dropped: 435,
            width: 1920,
            height: 1080,
            gpu_name: "AMD Radeon RX 9070 XT".into(),
            vram_local: Some((10_800 << 20, 14_023 << 20)),
            vram_dedicated: Some(16 << 30),
            vram_shared: Some(8 << 30),
            vram_rt_gb: 2.8,
            vram_tex_gb: 3.5,
            vram_buf_gb: 1.2,
            vram_bvh_gb: 0.8,
            vram_other: Some(2_200 << 20),
            cpu_name: "AMD Ryzen 7 5800X3D".into(),
            cpu_pct: 36.0,
            cores_pct: vec![
                78.0, 42.0, 91.0, 24.0, 64.0, 35.0, 18.0, 52.0, 88.0, 44.0, 29.0, 61.0, 33.0, 49.0, 22.0, 15.0,
            ],
            proc_ram_gb: 26.8,
            sys_ram_used_gb: 24.9,
            sys_ram_total_gb: 31.9,
            sys_commit_gb: 30.2,
            inplace_regions: 22,
            inplace_mb: 348,
            coalesced_barriers: 119.0,
            history_ms: (0..90)
                .map(|i| 40.0 + ((i as f32 * 0.23).sin() * 8.0) + if i == 62 { 24.0 } else { 0.0 })
                .collect(),
        }
    }

    fn write_png(path: &std::path::Path, canvas: &Canvas) {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
                }
            }
            !crc
        }
        fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(payload);
            let mut buf = Vec::with_capacity(4 + payload.len());
            buf.extend_from_slice(tag);
            buf.extend_from_slice(payload);
            out.extend_from_slice(&crc32(&buf).to_be_bytes());
        }
        let w = canvas.w as u32;
        let h = canvas.h as u32;
        let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
        for y in 0..canvas.h {
            raw.push(0);
            for x in 0..canvas.w {
                raw.extend_from_slice(&canvas.rgb[y * canvas.w + x]);
            }
        }
        let mut z = vec![0x78u8, 0x01];
        for (i, blk) in raw.chunks(65535).enumerate() {
            let last = (i + 1) * 65535 >= raw.len();
            z.push(u8::from(last));
            let len = blk.len() as u16;
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&(!len).to_le_bytes());
            z.extend_from_slice(blk);
        }
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in &raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

        let mut png = Vec::from(*b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        chunk(&mut png, b"IHDR", &ihdr);
        chunk(&mut png, b"IDAT", &z);
        chunk(&mut png, b"IEND", &[]);
        std::fs::write(path, png).unwrap();
    }

    #[test]
    fn characters_differ() {
        let used: Vec<u8> = (b'0'..=b'9')
            .chain(b'A'..=b'Z')
            .chain(b'a'..=b'z')
            .chain(*b".,/-+|%:()[]~!<>=_*& ")
            .collect();
        for (i, a) in used.iter().enumerate() {
            assert_ne!(glyph(*a), glyph(b'#'), "{} has a picture", *a as char);
            assert!(glyph(*a).iter().all(|row| row >> font::GLYPH.0 == 0));
            for b in &used[i + 1..] {
                assert_ne!(glyph(*a), glyph(*b), "{} {}", *a as char, *b as char);
            }
        }
    }

    #[test]
    fn video_memory_keeps_budget_capacity_and_usage_distinct() {
        let lines = video_memory_lines(Some((17 << 30, 16 << 30)), Some(24 << 30), Some(1 << 29));
        assert_eq!(lines, ["LOCAL 17.0 | BUDGET 16.0 GiB", "DED CAP 24.0 | SHARED 0.5 GiB"]);
    }

    #[test]
    fn missing_video_memory_samples_stay_unknown() {
        assert_eq!(
            video_memory_lines(None, Some(0), Some(0)),
            ["LOCAL N/A | BUDGET N/A GiB", "DED CAP 0.0 | SHARED 0.0 GiB"],
        );
        assert_eq!(
            video_memory_lines(Some((0, 1 << 30)), None, None),
            ["LOCAL 0.0 | BUDGET 1.0 GiB", "DED CAP N/A | SHARED N/A GiB"],
        );
    }

    #[test]
    fn hud_and_menu_surfaces_pack_cleanly() {
        let snap = sample_snapshot();
        let cfg = HudSettings::default();
        let anim = HudAnim::from_snapshot(&snap);
        let basic = paint_basic_hud(&snap, &cfg, &anim);
        let adv = paint_advanced_hud(&snap, &cfg, &anim);
        let bench = paint_bench_loading(
            2,
            4,
            "Warming City Pipelines",
            "Compiling D3D12 shader states & pre-staging scene textures...",
            68,
            19,
            14_280,
            0.38,
        );
        let load_snap = crate::host::telemetry::LoadingTelemetrySnapshot {
            bytes_read: (3_480u64) << 20,
            reads_done: 14_820,
            last_archive: "levels.rpf".to_owned(),
            elapsed_secs: 14,
            pipelines_loaded: 18_420,
            pipelines_made: 27,
            pipelines_early: 3_912,
            pipelines_early_target: 5_080,
            shaders_cached: 14_208,
            shaders_translated: 0,
        };
        let play_view = PlayLoadView {
            snap: &load_snap,
            mb_per_sec: 428.0,
            vram_used_gb: 6.4,
            vram_budget_gb: 15.8,
            proc_ram_gb: 18.2,
            shimmer_phase: 0.42,
        };
        let play_load = paint_play_loading(&play_view);
        let play_corner = paint_play_loading_corner(&play_view);
        let now = Instant::now();
        let sample_archives = [
            crate::host::telemetry::StreamArchiveEntry {
                archive: "levels.rpf".to_owned(),
                total_bytes: 1_940 << 20,
                last_bytes: 256 << 10,
                reads: 8_420,
                last_at: now - Duration::from_millis(200),
            },
            crate::host::telemetry::StreamArchiveEntry {
                archive: "x64w.rpf".to_owned(),
                total_bytes: 412 << 20,
                last_bytes: 64 << 10,
                reads: 2_310,
                last_at: now - Duration::from_millis(800),
            },
            crate::host::telemetry::StreamArchiveEntry {
                archive: "common.rpf".to_owned(),
                total_bytes: 128 << 20,
                last_bytes: 128 << 10,
                reads: 1_190,
                last_at: now - Duration::from_secs(3),
            },
            crate::host::telemetry::StreamArchiveEntry {
                archive: "audio_sfx.rpf".to_owned(),
                total_bytes: 41 << 20,
                last_bytes: 32 << 10,
                reads: 420,
                last_at: now - Duration::from_secs(8),
            },
        ];
        let stream_diag = paint_stream_diag(&StreamDiagView {
            snap: &load_snap,
            archives: &sample_archives,
            mb_per_sec: 142.0,
            reads_per_sec: 640.0,
            tex_queued: 12,
            tex_dropped: 0,
            now,
            shimmer_phase: 0.42,
        });
        let mut m = MenuState::new();
        m.open = true;
        m.snap_animations(&cfg);
        let menu_ov = paint_menu(&m, &cfg, Some(&snap));
        m.tab = menu::MenuTab::Lighting;
        m.snap_animations(&cfg);
        let menu_lt = paint_menu(&m, &cfg, Some(&snap));
        m.tab = menu::MenuTab::Pacing;
        m.snap_animations(&cfg);
        let menu_pc = paint_menu(&m, &cfg, Some(&snap));
        m.tab = menu::MenuTab::Lab;
        m.snap_animations(&cfg);
        let menu_lb = paint_menu(&m, &cfg, Some(&snap));

        for canvas in [
            &basic,
            &adv,
            &bench,
            &play_load,
            &play_corner,
            &stream_diag,
            &menu_ov,
            &menu_lt,
            &menu_pc,
            &menu_lb,
        ] {
            let pitch = (canvas.w as u32 * 4).next_multiple_of(256) as usize;
            let packed = canvas.pack(1, DXGI_FORMAT_R10G10B10A2_UNORM, pitch);
            assert_eq!(packed.len(), pitch * canvas.h);
            let mut corner = [0u8; 4];
            encode(DXGI_FORMAT_R10G10B10A2_UNORM, WELL_BG, &mut corner);
            assert_eq!(&packed[0..4], &corner);
        }

        if let Some(dir) = std::env::var_os("VESPER_DUMP_UI_PREVIEW") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            write_png(&dir.join("hud_basic.png"), &basic);
            write_png(&dir.join("hud_advanced.png"), &adv);
            write_png(&dir.join("bench_loading.png"), &bench);
            write_png(&dir.join("play_loading.png"), &play_load);
            write_png(&dir.join("play_loading_corner.png"), &play_corner);
            write_png(&dir.join("stream_diag.png"), &stream_diag);
            write_png(&dir.join("menu_overlay.png"), &menu_ov);
            write_png(&dir.join("menu_lighting.png"), &menu_lt);
            write_png(&dir.join("menu_pacing.png"), &menu_pc);
            write_png(&dir.join("menu_lab.png"), &menu_lb);
        }
    }

    #[test]
    fn counters_that_went_back_to_nothing_count_from_there() {
        let (mut a, mut b) = (Counters::default(), Counters::default());
        (a.0[0], b.0[0]) = (10, 30);
        (a.0[1], b.0[1]) = (50, 20);
        let c = b.since(a, 10.0);
        assert_eq!((c[0], c[1]), (2.0, 2.0));
    }
}

#[cfg(test)]
mod busy_tests {
    use super::busy_pct;

    #[test]
    fn busy_is_the_share_of_time_not_idle() {
        assert_eq!(busy_pct((0, 0), (25, 100)), 75.0);
        assert_eq!(busy_pct((0, 0), (100, 100)), 0.0);
    }

    #[test]
    fn counters_that_step_back_do_not_panic() {
        assert_eq!(busy_pct((10, 156_250), (10, 0)), 0.0);
        assert_eq!(busy_pct((500, 1_000), (400, 900)), 0.0);
        assert_eq!(busy_pct((500, 1_000), (400, 1_100)), 100.0);
    }
}
