//! Release-mode OS health logging, per-frame present-interval CSV recording,
//! and opt-in PIX CPU timeline markers for open-world driving triage.

use std::collections::VecDeque;
use std::ffi::CStr;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Instant;

/// Minimum per-frame draws sustained across `GAMEPLAY_STREAK_MIN` consecutive
/// presented frames to treat the session as active 3D gameplay rather than
/// boot logos, loading screens, or menus (which typically submit 3–40 draws).
const GAMEPLAY_DRAWS_MIN: u64 = 200;
const GAMEPLAY_STREAK_MIN: u32 = 20;
/// Confirmation streak after `CLoadingScreens::ms_Context` transitions from
/// non-zero back to `0` so the initial 3D texture-upload burst and fading tip
/// banner finish cleanly behind the Vesper loading overlay before handoff.
const GAMEPLAY_STREAK_AFTER_TITLE_LOAD_MIN: u32 = 20;
/// Consecutive low-draw frames required to treat the session as paused / in a menu.
pub(crate) const MENU_PAUSE_STREAK_MIN: u32 = 6;
/// Consecutive high-draw frames required to resume active 3D gameplay after a menu pause.
const GAMEPLAY_RESUME_STREAK_MIN: u32 = 6;

static PRESENTED_FRAMES: AtomicU64 = AtomicU64::new(0);
static LAST_DRAWS_TOTAL: AtomicU64 = AtomicU64::new(u64::MAX);
static GAMEPLAY_STREAK: AtomicU32 = AtomicU32::new(0);
static LOW_DRAWS_STREAK: AtomicU32 = AtomicU32::new(0);
static IN_GAMEPLAY: AtomicBool = AtomicBool::new(false);
static GAMEPLAY_ACTIVE_NOW: AtomicBool = AtomicBool::new(false);
static GAMEPLAY_START: OnceLock<Instant> = OnceLock::new();
static BENCH_MODE: AtomicBool = AtomicBool::new(false);
static BENCH_SCENE_ACTIVE: AtomicBool = AtomicBool::new(false);
static BENCH_SCENE_ID: AtomicU32 = AtomicU32::new(0);
static PLAY_LOADING_PEEKED: AtomicBool = AtomicBool::new(false);
/// Verified pointer to the title's `CLoadingScreens::ms_Context` (`AtomicI32`), if attached.
static TITLE_LOADING_CTX_PTR: AtomicUsize = AtomicUsize::new(0);
static TITLE_LOADING_SEEN_NONZERO: AtomicBool = AtomicBool::new(false);
static TITLE_LOADING_LAST_CTX: AtomicI32 = AtomicI32::new(-1);
static BENCH_SHOT_PENDING: AtomicBool = AtomicBool::new(false);
static BENCH_SHOT_QUEUE: OnceLock<Mutex<VecDeque<PathBuf>>> = OnceLock::new();
static BENCH_SHOT_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

fn bench_shot_lock() -> &'static Mutex<VecDeque<PathBuf>> {
    BENCH_SHOT_QUEUE.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Queue a zero-stall async D3D12 backbuffer PNG capture on the next presented frame.
pub fn request_bench_shot(path: PathBuf) {
    if let Ok(mut q) = bench_shot_lock().lock() {
        q.push_back(path);
        BENCH_SHOT_PENDING.store(true, Ordering::Release);
    }
}

/// Pop the next pending benchmark screenshot destination, if any.
#[inline]
pub(crate) fn take_bench_shot() -> Option<PathBuf> {
    if !BENCH_SHOT_PENDING.load(Ordering::Acquire) {
        return None;
    }
    let mut q = bench_shot_lock().lock().ok()?;
    let next = q.pop_front();
    if q.is_empty() {
        BENCH_SHOT_PENDING.store(false, Ordering::Release);
    }
    next
}

struct BenchShotJob {
    path: PathBuf,
    w: u32,
    h: u32,
    raw: Vec<u8>,
}

static BENCH_SHOT_TX: OnceLock<Option<mpsc::Sender<BenchShotJob>>> = OnceLock::new();

fn bench_shot_sender() -> Option<&'static mpsc::Sender<BenchShotJob>> {
    BENCH_SHOT_TX
        .get_or_init(|| {
            let (tx, rx) = mpsc::channel::<BenchShotJob>();
            std::thread::Builder::new()
                .name("vesper-bench-shot".into())
                .spawn(move || {
                    for job in rx {
                        if let Some(parent) = job.path.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        let png = encode_bench_png(job.w, job.h, &job.raw);
                        match std::fs::write(&job.path, png) {
                            Ok(()) => tracing::info!(path = %job.path.display(), "bench screenshot saved"),
                            Err(e) => tracing::warn!(error = %e, path = %job.path.display(), "bench screenshot write failed"),
                        }
                        BENCH_SHOT_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

/// Total frames presented to the host swap chain since startup.
#[inline]
pub fn presented_frames() -> u64 {
    PRESENTED_FRAMES.load(Ordering::Acquire)
}

/// Live `(due, waiting_for_memory)` texture upload queue depths.
#[inline]
pub fn bench_texture_queue() -> (u64, u64) {
    crate::draw::pending_texture_queue()
}

/// Flush any in-flight GPU screenshot readbacks and wait for the background PNG
/// encoder thread to finish writing all queued benchmark screenshots to disk.
/// Only called at suite completion (outside active measurement).
pub fn flush_bench_shots(timeout_ms: u64) {
    let deadline = Instant::now() + std::time::Duration::from_millis(timeout_ms);
    if let Some(h) = super::host() {
        h.flush_pending_bench_shots(deadline);
    }
    while BENCH_SHOT_IN_FLIGHT.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
}

/// Record a GPU-to-readback copy of a texture already in `COPY_SOURCE` state.
pub(crate) fn record_bench_readback(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
)> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    // SAFETY: live swapchain backbuffer and valid device.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    if total == 0 {
        return None;
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain readback buffer creation and valid open copy list.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

fn encode_bench_png(w: u32, h: u32, raw: &[u8]) -> Vec<u8> {
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
            }
        }
        !crc
    }
    fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        png.extend((data.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend(kind);
        png.extend(data);
        let crc = crc32(&png[start..]);
        png.extend(crc.to_be_bytes());
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend(w.to_be_bytes());
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, _) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(2));
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

/// Map a completed readback buffer and save a half-res PNG asynchronously.
pub(crate) fn save_bench_shot_png(
    path: PathBuf,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    footprint: &windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    use windows::Win32::Graphics::Dxgi::Common::*;

    let f = footprint.Footprint;
    let step = if f.Width > 1600 { 2usize } else { 1usize };
    let out_w = (f.Width as usize / step).max(1);
    let out_h = (f.Height as usize / step).max(1);
    let pitch = f.RowPitch as usize;

    let mut data = std::ptr::null_mut();
    // SAFETY: caller waited for the GPU copy to complete before mapping.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
        let mut raw = Vec::with_capacity((out_w * 3 + 1) * out_h);
        for y in 0..out_h {
            raw.push(0);
            let row = &rows[(y * step).min(f.Height as usize - 1) * pitch..];
            for x in 0..out_w {
                let sx = (x * step).min(f.Width as usize - 1);
                let rgb = match f.Format {
                    DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
                        let p = &row[sx * 4..];
                        [p[0], p[1], p[2]]
                    }
                    DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                        let p = &row[sx * 4..];
                        [p[2], p[1], p[0]]
                    }
                    DXGI_FORMAT_R10G10B10A2_UNORM => {
                        let p = &row[sx * 4..];
                        let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                        [
                            ((v & 0x3ff) >> 2) as u8,
                            (((v >> 10) & 0x3ff) >> 2) as u8,
                            (((v >> 20) & 0x3ff) >> 2) as u8,
                        ]
                    }
                    DXGI_FORMAT_R16G16B16A16_FLOAT => {
                        let p = &row[sx * 8..];
                        let r = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                        let g = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
                        let b = f16_to_f32(u16::from_le_bytes([p[4], p[5]]));
                        [
                            (r.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8,
                            (g.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8,
                            (b.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8,
                        ]
                    }
                    other => {
                        tracing::warn!(format = other.0, "bench shot skipped: unsupported format");
                        buffer.Unmap(0, None);
                        return;
                    }
                };
                raw.extend_from_slice(&rgb);
            }
        }
        buffer.Unmap(0, None);

        if let Some(tx) = bench_shot_sender() {
            BENCH_SHOT_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
            if tx
                .send(BenchShotJob {
                    path,
                    w: out_w as u32,
                    h: out_h as u32,
                    raw,
                })
                .is_err()
            {
                BENCH_SHOT_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

struct BenchStatus {
    scene_num: u32,
    total_scenes: u32,
    title: String,
    detail: String,
    progress_pct: u32,
    started_at: Instant,
    version: u64,
}

static BENCH_STATUS: OnceLock<Mutex<BenchStatus>> = OnceLock::new();

fn bench_status_lock() -> &'static Mutex<BenchStatus> {
    BENCH_STATUS.get_or_init(|| {
        Mutex::new(BenchStatus {
            scene_num: 0,
            total_scenes: 0,
            title: "INITIALIZING BENCHMARK".to_owned(),
            detail: "Booting engine and streaming world...".to_owned(),
            progress_pct: 5,
            started_at: Instant::now(),
            version: 1,
        })
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_gameplay_detector_with_min(
    draws_total: u64,
    now: Instant,
    last_total: &AtomicU64,
    streak: &AtomicU32,
    in_gameplay: &AtomicBool,
    started_at: &OnceLock<Instant>,
    streak_min: u32,
    title_loading_active: bool,
) -> bool {
    if in_gameplay.load(Ordering::Acquire) {
        return false;
    }
    let prev = last_total.swap(draws_total, Ordering::AcqRel);
    if title_loading_active {
        streak.store(0, Ordering::Release);
        return false;
    }
    if prev == u64::MAX {
        return false;
    }
    let delta = draws_total.saturating_sub(prev);
    if delta >= GAMEPLAY_DRAWS_MIN {
        if streak.fetch_add(1, Ordering::AcqRel) + 1 >= streak_min {
            started_at.get_or_init(|| now);
            return !in_gameplay.swap(true, Ordering::AcqRel);
        }
    } else {
        streak.store(0, Ordering::Release);
    }
    false
}

#[cfg(test)]
#[inline]
fn step_gameplay_detector(
    draws_total: u64,
    now: Instant,
    last_total: &AtomicU64,
    streak: &AtomicU32,
    in_gameplay: &AtomicBool,
    started_at: &OnceLock<Instant>,
) -> bool {
    step_gameplay_detector_with_min(
        draws_total,
        now,
        last_total,
        streak,
        in_gameplay,
        started_at,
        GAMEPLAY_STREAK_MIN,
        false,
    )
}

#[inline]
fn step_active_gameplay(delta: u64, active_now: &AtomicBool, resume_streak: &AtomicU32, low_streak: &AtomicU32) {
    if active_now.load(Ordering::Acquire) {
        if delta < GAMEPLAY_DRAWS_MIN {
            if low_streak.fetch_add(1, Ordering::AcqRel) + 1 >= MENU_PAUSE_STREAK_MIN {
                active_now.store(false, Ordering::Release);
                resume_streak.store(0, Ordering::Release);
            }
        } else {
            low_streak.store(0, Ordering::Release);
        }
    } else if delta >= GAMEPLAY_DRAWS_MIN {
        if resume_streak.fetch_add(1, Ordering::AcqRel) + 1 >= GAMEPLAY_RESUME_STREAK_MIN {
            active_now.store(true, Ordering::Release);
            low_streak.store(0, Ordering::Release);
        }
    } else {
        resume_streak.store(0, Ordering::Release);
    }
}

/// Registers a verified pointer to the title's in-memory loading-screen context
/// global (`0` = inactive, non-zero = active boot/landing/slideshow/transition).
///
/// # Safety
/// `ptr` must remain valid for the lifetime of the process (mapped title `.data`).
#[inline]
pub unsafe fn register_title_loading_context(ptr: *const AtomicI32) {
    TITLE_LOADING_CTX_PTR.store(ptr as usize, Ordering::Release);
}

/// Reads the title's in-memory loading-screen context if verified and attached.
/// Logs state transitions once so boot telemetry records exact stage timings.
#[inline]
pub fn title_loading_context() -> Option<i32> {
    let ptr = TITLE_LOADING_CTX_PTR.load(Ordering::Acquire);
    if ptr == 0 {
        return None;
    }
    // SAFETY: registered by `vesper_loader::loading_screen::attach` for a mapped title image.
    let ctx = unsafe { &*(ptr as *const AtomicI32) }.load(Ordering::Relaxed);
    if ctx != 0 {
        TITLE_LOADING_SEEN_NONZERO.store(true, Ordering::Release);
    }
    let prev = TITLE_LOADING_LAST_CTX.swap(ctx, Ordering::Relaxed);
    if prev != ctx {
        tracing::info!(
            prev_ctx = prev,
            ctx,
            presented = PRESENTED_FRAMES.load(Ordering::Relaxed),
            in_gameplay = IN_GAMEPLAY.load(Ordering::Relaxed),
            "title loading context changed"
        );
    }
    Some(ctx)
}

/// True when the verified title loading-screen context is currently non-zero.
#[inline]
pub fn title_loading_active() -> bool {
    title_loading_context().is_some_and(|ctx| ctx != 0)
}

#[inline]
fn observe_gameplay_draws(draws_total: u64) {
    let title_loading = title_loading_active();
    if IN_GAMEPLAY.load(Ordering::Acquire) {
        let prev = LAST_DRAWS_TOTAL.swap(draws_total, Ordering::AcqRel);
        if prev != u64::MAX {
            step_active_gameplay(
                draws_total.saturating_sub(prev),
                &GAMEPLAY_ACTIVE_NOW,
                &GAMEPLAY_STREAK,
                &LOW_DRAWS_STREAK,
            );
        }
        return;
    }
    let streak_min = if TITLE_LOADING_SEEN_NONZERO.load(Ordering::Acquire) {
        GAMEPLAY_STREAK_AFTER_TITLE_LOAD_MIN
    } else {
        GAMEPLAY_STREAK_MIN
    };
    let now = Instant::now();
    if step_gameplay_detector_with_min(
        draws_total,
        now,
        &LAST_DRAWS_TOTAL,
        &GAMEPLAY_STREAK,
        &IN_GAMEPLAY,
        &GAMEPLAY_START,
        streak_min,
        title_loading,
    ) {
        GAMEPLAY_ACTIVE_NOW.store(true, Ordering::Release);
        LOW_DRAWS_STREAK.store(0, Ordering::Release);
        GAMEPLAY_STREAK.store(0, Ordering::Release);
        tracing::info!(
            streak = streak_min,
            min_draws = GAMEPLAY_DRAWS_MIN,
            title_load_verified = TITLE_LOADING_SEEN_NONZERO.load(Ordering::Acquire),
            "benchmark gameplay phase started"
        );
    }
}

/// Whether the title has sustained 3D gameplay draws past menus/loading.
#[inline]
pub fn in_gameplay() -> bool {
    IN_GAMEPLAY.load(Ordering::Acquire)
}

/// Whether 3D gameplay is currently active (true once [`in_gameplay`] latches,
/// pausing during in-game / escape menus or mid-session loading screens and
/// resuming when 3D draws return).
/// When an automated multi-scene benchmark is active (`set_bench_mode(true)`),
/// this is gated directly by the active scene window so loading/streaming
/// transitions never pollute telemetry or hitch captures.
#[inline]
pub fn in_active_gameplay() -> bool {
    if title_loading_active() {
        return false;
    }
    if BENCH_MODE.load(Ordering::Acquire) {
        return BENCH_SCENE_ACTIVE.load(Ordering::Acquire)
            && GAMEPLAY_ACTIVE_NOW.load(Ordering::Acquire);
    }
    GAMEPLAY_ACTIVE_NOW.load(Ordering::Acquire)
}

/// Enable or disable automated multi-scene benchmark gating.
#[inline]
pub fn set_bench_mode(enabled: bool) {
    BENCH_MODE.store(enabled, Ordering::Release);
    if !enabled {
        BENCH_SCENE_ACTIVE.store(false, Ordering::Release);
        BENCH_SCENE_ID.store(0, Ordering::Release);
    }
}

/// Set the active benchmark scene index (`0` = transition / inactive) and
/// whether frame measurement is currently open.
#[inline]
pub fn set_bench_scene(scene_id: u32, active: bool) {
    BENCH_SCENE_ID.store(scene_id, Ordering::Release);
    BENCH_SCENE_ACTIVE.store(active, Ordering::Release);
}

/// Currently active benchmark scene index (`0` when inactive or between scenes).
#[inline]
pub fn bench_scene_id() -> u32 {
    BENCH_SCENE_ID.load(Ordering::Acquire)
}

/// True while an automated benchmark suite is active and currently in boot,
/// world streaming, or between-scene setup (outside active measurement).
#[inline]
pub fn bench_loading_active() -> bool {
    BENCH_MODE.load(Ordering::Acquire) && !BENCH_SCENE_ACTIVE.load(Ordering::Acquire)
}

/// Presentation mode for Vesper's boot/streaming overlay during normal Play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayLoadingMode {
    /// Disabled (gameplay already active, benchmark owns loading, or `VESPER_LOADING_SCREEN=0`).
    Off,
    /// Full-screen opaque Vesper loading cover + audio mute (default when `VESPER_SKIP_INTRO=1`).
    FullScreen,
    /// Compact corner streaming widget over stock intro/slideshows with audio untouched
    /// (default when `VESPER_SKIP_INTRO` is off so cutscenes & manual prompts remain visible).
    Corner,
}

fn resolve_play_loading_mode(
    loading_screen_env: Option<&str>,
    skip_intro_env: Option<&str>,
) -> PlayLoadingMode {
    if let Some(raw) = loading_screen_env.map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "0" || raw.eq_ignore_ascii_case("false") || raw.eq_ignore_ascii_case("off") {
            return PlayLoadingMode::Off;
        }
        if raw.eq_ignore_ascii_case("corner")
            || raw.eq_ignore_ascii_case("compact")
            || raw.eq_ignore_ascii_case("mini")
        {
            return PlayLoadingMode::Corner;
        }
        if raw == "1"
            || raw.eq_ignore_ascii_case("true")
            || raw.eq_ignore_ascii_case("on")
            || raw.eq_ignore_ascii_case("full")
            || raw.eq_ignore_ascii_case("fullscreen")
        {
            return PlayLoadingMode::FullScreen;
        }
    }
    let skip_intro = skip_intro_env
        .map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if skip_intro {
        PlayLoadingMode::FullScreen
    } else {
        PlayLoadingMode::Corner
    }
}

#[inline]
fn configured_play_loading_mode() -> PlayLoadingMode {
    static MODE: OnceLock<PlayLoadingMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let loading_env = std::env::var("VESPER_LOADING_SCREEN").ok();
        let skip_env = std::env::var("VESPER_SKIP_INTRO").ok();
        resolve_play_loading_mode(loading_env.as_deref(), skip_env.as_deref())
    })
}

/// Active boot/streaming overlay mode during a normal Play launch
/// (transitions permanently to [`PlayLoadingMode::Off`] once 3D gameplay latches).
#[inline]
pub fn play_loading_mode() -> PlayLoadingMode {
    if in_gameplay() || bench_loading_active() {
        PlayLoadingMode::Off
    } else {
        configured_play_loading_mode()
    }
}

/// True while booting / streaming world assets during a normal Play launch
/// in either full-screen or compact corner mode.
#[inline]
pub fn play_loading_active() -> bool {
    play_loading_mode() != PlayLoadingMode::Off
}

/// True when the full-screen opaque Vesper loading cover is active during Play boot.
#[inline]
pub fn play_loading_fullscreen() -> bool {
    play_loading_mode() == PlayLoadingMode::FullScreen
}

/// Records whether the user toggled F3 Peek/Hide during the normal Play loading overlay.
#[inline]
pub fn set_play_loading_peeked(peeked: bool) {
    PLAY_LOADING_PEEKED.store(peeked, Ordering::Release);
}

/// True when the user toggled F3 Peek/Hide during the normal Play loading overlay.
#[inline]
pub fn play_loading_peeked() -> bool {
    PLAY_LOADING_PEEKED.load(Ordering::Acquire)
}

static STREAM_DIAG_ENABLED: AtomicBool = AtomicBool::new(false);
static STREAM_DIAG_INIT: OnceLock<()> = OnceLock::new();

#[inline]
fn init_stream_diag() {
    STREAM_DIAG_INIT.get_or_init(|| {
        let on = std::env::var("VESPER_STREAM_DIAG")
            .ok()
            .is_some_and(|v| {
                let t = v.trim();
                t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
            });
        if on {
            STREAM_DIAG_ENABLED.store(true, Ordering::Release);
        }
    });
}

/// True when the live in-game DirectStorage / streaming diagnostics widget is enabled.
#[inline]
pub fn stream_diag_enabled() -> bool {
    init_stream_diag();
    STREAM_DIAG_ENABLED.load(Ordering::Acquire)
}

/// Enables or disables the live in-game DirectStorage / streaming diagnostics widget.
#[inline]
pub fn set_stream_diag_enabled(enabled: bool) {
    init_stream_diag();
    STREAM_DIAG_ENABLED.store(enabled, Ordering::Release);
}

static STREAM_BYTES_READ: AtomicU64 = AtomicU64::new(0);
static STREAM_READS_DONE: AtomicU64 = AtomicU64::new(0);
static STREAM_FILES_OPENED: AtomicU64 = AtomicU64::new(0);
static STREAM_BOOT_START: OnceLock<Instant> = OnceLock::new();
static STREAM_LAST_ARCHIVE: OnceLock<Mutex<String>> = OnceLock::new();
static STREAM_FEED: OnceLock<Mutex<StreamFeed>> = OnceLock::new();

const STREAM_FEED_CAPACITY: usize = 10;

/// Live per-archive DirectStorage activity row for streaming diagnostics.
#[derive(Clone, Debug)]
pub(crate) struct StreamArchiveEntry {
    pub archive: String,
    pub total_bytes: u64,
    pub last_bytes: u64,
    pub reads: u64,
    pub last_at: Instant,
}

#[derive(Default)]
struct StreamFeed {
    entries: Vec<StreamArchiveEntry>,
}

impl StreamFeed {
    fn record(&mut self, archive: &str, bytes: u64, now: Instant) {
        if let Some(pos) = self.entries.iter().position(|e| e.archive == archive) {
            let mut entry = self.entries.remove(pos);
            entry.total_bytes = entry.total_bytes.saturating_add(bytes);
            if bytes > 0 {
                entry.last_bytes = bytes;
                entry.reads = entry.reads.saturating_add(1);
            }
            entry.last_at = now;
            self.entries.insert(0, entry);
            return;
        }
        if self.entries.len() >= STREAM_FEED_CAPACITY {
            self.entries.pop();
        }
        self.entries.insert(
            0,
            StreamArchiveEntry {
                archive: archive.to_owned(),
                total_bytes: bytes,
                last_bytes: bytes,
                reads: u64::from(bytes > 0),
                last_at: now,
            },
        );
    }

    fn top(&self, limit: usize) -> Vec<StreamArchiveEntry> {
        self.entries.iter().take(limit).cloned().collect()
    }
}

fn stream_last_archive_lock() -> &'static Mutex<String> {
    STREAM_LAST_ARCHIVE.get_or_init(|| Mutex::new(String::new()))
}

fn stream_feed_lock() -> &'static Mutex<StreamFeed> {
    STREAM_FEED.get_or_init(|| Mutex::new(StreamFeed::default()))
}

/// Records a DirectStorage archive/file open for the live loading screen & diagnostics feed.
pub fn record_dstorage_open(archive: &str) {
    let now = Instant::now();
    let _ = STREAM_BOOT_START.get_or_init(|| now);
    STREAM_FILES_OPENED.fetch_add(1, Ordering::Relaxed);
    if !archive.is_empty() {
        if let Ok(mut last) = stream_last_archive_lock().try_lock() {
            last.clear();
            last.push_str(archive);
        }
        if (!in_gameplay() || stream_diag_enabled())
            && let Ok(mut feed) = stream_feed_lock().try_lock()
        {
            feed.record(archive, 0, now);
        }
    }
}

/// Records completed DirectStorage read bytes (lock-free fast path during gameplay
/// unless live streaming diagnostics are toggled on).
pub fn record_dstorage_read(archive: &str, bytes: u64) {
    let _ = STREAM_BOOT_START.get_or_init(Instant::now);
    STREAM_BYTES_READ.fetch_add(bytes, Ordering::Relaxed);
    STREAM_READS_DONE.fetch_add(1, Ordering::Relaxed);
    let track = !in_gameplay() || stream_diag_enabled();
    if track && !archive.is_empty() {
        if let Ok(mut last) = stream_last_archive_lock().try_lock()
            && *last != archive
        {
            last.clear();
            last.push_str(archive);
        }
        if let Ok(mut feed) = stream_feed_lock().try_lock() {
            feed.record(archive, bytes, Instant::now());
        }
    }
}

/// Returns the most recently active DirectStorage archives (up to `limit`).
pub(crate) fn recent_stream_archives(limit: usize) -> Vec<StreamArchiveEntry> {
    stream_feed_lock()
        .try_lock()
        .map(|f| f.top(limit))
        .unwrap_or_default()
}

/// Live data-streaming & pipeline loading snapshot for the Vesper loading overlay.
#[derive(Clone, Debug)]
pub(crate) struct LoadingTelemetrySnapshot {
    pub bytes_read: u64,
    pub reads_done: u64,
    pub last_archive: String,
    pub elapsed_secs: u64,
    pub pipelines_loaded: u64,
    pub pipelines_made: u64,
    pub pipelines_early: u64,
    pub pipelines_early_target: u64,
    pub shaders_cached: u64,
    pub shaders_translated: u64,
}

pub(crate) fn loading_telemetry_snapshot() -> LoadingTelemetrySnapshot {
    let start = STREAM_BOOT_START.get_or_init(Instant::now);
    let last_archive = stream_last_archive_lock()
        .try_lock()
        .map(|s| s.clone())
        .unwrap_or_default();
    let (sh_hits, sh_misses) = crate::shader_cache::stats();
    LoadingTelemetrySnapshot {
        bytes_read: STREAM_BYTES_READ.load(Ordering::Relaxed),
        reads_done: STREAM_READS_DONE.load(Ordering::Relaxed),
        last_archive,
        elapsed_secs: start.elapsed().as_secs(),
        pipelines_loaded: crate::pipeline::library::LOADED.load(Ordering::Relaxed),
        pipelines_made: crate::pipeline::library::MADE.load(Ordering::Relaxed),
        pipelines_early: crate::pipeline::library::EARLY.load(Ordering::Relaxed),
        pipelines_early_target: crate::pipeline::library::EARLY_TARGET.load(Ordering::Relaxed),
        shaders_cached: sh_hits,
        shaders_translated: sh_misses,
    }
}

/// Updates the live status displayed on the Vesper Benchmark loading screen.
pub fn set_bench_status(
    scene_num: u32,
    total_scenes: u32,
    title: &str,
    detail: &str,
    progress_pct: u32,
) {
    if let Ok(mut s) = bench_status_lock().lock() {
        s.scene_num = scene_num;
        s.total_scenes = total_scenes;
        s.title.clear();
        s.title.push_str(title);
        s.detail.clear();
        s.detail.push_str(detail);
        s.progress_pct = progress_pct.min(100);
        s.version = s.version.wrapping_add(1);
    }
}

/// Snapshot of the benchmark loading status for `panel/mod.rs`.
pub(crate) fn bench_status_snapshot() -> (u32, u32, String, String, u32, u64, u64) {
    if let Ok(s) = bench_status_lock().lock() {
        return (
            s.scene_num,
            s.total_scenes,
            s.title.clone(),
            s.detail.clone(),
            s.progress_pct,
            s.started_at.elapsed().as_secs(),
            s.version,
        );
    }
    (0, 0, "VESPER BENCHMARK".to_owned(), "Loading...".to_owned(), 0, 0, 0)
}

/// Elapsed milliseconds on the same monotonic clock as `VESPER_FRAME_CSV`, or
/// `None` if frame CSV logging is not enabled.
pub fn csv_elapsed_ms() -> Option<f64> {
    let logger = csv_logger()?;
    let state = logger.state.lock().ok()?;
    Some(state.start.elapsed().as_secs_f64() * 1000.0)
}

/// Milliseconds elapsed since 3D gameplay began, or `None` while still in boot/menus.
#[inline]
pub fn gameplay_elapsed_ms() -> Option<u64> {
    if !in_gameplay() {
        return None;
    }
    GAMEPLAY_START
        .get()
        .map(|t| t.elapsed().as_millis() as u64)
}

/// Accumulated submission preparation microseconds since the last presented
/// frame (`VESPER_FRAME_CSV`).
static FRAME_PREP_US: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn add_frame_prep_us(us: u64) {
    FRAME_PREP_US.fetch_add(us, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OsHealth {
    pub phys_free_mb: u64,
    pub commit_avail_mb: u64,
    pub ws_mb: u64,
    pub private_mb: u64,
    pub page_faults: u32,
    pub user_us: u64,
    pub kernel_us: u64,
}

struct OsPrev {
    at: Instant,
    page_faults: u32,
    user_us: u64,
    kernel_us: u64,
}

static OS_PREV: Mutex<Option<OsPrev>> = Mutex::new(None);

#[cfg(windows)]
fn filetime_us(ft: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    ((u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime)) / 10
}

#[cfg(windows)]
pub(crate) fn sample_os_health() -> Option<OsHealth> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

    // SAFETY: Plain Win32 structs zero-initialized and populated by OS APIs for current process.
    unsafe {
        let mut mem: MEMORYSTATUSEX = std::mem::zeroed();
        mem.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut mem) == 0 {
            return None;
        }
        let proc_handle = GetCurrentProcess();
        let mut counters = PROCESS_MEMORY_COUNTERS {
            cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        if K32GetProcessMemoryInfo(proc_handle, &mut counters, counters.cb) == 0 {
            return None;
        }
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        if GetProcessTimes(proc_handle, &mut created, &mut exited, &mut kernel, &mut user) == 0 {
            return None;
        }
        Some(OsHealth {
            phys_free_mb: mem.ullAvailPhys >> 20,
            commit_avail_mb: mem.ullAvailPageFile >> 20,
            ws_mb: (counters.WorkingSetSize as u64) >> 20,
            private_mb: (counters.PagefileUsage as u64) >> 20,
            page_faults: counters.PageFaultCount,
            user_us: filetime_us(user),
            kernel_us: filetime_us(kernel),
        })
    }
}

#[cfg(not(windows))]
pub(crate) fn sample_os_health() -> Option<OsHealth> {
    None
}

#[cfg(windows)]
fn current_phys_free_mb() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: Plain Win32 struct zero-initialized and filled by GlobalMemoryStatusEx.
    unsafe {
        let mut mem: MEMORYSTATUSEX = std::mem::zeroed();
        mem.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut mem) != 0 {
            mem.ullAvailPhys >> 20
        } else {
            0
        }
    }
}

#[cfg(not(windows))]
fn current_phys_free_mb() -> u64 {
    0
}

/// Logs the 5-second OS memory, page-fault, and user/kernel CPU health line.
pub(crate) fn os_health_line() {
    let Some(snap) = sample_os_health() else {
        return;
    };
    let now = Instant::now();
    let mut prev = OS_PREV.lock().unwrap_or_else(|e| e.into_inner());
    let (faults_per_sec, user_pct, user_cores, kernel_pct, kernel_cores) = match prev.as_ref() {
        Some(p) => {
            let dt = now.duration_since(p.at).as_secs_f64();
            if dt > 0.0 {
                let dt_us = dt * 1e6;
                let logical_cpus = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
                let user_c = snap.user_us.saturating_sub(p.user_us) as f64 / dt_us;
                let kernel_c = snap.kernel_us.saturating_sub(p.kernel_us) as f64 / dt_us;
                let faults = f64::from(snap.page_faults.wrapping_sub(p.page_faults)) / dt;
                (
                    faults,
                    (user_c / logical_cpus) * 100.0,
                    user_c,
                    (kernel_c / logical_cpus) * 100.0,
                    kernel_c,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            }
        }
        None => (0.0, 0.0, 0.0, 0.0, 0.0),
    };
    *prev = Some(OsPrev {
        at: now,
        page_faults: snap.page_faults,
        user_us: snap.user_us,
        kernel_us: snap.kernel_us,
    });
    tracing::info!(
        "os health: phys_free {} MB, commit_avail {} MB, ws {} MB, private {} MB, page_faults {:.0}/s, cpu_user {:.1}% ({:.2}c), cpu_kernel {:.1}% ({:.2}c)",
        snap.phys_free_mb,
        snap.commit_avail_mb,
        snap.ws_mb,
        snap.private_mb,
        faults_per_sec,
        user_pct,
        user_cores,
        kernel_pct,
        kernel_cores
    );
}

#[derive(Clone, Copy, Debug)]
struct FrameRow {
    timestamp_ms: f64,
    frame_ms: f64,
    prep_ms: f64,
    draws: u64,
    phys_free_mb: u64,
}

fn format_csv_row(row: &FrameRow) -> String {
    format!(
        "{:.2},{:.3},{:.3},{},{}\n",
        row.timestamp_ms, row.frame_ms, row.prep_ms, row.draws, row.phys_free_mb
    )
}

struct CsvState {
    start: Instant,
    prev_frame: Option<Instant>,
    prev_draws: u64,
}

struct CsvLogger {
    tx: mpsc::SyncSender<FrameRow>,
    state: Mutex<CsvState>,
    dropped_warned: AtomicBool,
}

static CSV_LOGGER: OnceLock<Option<CsvLogger>> = OnceLock::new();

fn csv_logger() -> Option<&'static CsvLogger> {
    CSV_LOGGER
        .get_or_init(|| {
            let raw = std::env::var_os("VESPER_FRAME_CSV")?;
            if raw.is_empty() {
                return None;
            }
            let path = PathBuf::from(raw);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                tracing::warn!(?path, error = %e, "could not create VESPER_FRAME_CSV directory");
                return None;
            }
            let file = match std::fs::File::create(&path) {
                Ok(f) => f,
                Err(e) => {
                    tracing::warn!(?path, error = %e, "could not create VESPER_FRAME_CSV file");
                    return None;
                }
            };
            let (tx, rx) = mpsc::sync_channel::<FrameRow>(4096);
            let spawn_path = path.clone();
            if let Err(e) = std::thread::Builder::new()
                .name("vesper-frame-csv".to_owned())
                .spawn(move || {
                    let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
                    if let Err(err) = writer.write_all(b"timestamp_ms,frame_ms,prep_ms,draws,phys_free_mb\n") {
                        tracing::warn!(?spawn_path, error = %err, "failed writing VESPER_FRAME_CSV header");
                        return;
                    }
                    let mut buffered = 0u32;
                    while let Ok(row) = rx.recv() {
                        if writer.write_all(format_csv_row(&row).as_bytes()).is_err() {
                            break;
                        }
                        buffered += 1;
                        while let Ok(more) = rx.try_recv() {
                            if writer.write_all(format_csv_row(&more).as_bytes()).is_err() {
                                return;
                            }
                            buffered += 1;
                            if buffered >= 30 {
                                let _ = writer.flush();
                                buffered = 0;
                            }
                        }
                        if buffered >= 30 || rx.try_recv().is_err() {
                            let _ = writer.flush();
                            buffered = 0;
                        }
                    }
                    let _ = writer.flush();
                })
            {
                tracing::warn!(?path, error = %e, "could not spawn vesper-frame-csv thread");
                return None;
            }
            tracing::info!(?path, "recording per-frame present CSV");
            Some(CsvLogger {
                tx,
                state: Mutex::new(CsvState {
                    start: Instant::now(),
                    prev_frame: None,
                    prev_draws: crate::draw::drawn(),
                }),
                dropped_warned: AtomicBool::new(false),
            })
        })
        .as_ref()
}

/// Records one presented frame to `VESPER_FRAME_CSV` when enabled, and updates
/// the sustained-3D gameplay detector (`in_gameplay` / `gameplay_elapsed_ms`).
pub(crate) fn record_frame(draws_total: u64) {
    PRESENTED_FRAMES.fetch_add(1, Ordering::Release);
    observe_gameplay_draws(draws_total);
    let Some(logger) = csv_logger() else {
        return;
    };
    let now = Instant::now();
    let prep_ms = FRAME_PREP_US.swap(0, Ordering::Relaxed) as f64 / 1000.0;
    let mut state = logger.state.lock().unwrap_or_else(|e| e.into_inner());
    let prev = state.prev_frame.replace(now);
    let draws = draws_total.saturating_sub(state.prev_draws);
    state.prev_draws = draws_total;
    let timestamp_ms = now.duration_since(state.start).as_secs_f64() * 1000.0;
    drop(state);

    let Some(prev_at) = prev else {
        // First present has no prior present interval yet; establish baseline timestamp.
        return;
    };
    let row = FrameRow {
        timestamp_ms,
        frame_ms: now.duration_since(prev_at).as_secs_f64() * 1000.0,
        prep_ms,
        draws,
        phys_free_mb: current_phys_free_mb(),
    };
    if logger.tx.try_send(row).is_err() && !logger.dropped_warned.swap(true, Ordering::Relaxed) {
        tracing::warn!("VESPER_FRAME_CSV writer channel full; dropping oldest overflow rows");
    }
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct PixFns {
    begin: unsafe extern "system" fn(u64, *const std::ffi::c_char),
    end: unsafe extern "system" fn(),
}

#[cfg(windows)]
static PIX_FNS: OnceLock<Option<PixFns>> = OnceLock::new();

#[cfg(windows)]
fn pix_fns() -> Option<&'static PixFns> {
    PIX_FNS
        .get_or_init(|| {
            if std::env::var("VESPER_PIX_MARKERS").as_deref() != Ok("1") {
                return None;
            }
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
            let mut candidates: Vec<String> = Vec::new();
            if let Ok(custom) = std::env::var("VESPER_PIX_DLL")
                && !custom.trim().is_empty()
            {
                candidates.push(custom);
            }
            candidates.push("WinPixEventRuntime.dll".to_owned());
            candidates.push("WinPixEventRuntime_OneCore.dll".to_owned());
            candidates.push(r"C:\Program Files\Microsoft PIX\2611.19\WinPixEventRuntime_OneCore.dll".to_owned());

            for path in candidates {
                let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
                // SAFETY: NUL-terminated UTF-16 DLL path; module stays loaded for process lifetime.
                let module = unsafe { LoadLibraryW(wide.as_ptr()) };
                if module.is_null() {
                    continue;
                }
                // SAFETY: querying standard WinPixEventRuntime exports from loaded module.
                unsafe {
                    let Some(begin_raw) = GetProcAddress(module, c"PIXBeginEventOnThread".as_ptr().cast()) else {
                        continue;
                    };
                    let Some(end_raw) = GetProcAddress(module, c"PIXEndEventOnThread".as_ptr().cast()) else {
                        continue;
                    };
                    let begin: unsafe extern "system" fn(u64, *const std::ffi::c_char) =
                        std::mem::transmute(begin_raw);
                    let end: unsafe extern "system" fn() = std::mem::transmute(end_raw);
                    tracing::info!(dll = %path, "PIX CPU markers enabled (VESPER_PIX_MARKERS=1)");
                    return Some(PixFns { begin, end });
                }
            }
            tracing::warn!("VESPER_PIX_MARKERS=1 set, but no WinPixEventRuntime DLL could be loaded");
            None
        })
        .as_ref()
}

/// Scoped CPU timeline event emitted to PIX / ETW when `VESPER_PIX_MARKERS=1`.
pub(crate) struct PixScope(bool);

#[inline]
pub(crate) fn pix_scope(color: u64, label: &'static CStr) -> PixScope {
    #[cfg(windows)]
    if let Some(fns) = pix_fns() {
        // SAFETY: `label` is `'static CStr` (valid NUL-terminated ASCII/UTF-8 for the scope).
        unsafe { (fns.begin)(color, label.as_ptr()) };
        return PixScope(true);
    }
    #[cfg(not(windows))]
    let _ = (color, label);
    PixScope(false)
}

impl Drop for PixScope {
    #[inline]
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.0
            && let Some(fns) = pix_fns()
        {
            // SAFETY: matched 1:1 with `PIXBeginEventOnThread` from `pix_scope`.
            unsafe { (fns.end)() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_csv_row_is_stable() {
        let line = format_csv_row(&FrameRow {
            timestamp_ms: 1234.567,
            frame_ms: 33.3334,
            prep_ms: 5.1256,
            draws: 7421,
            phys_free_mb: 8192,
        });
        assert_eq!(line, "1234.57,33.333,5.126,7421,8192\n");
    }

    #[test]
    fn pix_scope_is_noop_when_disabled() {
        let scope = pix_scope(0xff_00_ff_00, c"vesper:test");
        assert!(!scope.0);
        drop(scope);
    }

    #[cfg(windows)]
    #[test]
    fn os_health_snapshot_succeeds() {
        let snap = sample_os_health().expect("Win32 OS health query should succeed");
        assert!(snap.ws_mb > 0);
        assert!(snap.phys_free_mb > 0);
    }

    #[test]
    fn gameplay_detector_latches_only_after_sustained_3d_draws() {
        let last = AtomicU64::new(u64::MAX);
        let streak = AtomicU32::new(0);
        let active = AtomicBool::new(false);
        let started = OnceLock::new();
        let t0 = Instant::now();
        let mut total = 100u64;

        // First frame only initializes `last`; low-draw menu frames never latch.
        assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        for _ in 0..30 {
            total += 25;
            assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        }
        assert!(!active.load(Ordering::Acquire));

        // 19 high-draw frames followed by 1 menu frame resets streak.
        for _ in 0..(GAMEPLAY_STREAK_MIN - 1) {
            total += GAMEPLAY_DRAWS_MIN;
            assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        }
        total += 10;
        assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
        assert_eq!(streak.load(Ordering::Acquire), 0);

        // 20 consecutive high-draw frames latches once and records start timestamp.
        for i in 1..=GAMEPLAY_STREAK_MIN {
            total += GAMEPLAY_DRAWS_MIN + 500;
            let transitioned = step_gameplay_detector(total, t0, &last, &streak, &active, &started);
            assert_eq!(transitioned, i == GAMEPLAY_STREAK_MIN);
        }
        assert!(active.load(Ordering::Acquire));
        assert!(started.get().is_some());
        // Subsequent high-draw frames do not re-trigger transition.
        total += 5000;
        assert!(!step_gameplay_detector(total, t0, &last, &streak, &active, &started));
    }

    #[test]
    fn active_gameplay_pauses_in_menus_and_tolerates_isolated_zero_draw_frames() {
        let last = AtomicU64::new(u64::MAX);
        let streak = AtomicU32::new(0);
        let low = AtomicU32::new(0);
        let in_gp = AtomicBool::new(false);
        let active_now = AtomicBool::new(false);
        let started = OnceLock::new();
        let t0 = Instant::now();
        let mut total = 0u64;

        let step = |draws: u64, total: &mut u64| {
            *total += draws;
            if !in_gp.load(Ordering::Acquire) {
                if step_gameplay_detector(*total, t0, &last, &streak, &in_gp, &started) {
                    active_now.store(true, Ordering::Release);
                    low.store(0, Ordering::Release);
                    streak.store(0, Ordering::Release);
                }
            } else {
                let prev = last.swap(*total, Ordering::AcqRel);
                if prev != u64::MAX {
                    step_active_gameplay(total.saturating_sub(prev), &active_now, &streak, &low);
                }
            }
        };

        // Boot menus keep both flags false.
        for _ in 0..10 {
            step(10, &mut total);
            assert!(!active_now.load(Ordering::Acquire));
        }

        // 20 frames >= 200 draws latch both flags.
        for _ in 0..GAMEPLAY_STREAK_MIN {
            step(1000, &mut total);
        }
        assert!(in_gp.load(Ordering::Acquire));
        assert!(active_now.load(Ordering::Acquire));

        // 1-2 isolated 0-draw frames keep active_now = true (sawtooth tolerance).
        step(0, &mut total);
        step(0, &mut total);
        assert!(active_now.load(Ordering::Acquire));
        step(8000, &mut total);
        assert!(active_now.load(Ordering::Acquire));

        // 6 consecutive low-draw frames (escape menu) pause active_now while keeping in_gp true.
        for _ in 0..(MENU_PAUSE_STREAK_MIN - 1) {
            step(84, &mut total);
            assert!(active_now.load(Ordering::Acquire));
        }
        step(84, &mut total);
        assert!(in_gp.load(Ordering::Acquire));
        assert!(!active_now.load(Ordering::Acquire));

        // 6 consecutive >= 200 draw frames resume active_now.
        for _ in 0..(GAMEPLAY_RESUME_STREAK_MIN - 1) {
            step(5000, &mut total);
            assert!(!active_now.load(Ordering::Acquire));
        }
        step(5000, &mut total);
        assert!(active_now.load(Ordering::Acquire));
    }

    #[test]
    fn title_loading_screen_blocks_early_gameplay_latch_even_with_heavy_3d_draws() {
        let last = AtomicU64::new(u64::MAX);
        let streak = AtomicU32::new(0);
        let in_gp = AtomicBool::new(false);
        let started = OnceLock::new();
        let t0 = Instant::now();
        let mut total = 0u64;

        // First frame seeds baseline.
        assert!(!step_gameplay_detector_with_min(
            total,
            t0,
            &last,
            &streak,
            &in_gp,
            &started,
            GAMEPLAY_STREAK_AFTER_TITLE_LOAD_MIN,
            true,
        ));

        // 40 frames of 15,000 draws/frame while the title's slideshow is still up
        // must NOT latch gameplay prematurely.
        for _ in 0..40 {
            total += 15_000;
            assert!(!step_gameplay_detector_with_min(
                total,
                t0,
                &last,
                &streak,
                &in_gp,
                &started,
                GAMEPLAY_STREAK_AFTER_TITLE_LOAD_MIN,
                true,
            ));
            assert!(!in_gp.load(Ordering::Acquire));
        }

        // Once the title clears ms_Context == 0, sustained 3D frames latch cleanly.
        for i in 1..=GAMEPLAY_STREAK_AFTER_TITLE_LOAD_MIN {
            total += 8_000;
            let transitioned = step_gameplay_detector_with_min(
                total,
                t0,
                &last,
                &streak,
                &in_gp,
                &started,
                GAMEPLAY_STREAK_AFTER_TITLE_LOAD_MIN,
                false,
            );
            assert_eq!(transitioned, i == GAMEPLAY_STREAK_AFTER_TITLE_LOAD_MIN);
        }
        assert!(in_gp.load(Ordering::Acquire));
    }

    #[test]
    fn play_loading_mode_resolves_skip_intro_and_overrides() {
        // Default: Skip Intro ON -> FullScreen; Skip Intro OFF -> Corner
        assert_eq!(resolve_play_loading_mode(None, Some("1")), PlayLoadingMode::FullScreen);
        assert_eq!(resolve_play_loading_mode(None, Some("true")), PlayLoadingMode::FullScreen);
        assert_eq!(resolve_play_loading_mode(None, None), PlayLoadingMode::Corner);
        assert_eq!(resolve_play_loading_mode(None, Some("0")), PlayLoadingMode::Corner);
        // Explicit VESPER_LOADING_SCREEN overrides
        assert_eq!(resolve_play_loading_mode(Some("0"), Some("1")), PlayLoadingMode::Off);
        assert_eq!(resolve_play_loading_mode(Some("off"), Some("1")), PlayLoadingMode::Off);
        assert_eq!(resolve_play_loading_mode(Some("corner"), Some("1")), PlayLoadingMode::Corner);
        assert_eq!(resolve_play_loading_mode(Some("compact"), Some("1")), PlayLoadingMode::Corner);
        assert_eq!(resolve_play_loading_mode(Some("1"), None), PlayLoadingMode::FullScreen);
        assert_eq!(resolve_play_loading_mode(Some("full"), Some("0")), PlayLoadingMode::FullScreen);
    }

    #[test]
    fn stream_feed_coalesces_archives_and_orders_most_recent_first() {
        let mut feed = StreamFeed::default();
        let t0 = Instant::now();
        feed.record("common.rpf", 64 * 1024, t0);
        feed.record("levels.rpf", 256 * 1024, t0);
        feed.record("common.rpf", 128 * 1024, t0);
        let top = feed.top(5);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].archive, "common.rpf");
        assert_eq!(top[0].total_bytes, 192 * 1024);
        assert_eq!(top[0].last_bytes, 128 * 1024);
        assert_eq!(top[0].reads, 2);
        assert_eq!(top[1].archive, "levels.rpf");
        assert_eq!(top[1].total_bytes, 256 * 1024);
    }
}
