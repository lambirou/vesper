use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[cfg(windows)]
#[path = "fsr_4k.rs"]
mod fsr_4k;

#[cfg(any(windows, test))]
const SKIP_CPU_CHECK_ENV: &str = "VESPER_SKIP_CPU_CHECK";

#[cfg(any(windows, test))]
fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(any(windows, test))]
fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
#[cfg(windows)]
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use vesper_hle::{HleResolver, HostPolicy};
    use vesper_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    if execute {
        check_cpu_features()?;
    }
    // A title that relaunched itself: the old process must be gone first.
    vesper_hle::modules::lifecycle::wait_for_previous();
    let cfg = vesper_core::Config::load()?;
    let fsr = fsr_4k::FsrPreset::requested()?;
    anyhow::ensure!(fsr.is_none() || matches!(console, Console::SeriesX), "FSR 4K requires Series X mode");
    let pc_fsr = execute && std::env::var_os("VESPER_PC_FSR").is_some_and(|value| value == "1");
    let fidelityfx_dir = if pc_fsr || fsr.is_some() {
        Some(cfg.fidelityfx_dir.as_deref().context(
            "PC FidelityFX requires amd_fidelityfx_upscaler_dx12.dll. Set VESPER_FIDELITYFX_DIR or [paths].fidelityfx_dir to its folder.",
        )?)
    } else {
        None
    };
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let mut prepared = vesper_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    match vesper_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    vesper_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let fsr_output = vesper_loader::resolution::asked_output().unwrap_or((3840, 2160));
    if let Some(preset) = fsr {
        fsr_4k::prepare_fsr_4k(&mut prepared, preset, [fsr_output.0, fsr_output.1])?;
    }
    if let Some(dir) = fidelityfx_dir {
        // Select the provider before the first lookup builds the import registry.
        vesper_hle::modules::fidelityfx::use_host_dir(dir)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("loading the PC FSR upscaler from {}", dir.display()))?;
    }
    let image = if let Some(preset) = fsr {
        // SAFETY: Windows supports setting the environment across threads.
        // No title code has run or queried DXGI yet.
        let mode_str = format!("{}x{}", fsr_output.0, fsr_output.1);
        unsafe { std::env::set_var("VESPER_DISPLAY_MODE", &mode_str) };
        let cache = cfg.cache_subdir(&format!("images/fsr-{}-{mode_str}-sdr", preset.name()))?;
        vesper_loader::load(&prepared, &cache)?
    } else {
        vesper_loader::load(&prepared, &images)?
    };
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    let image_name = prepared.file_name();
    drop(prepared);
    drop(original);
    vesper_hle::runtime::set_main_image(image.base());
    vesper_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = vesper_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    vesper_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    vesper_hle::modules::files::mount_at('T', &temp);
    vesper_hle::runtime::set_title(vesper_hle::runtime::Title { storage, ..title });
    vesper_hle::console::set(match console {
        Console::SeriesX => vesper_hle::console::Console::SeriesX,
        Console::SeriesS => vesper_hle::console::Console::SeriesS,
    });
    println!("console        {}", vesper_hle::console::current().name());
    let dlls = vesper_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        vesper_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor Vesper provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (the target Scarlett title (retail build) at +0x2237178 during
        // System Init, #930) with nothing saying why. Stubs only if asked for.
        if execute && matches!(unimplemented, Unimplemented::Trap) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let skip_intro = std::env::var("VESPER_SKIP_INTRO")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if skip_intro {
        tracing::info!("VESPER_SKIP_INTRO=1: Bink2 boot intro skip hooks armed");
    }
    let intro_resolver = IntroSkipResolver {
        inner: &with_dlls,
        enabled: skip_intro,
    };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&intro_resolver, policy)?);
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { vesper_loader::write_sites::apply_asked(&image_name, image.base(), size) };
    }
    // Renderer port #2 (VESPER_PORT_DESCRIPTORS=1): the title's stores of
    // descriptor records tell the layer their slots.
    #[cfg(windows)]
    if execute && vesper_hle::port_descriptors::on() {
        use vesper_loader::descriptor_sites::{Hooked, SITES, apply};
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, nothing of it has run yet, and the
        // marks are a static.
        let done = unsafe { apply(image.base(), size, vesper_hle::port_descriptors::marks_address(), &SITES) };
        let patched = done.iter().filter(|d| **d == Hooked::Done).count();
        println!("renderer port 2: {patched} of {} descriptor record stores of the title patched", SITES.len());
        vesper_hle::port_descriptors::hooked(image.base(), size, patched);
    }
    // The frame rate (VESPER_FRAME_INTERVAL_MS, off without it): our frame
    // clock ticks at that interval (vesper-gpu), and the title is given
    // the matching rate in place of its setting's 30 (VESPER_TITLE_FPS
    // overrides it; `off` leaves the title alone).
    #[cfg(windows)]
    if execute && let Some(ms) = vesper_loader::frame_rate::asked_interval_ms() {
        use vesper_loader::frame_rate::{Patched, SITES, apply, title_interval_us, title_rate};
        let asked = std::env::var("VESPER_TITLE_FPS").ok();
        match title_rate(ms, asked.as_deref()) {
            Some(rate) => {
                let size = image.info().size_of_image as usize;
                // SAFETY: the image stays mapped and nothing of it has run yet.
                let done = unsafe { apply(image.base(), size, rate, &SITES) };
                let patched = done.iter().filter(|d| **d == Patched::Done).count();
                println!(
                    "frame rate: our clock {ms} ms; the title's rate {rate} ({patched} of {} reads of its setting patched; it asks for {} us at 60 Hz)",
                    SITES.len(),
                    title_interval_us(rate, false)
                );
            }
            None => println!("frame rate: our clock {ms} ms; the title's own rate (30) left as it is"),
        }
    }
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image is mapped and has not started executing yet.
        let load_report =
            unsafe { vesper_loader::loading_screen::attach(image.base(), size, skip_intro) };
        if let Some(ctx_ptr) = load_report.context_ptr {
            // SAFETY: `ctx_ptr` points to the verified `ms_Context` global in the mapped image.
            unsafe { vesper_hle::bench_telemetry::register_title_loading_context(ctx_ptr) };
        }
        tracing::info!(
            context_verified = load_report.context_ptr.is_some(),
            min_timer_bypassed = load_report.min_timer_bypassed,
            "title loading-screen hook check complete"
        );
        crate::bench_runner::maybe_install(image.base(), size);
        let has_input_script = std::env::var_os("VESPER_INPUT_PLAY")
            .is_some_and(|v| !v.is_empty())
            || std::env::var_os("VESPER_INPUT_RECORD").is_some_and(|v| !v.is_empty());
        if should_auto_advance_play_boot(
            skip_intro,
            vesper_hle::bench_telemetry::play_loading_fullscreen(),
            vesper_hle::bench_telemetry::bench_loading_active(),
            has_input_script,
        ) {
            spawn_play_boot_auto_advancer();
        }
        maybe_spawn_boot_shot_probe();
    }
    // The output size and render scale (VESPER_OUTPUT, VESPER_RENDER_SCALE,
    // VESPER_UPSCALER; each off without it). With a FidelityFX profile
    // (VESPER_FSR_4K) apply the output size & Settings UI viewport alone.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe {
            if fsr.is_none() {
                vesper_loader::resolution::apply_asked(image.base(), size);
            } else {
                vesper_loader::resolution::apply_output(image.base(), size);
            }
        }
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    vesper_loader::report_crashes();
    vesper_loader::set_before_thread_shutdown(vesper_hle::known_pipelines::flush);
    vesper_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    vesper_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    vesper_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    vesper_hle::known_pipelines::flush();
    println!("title exited with {code}");
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &vesper_loader::LoadedImage, cfg: &vesper_core::Config) {
    vesper_loader::dump_stacks_on_schedule();
    vesper_loader::profile_on_schedule(vesper_hle::frame_phase);
    vesper_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    timers(image.base(), image.info().size_of_image as usize);
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VESPER_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VESPER_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    vesper_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VESPER_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VESPER_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("Vesper: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `VESPER_TIMER_LOG=1` logs the title's timers once a
/// second (`vesper_loader::frame_rate`): its frame time and limiter flag,
/// and each timer's two times, step in seconds and in milliseconds. Whether
/// game time keeps to the wall clock at any frame rate is read from these.
#[cfg(all(windows, feature = "diagnostics"))]
fn timers(base: usize, size: usize) {
    use vesper_loader::frame_rate::{FRAME_US, LIMITER_ON, TIMERS};
    if std::env::var("VESPER_TIMER_LOG").ok().as_deref() != Some("1") {
        return;
    }
    if TIMERS.iter().chain([&FRAME_US, &LIMITER_ON]).any(|&rva| rva + 0x14 > size) {
        return;
    }
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let u32_at = |rva: usize| {
            // SAFETY: inside the mapped image (checked above), title data.
            unsafe { ((base + rva) as *const u32).read_volatile() }
        };
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let timers: Vec<String> = TIMERS
                .iter()
                .map(|&t| {
                    let step = f32::from_bits(u32_at(t + 0xc));
                    format!("{} {} {step:.4} {}", u32_at(t), u32_at(t + 4), u32_at(t + 0x10))
                })
                .collect();
            eprintln!(
                "Vesper: the title's timers at {} ms: frame_us {} limiter {} frames {}; timers (time ms, frames, step s, step ms): {}",
                start.elapsed().as_millis(),
                u32_at(FRAME_US),
                u32_at(LIMITER_ON) & 0xff,
                vesper_hle::frames_begun(),
                timers.join(" | ")
            );
        }
    });
}

/// Debugging aid: `VESPER_POKE=<rva>:<byte>,...` (hex) writes the byte at
/// each title+rva twice a second. A title that ends itself when its main
/// loop has not ticked for a while (the target Scarlett title: 30 s) runs on
/// through slower frames with its tick flag poked. The address must be
/// writable title data.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("VESPER_POKE") else {
        return;
    };
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let pokes: Vec<(usize, u8)> = list
        .split(',')
        .filter_map(|p| p.split_once(':'))
        .filter_map(|(rva, byte)| Some((hex(rva)?, u8::try_from(hex(byte)?).ok()?)))
        .filter(|&(rva, _)| rva < size)
        .collect();
    std::thread::spawn(move || {
        loop {
            for &(rva, byte) in &pokes {
                // SAFETY: a byte inside the mapped image, checked above.
                unsafe { ((base + rva) as *mut u8).write_volatile(byte) };
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// Standard RAD Bink2 `BINK` struct header prefix (`Width`, `Height`, `Frames`,
/// `FrameNum`, `LastFrameNum`).
#[cfg(windows)]
#[repr(C)]
struct BinkHeader {
    width: u32,
    height: u32,
    frames: u32,
    frame_num: u32,
    last_frame_num: u32,
}

#[cfg(windows)]
static REAL_BINK_WAIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_SET_VOLUME: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_DO_FRAME: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_DO_FRAME_ASYNC_MULTI: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_DO_FRAME_ASYNC_WAIT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_NEXT_FRAME: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_SHOULD_SKIP: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_SET_WILL_LOOP: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static REAL_BINK_GOTO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static SKIPPED_BINK_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Advances an active boot-time `HBINK` handle directly to its final frame
/// without decoding video frames (`BINKGOTOQUICK | BINKGOTOQUICKSOUND = 3`),
/// setting both `FrameNum` and `LastFrameNum` to `Frames` so the title's
/// end-of-movie check completes cleanly on Frame 1.
#[cfg(windows)]
unsafe fn fast_finish_bink(hbink: *mut std::ffi::c_void) {
    if hbink.is_null() {
        return;
    }
    // SAFETY: `hbink` is a live `HBINK` handle returned by `BinkOpen*`.
    let hdr = unsafe { &mut *(hbink.cast::<BinkHeader>()) };
    let frames = hdr.frames;
    if frames == 0 {
        return;
    }
    if hdr.last_frame_num < frames || hdr.frame_num < frames {
        let goto_addr = REAL_BINK_GOTO.load(std::sync::atomic::Ordering::Acquire);
        if goto_addr != 0 {
            type BinkGotoFn = unsafe extern "system" fn(*mut std::ffi::c_void, u32, i32);
            // SAFETY: `goto_addr` was resolved directly from the loaded Bink2 DLL.
            let f: BinkGotoFn = unsafe { std::mem::transmute(goto_addr) };
            // Flags 3 = BINKGOTOQUICK | BINKGOTOQUICKSOUND (no frame decode).
            unsafe { f(hbink, frames, 3) };
        }
        hdr.frame_num = frames;
        hdr.last_frame_num = frames;
        let n = SKIPPED_BINK_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        tracing::info!(
            movie = n,
            frames,
            width = hdr.width,
            height = hdr.height,
            "VESPER_SKIP_INTRO: fast-finished boot Bink2 movie to final frame"
        );
    }
}

#[cfg(windows)]
unsafe extern "system" fn fast_bink_wait(hbink: *mut std::ffi::c_void) -> i32 {
    if !vesper_hle::bench_telemetry::in_gameplay() {
        return 0;
    }
    let orig = REAL_BINK_WAIT.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return 0;
    }
    type BinkWaitFn = unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;
    // SAFETY: `orig` was resolved directly from the loaded Bink2 DLL export.
    let f: BinkWaitFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink) }
}

#[cfg(windows)]
unsafe extern "system" fn quiet_bink_set_volume(
    hbink: *mut std::ffi::c_void,
    track_id: u32,
    volume: i32,
) {
    let orig = REAL_BINK_SET_VOLUME.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return;
    }
    let eff_vol = if !vesper_hle::bench_telemetry::in_gameplay() {
        0
    } else {
        volume
    };
    type BinkSetVolFn = unsafe extern "system" fn(*mut std::ffi::c_void, u32, i32);
    // SAFETY: `orig` was resolved directly from the loaded Bink2 DLL export.
    let f: BinkSetVolFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink, track_id, eff_vol) }
}

#[cfg(windows)]
unsafe extern "system" fn skip_bink_do_frame(hbink: *mut std::ffi::c_void) -> i32 {
    if !vesper_hle::bench_telemetry::in_gameplay() {
        unsafe { fast_finish_bink(hbink) };
        return 0;
    }
    let orig = REAL_BINK_DO_FRAME.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return 0;
    }
    type BinkDoFrameFn = unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;
    let f: BinkDoFrameFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink) }
}

#[cfg(windows)]
unsafe extern "system" fn skip_bink_do_frame_async_multi(
    hbink: *mut std::ffi::c_void,
    threads: *mut u32,
    num_threads: i32,
) -> i32 {
    if !vesper_hle::bench_telemetry::in_gameplay() {
        unsafe { fast_finish_bink(hbink) };
        return 1;
    }
    let orig = REAL_BINK_DO_FRAME_ASYNC_MULTI.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return 0;
    }
    type BinkAsyncMultiFn =
        unsafe extern "system" fn(*mut std::ffi::c_void, *mut u32, i32) -> i32;
    let f: BinkAsyncMultiFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink, threads, num_threads) }
}

#[cfg(windows)]
unsafe extern "system" fn skip_bink_do_frame_async_wait(
    hbink: *mut std::ffi::c_void,
    wait_us: i32,
) -> i32 {
    if !vesper_hle::bench_telemetry::in_gameplay() {
        return 1;
    }
    let orig = REAL_BINK_DO_FRAME_ASYNC_WAIT.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return 1;
    }
    type BinkAsyncWaitFn = unsafe extern "system" fn(*mut std::ffi::c_void, i32) -> i32;
    let f: BinkAsyncWaitFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink, wait_us) }
}

#[cfg(windows)]
unsafe extern "system" fn skip_bink_next_frame(hbink: *mut std::ffi::c_void) {
    if !vesper_hle::bench_telemetry::in_gameplay() {
        unsafe { fast_finish_bink(hbink) };
        return;
    }
    let orig = REAL_BINK_NEXT_FRAME.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return;
    }
    type BinkNextFrameFn = unsafe extern "system" fn(*mut std::ffi::c_void);
    let f: BinkNextFrameFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink) }
}

#[cfg(windows)]
unsafe extern "system" fn skip_bink_should_skip(hbink: *mut std::ffi::c_void) -> i32 {
    if !vesper_hle::bench_telemetry::in_gameplay() {
        return 0;
    }
    let orig = REAL_BINK_SHOULD_SKIP.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return 0;
    }
    type BinkShouldSkipFn = unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;
    let f: BinkShouldSkipFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink) }
}

#[cfg(windows)]
unsafe extern "system" fn skip_bink_set_will_loop(hbink: *mut std::ffi::c_void, on_off: i32) {
    let orig = REAL_BINK_SET_WILL_LOOP.load(std::sync::atomic::Ordering::Acquire);
    if orig == 0 {
        return;
    }
    let eff = if !vesper_hle::bench_telemetry::in_gameplay() {
        0
    } else {
        on_off
    };
    type BinkWillLoopFn = unsafe extern "system" fn(*mut std::ffi::c_void, i32);
    let f: BinkWillLoopFn = unsafe { std::mem::transmute(orig) };
    unsafe { f(hbink, eff) }
}

/// Optional boot-time Bink2 fast-finish & mute wrapper (`VESPER_SKIP_INTRO=1`).
/// Only active before 3D gameplay begins; passes 100% straight through afterwards.
#[cfg(windows)]
struct IntroSkipResolver<'a> {
    inner: &'a dyn vesper_loader::ImportResolver,
    enabled: bool,
}

#[cfg(windows)]
impl vesper_loader::ImportResolver for IntroSkipResolver<'_> {
    fn resolve(&self, dll: &str, symbol: &vesper_pe::ImportSymbol) -> vesper_loader::Resolution {
        let res = self.inner.resolve(dll, symbol);
        if !self.enabled || !dll.to_ascii_lowercase().starts_with("bink2") {
            return res;
        }
        if let vesper_loader::Resolution::Found { address, provenance } = res
            && let vesper_pe::ImportSymbol::Name { name, .. } = symbol
        {
            match name.as_str() {
                "BinkGoto" => {
                    REAL_BINK_GOTO.store(address, std::sync::atomic::Ordering::Release);
                    return res;
                }
                "BinkWait" => {
                    REAL_BINK_WAIT.store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: fast_bink_wait as *const () as usize,
                        provenance,
                    };
                }
                "BinkSetVolume" => {
                    REAL_BINK_SET_VOLUME.store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: quiet_bink_set_volume as *const () as usize,
                        provenance,
                    };
                }
                "BinkDoFrame" => {
                    REAL_BINK_DO_FRAME.store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: skip_bink_do_frame as *const () as usize,
                        provenance,
                    };
                }
                "BinkDoFrameAsyncMulti" => {
                    REAL_BINK_DO_FRAME_ASYNC_MULTI
                        .store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: skip_bink_do_frame_async_multi as *const () as usize,
                        provenance,
                    };
                }
                "BinkDoFrameAsyncWait" => {
                    REAL_BINK_DO_FRAME_ASYNC_WAIT
                        .store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: skip_bink_do_frame_async_wait as *const () as usize,
                        provenance,
                    };
                }
                "BinkNextFrame" => {
                    REAL_BINK_NEXT_FRAME.store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: skip_bink_next_frame as *const () as usize,
                        provenance,
                    };
                }
                "BinkShouldSkip" => {
                    REAL_BINK_SHOULD_SKIP.store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: skip_bink_should_skip as *const () as usize,
                        provenance,
                    };
                }
                "BinkSetWillLoop" => {
                    REAL_BINK_SET_WILL_LOOP.store(address, std::sync::atomic::Ordering::Release);
                    return vesper_loader::Resolution::Found {
                        address: skip_bink_set_will_loop as *const () as usize,
                        provenance,
                    };
                }
                _ => {}
            }
        }
        res
    }
}

/// Returns true when normal Play launches should automatically pulse `A`
/// past boot/title prompts until 3D gameplay begins (skipped when benchmark
/// mode owns boot auto-advance or an input record/replay script is active).
#[cfg(any(windows, test))]
fn should_auto_advance_play_boot(
    skip_intro: bool,
    play_loading_active: bool,
    bench_loading_active: bool,
    has_input_script: bool,
) -> bool {
    (skip_intro || play_loading_active) && !bench_loading_active && !has_input_script
}

/// Pulses gamepad `A` past boot/title prompts during normal Play launches so
/// the full-screen Vesper loading overlay can never trap the player behind a
/// hidden "Press A" prompt. Stops permanently the frame 3D gameplay latches,
/// and pauses whenever the user toggles F3 Peek to inspect boot UI.
#[cfg(windows)]
fn spawn_play_boot_auto_advancer() {
    use vesper_hle::{BenchPad, bench_telemetry, set_bench_pad};

    let _ = std::thread::Builder::new()
        .name("vesper-play-boot".into())
        .spawn(move || {
            while !bench_telemetry::in_gameplay() && bench_telemetry::presented_frames() < 8 {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if bench_telemetry::in_gameplay() {
                return;
            }
            tracing::info!(
                "play boot auto-advancer armed (advancing title prompts until gameplay starts)"
            );
            const PAD_A: u32 = 0x4;
            let mut saw_title_loading = false;
            while !bench_telemetry::in_gameplay() {
                if let Some(ctx) = bench_telemetry::title_loading_context() {
                    if ctx != 0 {
                        saw_title_loading = true;
                    } else if saw_title_loading {
                        // Title already shut down its loading screen (ctx -> 0);
                        // stop pulsing A immediately while final 3D frames settle.
                        set_bench_pad(None);
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        continue;
                    }
                }
                if bench_telemetry::play_loading_peeked() {
                    set_bench_pad(None);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    continue;
                }
                set_bench_pad(Some(BenchPad {
                    buttons: PAD_A,
                    ..Default::default()
                }));
                std::thread::sleep(std::time::Duration::from_millis(120));
                set_bench_pad(None);
                for _ in 0..16 {
                    if bench_telemetry::in_gameplay()
                        || bench_telemetry::play_loading_peeked()
                        || (saw_title_loading && bench_telemetry::title_loading_context() == Some(0))
                    {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            }
            set_bench_pad(None);
            tracing::info!("play boot auto-advancer stopped (gameplay active)");
        });
}

/// Optional diagnostic boot-timeline capture (`VESPER_BOOT_SHOTS_DIR=<dir>`).
/// Off unless the env var is explicitly set; queues zero-stall GPU backbuffer
/// PNG snapshots across boot/loading/gameplay transitions for verification.
#[cfg(windows)]
fn maybe_spawn_boot_shot_probe() {
    let Some(dir) = std::env::var_os("VESPER_BOOT_SHOTS_DIR").filter(|v| !v.is_empty()) else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::thread::Builder::new()
        .name("vesper-boot-shots".into())
        .spawn(move || {
            use vesper_hle::bench_telemetry;
            let start = std::time::Instant::now();
            for &sec in &[10u64, 25, 38, 44, 48, 54, 62] {
                while start.elapsed().as_secs() < sec {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                let ctx = bench_telemetry::title_loading_context().unwrap_or(-1);
                let gp = bench_telemetry::in_gameplay();
                let fname = format!("t{:02}s_ctx{}_gp{}.png", sec, ctx, u8::from(gp));
                bench_telemetry::request_bench_shot(dir.join(&fname));
                tracing::info!(sec, ctx, in_gameplay = gp, file = %fname, "queued boot diagnostic shot");
            }
            bench_telemetry::flush_bench_shots(5_000);
        });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &vesper_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !vesper_hle::registry().iter().any(|m| m.serves(dll))
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
#[cfg(any(windows, test))]
fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: vesper_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: vesper_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, vesper_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, vesper_loader::BindReport),
    ) -> Result<Option<usize>> {
        use vesper_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = vesper_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = vesper_hle::HleResolver::new(self.host.clone());
                let old = vesper_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = vesper_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (#930: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn cpu_feature_check_matches_host() {
        let skip = std::env::var(super::SKIP_CPU_CHECK_ENV).ok();
        #[cfg(target_arch = "x86_64")]
        let expected_ok =
            std::arch::is_x86_feature_detected!("avx2") || skip.as_deref() == Some("1");
        #[cfg(not(target_arch = "x86_64"))]
        let expected_ok = true;
        assert_eq!(super::check_cpu_features().is_ok(), expected_ok);
    }
}

#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }

    #[test]
    fn play_boot_auto_advancer_gating() {
        use super::should_auto_advance_play_boot;
        // Normal Play with VESPER_SKIP_INTRO=1 or default loading overlay
        assert!(should_auto_advance_play_boot(true, true, false, false));
        assert!(should_auto_advance_play_boot(true, false, false, false));
        assert!(should_auto_advance_play_boot(false, true, false, false));
        // Stock boot (both off) leaves prompts manual
        assert!(!should_auto_advance_play_boot(false, false, false, false));
        // Benchmark mode owns its own advancer
        assert!(!should_auto_advance_play_boot(true, false, true, false));
        // Input record/replay owns pad state
        assert!(!should_auto_advance_play_boot(true, true, false, true));
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
