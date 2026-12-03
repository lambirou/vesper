//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod lightprobe;
#[cfg(windows)]
mod texlate;
#[cfg(windows)]
mod texstore;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod port_rt;
#[cfg(windows)]
mod land;
pub mod list;
pub mod live_controls;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
pub mod signature;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use host::telemetry::{gameplay_elapsed_ms, in_gameplay};
#[cfg(not(windows))]
pub fn in_gameplay() -> bool {
    false
}
#[cfg(not(windows))]
pub fn gameplay_elapsed_ms() -> Option<u64> {
    None
}

/// Multi-scene benchmark telemetry gating & monotonic CSV clock helpers.
pub mod bench_telemetry {
    #[cfg(windows)]
    pub use crate::host::telemetry::{
        PlayLoadingMode, bench_loading_active, bench_scene_id, bench_texture_queue, csv_elapsed_ms,
        flush_bench_shots, in_active_gameplay, in_gameplay, play_loading_active,
        play_loading_fullscreen, play_loading_mode, play_loading_peeked, presented_frames,
        record_dstorage_open, record_dstorage_read, register_title_loading_context,
        request_bench_shot, set_bench_mode, set_bench_scene, set_bench_status,
        set_stream_diag_enabled, stream_diag_enabled, title_loading_active, title_loading_context,
    };

    #[cfg(not(windows))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PlayLoadingMode {
        Off,
        FullScreen,
        Corner,
    }

    #[cfg(not(windows))]
    pub fn in_gameplay() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn in_active_gameplay() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn presented_frames() -> u64 {
        0
    }
    #[cfg(not(windows))]
    pub fn bench_texture_queue() -> (u64, u64) {
        (0, 0)
    }
    #[cfg(not(windows))]
    pub fn flush_bench_shots(_timeout_ms: u64) {}
    #[cfg(not(windows))]
    pub fn set_bench_mode(_enabled: bool) {}
    #[cfg(not(windows))]
    pub fn set_bench_scene(_scene_id: u32, _active: bool) {}
    #[cfg(not(windows))]
    pub fn bench_scene_id() -> u32 {
        0
    }
    #[cfg(not(windows))]
    pub fn bench_loading_active() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn play_loading_mode() -> PlayLoadingMode {
        PlayLoadingMode::Off
    }
    #[cfg(not(windows))]
    pub fn play_loading_active() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn play_loading_fullscreen() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn play_loading_peeked() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn stream_diag_enabled() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn set_stream_diag_enabled(_enabled: bool) {}
    #[cfg(not(windows))]
    pub unsafe fn register_title_loading_context(_ptr: *const std::sync::atomic::AtomicI32) {}
    #[cfg(not(windows))]
    pub fn title_loading_context() -> Option<i32> {
        None
    }
    #[cfg(not(windows))]
    pub fn title_loading_active() -> bool {
        false
    }
    #[cfg(not(windows))]
    pub fn record_dstorage_open(_archive: &str) {}
    #[cfg(not(windows))]
    pub fn record_dstorage_read(_archive: &str, _bytes: u64) {}
    #[cfg(not(windows))]
    pub fn set_bench_status(
        _scene_num: u32,
        _total_scenes: u32,
        _title: &str,
        _detail: &str,
        _progress_pct: u32,
    ) {
    }
    #[cfg(not(windows))]
    pub fn request_bench_shot(_path: std::path::PathBuf) {}
    #[cfg(not(windows))]
    pub fn csv_elapsed_ms() -> Option<f64> {
        None
    }
}

/// Whether `switch` is on now, if it is one of those `VESPER_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use port::exclude_alias as port_exclude_alias;
#[cfg(windows)]
pub use watch::{
    kernel_writing, title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_splitting, title_memory_unmapping, title_memory_written,
    writing as kernel_will_write,
};
