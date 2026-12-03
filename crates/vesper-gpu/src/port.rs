//! Renderer port #1: the title's 32-bit graphics heap as the card's own
//! memory (`VESPER_PORT_CONSTANTS`, off by default).
//!
//! What the title does (the target Scarlett executable, the routine at image
//! +0x1e86440, reached at its start): one `XMemVirtualAlloc` of the five
//! sizes it is given together (kind 0x42000: a reservation of 64 KiB
//! pages, flags 7: graphics memory below 4 GiB, 185 MB at 0x34310000 in
//! every run so far), split into five placeholders (`VirtualFree` with
//! `MEM_PRESERVE_PLACEHOLDER`), each turned into graphics memory of its own
//! protection (`XMemVirtualAlloc`, kind 0x20406000, flags 0x27); then ONE
//! `XMemAllocatePhysicalPages` for all their pages and five
//! `XMemMapPhysicalPages`, in order, each from the next page of that one
//! array. `xmem` makes one section of all the pages, so the whole
//! reservation is one stretch of one section: views that follow one
//! another in memory and in the section alike. The title's 174 MB buffer at
//! 0x34e10000 (where its ring of constants lies, and what the skinning
//! passes write through one view of all of it) is in it; it is never
//! tile-mapped (`CopyPageMappings` maps the GPU heap's pages, not these).
//!
//! What the layer did with it: a host copy in the card's memory, the title's
//! writes found and sent up (17 MB a frame in ~600 pieces), what shaders
//! wrote fetched back and merged, and every constant buffer read out of it
//! (~6,000 fills a frame) either waited for flights or done on the card
//! from the copy.
//!
//! What is done here instead: the stretch is mapped once more, at an
//! address of ours (a view of the same section: the same physical pages),
//! and opened as a host heap there (`OpenExistingHeapFromAddress1`); title
//! buffers and windows of title memory in it are buffers placed in that
//! heap ([`crate::shadow::Shadow`]'s in-place form): the card reads and
//! writes the title's bytes where the title wrote them. Nothing is tracked,
//! sent up, fetched back or compared for it, and no compare or hash pass
//! of ours ever runs over it (they are for copies in the card's memory:
//! one such pass over memory shared with the PC removed the device on
//! another tree). No tile mapping is ever made into this heap (that removes
//! the device).
//!
//! Why our own view: a heap opened from an address holds the pages it was
//! opened on: the title could not unmap, decommit or protect them while it
//! stands. Opened on our view, the title's own views stay free to change.
//! When the title maps other pages at such an address, what is in place
//! there is let go (`crate::inplace::title_memory_freeing`) and the region
//! forgotten; the view of ours stays (shortcut: it is never unmapped, a
//! few hundred MB of address space at most).
//!
//! What it assumes: the CPU steps of ours that read this memory at
//! submission (fills of constant buffers, the title's buffer copies done on
//! the CPU) read what the title's CPU wrote, not what a submission still in
//! the air writes there: in place nothing tells the flights' writes, so
//! nothing waits for them. The title's constants are its CPU's; how many
//! such steps there are is on the frame-rate line ([`log`]).

use std::sync::{Arc, Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Memory as mem;

use crate::inplace::{Placed, cover, stretch};
use crate::inplace::sections::{self, SectionPlaceError};

const K64: u64 = 64 << 10;

/// The ported memory lies below this: the title's graphics memory for
/// 32-bit addresses, which only that heap is.
const LOW: u64 = 1 << 32;

/// `> 4 GiB` loose-window limit for `PORT_EXPAND=2`: `< 1 MiB` loose ranges
/// stay zero-copy in place, while `>= 1 MiB` GPU-hot ranges stay in GDDR6.
const LOOSE_LIMIT: u64 = 1 << 20;

/// Pool-A / `> 4 GiB` buffer threshold for `PORT_EXPAND=2` (`<= 32 MiB`).
const POOL_A_LIMIT: u64 = 32 << 20;

/// The most bytes of one region: its pages are locked into the PC's memory
/// while the heap stands.
const MOST: u64 = 512 << 20;

/// `VESPER_PORT_EXPAND`: expanded zero-copy section placement (`1`, default).
/// - `0`: legacy (< 4 GiB only if `VESPER_PORT_CONSTANTS=1`)
/// - `1` / `safe`: `< 4 GiB` (+ `> 4 GiB` only when `VESPER_INPLACE_HOT=1`)
/// - `2` / `sections`: `SEC_COMMIT` section heaps (`<= 32 MiB` Pool A / `< 1 MiB` loose)
/// - `3` / `all`: unrestricted section heaps
pub(crate) fn expand_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VESPER_PORT_EXPAND").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("2") | Some("sections") => 2,
        Some("3") | Some("all") => 3,
        Some("1") | Some("safe") | None => {
            if crate::inplace::all_on() {
                3
            } else {
                1
            }
        }
        Some(_) => 1,
    })
}

/// Hybrid GDDR6 residency (`VESPER_PORT_BUFFERS`, default on): keep large
/// `> 4 GiB` GPU-hot UAVs in local GDDR6 VRAM while keeping `<= 32 MiB` Pool A
/// and `< 1 MiB` upload/constant buffers zero-copy in place.
pub(crate) fn port_buffers() -> bool {
    crate::toggled!("VESPER_PORT_BUFFERS")
}

/// `VESPER_PORT_CONSTANTS`: renderer port #1 (`1` or default when
/// `VESPER_PORT_EXPAND != 0`; `"0"` with `VESPER_PORT_EXPAND=0` disables it).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VESPER_PORT_CONSTANTS")
            .ok()
            .is_some_and(|v| v.trim() == "1")
            || (expand_mode() > 0 && !std::env::var("VESPER_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "0"))
    })
}

/// `VESPER_INPLACE_HOT`: `1` extends renderer port #1 to hot CPU<->GPU
/// section-backed (`MEM_MAPPED`, non-alias) buffers above 4 GiB (`1..=64 MiB`)
/// via private view fallback, capped by [`hot_limit_bytes`].
pub(crate) fn hot_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && *ON.get_or_init(|| std::env::var("VESPER_INPLACE_HOT").is_ok_and(|v| v.trim() == "1"))
}

/// Maximum bytes of `> 4 GiB` hot buffers kept in place (`VESPER_INPLACE_HOT_MB`,
/// default `384 MiB`).
fn hot_limit_bytes() -> u64 {
    static MOST_HOT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST_HOT.get_or_init(|| {
        std::env::var("VESPER_INPLACE_HOT_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(384)
            << 20
    })
}

/// Process virtual view opened for a [`Region`]; unmapped only after the
/// last `ID3D12Heap` reference using it has dropped.
struct MappedView(usize);

impl Drop for MappedView {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: our own view from `MapViewOfFile`, dropped after `heap`.
            unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.0 as *mut _ }) };
        }
    }
}

/// A stretch of title memory opened as a heap through a view of ours.
/// Declaration order matters: `heap` drops before `view`.
struct Region {
    start: u64,
    end: u64,
    heap: ID3D12Heap,
    view: Arc<MappedView>,
    pinned: u64,
}

// SAFETY: D3D12 heaps are free-threaded and `MappedView` unmaps after `heap` drops.
unsafe impl Send for Region {}
unsafe impl Sync for MappedView {}

impl Drop for Region {
    fn drop(&mut self) {
        if self.pinned > 0 {
            crate::inplace::pinned_sub(self.pinned);
        }
    }
}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());
/// Section-backed (`SEC_COMMIT`) placed spans tracked for accurate [`touches`]
/// and [`forget`] accounting without opening a [`Region`].
/// Lock ordering: always acquire `REGIONS` -> `SEC_SPANS` -> `PORTED_SPANS`.
static SEC_SPANS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Sorted, coalesced spans of every live ported [`Region`] and section-placed
/// range, checked by [`touches`] after the [`BOUNDS`] fast path.
static PORTED_SPANS: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());
static HOT_BYTES: AtomicU64 = AtomicU64::new(0);
static REGION_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Non-blocking snapshot of `(region_count, total_mb)` for the telemetry HUD.
pub(crate) fn live_stats() -> (usize, u64) {
    if let Ok(regions) = REGIONS.try_lock() {
        let count = regions.len();
        let bytes: u64 = regions.iter().map(|r| r.end.saturating_sub(r.start)).sum();
        REGION_COUNT.store(count, Ordering::Relaxed);
        TOTAL_BYTES.store(bytes, Ordering::Relaxed);
        (count, bytes >> 20)
    } else {
        (REGION_COUNT.load(Ordering::Relaxed), TOTAL_BYTES.load(Ordering::Relaxed) >> 20)
    }
}
static ALIASES: Mutex<std::collections::BTreeMap<u64, u64>> =
    Mutex::new(std::collections::BTreeMap::new());
static ALIAS_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The lowest start and highest end of every region (both 0: none), for a
/// quick look on the paths that run thousands of times a frame.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the start: regions opened, their bytes; title buffers and windows
/// placed; refused because the memory is not one stretch of a section,
/// not committed, refused by the host; regions forgotten because the title
/// mapped other pages there. Then, since the last line: fills read out of
/// ported memory on the CPU, their bytes, buffer copies on the CPU that
/// touch it, their bytes.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// Records `[at, at + len)` as alias-mapped (`map_alias`) so Port 1 never opens
/// a continuous view over it and drops any overlapping ported region.
pub fn exclude_alias(at: usize, len: usize) {
    let Some(end) = (at as u64).checked_add(len as u64) else { return };
    if len == 0 {
        return;
    }
    let start = at as u64;
    forget(at, len);
    let mut map = ALIASES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, &b)) = map.range(..=start).next_back()
        && b >= end
    {
        return;
    }
    let mut new_start = start;
    let mut new_end = end;
    if let Some((&a, &b)) = map.range(..=start).next_back()
        && b >= new_start
    {
        new_start = a;
        new_end = new_end.max(b);
        map.remove(&a);
    }
    while let Some((&a, &b)) = map.range(new_start..=new_end).next() {
        new_end = new_end.max(b);
        map.remove(&a);
    }
    map.insert(new_start, new_end);
    let lo = map.first_key_value().map_or(0, |(&a, _)| a);
    let hi = map.last_key_value().map_or(0, |(_, &b)| b);
    ALIAS_BOUNDS[0].store(lo, Ordering::Relaxed);
    ALIAS_BOUNDS[1].store(hi, Ordering::Relaxed);
}

fn is_aliased(start: u64, len: u64) -> bool {
    let Some(end) = start.checked_add(len) else { return true };
    let hi = ALIAS_BOUNDS[1].load(Ordering::Relaxed);
    if hi == 0 || start >= hi || end <= ALIAS_BOUNDS[0].load(Ordering::Relaxed) {
        return false;
    }
    let map = ALIASES.lock().unwrap_or_else(|e| e.into_inner());
    map.range(..end).next_back().is_some_and(|(_, &b)| b > start)
}

/// Whether `[at, at + len)` may be ported: in the title's 32-bit graphics
/// memory, or a `> 4 GiB` section buffer/window permitted by [`expand_mode`]
/// or [`hot_on`].
#[allow(dead_code)]
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    on() && wanted_for(at, len, false)
}

fn wanted_for(at: u64, len: u64, window: bool) -> bool {
    wanted_for_mode(at, len, window, expand_mode())
}

fn wanted_for_mode(at: u64, len: u64, window: bool, mode: u8) -> bool {
    let Some(end) = at.checked_add(len) else { return false };
    if len == 0 {
        return false;
    }
    if end <= LOW {
        return !is_aliased(at, len);
    }
    if at < LOW || is_aliased(at, len) || crate::shadow::is_wc_noncoherent_gpu_pool(at) {
        return false;
    }
    if window {
        return (mode >= 2 && len < LOOSE_LIMIT) || mode >= 3;
    }
    if mode >= 3 {
        return true;
    }
    if mode >= 2 && (!port_buffers() || len <= POOL_A_LIMIT) {
        return true;
    }
    hot_on()
        && ((1 << 20)..=(64 << 20)).contains(&len)
        && HOT_BYTES.load(Ordering::Relaxed).saturating_add(len) <= hot_limit_bytes()
}

/// Title memory `[start, start + len)` in place, if [`wanted_for`] allows it:
/// prefers `SEC_COMMIT` zero-pin section heaps (`inplace::sections`) and falls
/// back to a mapped `Region` below 4 GiB (or when `hot_on` / `expand_mode>=3`).
/// `None` leaves the caller to make a copy (or place large GPU-hot UAVs in GDDR6).
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if !on() || !wanted_for(start, len, window) {
        return None;
    }
    let host = crate::host::host()?;
    // Try `SEC_COMMIT` section placement first (`OpenExistingHeapFromFileMapping`,
    // 0 MB OS working-set lock).
    match sections::place_section_for(&host.device, start, len) {
        Ok(placed) => {
            let sec_at = start & !(K64 - 1);
            let sec_end = start.saturating_add(len.max(1)).next_multiple_of(K64);
            note_section_span(sec_at, sec_end);
            if start >= LOW {
                HOT_BYTES.fetch_add(len, Ordering::Relaxed);
            }
            crate::inplace::counted(window, len);
            let n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1: title memory in place via SEC_COMMIT section (0 MB pinned)"
                );
            }
            return Some(placed);
        }
        Err(SectionPlaceError::Remapped | SectionPlaceError::NotCommittedRun | SectionPlaceError::Host(_)) => {}
    }
    let allow_view_fallback = start.saturating_add(len) <= LOW || hot_on() || expand_mode() >= 3;
    if !allow_view_fallback {
        return None;
    }
    match place_in(&host.device, start, len) {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            let n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1: title memory in place, read and written by the card where the title has it"
                );
            }
            Some(placed)
        }
        Err((at, why)) => {
            let n = STATS[at].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "renderer port 1: title memory not in place, a copy as before");
            }
            None
        }
    }
}

/// [`place_for`]'s work: the region holding the pages of `[start, start +
/// len)`, opened if none does, and a buffer placed in it. `Err` with the
/// statistic to count and why.
pub(crate) fn place_in(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    let at = start & !(K64 - 1);
    let end = (start + len.max(1)).next_multiple_of(K64);
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let i = match regions.iter().position(|r| r.start <= at && end <= r.end) {
        Some(i) => i,
        None => {
            let region = open_region(device, at, end)?;
            regions.push(region);
            let n = regions.len() - 1;
            let r = &regions[n];
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(r.end - r.start, Ordering::Relaxed);
            bounds(&regions);
            n
        }
    };
    let region = &regions[i];
    let buffer = crate::inplace::place(device, &region.heap, at - region.start, end - at).map_err(|e| (6, format!("no buffer placed in the region: {e}")))?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at, backing: Some(region.view.clone()), pinned: 0 })
}

/// Opens the stretch around `[at, end)` (64 KiB aligned) as a heap through
/// a view of ours of the same pages.
fn open_region(device: &ID3D12Device, at: u64, end: u64) -> Result<Region, (usize, String)> {
    let Some((first, bytes, section, offset)) = stretch(at as usize, (end - at) as usize) else {
        return Err((3, format!("not one stretch of a section: {:?}", cover(at as usize, (end - at) as usize))));
    };
    // The whole stretch below 4 GiB; for `> 4 GiB` hot regions, keep only
    // `[at, end)` so one giant stretch does not consume `VESPER_INPLACE_HOT_MB`.
    let (mut first, mut bytes, mut offset) = (first as u64, bytes as u64, offset);
    if first < LOW && first + bytes > LOW {
        bytes = LOW.saturating_sub(first);
    }
    if first >= LOW || bytes > MOST {
        offset += at - first;
        (first, bytes) = (at, end - at);
    }
    if is_aliased(first, bytes) {
        return Err((3, format!("region {first:#x}+{bytes:#x} is alias-mapped")));
    }
    if first >= LOW && HOT_BYTES.load(Ordering::Relaxed).saturating_add(bytes) > hot_limit_bytes() {
        return Err((3, format!("{bytes:#x} bytes, over VESPER_INPLACE_HOT_MB")));
    }
    if bytes > MOST {
        return Err((3, format!("{bytes:#x} bytes, over the most of a region")));
    }
    if first > at || first + bytes < end || offset % K64 != 0 {
        return Err((3, format!("the stretch {first:#x}+{bytes:#x} does not hold it")));
    }
    // SAFETY: the section of a view the title has; the runtime keeps its
    // handle open while a view of it is there, and the range is inside it.
    let view = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes as usize) }.Value as usize;
    if view == 0 {
        return Err((5, format!("no view of the stretch: {}", std::io::Error::last_os_error())));
    }
    let view = Arc::new(MappedView(view));
    if !committed(view.0, bytes as usize) {
        return Err((4, "pages of the stretch are not committed".to_owned()));
    }
    let opened = match crate::inplace::open(device, crate::inplace::From::Part(view.0, bytes as usize)) {
        Ok(heap) => Ok((heap, "OpenExistingHeapFromAddress1")),
        Err(e) if e.code() == windows::Win32::Foundation::E_NOINTERFACE => {
            crate::inplace::open(device, crate::inplace::From::Region(view.0))
                .map(|heap| (heap, "OpenExistingHeapFromAddress"))
        }
        Err(e) => Err(e),
    };
    match opened {
        Ok((heap, via)) => {
            tracing::info!(
                start = format_args!("{first:#x}"),
                bytes,
                section = format_args!("{section:#x}"),
                offset = format_args!("{offset:#x}"),
                view = format_args!("{:#x}", view.0),
                via,
                "renderer port 1: a stretch of the title's graphics memory opened as a host heap through a view of ours"
            );
            if first >= LOW {
                HOT_BYTES.fetch_add(bytes, Ordering::Relaxed);
            }
            let pinned = if first >= LOW { bytes } else { 0 };
            if pinned > 0 {
                crate::inplace::pinned_add(pinned);
            }
            Ok(Region { start: first, end: first + bytes, heap, view, pinned })
        }
        Err(e) => Err((5, format!("refused by the host: {e} ({:#x})", e.code().0))),
    }
}

/// Whether every page of `[at, at + len)` is committed.
fn committed(at: usize, len: usize) -> bool {
    let mut here = at;
    while here < at + len {
        // SAFETY: plain data filled in by the query.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { mem::VirtualQuery(here as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != mem::MEM_COMMIT {
            return false;
        }
        here = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    }
    true
}

fn coalesce_spans(spans: &mut Vec<(u64, u64)>) {
    spans.retain(|&(s, e)| s < e);
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for &(s, e) in spans.iter() {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    *spans = out;
}

fn rebuild_spans(regions: &[Region], sec_spans: &[(u64, u64)]) {
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(regions.len() + sec_spans.len());
    merged.extend(regions.iter().map(|r| (r.start, r.end)));
    merged.extend_from_slice(sec_spans);
    coalesce_spans(&mut merged);
    let lo = merged.first().map_or(0, |s| s.0);
    let hi = merged.last().map_or(0, |s| s.1);
    *PORTED_SPANS.write().unwrap_or_else(|e| e.into_inner()) = merged;
    BOUNDS[0].store(lo, Ordering::Release);
    BOUNDS[1].store(hi, Ordering::Release);
}

fn bounds(regions: &[Region]) {
    let sec_spans = SEC_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    rebuild_spans(regions, &sec_spans);
}

fn note_section_span(start: u64, end: u64) {
    if start >= end {
        return;
    }
    let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let mut sec_spans = SEC_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    sec_spans.push((start, end));
    coalesce_spans(&mut sec_spans);
    rebuild_spans(&regions, &sec_spans);
}

/// The title maps other pages at `[at, at + len)`: the regions over it are
/// forgotten (what is placed in them is let go by the caller).
pub(crate) fn forget(at: usize, len: usize) {
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    if BOUNDS[1].load(Ordering::Acquire) <= at || BOUNDS[0].load(Ordering::Acquire) >= end {
        return;
    }
    let gone: Vec<Region> = {
        let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        let before = regions.len();
        let mut gone = Vec::new();
        let mut i = 0;
        while i < regions.len() {
            if regions[i].end <= at || regions[i].start >= end {
                i += 1;
            } else {
                let r = regions.swap_remove(i);
                if r.start >= LOW {
                    HOT_BYTES.fetch_sub(r.end - r.start, Ordering::Relaxed);
                }
                gone.push(r);
            }
        }
        STATS[7].fetch_add((before - regions.len()) as u64, Ordering::Relaxed);
        let mut sec_spans = SEC_SPANS.lock().unwrap_or_else(|e| e.into_inner());
        if !sec_spans.is_empty() {
            let mut next = Vec::with_capacity(sec_spans.len());
            for &(s, e) in sec_spans.iter() {
                if e <= at || s >= end {
                    next.push((s, e));
                } else {
                    if s < at {
                        next.push((s, at));
                    }
                    if e > end {
                        next.push((end, e));
                    }
                }
            }
            *sec_spans = next;
        }
        rebuild_spans(&regions, &sec_spans);
        gone
    };
    if !gone.is_empty() && crate::host::host().is_some() {
        crate::host::retire(gone);
    }
}

/// Whether `[at, at + len)` touches any actual ported region or section span
/// (fast envelope reject via [`BOUNDS`], then binary search over [`PORTED_SPANS`]).
fn touches(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let hi = BOUNDS[1].load(Ordering::Acquire);
    if hi == 0 || start >= hi || end <= BOUNDS[0].load(Ordering::Acquire) {
        return false;
    }
    let spans = PORTED_SPANS.read().unwrap_or_else(|e| e.into_inner());
    let idx = spans.partition_point(|&(_, e)| e <= start);
    spans.get(idx).is_some_and(|&(s, _)| s < end)
}

/// A fill of upload memory read `len` bytes at `src` on the CPU.
pub(crate) fn filled(src: usize, len: usize) {
    if touches(src, len) {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        STATS[10].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// A title buffer copy was done on the CPU.
pub(crate) fn copied(dst: usize, src: usize, len: usize) {
    if touches(dst, len) || touches(src, len) {
        STATS[11].fetch_add(1, Ordering::Relaxed);
        STATS[12].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line: what is in place, and what of ours read or
/// wrote it on the CPU per frame.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let per: Vec<f64> = STATS[9..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let sec = sections::stats();
    tracing::info!(
        "renderer port 1 (VESPER_PORT_EXPAND={}): {} regions ({} MB), {} sec heaps ({} MB), {} placed ({} MB), {} aborted remaps, {} sec evicted, \
         {} total buffers/windows placed; per frame on the CPU: {:.0} fills read out of them ({:.1} KB), {:.1} buffer copies touching them ({:.1} KB); \
         refused: {} not stretch, {} not committed, {} host, {} no buffer; {} regions forgotten",
        expand_mode(),
        s[0],
        s[1] >> 20,
        sec[0],
        sec[1] >> 20,
        sec[2],
        sec[3] >> 20,
        sec[4],
        sec[5],
        s[2],
        per[0],
        per[1] / 1024.0,
        per[2],
        per[3] / 1024.0,
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Below 4 GiB is always wanted when `on()`, and above 4 GiB follows
    /// the hybrid GDDR6 policy (`<= 32 MiB` Pool A, `< 1 MiB` loose).
    #[test]
    fn only_memory_below_4_gib_is_wanted_with_the_switch() {
        if !on() {
            assert!(!wanted(0x3431_0000, 0x1000));
        } else {
            assert!(wanted(0x3431_0000, 0x1000));
        }
        let low = |at: u64, len: u64| at.checked_add(len).is_some_and(|end| end <= LOW && len > 0);
        assert!(low(0x34e1_0000, 0xae0_0000));
        assert!(!low(0xffff_0000, 0x2_0000));
        assert!(!low(0xe_1c80_0000, 0x1000));
        assert!(!low(u64::MAX, 2));
    }

    #[test]
    fn hybrid_gddr6_policy_places_small_above_4_gib_and_excludes_aliases() {
        // Use a synthetic high VA above `upload::reserve`'s `[4 GiB, 128 GiB)` arena window
        // so earlier tests allocating `Upload` arenas cannot mark this range WC non-coherent.
        const TEST_HIGH: u64 = 0x40_0000_0000;
        assert_eq!(expand_mode(), 1);
        assert!(port_buffers());
        assert!(!wanted_for_mode(TEST_HIGH + 0x10_0000, 512 << 10, true, 1));
        assert!(wanted_for_mode(TEST_HIGH + 0x10_0000, 512 << 10, true, 2));
        assert!(!wanted_for_mode(TEST_HIGH + 0x10_0000, 2 << 20, true, 2));
        assert!(wanted_for_mode(TEST_HIGH + 0x10_0000, 16 << 20, false, 2));
        assert!(!wanted_for_mode(TEST_HIGH + 0x10_0000, 64 << 20, false, 2));
        // Alias exclusion rejects overlapping ranges and cleans up cleanly.
        let alias_at = (TEST_HIGH + 0x4000_0000) as usize;
        exclude_alias(alias_at, 0x2_0000);
        assert!(!wanted_for_mode(alias_at as u64, 0x1_0000, false, 2));
        assert!(wanted_for_mode(alias_at as u64 + 0x4_0000, 0x1_0000, false, 2));
    }

    #[test]
    fn touches_checks_actual_placed_spans_not_envelope_gap() {
        let low_base = 0x3431_0000u64;
        let high_base = 0x10_0000_0000u64;
        note_section_span(low_base, low_base + 0x10_0000);
        note_section_span(high_base, high_base + 0x10_0000);
        assert!(touches(low_base as usize + 0x1000, 0x1000));
        assert!(touches(high_base as usize + 0x1000, 0x1000));
        // Unported gap in between (spanning tens of GiB) must NOT match.
        assert!(!touches(0x0d_4940_0000usize, 0x1_0000));
        assert!(!touches(0x0f_a5a0_0000usize, 0x1_0000));
        // Forgetting cleans up section spans cleanly.
        forget(low_base as usize, 0x10_0000);
        forget(high_base as usize, 0x10_0000);
        assert!(!touches(low_base as usize + 0x1000, 0x1000));
        assert!(!touches(high_base as usize + 0x1000, 0x1000));
    }

    /// A stretch of a reserved section, mapped as `xmem` maps physical
    /// pages (views of consecutive pages in turn, committed), is opened
    /// through a view of ours: the card reads the bytes the title's views
    /// show, at the buffer's offset, and its writes show in them; a second
    /// buffer in the stretch is placed in the same region.
    #[test]
    fn warp_a_stretch_of_a_reserved_section_is_used_in_place_through_a_view_of_ours() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made
        // here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0)
                .cast::<u8>();
            assert!(!hole.is_null());
            // Two views, pages 0..3 and 3..8 of the section, in turn.
            mem::VirtualFree(hole.cast(), 3 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(section, process, hole.add(page * K).cast(), (page * K) as u64, n * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                crate::inplace::title_memory_view(view.Value as usize, n * K, section as usize, (page * K) as u64);
                views.push(view);
            }
            let base = hole as u64;
            let (start, len) = (base + K as u64 + 0x40, 5 * K as u64);
            let placed = place_in(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x40);
            let mut rig = crate::inplace::Rig::new(&device).unwrap();
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes, across both views");
            rig.store(&placed.buffer, placed.bias + 3 * K as u64, &[0x5a; 256]).unwrap();
            assert!(std::slice::from_raw_parts((start + 3 * K as u64) as *const u8, 256).iter().all(|&b| b == 0x5a), "the card's write shows in the title's view");
            // Another buffer in the same stretch: the same region.
            let regions = REGIONS.lock().unwrap().len();
            let second = place_in(&device, base + 6 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(REGIONS.lock().unwrap().len(), regions, "one region for the stretch");
            assert_eq!(second.bias, 0);
            // The title's views may change under the heap.
            drop((placed, second));
            forget(base as usize, 8 * K);
            for view in views {
                assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's own view can be unmapped");
            }
            crate::inplace::views_gone(base as usize, 8 * K);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    #[test]
    fn alias_btree_merges_and_checks_boundaries() {
        const BASE: u64 = 0x5500_0000_0000;
        // Disjoint ranges.
        exclude_alias(BASE as usize + 0x10_0000, 0x2_0000);
        exclude_alias(BASE as usize + 0x20_0000, 0x2_0000);
        // Containment inside existing range.
        exclude_alias(BASE as usize + 0x10_8000, 0x1_0000);
        assert!(is_aliased(BASE + 0x10_0000, 0x1000));
        assert!(is_aliased(BASE + 0x11_f000, 0x1000));
        assert!(!is_aliased(BASE + 0x12_0000, 0x1000));
        assert!(!is_aliased(BASE + 0x0f_0000, 0x1_0000));
        assert!(is_aliased(BASE + 0x0f_f000, 0x2000));
        // Bridge adjacent/gap across two existing ranges cleanly.
        exclude_alias(BASE as usize + 0x12_0000, 0x0e_0000);
        assert!(is_aliased(BASE + 0x15_0000, 0x4000));
        assert!(is_aliased(BASE + 0x21_0000, 0x1_0000));
        assert!(!is_aliased(BASE + 0x22_0000, 0x1_0000));
    }
}
