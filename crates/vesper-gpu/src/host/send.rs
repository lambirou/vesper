//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VESPER_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VESPER_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VESPER_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VESPER_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "vesper: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Alignment of every suballocation slice inside a shared upload slab.
const SUBALLOC_ALIGN: u64 = 256;

/// Backing mapped upload buffer shared by one or more suballocated submissions.
struct Slab {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    gpu_va: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent CPU mapping;
// disjoint `[offset, offset + len)` slices are written per submission and the
// slab is recycled only once every `Arc<Slab>` returns.
unsafe impl Send for Slab {}
unsafe impl Sync for Slab {}

/// Memory a submission's sends come from: a 256-byte-aligned slice of a shared
/// mapped upload [`Slab`].
pub(super) struct Memory {
    slab: Arc<Slab>,
    offset: u64,
}

/// Currently bump-allocating upload slab.
struct ActiveSlab<S> {
    slab: Arc<S>,
    cursor: u64,
}

/// Pool of warm upload slabs plus the currently active bump-allocating slab.
struct PoolState<S> {
    active: Option<ActiveSlab<S>>,
    spare: Vec<S>,
}

impl<S> PoolState<S> {
    const fn new() -> Self {
        Self {
            active: None,
            spare: Vec::new(),
        }
    }

    /// Attempts to suballocate `aligned` bytes (already aligned to
    /// [`SUBALLOC_ALIGN`]) from the active slab or a warm spare slab.
    ///
    /// When `dedicated_zero` is true (copy-queue mode, which reads from offset
    /// `0`) or `aligned > warm`, a dedicated slab at offset `0` is taken
    /// without disturbing the active bump slab.
    fn try_alloc(&mut self, aligned: u64, dedicated_zero: bool, warm: u64, size_of: impl Fn(&S) -> u64) -> Option<(Arc<S>, u64)> {
        if dedicated_zero || aligned > warm {
            let fit = self
                .spare
                .iter()
                .enumerate()
                .filter(|(_, s)| size_of(s) >= aligned)
                .min_by_key(|(_, s)| size_of(s))
                .map(|(i, _)| i)?;
            return Some((Arc::new(self.spare.swap_remove(fit)), 0));
        }

        if let Some(active) = self.active.as_mut() {
            if active.cursor.checked_add(aligned).is_some_and(|end| end <= size_of(&active.slab)) {
                let offset = active.cursor;
                active.cursor = offset + aligned;
                return Some((Arc::clone(&active.slab), offset));
            }
            // Active slab has no room left: retire it so it recycles as soon as
            // its in-flight submissions land (or right now if none remain).
            if let Some(retired) = self.active.take()
                && let Ok(reclaimed) = Arc::try_unwrap(retired.slab)
            {
                self.spare.push(reclaimed);
            }
        }

        let fit = self
            .spare
            .iter()
            .enumerate()
            .filter(|(_, s)| size_of(s) >= aligned)
            .min_by_key(|(_, s)| size_of(s))
            .map(|(i, _)| i)?;
        let raw = self.spare.swap_remove(fit);
        let cap = size_of(&raw);
        let slab = Arc::new(raw);
        if aligned < cap {
            self.active = Some(ActiveSlab {
                slab: Arc::clone(&slab),
                cursor: aligned,
            });
        }
        Some((slab, 0))
    }

    /// Installs a freshly created slab allocated outside the pool lock.
    fn install_fresh(&mut self, raw: S, aligned: u64, dedicated_zero: bool, warm: u64, size_of: impl Fn(&S) -> u64) -> (Arc<S>, u64) {
        let cap = size_of(&raw);
        let slab = Arc::new(raw);
        if !dedicated_zero && aligned <= warm && aligned < cap && self.active.is_none() {
            self.active = Some(ActiveSlab {
                slab: Arc::clone(&slab),
                cursor: aligned,
            });
        }
        (slab, 0)
    }

    /// Returns a completed submission's slab reference. If it belongs to the
    /// active slab and no other submission references it, rewinds the cursor to
    /// `0`. If retired and this was the last reference, recycles the slab back
    /// into `spare` and returns any excess slabs to drop outside the lock.
    fn recycle(
        &mut self,
        slab: Arc<S>,
        size_of: impl Fn(&S) -> u64,
        target: u64,
        keep_one_max: u64,
    ) -> Vec<S> {
        if self.active.as_ref().is_some_and(|a| Arc::ptr_eq(&a.slab, &slab)) {
            drop(slab);
            if let Some(active) = self.active.as_mut()
                && Arc::get_mut(&mut active.slab).is_some()
            {
                active.cursor = 0;
            }
            return Vec::new();
        }
        match Arc::try_unwrap(slab) {
            Ok(raw) => {
                self.spare.push(raw);
                drain_excess(&mut self.spare, size_of, target, keep_one_max)
            }
            Err(still_shared) => {
                // Drop inside the lock so the last concurrent `give_back`
                // reliably observes `strong_count == 1` and recycles the slab.
                drop(still_shared);
                Vec::new()
            }
        }
    }

    /// Drops idle slabs above `target`, keeping at least one warm slab.
    fn trim(&mut self, size_of: impl Fn(&S) -> u64, target: u64, keep_one_max: u64) -> Vec<S> {
        let active_size = self.active.as_ref().map_or(0, |a| size_of(&a.slab));
        let spare_size: u64 = self.spare.iter().map(&size_of).sum();
        if active_size + spare_size > target
            && let Some(active) = self.active.take()
        {
            match Arc::try_unwrap(active.slab) {
                Ok(raw) => self.spare.push(raw),
                Err(slab) => {
                    self.active = Some(ActiveSlab {
                        slab,
                        cursor: active.cursor,
                    });
                }
            }
        }
        drain_excess(&mut self.spare, size_of, target, keep_one_max)
    }
}

/// Active bump slab plus idle warm slabs returned by finished submissions.
static POOL: Mutex<PoolState<Slab>> = Mutex::new(PoolState::new());

/// Minimum warm slab kept when `VESPER_REBAR_UPLOAD=1` or overridden small.
const MIN_WARM_SLAB: u64 = 32 << 20;

/// Default persistent warm upload slab size (128 MiB) so streaming bursts up to
/// 128 MiB never stall `vesper-submit` in synchronous `CreateCommittedResource`.
const DEFAULT_WARM_SLAB: u64 = 128 << 20;

/// Maximum configurable warm slab size via `VESPER_SEND_OWN_SLAB_MB`.
const MAX_WARM_SLAB: u64 = 256 << 20;

/// Step size for rounding requests larger than [`warm_slab`] (32 MiB increments).
const SLAB_STEP: u64 = 32 << 20;

fn warm_slab() -> u64 {
    if on_card() {
        return MIN_WARM_SLAB;
    }
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("VESPER_SEND_OWN_SLAB_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(DEFAULT_WARM_SLAB, |mb| (mb << 20).clamp(MIN_WARM_SLAB, MAX_WARM_SLAB))
    })
}

/// Rounds an upload request to a reusable slab size: at least `warm`,
/// and multiples of [`SLAB_STEP`] (32 MiB) above that so e.g. 140 MiB allocates
/// 160 MiB rather than doubling straight to 256 MiB.
fn slab_size_for(size: u64, warm: u64) -> u64 {
    if size <= warm {
        warm
    } else {
        size.next_multiple_of(SLAB_STEP)
    }
}

/// At most this much is kept in the warm upload pool. Retains room for two warm
/// slabs on 32 GiB hosts so streaming bursts ping-pong cleanly without OS reallocation.
fn kept() -> u64 {
    if on_card() {
        return 256 << 20;
    }
    if crate::residency::critical_commit() {
        return 64 << 20;
    }
    if crate::residency::limited_host_ram() {
        return (warm_slab() * 2).max(256 << 20);
    }
    (warm_slab() * 6).max(768 << 20)
}

/// Drops idle upload buffers above `target` (largest first), keeping at least
/// one warm slab (`<= keep_one_max`) so [`POOL`] is never completely drained.
fn drain_excess<T>(spare: &mut Vec<T>, size_of: impl Fn(&T) -> u64, target: u64, keep_one_max: u64) -> Vec<T> {
    spare.sort_by_key(|m| std::cmp::Reverse(size_of(m)));
    let mut total: u64 = spare.iter().map(&size_of).sum();
    let mut dropped = Vec::new();
    while total > target {
        if spare.len() == 1 && size_of(&spare[0]) <= keep_one_max {
            break;
        }
        let removed = spare.remove(0);
        total -= size_of(&removed);
        dropped.push(removed);
    }
    dropped
}

/// Drops idle upload buffers above [`kept`] (preserving one warm [`warm_slab`]
/// under normal pressure, shrinking to 64 MiB only on `critical_commit()`),
/// releasing COM buffers outside the [`POOL`] lock.
pub(crate) fn trim() {
    let warm = warm_slab();
    let critical = crate::residency::critical_commit();
    let pressured = crate::residency::pressured();
    let target = if critical {
        warm.min(64 << 20)
    } else if pressured {
        warm
    } else {
        kept()
    };
    let keep_one_max = if critical { warm.min(64 << 20) } else { target.max(warm) };
    let dropped = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim(|s| s.size, target, keep_one_max)
    };
    drop(dropped);
}

/// Pre-allocates and maps one persistent warm [`warm_slab`] upload buffer when
/// the card device becomes ready so the first driving burst never pays OS/D3D12
/// allocation latency on `vesper-submit`.
pub(super) fn prewarm(host: &Host) {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        if !own() || on_card() || crate::residency::critical_commit() {
            return;
        }
        let empty = {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            pool.active.is_none() && pool.spare.is_empty()
        };
        if !empty {
            return;
        }
        let slab_bytes = warm_slab();
        let Some((buffer, data)) = host.upload_buffer(slab_bytes) else {
            return;
        };
        // SAFETY: live D3D12 upload buffer.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        name(&buffer, || "bytes a submission sends up".into());
        let slab = Slab {
            buffer,
            data: data as usize,
            size: slab_bytes,
            gpu_va,
        };
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.active.is_none() && pool.spare.is_empty() {
            pool.spare.push(slab);
            tracing::info!(mb = slab_bytes >> 20, "pre-warmed VESPER_SEND_OWN upload slab");
        }
    });
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VESPER_REBAR_UPLOAD=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_REBAR_UPLOAD").is_some_and(|v| v == "1"))
}

fn alloc_from_pool<S>(
    pool: &Mutex<PoolState<S>>,
    size: u64,
    dedicated_zero: bool,
    warm: u64,
    size_of: impl Fn(&S) -> u64,
    make: impl FnOnce(u64) -> Option<S>,
) -> Option<(Arc<S>, u64)> {
    let aligned = size.max(1).next_multiple_of(SUBALLOC_ALIGN);
    {
        let mut state = pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = state.try_alloc(aligned, dedicated_zero, warm, &size_of) {
            return Some(found);
        }
    }
    let raw = make(slab_size_for(aligned, warm))?;
    let mut state = pool.lock().unwrap_or_else(|e| e.into_inner());
    Some(state.install_fresh(raw, aligned, dedicated_zero, warm, &size_of))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    // `upq::send` copies from `(slab.buffer, self.memory.offset, used)`, so the
    // warm suballocated slab works with both direct and copy-queue uploads.
    let dedicated_zero = false;
    let warm = warm_slab();
    let (slab, offset) = alloc_from_pool(&POOL, size, dedicated_zero, warm, |s| s.size, |slab_bytes| {
        let mapped = if on_card() { host.mapped_card_buffer(slab_bytes, false) } else { None };
        let (buffer, data) = match mapped {
            Some(made) => made,
            None => host.upload_buffer(slab_bytes)?,
        };
        // SAFETY: live D3D12 upload buffer.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        name(&buffer, || "bytes a submission sends up".into());
        Some(Slab {
            buffer,
            data: data as usize,
            size: slab_bytes,
            gpu_va,
        })
    })?;
    Some(Memory { slab, offset })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let target = kept();
    let keep_one_max = target.max(warm_slab());
    let dropped = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.recycle(memory.slab, |s| s.size, target, keep_one_max)
    };
    drop(dropped);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of memory used.
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// L1-resident staging chunk (4 KiB = 512 `[offset, word]` pairs) so scatter
/// pairs flush into write-combining upload memory as contiguous streaming
/// stores instead of interleaved 8-byte writes.
const SCATTER_STAGE_PAIRS: usize = 512;

/// Packs all short word-aligned ranges from `from` into `[offset, word]` pairs
/// at `dst`, staging in an L1 stack buffer before flushing contiguously to WC
/// memory. Returns the number of pairs written.
///
/// # Safety
/// Every `[a, b)` in `ranges` that satisfies [`short`] must lie within the
/// readable source mapping at `from`, and `dst` must be writable and valid for
/// at least as many `[u32; 2]` pairs as those short ranges contain.
unsafe fn write_scatter_pairs(from: usize, ranges: &[(usize, usize)], mut dst: *mut [u32; 2]) -> usize {
    let mut stage = [[0u32; 2]; SCATTER_STAGE_PAIRS];
    let mut staged = 0usize;
    let mut written = 0usize;
    for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
        for offset in (a..b).step_by(4) {
            // SAFETY: caller guarantees `[from + a, from + b)` is readable.
            let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
            stage[staged] = [offset as u32, word];
            staged += 1;
            if staged == SCATTER_STAGE_PAIRS {
                // SAFETY: caller guarantees `dst` has room for all pairs.
                unsafe {
                    std::ptr::copy_nonoverlapping(stage.as_ptr(), dst, SCATTER_STAGE_PAIRS);
                    dst = dst.add(SCATTER_STAGE_PAIRS);
                }
                written += SCATTER_STAGE_PAIRS;
                staged = 0;
            }
        }
    }
    if staged > 0 {
        // SAFETY: caller guarantees `dst` has room for the remaining pairs.
        unsafe {
            std::ptr::copy_nonoverlapping(stage.as_ptr(), dst, staged);
        }
        written += staged;
    }
    written
}

/// Computes `(copy_src_offset, srv_gpu_va)` for a submission slice.
/// When `from_bounce` is true, the copy queue has already copied the slice to
/// offset `0` of the bounce buffer.
fn source_offsets(base_offset: u64, rel_offset: u64, source_gpu_va: u64, from_bounce: bool) -> (u64, u64) {
    let base = if from_bounce { 0 } else { base_offset };
    (base + rel_offset, source_gpu_va + base)
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let _pix = crate::host::telemetry::pix_scope(0xff_ff_55_00, c"vesper:SEND_OWN");
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        let mut words = 0usize;
        for &(a, b) in ranges {
            let n = b - a;
            if short(&(a, b)) {
                words += n / 4;
            } else {
                runs.push((a, at, n));
                at += (n as u64).next_multiple_of(16);
            }
        }
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let base_data = memory.slab.data + memory.offset as usize;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        shadow.ensure_plain_committed_ranges(ranges);
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, base_data + to as usize, n)));
        if copy.pairs.1 > 0 {
            // (80,000 runs of some words a frame: in pieces of work.)
            let mut to = base_data + copy.pairs.0 as usize;
            for ranges in ranges.chunks(RUNS_AT_A_TIME) {
                let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
                if words > 0 {
                    work.push((from, ranges, to));
                    to += words * 8;
                }
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        // SAFETY: inside the copy's mapping (its CPU side, which the thread
        // that asked, and waits, alone writes in these ranges) and inside this
        // submission's disjoint slice of the upload slab, a piece of work's
        // behind the last one's.
        unsafe {
            write_scatter_pairs(from, ranges, to as *mut [u32; 2]);
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    crate::shadow::copy_all(moves);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies, used: at })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        needs_hash: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let from_bounce = from.is_some();
        let (source, source_gpu_va) = match from {
            Some(bounce) => (bounce, unsafe { bounce.GetGPUVirtualAddress() }),
            None => (&self.memory.slab.buffer, self.memory.slab.gpu_va),
        };
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from_rel, n) in &copy.runs {
                let (src_offset, _) = source_offsets(self.memory.offset, from_rel, source_gpu_va, from_bounce);
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, src_offset, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = needs_hash(shadow);
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                let (_, srv_va) = source_offsets(self.memory.offset, 0, source_gpu_va, from_bounce);
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, srv_va);
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, byte offset within the slab, and bytes used.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64, u64) {
        (&self.memory.slab.buffer, self.memory.offset, self.used)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    struct FakeSlab {
        id: u64,
        size: u64,
    }

    #[test]
    fn slab_sizing_and_warm_floor_trim() {
        assert_eq!(slab_size_for(1, DEFAULT_WARM_SLAB), DEFAULT_WARM_SLAB);
        assert_eq!(slab_size_for(80 << 20, DEFAULT_WARM_SLAB), DEFAULT_WARM_SLAB);
        assert_eq!(slab_size_for(128 << 20, DEFAULT_WARM_SLAB), DEFAULT_WARM_SLAB);
        assert_eq!(slab_size_for((128 << 20) + 1, DEFAULT_WARM_SLAB), 160 << 20);
        assert_eq!(slab_size_for(161 << 20, DEFAULT_WARM_SLAB), 192 << 20);

        // Trimming [192M, 128M] under pressure target (128M) drops 192M and keeps 128M warm.
        let mut spare = vec![192 << 20, 128 << 20];
        let dropped = drain_excess(&mut spare, |&s| s, DEFAULT_WARM_SLAB, DEFAULT_WARM_SLAB);
        assert_eq!(dropped, vec![192 << 20]);
        assert_eq!(spare, vec![128 << 20]);

        // Trimming a lone 128M slab under pressure keeps it warm rather than emptying POOL.
        let mut spare = vec![128 << 20];
        let dropped = drain_excess(&mut spare, |&s| s, DEFAULT_WARM_SLAB, DEFAULT_WARM_SLAB);
        assert!(dropped.is_empty());
        assert_eq!(spare, vec![128 << 20]);

        // Critical commit shrink to 64M drops a lone 128M slab so OS commit can be reclaimed.
        let mut spare = vec![128 << 20];
        let dropped = drain_excess(&mut spare, |&s| s, 64 << 20, 64 << 20);
        assert_eq!(dropped, vec![128 << 20]);
        assert!(spare.is_empty());
    }

    #[test]
    fn suballoc_alignment_wrap_and_recycle() {
        let pool: Mutex<PoolState<FakeSlab>> = Mutex::new(PoolState::new());
        let next_id = std::cell::Cell::new(0u64);
        let warm = 32 << 20;
        let alloc = |need: u64| {
            alloc_from_pool(&pool, need, false, warm, |s| s.size, |sz| {
                let id = next_id.get() + 1;
                next_id.set(id);
                Some(FakeSlab { id, size: sz })
            })
            .unwrap()
        };

        // Small submissions pack tightly into a single 32 MiB slab at 256-byte aligned offsets.
        let (s1, o1) = alloc(1);
        let (s2, o2) = alloc(257);
        let (s3, o3) = alloc(16 << 20);
        assert_eq!(s1.id, 1);
        assert!(Arc::ptr_eq(&s1, &s2));
        assert!(Arc::ptr_eq(&s1, &s3));
        assert_eq!(o1, 0);
        assert_eq!(o2, 256);
        assert_eq!(o3, 256 + 512);
        assert_eq!(o1 % SUBALLOC_ALIGN, 0);
        assert_eq!(o2 % SUBALLOC_ALIGN, 0);
        assert_eq!(o3 % SUBALLOC_ALIGN, 0);
        assert_eq!(next_id.get(), 1, "all three suballocations share slab 1");

        // Next 16 MiB does not fit in remaining room of slab 1 -> retires slab 1 and creates slab 2.
        let (s4, o4) = alloc(16 << 20);
        assert_eq!(s4.id, 2);
        assert_eq!(o4, 0);
        assert_eq!(next_id.get(), 2);

        // Returning s1 and s2 leaves s3 still holding slab 1 -> not yet in spare.
        {
            let mut st = pool.lock().unwrap();
            assert!(st.recycle(s1, |s| s.size, 768 << 20, 768 << 20).is_empty());
            assert!(st.recycle(s2, |s| s.size, 768 << 20, 768 << 20).is_empty());
            assert!(st.spare.is_empty());
            // Returning last reference s3 succeeds `Arc::try_unwrap` and recycles slab 1 into spare.
            assert!(st.recycle(s3, |s| s.size, 768 << 20, 768 << 20).is_empty());
            assert_eq!(st.spare.len(), 1);
            assert_eq!(st.spare[0].id, 1);
        }

        // Filling slab 2 wraps cleanly onto recycled warm slab 1 with ZERO new allocations!
        let (s5, o5) = alloc(16 << 20);
        assert_eq!(s5.id, 2);
        assert_eq!(o5, 16 << 20);
        let (s6, o6) = alloc(1024);
        assert_eq!(s6.id, 1, "reused recycled slab 1 from spare");
        assert_eq!(o6, 0);
        assert_eq!(next_id.get(), 2, "no third slab was allocated");

        // Returning the sole in-flight submission on active slab 1 rewinds its cursor to 0.
        {
            let mut st = pool.lock().unwrap();
            st.recycle(s6, |s| s.size, 768 << 20, 768 << 20);
            assert_eq!(st.active.as_ref().unwrap().cursor, 0);
        }
        let (s7, o7) = alloc(4096);
        assert_eq!(s7.id, 1);
        assert_eq!(o7, 0);

        // Oversized (>warm) submission gets a dedicated slab without disturbing active slab 1.
        let (big, obig) = alloc(40 << 20);
        assert_eq!(big.id, 3);
        assert_eq!(big.size, 64 << 20);
        assert_eq!(obig, 0);
        let (s8, o8) = alloc(512);
        assert_eq!(s8.id, 1, "active slab 1 remained intact");
        assert_eq!(o8, 4096);

        // Clean up remaining handles.
        let mut st = pool.lock().unwrap();
        st.recycle(s4, |s| s.size, 768 << 20, 768 << 20);
        st.recycle(s5, |s| s.size, 768 << 20, 768 << 20);
        st.recycle(s7, |s| s.size, 768 << 20, 768 << 20);
        st.recycle(s8, |s| s.size, 768 << 20, 768 << 20);
        st.recycle(big, |s| s.size, 768 << 20, 768 << 20);
        assert_eq!(st.spare.len(), 2, "slab 2 and oversized slab 3 recycled");
    }

    #[test]
    fn large_streaming_bursts_reuse_128mb_warm_slab_without_realloc() {
        let pool: Mutex<PoolState<FakeSlab>> = Mutex::new(PoolState::new());
        pool.lock().unwrap().spare.push(FakeSlab {
            id: 1,
            size: DEFAULT_WARM_SLAB,
        });
        let allocs = std::cell::Cell::new(0u64);
        let alloc = |need: u64| {
            alloc_from_pool(&pool, need, false, DEFAULT_WARM_SLAB, |s| s.size, |sz| {
                let n = allocs.get() + 1;
                allocs.set(n);
                Some(FakeSlab { id: 100 + n, size: sz })
            })
            .unwrap()
        };

        // Simulate 80.5 MiB and 45 MiB bursts (which forced sync allocs under 32 MiB) -> 0 allocs on pre-warmed slab 1.
        let (a, oa) = alloc(80 << 20);
        assert_eq!(a.id, 1);
        assert_eq!(oa, 0);
        assert_eq!(allocs.get(), 0);
        let (b, ob) = alloc(45 << 20);
        assert_eq!(b.id, 1);
        assert_eq!(ob, 80 << 20);
        assert_eq!(allocs.get(), 0);

        // Concurrent 118 MiB burst while a+b are still in flight allocates a 2nd 128 MiB slab once.
        let (c, oc) = alloc(118 << 20);
        assert_eq!(c.id, 101);
        assert_eq!(c.size, DEFAULT_WARM_SLAB);
        assert_eq!(oc, 0);
        assert_eq!(allocs.get(), 1);

        // Return a+b -> slab 1 recycles into spare; returning c rewinds active slab 101.
        {
            let mut st = pool.lock().unwrap();
            assert!(st.recycle(a, |s| s.size, 256 << 20, 256 << 20).is_empty());
            assert!(st.recycle(b, |s| s.size, 256 << 20, 256 << 20).is_empty());
            assert!(st.recycle(c, |s| s.size, 256 << 20, 256 << 20).is_empty());
        }

        // Next 96 MiB + 118 MiB bursts reuse the two warm 128 MiB slabs with ZERO additional allocations!
        let (d, od) = alloc(96 << 20);
        assert_eq!(d.id, 101);
        assert_eq!(od, 0);
        let (e, oe) = alloc(118 << 20);
        assert_eq!(e.id, 1);
        assert_eq!(oe, 0);
        assert_eq!(allocs.get(), 1, "ping-pong between two 128 MiB slabs must not allocate again");

        let mut st = pool.lock().unwrap();
        st.recycle(d, |s| s.size, 256 << 20, 256 << 20);
        st.recycle(e, |s| s.size, 256 << 20, 256 << 20);
    }

    #[test]
    fn base_offset_and_scatter_staging_arithmetic() {
        // Non-bounce: CopyBufferRegion offset and SRV GPU VA both shift by base_offset.
        let (src_off, srv_va) = source_offsets(0x10_0000, 0x240, 0x7000_0000, false);
        assert_eq!(src_off, 0x10_0240);
        assert_eq!(srv_va, 0x7010_0000);

        // Bounce (copy queue): base_offset is ignored because bounce starts at 0.
        let (src_off, srv_va) = source_offsets(0x10_0000, 0x240, 0x9000_0000, true);
        assert_eq!(src_off, 0x240);
        assert_eq!(srv_va, 0x9000_0000);

        // Verify staged WC scatter writer across > SCATTER_STAGE_PAIRS (512) boundary.
        let total_words = SCATTER_STAGE_PAIRS + 137;
        let src: Vec<u32> = (0..total_words as u32).map(|i| 0xA500_0000 ^ i.wrapping_mul(2654435761)).collect();
        // Split into multiple short (<= 256B) ranges plus one non-short (> 256B) range to verify filtering.
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut pos = 0usize;
        while pos < total_words * 4 {
            let chunk = ((total_words * 4) - pos).min(SHORT);
            ranges.push((pos, pos + chunk));
            pos += chunk;
        }
        let mut dst = vec![[0u32; 2]; total_words];
        // SAFETY: `src` and `dst` are valid test allocations covering all ranges.
        let written = unsafe { write_scatter_pairs(src.as_ptr() as usize, &ranges, dst.as_mut_ptr()) };
        assert_eq!(written, total_words);
        for (i, &[off, val]) in dst.iter().enumerate() {
            assert_eq!(off as usize, i * 4);
            assert_eq!(val, src[i]);
        }
    }
}
