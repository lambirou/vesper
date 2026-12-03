//! The title's buffer copies, done on the card at their place in the list
//! (`VESPER_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether the card copies the bytes the CPU takes out of the source at
    /// submission (out of the list's upload memory), not a host copy that
    /// shaders write.
    #[allow(clippy::wrong_self_convention)]
    pub(super) fn from_upload(&self) -> bool {
        self.from.is_some()
    }

    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if self.from.is_none() && (!free || self.shadow.in_place()) {
            return None;
        }
        crate::shadow::gpu_only::note_cpu_read(self.src as u64, self.len as u64);
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free || self.shadow.in_place() {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads on the CPU what one of their copies at its
/// place, ahead of it, waits for its readers ([`Waits::ForReaders`]) with. (A
/// reader ahead of the copy wants what was there before it, and the steps are
/// done in this order: `VESPER_PLACED_READERS=0` counts those as well, as
/// before.)
pub(super) fn read_by(runs: &[&HostList], written: &[(usize, usize)]) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    let all = *ALL.get_or_init(|| std::env::var_os("VESPER_PLACED_READERS").is_some_and(|v| v == "0"));
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let waits = |p: &Placed| matches!(p.waits(written), Waits::ForReaders);
    if all {
        for list in runs {
            let steps = &list.deferred().copies;
            let placed = steps.iter().filter_map(|s| if let Step::Placed(p) = s { Some(p) } else { None });
            let placed: Vec<_> = placed.filter(|p| waits(p)).map(|p| (p.dst, p.dst + p.len)).collect();
            join_ranges(&mut ranges, placed);
        }
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| {
            // What reads, by kind ([`READERS`]).
            let (read, kind) = match step {
                Step::Placed(p) => {
                    let read = p.from.is_some() && touches(&ranges, p.src, p.src + p.len);
                    if !all && waits(p) {
                        join_ranges(&mut ranges, [(p.dst, p.dst + p.len)]);
                    }
                    (read, 0)
                }
                _ if ranges.is_empty() => (false, 0),
                &Step::Copy(_, src, len) => (touches(&ranges, src, src + len), 1),
                &Step::Fill(_, src, len, _) => (touches(&ranges, src, src + len), 2),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    (touches(&ranges, at, at + len), 3)
                }
                Step::Host(_, (from, to)) => (touches(&ranges, *from, *to), 4),
                _ => (false, 0),
            };
            #[cfg(feature = "diagnostics")]
            if read {
                READERS[kind].fetch_add(1, Ordering::Relaxed);
            }
            let _ = kind;
            read
        })
    })
}

/// Diagnostics: the steps found reading what a copy at its place writes
/// ([`read_by`]) since the last frame line: another such copy, a buffer copy,
/// a fill, a texture, a step of ours.
#[cfg(feature = "diagnostics")]
pub(super) static READERS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

const ALL_BUF_SYNC: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
    D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_COPY.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0,
);

fn all_buf_access(res: &ID3D12Resource) -> D3D12_BARRIER_ACCESS {
    let base = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
        | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0;
    if crate::indirect::uav_capable(res) {
        D3D12_BARRIER_ACCESS(base | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0)
    } else {
        D3D12_BARRIER_ACCESS(base)
    }
}

/// Scoped buffer barrier ordering prior shader/copy writes to `res` before a
/// `COPY_SOURCE` read.
fn copy_src_pre_barrier(res: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    if crate::indirect::uav_capable(res) {
        crate::indirect::enhanced_buffer_barrier(
            res,
            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
        )
    } else {
        crate::indirect::enhanced_buffer_barrier(
            res,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
        )
    }
}

/// Scoped buffer barrier ordering prior reads and writes of `res` before a
/// `COPY_DEST` overwrite.
fn copy_dst_pre_barrier(res: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    crate::indirect::enhanced_buffer_barrier(
        res,
        ALL_BUF_SYNC,
        D3D12_BARRIER_SYNC_COPY,
        all_buf_access(res),
        D3D12_BARRIER_ACCESS_COPY_DEST,
    )
}

/// Scoped buffer barrier making `COPY_DEST` writes to `res` visible to
/// subsequent shaders, copies, index input, and `ExecuteIndirect`.
fn copy_dst_post_barrier(res: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    crate::indirect::enhanced_buffer_barrier(
        res,
        D3D12_BARRIER_SYNC_COPY,
        ALL_BUF_SYNC,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        all_buf_access(res),
    )
}

/// Emits scoped `D3D12_BUFFER_BARRIER`s when Enhanced Barriers are active,
/// falling back to [`wait_for_all`] only when Enhanced Barriers are unavailable.
///
/// # Safety
/// Open list; live resources referenced by `barriers`.
unsafe fn sync_buffers_or_wait_all(host: &Host, list: &rec::Rec, barriers: &[D3D12_BUFFER_BARRIER]) {
    if host.enhanced_barriers() && unsafe { list.enhanced_buffers(barriers) } {
        return;
    }
    // SAFETY: caller guarantees an open list.
    unsafe { wait_for_all(host, list) };
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    let enhanced = host.enhanced_barriers();
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// The host copy (or in-place title buffer) holding `[src, src + len)` on the
/// GPU: reading directly from it preserves GPU shader writes and avoids CPU
/// scratch staging overhead.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64)
        .filter(|s| s.written() || s.in_place())
        .or_else(|| crate::memory::copy_source(src as u64, len as u64))
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        match (&own, &scratch) {
            (Some(from), _) => {
                let offset = from.offset(src as u64);
                let same_buf = from.buffer.as_raw() == to.buffer.as_raw();
                let between = if same_buf {
                    let Some(b) = self.between(host, len as u64) else {
                        return false;
                    };
                    Some(b)
                } else {
                    None
                };
                // What the title's CPU wrote around and under both ranges goes first.
                to.refresh(self, dst as u64, len as u64);
                from.refresh(self, src as u64, len as u64);
                self.keep(&from.buffer);
                // SAFETY: an open list; live buffers (the list holds the copies
                // and its intermediate memory), ranges inside them.
                if let Some(between) = between {
                    unsafe {
                        sync_buffers_or_wait_all(host, &self.list, &[copy_src_pre_barrier(&from.buffer)]);
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.barriers(&[transition(
                            &between,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        sync_buffers_or_wait_all(host, &self.list, &[copy_dst_pre_barrier(&to.buffer)]);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                        sync_buffers_or_wait_all(host, &self.list, &[copy_dst_post_barrier(&to.buffer)]);
                    }
                } else {
                    unsafe {
                        sync_buffers_or_wait_all(
                            host,
                            &self.list,
                            &[copy_src_pre_barrier(&from.buffer), copy_dst_pre_barrier(&to.buffer)],
                        );
                        self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64);
                        sync_buffers_or_wait_all(host, &self.list, &[copy_dst_post_barrier(&to.buffer)]);
                    }
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => {
                // What the title's CPU wrote around and under it so far goes first.
                to.refresh(self, dst as u64, len as u64);
                // SAFETY: an open list; live buffers (the list holds the
                // copy and its scratch memory), ranges inside them.
                unsafe {
                    sync_buffers_or_wait_all(host, &self.list, &[copy_dst_pre_barrier(&to.buffer)]);
                    self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
                    sync_buffers_or_wait_all(host, &self.list, &[copy_dst_post_barrier(&to.buffer)]);
                }
            }
            (None, None) => return false,
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.has_placed = true;
        deferred.title_written();
        self.changed_something();
        true
    }

    /// Same-list GPU->CPU readback copy when `dst` has no host [`Shadow`] (e.g.
    /// a CPU readback buffer receiving dynamic BVH compacted sizes from a
    /// builder-written scratch buffer) while `src` holds live GPU shader writes.
    ///
    /// Copies on the GPU into a per-list 64 KiB readback slab after a UAV
    /// barrier; `read_back_buffers` lands the exact bytes into title memory at
    /// `dst` once the submission completes and before its fence signals.
    pub(crate) fn place_readback_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        const MAX_READBACK_COPY: usize = 64 << 10;
        if !on() || len == 0 || len > MAX_READBACK_COPY {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(from) = shaders_own(src, len) else {
            return false;
        };
        let Some((slab, slab_off)) = self.readback_slab(host, len) else {
            return false;
        };
        from.refresh(self, src as u64, len as u64);
        self.keep(&from.buffer);
        let src_off = from.offset(src as u64);
        // SAFETY: open command list; live GPU source buffer and readback slab
        // held until list reset; offsets and length verified inside both.
        unsafe {
            sync_buffers_or_wait_all(host, &self.list, &[copy_src_pre_barrier(&from.buffer)]);
            self.list.CopyBufferRegion(&slab, slab_off as u64, &from.buffer, src_off, len as u64);
        }
        self.defer_read_back_at(slab, slab_off, dst as *mut u8, [len, 1, len]);
        self.deferred().title_written();
        self.changed_something();
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        self.keep(&from.buffer);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            sync_buffers_or_wait_all(host, &self.list, &[copy_src_pre_barrier(&from.buffer)]);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.barriers(&[transition(
                &between,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            if !host.enhanced_barriers() {
                wait_for_all(host, &self.list);
            }
        }
        Some(between)
    }

    /// If an earlier `Step::Placed` in this list last wrote `[src, src + len)`
    /// and [`crate::port_rt`] cannot forward the read on the CPU, copies the
    /// range on the GPU into a dedicated list-owned buffer left in `after`.
    fn placed_between(
        &self,
        src: usize,
        len: usize,
        after: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES,
    ) -> Option<(ID3D12Resource, u64)> {
        if !on() || len == 0 {
            return None;
        }
        let host = host()?;
        let (from_shadow, offset) = {
            let deferred = self.deferred();
            if !deferred.has_placed {
                return None;
            }
            let idx = crate::port_rt::placed_gpu_source(
                deferred.copies.iter().enumerate().rev().map(|(i, step)| (i, super::step_seen(step))),
                src,
                len,
            )?;
            let Step::Placed(p) = &deferred.copies[idx] else {
                return None;
            };
            (p.shadow.clone(), p.shadow.offset(src as u64))
        };
        let between = self.between(host, len as u64)?;
        self.keep(&from_shadow.buffer);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            sync_buffers_or_wait_all(host, &self.list, &[copy_src_pre_barrier(&from_shadow.buffer)]);
            self.list.CopyBufferRegion(&between, 0, &from_shadow.buffer, offset, len as u64);
            self.list.barriers(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, after)]);
            if !host.enhanced_barriers() {
                wait_for_all(host, &self.list);
            }
        }
        let gpu = unsafe { between.GetGPUVirtualAddress() };
        Some((between, gpu))
    }

    /// Device-local copy (in `COMMON` state) of `[src, src + len)` from an
    /// earlier same-list `Step::Placed`, avoiding a CPU `Step::Fill`.
    pub(crate) fn placed_scratch(&self, src: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        self.placed_between(src, len, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON)
    }

    /// Texture-copy source variant of [`HostList::placed_scratch`] (in `COPY_SOURCE`).
    pub(crate) fn placed_copy_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        self.placed_between(src, len, D3D12_RESOURCE_STATE_COPY_SOURCE).map(|(b, _)| b)
    }

    /// A buffer on the card for this recording alone (pooled up to 16 MiB and
    /// recycled on [`HostList::reset`] after the submission completes).
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let alloc = len.max(1).next_multiple_of(1 << 16);
        if alloc <= SPARE_BETWEEN_MAX_ENTRY {
            let buffer = take_between_buffer(host, alloc)?;
            self.deferred().between.push((buffer.clone(), alloc));
            return Some(buffer);
        }
        let buffer = host.uav_buffer(alloc)?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

/// Whether fills of upload memory after a copy at its place read the copy's
/// bytes instead of waiting for flights (`VESPER_FILL_FORWARD`).
#[allow(dead_code)]
pub(super) fn forwarding() -> bool {
    crate::toggled!("VESPER_FILL_FORWARD")
}

/// Since the last frame line: fills that took their bytes from a copy at its
/// place ([`forward_fills`]).
#[allow(dead_code)]
pub(super) static FORWARDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What [`forwards`] looks at of a step.
#[derive(Clone, Copy, Debug)]
enum View {
    /// A copy at its place: where it puts its bytes, how many, and where its
    /// list holds them if it took them on the CPU at submission.
    Put { dst: usize, len: usize, from: Option<usize> },
    /// A write of `[at, at + len)`: a buffer copy, a shader's declared write.
    Writes { at: usize, len: usize },
    /// A step of ours: it may write anything.
    Run,
    /// A fill of upload memory out of `[src, src + len)`.
    Fill { src: usize, len: usize },
    /// Reads alone.
    Other,
}

impl View {
    #[allow(dead_code)]
    fn of(step: &Step) -> View {
        match step {
            Step::Placed(p) => View::Put { dst: p.dst, len: p.len, from: p.from },
            &Step::Copy(dst, _, len) => View::Writes { at: dst, len },
            &Step::GpuWrite(_, at, len) => View::Writes { at, len },
            Step::Run(_) => View::Run,
            &Step::Fill(_, src, len, _) => View::Fill { src, len },
            _ => View::Other,
        }
    }
}

/// Which fills of `runs` (each: whether its list is named twice in the
/// submission, its steps in order) take their bytes from a copy at its
/// place ([`forwarding`]); `blocked` says which fills would wait for
/// flights. Each: (the run's place, the step's place, where its bytes are).
fn forwards(runs: &[(bool, Vec<View>)], blocked: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize, usize)> {
    // The copies whose bytes still stand: (where, how many, where held).
    let mut puts: Vec<(usize, usize, usize)> = Vec::new();
    let mut moves = Vec::new();
    // What writes `[at, at + n)` leaves no copy's bytes standing there.
    let wrote = |puts: &mut Vec<(usize, usize, usize)>, at: usize, n: usize| puts.retain(|p| !(at < p.0 + p.1 && p.0 < at + n));
    for (k, (twice, steps)) in runs.iter().enumerate() {
        for (i, step) in steps.iter().enumerate() {
            match *step {
                View::Put { dst, len, from } => {
                    wrote(&mut puts, dst, len);
                    if let Some(from) = from {
                        puts.push((dst, len, from));
                    }
                }
                View::Writes { at, len } => wrote(&mut puts, at, len),
                View::Run => puts.clear(),
                // (A list named twice in a submission does its steps twice:
                // left alone.)
                View::Fill { src, len } if !twice && len > 0 && blocked(src, len) => {
                    if let Some(&(dst, _, from)) = puts.iter().rev().find(|p| p.0 <= src && src + len <= p.0 + p.1) {
                        moves.push((k, i, from + (src - dst)));
                    }
                }
                View::Fill { .. } | View::Other => {}
            }
        }
    }
    moves
}

/// [`forwarding`]: before anything looks at what the steps of `runs` read,
/// with flights that write `written` in the air, the fills that can take
/// their bytes from a copy at its place ahead of them read those instead.
#[allow(dead_code)]
pub(super) fn forward_fills(runs: &[&HostList], written: &[(usize, usize)]) {
    if !forwarding() || written.is_empty() {
        return;
    }
    let lists: Vec<usize> = runs.iter().map(|l| std::ptr::from_ref::<HostList>(l) as usize).collect();
    // One list's lock at a time: a submission may name a list twice.
    let views: Vec<(bool, Vec<View>)> = runs
        .iter()
        .enumerate()
        .map(|(k, list)| {
            let twice = lists.iter().filter(|&&l| l == lists[k]).count() > 1;
            (twice, list.deferred().copies.iter().map(View::of).collect())
        })
        .collect();
    let moves = forwards(&views, |src, len| read_blocked(written, src, len));
    for &(k, i, from) in &moves {
        if let Some(Step::Fill(_, src, ..)) = runs[k].deferred().copies.get_mut(i) {
            *src = from;
        }
    }
    FORWARDED.fetch_add(moves.len() as u64, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VESPER_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}

/// [`forwards`]: which fills take the bytes of a copy at its place ahead of
/// them, and which keep reading title memory.
#[cfg(test)]
mod forward_tests {
    use super::{View, forwards};

    fn put(dst: usize, len: usize, from: usize) -> View {
        View::Put { dst, len, from: Some(from) }
    }

    fn fill(src: usize, len: usize) -> View {
        View::Fill { src, len }
    }

    #[test]
    fn a_fill_behind_a_copy_takes_its_bytes() {
        let runs = vec![(false, vec![put(0x1000, 0xd0, 0x9000), View::Other, fill(0x1020, 0xb0)])];
        assert_eq!(forwards(&runs, |_, _| true), vec![(0, 2, 0x9020)]);
        // In a later list too.
        let runs = vec![(false, vec![put(0x1000, 0xd0, 0x9000)]), (false, vec![View::Other, fill(0x1000, 0xd0)])];
        assert_eq!(forwards(&runs, |_, _| true), vec![(1, 1, 0x9000)]);
    }

    #[test]
    fn fills_ahead_of_the_copy_keep_the_old_bytes() {
        let runs = vec![(false, vec![fill(0x1000, 0x20)]), (false, vec![fill(0x1040, 0x20), put(0x1000, 0xd0, 0x9000)])];
        assert!(forwards(&runs, |_, _| true).is_empty());
    }

    #[test]
    fn the_last_copy_ahead_of_the_fill_is_the_one_taken() {
        let runs = vec![(false, vec![put(0x1000, 0xd0, 0x9000), put(0x1000, 0xd0, 0xa000), fill(0x1010, 0x10)])];
        assert_eq!(forwards(&runs, |_, _| true), vec![(0, 2, 0xa010)]);
        // One that puts only part of the first leaves neither standing there.
        let runs = vec![(false, vec![put(0x1000, 0xd0, 0x9000), put(0x1080, 0x10, 0xa000), fill(0x1000, 0x10)])];
        assert!(forwards(&runs, |_, _| true).is_empty());
    }

    #[test]
    fn anything_that_may_change_the_bytes_leaves_the_fill_alone() {
        let alone = |steps: Vec<View>, twice: bool, blocked: bool| forwards(&[(twice, steps)], |_, _| blocked).is_empty();
        // A shader's declared write or a buffer copy in between.
        assert!(alone(vec![put(0x1000, 0xd0, 0x9000), View::Writes { at: 0x10cc, len: 4 }, fill(0x1000, 0xd0)], false, true));
        // A step of ours in between.
        assert!(alone(vec![put(0x1000, 0xd0, 0x9000), View::Run, fill(0x1000, 0xd0)], false, true));
        // A fill that reaches past the copy's bytes.
        assert!(alone(vec![put(0x1000, 0xd0, 0x9000), fill(0x1000, 0xe0)], false, true));
        // A copy that did not take its bytes on the CPU (out of a host copy).
        assert!(alone(vec![View::Put { dst: 0x1000, len: 0xd0, from: None }, fill(0x1000, 0xd0)], false, true));
        // A list named twice in the submission.
        assert!(alone(vec![put(0x1000, 0xd0, 0x9000), fill(0x1000, 0xd0)], true, true));
        // A fill that would not wait for flights: as before.
        assert!(alone(vec![put(0x1000, 0xd0, 0x9000), fill(0x1000, 0xd0)], false, false));
        // A write elsewhere leaves it standing.
        assert!(!alone(vec![put(0x1000, 0xd0, 0x9000), View::Writes { at: 0x10d0, len: 4 }, fill(0x1000, 0xd0)], false, true));
    }
}
