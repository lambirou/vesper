//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `VESPER_PARALLEL_LISTS=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU. Pending merged indirect draws are flushed first so no
/// state change or non-indirect command runs ahead of them.
#[cfg(windows)]
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    with_state_kind(this, true, f);
}

/// [`with_state`] for indirect executions themselves: adds to or opens a
/// pending merge run without flushing first (`flush_indirect` runs before
/// non-matching/clamped work).
#[cfg(windows)]
fn with_indirect_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    with_state_kind(this, false, f);
}

#[cfg(windows)]
thread_local! {
    /// Active chunk-scoped `(list_ptr, state_ptr)` lock held by `thin::translate`
    /// on this worker thread, letting [`with_state`] / [`flush_indirect`] borrow
    /// `draw::State` directly without per-call mutex lock/unlock.
    static ACTIVE_STATE: std::cell::Cell<Option<(usize, *mut crate::draw::State)>> =
        const { std::cell::Cell::new(None) };
}

/// Locks `this`'s draw state once for an entire translated chunk in [`thin`]
/// and exposes it via [`ACTIVE_STATE`]. Restores any outer slot on normal exit
/// or panic unwind BEFORE unlocking the mutex.
///
/// # Safety
/// `this` must be null or point to a live `List` for the entire duration of `f`.
#[cfg(windows)]
pub(super) unsafe fn with_chunk_state_lock<R>(this: This, f: impl FnOnce() -> R) -> R {
    if this.is_null() {
        return f();
    }
    // SAFETY: caller guarantees `this` points to a live `List` for `f`.
    let mutex = unsafe { &(*this.cast::<List>()).state };
    let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let state_ptr: *mut crate::draw::State = &mut *guard;
    struct Restore(Option<(usize, *mut crate::draw::State)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_STATE.with(|slot| slot.set(self.0));
        }
    }
    let prev = ACTIVE_STATE.with(|slot| slot.replace(Some((this as usize, state_ptr))));
    let _restore = Restore(prev);
    f()
}

/// Borrows `this`'s `draw::State`, using the chunk-level TLS fast path when
/// locked by [`with_chunk_state_lock`], otherwise locking `List::state`.
#[cfg(windows)]
#[inline]
fn with_locked_state<R>(this: This, f: impl FnOnce(&mut crate::draw::State) -> R) -> R {
    let key = this as usize;
    let active = ACTIVE_STATE.with(|slot| match slot.get() {
        Some((ptr, state_ptr)) if ptr == key => {
            slot.set(None);
            Some(state_ptr)
        }
        _ => None,
    });
    if let Some(state_ptr) = active {
        struct Restore(usize, *mut crate::draw::State);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE_STATE.with(|slot| slot.set(Some((self.0, self.1))));
            }
        }
        let _restore = Restore(key, state_ptr);
        // SAFETY: an outer `with_chunk_state_lock` holds `(*this).state`'s
        // `MutexGuard` on this thread, and clearing `ACTIVE_STATE` prevents any
        // re-entrant aliasing `&mut State` borrow.
        return f(unsafe { &mut *state_ptr });
    }
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut guard)
}

#[cfg(windows)]
fn with_state_kind(
    this: This,
    flush: bool,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = host_list(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    with_locked_state(this, |state| {
        if flush {
            state.flush_indirect(list);
        }
        f(list, state);
    });
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Flushes pending merged indirect draws on commands that record directly onto
/// the host list without going through [`with_state`].
#[cfg(windows)]
fn flush_indirect(this: This) {
    let Some(list) = host_list(this) else { return };
    with_locked_state(this, |state| state.flush_indirect(list));
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` (64 submissions)
    /// allocator delay: preventing dynamic slot exhaustion at ~10k draws/frame.
    pub(crate) fn release_tables(&mut self) {
        self._state.tables_done();
    }

    pub(crate) fn drain_tables_into(&mut self, out: &mut Vec<(u64, u32, u32)>) {
        self._state.drain_tables_into(out);
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VESPER_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// Maximum idle [`HostList`]s retained in [`IDLE`].
/// Overridable via `VESPER_LIST_POOL_MAX`; otherwise tightened on <=32 GiB
/// hosts so idle command allocators don't pin gigabytes of driver memory.
#[cfg(windows)]
fn idle_max() -> usize {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("VESPER_LIST_POOL_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    });
    let cap = asked.unwrap_or(IDLE_MOST.0).min(IDLE_MOST.0);
    // Keep at least one full frame of live lists (~256) under normal/pressured
    // play so `vesper-submit` never destroys and recreates prelude allocators
    // every frame (+4.5 ms prelude / +1.5 ms deferred churn when capped <= 192).
    if crate::residency::critical_commit() {
        cap.min(96)
    } else if crate::residency::pressured() {
        cap.min(256)
    } else if crate::residency::limited_host_ram() {
        cap.min(320)
    } else {
        cap
    }
}

/// Releases excess idle [`HostList`]s above [`idle_max`], dropping outside the lock.
#[cfg(windows)]
pub(crate) fn trim() {
    thin::trim();
    let max = idle_max();
    let mut dropped = Vec::new();
    {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        while idle.0.len() > max {
            if let Some(item) = idle.0.pop() {
                idle.1 = idle.1.saturating_sub(item.1);
                dropped.push(item);
            }
        }
    }
    drop(dropped);
}

/// Whether host lists that have run are used again (on by default;
/// `VESPER_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_LIST_POOL").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
fn pool_on_create() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VESPER_LIST_CREATE_POOL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_LIST_CREATE_POOL").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
#[track_caller]
fn new_host_list() -> Option<crate::host::HostList> {
    match crate::host::host()?.new_list() {
        Ok(list) => Some(list),
        Err(e) => {
            tracing::warn!(error = %e, "no host command list");
            None
        }
    }
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _)) => Some(list),
        None => new_host_list(),
    }
}

/// Returns an unused, safe-to-reuse [`HostList`] (for example from a dropped
/// thin backing [`List`]) back to [`IDLE`] instead of destroying its D3D12
/// command list and allocator.
#[cfg(windows)]
pub(super) fn return_idle(host: crate::host::HostList) {
    if !pools() {
        return;
    }
    let max = idle_max();
    if IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= max {
        return;
    }
    host.reset_for_idle();
    let bytes = host.scratch_kept();
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    if idle.0.len() < max && idle.1 + bytes <= IDLE_MOST.1 {
        idle.0.push(Idle(host, bytes));
        idle.1 += bytes;
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    let max = idle_max();
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        drop(_state);
        drop(_uploads);
        if !ran.contains(&i) || IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= max {
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < max && idle.1 + bytes <= IDLE_MOST.1 {
            idle.0.push(Idle(host, bytes));
            idle.1 += bytes;
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    with_state(this, |_, state| state.dispatch_runs_close());
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records. Access only
    // disjoint fields (`host`, `earlier`, `gate`) via raw pointer so an outer
    // `with_chunk_state_lock` borrow of `List::state` stays sound.
    let list_ptr = this.cast_mut().cast::<List>();
    let Some(current) = (unsafe { (*list_ptr).host.as_ref() }) else {
        return;
    };
    if current.untouched() {
        // SAFETY: disjoint field `gate` on uniquely recorded list.
        unsafe { (*list_ptr).gate.push(wait) };
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        // SAFETY: disjoint field `gate` on uniquely recorded list.
        unsafe { (*list_ptr).gate.push(wait) };
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        // SAFETY: disjoint field `earlier` on uniquely recorded list.
        let parts = unsafe { (*list_ptr).earlier.len() } + 2;
        tracing::info!(parts, "a list is cut at a wait for a memory value");
    }
    // SAFETY: disjoint fields `host`, `gate`, `earlier` on uniquely recorded list.
    if let Some(done) = unsafe { (*list_ptr).host.replace(fresh) } {
        let waits = unsafe { std::mem::replace(&mut (*list_ptr).gate, vec![wait]) };
        unsafe { (*list_ptr).earlier.push(Part { waits, host: done }) };
    }
    // What the title set so far, on the new host list.
    // SAFETY: disjoint field `host` on uniquely recorded list.
    if let Some(host) = unsafe { (*list_ptr).host.as_ref() } {
        with_locked_state(this, |state| state.replay(host));
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        flush_indirect(this);
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        let Some(fresh) = fresh_list() else {
            continue;
        };
        // A fresh host list is already open and empty: mark it pristine so the
        // title's next Reset skips a redundant Close + Reset pair.
        fresh.mark_pristine();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        host.ensure_closed();
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        flush_indirect(this);
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let Some(fresh) = fresh_list() else {
            continue;
        };
        // A fresh host list is already open and empty: mark it pristine so the
        // title's next Reset skips a redundant Close + Reset pair.
        fresh.mark_pristine();
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = (*list).host.replace(fresh) else {
                continue;
            };
            host.ensure_closed();
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state =
                std::mem::take(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()));
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        // Thin replay materialization also creates this box. Taking a list
        // already reset after GPU completion preserves its private budget
        // and allocators instead of bypassing the idle pool every replay.
        host: if thin {
            None
        } else if pool_on_create() {
            fresh_list()
        } else {
            new_host_list()
        },
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        let list_ptr = this.cast_mut().cast::<List>();
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset. Access only disjoint fields
        // (`earlier`, `gate`) so an outer `with_chunk_state_lock` borrow of
        // `List::state` stays sound.
        unsafe {
            (*list_ptr).earlier.clear();
            (*list_ptr).gate.clear();
        }
    }
    #[cfg(windows)]
    with_state(this, |host, state| {
        host.reset();
        state.reset(pipeline);
    });
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(texture, wanted)),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether a legacy `D3D12_RESOURCE_BARRIER` on a title buffer requires
/// emitting a global `UAV_BARRIER(NULL)` synchronization on the host.
///
/// Skips aliasing barriers, split-barrier `BEGIN_ONLY` (`0x1`), console
/// `D3D12XBOX_RESOURCE_BARRIER_FLAG_PREVENT_PIPELINE_FLUSH` (`0x00010000`), and
/// pure read-to-read transition barriers (excluding `COMMON == 0`).
#[cfg_attr(not(windows), allow(dead_code))]
fn legacy_buffer_barrier_needs_sync(b: &Barrier) -> bool {
    const BEGIN_ONLY: u32 = 0x1;
    const PREVENT_PIPELINE_FLUSH: u32 = 0x0001_0000;
    const PC_STATE_MASK: u32 = 0x01ff_ffff;
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;

    if b.kind == 1 || (b.flags & (BEGIN_ONLY | PREVENT_PIPELINE_FLUSH)) != 0 {
        return false;
    }
    if b.kind == 0 {
        let state_before = ((b.second >> 32) as u32) & PC_STATE_MASK;
        let state_after = (b.last as u32) & PC_STATE_MASK;
        if state_before != 0
            && (state_before & WRITE_STATES) == 0
            && state_after != 0
            && (state_after & WRITE_STATES) == 0
        {
            return false;
        }
    }
    true
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        if count > 0 {
            with_state(this, |_, state| {
                state.synced();
                state.dispatch_runs_close();
            });
        } else {
            flush_indirect(this);
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for earlier shader writes unless it is a
        // split begin, PREVENT_PIPELINE_FLUSH, or pure read-to-read transition.
        if barriers.iter().any(|b| {
            legacy_buffer_barrier_needs_sync(b)
                && !b.first.is_null()
                && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.barriers(host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(texture, state);
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture (the list's states hold
        // it).
        unsafe { list.list.barriers(&[barrier]) };
    }
}

/// Appends `(key, before, after, payload)` into `out`, folding consecutive
/// transitions for the same `key` (`A -> B` + `B -> C` becomes `A -> C`, and
/// `A -> B` + `B -> A` is dropped) so one `ResourceBarrier` call never names
/// the same subresource twice.
#[cfg(windows)]
fn fold_transition<T: Copy>(
    out: &mut [(usize, u32, u32, T)],
    len: &mut usize,
    key: usize,
    before: u32,
    after: u32,
    payload: T,
) {
    if before == after {
        return;
    }
    if let Some(pos) = out[..*len].iter().position(|e| e.0 == key) {
        if out[pos].1 == after {
            out.copy_within(pos + 1..*len, pos);
            *len -= 1;
        } else {
            out[pos].2 = after;
        }
        return;
    }
    out[*len] = (key, before, after, payload);
    *len += 1;
}

/// Moves multiple title textures' host copies to their requested states in a
/// single batched `ResourceBarrier` call, folding duplicate-resource transitions.
#[cfg(windows)]
pub(crate) fn ensure_states(list: &crate::host::HostList, transitions: &[(This, u32)]) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_STATES as State, ID3D12Resource,
    };
    use windows::core::Interface;

    match transitions {
        [] => return,
        &[(resource, state)] => {
            ensure_state(list, resource, state);
            return;
        }
        _ => {}
    }

    const INLINE: usize = 16;
    if transitions.len() <= INLINE {
        let mut entries: [(usize, u32, u32, Option<&'static ID3D12Resource>); INLINE] =
            [(0, 0, 0, None); INLINE];
        let mut len = 0usize;
        for &(resource, state) in transitions {
            if let Some((texture, before)) = list.transition(resource, state) {
                let after = crate::host::legal_state(texture, state);
                let key = texture.as_raw() as usize;
                fold_transition(&mut entries, &mut len, key, before, after, Some(texture));
            }
        }
        if len == 0 {
            return;
        }
        let mut barriers: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; INLINE] =
            [const { std::mem::MaybeUninit::uninit() }; INLINE];
        for i in 0..len {
            let (_, before, after, texture) = entries[i];
            if let Some(texture) = texture {
                barriers[i].write(crate::host::transition(
                    texture,
                    State(before as i32),
                    State(after as i32),
                ));
            }
        }
        // SAFETY: `barriers[..len]` are all initialized (every pushed entry had `Some(texture)`);
        // open list and live textures.
        unsafe {
            let slice = std::slice::from_raw_parts(barriers.as_ptr().cast(), len);
            list.list.barriers(slice);
        }
        return;
    }

    let mut entries: Vec<(usize, u32, u32, &'static ID3D12Resource)> =
        Vec::with_capacity(transitions.len());
    for &(resource, state) in transitions {
        if let Some((texture, before)) = list.transition(resource, state) {
            let after = crate::host::legal_state(texture, state);
            let key = texture.as_raw() as usize;
            if before == after {
                continue;
            }
            if let Some(pos) = entries.iter().position(|e| e.0 == key) {
                if entries[pos].1 == after {
                    entries.remove(pos);
                } else {
                    entries[pos].2 = after;
                }
            } else {
                entries.push((key, before, after, texture));
            }
        }
    }
    if entries.is_empty() {
        return;
    }
    let barriers: Vec<D3D12_RESOURCE_BARRIER> = entries
        .into_iter()
        .map(|(_, before, after, texture)| {
            crate::host::transition(texture, State(before as i32), State(after as i32))
        })
        .collect();
    // SAFETY: an open list and live textures.
    unsafe { list.list.barriers(&barriers) };
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if list.place_copy(to as usize, from as usize, len)
        || list.place_readback_copy(to as usize, from as usize, len)
    {
        with_state(this, |_, state| state.copied());
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    {
        flush_indirect(this);
        if let Some(list) = host_list(this)
            && let Some(to) = buffer_range(dst, dst_offset, len)
            && let Some(from) = buffer_range(src, src_offset, len)
        {
            with_state(this, |_, s| s.dispatch_runs_close());
            buffer_copy(this, list, to, from, len as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    {
        with_state(this, |_, s| s.dispatch_runs_close());
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_states(list, &[(dst, COPY_DEST), (src, COPY_SOURCE)]);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        with_state(this, |_, s| s.dispatch_runs_close());
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VESPER_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let buffer = match list.place_source(data as usize, bytes as usize).or_else(|| {
                crate::port_rt::on()
                    .then(|| list.placed_copy_source(data as usize, bytes as usize))
                    .flatten()
            }) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => buffer,
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    buffer
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(texture) {
                crate::texture::upload(list, src.resource, texture);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`VESPER_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on character skin were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("VESPER_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    if src.kind == FOOTPRINT {
            ensure_state(list, dst.resource, COPY_DEST);
        } else {
            ensure_states(list, &[(src.resource, COPY_SOURCE), (dst.resource, COPY_DEST)]);
        }
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, to);
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if src.kind == FOOTPRINT {
            ensure_state(list, dst.resource, COPY_DEST);
        } else {
            ensure_states(list, &[(src.resource, COPY_SOURCE), (dst.resource, COPY_DEST)]);
        }
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VESPER_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(texture) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        with_state(this, |_, s| s.dispatch_runs_close());
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_states(list, &[(dst, RESOLVE_DEST), (src, RESOLVE_SOURCE)]);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        flush_indirect(this);
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.barriers(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        flush_indirect(this);
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    {
        flush_indirect(this);
        if let Some(list) = host_list(this)
            && dst != 0
            && src != 0
        {
            with_state(this, |_, s| s.dispatch_runs_close());
            let len = len as usize;
            if list.place_copy(dst as usize, src as usize, len) {
                with_state(this, |_, state| state.copied());
                return;
            }
            list.defer(move || {
                if crate::texture::committed(src as *const u8, len)
                    && crate::texture::committed(dst as *const u8, len)
                {
                    // SAFETY: both ranges are committed title memory.
                    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                }
            });
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        const FLUSH_RANGE_ALL: u64 = 0xFFFF_FFFF_FF00;
        let mut plan = decode_sync_shape(flags, control);
        if matches!(plan, SyncPlan::Skip) {
            if flags != 0 {
                crate::host::rec::GROUP_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return;
        }
        if smart_barriers()
            && host_list(this).is_some_and(|list| !list.list.gpu_dirty())
        {
            if is_redundant_cache_sync(flags) {
                crate::host::rec::GROUP_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            if is_cache_pfp_sync(flags)
                && let Some(list) = host_list(this)
            {
                const SYNC_VERTEX_SHADING: u32 = 0x8;
                const SYNC_PIXEL_SHADING: u32 = 0x10;
                const SYNC_COMPUTE_SHADING: u32 = 0x80;
                const SYNC_ALL_SHADING: u32 = 0x1000;
                const PURE_SHADING_SYNC: u32 = SYNC_VERTEX_SHADING
                    | SYNC_PIXEL_SHADING
                    | SYNC_COMPUTE_SHADING
                    | SYNC_ALL_SHADING;
                const SYNC_INDEX_INPUT: u32 = 0x4;
                const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
                const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
                const ACCESS_INDEX_BUFFER: u32 = 0x4;
                const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;

                let sync_before = list
                    .list
                    .held_global_sync_before()
                    .map(|s| s.0 as u32)
                    .filter(|&sb| sb != 0 && (sb & !PURE_SHADING_SYNC) == 0)
                    .unwrap_or(SYNC_ALL_SHADING);
                plan = SyncPlan::Barrier {
                    desc: GlobalBarrierDesc {
                        sync_before,
                        sync_after: SYNC_EXECUTE_INDIRECT | SYNC_INDEX_INPUT,
                        access_before: ACCESS_UNORDERED_ACCESS,
                        access_after: ACCESS_INDIRECT_ARGUMENT | ACCESS_INDEX_BUFFER,
                    },
                    covers_all_uavs: false,
                };
            }
        }
        with_state(this, |_, state| {
            state.synced();
            state.dispatch_runs_close();
        });
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS, D3D12_BARRIER_SYNC, D3D12_GLOBAL_BARRIER,
                D3D12_RESOURCE_BARRIER,
            };
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            if smart_barriers()
                && let SyncPlan::Barrier { desc, .. } = plan
                && crate::host::host().is_some_and(|h| h.enhanced_barriers())
            {
                // Always widen indirect-argument sync targets for both Vesper's
                // compute indirect clamper AND `VESPER_MESH_LAUNCH=1`'s
                // Amplification Shader (`SYNC_VERTEX_SHADING | ACCESS_SHADER_RESOURCE`).
                let desc = widen_for_indirect_clamp(desc);
                // Range narrowing: when the title specifies a concrete buffer range
                // that resolves cleanly to one existing host shadow buffer, emit a
                // scoped `D3D12_BUFFER_BARRIER` instead of a global barrier.
                if address != 0
                    && size != 0
                    && size != FLUSH_RANGE_ALL
                    && desc.access_before != 0
                    && desc.access_after != 0
                    && let Some(shadow) = crate::shadow::peek(address, size)
                    && crate::indirect::uav_capable(&shadow.buffer)
                {
                    list.keep_shadow(&shadow);
                    let buf_barrier = crate::indirect::enhanced_buffer_barrier(
                        &shadow.buffer,
                        D3D12_BARRIER_SYNC(desc.sync_before as i32),
                        D3D12_BARRIER_SYNC(desc.sync_after as i32),
                        D3D12_BARRIER_ACCESS(desc.access_before as i32),
                        D3D12_BARRIER_ACCESS(desc.access_after as i32),
                    );
                    // SAFETY: open list; `shadow.buffer` is kept alive by `list.keep`.
                    if unsafe { list.list.enhanced_buffers(&[buf_barrier]) } {
                        return;
                    }
                }
                // SAFETY: open list; `enhanced_global` normalizes sync/access pairs.
                if unsafe {
                    list.list.enhanced_global(D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC(desc.sync_before as i32),
                        SyncAfter: D3D12_BARRIER_SYNC(desc.sync_after as i32),
                        AccessBefore: D3D12_BARRIER_ACCESS(desc.access_before as i32),
                        AccessAfter: D3D12_BARRIER_ACCESS(desc.access_after as i32),
                    })
                } {
                    return;
                }
            }
            // SAFETY: the same layout; no resource named.
            let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
            // SAFETY: an open list.
            unsafe { list.list.barriers(&[barrier]) };
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_indirect_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VESPER_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VESPER_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    #[cfg(windows)]
    with_state(this, |_, state| state.dispatch_runs_close());
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

fn smart_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_SMART_BARRIERS").is_none_or(|v| v != "0"))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TitleBarrierGroup {
    kind: u32,
    num: u32,
    barriers: *const u8,
}

/// `D3D12_GLOBAL_BARRIER` layout (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GlobalBarrierDesc {
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
}

/// `D3D12_BUFFER_BARRIER` / console buffer barrier layout (40 bytes: `va`/`resource`
/// at `+0x10`, `offset` at `+0x18`, `size` at `+0x20`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferBarrierDesc {
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    pub(crate) resource: This,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// `D3D12_TEXTURE_BARRIER` layout (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureBarrierDesc {
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    pub(crate) layout_before: u32,
    pub(crate) layout_after: u32,
    pub(crate) resource: This,
    pub(crate) subresources: [u32; 6],
    pub(crate) flags: u32,
}

const _: () = {
    assert!(size_of::<GlobalBarrierDesc>() == 16);
    assert!(size_of::<BufferBarrierDesc>() == 40);
    assert!(std::mem::offset_of!(BufferBarrierDesc, offset) == 0x18);
    assert!(std::mem::offset_of!(BufferBarrierDesc, size) == 0x20);
    assert!(size_of::<TextureBarrierDesc>() == 64);
};

/// Widens an indirect-consumer barrier so Vesper's compute-based indirect
/// argument clamper (`COMPUTE_SHADING` + `SHADER_RESOURCE`) is also ordered.
#[allow(dead_code)]
pub(crate) fn widen_for_indirect_clamp(mut b: GlobalBarrierDesc) -> GlobalBarrierDesc {
    const SYNC_VERTEX_SHADING: u32 = 0x8;
    const SYNC_COMPUTE: u32 = 0x80;
    const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
    const ACCESS_COMMON: u32 = 0x0;
    const ACCESS_SHADER_RESOURCE: u32 = 0x80;
    const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
    const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
    if (b.sync_after & SYNC_EXECUTE_INDIRECT) != 0
        || (b.access_after != ACCESS_NO_ACCESS && (b.access_after & ACCESS_INDIRECT_ARGUMENT) != 0)
    {
        // Cover both the compute indirect clamper AND `VESPER_MESH_LAUNCH=1`'s
        // Amplification Shader (`SYNC_VERTEX_SHADING`) reading args via SRV.
        b.sync_after |= SYNC_COMPUTE | SYNC_VERTEX_SHADING;
        if b.access_after != ACCESS_COMMON && b.access_after != ACCESS_NO_ACCESS {
            b.access_after |= ACCESS_SHADER_RESOURCE;
        }
    }
    b
}

/// Decoded action for console pipeline `sync(flags, control, address, size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyncPlan {
    Skip,
    Barrier {
        desc: GlobalBarrierDesc,
        covers_all_uavs: bool,
    },
}

/// True when `flags` is a pure GL0/GL1/GL2/MCACHE cache writeback/invalidate
/// sync (such as Scarlett's 2nd-step `0xc380` / `0xc280` immediately after
/// `0x100000` / `0x700000`) with no `PFP_SYNC_ME`, no `SYNC_CPDMA`, no shader
/// partial flush, and no CB/DB flush/invalidate/idle. When no GPU work executed
/// since the prior global barrier (`!list.list.gpu_dirty()`), PC D3D12's prior
/// barrier already flushed/invalidated caches so this sync is redundant.
#[cfg_attr(not(windows), allow(dead_code))]
fn is_redundant_cache_sync(flags: u32) -> bool {
    const NOOP_CACHE_ONLY: u32 = 0x0000_0003 | 0x0000_0080;
    const CACHE_FLUSH_MASK: u32 = 0x0000_0010
        | 0x0000_0020
        | 0x0000_0100
        | 0x0000_0200
        | 0x0000_000c
        | 0x0000_0400
        | 0x0000_0800
        | 0x0000_1000
        | 0x0000_4000
        | 0x0000_8000;
    (flags & CACHE_FLUSH_MASK) != 0 && (flags & !(CACHE_FLUSH_MASK | NOOP_CACHE_ONLY)) == 0
}

/// True when `flags` is a pure GL0/GL1/GL2/MCACHE cache writeback/invalidate
/// sync PLUS `FLAG_PFP_SYNC_ME` (such as Scarlett's 2nd-step `0xc3c0`
/// immediately after `0x100000` / `0x700000`), with no `SYNC_CPDMA`, no shader
/// partial flush, and no CB/DB flush/invalidate/idle. When `!gpu_dirty()`,
/// emitting a narrow PFP-only barrier lets it coalesce into the held shader
/// flush without widening `SyncBefore` or adding `SYNC_COPY`.
#[cfg_attr(not(windows), allow(dead_code))]
fn is_cache_pfp_sync(flags: u32) -> bool {
    const NOOP_CACHE_ONLY: u32 = 0x0000_0003 | 0x0000_0080;
    const FLAG_PFP_SYNC_ME: u32 = 0x0000_0040;
    const CACHE_FLUSH_MASK: u32 = 0x0000_0010
        | 0x0000_0020
        | 0x0000_0100
        | 0x0000_0200
        | 0x0000_000c
        | 0x0000_0400
        | 0x0000_0800
        | 0x0000_1000
        | 0x0000_4000
        | 0x0000_8000;
    (flags & CACHE_FLUSH_MASK) != 0
        && (flags & FLAG_PFP_SYNC_ME) != 0
        && (flags & !(CACHE_FLUSH_MASK | FLAG_PFP_SYNC_ME | NOOP_CACHE_ONLY)) == 0
}

fn decode_sync_shape(flags: u32, _control: u32) -> SyncPlan {
    const SYNC_ALL: u32 = 0x1;
    const SYNC_INDEX_INPUT: u32 = 0x4;
    const SYNC_VERTEX_SHADING: u32 = 0x8;
    const SYNC_PIXEL_SHADING: u32 = 0x10;
    const SYNC_COMPUTE_SHADING: u32 = 0x80;
    const SYNC_COPY: u32 = 0x200;
    const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
    const SYNC_ALL_SHADING: u32 = 0x1000;

    const ACCESS_COMMON: u32 = 0x0;
    const ACCESS_VERTEX_BUFFER: u32 = 0x1;
    const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
    const ACCESS_INDEX_BUFFER: u32 = 0x4;
    const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
    const ACCESS_SHADER_RESOURCE: u32 = 0x80;
    const ACCESS_STREAM_OUTPUT: u32 = 0x100;
    const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
    const ACCESS_COPY_DEST: u32 = 0x400;
    const ACCESS_COPY_SOURCE: u32 = 0x800;

    const SHADING_NON_LAYOUT_ACCESS: u32 = ACCESS_UNORDERED_ACCESS
        | ACCESS_SHADER_RESOURCE
        | ACCESS_CONSTANT_BUFFER
        | ACCESS_VERTEX_BUFFER;
    const PFP_SYNC: u32 = SYNC_EXECUTE_INDIRECT | SYNC_INDEX_INPUT;
    const PFP_ACCESS: u32 = ACCESS_INDIRECT_ARGUMENT | ACCESS_INDEX_BUFFER;

    // Scarlett `D3D12XBOX_SYNC_FLAGS` bit definitions.
    const FLAG_ICACHE_MASK: u32 = 0x0000_0003; // INVALIDATE (0x1) | RANGE (0x2) | MARGIN (0x3)
    const FLAG_GL1_RANGE_MASK: u32 = 0x0000_000c; // GL1_RANGE (0x8) | GL1_MARGIN (0xc)
    const FLAG_MCACHE_WB: u32 = 0x0000_0010;
    const FLAG_MCACHE_INV: u32 = 0x0000_0020;
    const FLAG_PFP_SYNC_ME: u32 = 0x0000_0040;
    const FLAG_KCACHE_INV: u32 = 0x0000_0080;
    const FLAG_VCACHE_INV: u32 = 0x0000_0100; // == GL0_INVALIDATE
    const FLAG_GL1_INV: u32 = 0x0000_0200;
    const FLAG_GL2_INV_UNSHARED: u32 = 0x0000_0400;
    const FLAG_GL2_VOLATILE: u32 = 0x0000_0800;
    const FLAG_GL2_RANGE: u32 = 0x0000_1000;
    const FLAG_GL2_INV: u32 = 0x0000_4000;
    const FLAG_GL2_WB: u32 = 0x0000_8000;
    const FLAG_SYNC_CPDMA: u32 = 0x0002_0000;
    const FLAG_CB_DATA_FLUSH: u32 = 0x0004_0000;
    const FLAG_DB_DATA_FLUSH: u32 = 0x0008_0000;
    const FLAG_CS_PARTIAL_FLUSH: u32 = 0x0010_0000;
    const FLAG_VS_PARTIAL_FLUSH: u32 = 0x0020_0000;
    const FLAG_PS_PARTIAL_FLUSH: u32 = 0x0040_0000;
    const FLAG_STREAMOUT_FLUSH: u32 = 0x0080_0000;
    const FLAG_BASE_COHERENCY: u32 = 0x0100_0000;
    const FLAG_CB_INVALIDATE: u32 = 0x0200_0000;
    const FLAG_DB_INVALIDATE: u32 = 0x0400_0000;
    const FLAG_CB_META_FLUSH: u32 = 0x0800_0000;
    const FLAG_DB_META_FLUSH: u32 = 0x1000_0000;
    const FLAG_DB_COHERENCY: u32 = 0x2000_0000;
    const FLAG_CB_COHERENCY: u32 = 0x4000_0000;
    const FLAG_IDLE: u32 = 0x8000_0000;

    const NOOP_CACHE_ONLY: u32 = FLAG_ICACHE_MASK | FLAG_KCACHE_INV;
    const BOP_ALL_SHADERS: u32 =
        FLAG_CS_PARTIAL_FLUSH | FLAG_VS_PARTIAL_FLUSH | FLAG_PS_PARTIAL_FLUSH;
    const SHADER_FLUSH_MASK: u32 = BOP_ALL_SHADERS | FLAG_STREAMOUT_FLUSH;
    const CACHE_FLUSH_MASK: u32 = FLAG_MCACHE_WB
        | FLAG_MCACHE_INV
        | FLAG_VCACHE_INV
        | FLAG_GL1_INV
        | FLAG_GL1_RANGE_MASK
        | FLAG_GL2_INV_UNSHARED
        | FLAG_GL2_VOLATILE
        | FLAG_GL2_RANGE
        | FLAG_GL2_INV
        | FLAG_GL2_WB;
    const CB_DB_FLUSH_OR_IDLE: u32 = FLAG_CB_DATA_FLUSH
        | FLAG_DB_DATA_FLUSH
        | FLAG_CB_META_FLUSH
        | FLAG_DB_META_FLUSH
        | FLAG_CB_COHERENCY
        | FLAG_DB_COHERENCY
        | FLAG_BASE_COHERENCY
        | FLAG_IDLE;
    const CB_DB_INVALIDATE: u32 = FLAG_CB_INVALIDATE | FLAG_DB_INVALIDATE;

    // Hardware-internal instruction / scalar-constant cache invalidations alone
    // (or empty flags) are no-ops on PC D3D12.
    if flags == 0 || (flags & !NOOP_CACHE_ONLY) == 0 {
        return SyncPlan::Skip;
    }

    // Explicit CB/DB data/meta flush, coherency, or full pipe IDLE requires
    // full `COMMON` global visibility so RT/DS writes reach bindless reads.
    if (flags & CB_DB_FLUSH_OR_IDLE) != 0 {
        return SyncPlan::Barrier {
            desc: GlobalBarrierDesc {
                sync_before: SYNC_ALL,
                sync_after: SYNC_ALL,
                access_before: ACCESS_COMMON,
                access_after: ACCESS_COMMON,
            },
            covers_all_uavs: true,
        };
    }

    // CB/DB cache invalidate alone orders prior shader/copy writes before
    // subsequent RT/DS writes without nuking `SyncBefore`.
    if (flags & CB_DB_INVALIDATE) != 0 {
        return SyncPlan::Barrier {
            desc: GlobalBarrierDesc {
                sync_before: SYNC_ALL_SHADING | SYNC_COPY,
                sync_after: SYNC_ALL,
                access_before: ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
                access_after: ACCESS_COMMON,
            },
            covers_all_uavs: true,
        };
    }

    // Pure `PFP_SYNC_ME` only stalls command-processor prefetch (ExecuteIndirect / Index).
    if (flags & !(FLAG_PFP_SYNC_ME | NOOP_CACHE_ONLY)) == 0 {
        return SyncPlan::Barrier {
            desc: GlobalBarrierDesc {
                sync_before: SYNC_ALL_SHADING,
                sync_after: PFP_SYNC,
                access_before: ACCESS_UNORDERED_ACCESS,
                access_after: PFP_ACCESS,
            },
            covers_all_uavs: false,
        };
    }

    // Pure `SYNC_CPDMA` (with optional `PFP_SYNC_ME` / no-op cache bits) syncs copy writes.
    if (flags & !(FLAG_SYNC_CPDMA | FLAG_PFP_SYNC_ME | NOOP_CACHE_ONLY)) == 0 {
        let mut sync_after = SYNC_COPY | SYNC_ALL_SHADING | SYNC_EXECUTE_INDIRECT;
        let mut access_after = ACCESS_COPY_SOURCE
            | ACCESS_SHADER_RESOURCE
            | ACCESS_UNORDERED_ACCESS
            | ACCESS_INDIRECT_ARGUMENT;
        if (flags & FLAG_PFP_SYNC_ME) != 0 {
            sync_after |= SYNC_INDEX_INPUT;
            access_after |= ACCESS_INDEX_BUFFER;
        }
        return SyncPlan::Barrier {
            desc: GlobalBarrierDesc {
                sync_before: SYNC_COPY,
                sync_after,
                access_before: ACCESS_COPY_DEST,
                access_after,
            },
            covers_all_uavs: false,
        };
    }

    // Pure shader partial flushes (`BOP_CS` / `BOP_VS` / `BOP_PS` / `STREAMOUT_FLUSH`)
    // without layout-exclusive `ACCESS_RENDER_TARGET` or `ACCESS_COMMON` poisoning.
    // When `FLAG_PFP_SYNC_ME == 0` (and `FLAG_SYNC_CPDMA == 0`), narrow `SyncAfter`
    // to `SYNC_ALL_SHADING` (and shader-compatible accesses) instead of stalling
    // `EXECUTE_INDIRECT | INDEX_INPUT | COPY`.
    if (flags & !(SHADER_FLUSH_MASK | FLAG_PFP_SYNC_ME | NOOP_CACHE_ONLY)) == 0 {
        let has_pfp = (flags & FLAG_PFP_SYNC_ME) != 0;
        let (sync_after, access_after) = if has_pfp {
            (SYNC_ALL_SHADING | PFP_SYNC, SHADING_NON_LAYOUT_ACCESS | PFP_ACCESS)
        } else {
            (SYNC_ALL_SHADING, SHADING_NON_LAYOUT_ACCESS)
        };
        let has_so = (flags & FLAG_STREAMOUT_FLUSH) != 0;
        if (flags & BOP_ALL_SHADERS) == BOP_ALL_SHADERS {
            let mut access_before = ACCESS_UNORDERED_ACCESS;
            if has_so {
                access_before |= ACCESS_STREAM_OUTPUT;
            }
            return SyncPlan::Barrier {
                desc: GlobalBarrierDesc {
                    sync_before: SYNC_ALL_SHADING,
                    sync_after,
                    access_before,
                    access_after,
                },
                covers_all_uavs: true,
            };
        }
        let mut sync_before = 0u32;
        let mut access_before = 0u32;
        if (flags & FLAG_CS_PARTIAL_FLUSH) != 0 {
            sync_before |= SYNC_COMPUTE_SHADING;
            access_before |= ACCESS_UNORDERED_ACCESS;
        }
        if (flags & FLAG_PS_PARTIAL_FLUSH) != 0 {
            sync_before |= SYNC_PIXEL_SHADING;
            access_before |= ACCESS_UNORDERED_ACCESS;
        }
        if (flags & FLAG_VS_PARTIAL_FLUSH) != 0 {
            sync_before |= SYNC_VERTEX_SHADING;
            access_before |= ACCESS_UNORDERED_ACCESS;
        }
        if has_so {
            sync_before |= SYNC_VERTEX_SHADING;
            access_before |= ACCESS_STREAM_OUTPUT;
        }
        return SyncPlan::Barrier {
            desc: GlobalBarrierDesc {
                sync_before,
                sync_after,
                access_before,
                access_after,
            },
            covers_all_uavs: false,
        };
    }

    // GL0/GL1/GL2/MCACHE flushes and GCR combinations (including `GCR_GLV`,
    // `GCR_GL1_GLV`, `GCR_GL1_GLV_GLK`), plus mixed shader+CPDMA or fallback:
    // omit `SYNC_COPY` / `ACCESS_COPY_*` whenever `FLAG_SYNC_CPDMA == 0`, and
    // only include `EXECUTE_INDIRECT | INDEX_INPUT` when `FLAG_PFP_SYNC_ME != 0`.
    let has_cpdma = (flags & FLAG_SYNC_CPDMA) != 0;
    let has_pfp = (flags & FLAG_PFP_SYNC_ME) != 0;
    let mut sync_before = SYNC_ALL_SHADING;
    let mut access_before = ACCESS_UNORDERED_ACCESS;
    if has_cpdma {
        sync_before |= SYNC_COPY;
        access_before |= ACCESS_COPY_DEST;
    }
    if (flags & FLAG_STREAMOUT_FLUSH) != 0 {
        access_before |= ACCESS_STREAM_OUTPUT;
    }
    let mut sync_after = SYNC_ALL_SHADING;
    let mut access_after = SHADING_NON_LAYOUT_ACCESS;
    if has_pfp {
        sync_after |= PFP_SYNC;
        access_after |= PFP_ACCESS;
    }
    if has_cpdma {
        sync_after |= SYNC_COPY;
        access_after |= ACCESS_COPY_SOURCE | ACCESS_COPY_DEST;
    }
    let covers_all_uavs = if (flags & CACHE_FLUSH_MASK) != 0 {
        (flags & (FLAG_GL2_WB | FLAG_GL2_INV)) != 0 && has_pfp
    } else {
        (flags & BOP_ALL_SHADERS) == BOP_ALL_SHADERS
            || (flags & !(SHADER_FLUSH_MASK | FLAG_SYNC_CPDMA | FLAG_PFP_SYNC_ME | NOOP_CACHE_ONLY)) != 0
    };
    SyncPlan::Barrier {
        desc: GlobalBarrierDesc {
            sync_before,
            sync_after,
            access_before,
            access_after,
        },
        covers_all_uavs,
    }
}

/// Condensed representation of a title's `barrier_groups` call for execution on
/// the host command list (computed at record time so thin command streams keep
/// zero dangling pointers to title memory).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BarrierSummary {
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    pub(crate) flags: u8,
}

impl BarrierSummary {
    const NEEDS_SYNC: u8 = 1 << 0;
    const COMMON_BEFORE: u8 = 1 << 1;
    const COMMON_AFTER: u8 = 1 << 2;
    const FALLBACK_UAV: u8 = 1 << 3;

    pub(crate) const fn pack_words(&self) -> [u64; 2] {
        [
            (self.sync_before as u64) | ((self.sync_after as u64) << 32),
            (self.access_before as u64) | ((self.access_after as u64) << 32),
        ]
    }

    pub(crate) const fn unpack_words(flags: u8, w1: u64, w2: u64) -> Self {
        Self {
            sync_before: w1 as u32,
            sync_after: (w1 >> 32) as u32,
            access_before: w2 as u32,
            access_after: (w2 >> 32) as u32,
            flags,
        }
    }

    pub(crate) const fn needs_sync(&self) -> bool {
        self.flags & Self::NEEDS_SYNC != 0
    }

    pub(crate) const fn fallback_uav(&self) -> bool {
        self.flags & Self::FALLBACK_UAV != 0
    }

    #[cfg(windows)]
    pub(crate) fn to_global_barrier(self) -> windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER {
        crate::host::rec::sanitize_global_barrier(
            self.sync_before,
            self.sync_after,
            self.access_before,
            self.access_after,
            self.flags & Self::COMMON_BEFORE != 0,
            self.flags & Self::COMMON_AFTER != 0,
        )
    }
}

/// Pre-validated, host-address-resolved buffer barrier extracted from a title
/// `D3D12_BUFFER_BARRIER` (`g.kind == 2`) for scoped `D3D12_BUFFER_BARRIER`
/// emission (including across thin parallel command streams without storing
/// raw title resource pointers).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScopedBufferBarrier {
    pub(crate) address: u64,
    pub(crate) size: u64,
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
}

const _: () = {
    assert!(size_of::<ScopedBufferBarrier>() == 32);
    assert!(align_of::<ScopedBufferBarrier>() == 8);
};

/// Classifies concrete write-to-read texture transitions that can be handled
/// cleanly via per-texture `ensure_state` instead of a global `SYNC_ALL` nuke:
/// - `RT / DS_WRITE -> SRV` (with optional `DS_READ`)
/// - `RT / DS_WRITE -> COPY_SOURCE`
/// - `COPY_DEST -> SRV` (with optional `DS_READ`)
///
/// Intentionally does NOT match `SRV -> RT/DS` so bindless SRV reads are never
/// reordered against render-target writes via prelude transitions.
#[cfg_attr(not(windows), allow(dead_code))]
fn classify_texture_direct_transition(sb: u32, sa: u32, ab: u32, aa: u32) -> Option<u32> {
    const SYNC_NONE: u32 = 0;
    const SYNC_SPLIT: u32 = 0x8000_0000;
    const ACCESS_COMMON: u32 = 0;
    const ACCESS_RT: u32 = 0x8;
    const ACCESS_DS_WRITE: u32 = 0x20;
    const ACCESS_DS_READ: u32 = 0x40;
    const ACCESS_SRV: u32 = 0x80;
    const ACCESS_COPY_DEST: u32 = 0x400;
    const ACCESS_COPY_SOURCE: u32 = 0x800;
    const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
    const DEPTH_READ: u32 = 0x20;
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const COPY_SOURCE: u32 = 0x800;

    if sb == SYNC_SPLIT || sa == SYNC_SPLIT || sb == SYNC_NONE || sa == SYNC_NONE {
        return None;
    }
    if ab == ACCESS_COMMON || ab == ACCESS_NO_ACCESS || aa == ACCESS_COMMON || aa == ACCESS_NO_ACCESS {
        return None;
    }
    let from_rt_or_ds =
        (ab & (ACCESS_RT | ACCESS_DS_WRITE)) != 0 && (ab & !(ACCESS_RT | ACCESS_DS_WRITE)) == 0;
    let from_copy_dest = ab == ACCESS_COPY_DEST;
    let to_srv = (aa & ACCESS_SRV) != 0 && (aa & !(ACCESS_SRV | ACCESS_DS_READ)) == 0;
    let to_copy_source = aa == ACCESS_COPY_SOURCE;
    if (from_rt_or_ds || from_copy_dest) && to_srv {
        Some(if (aa & ACCESS_DS_READ) != 0 {
            DEPTH_READ | SHADER_RESOURCE
        } else {
            SHADER_RESOURCE
        })
    } else if from_rt_or_ds && to_copy_source {
        Some(COPY_SOURCE)
    } else {
        None
    }
}

/// Sentinel state stored in `tex_transitions: &[(This, u32)]` to request a
/// resource-scoped `D3D12_RESOURCE_BARRIER_TYPE_UAV(pResource)` instead of a
/// state transition (bit 31 is never used by `D3D12_RESOURCE_STATES`, so thin
/// command streams encode both cleanly in the existing `(This, u32)` array).
#[cfg_attr(not(windows), allow(dead_code))]
const TEX_UAV_BARRIER: u32 = 0x8000_0000;

/// When a `TextureBarrierDesc` is a concrete `RT/DS_WRITE -> SRV`,
/// `RT/DS_WRITE -> COPY_SOURCE`, `COPY_DEST -> SRV`, or single-texture
/// `UAV -> UAV` (on a non-depth-twin texture with `ALLOW_UNORDERED_ACCESS`)
/// barrier on a known host texture, returns `(resource, target_host_state_or_uav)`
/// so the caller can emit a per-texture transition or resource-scoped UAV
/// barrier instead of a global barrier.
#[cfg(windows)]
fn texture_rt_ds_to_srv(tex: &TextureBarrierDesc) -> Option<(This, u32)> {
    const SYNC_NONE: u32 = 0;
    const SYNC_SPLIT: u32 = 0x8000_0000;
    const ACCESS_UAV: u32 = 0x10;
    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;

    if tex.resource.is_null() {
        return None;
    }
    if let Some(state) = classify_texture_direct_transition(
        tex.sync_before,
        tex.sync_after,
        tex.access_before,
        tex.access_after,
    ) {
        crate::resource::host_resource(tex.resource)?;
        return Some((tex.resource, state));
    }
    // Concrete single-texture `UAV -> UAV`: scope to per-resource UAV barrier
    // only with a strict `ALLOW_UNORDERED_ACCESS (0x4)` guard and never for
    // depth twins (whose host depth texture lacks `ALLOW_UNORDERED_ACCESS`).
    if tex.sync_before != SYNC_NONE
        && tex.sync_before != SYNC_SPLIT
        && tex.sync_after != SYNC_NONE
        && tex.sync_after != SYNC_SPLIT
        && tex.access_before == ACCESS_UAV
        && tex.access_after == ACCESS_UAV
        && crate::resource::is_resource(tex.resource)
        && !crate::resource::depth_and_unordered(tex.resource)
        && crate::resource::twin_resource(tex.resource).is_none()
        && let Some(copy) = crate::resource::host_copy(tex.resource)
        && (copy.flags() & ALLOW_UNORDERED_ACCESS) != 0
    {
        return Some((tex.resource, TEX_UAV_BARRIER));
    }
    None
}

/// Validates and normalizes sync/access bits for a concrete scoped
/// `D3D12_BUFFER_BARRIER` — including single-buffer acquire
/// (`sb == SYNC_NONE || ab == ACCESS_NO_ACCESS`) and release
/// (`sa == SYNC_NONE || aa == ACCESS_NO_ACCESS`) barriers — widening
/// indirect/VB/IB targets for Vesper's compute clamper, Amplification Shader
/// mesh launcher, and raw SRV reads. Returns `None` for `SYNC_SPLIT`,
/// `COMMON` on concrete sides, layout-exclusive, or unknown access bits so
/// the caller falls back to the global barrier summary.
#[cfg_attr(not(windows), allow(dead_code))]
fn normalize_scoped_buffer_sync(mut sb: u32, mut sa: u32, mut ab: u32, mut aa: u32) -> Option<GlobalBarrierDesc> {
    const SYNC_NONE: u32 = 0;
    const SYNC_COPY: u32 = 0x200;
    const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
    const SYNC_ALL_SHADING: u32 = 0x1000;
    const SYNC_SPLIT: u32 = 0x8000_0000;
    const ACCESS_COMMON: u32 = 0;
    const ACCESS_VB: u32 = 0x1;
    const ACCESS_IB: u32 = 0x4;
    const ACCESS_RT: u32 = 0x8;
    const ACCESS_UAV: u32 = 0x10;
    const ACCESS_DS_WRITE: u32 = 0x20;
    const ACCESS_DS_READ: u32 = 0x40;
    const ACCESS_SRV: u32 = 0x80;
    const ACCESS_INDIRECT: u32 = 0x200;
    const ACCESS_COPY_DEST: u32 = 0x400;
    const ACCESS_COPY_SOURCE: u32 = 0x800;
    const ACCESS_RESOLVE_DEST: u32 = 0x1000;
    const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
    const ACCESS_SHADING_RATE: u32 = 0x10000;
    const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
    const KNOWN_ACCESS: u32 = 0x1_ffff;
    const LAYOUT_EXCLUSIVE: u32 = ACCESS_RT
        | ACCESS_DS_WRITE
        | ACCESS_DS_READ
        | ACCESS_RESOLVE_DEST
        | ACCESS_RESOLVE_SOURCE
        | ACCESS_SHADING_RATE;

    if sb == SYNC_SPLIT || sa == SYNC_SPLIT {
        return None;
    }
    let acquire = sb == SYNC_NONE || ab == ACCESS_NO_ACCESS;
    let release = sa == SYNC_NONE || aa == ACCESS_NO_ACCESS;
    if acquire && release {
        return None;
    }
    if acquire {
        if sa == SYNC_NONE || aa == ACCESS_COMMON || aa == ACCESS_NO_ACCESS {
            return None;
        }
        sb = SYNC_ALL_SHADING | SYNC_COPY;
        ab = ACCESS_UAV | ACCESS_COPY_DEST;
    } else if release {
        if sb == SYNC_NONE || ab == ACCESS_COMMON || ab == ACCESS_NO_ACCESS {
            return None;
        }
        sa = SYNC_ALL_SHADING | SYNC_COPY | SYNC_EXECUTE_INDIRECT;
        aa = ACCESS_SRV | ACCESS_UAV | ACCESS_COPY_SOURCE | ACCESS_INDIRECT;
    } else if ab == ACCESS_COMMON || aa == ACCESS_COMMON {
        return None;
    }
    if ((ab | aa) & (!KNOWN_ACCESS | LAYOUT_EXCLUSIVE)) != 0 {
        return None;
    }
    let mut desc = widen_for_indirect_clamp(GlobalBarrierDesc {
        sync_before: sb,
        sync_after: sa,
        access_before: ab,
        access_after: aa,
    });
    if desc.access_after & (ACCESS_VB | ACCESS_IB) != 0 {
        desc.sync_after |= SYNC_ALL_SHADING;
        desc.access_after |= ACCESS_SRV;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC,
            D3D12_GLOBAL_BARRIER,
        };
        let norm = crate::host::rec::normalize_global_barrier(D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(desc.sync_before as i32),
            SyncAfter: D3D12_BARRIER_SYNC(desc.sync_after as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(desc.access_before as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(desc.access_after as i32),
        });
        if norm.AccessBefore == D3D12_BARRIER_ACCESS_COMMON
            || norm.AccessAfter == D3D12_BARRIER_ACCESS_COMMON
        {
            return None;
        }
        desc = GlobalBarrierDesc {
            sync_before: norm.SyncBefore.0 as u32,
            sync_after: norm.SyncAfter.0 as u32,
            access_before: norm.AccessBefore.0 as u32,
            access_after: norm.AccessAfter.0 as u32,
        };
    }
    Some(desc)
}

/// Conservatively scopes a `BufferBarrierDesc` (`g.kind == 2`) to a single
/// UAV-capable host shadow buffer. Returns `None` (falling back to global
/// accumulation) if Enhanced Barriers are unavailable, sync/access bits are
/// `COMMON`/`NO_ACCESS`/layout-exclusive, the resource pointer is not a live
/// title buffer, offset/size straddle or exceed the buffer, or no single
/// UAV-capable host shadow holds the entire range.
#[cfg(windows)]
fn scope_buffer_barrier(buf: &BufferBarrierDesc) -> Option<ScopedBufferBarrier> {
    if buf.resource.is_null() || !crate::host::host().is_some_and(|h| h.enhanced_barriers()) {
        return None;
    }
    let desc = normalize_scoped_buffer_sync(
        buf.sync_before,
        buf.sync_after,
        buf.access_before,
        buf.access_after,
    )?;
    if !crate::resource::is_resource(buf.resource) {
        return None;
    }
    let (base, buf_len) = crate::resource::buffer_bytes(buf.resource)?;
    if base.is_null() || buf_len == 0 || buf.offset >= buf_len {
        return None;
    }
    let avail = buf_len - buf.offset;
    let len = if buf.size == u64::MAX {
        avail
    } else if buf.size == 0 || buf.size > avail {
        return None;
    } else {
        buf.size
    };
    let address = (base as u64).checked_add(buf.offset)?;
    let shadow = crate::shadow::peek(address, len)?;
    if !crate::indirect::uav_capable(&shadow.buffer) {
        return None;
    }
    Some(ScopedBufferBarrier {
        address,
        size: len,
        sync_before: desc.sync_before,
        sync_after: desc.sync_after,
        access_before: desc.access_before,
        access_after: desc.access_after,
    })
}

/// Parses Scarlett Enhanced Barrier groups (`GLOBAL` = 16 B, `TEXTURE` = 64 B,
/// `BUFFER` = 40 B) and determines whether any shader write-to-use or UAV
/// hazard requires synchronization on the host command list.
///
/// Pure read-to-read transitions and non-UAV texture layout transitions are
/// omitted because `HostList::transition` / `ensure_state` already emits
/// explicit host texture resource transitions before draws/copies.
#[cfg(test)]
pub(crate) fn summarize_barrier_groups(count: u32, groups: *const u8) -> BarrierSummary {
    summarize_barrier_groups_inner(count, groups, None, None)
}

fn summarize_barrier_groups_inner(
    count: u32,
    groups: *const u8,
    mut tex_transitions: Option<&mut Vec<(This, u32)>>,
    mut buf_barriers: Option<&mut Vec<ScopedBufferBarrier>>,
) -> BarrierSummary {
    const SYNC_NONE: u32 = 0;
    const SYNC_ALL: u32 = 0x1;
    const SYNC_COMPUTE: u32 = 0x80;
    const SYNC_INDIRECT: u32 = 0x800;
    const SYNC_ALL_SHADING: u32 = 0x1000;
    const SYNC_SPLIT: u32 = 0x8000_0000;

    const ACCESS_COMMON: u32 = 0;
    const ACCESS_VB: u32 = 0x1;
    const ACCESS_IB: u32 = 0x4;
    const ACCESS_RT: u32 = 0x8;
    const ACCESS_UAV: u32 = 0x10;
    const ACCESS_DS_WRITE: u32 = 0x20;
    const ACCESS_DS_READ: u32 = 0x40;
    const ACCESS_SRV: u32 = 0x80;
    const ACCESS_SO: u32 = 0x100;
    const ACCESS_INDIRECT: u32 = 0x200;
    const ACCESS_COPY_DEST: u32 = 0x400;
    const ACCESS_RESOLVE_DEST: u32 = 0x1000;
    const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
    const ACCESS_RT_AS_WRITE: u32 = 0x8000;
    const ACCESS_SHADING_RATE: u32 = 0x10000;
    const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

    const LAYOUT_UNDEFINED: u32 = 0xffff_ffff;
    const TEXTURE_FLAG_DISCARD: u32 = 0x1;
    const LAYOUT_EXCLUSIVE: u32 = ACCESS_RT
        | ACCESS_DS_WRITE
        | ACCESS_DS_READ
        | ACCESS_RESOLVE_DEST
        | ACCESS_RESOLVE_SOURCE
        | ACCESS_SHADING_RATE;

    const BUFFER_WRITE: u32 = ACCESS_UAV | ACCESS_COPY_DEST | ACCESS_SO | ACCESS_RT_AS_WRITE;
    const GLOBAL_WRITE: u32 = BUFFER_WRITE | ACCESS_RT | ACCESS_DS_WRITE | ACCESS_RESOLVE_DEST;
    const WAR_WRITE: u32 =
        ACCESS_UAV | ACCESS_RT | ACCESS_DS_WRITE | ACCESS_COPY_DEST | ACCESS_RESOLVE_DEST | ACCESS_RT_AS_WRITE;
    const ACQUIRE_TARGET: u32 = ACCESS_UAV
        | ACCESS_RT
        | ACCESS_DS_WRITE
        | ACCESS_SRV
        | ACCESS_COPY_DEST
        | ACCESS_RESOLVE_DEST
        | ACCESS_INDIRECT;

    let mut out = BarrierSummary::default();
    if count == 0 {
        return out;
    }
    if groups.is_null() {
        out.flags = BarrierSummary::NEEDS_SYNC | BarrierSummary::FALLBACK_UAV;
        return out;
    }

    let accumulate = |out: &mut BarrierSummary, mut sb: u32, mut sa: u32, ab: u32, aa: u32| {
        const SYNC_VERTEX_SHADING: u32 = 0x8;
        let aa_layout = aa != ACCESS_NO_ACCESS && (aa & LAYOUT_EXCLUSIVE) != 0;
        let ab_layout = ab != ACCESS_NO_ACCESS && (ab & LAYOUT_EXCLUSIVE) != 0;
        // Vesper's indirect argument clamp runs as a compute SRV pass AND
        // `VESPER_MESH_LAUNCH=1` launches via Amplification Shader (`SYNC_VERTEX_SHADING`)
        // reading args via root SRV; widen indirect targets for both.
        if (sa & SYNC_INDIRECT != 0) || (aa & ACCESS_INDIRECT != 0) {
            sa |= SYNC_COMPUTE | SYNC_VERTEX_SHADING;
            if aa != ACCESS_COMMON && aa != ACCESS_NO_ACCESS && !aa_layout {
                // Keep COMMON/NO_ACCESS unmasked; otherwise include SRV for raw reads.
                out.access_after |= ACCESS_SRV;
            }
        }
        // Translated VS/MS stages may read vertex/index buffers as raw SRVs.
        if aa & (ACCESS_VB | ACCESS_IB) != 0 {
            sa |= SYNC_ALL_SHADING;
            if aa != ACCESS_COMMON && aa != ACCESS_NO_ACCESS && !aa_layout {
                out.access_after |= ACCESS_SRV;
            }
        }
        // D3D12 Enhanced Global Barriers forbid `LAYOUT_EXCLUSIVE` and `NO_ACCESS` /
        // `SYNC_NONE`, but DO allow concrete `SyncBefore`/`SyncAfter` paired with
        // `ACCESS_COMMON`. Handle `before` and `after` independently so a concrete
        // sync stage (e.g. `RENDER_TARGET`, `DEPTH_STENCIL`) stays scoped instead
        // of promoting to `SYNC_ALL`.
        if sb == SYNC_NONE || sb == SYNC_SPLIT {
            sb = SYNC_ALL;
            out.flags |= BarrierSummary::COMMON_BEFORE;
        } else if ab == ACCESS_COMMON || ab == ACCESS_NO_ACCESS || ab_layout {
            out.flags |= BarrierSummary::COMMON_BEFORE;
        } else {
            out.access_before |= ab;
        }
        if sa == SYNC_NONE || sa == SYNC_SPLIT {
            sa = SYNC_ALL;
            out.flags |= BarrierSummary::COMMON_AFTER;
        } else if aa == ACCESS_COMMON || aa == ACCESS_NO_ACCESS || aa_layout {
            out.flags |= BarrierSummary::COMMON_AFTER;
        } else {
            out.access_after |= aa;
        }
        out.sync_before |= sb;
        if out.sync_before & SYNC_ALL != 0 {
            out.sync_before = SYNC_ALL;
        }
        out.sync_after |= sa;
        if out.sync_after & SYNC_ALL != 0 {
            out.sync_after = SYNC_ALL;
        }
        out.flags |= BarrierSummary::NEEDS_SYNC;
    };

    let n = count.min(256) as usize;
    let group_ptr = groups.cast::<TitleBarrierGroup>();
    for i in 0..n {
        // SAFETY: caller's array of `count` valid `TitleBarrierGroup` records.
        let g = unsafe { std::ptr::read_unaligned(group_ptr.add(i)) };
        if g.num == 0 {
            continue;
        }
        if g.barriers.is_null() {
            out.flags |= BarrierSummary::NEEDS_SYNC | BarrierSummary::FALLBACK_UAV;
            continue;
        }
        let stride: usize = match g.kind {
            0 => 16, // D3D12_GLOBAL_BARRIER
            1 => 64, // D3D12_TEXTURE_BARRIER
            2 => 40, // D3D12_BUFFER_BARRIER
            _ => {
                out.flags |= BarrierSummary::NEEDS_SYNC | BarrierSummary::FALLBACK_UAV;
                continue;
            }
        };
        let items = g.num.min(4096) as usize;
        for j in 0..items {
            // SAFETY: caller's `g.num` barrier structs of `stride` bytes each;
            // the first 16 bytes of Global, Texture, and Buffer barriers are
            // always `[SyncBefore, SyncAfter, AccessBefore, AccessAfter]`.
            let ([sb, sa, ab, aa], tex_discard_or_undef, buf_desc) = if g.kind == 1 {
                let tex = unsafe {
                    std::ptr::read_unaligned(g.barriers.add(j * stride).cast::<TextureBarrierDesc>())
                };
                #[cfg(windows)]
                if let Some(sink) = tex_transitions.as_deref_mut()
                    && let Some(tr) = texture_rt_ds_to_srv(&tex)
                {
                    sink.push(tr);
                    continue;
                }
                (
                    [tex.sync_before, tex.sync_after, tex.access_before, tex.access_after],
                    tex.layout_before == LAYOUT_UNDEFINED || (tex.flags & TEXTURE_FLAG_DISCARD) != 0,
                    None,
                )
            } else if g.kind == 2 {
                let buf = unsafe {
                    std::ptr::read_unaligned(g.barriers.add(j * stride).cast::<BufferBarrierDesc>())
                };
                (
                    [buf.sync_before, buf.sync_after, buf.access_before, buf.access_after],
                    false,
                    Some(buf),
                )
            } else {
                (
                    unsafe { std::ptr::read_unaligned(g.barriers.add(j * stride).cast::<[u32; 4]>()) },
                    false,
                    None,
                )
            };
            if sa == SYNC_SPLIT {
                continue;
            }
            let split_end = sb == SYNC_SPLIT;
            let acquire = !split_end && (sb == SYNC_NONE || ab == ACCESS_NO_ACCESS);
            let release = !split_end && (sa == SYNC_NONE || aa == ACCESS_NO_ACCESS);
            let include = if split_end {
                sa != SYNC_NONE && aa != ACCESS_NO_ACCESS
            } else if acquire && release {
                false
            } else if acquire {
                // An acquire from `LAYOUT_UNDEFINED` or with `FLAG_DISCARD` has no
                // prior contents to flush and does not need upstream `SYNC_ALL`/`COMMON_BEFORE`.
                !tex_discard_or_undef && (aa == ACCESS_COMMON || (aa & ACQUIRE_TARGET != 0))
            } else if release {
                ab == ACCESS_COMMON || (ab & WAR_WRITE != 0)
            } else {
                match g.kind {
                    0 => {
                        ab == ACCESS_COMMON
                            || aa == ACCESS_COMMON
                            || (ab & GLOBAL_WRITE != 0)
                            || (aa & WAR_WRITE != 0)
                    }
                    // Bindless SRV reads (`ResourceDescriptorHeap[idx]`) never call
                    // `HostList::transition`, so RTV/DSV <-> SRV texture barriers MUST
                    // remain ordered (e.g., `PS_BakeDecorations` character faces, G-buffer,
                    // shadows, lighting/reflection targets).
                    1 => {
                        ab == ACCESS_COMMON
                            || aa == ACCESS_COMMON
                            || (ab & (ACCESS_RT | ACCESS_DS_WRITE | ACCESS_UAV | ACCESS_COPY_DEST | ACCESS_RESOLVE_DEST) != 0)
                            || (aa & WAR_WRITE != 0)
                    }
                    2 => {
                        ab == ACCESS_COMMON
                            || aa == ACCESS_COMMON
                            || (ab & BUFFER_WRITE != 0)
                            || (aa & (WAR_WRITE | ACCESS_SO) != 0)
                    }
                    _ => false,
                }
            };
            if include {
                #[cfg(windows)]
                if let Some(buf) = buf_desc
                    && let Some(sink) = buf_barriers.as_deref_mut()
                    && let Some(scoped) = scope_buffer_barrier(&buf)
                {
                    sink.push(scoped);
                    continue;
                }
                #[cfg(not(windows))]
                let _ = buf_desc;
                accumulate(&mut out, sb, sa, ab, aa);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (&mut tex_transitions, &mut buf_barriers);
    out
}

/// Executes a pre-summarized `barrier_groups` call onto the host command list.
#[allow(dead_code)]
pub(crate) fn apply_barrier_summary(this: This, count: u32, summary: BarrierSummary) {
    apply_barrier_summary_with_extras(this, count, summary, &[], &[]);
}

pub(crate) fn apply_barrier_summary_with_extras(
    this: This,
    count: u32,
    summary: BarrierSummary,
    tex_transitions: &[(This, u32)],
    buf_barriers: &[ScopedBufferBarrier],
) {
    // Diagnostics: counted, and left out under `VESPER_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        if smart_barriers() {
            let has_extras = !tex_transitions.is_empty() || !buf_barriers.is_empty();
            if !has_extras && !summary.needs_sync() {
                flush_indirect(this);
                crate::host::rec::GROUP_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            with_state(this, |_, state| {
                state.synced();
                state.dispatch_runs_close();
            });
            let mut needs_legacy_fallback = false;
            if !tex_transitions.is_empty() {
                if tex_transitions.iter().any(|&(_, st)| st == TEX_UAV_BARRIER) {
                    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
                    let mut state_trs: Vec<(This, u32)> = Vec::new();
                    let mut uav_barriers: Vec<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER> =
                        Vec::new();
                    for &(res, st) in tex_transitions {
                        if st == TEX_UAV_BARRIER {
                            if crate::resource::is_resource(res)
                                && !crate::resource::depth_and_unordered(res)
                                && crate::resource::twin_resource(res).is_none()
                                && let Some(copy) = crate::resource::host_copy(res)
                                && (copy.flags() & ALLOW_UNORDERED_ACCESS) != 0
                            {
                                list.keep(&copy.texture);
                                uav_barriers.push(crate::host::uav_barrier(&copy.texture));
                            } else {
                                needs_legacy_fallback = true;
                            }
                        } else {
                            state_trs.push((res, st));
                        }
                    }
                    if !state_trs.is_empty() {
                        ensure_states(list, &state_trs);
                    }
                    if !uav_barriers.is_empty() {
                        // SAFETY: open list; every resource is kept alive via `list.keep` above
                        // and verified to carry `ALLOW_UNORDERED_ACCESS`.
                        unsafe { list.list.barriers(&uav_barriers) };
                    }
                } else {
                    ensure_states(list, tex_transitions);
                }
            }
            if !buf_barriers.is_empty() {
                use windows::Win32::Graphics::Direct3D12::{
                    D3D12_BARRIER_ACCESS, D3D12_BARRIER_SYNC, D3D12_BUFFER_BARRIER,
                    D3D12_GLOBAL_BARRIER,
                };
                let enhanced_on = crate::host::host().is_some_and(|h| h.enhanced_barriers());
                let mut resolved: Vec<D3D12_BUFFER_BARRIER> =
                    Vec::with_capacity(buf_barriers.len());
                for b in buf_barriers {
                    if enhanced_on
                        && let Some(shadow) = crate::shadow::peek(b.address, b.size)
                        && shadow.uav_capable()
                    {
                        list.keep(&shadow.buffer);
                        resolved.push(crate::indirect::enhanced_buffer_barrier(
                            &shadow.buffer,
                            D3D12_BARRIER_SYNC(b.sync_before as i32),
                            D3D12_BARRIER_SYNC(b.sync_after as i32),
                            D3D12_BARRIER_ACCESS(b.access_before as i32),
                            D3D12_BARRIER_ACCESS(b.access_after as i32),
                        ));
                    } else if enhanced_on {
                        // Shadow disappeared between thin record and translate (e.g.
                        // `in_place_let_go`): fall back conservatively to global barrier.
                        // SAFETY: open list; `enhanced_global` normalizes & coalesces.
                        if !unsafe {
                            list.list.enhanced_global(D3D12_GLOBAL_BARRIER {
                                SyncBefore: D3D12_BARRIER_SYNC(b.sync_before as i32),
                                SyncAfter: D3D12_BARRIER_SYNC(b.sync_after as i32),
                                AccessBefore: D3D12_BARRIER_ACCESS(b.access_before as i32),
                                AccessAfter: D3D12_BARRIER_ACCESS(b.access_after as i32),
                            })
                        } {
                            needs_legacy_fallback = true;
                        }
                    } else {
                        needs_legacy_fallback = true;
                    }
                }
                if !resolved.is_empty()
                    // SAFETY: open list; every buffer is kept alive via `list.keep` above.
                    && !unsafe { list.list.enhanced_buffers(&resolved) }
                {
                    needs_legacy_fallback = true;
                }
            }
            if !summary.needs_sync() {
                if !needs_legacy_fallback {
                    return;
                }
                crate::host::rec::GROUP_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                if !needs_legacy_fallback
                    && !summary.fallback_uav()
                    && crate::host::host().is_some_and(|h| h.enhanced_barriers())
                    && unsafe { list.list.enhanced_global(summary.to_global_barrier()) }
                {
                    return;
                }
                crate::host::rec::GROUP_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            with_state(this, |_, state| {
                state.synced();
                state.dispatch_runs_close();
            });
        }
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.barriers(&[barrier]) };
    }
    #[cfg(not(windows))]
    let _ = (this, count, summary, tex_transitions, buf_barriers);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(windows)]
    {
        let mut tex_transitions = Vec::new();
        let mut buf_barriers = Vec::new();
        let smart = smart_barriers();
        let summary = summarize_barrier_groups_inner(
            count,
            groups,
            smart.then_some(&mut tex_transitions),
            smart.then_some(&mut buf_barriers),
        );
        apply_barrier_summary_with_extras(this, count, summary, &tex_transitions, &buf_barriers);
    }
    #[cfg(not(windows))]
    apply_barrier_summary(this, count, summarize_barrier_groups(count, groups));
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VESPER_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VESPER_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records. Access
        // only disjoint fields (`host`, `earlier`, `gate`) via raw pointer so
        // an outer `with_chunk_state_lock` borrow of `List::state` stays sound.
        let list_ptr = this.cast_mut().cast::<List>();
        let Some(current) = (unsafe { (*list_ptr).host.as_ref() }) else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        current.close();
        // SAFETY: disjoint fields `host`, `gate`, `earlier` on uniquely recorded list.
        if let Some(done) = unsafe { (*list_ptr).host.replace(fresh) } {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = unsafe { std::mem::take(&mut (*list_ptr).gate) };
            unsafe { (*list_ptr).earlier.push(Part { waits, host: done }) };
        }
        // SAFETY: disjoint field `host` on uniquely recorded list.
        if let Some(host) = unsafe { (*list_ptr).host.as_ref() } {
            with_locked_state(this, |state| state.replay(host));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(all(test, windows))]
mod factory_pool_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    #[test]
    fn barrier_summary_filters_reads_and_widens_indirect_and_vertex_targets() {
        const SYNC_ALL: u32 = 0x1;
        const SYNC_VS: u32 = 0x8;
        const SYNC_PS: u32 = 0x10;
        const SYNC_CS: u32 = 0x80;
        const SYNC_RT: u32 = 0x40;
        const SYNC_COPY: u32 = 0x200;
        const SYNC_INDIRECT: u32 = 0x800;
        const SYNC_ALL_SHADING: u32 = 0x1000;
        const SYNC_SPLIT: u32 = 0x8000_0000;

        const ACCESS_COMMON: u32 = 0;
        const ACCESS_VB: u32 = 0x1;
        const ACCESS_RT: u32 = 0x8;
        const ACCESS_UAV: u32 = 0x10;
        const ACCESS_DS_WRITE: u32 = 0x20;
        const ACCESS_SRV: u32 = 0x80;
        const ACCESS_INDIRECT: u32 = 0x200;
        const ACCESS_COPY_DEST: u32 = 0x400;
        const ACCESS_RESOLVE_DEST: u32 = 0x1000;
        const ACCESS_RT_AS_WRITE: u32 = 0x8000;
        const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

        #[repr(C)]
        struct Tex([u32; 16]);
        #[repr(C)]
        struct Buf([u32; 10]);

        let tex_barriers = [
            Tex([SYNC_RT, SYNC_PS, ACCESS_RT, ACCESS_SRV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            Tex([SYNC_ALL, SYNC_PS, ACCESS_DS_WRITE, ACCESS_SRV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ];
        let tex_groups = [TitleBarrierGroup {
            kind: 1,
            num: tex_barriers.len() as u32,
            barriers: tex_barriers.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(tex_groups.len() as u32, tex_groups.as_ptr().cast());
        assert!(s.needs_sync(), "RTV/DSV -> SRV texture barriers must stay ordered for bindless reads");

        let tex_ro = [Tex([SYNC_PS, SYNC_CS, ACCESS_SRV, ACCESS_SRV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_tex_ro = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: tex_ro.as_ptr().cast(),
        }];
        assert!(!summarize_barrier_groups(1, g_tex_ro.as_ptr().cast()).needs_sync(), "read-to-read texture barrier skipped");

        let tex_uav_srv = [Tex([SYNC_CS, SYNC_PS, ACCESS_UAV, ACCESS_SRV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_tex_uav_srv = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: tex_uav_srv.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(1, g_tex_uav_srv.as_ptr().cast());
        assert!(s.needs_sync());
        assert_eq!((s.sync_before, s.sync_after, s.access_before, s.access_after), (SYNC_CS, SYNC_PS, ACCESS_UAV, ACCESS_SRV));

        let tex_copy_srv = [Tex([SYNC_COPY, SYNC_PS, ACCESS_COPY_DEST, ACCESS_SRV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_tex_copy_srv = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: tex_copy_srv.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(1, g_tex_copy_srv.as_ptr().cast());
        assert!(s.needs_sync());
        assert_eq!((s.sync_before, s.sync_after, s.access_before, s.access_after), (SYNC_COPY, SYNC_PS, ACCESS_COPY_DEST, ACCESS_SRV));

        let tex_uav = [Tex([SYNC_CS, SYNC_CS, ACCESS_UAV, ACCESS_UAV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_tex_uav = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: tex_uav.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(1, g_tex_uav.as_ptr().cast());
        assert!(s.needs_sync());
        assert_eq!((s.sync_before, s.sync_after, s.access_before, s.access_after), (SYNC_CS, SYNC_CS, ACCESS_UAV, ACCESS_UAV));

        let buf_ro = [Buf([SYNC_CS, SYNC_INDIRECT, ACCESS_SRV, ACCESS_INDIRECT, 0, 0, 0, 0, 0, 0])];
        let g_buf_ro = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: buf_ro.as_ptr().cast(),
        }];
        assert!(!summarize_barrier_groups(1, g_buf_ro.as_ptr().cast()).needs_sync());

        let buf_ind = [Buf([SYNC_CS, SYNC_INDIRECT, ACCESS_UAV, ACCESS_INDIRECT, 0, 0, 0, 0, 0, 0])];
        let g_buf_ind = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: buf_ind.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(1, g_buf_ind.as_ptr().cast());
        assert!(s.needs_sync());
        assert_eq!(s.sync_after, SYNC_INDIRECT | SYNC_CS | SYNC_VS);
        assert_eq!(s.access_after, ACCESS_INDIRECT | ACCESS_SRV);

        let buf_vb = [Buf([SYNC_CS, SYNC_VS, ACCESS_UAV, ACCESS_VB, 0, 0, 0, 0, 0, 0])];
        let g_buf_vb = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: buf_vb.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(1, g_buf_vb.as_ptr().cast());
        assert!(s.needs_sync());
        assert_eq!(s.sync_after, SYNC_VS | SYNC_ALL_SHADING);
        assert_eq!(s.access_after, ACCESS_VB | ACCESS_SRV);

        let split_begin = [Buf([SYNC_CS, SYNC_SPLIT, ACCESS_UAV, ACCESS_COMMON, 0, 0, 0, 0, 0, 0])];
        let g_sb = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: split_begin.as_ptr().cast(),
        }];
        assert!(!summarize_barrier_groups(1, g_sb.as_ptr().cast()).needs_sync());

        let split_end = [Buf([SYNC_SPLIT, SYNC_CS, ACCESS_UAV, ACCESS_SRV, 0, 0, 0, 0, 0, 0])];
        let g_se = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: split_end.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(1, g_se.as_ptr().cast());
        assert!(s.needs_sync());
        assert_eq!(s.sync_before, SYNC_ALL);

        let split_end_buf = [Buf([SYNC_SPLIT, SYNC_CS, ACCESS_NO_ACCESS, ACCESS_UAV, 0, 0, 0, 0, 0, 0])];
        let g_se_buf = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: split_end_buf.as_ptr().cast(),
        }];
        let s = summarize_barrier_groups(1, g_se_buf.as_ptr().cast());
        assert!(s.needs_sync());
        assert_eq!(s.sync_before, SYNC_ALL);
        assert_eq!(s.sync_after, SYNC_CS);
        assert_eq!(s.access_after, ACCESS_UAV);
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
            };
            let g = s.to_global_barrier();
            assert_eq!(g.SyncBefore, D3D12_BARRIER_SYNC_ALL);
            assert_eq!(g.AccessBefore, D3D12_BARRIER_ACCESS_COMMON);
            assert_eq!(g.SyncAfter, D3D12_BARRIER_SYNC(SYNC_CS as i32));
            assert_eq!(g.AccessAfter, D3D12_BARRIER_ACCESS_COMMON);
        }

        let split_end_tex = [Tex([SYNC_SPLIT, SYNC_PS, ACCESS_NO_ACCESS, ACCESS_SRV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_se_tex = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: split_end_tex.as_ptr().cast(),
        }];
        let s_tex = summarize_barrier_groups(1, g_se_tex.as_ptr().cast());
        assert!(s_tex.needs_sync());
        assert_eq!((s_tex.sync_before, s_tex.sync_after, s_tex.access_after), (SYNC_ALL, SYNC_PS, ACCESS_SRV));
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
            };
            let g = s_tex.to_global_barrier();
            assert_eq!(g.SyncBefore, D3D12_BARRIER_SYNC_ALL);
            assert_eq!(g.AccessBefore, D3D12_BARRIER_ACCESS_COMMON);
            assert_eq!(g.SyncAfter, D3D12_BARRIER_SYNC(SYNC_PS as i32));
            assert_eq!(g.AccessAfter, D3D12_BARRIER_ACCESS_COMMON);
        }

        let common_pair = [Buf([SYNC_CS, SYNC_PS, ACCESS_COMMON, ACCESS_COMMON, 0, 0, 0, 0, 0, 0])];
        let g_common = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: common_pair.as_ptr().cast(),
        }];
        let s_common = summarize_barrier_groups(1, g_common.as_ptr().cast());
        assert!(s_common.needs_sync());
        assert_eq!((s_common.sync_before, s_common.sync_after), (SYNC_CS, SYNC_PS));

        let rtas_buf = [Buf([SYNC_CS, SYNC_CS, ACCESS_RT_AS_WRITE, ACCESS_SRV, 0, 0, 0, 0, 0, 0])];
        let g_rtas = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: rtas_buf.as_ptr().cast(),
        }];
        assert!(summarize_barrier_groups(1, g_rtas.as_ptr().cast()).needs_sync());

        let resolve_tex = [Tex([SYNC_COPY, SYNC_PS, ACCESS_RESOLVE_DEST, ACCESS_SRV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_resolve = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: resolve_tex.as_ptr().cast(),
        }];
        assert!(summarize_barrier_groups(1, g_resolve.as_ptr().cast()).needs_sync());

        let war_tex = [Tex([SYNC_PS, SYNC_CS, ACCESS_SRV, ACCESS_UAV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_war_tex = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: war_tex.as_ptr().cast(),
        }];
        let s_war_tex = summarize_barrier_groups(1, g_war_tex.as_ptr().cast());
        assert!(s_war_tex.needs_sync());
        assert_eq!(
            (s_war_tex.sync_before, s_war_tex.sync_after, s_war_tex.access_before, s_war_tex.access_after),
            (SYNC_PS, SYNC_CS, ACCESS_SRV, ACCESS_UAV)
        );
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{D3D12_BARRIER_ACCESS, D3D12_BARRIER_SYNC};
            let g = s_war_tex.to_global_barrier();
            assert_eq!(g.SyncBefore, D3D12_BARRIER_SYNC(SYNC_PS as i32));
            assert_eq!(g.SyncAfter, D3D12_BARRIER_SYNC(SYNC_CS as i32));
            assert_eq!(g.AccessBefore, D3D12_BARRIER_ACCESS(ACCESS_SRV as i32));
            assert_eq!(g.AccessAfter, D3D12_BARRIER_ACCESS(ACCESS_UAV as i32));
        }

        let war_rt_uav = [Tex([SYNC_RT, SYNC_CS, ACCESS_RT, ACCESS_UAV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_war_rt = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: war_rt_uav.as_ptr().cast(),
        }];
        let s_war_rt = summarize_barrier_groups(1, g_war_rt.as_ptr().cast());
        assert!(s_war_rt.needs_sync());
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC,
            };
            let g = s_war_rt.to_global_barrier();
            assert_eq!(
                (g.SyncBefore, g.SyncAfter, g.AccessBefore, g.AccessAfter),
                (
                    D3D12_BARRIER_SYNC(SYNC_RT as i32),
                    D3D12_BARRIER_SYNC(SYNC_CS as i32),
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COMMON
                )
            );
        }

        let war_buf_copy = [Buf([SYNC_CS, SYNC_COPY, ACCESS_SRV, ACCESS_COPY_DEST, 0, 0, 0, 0, 0, 0])];
        let g_war_buf = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: war_buf_copy.as_ptr().cast(),
        }];
        assert!(summarize_barrier_groups(1, g_war_buf.as_ptr().cast()).needs_sync());

        let acq_uav = [Buf([0, SYNC_CS, ACCESS_NO_ACCESS, ACCESS_UAV, 0, 0, 0, 0, 0, 0])];
        let g_acq_uav = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: acq_uav.as_ptr().cast(),
        }];
        let s_acq = summarize_barrier_groups(1, g_acq_uav.as_ptr().cast());
        assert!(s_acq.needs_sync());
        assert_eq!((s_acq.sync_before, s_acq.sync_after, s_acq.access_after), (SYNC_ALL, SYNC_CS, ACCESS_UAV));
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
            };
            let g = s_acq.to_global_barrier();
            assert_eq!(
                (g.SyncBefore, g.SyncAfter, g.AccessBefore, g.AccessAfter),
                (
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC(SYNC_CS as i32),
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COMMON
                )
            );
        }

        let acq_rt = [Tex([0, SYNC_RT, ACCESS_NO_ACCESS, ACCESS_RT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_acq_rt = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: acq_rt.as_ptr().cast(),
        }];
        assert!(summarize_barrier_groups(1, g_acq_rt.as_ptr().cast()).needs_sync());

        let rel_uav = [Buf([SYNC_CS, 0, ACCESS_UAV, ACCESS_NO_ACCESS, 0, 0, 0, 0, 0, 0])];
        let g_rel_uav = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: rel_uav.as_ptr().cast(),
        }];
        let s_rel = summarize_barrier_groups(1, g_rel_uav.as_ptr().cast());
        assert!(s_rel.needs_sync());
        assert_eq!((s_rel.sync_before, s_rel.sync_after, s_rel.access_before), (SYNC_CS, SYNC_ALL, ACCESS_UAV));
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC,
                D3D12_BARRIER_SYNC_ALL,
            };
            let g = s_rel.to_global_barrier();
            assert_eq!(g.SyncBefore, D3D12_BARRIER_SYNC(SYNC_CS as i32));
            assert_eq!(g.AccessBefore, D3D12_BARRIER_ACCESS(ACCESS_UAV as i32));
            assert_eq!(g.SyncAfter, D3D12_BARRIER_SYNC_ALL);
            assert_eq!(g.AccessAfter, D3D12_BARRIER_ACCESS_COMMON);
        }

        let rel_srv = [Tex([SYNC_PS, 0, ACCESS_SRV, ACCESS_NO_ACCESS, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_rel_srv = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: rel_srv.as_ptr().cast(),
        }];
        assert!(!summarize_barrier_groups(1, g_rel_srv.as_ptr().cast()).needs_sync());

        let dsw_uav_global = [Buf([SYNC_ALL, SYNC_ALL, ACCESS_DS_WRITE | ACCESS_UAV, ACCESS_DS_WRITE | ACCESS_UAV, 0, 0, 0, 0, 0, 0])];
        let g_dsw = [TitleBarrierGroup {
            kind: 0,
            num: 1,
            barriers: dsw_uav_global.as_ptr().cast(),
        }];
        let s_dsw = summarize_barrier_groups(1, g_dsw.as_ptr().cast());
        assert!(s_dsw.needs_sync());
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC_ALL,
            };
            let g = s_dsw.to_global_barrier();
            assert_eq!(
                (g.SyncBefore, g.SyncAfter, g.AccessBefore, g.AccessAfter),
                (
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COMMON
                )
            );
        }

        let vb_ia_uav = [Buf([0x4, SYNC_CS, 0x1, ACCESS_UAV, 0, 0, 0, 0, 0, 0])];
        let g_vb_ia = [TitleBarrierGroup {
            kind: 2,
            num: 1,
            barriers: vb_ia_uav.as_ptr().cast(),
        }];
        let s_vb_ia = summarize_barrier_groups(1, g_vb_ia.as_ptr().cast());
        assert!(s_vb_ia.needs_sync());
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_VERTEX_BUFFER, D3D12_BARRIER_SYNC,
                D3D12_BARRIER_SYNC_DRAW,
            };
            let g = s_vb_ia.to_global_barrier();
            assert_eq!(g.SyncBefore, D3D12_BARRIER_SYNC_DRAW);
            assert_eq!(g.SyncAfter, D3D12_BARRIER_SYNC(SYNC_CS as i32));
            assert_eq!(g.AccessBefore, D3D12_BARRIER_ACCESS_VERTEX_BUFFER);
            assert_eq!(g.AccessAfter, D3D12_BARRIER_ACCESS(ACCESS_UAV as i32));
        }

        let [w1, w2] = s.pack_words();
        assert_eq!(BarrierSummary::unpack_words(s.flags, w1, w2), s);

        // Acquire from `D3D12_BARRIER_LAYOUT_UNDEFINED` or with `FLAG_DISCARD`
        // skips upstream `SYNC_ALL` / `COMMON_BEFORE`.
        let acq_undef = [Tex([0, SYNC_RT, ACCESS_NO_ACCESS, ACCESS_RT, 0xffff_ffff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_undef = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: acq_undef.as_ptr().cast(),
        }];
        assert!(!summarize_barrier_groups(1, g_undef.as_ptr().cast()).needs_sync());

        let acq_discard = [Tex([0, SYNC_CS, ACCESS_NO_ACCESS, ACCESS_UAV, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x1, 0])];
        let g_discard = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: acq_discard.as_ptr().cast(),
        }];
        assert!(!summarize_barrier_groups(1, g_discard.as_ptr().cast()).needs_sync());

        // `UAV -> RT` has `LAYOUT_EXCLUSIVE` only on `AccessAfter`, so BOTH
        // `SyncBefore`/`AccessBefore` AND `SyncAfter` (`SYNC_RT`) stay scoped!
        let uav_to_rt = [Tex([SYNC_CS, SYNC_RT, ACCESS_UAV, ACCESS_RT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
        let g_uav_rt = [TitleBarrierGroup {
            kind: 1,
            num: 1,
            barriers: uav_to_rt.as_ptr().cast(),
        }];
        let s_uav_rt = summarize_barrier_groups(1, g_uav_rt.as_ptr().cast());
        assert!(s_uav_rt.needs_sync());
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_SYNC,
            };
            let g = s_uav_rt.to_global_barrier();
            assert_eq!(g.SyncBefore, D3D12_BARRIER_SYNC(SYNC_CS as i32));
            assert_eq!(g.AccessBefore, D3D12_BARRIER_ACCESS(ACCESS_UAV as i32));
            assert_eq!(g.SyncAfter, D3D12_BARRIER_SYNC(SYNC_RT as i32));
            assert_eq!(g.AccessAfter, D3D12_BARRIER_ACCESS_COMMON);
        }

        // Single-buffer acquire and release barriers normalize to scoped
        // `D3D12_BUFFER_BARRIER` sync/access pairs (never `SYNC_ALL`).
        let scoped_acq = normalize_scoped_buffer_sync(0, SYNC_CS, ACCESS_NO_ACCESS, ACCESS_UAV)
            .expect("concrete buffer acquire must scope");
        assert_eq!(scoped_acq.sync_before, 0x1000 | 0x200);
        assert_eq!(scoped_acq.access_before, ACCESS_UAV | ACCESS_COPY_DEST);
        assert_eq!(scoped_acq.sync_after, SYNC_CS);
        assert_eq!(scoped_acq.access_after, ACCESS_UAV);

        let scoped_rel = normalize_scoped_buffer_sync(SYNC_CS, 0, ACCESS_UAV, ACCESS_NO_ACCESS)
            .expect("concrete buffer release must scope");
        assert_eq!(scoped_rel.sync_before, SYNC_CS);
        assert_eq!(scoped_rel.access_before, ACCESS_UAV);
        assert_eq!(scoped_rel.sync_after & (0x1000 | 0x200 | 0x800), 0x1000 | 0x200 | 0x800);
        assert_eq!(scoped_rel.sync_after & SYNC_ALL, 0);
        assert_eq!(scoped_rel.access_after, ACCESS_SRV | ACCESS_UAV | 0x800 | 0x200);
    }

    #[test]
    fn buffer_barrier_desc_and_widen_indirect_match_d3d12_layout() {
        let widened = widen_for_indirect_clamp(GlobalBarrierDesc {
            sync_before: 0x80,
            sync_after: 0x800,
            access_before: 0x10,
            access_after: 0x200,
        });
        assert_eq!(widened.sync_after, 0x800 | 0x80 | 0x8);
        assert_eq!(widened.access_after, 0x200 | 0x80);

        // No-op cache-only flags skip.
        assert!(matches!(decode_sync_shape(0, 0), SyncPlan::Skip));
        assert!(matches!(decode_sync_shape(0x1, 0), SyncPlan::Skip));
        assert!(matches!(decode_sync_shape(0x3, 0), SyncPlan::Skip));
        assert!(matches!(decode_sync_shape(0x80, 0), SyncPlan::Skip));
        assert!(matches!(decode_sync_shape(0x83, 0x8000_0000), SyncPlan::Skip));

        // Pure `PFP_SYNC_ME` targets indirect + index without `SYNC_ALL` / `ACCESS_COMMON`.
        match decode_sync_shape(0x40, 0) {
            SyncPlan::Barrier { desc, .. } => {
                assert_eq!(desc.sync_after, 0x800 | 0x4);
                assert_eq!(desc.access_after, 0x200 | 0x4);
            }
            other => panic!("expected PFP_SYNC_ME barrier, got {other:?}"),
        }

        // `SYNC_CPDMA` scopes `SyncBefore` to `SYNC_COPY` (`COPY_DEST`).
        match decode_sync_shape(0x2_0000, 0) {
            SyncPlan::Barrier { desc, .. } => {
                assert_eq!(desc.sync_before, 0x200);
                assert_eq!(desc.access_before, 0x400);
                assert_ne!(desc.access_after, 0);
            }
            other => panic!("expected SYNC_CPDMA barrier, got {other:?}"),
        }

        // Verify Scarlett `D3D12XBOX_SYNC_FLAGS`: VS=0x200000 -> `SYNC_VERTEX_SHADING` (0x8),
        // PS=0x400000 -> `SYNC_PIXEL_SHADING` (0x10) with `ACCESS_UNORDERED_ACCESS` (0x10),
        // never `ACCESS_RENDER_TARGET` (0x8) or `ACCESS_COMMON` (0).
        match decode_sync_shape(0x20_0000, 0) {
            SyncPlan::Barrier { desc, .. } => {
                assert_eq!(desc.sync_before, 0x8);
                assert_eq!(desc.access_before, 0x10);
                assert_ne!(desc.access_after, 0);
            }
            other => panic!("expected VS barrier, got {other:?}"),
        }
        match decode_sync_shape(0x40_0000, 0) {
            SyncPlan::Barrier { desc, .. } => {
                assert_eq!(desc.sync_before, 0x10);
                assert_eq!(desc.access_before, 0x10);
                assert_ne!(desc.access_after, 0);
                #[cfg(windows)]
                {
                    use windows::Win32::Graphics::Direct3D12::{
                        D3D12_BARRIER_ACCESS, D3D12_BARRIER_SYNC, D3D12_GLOBAL_BARRIER,
                    };
                    let n = crate::host::rec::normalize_global_barrier(D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC(desc.sync_before as i32),
                        SyncAfter: D3D12_BARRIER_SYNC(desc.sync_after as i32),
                        AccessBefore: D3D12_BARRIER_ACCESS(desc.access_before as i32),
                        AccessAfter: D3D12_BARRIER_ACCESS(desc.access_after as i32),
                    });
                    assert_eq!(n.SyncBefore, D3D12_BARRIER_SYNC(0x10));
                    assert_eq!(n.AccessBefore, D3D12_BARRIER_ACCESS(0x10));
                    assert_eq!(n.SyncAfter, D3D12_BARRIER_SYNC(desc.sync_after as i32));
                }
            }
            other => panic!("expected PS barrier without RT self-nuking, got {other:?}"),
        }
        match decode_sync_shape(0x70_0000, 0) {
            SyncPlan::Barrier { desc, covers_all_uavs } => {
                assert!(covers_all_uavs);
                assert_eq!(desc.sync_before, 0x1000);
                assert_eq!(desc.access_before, 0x10);
                assert_ne!(desc.access_after, 0);
            }
            other => panic!("expected BOP_ALL_SHADERS barrier, got {other:?}"),
        }
        match decode_sync_shape(0x0000_c3c0, 0x8002_0000) {
            SyncPlan::Barrier { desc, covers_all_uavs } => {
                assert!(covers_all_uavs);
                assert_eq!(desc.sync_before, 0x1000);
                assert_eq!(desc.sync_after, 0x1000 | 0x800 | 0x4);
                assert_eq!(desc.access_before, 0x10);
                assert_eq!(desc.access_after & (0x400 | 0x800), 0, "no COPY access without FLAG_SYNC_CPDMA");
                assert_eq!(desc.sync_before & 0x200, 0, "no SYNC_COPY without FLAG_SYNC_CPDMA");
                assert_eq!(desc.sync_after & 0x200, 0, "no SYNC_COPY without FLAG_SYNC_CPDMA");
            }
            other => panic!("expected GCR_GL1_GLV_GLK barrier, got {other:?}"),
        }
        // Pure cache flush without `FLAG_SYNC_CPDMA` or `FLAG_PFP_SYNC_ME` stays shading-only.
        match decode_sync_shape(0x0000_c380, 0) {
            SyncPlan::Barrier { desc, covers_all_uavs } => {
                assert!(!covers_all_uavs);
                assert_eq!(desc.sync_before, 0x1000);
                assert_eq!(desc.sync_after, 0x1000);
                assert_eq!(desc.access_before, 0x10);
                assert_eq!(desc.access_after & (0x400 | 0x800 | 0x200 | 0x4), 0);
            }
            other => panic!("expected shading-only cache flush barrier, got {other:?}"),
        }
        // Cache flush WITH `FLAG_SYNC_CPDMA` includes `SYNC_COPY` and `COPY_*` accesses.
        match decode_sync_shape(0x0002_c3c0, 0) {
            SyncPlan::Barrier { desc, .. } => {
                assert_ne!(desc.sync_before & 0x200, 0);
                assert_ne!(desc.sync_after & 0x200, 0);
                assert_ne!(desc.access_before & 0x400, 0);
                assert_ne!(desc.access_after & (0x400 | 0x800), 0);
            }
            other => panic!("expected CPDMA+cache barrier, got {other:?}"),
        }
        // `is_cache_pfp_sync` matches `0xc3c0` (follow-up PFP cache sync) and rejects others.
        assert!(is_cache_pfp_sync(0x0000_c3c0));
        assert!(is_cache_pfp_sync(0x0000_c2c0));
        assert!(!is_cache_pfp_sync(0x0000_c380)); // no PFP_SYNC_ME
        assert!(!is_cache_pfp_sync(0x0000_0040)); // pure PFP without cache bits
        assert!(!is_cache_pfp_sync(0x0010_c3c0)); // has CS_PARTIAL_FLUSH
        assert!(!is_cache_pfp_sync(0x0002_c3c0)); // has SYNC_CPDMA
        assert!(!is_cache_pfp_sync(0x0004_c3c0)); // has CB_DATA_FLUSH

        // Direct texture transition classifier handles RT/DS_WRITE -> SRV,
        // RT/DS_WRITE -> COPY_SOURCE, and COPY_DEST -> SRV, and rejects SRV -> RT.
        const SHADER_RES: u32 = 0x40 | 0x80;
        const DEPTH_RD: u32 = 0x20;
        const COPY_SRC: u32 = 0x800;
        assert_eq!(classify_texture_direct_transition(0x20, 0x10, 0x8, 0x80), Some(SHADER_RES));
        assert_eq!(classify_texture_direct_transition(0x40, 0x10, 0x20, 0x80 | 0x40), Some(DEPTH_RD | SHADER_RES));
        assert_eq!(classify_texture_direct_transition(0x20, 0x200, 0x8, 0x800), Some(COPY_SRC));
        assert_eq!(classify_texture_direct_transition(0x40, 0x200, 0x20, 0x800), Some(COPY_SRC));
        assert_eq!(classify_texture_direct_transition(0x200, 0x10, 0x400, 0x80), Some(SHADER_RES));
        assert_eq!(classify_texture_direct_transition(0x200, 0x10, 0x400, 0x80 | 0x40), Some(DEPTH_RD | SHADER_RES));
        assert_eq!(classify_texture_direct_transition(0x10, 0x20, 0x80, 0x8), None); // SRV -> RT rejected
        assert_eq!(classify_texture_direct_transition(0x20, 0x80, 0x8, 0x10), None); // RT -> UAV rejected
        assert_eq!(classify_texture_direct_transition(0x8000_0000, 0x10, 0x8, 0x80), None); // SPLIT rejected

        // Scoped buffer barrier normalizer preserves concrete accesses and widens indirect/VB/IB.
        let scoped = normalize_scoped_buffer_sync(0x80, 0x800, 0x10, 0x200).unwrap();
        assert_eq!(scoped.sync_before, 0x80);
        assert_eq!(scoped.sync_after, 0x800 | 0x80 | 0x8);
        assert_eq!(scoped.access_before, 0x10);
        assert_eq!(scoped.access_after, 0x200 | 0x80);
        assert!(normalize_scoped_buffer_sync(0x80, 0x80, 0, 0x10).is_none()); // COMMON rejected
        assert!(normalize_scoped_buffer_sync(0, 0, 0x8000_0000, 0x8000_0000).is_none()); // both NO_ACCESS rejected
        assert!(normalize_scoped_buffer_sync(0x8000_0000, 0x80, 0x8000_0000, 0x10).is_none()); // SPLIT rejected
        assert!(normalize_scoped_buffer_sync(0x80, 0x80, 0x8, 0x80).is_none()); // LAYOUT_EXCLUSIVE rejected
        // Concrete buffer acquire & release scope to per-buffer barriers.
        let rel = normalize_scoped_buffer_sync(0x80, 0x80, 0x10, 0x8000_0000).unwrap();
        assert_eq!(rel.sync_before, 0x80);
        assert_eq!(rel.access_before, 0x10);
        assert_eq!(rel.access_after, 0x80 | 0x10 | 0x800 | 0x200);
        let acq = normalize_scoped_buffer_sync(0, 0x80, 0x8000_0000, 0x10).unwrap();
        assert_eq!(acq.sync_before, 0x1000 | 0x200);
        assert_eq!(acq.access_before, 0x10 | 0x400);
        assert_eq!(acq.sync_after, 0x80);
        assert_eq!(acq.access_after, 0x10);
        // `0x10_0000` (`CS_PARTIAL_FLUSH` without `PFP_SYNC_ME` or `SYNC_CPDMA`)
        // narrows `SyncAfter` to `SYNC_ALL_SHADING` (`0x1000`) and survives
        // `normalize_global_barrier` without promoting to `SYNC_ALL`.
        match decode_sync_shape(0x10_0000, 0) {
            SyncPlan::Barrier { desc, covers_all_uavs } => {
                assert!(!covers_all_uavs);
                assert_eq!(desc.sync_before, 0x80);
                assert_eq!(desc.sync_after, 0x1000);
                assert_eq!(desc.access_before, 0x10);
                #[cfg(windows)]
                {
                    use windows::Win32::Graphics::Direct3D12::{
                        D3D12_BARRIER_ACCESS, D3D12_BARRIER_SYNC, D3D12_GLOBAL_BARRIER,
                    };
                    let n = crate::host::rec::normalize_global_barrier(D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC(desc.sync_before as i32),
                        SyncAfter: D3D12_BARRIER_SYNC(desc.sync_after as i32),
                        AccessBefore: D3D12_BARRIER_ACCESS(desc.access_before as i32),
                        AccessAfter: D3D12_BARRIER_ACCESS(desc.access_after as i32),
                    });
                    assert_eq!(n.SyncBefore, D3D12_BARRIER_SYNC(0x80));
                    assert_eq!(n.SyncAfter, D3D12_BARRIER_SYNC(0x1000));
                }
            }
            other => panic!("expected narrowed CS barrier, got {other:?}"),
        }
        // Adding `FLAG_PFP_SYNC_ME` (`0x40`) widens `SyncAfter` to include indirect & index.
        match decode_sync_shape(0x10_0040, 0) {
            SyncPlan::Barrier { desc, .. } => {
                assert_eq!(desc.sync_before, 0x80);
                assert_ne!(desc.sync_after & 0x800, 0);
                assert_ne!(desc.sync_after & 0x4, 0);
            }
            other => panic!("expected CS+PFP barrier, got {other:?}"),
        }
        // Redundant 2-step Scarlett cache-invalidate sync classification.
        assert!(is_redundant_cache_sync(0xc380));
        assert!(is_redundant_cache_sync(0xc280));
        assert!(is_redundant_cache_sync(0x8000));
        assert!(is_redundant_cache_sync(0x4000));
        assert!(!is_redundant_cache_sync(0xc3c0)); // has PFP_SYNC_ME
        assert!(!is_redundant_cache_sync(0x10_0000)); // CS partial flush
        assert!(!is_redundant_cache_sync(0x2_0000)); // CPDMA
        assert!(!is_redundant_cache_sync(0x4_0000)); // CB flush
        assert!(!is_redundant_cache_sync(0));

        // Explicit CB/DB data flush emits `SYNC_ALL -> SYNC_ALL, COMMON -> COMMON`.
        match decode_sync_shape(0x0004_0000, 0) {
            SyncPlan::Barrier { desc, covers_all_uavs } => {
                assert!(covers_all_uavs);
                assert_eq!((desc.sync_before, desc.sync_after, desc.access_before, desc.access_after), (1, 1, 0, 0));
            }
            other => panic!("expected CB flush barrier, got {other:?}"),
        }
    }

    #[test]
    fn legacy_buffer_barrier_skips_split_begin_prevent_flush_and_read_to_read() {
        let mk = |kind, flags, before: u32, after: u32| Barrier {
            kind,
            flags,
            first: 0x1000 as This,
            second: 0xffff_ffff | (u64::from(before) << 32),
            last: u64::from(after),
        };
        assert!(!legacy_buffer_barrier_needs_sync(&mk(0, 0x1, 0x8, 0x40))); // BEGIN_ONLY
        assert!(!legacy_buffer_barrier_needs_sync(&mk(0, 0x0001_0000, 0x8, 0x40))); // PREVENT_PIPELINE_FLUSH
        assert!(!legacy_buffer_barrier_needs_sync(&mk(2, 0x0001_0000, 0, 0))); // UAV + PREVENT_PIPELINE_FLUSH
        assert!(!legacy_buffer_barrier_needs_sync(&mk(0, 0, 0x40, 0x200))); // SRV -> INDIRECT (read-to-read)
        assert!(!legacy_buffer_barrier_needs_sync(&mk(0, 0, 0xac3, 0x1))); // GENERIC_READ -> VB/CB
        assert!(legacy_buffer_barrier_needs_sync(&mk(0, 0, 0, 0x40))); // COMMON -> SRV
        assert!(legacy_buffer_barrier_needs_sync(&mk(0, 0, 0x8, 0x40))); // UAV -> SRV
        assert!(legacy_buffer_barrier_needs_sync(&mk(0, 0, 0x400, 0x800))); // COPY_DEST -> COPY_SOURCE
        assert!(legacy_buffer_barrier_needs_sync(&mk(0, 0, 0x40, 0x8))); // SRV -> UAV (WAR)
        assert!(legacy_buffer_barrier_needs_sync(&mk(2, 0, 0, 0))); // UAV barrier
    }

    #[cfg(windows)]
    #[test]
    fn chunk_state_lock_borrows_without_relock_and_restores_on_panic() {
        let list = boxed(0, std::ptr::null(), true);
        let raw: This = (&*list as *const List).cast();
        // SAFETY: `list` lives for the entire test and is uniquely owned here.
        unsafe {
            with_chunk_state_lock(raw, || {
                assert!(ACTIVE_STATE.with(|s| s.get().is_some()));
                with_locked_state(raw, |_state| {
                    // Slot is cleared during the inner borrow to prevent re-entrant aliasing.
                    assert!(ACTIVE_STATE.with(|s| s.get().is_none()));
                });
                assert!(ACTIVE_STATE.with(|s| s.get().is_some()));
            });
            assert!(ACTIVE_STATE.with(|s| s.get().is_none()));

            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_chunk_state_lock(raw, || {
                    with_locked_state(raw, |_| panic!("boom"));
                });
            }));
            assert!(panicked.is_err());
            assert!(ACTIVE_STATE.with(|s| s.get().is_none()));
        }
    }
}
