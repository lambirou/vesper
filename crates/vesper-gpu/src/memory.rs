//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`vesper_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists, entries only ever go from empty to filled.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! shortcut: a page held for anything else is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use vesper_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes.
const ARENA: u64 = 64 << 20;
/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (default 1.5 GiB via `VESPER_BVH_MAX_MB`; up to 3 GiB).
/// Keeping BVH arenas bounded below 2 GiB on 16 GB GPUs prevents VRAM exhaustion
/// (`LOCAL 12.8/13.1 GiB` + PCIe `SHARED` overflow) while reclaiming unmapped and
/// cold pages so new interiors/areas never hit the hard cap.
const MOST: usize = 3 << 14;

fn max_pages() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let mb = std::env::var("VESPER_BVH_MAX_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1536)
            .clamp(512, 3072);
        ((mb << 20) / PAGE) as usize
    })
}

/// Frames an arena slot waits in quarantine after being unmapped from the
/// directory/VA table before reuse so in-flight GPU rays never read overwritten bytes.
const RETIRE_FRAMES: u64 = 4;
/// Frames a non-packed page may sit untouched before emergency cold
/// reclamation in [`Memory::reclaim_for_room`] when `pages.len() >= cap`.
const COLD_FRAMES: u64 = 600;
/// Minimum frames between emergency [`Memory::reclaim_for_room`] scans when
/// reclamation leaves `pages.len() >= cap`.
const RECLAIM_BACKOFF_FRAMES: u64 = 8;

fn reclaim_cooldown_due(frame: u64, next_frame: u64) -> bool {
    next_frame == 0 || frame == u64::MAX || frame >= next_frame
}

fn reclaim_next_allowed(frame: u64, held_after: usize, cap: usize) -> u64 {
    if frame == u64::MAX {
        return 0;
    }
    let step = if held_after < cap { 1 } else { RECLAIM_BACKOFF_FRAMES };
    frame.saturating_add(step)
}
/// Bit 0 of a 64-bit host GPU VA entry in `SLOT_MEMORY_VAS`: set when `page + 1`
/// is mapped at `va + PAGE` (contiguous in GPU VA space), letting hardware BVH
/// traversal send straddling 64-byte nodes directly to hardware.
const NEXT_PAGE_CONTIGUOUS: u64 = 1;
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded.
const SPARE: usize = 1024;
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
const BUILT: u64 = 4 << 20;
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults, of one frame and in all, at most: a ray in a
/// structure that is not right goes anywhere, and 2,048 a frame took all the
/// pages there are in the first seconds (run light-4).
const FAULTS: usize = 128;
const FAULTS_ALL: usize = 2048;

/// Lifetime cap on fault-mapped pages (`VESPER_BVH_FAULTS_ALL`, falling back
/// to `VESPER_MEMORY_FAULTS_ALL`; unset: [`FAULTS_ALL`] = 2048). Raising this
/// wastes VRAM and host RAM on stray addresses from corrupted dynamic BVHs.
fn faults_all() -> usize {
    static ALL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| {
        std::env::var("VESPER_BVH_FAULTS_ALL")
            .or_else(|_| std::env::var("VESPER_MEMORY_FAULTS_ALL"))
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(FAULTS_ALL)
            .clamp(256, 32768)
    })
}
/// Frames over which every page is looked at once.
const SWEEP: usize = 128;

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's memory, and the arena's place in `copies`.
    at: usize,
    copy: usize,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, the one it came in, and the last
    /// frame a dispatch explicitly touched it.
    looked: u64,
    born: u64,
    used: u64,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    /// Parallel page GPU VA table (low, high) for AMD hardware BVH
    /// (`VESPER_HW_BVH=1`), allocated only when active.
    vas: Option<(*mut u32, Arc<Shadow>)>,
    faults: (ID3D12Resource, *mut u32, u64),
    /// Copy `n` is `copies[n - 1]`.
    copies: Vec<Arc<Shadow>>,
    /// Parallel to `copies`: `true` for Vesper-owned arenas (backed directly by
    /// `Card::staging` via `owned_by_address`), `false` for title-buffer copies
    /// and small-buffer windows that need `bring_up` refresh.
    owned_copies: Vec<bool>,
    /// Number of non-owned copies in `copies`.
    title_copies: usize,
    /// Places of title buffers' copies among `copies`.
    numbers: HashMap<usize, usize>,
    /// Arenas: place in `copies`, address.
    arenas: Vec<(usize, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers in the order they came, and where the sweep is.
    order: Vec<u64>,
    sweep: usize,
    /// Clock hand for bounded emergency reclamation ([`Memory::reclaim_for_room`]).
    reclaim_hand: usize,
    /// Earliest frame when [`Memory::reclaim_for_room`] may scan again.
    reclaim_next_frame: u64,
    /// Last frame when [`Memory::reclaim_for_room`] emitted an info log.
    reclaim_log_frame: u64,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free: the copy, the address in the arena.
    free: Vec<(usize, usize)>,
    /// Arena slots unmapped from the directory and waiting [`RETIRE_FRAMES`]
    /// frames before returning to `free`: `(ready_frame, copy, at)`.
    retiring: VecDeque<(u64, usize, usize)>,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Title pages holding small builder-written buffers (e.g. BVH compacted
    /// sizes) whose host `Shadow` must be used as the GPU source for same-list
    /// `CopyBufferRegion` readbacks.
    small_pages: std::collections::HashSet<u64>,
    /// Pages taken from faults.
    faulted: usize,
    /// Per host view heap (by address): the first slot of its run, and how
    /// many copies have their view there.
    heaps: HashMap<usize, (u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    stats: Stats,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
    #[cfg(feature = "diagnostics")]
    trace: trace::Trace,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
    left: u64,
    distinct: std::collections::HashSet<u64>,
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// Static immutable GPU virtual addresses published once [`Memory::new`] succeeds,
/// enabling the lock-free `Use::Reads` fast path in [`ready`].
#[cfg_attr(feature = "diagnostics", allow(dead_code))]
struct FastMemory {
    directory_gpu: u64,
    vas_gpu: Option<u64>,
    faults_gpu: u64,
}

static FAST_MEMORY: OnceLock<FastMemory> = OnceLock::new();
static CURRENT_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static DIR_PTR: AtomicUsize = AtomicUsize::new(0);
static COPIES_LEN: AtomicU32 = AtomicU32::new(0);
static TITLE_COPIES: AtomicUsize = AtomicUsize::new(0);
static FAST_USES_READS: AtomicU64 = AtomicU64::new(0);
static HEAP_RUNS: LazyLock<RwLock<HashMap<usize, (u32, u32)>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Lock-free 64-bit bloom filter of title pages present in `Memory::small_pages`,
/// letting the 99.9% of `CopyBufferRegion` calls outside small builder-written
/// buffers skip acquiring `MEMORY` in ~2 ns.
static SMALL_PAGE_BLOOM: AtomicU64 = AtomicU64::new(0);

#[inline]
fn small_page_bit(page: u64) -> u64 {
    1u64 << ((page.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58)
}

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) vas: Option<u64>,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, Vesper-owned: written directly into `Card::staging` and
        // pushed via `resend_aligned`, with no duplicate `upload::reserve` or
        // `MEM_WRITE_WATCH` tracking.
        let directory = crate::shadow::owned_by_address(bytes, "title memory by address: directory")?;
        directory.ensure_plain_committed(0, bytes as usize);
        let entries = directory.data_ptr().cast::<u32>();
        let vas = if vesper_shader::emit::host_hw_bvh_active() {
            let shadow = crate::shadow::owned_by_address(bytes, "title memory by address: page VAs")?;
            shadow.ensure_plain_committed(0, bytes as usize);
            let entries = shadow.data_ptr().cast::<u32>();
            tracing::info!("title memory by address: page VA table ready for AMD hardware BVH");
            Some((entries, shadow))
        } else {
            None
        };
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 4)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 4) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        let directory_gpu = directory.gpu(directory.span().0);
        let vas_gpu = vas.as_ref().map(|(_, v)| v.gpu(v.span().0));
        let _ = FAST_MEMORY.set(FastMemory {
            directory_gpu,
            vas_gpu,
            faults_gpu: gpu,
        });
        DIR_PTR.store(entries as usize, Ordering::Release);
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        Some(Memory {
            directory: (entries, directory),
            vas,
            faults: (faults, data.cast::<u32>(), gpu),
            copies: Vec::new(),
            owned_copies: Vec::new(),
            title_copies: 0,
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            reclaim_hand: 0,
            reclaim_next_frame: 0,
            reclaim_log_frame: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            retiring: VecDeque::new(),
            open: Default::default(),
            small_pages: Default::default(),
            faulted: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        })
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        debug_assert!(page < u64::from(MEMORY_PAGES));
        // SAFETY: inside the directory.
        unsafe { self.directory.0.add(page as usize * 2) }
    }

    /// Marks `page` open (writable by address) in the directory and schedules
    /// its 8-byte entry for coalesced upload to VRAM.
    fn set_dir_open(&self, page: u64, n: usize, offset: u64) {
        fill(self.entry(page), n, offset);
        let off = page as usize * 8;
        self.directory.1.resend_aligned(off, off + 8, 256);
    }

    /// Marks `page` read-only in the directory and schedules upload to VRAM.
    fn set_dir_closed(&self, page: u64, n: usize, offset: u64) {
        close(self.entry(page), n, offset);
        let off = page as usize * 8;
        self.directory.1.resend_aligned(off, off + 8, 256);
    }

    /// Clears `page` in the directory and schedules upload to VRAM.
    fn clear_dir(&self, page: u64) {
        let entry = self.entry(page);
        // SAFETY: an entry of the directory, under the mutex; atomic release
        // pairs with lock-free acquire reads in `ready`.
        unsafe {
            AtomicU32::from_ptr(entry).store(0, Ordering::Release);
            AtomicU32::from_ptr(entry.add(1)).store(0, Ordering::Relaxed);
        }
        let off = page as usize * 8;
        self.directory.1.resend_aligned(off, off + 8, 256);
    }

    /// Records the 64-bit host GPU virtual address for `page`, if the VA table
    /// is active, maintaining bit 0 ([`NEXT_PAGE_CONTIGUOUS`]) for `page` and
    /// `page - 1`.
    fn set_va(&self, page: u64, copy: usize, offset: u64) {
        let Some((entries, vas_shadow)) = self.vas.as_ref() else {
            return;
        };
        let shadow = &self.copies[copy];
        let (start, len) = shadow.span();
        let va = page_va(shadow.gpu(start), len, offset);
        // SAFETY: `entries` holds `MEMORY_PAGES` 8-byte VA entries, under the mutex.
        let prev_dirty = unsafe { write_va_entry(*entries, u64::from(MEMORY_PAGES), page, va) };
        let off = page as usize * 8;
        vas_shadow.resend_aligned(off, off + 8, 256);
        if let Some(prev) = prev_dirty {
            let prev_off = prev as usize * 8;
            vas_shadow.resend_aligned(prev_off, prev_off + 8, 256);
        }
    }

    /// Clears the host GPU virtual address for `page`, if the VA table is
    /// active, and clears [`NEXT_PAGE_CONTIGUOUS`] on `page - 1` if it was set.
    fn clear_va(&self, page: u64) {
        let Some((entries, vas_shadow)) = self.vas.as_ref() else {
            return;
        };
        // SAFETY: `entries` holds `MEMORY_PAGES` 8-byte VA entries, under the mutex.
        let prev_dirty = unsafe { write_va_entry(*entries, u64::from(MEMORY_PAGES), page, 0) };
        if let Some(prev) = prev_dirty {
            let prev_off = prev as usize * 8;
            vas_shadow.resend_aligned(prev_off, prev_off + 8, 256);
        }
        let off = page as usize * 8;
        vas_shadow.resend_aligned(off, off + 8, 256);
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Gives a copy a number, if one is left. `owned` is `true` for Vesper-owned
    /// arenas backed by `owned_by_address` (which update `card.dirty` directly
    /// and do not need `bring_up`).
    fn number(&mut self, shadow: Arc<Shadow>, owned: bool) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.copies.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        self.copies.push(shadow);
        self.owned_copies.push(owned);
        if !owned {
            self.title_copies += 1;
            TITLE_COPIES.store(self.title_copies, Ordering::Release);
        }
        COPIES_LEN.store(self.copies.len() as u32, Ordering::Release);
        let n = self.copies.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Gives `page` a place, if it has none and the memory is the title's;
    /// whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        if self.copy_of(page).is_some() {
            if let Some(held) = self.pages.get_mut(&page) {
                held.used = self.frame;
            }
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone(), false) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, len) = shadow.span();
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let p = at / PAGE;
                    // SAFETY: an entry of the directory.
                    if unsafe { self.entry(p).read() } == 0 {
                        self.set_dir_closed(p, n, at - first);
                        self.set_va(p, n, at - first);
                    }
                    at += PAGE;
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                self.set_dir_closed(page, n, start - shadow.span().0);
                self.set_va(page, n, start - shadow.span().0);
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow, false)
            {
                self.windows += 1;
                self.set_dir_open(page, n, 0);
                self.set_va(page, n, 0);
                return true;
            }
            return false;
        }
        let cap = max_pages().min(MOST);
        if self.pages.len() >= cap {
            self.reclaim_for_room(cap);
        }
        if self.pages.len() >= cap {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(cap, "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if let Some((copy, at)) = self.free.pop() {
            self.hold(page, at, copy);
            return true;
        }
        if !self.another() {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        true
    }

    /// Returns quarantined arena slots whose `RETIRE_FRAMES` GPU flight window
    /// has elapsed back to `self.free`.
    fn drain_retiring(&mut self) {
        let now = self.frame;
        while let Some(&(ready, copy, at)) = self.retiring.front() {
            if ready > now {
                break;
            }
            self.retiring.pop_front();
            self.free.push((copy, at));
        }
    }

    /// Unmaps `page` from the directory/VA table and quarantines its arena slot
    /// for [`RETIRE_FRAMES`] frames before reuse.
    fn retire_page(&mut self, page: u64) {
        let Some(held) = self.pages.remove(&page) else {
            return;
        };
        self.clear_dir(page);
        self.clear_va(page);
        self.retiring.push_back((self.frame.saturating_add(RETIRE_FRAMES), held.copy, held.at));
    }

    /// Emergency bounded clock-hand sweep when `pages.len()` reaches `cap`:
    /// first inspects up to `MAX_PACKED_INSPECT` (256) packed structures to
    /// retire dead streamed-out builders via [`Self::gone`], then inspects at
    /// most `MAX_INSPECT` (512) held pages, stopping once `freed >= MAX_FREE`
    /// or `pages.len() <= target`. Reclaims unmapped pages first and then cold
    /// (`>= COLD_FRAMES`) non-packed pages, backing off for
    /// [`RECLAIM_BACKOFF_FRAMES`] when still at `cap`.
    fn reclaim_for_room(&mut self, cap: usize) {
        const MAX_PACKED_INSPECT: usize = 256;
        const MAX_INSPECT: usize = 512;
        const MAX_FREE: usize = 512;
        self.drain_retiring();
        if self.pages.len() < cap {
            return;
        }
        if !reclaim_cooldown_due(self.frame, self.reclaim_next_frame) {
            return;
        }
        let frame = self.frame;
        let target = cap * 85 / 100;
        let mut freed = 0usize;

        let packed_limit = self.packed_order.len().min(MAX_PACKED_INSPECT);
        let mut packed_inspected = 0usize;
        while packed_inspected < packed_limit
            && freed < MAX_FREE
            && self.pages.len() > target
            && !self.packed_order.is_empty()
        {
            if self.packed_sweep >= self.packed_order.len() {
                self.packed_sweep = 0;
            }
            let address = self.packed_order[self.packed_sweep];
            packed_inspected += 1;
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                continue;
            }
            if !self.there(address) {
                let before_len = self.pages.len();
                self.gone(address);
                self.packed_order.swap_remove(self.packed_sweep);
                freed += before_len.saturating_sub(self.pages.len());
                continue;
            }
            self.packed_sweep += 1;
        }

        let mut cold: Vec<(u64, u64)> = Vec::new();
        let mut inspected = 0usize;
        let limit = self.order.len().min(MAX_INSPECT);
        while inspected < limit && freed < MAX_FREE && self.pages.len() > target && !self.order.is_empty() {
            if self.reclaim_hand >= self.order.len() {
                self.reclaim_hand = 0;
            }
            let page = self.order[self.reclaim_hand];
            let Some(held) = self.pages.get(&page) else {
                self.order.swap_remove(self.reclaim_hand);
                continue;
            };
            inspected += 1;
            if held.owners == 0 {
                let unmapped = !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize);
                if unmapped {
                    self.retire_page(page);
                    self.order.swap_remove(self.reclaim_hand);
                    freed += 1;
                    continue;
                }
                if frame.saturating_sub(held.used) >= COLD_FRAMES {
                    cold.push((held.used, page));
                }
            }
            self.reclaim_hand += 1;
        }
        if freed < MAX_FREE && self.pages.len() > target && !cold.is_empty() {
            cold.sort_unstable_by_key(|&(used, _)| used);
            for (_, page) in cold {
                if freed >= MAX_FREE || self.pages.len() <= target {
                    break;
                }
                self.retire_page(page);
                freed += 1;
            }
        }
        self.reclaim_next_frame = reclaim_next_allowed(frame, self.pages.len(), cap);
        if freed > 0
            && (self.reclaim_log_frame == 0
                || frame == u64::MAX
                || frame.saturating_sub(self.reclaim_log_frame) >= 60)
        {
            self.reclaim_log_frame = if frame == u64::MAX { 1 } else { frame.max(1) };
            tracing::info!(
                frame,
                inspected,
                freed,
                held = self.pages.len(),
                cap,
                "title memory by address: reclaimed unmapped/cold BVH arena pages"
            );
        }
    }

    /// Another arena's pages, backed directly by `Card::staging` via
    /// `owned_by_address` with no duplicate `upload::reserve` or write-watch.
    fn another(&mut self) -> bool {
        let idx = self.arenas.len();
        let Some(shadow) = crate::shadow::owned_by_address(ARENA, &format!("title memory by address: arena {idx}")) else {
            return false;
        };
        let at = shadow.data_ptr() as usize;
        let Some(n) = self.number(shadow, true) else {
            return false;
        };
        self.arenas.push((n, at));
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| (n, at + i * PAGE as usize)));
        true
    }

    /// `page` is held at `at` in the arena that is `copy`.
    fn hold(&mut self, page: u64, at: usize, copy: usize) {
        self.pages.insert(
            page,
            Held { at, copy, taken: 0, looked: u64::MAX, born: self.frame, used: self.frame, owners: 0, theirs: false },
        );
        self.order.push(page);
        let offset = at as u64 - self.copies[copy].span().0;
        self.set_dir_open(page, copy, offset);
        self.set_va(page, copy, offset);
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back (after [`RETIRE_FRAMES`] quarantine).
    fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            let Some(held) = self.pages.get_mut(&page) else { continue };
            held.owners = held.owners.saturating_sub(1);
            if held.owners == 0 && held.theirs {
                self.retire_page(page);
            }
        }
        self.stats.gone += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again, reclaiming
    /// genuinely unmapped title pages (never cold-evicting committed pages
    /// during normal sweeps, preventing brief black-silhouette flashes on live
    /// characters/meshes) and batching live pages into coalesced `watch::writes`
    /// queries.
    fn look_again(&mut self) {
        self.drain_retiring();
        let count = self.order.len().div_ceil(SWEEP);
        let mut batch = Vec::with_capacity(count);
        for _ in 0..count {
            if self.order.is_empty() {
                break;
            }
            self.sweep = (self.sweep + 1) % self.order.len();
            let page = self.order[self.sweep];
            if let Some(held) = self.pages.get(&page) {
                let unowned = held.owners == 0;
                let unmapped = unowned && !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize);
                if unmapped {
                    self.retire_page(page);
                    self.order.swap_remove(self.sweep);
                    if self.order.is_empty() {
                        break;
                    }
                    continue;
                }
                batch.push(page);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        if !batch.is_empty() {
            batch.sort_unstable();
            batch.dedup();
            let mut i = 0;
            while i < batch.len() {
                let first = batch[i];
                let mut end = first + 1;
                i += 1;
                // Coalesce pages within a small gap (<= 16 pages = 1 MiB) so
                // one `watch::writes` query serves many held pages (`bring`
                // skips unheld pages in O(1)).
                while i < batch.len() && batch[i] <= end + 16 {
                    end = batch[i] + 1;
                    i += 1;
                }
                self.bring(first, end);
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(SWEEP) {
            if self.packed_order.is_empty() {
                break;
            }
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let Some(n) = self.map(address / PAGE).then(|| self.copy_of(address / PAGE)).flatten() else {
            return;
        };
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        self.copies[n].keep_stores();
        let (first, len) = self.copies[n].span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                self.set_dir_open(page, n, page * PAGE - first);
            }
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        self.bring(first, end);
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them, writing directly into the arena's `Card::staging`
    /// and pushing only changed dword runs to VRAM (preserving GPU stores).
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        let started = std::time::Instant::now();
        let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
        let mut dirty_runs: Vec<(usize, usize)> = Vec::new();
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            let wrote = answer
                .as_ref()
                .map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.as_ref().map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let shadow = &self.copies[held.copy];
            let base = held.at - shadow.span().0 as usize;
            shadow.ensure_plain_committed(base, PAGE as usize);
            let mut title = [0u8; PIECE];
            if never {
                for piece in (0..PAGE as usize).step_by(PIECE) {
                    let from = (page * PAGE) as usize + piece;
                    crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, PIECE, false);
                    // SAFETY: a page of an arena of ours (`Card::staging`), under the mutex.
                    let ours = unsafe { std::slice::from_raw_parts_mut((held.at + piece) as *mut u8, PIECE) };
                    ours.copy_from_slice(&title);
                }
                self.stats.changed += PAGE;
                shadow.resend(base, base + PAGE as usize);
            } else {
                dirty_runs.clear();
                for piece in (0..PAGE as usize).step_by(PIECE) {
                    let from = (page * PAGE) as usize + piece;
                    crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, PIECE, false);
                    // SAFETY: a page of an arena of ours (`Card::staging`), under the mutex.
                    let ours = unsafe { std::slice::from_raw_parts_mut((held.at + piece) as *mut u8, PIECE) };
                    for (a, len) in crate::shadow::word_runs(0, &title, ours) {
                        ours[a..a + len].copy_from_slice(&title[a..a + len]);
                        self.stats.changed += len as u64;
                        dirty_runs.push((base + piece + a, base + piece + a + len));
                    }
                }
                if !dirty_runs.is_empty() {
                    shadow.resend_runs(dirty_runs.iter().copied());
                }
            }
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self.pages.get(&page).is_some_and(|h| h.born + YOUNG >= self.frame) {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.gone(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.theirs |= new;
                }
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let cap = max_pages().min(MOST);
        if self.pages.len() >= cap {
            self.reclaim_for_room(cap);
        }
        if self.pages.len() >= cap {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's
    /// `Card::staging`, at a submission; `whole`: sent whether they differ
    /// from those last taken or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else { return };
        let shadow = &self.copies[held.copy];
        let base = held.at - shadow.span().0 as usize;
        shadow.ensure_plain_committed(base + from, to - from);
        let mut title = [0u8; PIECE];
        let mut dirty_runs: Vec<(usize, usize)> = Vec::new();
        let mut at = from;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // SAFETY: a page of an arena of ours (`Card::staging`), under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held.at + at) as *mut u8, n) };
            if whole {
                ours.copy_from_slice(&title[..n]);
            } else {
                for (a, len) in crate::shadow::word_runs(at, &title[..n], ours) {
                    ours[a..a + len].copy_from_slice(&title[a..a + len]);
                    dirty_runs.push((base + at + a, base + at + a + len));
                }
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        } else if !dirty_runs.is_empty() {
            shadow.resend_runs(dirty_runs.into_iter());
        }
    }

    /// The pages shaders found empty since the last frame.
    fn take_faults(&mut self) {
        let fault_cap = faults_all();
        #[cfg(not(feature = "diagnostics"))]
        if self.faulted >= fault_cap {
            // Once the lifetime cap is reached, no more faulted pages can be
            // mapped: zero the faults buffer in ~1 us instead of sorting.
            // SAFETY: inside the faults mapping (`MEMORY_FAULTS` dwords).
            unsafe { std::ptr::write_bytes(self.faults.1.add(1), 0, MEMORY_FAULTS as usize - 1) };
            return;
        }
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing,
            // a number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(u64::from(page));
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if pages.is_empty() {
            return;
        }
        pages.sort_unstable();
        let mut made = 0;
        for &page in &pages {
            self.stats.distinct.insert(page);
            if self.copy_of(page).is_some() {
                continue;
            }
            if made < FAULTS && self.faulted < fault_cap {
                if self.map(page) {
                    made += 1;
                    self.faulted += 1;
                    self.bring(page, page + 1);
                }
            } else {
                self.stats.left += 1;
            }
        }
        self.stats.faults += pages.len() as u64;
        static WHOLE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if made < pages.len()
            && self.faulted >= fault_cap
            && WHOLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
        {
            let mut text = String::new();
            for &page in pages.iter().filter(|&&p| self.copy_of(p).is_none()) {
                let at = page * PAGE;
                let committed = crate::texture::committed(at as *const u8, PAGE as usize);
                let buffer = crate::shadow::in_buffer(at, 1).is_some();
                let packed = committed && self.packed_at(at).is_some();
                text += &format!(
                    " {at:#x}{}{}{}",
                    if committed { "" } else { "?" },
                    if buffer { "b" } else { "" },
                    if packed { "p" } else { "" }
                );
            }
            tracing::warn!(
                frame = self.frame,
                "title memory by address: pages left without a copy by the bounds (?: not committed, b: in a title buffer, p: a packed structure there):{text}"
            );
        }
        // Each is an access that read 0 or was dropped.
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if said < 40 || said.is_multiple_of(100) {
            let some: Vec<String> = pages
                .iter()
                .step_by(pages.len().div_ceil(12))
                .map(|&p| format!("{:#x}", p * PAGE))
                .collect();
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                ?some,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now"
            );
        }
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each. Deduplicated per upload block per list.
    fn named_in_upload(&mut self, list: &HostList, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        if !list.first_use(usize::MAX - (7 << 33) - ((from >> 4) & 0x7FFF_FFFF)) {
            return;
        }
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        let mut last_page = u64::MAX;
        let mut seen: std::collections::HashSet<u64, std::hash::BuildHasherDefault<crate::host::AddressHash>> =
            std::collections::HashSet::default();
        for &word in words {
            // Bit-exact equivalent of `word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word)`.
            if (word & 0xFFFF_FFE0_0000_00FF) == 0 && word >= (1 << 32) {
                let page = word / PAGE;
                if page == last_page {
                    continue;
                }
                last_page = page;
                if seen.insert(page) && self.map(page) {
                    self.bring(page, page + 1);
                }
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.copy_of(page)
                && !self.pages.contains_key(&page)
            {
                self.copies[k].pin_readback();
                if self.small_pages.insert(page) {
                    SMALL_PAGE_BLOOM.fetch_or(small_page_bit(page), Ordering::Release);
                }
                self.copies[k].refresh(list, at, n);
                self.copies[k].gpu_writes(list, at, n);
                self.stats.back += 1;
            }
            at += n;
        }
    }

    /// Every title-memory copy (excluding Vesper-owned `directory`, `vas`, and
    /// `arenas` which push directly to `card.dirty` via `resend*`) is brought
    /// up to date when `list` is submitted.
    fn bring_up(&self, list: &HostList) {
        for (shadow, &owned) in self.copies.iter().zip(&self.owned_copies) {
            if owned {
                continue;
            }
            let (start, len) = shadow.span();
            shadow.refresh(list, start, len);
        }
    }

    /// Every ten seconds or so, what was used.
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let mut s = std::mem::take(&mut self.stats);
        s.uses[0] += FAST_USES_READS.swap(0, Ordering::Relaxed);
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas, {} copies in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy, {:.1} pages turned down, {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms; {} windows; since the last line {} KB of packed structures came and {} of them went, \
             and pages for constants {}, views written {}, others {}, upload memory {}, faults in all {}; \
             since the last line {} different pages faulted, {:.1} a frame left without a copy by the bounds ({} in all)",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            self.copies.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.unknown as f64 / frames,
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.came[0],
            s.came[1],
            s.came[2],
            s.came[3],
            self.faulted,
            s.distinct.len(),
            s.left as f64 / frames,
            faults_all()
        );
        let in_pc = |shadow: &Arc<Shadow>| {
            let mut props = D3D12_HEAP_PROPERTIES::default();
            // SAFETY: a live committed buffer.
            unsafe { shadow.buffer.GetHeapProperties(Some(&mut props), None) }.is_ok()
                && props.Type != D3D12_HEAP_TYPE_DEFAULT
                && !(props.Type == D3D12_HEAP_TYPE_CUSTOM
                    && props.MemoryPoolPreference == D3D12_MEMORY_POOL_L1)
        };
        let arena = |n: usize| self.arenas.iter().any(|a| a.0 == n);
        let (mut pc, mut pc_mb, mut pc_arenas) = (0, 0u64, 0);
        for (n, shadow) in self.copies.iter().enumerate() {
            if in_pc(shadow) {
                pc += 1;
                pc_mb += shadow.span().1 >> 20;
                pc_arenas += usize::from(arena(n));
            }
        }
        tracing::info!(
            "title memory by address: of the {} copies, {pc} in the PC's memory ({pc_mb} MB; arenas {pc_arenas} of {})",
            self.copies.len(),
            self.arenas.len()
        );
        self.stats.from = Some((now, self.frame));
    }
}

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// Whether a submission that asks for the sizes of structures is waited for,
/// and landed, before the title goes on (`VESPER_BVH_SIZES_WAIT=1`; off).
///
/// Off: it does not help. In run light-15, with it, 33 of 154 copies had the
/// slot's old size still (all of them recorded one frame after the size was
/// asked for) against 53 of 230 in light-11, 48 of 275 dynamic structures
/// were good, and the title asks in every frame, so every frame waits (109 ms
/// against 90). The title reads the slot before our submission of the asking
/// list is through, or reads it for another purpose; not known.
///
/// The title asks for a new structure's compacted size (a program of one
/// thread stores it into a small buffer), reads it a frame or two later
/// without looking whether it is there, takes memory of that size and copies
/// the structure into it. With submissions that land up to two frames late it
/// read what the slot held before, some other structure's size, and the copy
/// wrote over its neighbours: of 230 such copies of run light-11, 99 were
/// asked for two frames earlier and landed in that frame, none of those with
/// the right size.
fn sizes_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_BVH_SIZES_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1])
        && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
        && written.first().is_some_and(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// Returns the builder's host [`Shadow`] for `[address, address + len)` when
/// that range lies in a small builder-written title buffer (such as BVH
/// compacted-size scratch memory) so same-list `CopyBufferRegion` readbacks
/// copy directly from the GPU buffer written by the builder.
pub(crate) fn copy_source(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if len == 0 {
        return None;
    }
    let end = address.checked_add(len - 1)?;
    let page = address / PAGE;
    if page != end / PAGE {
        return None;
    }
    // Lock-free fast path: skip `MEMORY` mutex for the 99.9% of copies outside
    // small builder-written title buffers.
    if (SMALL_PAGE_BLOOM.load(Ordering::Acquire) & small_page_bit(page)) == 0 {
        return None;
    }
    let guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let mem = guard.as_ref()?;
    if !mem.small_pages.contains(&page) || mem.pages.contains_key(&page) {
        return None;
    }
    let k = mem.copy_of(page)?;
    let shadow = mem.copies.get(k)?.clone();
    let (start, slen) = shadow.span();
    (address >= start && address + len <= start + slen).then_some(shadow)
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_wait() && lists.any(|l| l.used(SIZES));
    if asked {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // SAFETY: an entry of the directory, under the mutex; atomic release pairs
    // with lock-free acquire reads in `dir_present`.
    unsafe {
        AtomicU32::from_ptr(entry.add(1)).store(offset as u32, Ordering::Relaxed);
        AtomicU32::from_ptr(entry).store(n as u32 + 1, Ordering::Release);
    }
}

/// Lock-free check whether `page` has a non-zero copy entry in the directory.
///
/// # Safety
/// `dir_ptr` must be a valid pointer to `MEMORY_PAGES * 2` `u32` words published
/// by [`Memory::new`].
#[cfg(not(feature = "diagnostics"))]
#[inline]
unsafe fn dir_present(dir_ptr: *const u32, page: u64) -> bool {
    if page >= u64::from(MEMORY_PAGES) {
        return false;
    }
    // SAFETY: `page < MEMORY_PAGES`; paired with `AtomicU32::store(..., Release)`.
    unsafe { AtomicU32::from_ptr(dir_ptr.add(page as usize * 2).cast_mut()).load(Ordering::Acquire) != 0 }
}

/// Reads the raw 64-bit VA table entry (including bit 0) for `page`.
///
/// # Safety
/// `entries` points to at least `(page + 1) * 2` `u32` words under `MEMORY`.
#[inline]
unsafe fn read_va_raw(entries: *const u32, page: u64) -> u64 {
    // SAFETY: caller guarantees `page` is in bounds.
    unsafe {
        let entry = entries.add(page as usize * 2);
        let lo = entry.read_volatile();
        let hi = entry.add(1).read_volatile();
        u64::from(lo) | (u64::from(hi) << 32)
    }
}

/// Writes the raw 64-bit VA table entry (`hi` then `lo`) for `page`.
///
/// # Safety
/// `entries` points to at least `(page + 1) * 2` `u32` words under `MEMORY`.
#[inline]
unsafe fn store_va_raw(entries: *mut u32, page: u64, raw: u64) {
    // SAFETY: caller guarantees `page` is in bounds.
    unsafe {
        let entry = entries.add(page as usize * 2);
        entry.add(1).write_volatile((raw >> 32) as u32);
        entry.write_volatile(raw as u32);
    }
}

/// Updates `page`'s VA table entry to `va` (must be `0` or 64-byte aligned) and
/// maintains bit 0 ([`NEXT_PAGE_CONTIGUOUS`]) on both `page` and `page - 1`.
/// Returns `Some(page - 1)` when `page - 1` was modified and must also be
/// re-uploaded to VRAM.
///
/// # Safety
/// `entries` points to `max_pages * 2` `u32` words and `page < max_pages`.
unsafe fn write_va_entry(entries: *mut u32, max_pages: u64, page: u64, va: u64) -> Option<u64> {
    debug_assert!(page < max_pages);
    debug_assert!(va == 0 || (va & 63) == 0);
    let mut prev_dirty = None;
    if va == 0 {
        // Clear `page - 1`'s contiguous bit BEFORE clearing `page` so a live GPU
        // shader never observes bit 0 pointing at an unmapped next page.
        if page > 0 {
            // SAFETY: `page - 1 < max_pages`.
            let prev_raw = unsafe { read_va_raw(entries, page - 1) };
            if (prev_raw & NEXT_PAGE_CONTIGUOUS) != 0 {
                // SAFETY: `page - 1 < max_pages`.
                unsafe { store_va_raw(entries, page - 1, prev_raw & !NEXT_PAGE_CONTIGUOUS) };
                prev_dirty = Some(page - 1);
            }
        }
        // SAFETY: `page < max_pages`.
        unsafe {
            let entry = entries.add(page as usize * 2);
            entry.write_volatile(0);
            entry.add(1).write_volatile(0);
        }
        return prev_dirty;
    }

    let prev_info = if page > 0 {
        // SAFETY: `page - 1 < max_pages`.
        let prev_raw = unsafe { read_va_raw(entries, page - 1) };
        let prev_va = prev_raw & !NEXT_PAGE_CONTIGUOUS;
        let cont_prev = prev_va != 0 && prev_va.checked_add(PAGE) == Some(va);
        // If `page - 1` previously had bit 0 set but is no longer contiguous with
        // the new `va`, clear bit 0 BEFORE overwriting `page`.
        if (prev_raw & NEXT_PAGE_CONTIGUOUS) != 0 && !cont_prev {
            // SAFETY: `page - 1 < max_pages`.
            unsafe { store_va_raw(entries, page - 1, prev_va) };
            prev_dirty = Some(page - 1);
        }
        Some((prev_raw, prev_va, cont_prev))
    } else {
        None
    };

    let cont_next = if page + 1 < max_pages {
        // SAFETY: `page + 1 < max_pages`.
        let next_va = unsafe { read_va_raw(entries, page + 1) } & !NEXT_PAGE_CONTIGUOUS;
        next_va != 0 && va.checked_add(PAGE) == Some(next_va)
    } else {
        false
    };

    // SAFETY: `page < max_pages`.
    unsafe { store_va_raw(entries, page, va | u64::from(cont_next)) };

    // Set `page - 1`'s contiguous bit AFTER `page` has its new VA.
    if let Some((prev_raw, prev_va, true)) = prev_info
        && (prev_raw & NEXT_PAGE_CONTIGUOUS) == 0
    {
        // SAFETY: `page - 1 < max_pages`.
        unsafe { store_va_raw(entries, page - 1, prev_va | NEXT_PAGE_CONTIGUOUS) };
        prev_dirty = Some(page - 1);
    }

    prev_dirty
}

/// Host GPU virtual address of a whole 64 KiB page at `offset` in a copy
/// starting at `copy_gpu_start` of length `copy_len`, or `0` if the page is
/// partial, overflows, is unaligned for 64-byte BVH nodes, or resolves to 0.
fn page_va(copy_gpu_start: u64, copy_len: u64, offset: u64) -> u64 {
    if !offset.checked_add(PAGE).is_some_and(|end| end <= copy_len) {
        return 0;
    }
    let va = copy_gpu_start.wrapping_add(offset);
    if va == 0 || va & 63 != 0 {
        return 0;
    }
    va
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ. How many.
#[cfg(test)]
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    let mut changed = 0;
    for (t, o) in title.chunks_exact(4).zip(ours.chunks_exact_mut(4)) {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
        }
    }
    changed
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
) -> Option<Ready> {
    const READ: usize = usize::MAX - 0x6d;
    let frame = crate::frame::current();
    // Lock-free / RwLock fast path for `Use::Reads` once per-frame maintenance
    // and list first-use setup have completed: avoids serializing recording
    // threads on the global `MEMORY` mutex across thousands of RT draws.
    #[cfg(not(feature = "diagnostics"))]
    if use_ == Use::Reads
        && CURRENT_FRAME.load(Ordering::Acquire) == frame
        && list.used(READ)
        && let Some(fast) = FAST_MEMORY.get()
    {
        let dir_ptr = DIR_PTR.load(Ordering::Acquire) as *const u32;
        if !dir_ptr.is_null() {
            let constants_ok = constants.windows(2).all(|w| {
                let (c, high) = (w[0], w[1]);
                if (1..=0x1F).contains(&high) && c >= 0x1_0000 {
                    let at = u64::from(c) | (u64::from(high) << 32);
                    let page = at / PAGE;
                    list.used(usize::MAX - (1 << 26) - page as usize)
                        // SAFETY: `dir_ptr` was published by `Memory::new` and lives forever.
                        || unsafe { dir_present(dir_ptr, page) }
                } else {
                    true
                }
            });
            let addresses_ok = constants_ok
                && addresses.iter().all(|&at| {
                    if at < 1 << 32 {
                        return true;
                    }
                    let page = at / PAGE;
                    list.used(usize::MAX - (2 << 26) - page as usize)
                        // SAFETY: `dir_ptr` was published by `Memory::new` and lives forever.
                        || unsafe { dir_present(dir_ptr, page) }
                });
            if addresses_ok {
                let tc = TITLE_COPIES.load(Ordering::Acquire);
                let title_ok = tc == 0 || list.used(usize::MAX - (6 << 33) - tc);
                if title_ok {
                    let copies_len = COPIES_LEN.load(Ordering::Acquire);
                    let key = std::ptr::from_ref(heap) as usize;
                    let base = HEAP_RUNS
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&key)
                        .copied()
                        .and_then(|(base, made)| (made == copies_len).then_some(base));
                    if let Some(base) = base {
                        FAST_USES_READS.fetch_add(1, Ordering::Relaxed);
                        return Some(Ready {
                            directory: fast.directory_gpu,
                            vas: fast.vas_gpu,
                            faults: fast.faults_gpu,
                            base,
                        });
                    }
                }
            }
        }
    }

    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.take_faults();
        m.look_again();
        m.report();
        #[cfg(feature = "diagnostics")]
        m.trace.look(frame);
        CURRENT_FRAME.store(frame, Ordering::Release);
    }
    #[cfg(feature = "diagnostics")]
    if use_ != Use::Reads {
        m.trace.dispatch(frame, list, addresses, written, constants, threads);
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_wait() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
    }
    let cap = max_pages().min(MOST);
    while builds && m.free.len() < SPARE && m.pages.len() + m.free.len() + m.retiring.len() < cap && m.another() {}
    m.stats.uses[usize::from(builds)] += 1;
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && crate::shadow::in_buffer(at, 1).is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && new
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        held.theirs = true;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            list.defer_host(move || {
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.land(at);
                }
            });
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = crate::shadow::in_buffer(at, 1)
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && crate::shadow::in_buffer(at, 1).is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, BUILT);
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match crate::shadow::in_buffer(at, 1) {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(list, at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                m.ready(at, if builds { VIEW } else { PAGE });
                came[2] += held(m).saturating_sub(before);
            }
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    let key = std::ptr::from_ref(heap) as usize;
    let (base, made, is_new) = match m.heaps.get(&key) {
        Some(&(base, made)) => (base, made, false),
        None => {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            // Every slot of the run: a number shows no view of another kind.
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            (base, 0, true)
        }
    };
    let total_copies = m.copies.len() as u32;
    for (n, shadow) in m.copies.iter().enumerate().skip(made as usize) {
        let (_, len) = shadow.span();
        heap.raw_uav_at(base + 1 + n as u32, &shadow.buffer, 0, len);
    }
    if is_new || made != total_copies {
        m.heaps.insert(key, (base, total_copies));
        HEAP_RUNS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, (base, total_copies));
    }
    // Every non-owned title-buffer copy is brought up to date once per list
    // (Vesper-owned `directory`, `vas`, and `arenas` push directly to
    // `card.dirty` via `resend*` with no `Step::Refresh` or `GetWriteWatch`).
    let first_read = list.first_use(READ);
    if m.title_copies > 0 && list.first_use(usize::MAX - (6 << 33) - m.title_copies) {
        m.bring_up(list);
    }
    if first_read {
        list.keep(&m.faults.0);
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    let directory = &m.directory.1;
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        vas: m.vas.as_ref().map(|(_, v)| v.gpu(v.span().0)),
        faults: m.faults.2,
        base,
    })
}

/// `VESPER_BVH_TRACE=1`: the sizes the builder is asked for (its program of
/// one thread that stores a structure's compacted size) and when title memory
/// has them, and the copies to a place of that size.
#[cfg(feature = "diagnostics")]
mod trace {
    use super::*;

    #[derive(Default)]
    pub(super) struct Trace {
        /// Frame, where the size goes, the structure, what title memory had.
        asked: Vec<(u64, u64, u64, u64)>,
        /// By structure, what its size was when last seen to change.
        sizes: HashMap<u64, (u64, u64)>,
        said: u32,
    }

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VESPER_BVH_TRACE").is_some_and(|v| v == "1"))
    }

    fn value(at: u64) -> u64 {
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        u64::from_le_bytes(b)
    }

    impl Trace {
        fn say(&mut self, text: String) {
            self.said += 1;
            if self.said < 6000 {
                tracing::info!("bvh trace: {text}");
            }
        }

        pub(super) fn look(&mut self, frame: u64) {
            if !on() {
                return;
            }
            let mut gone = Vec::new();
            for i in 0..self.asked.len() {
                let (then, at, structure, was) = self.asked[i];
                let now = value(at);
                if now != was {
                    self.sizes.insert(structure, (now, frame));
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: {was:#x} -> {now:#x}"));
                } else if frame > then + 60 {
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: still {was:#x}"));
                }
            }
            for i in gone.into_iter().rev() {
                self.asked.swap_remove(i);
            }
        }

        pub(super) fn dispatch(
            &mut self,
            frame: u64,
            list: &HostList,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) {
            if !on() {
                return;
            }
            let _ = addresses;
            let list = std::ptr::from_ref(list) as usize & 0xFFFF_FFFF;
            if threads == Some([1, 1, 1])
                && let [lo, hi, mode, ..] = *constants
                && (1..=3).contains(&mode)
                && hi < 0x20
                && let Some(&at) = written.first()
                && crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK)
            {
                let structure = u64::from(lo) | u64::from(hi) << 32;
                let was = value(at);
                self.say(format!("frame {frame} list {list:x}: asks mode {mode} of {structure:#x} to {at:#x}, there {was:#x}"));
                if mode == 1 {
                    self.asked.push((frame, at, structure, was));
                }
            } else if threads == Some([32, 1, 1])
                && let [from, to] = *written
                && [from, to].iter().all(|&a| a >= 1 << 32 && crate::shadow::in_buffer(a, 1).is_none())
            {
                let known = self.sizes.get(&from).copied();
                self.say(format!("frame {frame} list {list:x}: copies {from:#x} to {to:#x} constants {:x?}, its size was {known:x?}", &constants[..constants.len().min(4)]));
            }
        }
    }
}

/// `VESPER_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("VESPER_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let arena = self.arenas.iter().position(|a| a.0 == held.copy).unwrap_or(usize::MAX);
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for &(n, _) in &self.arenas {
                let buffer = &self.copies[n].buffer;
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.list.CopyBufferRegion(&to, 0, buffer, 0, ARENA);
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        assert_eq!(merge(&title, &mut ours, true), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false), 0);
        // A dword of it.
        title[41] = 8;
        assert_eq!(merge(&title, &mut ours, false), 1);
        assert_eq!(ours, title);
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }

    #[test]
    fn page_va_requires_whole_aligned_page() {
        let base = 0x1_0000_0000u64;
        // Whole 64 KiB pages aligned to 64 bytes yield their host GPU VA.
        assert_eq!(page_va(base, 2 * PAGE, 0), base);
        assert_eq!(page_va(base, 2 * PAGE, PAGE), base + PAGE);
        assert_eq!(page_va(base, PAGE + 64, 64), base + 64);
        // Partial or overflowing pages fall back to 0.
        assert_eq!(page_va(base, PAGE - 1, 0), 0);
        assert_eq!(page_va(base, PAGE + 64, 128), 0);
        assert_eq!(page_va(base, 2 * PAGE, u64::MAX), 0);
        // Unaligned pages (< 64-byte alignment) fall back to 0.
        assert_eq!(page_va(base + 32, 2 * PAGE, 0), 0);
        assert_eq!(page_va(base, 2 * PAGE, 32), 0);
        // Zero VA falls back to 0.
        assert_eq!(page_va(0, PAGE, 0), 0);
    }

    #[test]
    fn small_page_bloom_hashes_pages_into_valid_bit() {
        for page in [0u64, 1, 0x10000, 0xd6707, 0xfffff] {
            let bit = small_page_bit(page);
            assert_eq!(bit.count_ones(), 1, "expected single bit for page {page:#x}");
        }
    }

    #[test]
    fn next_page_contiguous_bit_updates_neighbors_and_clears() {
        const PAGES: usize = 8;
        let mut table = vec![0u32; PAGES * 2];
        let ptr = table.as_mut_ptr();
        let read = |p: u64| unsafe { read_va_raw(ptr, p) };
        let base = 0x1_0000_0000u64;

        // Forward contiguous insertion: page 1, then page 2 -> page 1 gets bit 0.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 1, base) }, None);
        assert_eq!(read(1), base);
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 2, base + PAGE) }, Some(1));
        assert_eq!(read(1), base | NEXT_PAGE_CONTIGUOUS);
        assert_eq!(read(2), base + PAGE);

        // Reverse contiguous insertion: page 0 before page 1 -> page 0 gets bit 0 immediately.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 0, base - PAGE) }, None);
        assert_eq!(read(0), (base - PAGE) | NEXT_PAGE_CONTIGUOUS);
        assert_eq!(read(1), base | NEXT_PAGE_CONTIGUOUS);

        // Non-contiguous page 3: page 2 stays without bit 0.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 3, base + 10 * PAGE) }, None);
        assert_eq!(read(2), base + PAGE);
        assert_eq!(read(3), base + 10 * PAGE);

        // Clearing page 2 clears bit 0 on page 1, leaving page 0's bit 0 intact.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 2, 0) }, Some(1));
        assert_eq!(read(2), 0);
        assert_eq!(read(1), base);
        assert_eq!(read(0), (base - PAGE) | NEXT_PAGE_CONTIGUOUS);

        // Remapping page 1 to a non-contiguous VA clears bit 0 on page 0.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, 1, base + 20 * PAGE) }, Some(0));
        assert_eq!(read(0), base - PAGE);
        assert_eq!(read(1), base + 20 * PAGE);

        // Boundary: last page in table (PAGES - 1) handles page + 1 == max_pages cleanly.
        assert_eq!(unsafe { write_va_entry(ptr, PAGES as u64, (PAGES - 1) as u64, base + 30 * PAGE) }, None);
        assert_eq!(read((PAGES - 1) as u64), base + 30 * PAGE);
    }

    #[test]
    fn reclaim_cooldown_backs_off_only_when_still_at_cap() {
        assert!(reclaim_cooldown_due(0, 0));
        assert!(reclaim_cooldown_due(u64::MAX, 100));
        assert!(!reclaim_cooldown_due(99, 100));
        assert!(reclaim_cooldown_due(100, 100));

        assert_eq!(reclaim_next_allowed(100, 200, 256), 101);
        assert_eq!(reclaim_next_allowed(100, 256, 256), 100 + RECLAIM_BACKOFF_FRAMES);
        assert_eq!(reclaim_next_allowed(100, 270, 256), 100 + RECLAIM_BACKOFF_FRAMES);
        assert_eq!(reclaim_next_allowed(u64::MAX, 256, 256), 0);
    }
}
