//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use vesper_shader::resource::RootIndexedView;
use vesper_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
    /// The table descriptors (root parameter, dword) the shader moves
    /// sixteen bits a channel through as unsigned integers
    /// (`HostShader::half_views`).
    half: Vec<(u8, u32)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView], half: &[(u8, u32)]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(half.iter().map(|h| h.0))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct, half: half.to_vec() }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VESPER_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VESPER_BAKE_TEXTURES_MS`, 48; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VESPER_EARLY_TEXTURES_MS", 12), ms("VESPER_BAKE_TEXTURES_MS", 48))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VESPER_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// character skin shading in an interior scene, none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VESPER_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): cover every tier of [`RECHECK_FRAMES`] (`[4, 12,
/// 40, 120, 400]`) so textures whose aliased pages were filled silently after
/// initial upload (`blocks_shown_elsewhere > 0`) are always fingerprinted
/// before `PS_BakeDecorations` permanently bakes character skin.
const BAKE_AHEAD: [u64; 2] = [512, 512];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// Whether a draw with the title pipeline `pipeline` bound gets a bake pass
/// ahead of it (`State::early_textures`); written-down lists (`crate::list::thin`)
/// translate such draws synchronously at the title's call (`VESPER_THIN_BAKE=2`).
pub(crate) fn bake_pipeline(pipeline: This) -> bool {
    early_budgets().1 > 0
        && !pipeline.is_null()
        && crate::pipeline::host_pipeline(pipeline)
            .is_some_and(|p| p.stages.iter().any(|s| s.shader.bakes))
}

/// Whether any shader stage in `pipeline` can store to buffers (hook for
/// `list.rs` barrier skip).
#[allow(dead_code)]
pub(crate) fn pipeline_stores_buffers(pipeline: This) -> bool {
    !pipeline.is_null()
        && crate::pipeline::host_pipeline(pipeline)
            .is_some_and(|p| p.stages.iter().any(|stage| stage.translated().stores))
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Last frame for which [`State::early_textures`] ran its once-per-frame pass.
static EARLY_TEXTURES_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VESPER_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// How many records a window clamps ahead of the draws that read them, once
/// the title is seen to walk a buffer (`VESPER_INDIRECT_WINDOW_RECORDS`, 64
/// by default; up to 256).
fn window_records() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VESPER_INDIRECT_WINDOW_RECORDS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(64, |n| n.clamp(1, 256))
    })
}

/// Whether consecutive single-record indirect calls in the same state and
/// scratch stride are merged into one `ExecuteIndirect` (`VESPER_INDIRECT_MERGE`,
/// on by default, `0` off).
fn indirect_merge() -> bool {
    crate::toggled!("VESPER_INDIRECT_MERGE")
}

/// The records a run of indirect calls has asked for and that are not drawn
/// yet ([`indirect_merge`]): drawn as one `ExecuteIndirect` when the run ends.
struct Pending {
    scratch: ID3D12Resource,
    signature: ID3D12CommandSignature,
    first: u64,
    step: u32,
    count: u32,
}

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VESPER_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions whose arguments or count lie in title memory
/// the card reads in place (renderer port 1, `VESPER_PORT_CONSTANTS=1`) are
/// clamped alone, right before they run (`VESPER_PORT_CONSTANTS_ORDER`; `=0`:
/// in batches and windows as any other).
///
/// A batch or a window clamps records ahead: in the pass recorded where it
/// was opened, before the commands between it and the execution that reads
/// the record. For a host copy that is fine, its bytes are the title's of
/// the submission. Where the card reads the title's memory in place, the
/// records the title's culling passes write between the two are read before
/// they are written: the execution draws the records of an earlier frame,
/// or none. With port 1 on, palms and trees in the boat mission's cutscene
/// were missing for runs of frames while the camera moved (runs pop-5,
/// pop-11 to pop-13), and with ports 1 and 5 off they were not (pop-10;
/// POPIN.md).
fn in_place_order() -> bool {
    crate::toggled!("VESPER_PORT_CONSTANTS_ORDER")
}

/// With [`in_place_order`]: `VESPER_PORT_CONSTANTS_ORDER_ALONE=1` keeps such
/// executions out of batches entirely; unset (`=0` behavior): consecutive
/// in-place indirect executions share a batch while no shader write occurs
/// between them (`self.batch = None` on `b.wrote`).
fn in_place_alone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_PORT_CONSTANTS_ORDER_ALONE").is_some_and(|v| v == "1"))
}

/// Since the last line: indirect executions with arguments in place, those
/// clamped alone for it, and the 1 MiB ranges they came from (diagnostics).
#[cfg(feature = "diagnostics")]
static IN_PLACE_INDIRECT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
#[cfg(feature = "diagnostics")]
static IN_PLACE_RANGES: std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// An indirect execution of `kind` with its arguments at `arguments` in place.
#[cfg(feature = "diagnostics")]
fn in_place_indirect(arguments: u64, kind: u32) {
    IN_PLACE_INDIRECT[0].fetch_add(1, Ordering::Relaxed);
    IN_PLACE_INDIRECT[1].fetch_add(u64::from(in_place_order()), Ordering::Relaxed);
    let slot = match kind {
        2 => 1,
        10 => 2,
        _ => 0,
    };
    let mut ranges = IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    ranges.entry(arguments >> 20).or_default()[slot] += 1;
}

/// With the frame line: indirect executions with arguments in place per
/// frame over `frames`, and the ranges most of them came from.
#[cfg(feature = "diagnostics")]
pub(crate) fn in_place_indirect_line(frames: f64) {
    let [all, alone] = [0, 1].map(|i| IN_PLACE_INDIRECT[i].swap(0, Ordering::Relaxed));
    if all == 0 {
        return;
    }
    let ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
        .iter()
        .take(6)
        .map(|(mb, n)| format!("{:#x}+1MiB: {:.0} draws {:.0} dispatches {:.0} mesh", mb << 20, n[0] as f64 / frames, n[1] as f64 / frames, n[2] as f64 / frames))
        .collect();
    tracing::info!(
        "renderer port 1: indirect executions with arguments or count in place per frame: {:.0}, of them {:.0} clamped after every shader write before them (VESPER_PORT_CONSTANTS_ORDER); from {} ranges of 1 MiB, the busiest: {}",
        all as f64 / frames,
        alone as f64 / frames,
        by.len(),
        top.join("; ")
    );
}

#[cfg(not(feature = "diagnostics"))]
pub(crate) fn in_place_indirect_line(_frames: f64) {}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VESPER_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VESPER_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VESPER_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

fn indirect_clamp_cell() -> &'static std::sync::atomic::AtomicBool {
    static ON: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var_os("VESPER_INDIRECT_CLAMP").is_none_or(|v| v != "0"),
        )
    })
}

/// Whether indirect draw/dispatch arguments are clamped on the GPU before
/// `ExecuteIndirect` (`VESPER_INDIRECT_CLAMP=0` executes directly from the
/// title's argument buffer, skipping clamp dispatches and scratch barriers).
fn indirect_clamp() -> bool {
    indirect_clamp_cell().load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn live_indirect_clamp() -> bool {
    indirect_clamp()
}

pub(crate) fn set_live_indirect_clamp(on: bool) {
    indirect_clamp_cell().store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VESPER_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource, bool)> {
    let first_id = first.id();
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(crate::indirect::batch::SOURCES);
    let mut first_at_front = false;
    let mut any_dead = false;
    let mut keep_indices = [0usize; crate::indirect::batch::SOURCES];
    let mut keep_len = 0usize;
    for (idx, weak) in copies.iter().enumerate() {
        match weak.upgrade() {
            Some(s) => {
                let id = s.id();
                if id == first_id {
                    if idx == 0 {
                        first_at_front = true;
                    }
                } else {
                    if keep_len + 1 < crate::indirect::batch::SOURCES {
                        keep_indices[keep_len] = idx;
                        keep_len += 1;
                    }
                    out.push((id, s.buffer.clone(), s.uav_capable()));
                }
            }
            None => any_dead = true,
        }
    }
    if !first_at_front || any_dead {
        let mut next = Vec::with_capacity(keep_len + 1);
        next.push(std::sync::Arc::downgrade(first));
        for &idx in &keep_indices[..keep_len] {
            next.push(copies[idx].clone());
        }
        *copies = next;
    }
    out
}

/// Stack-allocated render target and depth cache for [`State::set_targets`].
#[derive(Clone, PartialEq, Eq)]
struct HostTargets {
    rtv_len: u8,
    rtvs: [TargetKey; 8],
    dsv: Option<TargetKey>,
    /// Raw descriptor record keys matching `target_handles` / `depth_handle` when
    /// every bound target resolved to a live host texture, enabling a zero-lock,
    /// zero-`GetDesc` fast path on redundant `OMSetRenderTargets` calls.
    raw_rtv_len: u8,
    raw_rtvs: [Option<(usize, [u32; 7])>; 8],
    raw_dsv: Option<(usize, [u32; 7])>,
    all_live: bool,
}

/// Whether redundant D3D12 state setter calls on the same host list are skipped
/// (`VESPER_BIND_CACHE=0` emits every call unconditionally).
fn bind_cache() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| std::env::var_os("VESPER_BIND_CACHE").is_none_or(|v| v != "0"))
}

#[inline]
fn viewport_eq(a: &D3D12_VIEWPORT, b: &D3D12_VIEWPORT) -> bool {
    a.TopLeftX.to_bits() == b.TopLeftX.to_bits()
        && a.TopLeftY.to_bits() == b.TopLeftY.to_bits()
        && a.Width.to_bits() == b.Width.to_bits()
        && a.Height.to_bits() == b.Height.to_bits()
        && a.MinDepth.to_bits() == b.MinDepth.to_bits()
        && a.MaxDepth.to_bits() == b.MaxDepth.to_bits()
}

const ROOT_NONE: u8 = 0;
const ROOT_CBV: u8 = 1;
const ROOT_SRV: u8 = 2;
const ROOT_UAV: u8 = 3;
const ROOT_TABLE: u8 = 4;
const ROOT_CONSTANTS: u8 = 5;

const ROOT_CONST_SLOTS: usize = 4;
const ROOT_CONST_WORDS: usize = 64;

#[derive(Clone, Copy)]
struct RootConstSlot {
    param: u32,
    offset: u32,
    len: u32,
    words: [u32; ROOT_CONST_WORDS],
}

impl Default for RootConstSlot {
    fn default() -> Self {
        Self {
            param: u32::MAX,
            offset: 0,
            len: 0,
            words: [0; ROOT_CONST_WORDS],
        }
    }
}

/// Cached bound host root parameters (GPU VAs, descriptor table handles, and
/// root 32-bit constants) per `(compute, param)` to skip redundant `Set*Root*`
/// calls (`VESPER_BIND_CACHE`). Cleared on root-signature changes,
/// descriptor-heap changes, resets, replays, and any internal helper pass that
/// mutates root bindings.
struct RootBindCache {
    kind: [[u8; 64]; 2],
    val: [[u64; 64]; 2],
    consts: [[RootConstSlot; ROOT_CONST_SLOTS]; 2],
    consts_len: [u8; 2],
}

impl Default for RootBindCache {
    fn default() -> Self {
        Self {
            kind: [[ROOT_NONE; 64]; 2],
            val: [[0; 64]; 2],
            consts: [[RootConstSlot::default(); ROOT_CONST_SLOTS]; 2],
            consts_len: [0; 2],
        }
    }
}

impl RootBindCache {
    #[inline]
    fn clear(&mut self, compute: bool) {
        let c = usize::from(compute);
        self.kind[c] = [ROOT_NONE; 64];
        self.consts_len[c] = 0;
    }

    #[inline]
    fn clear_all(&mut self) {
        self.kind = [[ROOT_NONE; 64]; 2];
        self.consts_len = [0; 2];
    }

    #[inline]
    fn invalidate(&mut self, compute: bool, param: u32) {
        let p = param as usize;
        if p < 64 {
            self.kind[usize::from(compute)][p] = ROOT_NONE;
        }
    }

    #[inline]
    fn invalidate_slots(&mut self, compute: bool, slots: &[u32]) {
        let kinds = &mut self.kind[usize::from(compute)];
        for &slot in slots {
            let p = slot as usize;
            if p < 64 {
                kinds[p] = ROOT_NONE;
            }
        }
    }

    #[inline]
    fn changed(&mut self, compute: bool, param: u32, kind: u8, val: u64) -> bool {
        let c = usize::from(compute);
        let p = param as usize;
        if !bind_cache() || p >= 64 {
            return true;
        }
        if self.kind[c][p] == kind && self.val[c][p] == val {
            return false;
        }
        self.kind[c][p] = kind;
        self.val[c][p] = val;
        true
    }

    #[inline]
    fn changed_constants(&mut self, compute: bool, param: u32, offset: u32, values: &[u32]) -> bool {
        let c = usize::from(compute);
        let p = param as usize;
        if !bind_cache() || p >= 64 || values.len() > ROOT_CONST_WORDS {
            if p < 64 {
                self.kind[c][p] = ROOT_NONE;
            }
            return true;
        }
        if self.kind[c][p] == ROOT_CONSTANTS {
            let slot_idx = self.val[c][p] as usize;
            let slot = &mut self.consts[c][slot_idx];
            if slot.offset == offset
                && slot.len as usize == values.len()
                && slot.words[..values.len()] == *values
            {
                return false;
            }
            slot.offset = offset;
            slot.len = values.len() as u32;
            slot.words[..values.len()].copy_from_slice(values);
            return true;
        }
        let len = self.consts_len[c] as usize;
        let slot_idx = if let Some(idx) = self.consts[c][..len].iter().position(|s| s.param == param) {
            idx
        } else if len < ROOT_CONST_SLOTS {
            self.consts_len[c] = (len + 1) as u8;
            len
        } else {
            self.kind[c][p] = ROOT_NONE;
            return true;
        };
        let slot = &mut self.consts[c][slot_idx];
        slot.param = param;
        slot.offset = offset;
        slot.len = values.len() as u32;
        slot.words[..values.len()].copy_from_slice(values);
        self.kind[c][p] = ROOT_CONSTANTS;
        self.val[c][p] = slot_idx as u64;
        true
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// Cached `HostList::epoch()` at which `self.targets` and `self.depth` were
    /// last ensured in their host states and twin-synced for `targets_depth_state`.
    targets_states_epoch: u64,
    targets_depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<HostTargets>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// Cached host-list state for Xbox-style dirty-bit skipping (`VESPER_BIND_CACHE`).
    host_topology: Option<u32>,
    host_viewports_set: bool,
    host_scissors_set: bool,
    host_blend_set: bool,
    host_stencil_set: bool,
    host_depth_bounds_set: bool,
    /// Bitmask of vertex buffer slots already resolved, refreshed, and emitted on the
    /// current host list with their current `self.vertex[slot]` value.
    host_vb_valid: u32,
    host_vb_views: [D3D12_VERTEX_BUFFER_VIEW; 32],
    /// Whether `self.index` has already been resolved, refreshed, and emitted on the
    /// current host list.
    host_ib_valid: bool,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The window's records the title has asked for and that are not drawn
    /// yet ([`indirect_merge`]): one `ExecuteIndirect` for the run.
    pending: Option<Pending>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// Back-to-back indirect dispatches clamped together (`VESPER_DISPATCH_RUNS`).
    dispatch_run: Option<crate::indirect::DispatchRun>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Whether `host_pipeline` contains a decoration-bake pixel shader (`Shader::bakes`).
    host_pipeline_bakes: bool,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_root_params: RootBindCache,
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Direct in-place tables already mirrored & made readable in this list:
    /// (table, slot, entry-contents hash) → epoch & readers.
    direct_tables: std::collections::HashMap<(u64, u8, u64), DirectTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap id, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap id, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(u64, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(u64, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::with_listed`]
    /// (0: it has none yet).
    recording: u64,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    /// Drains dynamic descriptor table ranges into `out` and marks the list done.
    pub(crate) fn drain_tables_into(&mut self, out: &mut Vec<(u64, u32, u32)>) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        out.append(&mut self.dynamic);
        self.fresh_tables.clear();
        self.direct_tables.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }

    pub(crate) fn tables_done(&mut self) {
        let mut batch = Vec::new();
        self.drain_tables_into(&mut batch);
        crate::descriptor::release_dynamic_batch(&batch);
    }
}

/// An experiment on the title's scissor rectangles (`VESPER_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VESPER_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VESPER_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VESPER_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VESPER_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VESPER_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VESPER_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VESPER_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// Sentinel in [`HeapRanges::index`] for slots with no active buffer range.
const EMPTY_RANGE_POS: u32 = u32::MAX;

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), packed densely per `slot % HEAP_ROUND` bucket so
/// iterating active ranges never walks hundreds of thousands of empty slots and
/// `forget_part` clears one contiguous bucket directly.
struct HeapRanges<T> {
    parts: [Vec<(u32, (T, u64, u64))>; HEAP_ROUND as usize],
    index: Vec<u32>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self {
            parts: std::array::from_fn(|_| Vec::new()),
            index: Vec::new(),
        }
    }
}

/// Whether the heap buffer pass runs once a frame for each view heap a list
/// binds, not once for all of them, and a list holds each heap's table of
/// strides by its own key (`VESPER_SWEEP_PER_HEAP=1`, from codec-d/cool_fox
/// c64fc9b4; off by default).
fn sweep_per_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_SWEEP_PER_HEAP").is_some_and(|v| v == "1"))
}

/// Generic per-part sweep state combining dense [`HeapRanges`] buckets
/// with cached per-part spans (`part_spans`). Holds `Weak<T>` references so
/// evicted shadow windows are never pinned at `strong_count > 1`.
struct SweepParts<T> {
    ranges: HeapRanges<std::sync::Weak<T>>,
    part_spans: [crate::host::ByCopy<(std::sync::Weak<T>, u64, u64)>; HEAP_ROUND as usize],
    part_views: [u32; HEAP_ROUND as usize],
    dirty_parts: u16,
    last_spans: usize,
}

impl<T> Default for SweepParts<T> {
    fn default() -> Self {
        Self {
            ranges: HeapRanges::default(),
            part_spans: std::array::from_fn(|_| Default::default()),
            part_views: [0; HEAP_ROUND as usize],
            dirty_parts: 0,
            last_spans: 0,
        }
    }
}

impl<T> SweepParts<T> {
    fn clear_all(&mut self) {
        self.ranges.clear();
        for spans in &mut self.part_spans {
            spans.clear();
        }
        self.part_views = [0; HEAP_ROUND as usize];
        self.dirty_parts = 0;
    }

    #[cfg(test)]
    fn forget_part(&mut self, part: u32) {
        self.ranges.forget_part(part, HEAP_ROUND as u32);
        let p = part as usize;
        self.part_spans[p].clear();
        self.part_views[p] = 0;
        self.dirty_parts &= !(1u16 << p);
    }

    fn set(&mut self, slot: u32, range: Option<(std::sync::Arc<T>, u64, u64)>) {
        let p = (slot as usize) % (HEAP_ROUND as usize);
        let weak_range = range
            .as_ref()
            .map(|(shadow, from, to)| (std::sync::Arc::downgrade(shadow), *from, *to));
        let old = self.ranges.replace(slot, weak_range);
        match (&old, &range) {
            (None, Some(_)) => self.part_views[p] += 1,
            (Some(_), None) => self.part_views[p] = self.part_views[p].saturating_sub(1),
            _ => {}
        }
        if self.dirty_parts & (1u16 << p) != 0 {
            return;
        }
        if let Some((old_shadow, old_from, old_to)) = old {
            let old_alive = old_shadow.strong_count() > 0;
            let old_key = std::sync::Weak::as_ptr(&old_shadow) as usize;
            if old_alive
                && let Some((new_shadow, new_from, new_to)) = &range
            {
                let new_key = std::sync::Arc::as_ptr(new_shadow) as usize;
                if old_key == new_key && old_from == *new_from && old_to == *new_to {
                    return;
                }
                if old_key == new_key
                    && let Some(span) = self.part_spans[p].get_mut(&old_key)
                    && span.0.strong_count() > 0
                    && span.1 < old_from
                    && old_to < span.2
                {
                    span.1 = span.1.min(*new_from);
                    span.2 = span.2.max(*new_to);
                    return;
                }
            }
            self.dirty_parts |= 1u16 << p;
            return;
        }
        if let Some((shadow, from, to)) = range {
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            match self.part_spans[p].entry(key) {
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    let span = e.get_mut();
                    if span.0.strong_count() == 0 {
                        *span = (std::sync::Arc::downgrade(&shadow), from, to);
                    } else {
                        span.1 = span.1.min(from);
                        span.2 = span.2.max(to);
                    }
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert((std::sync::Arc::downgrade(&shadow), from, to));
                }
            }
        }
    }

    fn spans(&mut self) -> (crate::host::ByCopy<(std::sync::Arc<T>, u64, u64)>, u32) {
        let mut dirty = self.dirty_parts;
        self.dirty_parts = 0;
        while dirty != 0 {
            let p = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            let part = &mut self.part_spans[p];
            part.clear();
            let mut count = 0u32;
            for (weak, from, to) in self.ranges.part_ranges(p as u32, HEAP_ROUND as u32) {
                if weak.strong_count() == 0 {
                    continue;
                }
                count += 1;
                let key = std::sync::Weak::as_ptr(weak) as usize;
                let span = part
                    .entry(key)
                    .or_insert_with(|| (weak.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            self.part_views[p] = count;
        }
        let mut spans: crate::host::ByCopy<(std::sync::Arc<T>, u64, u64)> =
            std::collections::HashMap::with_capacity_and_hasher(self.last_spans, Default::default());
        for part in &mut self.part_spans {
            let mut had_dead = false;
            for (&key, (weak, from, to)) in part.iter() {
                let Some(shadow) = weak.upgrade() else {
                    had_dead = true;
                    continue;
                };
                let span = spans
                    .entry(key)
                    .or_insert_with(|| (shadow, *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            if had_dead {
                part.retain(|_, (weak, _, _)| weak.strong_count() > 0);
            }
        }
        let views: u32 = self.part_views.iter().sum();
        self.last_spans = spans.len();
        (spans, views)
    }
}

/// What the heap buffer pass keeps of a view heap, on the heap
/// ([`crate::descriptor::host::HostHeap`]), combining dense 16-bucket
/// [`HeapRanges`] with cached per-part spans (`part_spans`).
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    parts: SweepParts<crate::shadow::Shadow>,
    /// Mirrored descriptor record key per slot (`0` = not mirrored / invalidated),
    /// letting steady-state round-robin sweeps skip `host.mirror()` and
    /// `buffer_copy()` for unchanged live buffer views.
    keys: Vec<u64>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
}

impl BufferSweep {
    fn clear_all(&mut self) {
        self.parts.clear_all();
        self.keys.fill(0);
    }

    fn set(&mut self, slot: u32, range: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>) {
        self.parts.set(slot, range);
    }

    fn set_key(&mut self, slot: u32, key: u64) {
        let idx = slot as usize;
        if key == 0 {
            if let Some(entry) = self.keys.get_mut(idx) {
                *entry = 0;
            }
        } else {
            if idx >= self.keys.len() {
                self.keys.resize(idx + 1, 0);
            }
            self.keys[idx] = key;
        }
    }

    fn spans(&mut self) -> (crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>, u32) {
        self.parts.spans()
    }
}

impl<T> HeapRanges<T> {
    fn clear(&mut self) {
        for bucket in &mut self.parts {
            for &(slot, _) in bucket.iter() {
                self.index[slot as usize] = EMPTY_RANGE_POS;
            }
            bucket.clear();
        }
    }

    #[cfg(test)]
    fn get(&self, slot: u32) -> Option<&(T, u64, u64)> {
        let pos = self.index.get(slot as usize).copied().unwrap_or(EMPTY_RANGE_POS);
        if pos == EMPTY_RANGE_POS {
            None
        } else {
            Some(&self.parts[(slot as usize) % (HEAP_ROUND as usize)][pos as usize].1)
        }
    }

    #[cfg(test)]
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let _ = self.replace(slot, range);
    }

    fn replace(&mut self, slot: u32, range: Option<(T, u64, u64)>) -> Option<(T, u64, u64)> {
        let idx = slot as usize;
        let bucket = &mut self.parts[idx % (HEAP_ROUND as usize)];
        let pos = self.index.get(idx).copied().unwrap_or(EMPTY_RANGE_POS);
        match range {
            Some(value) => {
                if pos != EMPTY_RANGE_POS {
                    Some(std::mem::replace(&mut bucket[pos as usize].1, value))
                } else {
                    if idx >= self.index.len() {
                        self.index.resize(idx + 1, EMPTY_RANGE_POS);
                    }
                    self.index[idx] = bucket.len() as u32;
                    bucket.push((slot, value));
                    None
                }
            }
            None => {
                if pos != EMPTY_RANGE_POS {
                    let pos = pos as usize;
                    self.index[idx] = EMPTY_RANGE_POS;
                    let (_, prev) = bucket.swap_remove(pos);
                    if let Some(&(moved_slot, _)) = bucket.get(pos) {
                        self.index[moved_slot as usize] = pos as u32;
                    }
                    Some(prev)
                } else {
                    None
                }
            }
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    #[cfg(test)]
    fn forget_part(&mut self, part: u32, parts: u32) {
        if parts == HEAP_ROUND as u32 {
            let bucket = &mut self.parts[part as usize];
            for &(slot, _) in bucket.iter() {
                self.index[slot as usize] = EMPTY_RANGE_POS;
            }
            bucket.clear();
            return;
        }
        for bucket in &mut self.parts {
            let mut i = 0;
            while i < bucket.len() {
                if bucket[i].0 % parts == part {
                    let slot = bucket[i].0;
                    self.index[slot as usize] = EMPTY_RANGE_POS;
                    bucket.swap_remove(i);
                    if let Some(&(moved_slot, _)) = bucket.get(i) {
                        self.index[moved_slot as usize] = i as u32;
                    }
                } else {
                    i += 1;
                }
            }
        }
    }

    fn part_ranges(&self, part: u32, parts: u32) -> impl Iterator<Item = &(T, u64, u64)> {
        let iter: Box<dyn Iterator<Item = &(T, u64, u64)> + '_> = if parts == HEAP_ROUND as u32 {
            Box::new(self.parts[part as usize].iter().map(|(_, range)| range))
        } else {
            Box::new(
                self.parts
                    .iter()
                    .flat_map(move |bucket| bucket.iter().filter(move |(s, _)| s % parts == part).map(|(_, range)| range)),
            )
        };
        iter
    }

    #[cfg(test)]
    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.parts
            .iter()
            .flat_map(|bucket| bucket.iter().map(|(_, range)| range))
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges, SweepParts};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.get(slot).is_none(), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
        ranges.clear();
        assert_eq!(ranges.ranges().count(), 0);
        assert!(ranges.get(0).is_none());
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for i in 0..72_000u32 {
            let slot = i * 10;
            let copy = &copies[i as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }

    #[test]
    fn buffer_sweep_part_spans_stay_exact_on_update_and_forget() {
        let sh_a = std::sync::Arc::new(1u64);
        let sh_b = std::sync::Arc::new(2u64);
        let mut sweep: SweepParts<u64> = SweepParts::default();
        sweep.set(0, Some((sh_a.clone(), 16, 64)));
        sweep.set(16, Some((sh_a.clone(), 8, 128)));
        sweep.set(1, Some((sh_b.clone(), 32, 96)));
        let (spans, views) = sweep.spans();
        assert_eq!(views, 3);
        let sa = spans.get(&(std::sync::Arc::as_ptr(&sh_a) as usize)).unwrap();
        assert_eq!((sa.1, sa.2), (8, 128));
        sweep.forget_part(0);
        let (spans, views) = sweep.spans();
        assert_eq!(views, 1);
        assert!(!spans.contains_key(&(std::sync::Arc::as_ptr(&sh_a) as usize)));
        assert!(spans.contains_key(&(std::sync::Arc::as_ptr(&sh_b) as usize)));
    }

    #[test]
    fn buffer_sweep_does_not_pin_dropped_shadows() {
        let sh_a = std::sync::Arc::new(10u64);
        let sh_b = std::sync::Arc::new(20u64);
        let ptr_a = std::sync::Arc::as_ptr(&sh_a) as usize;
        let ptr_b = std::sync::Arc::as_ptr(&sh_b) as usize;
        let mut sweep: SweepParts<u64> = SweepParts::default();
        sweep.set(0, Some((sh_a.clone(), 0, 64)));
        sweep.set(1, Some((sh_b.clone(), 0, 64)));
        // SweepParts stores Weak references and must not bump Arc::strong_count.
        assert_eq!(std::sync::Arc::strong_count(&sh_a), 1);
        assert_eq!(std::sync::Arc::strong_count(&sh_b), 1);
        drop(sh_a);
        let (spans, _) = sweep.spans();
        assert!(!spans.contains_key(&ptr_a));
        assert!(spans.contains_key(&ptr_b));
        // Clearing a slot whose Weak already expired must not underflow.
        sweep.set(0, None);
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VESPER_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VESPER_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VESPER_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Live `(due, waiting_for_memory)` texture upload queue depths for benchmark
/// loading-screen readiness checks (`HEAP_TEXTURES_QUEUE` layout:
/// `[slots, due, waiting_for_memory, uploaded_in_part, oldest_frames]`).
#[inline]
pub(crate) fn pending_texture_queue() -> (u64, u64) {
    (
        HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed),
        HEAP_TEXTURES_QUEUE[2].load(Ordering::Relaxed),
    )
}
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VESPER_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VESPER_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let changed = host.buffer_changes();
    let all = kept.passes == 0 || (kept.passes.is_multiple_of(HEAP_ROUND) && !heap_spread());
    let slots = if all {
        kept.clear_all();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others (deduplicated so
        // slots in both `part` and `changed` are not looked up twice).
        // Unchanged live slots keep their cached `BufferSweep` entry and skip
        // `host.mirror()` / `buffer_copy()` entirely.
        let part = (kept.passes % HEAP_ROUND) as u32;
        let mut slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
        if !changed.is_empty() {
            slots.extend(changed);
            slots.sort_unstable();
            slots.dedup();
        }
        slots
    } else {
        changed
    };
    kept.passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    enum SlotResult {
        Keep,
        Update(u64, Option<((std::sync::Arc<crate::shadow::Shadow>, u64, u64), bool)>),
    }
    let cached_keys: &[u64] = &kept.keys;
    let picked_on = crate::picked::on();
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| -> SlotResult {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return SlotResult::Update(0, None);
        }
        let Some(handle) = heap.handle(index) else {
            return SlotResult::Update(0, None);
        };
        let cached = cached_keys.get(index as usize).copied().unwrap_or(0);
        if cached != 0 && !picked_on && host.mirrored_key(index, handle) == Some(cached) {
            return SlotResult::Keep;
        }
        let Some(view) = host.mirror(index, handle, true) else {
            return SlotResult::Update(0, None);
        };
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(&view) else {
            return SlotResult::Update(0, None);
        };
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = picked_on && view_kind(&view) == Some(ResourceType::Uav);
        let key = host.quick_key(index);
        SlotResult::Update(key, Some(((shadow, address, address + len), written)))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        let _ = found[n].set(looked);
    });
    if alive
        && let Some(why) = crate::descriptor::host::device_removed()
        && !GONE.swap(true, Ordering::Relaxed)
    {
        let last: Vec<String> = slots
            .iter()
            .take(64)
            .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
            .map(|s| s.chars().take(200).collect())
            .collect();
        tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
        crate::host::log_removal_context();
    }
    for (index, result) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        if let SlotResult::Update(key, shows) = result {
            let range = shows.map(|(range, written)| {
                if written {
                    unordered.push(range.clone());
                }
                range
            });
            kept.set(index, range);
            kept.set_key(index, key);
        }
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover (merged from cached
    // per-part spans rather than rescanning every slot in `ranges`).
    let (spans, views) = kept.spans();
    let copy_count = spans.len();
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VESPER_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(copy_count);
    if every <= 1 {
        if !kept.unwatched.is_empty() {
            kept.unwatched.clear();
        }
        for (shadow, from, to) in spans.into_values() {
            let clamped = to.min(from + shadow.left(from));
            found.push((shadow, from, clamped));
        }
    } else {
        let mut next_unwatched = std::collections::HashMap::with_capacity(kept.unwatched.len());
        for (shadow, from, to) in spans.into_values() {
            if shadow.unwatched() {
                let id = shadow.id();
                if let Some(&(last, low, high)) = kept.unwatched.get(&id)
                    && frame >= last && frame - last < every && low <= from && to <= high
                {
                    next_unwatched.insert(id, (last, low, high));
                    continue;
                }
                next_unwatched.insert(id, (frame, from, to));
            }
            let clamped = to.min(from + shadow.left(from));
            found.push((shadow, from, clamped));
        }
        kept.unwatched = next_unwatched;
    }
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    // `watch::look_at_holes()` is run on the background meter thread (`host.rs`)
    // so `VirtualQuery` hole scans never stall `heap_buffer_pass` / `HostList::close()`.
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies = copy_count,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        if bind_cache() && self.host_topology == Some(host) {
            return;
        }
        self.host_topology = Some(host);
        // SAFETY: an open list.
        unsafe {
            list.list
                .raw_state()
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_root_params.clear_all();
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
    }

    #[inline]
    fn invalidate_compute_state(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.host_root_params.clear(true);
    }

    #[inline]
    fn set_root_cbv(&mut self, list: &HostList, compute: bool, param: u32, gpu: u64) {
        if !self.host_root_params.changed(compute, param, ROOT_CBV, gpu) {
            return;
        }
        let l = list.list.raw_state();
        // SAFETY: an open list; `gpu` is in live memory.
        unsafe {
            if compute {
                l.SetComputeRootConstantBufferView(param, gpu);
            } else {
                l.SetGraphicsRootConstantBufferView(param, gpu);
            }
        }
    }

    #[inline]
    fn set_root_srv(&mut self, list: &HostList, compute: bool, param: u32, gpu: u64) {
        if !self.host_root_params.changed(compute, param, ROOT_SRV, gpu) {
            return;
        }
        let l = list.list.raw_state();
        // SAFETY: an open list; `gpu` is in live memory.
        unsafe {
            if compute {
                l.SetComputeRootShaderResourceView(param, gpu);
            } else {
                l.SetGraphicsRootShaderResourceView(param, gpu);
            }
        }
    }

    #[inline]
    fn set_root_uav(&mut self, list: &HostList, compute: bool, param: u32, gpu: u64) {
        if !self.host_root_params.changed(compute, param, ROOT_UAV, gpu) {
            return;
        }
        let l = list.list.raw_state();
        // SAFETY: an open list; `gpu` is in live memory.
        unsafe {
            if compute {
                l.SetComputeRootUnorderedAccessView(param, gpu);
            } else {
                l.SetGraphicsRootUnorderedAccessView(param, gpu);
            }
        }
    }

    #[inline]
    fn set_root_table(
        &mut self,
        list: &HostList,
        compute: bool,
        param: u32,
        handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        if !self.host_root_params.changed(compute, param, ROOT_TABLE, handle.ptr) {
            return;
        }
        let l = list.list.raw_state();
        // SAFETY: an open list; `handle` is in the bound view heap.
        unsafe {
            if compute {
                l.SetComputeRootDescriptorTable(param, handle);
            } else {
                l.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
    }

    #[inline]
    fn set_root_constants(
        &mut self,
        list: &HostList,
        compute: bool,
        param: u32,
        values: &[u32],
        offset: u32,
    ) {
        if !self.host_root_params.changed_constants(compute, param, offset, values) {
            return;
        }
        let l = list.list.raw_state();
        // SAFETY: an open list; `values` covers the parameter.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, values.len() as u32, values.as_ptr().cast(), offset);
            } else {
                l.SetGraphicsRoot32BitConstants(param, values.len() as u32, values.as_ptr().cast(), offset);
            }
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx)
                && (slot.address != v.address || slot.size != v.size || slot.stride != v.stride)
            {
                *slot = *v;
                self.host_vb_valid &= !(1u32 << idx);
                self.host_vb_views[idx] = D3D12_VERTEX_BUFFER_VIEW::default();
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let from = (start as usize).min(self.vertex.len());
        let to = from.saturating_add(count as usize).min(self.vertex.len());
        for idx in from..to {
            let slot = &mut self.vertex[idx];
            if slot.address != 0 || slot.size != 0 || slot.stride != 0 {
                *slot = VertexView::default();
                self.host_vb_valid &= !(1u32 << idx);
                self.host_vb_views[idx] = D3D12_VERTEX_BUFFER_VIEW::default();
            }
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index.address != next.address
            || self.index.size != next.size
            || self.index.format != next.format
        {
            self.index = next;
            self.host_ib_valid = false;
        }
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VESPER_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        let cache = bind_cache();
        if cache
            && handles.len() <= 8
            && self.targets_set
            && self.target_handles.as_slice() == handles
            && self.depth_handle == depth
            && let Some(cached) = &self.host_targets
            && cached.all_live
            && usize::from(cached.raw_rtv_len) == handles.len()
        {
            let mut same = crate::descriptor::dsv_record(depth).map(|r| r.key()) == cached.raw_dsv;
            if same {
                for (i, &h) in handles.iter().enumerate() {
                    if crate::descriptor::rtv_record(h).map(|r| r.key()) != cached.raw_rtvs[i] {
                        same = false;
                        break;
                    }
                }
            }
            if same {
                return;
            }
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets_states_epoch = 0;
        self.targets.clear();
        let mut views: Few<(Option<&ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>), 8> = Few::default();
        let mut keys: Few<TargetKey, 8> = Few::default();
        let mut raw_rtvs: [Option<(usize, [u32; 7])>; 8] = [None; 8];
        let mut all_live = handles.len() <= 8;
        for (idx, &h) in handles.iter().enumerate() {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                all_live = false;
                continue;
            };
            if idx < 8 {
                raw_rtvs[idx] = Some(record.key());
            }
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                all_live = false;
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv_rec = crate::descriptor::dsv_record(depth);
        let raw_dsv = dsv_rec.map(|r| r.key());
        let dsv = dsv_rec.and_then(|record| {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                all_live = false;
                return None;
            };
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let dsv_key = dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key()));
        let now = (keys.len() <= 8).then(|| {
            let mut rtv_keys = [TargetKey::default(); 8];
            rtv_keys[..keys.len()].copy_from_slice(&keys);
            HostTargets {
                rtv_len: keys.len() as u8,
                rtvs: rtv_keys,
                dsv: dsv_key,
                raw_rtv_len: handles.len().min(8) as u8,
                raw_rtvs,
                raw_dsv,
                all_live,
            }
        });
        if cache
            && let (Some(prev), Some(curr)) = (&self.host_targets, &now)
            && prev.rtv_len == curr.rtv_len
            && prev.rtvs[..usize::from(prev.rtv_len)] == curr.rtvs[..usize::from(curr.rtv_len)]
            && prev.dsv == curr.dsv
        {
            self.host_targets = now;
            return;
        }
        self.host_targets = now;
        let mut rtvs: Few<D3D12_CPU_DESCRIPTOR_HANDLE, 8> = Few::default();
        for &(texture, desc) in views.iter() {
            rtvs.push(host.rtv(texture, desc.as_ref()));
        }
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.raw_state().OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if bind_cache()
            && self.host_viewports_set
            && self.viewports.len() == viewports.len()
            && self.viewports.iter().zip(viewports).all(|(a, b)| viewport_eq(a, b))
        {
            return;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        self.host_viewports_set = true;
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if bind_cache()
            && self.host_scissors_set
            && self.scissors.len() == rects.len()
            && self.scissors.iter().zip(rects).all(|(a, b)| {
                a.left == b.left && a.top == b.top && a.right == b.right && a.bottom == b.bottom
            })
        {
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        self.host_scissors_set = true;
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        let next = factor.copied();
        let same = match (self.blend, next) {
            (Some(a), Some(b)) => a.map(f32::to_bits) == b.map(f32::to_bits),
            (None, None) => true,
            _ => false,
        };
        if bind_cache() && self.host_blend_set && same {
            return;
        }
        self.blend = next;
        self.host_blend_set = true;
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if bind_cache() && self.host_stencil_set && self.stencil == Some(reference) {
            return;
        }
        self.stencil = Some(reference);
        self.host_stencil_set = true;
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        let next = [min, max];
        if bind_cache()
            && self.host_depth_bounds_set
            && self.depth_bounds.is_some_and(|cur| {
                cur[0].to_bits() == next[0].to_bits() && cur[1].to_bits() == next[1].to_bits()
            })
        {
            return;
        }
        self.depth_bounds = Some(next);
        self.host_depth_bounds_set = true;
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are re-emitted on the
    /// next draw (dirty flags cleared here). The dynamic descriptor slots and
    /// the tables made in them stay: the parts before the cut have not run yet,
    /// and they are given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_root_params.clear_all();
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.host_topology = None;
        self.host_viewports_set = false;
        self.host_scissors_set = false;
        self.host_blend_set = false;
        self.host_stencil_set = false;
        self.host_depth_bounds_set = false;
        self.host_vb_valid = 0;
        self.host_vb_views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        self.host_ib_valid = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        self.targets_states_epoch = 0;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
            self.host_viewports_set = true;
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
            self.host_blend_set = true;
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
            self.host_stencil_set = true;
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
            self.host_depth_bounds_set = true;
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`vesper_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use vesper_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == vesper_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => {
                    crate::shadow::offset_of(address, 1).map_or(0, |off| (off & 15) as u32)
                }
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        thread_local! {
            static MEMORY_READY_SCRATCH: std::cell::RefCell<(Vec<u64>, Vec<u64>, Vec<u32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        MEMORY_READY_SCRATCH.with_borrow_mut(|(addresses, written, constants)| {
            addresses.clear();
            written.clear();
            constants.clear();
            // (What it may write: its root views of unordered access.)
            written.extend(
                t.used
                    .iter()
                    .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
                    .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                        Some(&Root::View(address)) => Some(address),
                        _ => None,
                    }),
            );
            for root in self.roots_ref(compute) {
                match root {
                    // (Of a program that only walks structures, the structures'
                    // views below: its root views are constants and tables.)
                    Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                    Root::Constants(values) => constants.extend_from_slice(values),
                    _ => {}
                }
            }
            for u in &t.host.user_data {
                if u.root == RootType::Other(vesper_shader::emit::USER_VIEW_ADDRESS) {
                    addresses.push(self.view_address(compute, u.slot, u.dword));
                }
            }
            crate::memory::ready(list, heap, addresses, written, constants, use_, t.threads)
        })
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    #[allow(dead_code)]
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        self.prepare_with(list, p, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches,
    /// using an already-resolved [`HostPipeline`].
    fn prepare_with(&mut self, list: &HostList, p: &HostPipeline, indexed: bool, mesh: bool) -> bool {
        self.prepare_with_pso(list, p, indexed, mesh, &p.pso)
    }

    /// As [`State::prepare_with`], binding `pso` (for example `Launch::plain`
    /// when a direct or clamped mesh dispatch bypasses the amplification stage)
    /// directly so `self.host_pipeline` does not ping-pong between two PSOs.
    fn prepare_with_pso(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indexed: bool,
        mesh: bool,
        pso: &ID3D12PipelineState,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind_pso(list, p, false, pso) {
            return false;
        }
        let l = list.list.raw_state();
        // Vertex buffers the input layout reads: skip resolve/refresh/IASetVertexBuffers
        // for slots already bound on this host list with unchanged `self.vertex`.
        let cache = bind_cache();
        if !cache {
            self.host_vb_valid = 0;
        }
        let need = p.slots & !self.host_vb_valid;
        if need != 0 {
            let mut rem = need;
            let mut first_slot = 32usize;
            let mut last_slot = 0usize;
            let mut resolved_mask = 0u32;
            while rem != 0 {
                let slot = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                first_slot = first_slot.min(slot);
                last_slot = last_slot.max(slot);
                let v = self.vertex[slot];
                if v.address == 0 || v.size == 0 {
                    self.host_vb_views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                    resolved_mask |= 1u32 << slot;
                    continue;
                }
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    self.host_vb_views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                self.host_vb_views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    StrideInBytes: v.stride,
                };
                resolved_mask |= 1u32 << slot;
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                l.IASetVertexBuffers(
                    first_slot as u32,
                    Some(&self.host_vb_views[first_slot..=last_slot]),
                );
            }
            if cache {
                self.host_vb_valid |= resolved_mask;
            }
        }
        if indexed && !(cache && self.host_ib_valid) {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            if cache {
                self.host_ib_valid = true;
            }
        }
        let depth_target_state = if self.depth != 0 {
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            }
        } else {
            0
        };
        if !(cache
            && self.targets_states_epoch != 0
            && self.targets_states_epoch == list.epoch()
            && self.targets_depth_state == depth_target_state)
        {
            const RENDER_TARGET: u32 = 0x4;
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
            }
            if self.depth != 0 {
                // A depth texture shaders also write: what they wrote, first.
                list.twin_use(self.depth as This, false, true);
                crate::list::ensure_state(list, self.depth as This, depth_target_state);
            }
            if cache {
                self.targets_states_epoch = list.epoch();
                self.targets_depth_state = depth_target_state;
            }
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.bind_pso(list, p, compute, &p.pso)
    }

    fn bind_pso(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        pso: &ID3D12PipelineState,
    ) -> bool {
        let l = list.list.raw_state();
        // Textures picked by index, before anything asks for them.
        // Fast-path skips `early_textures` on 99.9% of 12,000 draws with 1 bool +
        // 1 relaxed atomic load (no `lock xchg` cache-line bounce per draw).
        let pso_raw = pso.as_raw() as usize;
        let has_bake = if !compute {
            let bakes = if pso_raw == self.host_pipeline {
                self.host_pipeline_bakes
            } else {
                p.stages.iter().any(|s| s.shader.bakes)
            };
            let frame = crate::frame::current();
            if bakes || EARLY_TEXTURES_FRAME.load(Ordering::Relaxed) != frame {
                self.early_textures(list, frame, bakes);
            }
            bakes
        } else {
            false
        };
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VESPER_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        let fallback = crate::host::fallback_heaps();
        if (fallback && !self.host_heaps_set) || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if fallback && view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if fallback && sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: Vec<Option<ID3D12DescriptorHeap>> = Vec::with_capacity(2);
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if !heaps.is_empty() {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
            self.host_root_params.clear_all();
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            self.host_root_params.clear(compute);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != pso_raw {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(pso) };
            self.host_pipeline = pso_raw;
            self.host_pipeline_bakes = has_bake;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, pso, &p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(list, &t.tables, compute);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some()
                || stage.shader.probe.is_some()
                || stage.shader.hdr_scrub.is_some()
                || stage.shader.reflect_history
            {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&vesper_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This)
                    || (writes && t.stores_by_address && t.host.writes_guest_memory())
                {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if t.host.root_srvs.contains(&vesper_shader::emit::SLOT_MEMORY_VAS)
                && memory.as_ref().and_then(|m| m.vas).is_none()
            {
                once!("a hardware BVH shader dropped: no page VA table");
                return false;
            }
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                self.set_root_constants(list, compute, param, values, 0);
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == vesper_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            self.set_root_srv(list, compute, param, m.directory);
                        }
                        continue;
                    }
                    if srv && slot == vesper_shader::emit::SLOT_MEMORY_VAS {
                        // Ours: per-page host GPU virtual addresses for AMD
                        // hardware BVH4 traversal.
                        if let Some(vas) = memory.as_ref().and_then(|m| m.vas) {
                            self.set_root_srv(list, compute, param, vas);
                        }
                        continue;
                    }
                    if srv && slot == vesper_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            Some(gpu) => self.set_root_srv(list, compute, param, gpu),
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == vesper_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the shader inspects typed/structured counts
                        // from its own tables without scanning all heap buffers.
                        match self.heap_strides(list) {
                            Some(gpu) => self.set_root_srv(list, compute, param, gpu),
                            None => once!("a shader queries descriptor sizes from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(vesper_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            vesper_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    if srv {
                        self.set_root_srv(list, compute, param, gpu);
                    } else {
                        self.set_root_cbv(list, compute, param, gpu);
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == vesper_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        self.set_root_uav(list, compute, param, m.faults);
                    }
                    continue;
                }
                if slot == vesper_shader::emit::SLOT_AMD_EXT {
                    // AMD's driver intercepts `u0, space2147420894` at PSO
                    // compile time; passing the live `m.faults` VA satisfies
                    // D3D12 root validation.
                    if let Some(m) = &memory {
                        self.set_root_uav(list, compute, param, m.faults);
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                let uav_writes = writes && (!write_skip() || t.host.written_root_uavs().contains(&slot));
                if !self.root_uav(list, address, param, compute, uav_writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VESPER_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VESPER_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VESPER_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            if !s.uav_capable() {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, self.pipeline);
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            let gpu = s.gpu(a) - (s.offset(a) & 15);
            self.set_root_uav(list, compute, param, gpu);
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (heap.id, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    let offset = s.offset(*a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`vesper_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        self.set_root_table(list, compute, param, handle);
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            heap.id,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        let offset = s.offset(*a);
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`vesper_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        self.set_root_table(list, compute, param, handle);
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    /// The GPU address of the bound view heap's stride/count table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// query counts of already-tabled views via `SLOT_TABLE_STRIDES`).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        // (`VESPER_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        let last = if per_heap { &host.buffer_frame } else { &FRAME };
        if last.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let heap_id = heap.id;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(heap_id, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host()
                        .filter(|h| !per_heap || h.strides_gpu() == Some(gpu))
                        .map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        self.heap_textures(list, heap, host);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, frame: u64, has_bake: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if early_ms == 0 && bake_ms == 0 {
            EARLY_TEXTURES_FRAME.store(frame, Ordering::Relaxed);
            return;
        }
        let bake = bake_ms > 0 && has_bake;
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let first = EARLY_TEXTURES_FRAME.load(Ordering::Relaxed) != frame
            && EARLY_TEXTURES_FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 96 MiB (enough for
            // all character skin inputs without multi-hundred-ms frame stalls).
            (left, 96 << 20)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && bake_exact() {
            // Ensure any async ahead-uploads (`VESPER_UPLOAD_AHEAD=1`) have
            // finished and flipped their host slots before `PS_BakeDecorations`
            // samples character skin/decoration inputs.
            crate::texture::ahead::wait_all();
        }
        // Note: do NOT skip subsequent bakes in the same frame via `BAKE_SERVED`
        // alone, because aliased virtual-address writes (`blocks_shown_elsewhere`)
        // can overwrite skin/decoration source bytes between bake draws without
        // bumping `texture_news().writes` or firing watch notices.
        let _ = BAKE_SERVED.load(Ordering::Relaxed);
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VESPER_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        self.heap_textures(list, heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VESPER_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VESPER_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VESPER_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VESPER_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VESPER_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VESPER_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                // (`VESPER_RESIDENCY=1` with 32 GiB of RAM or less: 128 MiB.)
                if crate::residency::limited_host_ram() { base.min(128 << 20) } else { base }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let baking = crate::texture::BAKING.get();
        let (mut due, census) = host.texture_slots_due(frame, if baking { 1 << 16 } else { 4096 });
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VESPER_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        // (`took` is since the last pass, of any heap and list: several a
        // frame, so this was often 256 frames, 13-18 s at 14-20 frames a
        // second; `VESPER_TEXTURE_LOOK_MS` counts by the frame's time.)
        let most = match look_ms() {
            Some(ms) => (ms / frame_ms(frame, now)).clamp(1, 256),
            None => (4000 / took).clamp(16, 256),
        };
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time and byte budget per pass so streaming bursts stay paced
        // across frames instead of stalling one frame for hundreds of milliseconds.
        // While the opaque benchmark loading screen is up between scenes (strictly
        // AFTER initial boot has reached gameplay and outside active measurement),
        // drain newly streamed area textures faster (only when memory isn't pressured)
        // so active gameplay measurement starts with crisp textures without ever
        // distorting cold-boot or active-gameplay behavior.
        let pressured = crate::residency::pressured();
        let critical = crate::residency::critical_commit();
        // During opaque benchmark scene transitions (after gameplay starts),
        // drain newly streamed textures eagerly as long as OS commit is not
        // critical (`phys_free` routinely sits below 2.5 GiB on 32 GiB hosts
        // even with 7-10 GiB of available commit).
        let bench_loading = crate::host::telemetry::bench_loading_active()
            && crate::host::telemetry::in_gameplay()
            && !critical;
        let cap_mb = crate::live_controls::tex_stage_mb();
        let per_frame = if bench_loading {
            per_frame.max(192 << 20)
        } else if cap_mb > 0 {
            per_frame.min(cap_mb << 20)
        } else {
            per_frame
        };
        let span = if bench_loading {
            std::time::Duration::from_millis(48)
        } else {
            std::time::Duration::from_millis(crate::live_controls::tex_stage_ms())
        };
        let catchup = crate::live_controls::tex_catchup();
        let (per_frame, span) = if !bench_loading && catchup && on_time >= 1024 && !critical {
            (
                per_frame.saturating_add(per_frame / 2),
                span.saturating_add(span / 2).min(std::time::Duration::from_millis(10)),
            )
        } else {
            (per_frame, span)
        };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // (`VESPER_RESIDENCY=1`, codec-d/cool_fox: always clamp speculative prefetch
        // under memory pressure, even when `VESPER_TEXTURE_STAGE_MB` is set; not for
        // a bake, which samples its textures at once.)
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let bytes_at_most = if required || bench_loading || (asked.is_some() && !pressured && !critical) {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                pressured,
                critical,
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        let mut served = true;
        for (pos, (index, write)) in due.into_iter().enumerate() {
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                served = false;
                break;
            }
            let early_bake_look = baking && pos >= on_time;
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VESPER_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    // When a bake pulls a recheck slot ahead of its scheduled
                    // due frame and it has not changed yet, preserve its
                    // existing schedule/look count so multi-bake frames never
                    // prematurely exhaust `RECHECK_FRAMES`.
                    if !early_bake_look {
                        match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                            Some(wait) => {
                                host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks + 1, uploaded)
                            }
                            None => host.texture_slot_done(index, write, None),
                        }
                    }
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(&desc);
                let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VESPER_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room && !baking {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // (`VESPER_RESIDENCY=1`: no new host texture or staging while
            // commit is short; after the unmapped slots above were let go.)
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let shows_other = !baking
                && crate::resource::held_only()
                && heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && crate::descriptor::host::show_after()
                && heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let view = heap.handle(index).and_then(|handle| {
                if shows_other || late { crate::descriptor::view(handle) } else { host.mirror(index, handle, true) }
            });
            let at_once = || {
                if late && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && crate::texture::unchanged(resource, first);
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if shows_other && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
                // Its bytes are in, or on the way there in a list before.
                if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_show_after(list, index, handle);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_ahead(job, index, handle);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                let _ = crate::residency::take_staging_deferred();
                readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            // A staging buffer refused or put off (`crate::residency`) leaves
            // the slot due: marking it served would lose its only retry.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if let Some((since, waited, away)) = host.texture_slot_since(index) {
                use crate::texlate::{Kind, note};
                note(if waited { Kind::Waited } else { Kind::Ready }, since);
                note(Kind::Noticed, away);
            }
            let staged_info = crate::texture::staged(resource, there.is_none());
            // For a mip-0 upgrade (`shows_other`), never flip away from a valid
            // coarser mip if the new mip is only partially mapped or failed to
            // stage: keep the slot in the retry queue until mip 0 is complete
            // (and `texture_slots_flip` further verifies `has_held_texels` after
            // submission-time refresh).
            let flip_deferred = shows_other
                && (partly.is_some()
                    || staged_info.is_none_or(|(bytes, whole)| bytes == 0 || !whole));
            if shows_other && !flip_deferred && let Some(handle) = heap.handle(index) {
                host.texture_slot_flip(list, index, handle);
            }
            if late && let Some(handle) = heap.handle(index) {
                host.texture_slot_show_after(list, index, handle);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = staged_info.unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None if flip_deferred => Some((frame + 1, 0)),
                None => (!whole).then_some((frame + 15, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
        if baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // Skip dead BVH skinning / ray-only dispatches before pipeline bind or clamping.
        if crate::pipeline::bvh_input_skipped(self.pipeline as This)
            || crate::pipeline::ray_only_skipped(self.pipeline as This)
        {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, vesper_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.raw_state().SetComputeRoot32BitConstant(param, threads[0], word) };
                self.host_root_params.invalidate(true, param);
            }
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        self.buffers_written();
        if crate::indirect::dispatch_runs_mode() < 2 {
            self.dispatch_runs_close();
        }
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        self.after_dispatch(list, p);
    }

    /// What follows a dispatch of `p`, direct or indirect: the stand-in for
    /// the indirect light, HDR/reflection sanitization, and the light probe.
    fn after_dispatch(&mut self, list: &HostList, p: &HostPipeline) {
        if let Some(stage) = p.stages.first() {
            if let Some(role) = stage.shader.ambient
                && crate::ambient::on()
                && self.ambient(list, p, role)
            {
                self.invalidate_compute_state();
            }
            if stage.shader.reflect_history
                && crate::ambient::on()
                && let Some((d, image)) = self.table_view(
                    stage.translated(),
                    true,
                    ResourceType::Uav,
                    crate::ambient::REFLECT_HISTORY,
                )
                && d.Format.0 == 42
                && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && crate::ambient::after_reflect_history(list, image, [d.Width as u32, d.Height])
            {
                self.invalidate_compute_state();
            }
            if stage.shader.hdr_scrub.is_some() && crate::ambient::scrub_on() {
                let t = stage.translated();
                let mut seen: Vec<(u8, u32)> = Vec::new();
                let mut targets: Vec<(crate::ambient::ScrubKind, D3D12_GPU_DESCRIPTOR_HANDLE, [u32; 2])> = Vec::new();
                for u in t.used.iter().filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table) {
                    let key = (u.slot, u.table_offset_dwords);
                    if seen.contains(&key) {
                        continue;
                    }
                    seen.push(key);
                    let Some((d, image)) = self.table_view(t, true, ResourceType::Uav, key) else {
                        continue;
                    };
                    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        || d.DepthOrArraySize != 1
                        || d.SampleDesc.Count != 1
                        || d.Width == 0
                        || d.Height == 0
                    {
                        continue;
                    }
                    let kind = match d.Format.0 {
                        26 => crate::ambient::ScrubKind::Float3,
                        10 | 2 => crate::ambient::ScrubKind::Float4,
                        _ => continue,
                    };
                    targets.push((kind, image, [d.Width as u32, d.Height]));
                }
                if !targets.is_empty() {
                    let pre = D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    };
                    let post = D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
                        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    };
                    let enhanced = crate::host::host().is_some_and(|h| h.enhanced_barriers());
                    // SAFETY: open list; falls back to a coalesced legacy UAV barrier when
                    // Enhanced Barriers are unavailable.
                    unsafe {
                        if !(enhanced && list.list.enhanced_global(pre)) {
                            list.list.barriers(&[D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                ..Default::default()
                            }]);
                        }
                    }
                    let mut scrubbed = false;
                    for (kind, image, size) in targets {
                        scrubbed |= crate::ambient::scrub_2d_dispatch(list, kind, image, size);
                    }
                    if scrubbed {
                        // SAFETY: open list.
                        unsafe {
                            if !(enhanced && list.list.enhanced_global(post)) {
                                list.list.barriers(&[D3D12_RESOURCE_BARRIER {
                                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                    ..Default::default()
                                }]);
                            }
                        }
                        self.invalidate_compute_state();
                    }
                }
            }
        }
        if p.stages.first().is_some_and(|s| s.shader.probe.is_some()) {
            self.light_probe(list, p, true);
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, REFLECTIONS, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let entry = |kind: ResourceType, at: (u8, u32)| self.table_view(t, true, kind, at);
        let image = match role {
            Role::Resolve => entry(ResourceType::Uav, LIGHT),
            Role::Radiance => entry(ResourceType::Uav, RADIANCE),
            Role::Air => entry(ResourceType::Uav, AIR),
            // The first of the places that holds a 2D image of the format.
            Role::Reflect => REFLECTIONS.iter().find_map(|&at| {
                entry(ResourceType::Uav, at).filter(|(d, _)| {
                    d.Format.0 == 42 && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                })
            }),
        };
        let depth = match role {
            Role::Resolve => entry(ResourceType::Srv, DEPTH),
            Role::Radiance | Role::Air | Role::Reflect => image,
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = match role {
            Role::Resolve | Role::Reflect => 42,
            Role::Radiance | Role::Air => 26,
        };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || (seen.Width, seen.Height) != (of.Width, of.Height) || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        })
    }

    /// The view a shader of the bound pipeline reads through a table, at
    /// (root parameter, dwords into the table): its texture's or buffer's
    /// description and its place in the bound view heap. Tables made afresh
    /// for the draw are found where they were made (`ambient_tables`).
    fn table_view(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
            View::Shader(r, _) | View::Unordered(r, ..) => r,
            _ => return None,
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The place in the bound view heap of the view a shader of the bound
    /// pipeline reads through a table at (root parameter, dwords into the
    /// table), whatever it views (buffers too).
    fn table_handle(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some(heap.gpu_handle((start + offset * 4) / 32))
    }

    /// The light probe after a draw or dispatch (`crate::lightprobe`).
    fn light_probe(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        use crate::lightprobe::{AVERAGE, BEFORE, LUX_IN, LUX_OUT, Role};
        let Some(stage) = p.stages.iter().find(|s| s.shader.probe.is_some()) else {
            return;
        };
        let t = stage.translated();
        let done = match (stage.shader.probe, compute) {
            (Some(Role::Exposure), false) => match (
                self.table_handle(t, false, ResourceType::Srv, AVERAGE),
                self.table_handle(t, false, ResourceType::Srv, BEFORE),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_exposure(list, a, b),
                _ => {
                    once!("light probe: the exposure program's inputs are not where they were");
                    false
                }
            },
            (Some(Role::Lux), true) => match (
                self.table_handle(t, true, ResourceType::Srv, LUX_IN),
                self.table_handle(t, true, ResourceType::Uav, LUX_OUT),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_lux(list, a, b),
                _ => {
                    once!("light probe: the lux program's views are not where they were");
                    false
                }
            },
            _ => false,
        };
        if done {
            self.invalidate_compute_state();
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VESPER_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VESPER_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        self.dispatch_runs_close();
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        let launch = p.and_then(|p| p.launch.as_ref());
        // CPU-known mesh dispatches bypass the `[1,1,1]` Amplification Shader
        // stage once `launch.plain()` is ready; if not compiled yet, kick off
        // an asynchronous background compile and fall back to the already-built
        // launch PSO so hot list-translation threads never stall in `CreatePipelineState`.
        let plain = launch.and_then(|l| l.plain_if_ready());
        let direct_pso = p.map(|p| plain.unwrap_or(&p.pso));
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && p.zip(direct_pso)
                .is_some_and(|(p, pso)| self.prepare_with_pso(list, p, false, true, pso))
            && match list.list.list6() {
                Some(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = p {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    let count = x.min(65_535);
                    let dispatched = match (launch, plain) {
                        (None, _) | (Some(_), Some(_)) => {
                            // SAFETY: an open list with `plain` (or the plain mesh
                            // pipeline) and everything set by `prepare_with_pso`.
                            unsafe { l6.DispatchMesh(count, 1, 1) };
                            true
                        }
                        (Some(launch), None) if crate::indirect::launch::now() => {
                            let ok = crate::indirect::launch::record(
                                list,
                                launch.roots,
                                crate::indirect::launch::Launch::Direct(count),
                            );
                            self.host_root_params.invalidate_slots(false, &launch.roots);
                            ok
                        }
                        (Some(_), None) => false,
                    };
                    self.drew(list, p);
                    self.mesh_scissor(list, false);
                    if dispatched {
                        DRAWN.fetch_add(1, Ordering::Relaxed);
                    }
                    dispatched
                }
                None => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// Whether the table in root parameter `slot` holds, at a place where
    /// the shader moves halves as unsigned integers, a 16-bit float or
    /// signed buffer view: it is made afresh with that view's unsigned
    /// twin (`descriptor::host::half_view`).
    fn halves_shown(&self, plan: &TablePlan, slot: u8, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return false;
        };
        let mut shown = false;
        for &(_, at) in plan.half.iter().filter(|h| h.0 == slot) {
            let Some(view) = crate::descriptor::view(table + u64::from(at) * 4) else {
                continue;
            };
            if crate::descriptor::host::half_view(&view).is_some() {
                shown = true;
            } else if let Some(format) = crate::descriptor::host::half_inexact(&view) {
                once!(
                    format,
                    "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                );
            }
        }
        shown
    }

    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            if let View::Constant(address, size) = view {
                if u.kind == ResourceType::Cbv && crate::port_cbv::in_place_on() {
                    crate::port_cbv::in_place(size);
                    if let Some(shadow) = in_place_cbv_shadow(address, size) {
                        list.keep_shadow(&shadow);
                    }
                }
                host.slot_tabled(index);
                return;
            }
            readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer that must be copied to 256-byte-aligned scratch upload
    /// memory are made afresh for the draw in dynamic slots. When
    /// `VESPER_PORT_CBV=1` and `VESPER_INPLACE_CBV_TABLES=1`, tables whose
    /// declared constant buffers all lie in-place (`shadow.in_place()` with
    /// 16-byte raw alignment) and have no indexed/half-view overrides are
    /// mirrored directly in the title's own host heap slots instead, avoiding
    /// dynamic slab allocation and per-draw descriptor copying.
    ///
    /// Returns the dynamic-snapshotted tables' new byte offsets by root
    /// parameter; the other tables' slots are made in-place from the title's.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let inplace_cbv = inplace_cbv_tables() && crate::port_cbv::in_place_on();
        let direct_once = ready_once();
        let has_half = !plan.half.is_empty();
        let depth_tested = TESTED_DEPTH.get().0;
        let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), depth_tested);
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                if group.has_cbv || (has_half && self.halves_shown(plan, slot, compute)) {
                    fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                }
                continue;
            };
            let Some(heap) = self.heap_of(table) else {
                if group.has_cbv || (has_half && self.halves_shown(plan, slot, compute)) {
                    fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                }
                continue;
            };
            let Some(host) = heap.host() else {
                continue;
            };
            let once = direct_once
                && !group.has_uav
                && !group.entries.is_empty()
                && !has_half
                && (!group.has_cbv || inplace_cbv);
            let cache_key = once
                .then(|| {
                    let mut h = RecordHash::default();
                    for u in &group.entries {
                        let at = table.checked_add(u64::from(u.table_offset_dwords) * 4)?;
                        heap.index(at)?;
                        // SAFETY: verified descriptor slot inside a live title heap.
                        h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                    }
                    Some((table, slot, h.0))
                })
                .flatten();
            if let Some(key) = cache_key
                && let Some(known) = self.direct_tables.get(&key)
                && known.epoch == list.epoch()
                && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
            {
                if *depth && depth_tested != 0 {
                    TESTED_DEPTH.set((depth_tested, true));
                }
                continue;
            }
            let mut resolved_cbvs: [Option<(usize, std::sync::Arc<crate::shadow::Shadow>, u64, u32)>; 8] =
                [const { None }; 8];
            let mut resolved_len = 0usize;
            let mut resolved_overflow: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>, u64, u32)> =
                Vec::new();
            let needs_snapshot = if has_half && self.halves_shown(plan, slot, compute) {
                true
            } else if group.has_cbv {
                let mut ok = inplace_cbv
                    && group.indexed.is_empty()
                    && !heap.samplers()
                    && (table - heap.start) % 32 == 0
                    && !host.is_sampler()
                    && host.has_raw_twins()
                    && !group.needs_snapshot(heap, host.count(), table);
                if ok {
                    for (e_idx, u) in group.entries.iter().enumerate() {
                        if u.kind != ResourceType::Cbv {
                            continue;
                        }
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        if let Some(View::Constant(address, size)) = crate::descriptor::view(handle) {
                            if let Some(shadow) = in_place_cbv_shadow(address, size) {
                                if resolved_len < resolved_cbvs.len() {
                                    resolved_cbvs[resolved_len] = Some((e_idx, shadow, address, size));
                                } else {
                                    resolved_overflow.push((e_idx, shadow, address, size));
                                }
                                resolved_len += 1;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                !ok
            } else {
                group.needs_snapshot(heap, host.count(), table)
            };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                continue;
            }
            if group.entries.is_empty() {
                continue;
            }
            let depth_before = if cache_key.is_some() && depth_tested != 0 {
                let prev = TESTED_DEPTH.get();
                TESTED_DEPTH.set((prev.0, false));
                prev.1
            } else {
                false
            };
            let mut cbv_pos = 0usize;
            for (e_idx, u) in group.entries.iter().enumerate() {
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let next_cbv = if cbv_pos < resolved_len {
                    if cbv_pos < resolved_cbvs.len() {
                        resolved_cbvs[cbv_pos].as_ref()
                    } else {
                        resolved_overflow.get(cbv_pos - resolved_cbvs.len())
                    }
                } else {
                    None
                };
                if let Some((ci, shadow, address, size)) = next_cbv
                    && *ci == e_idx
                {
                    cbv_pos += 1;
                    if let Some(index) = heap.index(handle)
                        && host.mirror_in_place_cbv(index, handle, shadow, *address, *size)
                    {
                        crate::port_cbv::in_place(*size);
                        list.keep_shadow(shadow);
                        host.slot_tabled(index);
                        continue;
                    }
                }
                self.table_entry(list, u, compute);
            }
            if let Some(key) = cache_key {
                let depth = if depth_tested != 0 {
                    let d = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((depth_tested, depth_before || d));
                    d
                } else {
                    false
                };
                let epoch = list.epoch();
                let entry = self.direct_tables.entry(key).or_default();
                if entry.epoch != epoch {
                    entry.epoch = epoch;
                    entry.ready.clear();
                }
                if entry.ready.len() < 16 {
                    entry.ready.push((reader, depth));
                }
            }
        }
        // The view shown in place of the title's at dword `at` of the table
        // in root parameter `slot`, if the shader moves halves there and
        // the title's view is a 16-bit float or signed buffer view.
        let halved = |state: &Self, slot: u8, at: u32| -> Option<View> {
            if !plan.half.contains(&(slot, at)) {
                return None;
            }
            let Some(&Root::Table(table)) = state.roots_ref(compute).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::host::half_view(&crate::descriptor::view(table + u64::from(at) * 4)?)
        };
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Few<u32, 8> = Few::default();
            for index in &group.indexed {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                // The shader adds i32 byte offsets and shifts by 5.
                let idx = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                if !selected.contains(&idx) {
                    selected.push(idx);
                }
            }
            // The half places: the table reaches them and they are made
            // readable like the slots picked by index.
            if has_half {
                for h in plan.half.iter().filter(|h| h.0 == slot) {
                    let idx = h.1 / 8;
                    if !selected.contains(&idx) {
                        selected.push(idx);
                    }
                }
            }
            if selected.len() > 1 {
                selected.sort_unstable();
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                    // (Another table than the same slots made for a shader
                    // that reads them in the title's formats.)
                    if has_half && plan.half.contains(&(slot, k * 8)) {
                        h.add([u32::MAX, k, 0x4861_6c66]);
                    }
                }
                (table, n, h.0)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let depth_tested = TESTED_DEPTH.get().0;
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), depth_tested);
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once
                    && known.epoch == list.epoch()
                    && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
                {
                    if *depth && depth_tested != 0 {
                        TESTED_DEPTH.set((depth_tested, true));
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = if depth_tested != 0 {
                    let prev = TESTED_DEPTH.get();
                    TESTED_DEPTH.set((prev.0, false));
                    prev.1
                } else {
                    false
                };
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for &k in &*selected {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth = if depth_tested != 0 {
                    let d = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((depth_tested, depth_before || d));
                    d
                } else {
                    false
                };
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    if known.epoch != epoch {
                        known.epoch = epoch;
                        known.ready.clear();
                    }
                    if known.ready.len() < 16 {
                        known.ready.push((reader, depth));
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic_slab(heap.id, n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            if let Some(last) = self.dynamic.last_mut()
                && last.0 == heap.id
                && last.1 + last.2 == first
            {
                last.2 += n;
            } else {
                self.dynamic.push((heap.id, first, n));
            }
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            let frame = crate::frame::current();
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled_at(title + k, frame);
                }
            }
            let list_views = crate::descriptor::host::list_views() && !host.is_sampler();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays). Batch all dynamic
            // descriptor copies and displaced resource retirements for this table
            // via RAII guard so early returns never leak batch state.
            {
                let _batch = crate::descriptor::host::copies_guard();
                crate::descriptor::host::with_list_views_session(list_views, frame, |mut session| {
                    for k in 0..n {
                        let index = first + k;
                        // A view this list has made before: its descriptor copied,
                        // and nothing more if nothing changed in the list since.
                        if let Some(session) = session.as_deref_mut()
                            && (!has_half || halved(self, slot, k * 8).is_none())
                            && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                            && host.with_listed(session, list, recording, words, index, |listed, view, cached_copy| {
                                let kind = group
                                    .entry(k)
                                    .map(|u| u.kind)
                                    .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                                if let Some(kind) = kind {
                                    if depth_tested == 0 {
                                        if !(kind == ResourceType::Srv && listed.ready.0 == list.epoch() && listed.ready.1 == 0) {
                                            readable_with_copy(list, kind, view, Some(cached_copy));
                                            if kind == ResourceType::Srv {
                                                listed.ready = (list.epoch(), 0, false);
                                            }
                                        }
                                    } else {
                                        let tested = TESTED_DEPTH.get();
                                        if kind == ResourceType::Srv && listed.ready.0 == list.epoch() && listed.ready.1 == tested.0 {
                                            if listed.ready.2 {
                                                TESTED_DEPTH.set((tested.0, true));
                                            }
                                        } else {
                                            TESTED_DEPTH.set((tested.0, false));
                                            readable_with_copy(list, kind, view, Some(cached_copy));
                                            let depth = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                            if kind == ResourceType::Srv {
                                                listed.ready = (list.epoch(), tested.0, depth);
                                            }
                                        }
                                    }
                                }
                                if let Some(title) = title_first
                                    && listed.texture
                                    && listed.tabled != Some((title + k, kind.is_some()))
                                {
                                    listed.tabled = Some((title + k, kind.is_some()));
                                    host.texture_slot_tabled(title + k, kind.is_some());
                                    if n > 64 && kind.is_some() {
                                        host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                    }
                                }
                            })
                        {
                            continue;
                        }
                        let used = group.entry(k);
                        match crate::descriptor::view(table + u64::from(k) * 32) {
                            Some(View::Constant(address, size)) => {
                                // Renderer port 5: title memory in place is the
                                // card's to read where it is; nothing is copied.
                                if crate::port_cbv::in_place_on() {
                                    match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                                        Some(shadow) => {
                                            if host.constant_raw_at(list, index, &shadow, address, size) {
                                                crate::port_cbv::in_place(size);
                                                continue;
                                            }
                                            crate::port_cbv::copied(false);
                                        }
                                        None => crate::port_cbv::copied(true),
                                    }
                                }
                                if crate::port_rt::on()
                                    && let Some((buffer, gpu)) = list.placed_scratch(address as usize, size as usize)
                                {
                                    host.constant_at_offset(index, &buffer, gpu, 0, size);
                                    continue;
                                }
                                let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                                    host.make_null(index);
                                    continue;
                                };
                                let slot = (heap.id, index);
                                list.defer_constants(to, address as *const u8, size as usize, slot);
                                host.constant_at(index, &buffer, gpu, size);
                            }
                            Some(view) => {
                                if has_half {
                                    match halved(self, slot, k * 8) {
                                        Some(shown) => host.make_at(list, index, &shown),
                                        None => host.make_at(list, index, &view),
                                    }
                                } else {
                                    host.make_at(list, index, &view);
                                }
                                let kind = used.map(|u| u.kind).or_else(|| {
                                    selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                                });
                                if let Some(kind) = kind {
                                    readable(list, kind, &view);
                                }
                                // The title's slot is a table's: out of the queue
                                // of textures picked by index if the draw read it
                                // (its texture is up to date now), and for large
                                // tables that overlap bindless slots, made in place
                                // as the texture pass would have made it.
                                if let Some(title) = title_first
                                    && crate::descriptor::host::is_texture_view(&view)
                                {
                                    host.texture_slot_tabled(title + k, kind.is_some());
                                    if n > 64 && kind.is_some() {
                                        host.mirror_after(list, title + k, table + u64::from(k) * 32);
                                    }
                                }
                            }
                            None => {
                                host.make_null(index);
                                if used.is_some() {
                                    once!(slot, "a table entry without a view");
                                }
                            }
                        }
                    }
                });
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        self.dispatch_runs_close();
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        let ready = p.is_some_and(|p| self.prepare_with(list, p, false, false));
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !p.is_some_and(|p| p.rects);
        let ran = ready && (!rects || p.is_some_and(|p| self.rectangles_with(list, p, vertices, first)));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            self.drew(list, p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles_with(&mut self, list: &HostList, p: &HostPipeline, count: u32, first: u32) -> bool {
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.raw_state().IASetVertexBuffers(slot, Some(&[view])) };
            self.host_vb_valid &= !(1u32 << slot);
            self.host_vb_views[slot as usize] = D3D12_VERTEX_BUFFER_VIEW::default();
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        self.dispatch_runs_close();
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let p = crate::pipeline::host_pipeline(self.pipeline as This);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !p.is_some_and(|p| p.rects);
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && p.is_some_and(|p| self.prepare_with(list, p, true, false));
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(list, p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
        if let Some(p) = p {
            if p.stages.iter().any(|s| s.shader.is_exposure)
                && crate::lightprobe::exposure_clamp_on()
                && let Some(target) = self
                    .targets
                    .first()
                    .copied()
                    .filter(|&t| t != 0)
                    .and_then(|t| crate::resource::host_resource(t as This))
            {
                // SAFETY: a live host render target.
                let desc = unsafe { target.GetDesc() };
                if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    && desc.Width == 1
                    && desc.Height == 1
                    && desc.Format.0 == 2
                    && crate::lightprobe::clamp_exposure(list, target)
                {
                    self.batch = None;
                    self.invalidate_compute_state();
                }
            }
            if p.stages.iter().any(|s| s.shader.probe.is_some()) {
                self.batch = None;
                self.light_probe(list, p, false);
            }
        }
    }

    /// Draws the records of a run of indirect calls that the title has asked
    /// for and are not drawn yet, as one `ExecuteIndirect` ([`indirect_merge`]).
    /// Called before any other command or state change is recorded onto `list`.
    pub(crate) fn flush_indirect(&mut self, list: &HostList) {
        let Some(p) = self.pending.take() else { return };
        if p.count == 0 {
            return;
        }
        // SAFETY: an open list with everything set (the state of the run's
        // first call, unchanged since); the scratch buffer is live.
        unsafe { list.list.ExecuteIndirect(&p.signature, p.count, &p.scratch, p.first, None, 0) };
        DRAWN.fetch_add(u64::from(p.count), Ordering::Relaxed);
    }

    /// Ends any open batched indirect dispatch run (`VESPER_DISPATCH_RUNS`).
    pub(crate) fn dispatch_runs_close(&mut self) {
        self.dispatch_run = None;
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
        self.dispatch_run = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
        self.dispatch_run = None;
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.flush_indirect(list);
        self.batch = None;
        let (mut table, scratch) = crate::indirect::open_batch_cached(
            list,
            (id, &args.buffer, args.uav_capable()),
            &argument_copies(args),
        )?;
        self.invalidate_compute_state();
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        // Skip dead BVH skinning / ray-only dispatches before indirect argument clamping mutates buffers.
        if crate::pipeline::bvh_input_skipped(self.pipeline as This)
            || crate::pipeline::ray_only_skipped(self.pipeline as This)
        {
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VESPER_MESH_TEST=skip)");
            return false;
        }
        // One mesh record of a pipeline with the launch stage: the draw
        // reads it itself (`crate::indirect::launch`), no clamp of ours before it.
        if kind == MESH
            && max == 1
            && count.is_none()
            && let Some(launch) = &p.launch
            && crate::indirect::launch::now()
        {
            let offset = args.offset(arguments);
            if !offset.is_multiple_of(4) {
                why("a mesh record not 4-byte aligned");
                return false;
            }
            self.flush_indirect(list);
            self.dispatch_runs_close();
            if p.stages.iter().any(|stage| stage.translated().stores) {
                self.window = None;
                self.batch = None;
            }
            args.refresh(list, arguments, len);
            if !self.prepare_with(list, p, false, true) {
                why("prepare failed");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x} launched"), false));
            #[cfg(feature = "diagnostics")]
            list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
            let record = args.gpu(arguments);
            list.keep(&args.buffer);
            self.mesh_scissor(list, true);
            let launched = crate::indirect::launch::record(
                list,
                launch.roots,
                crate::indirect::launch::Launch::Record(record),
            );
            self.host_root_params.invalidate_slots(false, &launch.roots);
            self.drew(list, Some(p));
            self.mesh_scissor(list, false);
            if !launched {
                why("no budget for the launch");
                return false;
            }
            DRAWN.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind != DISPATCH {
            self.dispatch_runs_close();
        }
        let (bounded, at) = if !indirect_clamp() {
            self.flush_indirect(list);
            args.refresh(list, arguments, len);
            if let Some((s, count_at)) = &counter {
                s.refresh(list, *count_at, 4);
            }
            crate::indirect::sync_bypass_indirect(
                list,
                &args,
                counter.as_ref().map(|(s, _)| s.as_ref()),
            );
            self.window = None;
            self.batch = None;
            (args.buffer.clone(), args.offset(arguments))
        } else {
            // Renderer port 1: arguments (or their count) in the title's memory
            // read in place ([`in_place_order`]): clamped alone, right before
            // their execution, after a wait for every earlier shader write.
            let in_place = args.in_place() || counter.as_ref().is_some_and(|(s, _)| s.in_place());
            #[cfg(feature = "diagnostics")]
            if in_place {
                in_place_indirect(arguments, kind);
            }
            let ordered = in_place && in_place_order();
            // Alone (`VESPER_PORT_CONSTANTS_ORDER_ALONE=1`): no batch at all.
            // Else a batch that a shader writing buffers was recorded after is
            // not used: a new one is opened here, after it (what
            // `VESPER_INDIRECT_BATCH=1` does for every batch).
            let alone = ordered && in_place_alone();
            if ordered {
                if alone || self.batch.as_ref().is_some_and(|b| b.wrote) {
                    self.batch = None;
                }
                self.dispatch_runs_close();
                self.window = None;
            }
            let dispatch_run = if !alone
                && kind == DISPATCH
                && max == 1
                && count.is_none()
                && crate::indirect::dispatch_runs()
            {
                // Flush any pending merged indirects unconditionally before
                // `gather_dispatch`, since batch rollover can open a new clamp
                // compute pass and clobber PSO/root signature & scratch args.
                self.flush_indirect(list);
                args.refresh(list, arguments, len);
                if let Some((scratch, at, opened)) = crate::indirect::gather_dispatch(
                    list,
                    &mut self.dispatch_run,
                    (args.id(), &args.buffer, args.uav_capable()),
                    || argument_copies(&args),
                    args.offset(arguments),
                    kind,
                ) {
                    if opened {
                        self.invalidate_compute_state();
                    }
                    Some((scratch, at))
                } else {
                    None
                }
            } else {
                None
            };
            // One record without a count: clamped in a batch (`batches`).
            let batch = if dispatch_run.is_none() && !alone && batches() > 0 && max == 1 && count.is_none() {
                args.refresh(list, arguments, len);
                self.batched(list, &args, arguments, kind)
            } else {
                None
            };
            if dispatch_run.is_some() || batch.is_some() {
                self.window = None;
            }
            // A window of records clamped in one pass (`windows`): for single
            // records without a count buffer, drawn by shaders that store to no
            // buffer. Anything else ends the window: it uses the scratch buffer
            // or may write the arguments.
            const WINDOW_USE: usize = usize::MAX - 0x77;
            let offset = args.offset(arguments);
            let windowed = windows()
                && !ordered
                && kind != DISPATCH
                && max == 1
                && count.is_none()
                && !p.stages.iter().any(|stage| stage.translated().stores);
            // Another host list (a new one after a cut, or this one after its
            // reset) has another scratch buffer, or this one's with old bytes.
            if !windowed || list.first_use(WINDOW_USE) {
                self.window = None;
            }
            let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
            let hit = self
                .window
                .as_ref()
                .filter(|w| same(w) && offset >= w.base)
                .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
                .map(|w| (w.scratch.clone(), offset - w.base));
            match dispatch_run.or(batch).or(hit) {
                Some(hit) => hit,
                None => {
                    // A record a short step after the last window's last one
                    // (the same step as that window's, if it had one): the
                    // title walks the buffer, so the ones that step apart
                    // after it are clamped with it.
                    let (step, records) = match &self.window {
                        Some(w) if windowed && same(w) => {
                            let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                            let step = offset.saturating_sub(last);
                            let walks = step >= u64::from(stride)
                                && step <= 256
                                && step % 4 == 0
                                && (w.records == 1 || step == u64::from(w.step));
                            if walks {
                                let cap = WINDOW_MOST.max(u64::from(window_records()));
                                let fit = (args.left(arguments) / step).min(cap) as u32;
                                (step as u32, (if w.records == 1 { window_records() } else { w.records * 2 }).min(fit).max(1))
                            } else {
                                (stride, max)
                            }
                        }
                        _ => (stride, max),
                    };
                    args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                    if let Some((s, at)) = &counter {
                        s.refresh(list, *at, 4);
                    }
                    // The clamp writes into a scratch buffer, and a run still
                    // waiting to be drawn may lie in that very one: draw it first.
                    self.flush_indirect(list);
                    // Bounded first: the clamp binds a compute pipeline of its
                    // own and copies clamped active records into a scratch
                    // buffer at offset 0.
                    let count_arg = counter.as_ref().map(|(s, at)| (s.as_ref(), s.offset(*at)));
                    // More than the record asked for: a window clamped ahead,
                    // whose unfilled slots must not spend the list's budget.
                    let bounded = if windowed && records > 1 {
                        crate::indirect::bound_ahead_shadow(list, (&args, offset), (kind, step, records))
                    } else {
                        crate::indirect::bound_shadow(list, (&args, offset), count_arg, (kind, step, records))
                    };
                    let Some(bounded) = bounded else {
                        self.window = None;
                        why("not bounded (no clamp, or arguments not 4-byte aligned)");
                        return false;
                    };
                    self.invalidate_compute_state();
                    self.window = windowed.then(|| Window {
                        copy: args.id(),
                        kind,
                        stride,
                        step,
                        base: offset,
                        records,
                        scratch: bounded.clone(),
                    });
                    (bounded, 0)
                }
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare_with(list, p, kind == INDEXED, false),
            MESH => {
                let pso = match &p.launch {
                    Some(launch) => match launch.plain() {
                        Some(plain) => plain,
                        None => {
                            why("no host pipeline without the launch stage");
                            return false;
                        }
                    },
                    None => &p.pso,
                };
                self.prepare_with_pso(list, p, false, true, pso)
            }
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // Merge consecutive single-record graphics indirect calls (non-mesh,
        // non-dispatch) whose stride matches the command signature's ByteStride.
        // Never defer DISPATCH here because `after_dispatch` mutates the list's
        // compute PSO/root signature immediately.
        let merge_step = u64::from(self.window.as_ref().map_or(stride, |w| w.step));
        if indirect_merge()
            && counter.is_none()
            && max == 1
            && kind != MESH
            && kind != DISPATCH
            && merge_step == u64::from(stride)
        {
            let continues = self.pending.as_ref().is_some_and(|pending| {
                use windows::core::Interface;
                std::ptr::eq(&*pending.scratch, &*bounded)
                    && pending.signature.as_raw() == signature.as_raw()
                    && u64::from(pending.step) == merge_step
                    && at == pending.first + u64::from(pending.count) * merge_step
            });
            if continues {
                if let Some(pending) = self.pending.as_mut() {
                    pending.count += 1;
                }
                self.drew(list, Some(p));
                return true;
            }
            self.flush_indirect(list);
            self.pending = Some(Pending {
                scratch: bounded.clone(),
                signature: signature.clone(),
                first: at,
                step: merge_step as u32,
                count: 1,
            });
            self.drew(list, Some(p));
            return true;
        }
        self.flush_indirect(list);
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.buffers_written();
        } else {
            self.drew(list, Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            // (The reflections' resolve is dispatched so.)
            self.after_dispatch(list, p);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VESPER_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    // Entries in `MADE` live for the process lifetime on the singleton host
    // device, so a small thread-local cache eliminates global mutex contention.
    thread_local! {
        static LOCAL: std::cell::RefCell<Vec<((u32, u32), ID3D12CommandSignature)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(sig) = LOCAL.with(|local| {
        local
            .borrow()
            .iter()
            .find(|(k, _)| *k == (kind, stride))
            .map(|(_, s)| s.clone())
    }) {
        return Some(sig);
    }
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let signature = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
            s.clone()
        } else {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            // SAFETY: a description of one argument; no root arguments.
            let result = unsafe {
                crate::host::host()?.device.CreateCommandSignature(
                    &desc,
                    None::<&ID3D12RootSignature>,
                    &mut signature,
                )
            };
            if let Err(e) = result {
                once!(error = %e, kind, stride, "host command signature refused");
                return None;
            }
            let signature = signature?;
            made.push(((kind, stride), signature.clone()));
            signature
        }
    };
    LOCAL.with(|local| local.borrow_mut().push(((kind, stride), signature.clone())));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Direct in-place table ready cache entry for one list ([`State::tables`]).
#[derive(Default)]
struct DirectTable {
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Whether descriptor tables whose declared constant buffers all lie in-place
/// (`VESPER_PORT_CBV=1`) are mirrored directly in the title's host heap
/// instead of being snapshotted into dynamic slots (`VESPER_INPLACE_CBV_TABLES=1`
/// opt-in; default off because bypassing `ListViews` loses cross-table SRV
/// caching and risks overwriting in-flight title CBV descriptor slots).
fn inplace_cbv_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_INPLACE_CBV_TABLES").is_some_and(|v| v == "1"))
}

/// Fast thread-local lookup of an in-place shadow suitable for a raw-twin CBV
/// view at `(address, size)` — identical validation to `HostHeap::constant_raw_at`.
fn in_place_cbv_shadow(address: u64, size: u32) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    thread_local! {
        static LAST: std::cell::RefCell<Option<(u64, u64, std::sync::Weak<crate::shadow::Shadow>)>> =
            const { std::cell::RefCell::new(None) };
    }
    let size_u64 = u64::from(size);
    let end = address.saturating_add(size_u64.max(1));
    let shadow = LAST.with(|last| {
        let mut last = last.borrow_mut();
        if let Some((s, e, weak)) = last.as_ref()
            && address >= *s
            && end <= *e
            && let Some(found) = weak.upgrade()
        {
            return Some(found);
        }
        let found = crate::shadow::find(address, size_u64).filter(|s| s.in_place())?;
        let (span_start, span_len) = found.span();
        *last = Some((
            span_start,
            span_start.saturating_add(span_len),
            std::sync::Arc::downgrade(&found),
        ));
        Some(found)
    })?;
    let offset = shadow.offset(address);
    let width = shadow.width();
    if offset >= width || !crate::port_cbv::raw_ok(offset) {
        return None;
    }
    let padded = u64::from(size.min(65536).next_multiple_of(256));
    let bytes = padded.min(width - offset) & !3;
    if bytes == 0 {
        return None;
    }
    Some(shadow)
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VESPER_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VESPER_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    readable_with_copy(list, kind, view, None);
}

fn readable_with_copy(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    cached_copy: Option<Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>>,
) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let copy = match cached_copy {
        Some(cached) => cached,
        None => crate::descriptor::host::buffer_copy(view),
    };
    if let Some((shadow, address, len)) = copy {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VESPER_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VESPER_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.raw_state().RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.raw_state().RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.raw_state().OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.raw_state().OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.raw_state().cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VESPER_TEXTURE_LOOK_MS`; unset: about
/// four seconds counted in passes, as before). The looks back off 1, 2, 4,
/// ... frames up to it. Measured (run light-22, `crate::texlate`): from
/// the last look that found a slot's memory away to its upload, half under
/// 0.5 s but nine in ten under 32 s: the memory had come long before.
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| match std::env::var("VESPER_TEXTURE_LOOK_MS") {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed == "0" {
                return None;
            }
            let ms = trimmed.parse::<u64>().ok().filter(|&ms| ms > 0)?;
            tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VESPER_TEXTURE_LOOK_MS)");
            Some(ms)
        }
        Err(_) => Some(500),
    })
}

/// The milliseconds of a frame lately (a mean over the last frames), from
/// the pass's frame number and clock.
fn frame_ms(frame: u64, now: u64) -> u64 {
    use std::sync::Mutex;
    static LAST: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 50.0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was_frame, was_ms, mean) = *last;
    if frame > was_frame {
        if was_frame != 0 {
            let each = now.saturating_sub(was_ms) as f64 / (frame - was_frame) as f64;
            last.2 = mean * 0.9 + each.clamp(1.0, 2000.0) * 0.1;
        }
        last.0 = frame;
        last.1 = now;
    }
    (last.2 as u64).max(1)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }

    #[test]
    fn pending_indirect_merge_flushes_contiguous_run_and_resets_state() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().unwrap();
        let (scratch, _) = host.shared_buffer(256).unwrap();
        let sig = super::host_signature(0, 16).unwrap();
        let mut s = super::State::default();
        s.pending = Some(super::Pending {
            scratch,
            signature: sig,
            first: 0,
            step: 16,
            count: 3,
        });
        let before = super::DRAWN.load(std::sync::atomic::Ordering::Relaxed);
        s.flush_indirect(&list);
        assert!(s.pending.is_none());
        let after = super::DRAWN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after >= before + 3);
    }

    #[test]
    fn root_bind_cache_deduplicates_and_invalidates_per_pipeline_side() {
        let mut cache = super::RootBindCache::default();
        assert!(cache.changed(false, 2, super::ROOT_SRV, 0x1000));
        assert!(!cache.changed(false, 2, super::ROOT_SRV, 0x1000));
        // Different value or kind triggers rebind.
        assert!(cache.changed(false, 2, super::ROOT_SRV, 0x2000));
        assert!(cache.changed(false, 2, super::ROOT_TABLE, 0x2000));
        // Compute side is independent of graphics side.
        assert!(cache.changed(true, 2, super::ROOT_TABLE, 0x2000));
        assert!(!cache.changed(true, 2, super::ROOT_TABLE, 0x2000));
        // Clearing compute side leaves graphics side cached.
        cache.clear(true);
        assert!(!cache.changed(false, 2, super::ROOT_TABLE, 0x2000));
        assert!(cache.changed(true, 2, super::ROOT_TABLE, 0x2000));
        // `clear_all` invalidates both sides.
        cache.clear_all();
        assert!(cache.changed(false, 2, super::ROOT_TABLE, 0x2000));
        assert!(cache.changed(true, 2, super::ROOT_TABLE, 0x2000));
    }
}
