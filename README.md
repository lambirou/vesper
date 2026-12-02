<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/hero-dark.svg?v=5">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/hero-light.svg?v=5">
  <img src="docs/media/hero-dark.svg?v=5" alt="Vesper v0.9.1 - AMD Radeon DirectX 12 Compatibility Runtime for Windows x64">
</picture>

<div align="center">

**[Join the Vesper community on Fluxer](https://fluxer.gg/vn3HEm5r)** for project updates, setup help, and AMD Radeon benchmark reports.

[![Release: v0.9.1](https://img.shields.io/badge/Release-v0.9.1-DC3E42?style=flat-square&labelColor=101216)](https://github.com/monte-alt/vesper/releases/latest)
[![GPU: AMD Radeon RDNA 2+](https://img.shields.io/badge/GPU-AMD%20Radeon%20(RDNA%202%2B)-DC3E42?style=flat-square&labelColor=101216)](#current-scope--requirements)
[![Target: Native 1440p 30 FPS](https://img.shields.io/badge/Target-Native%201440p%2030%20FPS-16191F?style=flat-square&labelColor=101216)](#benchmarks)
[![7-Scene Avg: 19.03 FPS](https://img.shields.io/badge/7--Scene%20Native-19.03%20FPS%20avg-2EC27E?style=flat-square&labelColor=101216)](#benchmarks)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-2EC27E?style=flat-square&labelColor=101216)](LICENSE)

**Clean-room Windows x64 DirectX 12 compatibility and renderer-porting runtime for Xbox Series ("Scarlett") titles, built in Rust for AMD Radeon GPUs.**

[Download v0.9.1](https://github.com/monte-alt/vesper/releases/latest) · [Current Scope](#current-scope--requirements) · [Benchmarks](#benchmarks) · [Build From Source](#build-from-source) · [Submit Telemetry](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml)

</div>

---

> [!IMPORTANT]
> **Bring Your Own Lawful Dump.** Vesper ships zero game files, proprietary executables, decrypted assets, keys, or downloads. Everything runs locally against user-supplied files under strict static clean-room checks (`cargo test -p xtask`). See [docs/asset-policy.md](docs/asset-policy.md).

---

## Current Scope & Requirements

Read this before downloading or opening an issue:

- **AMD Radeon port:** Vesper targets **AMD Radeon RDNA 2, RDNA 3, and RDNA 4 GPUs** (RX 6000, RX 7000, and RX 9000 series). The runtime uses AMD hardware BVH ray-node intersection (`VESPER_HW_BVH=1`), Shader Model 6.6, and hardware Mesh Shaders. RDNA 1 (RX 5000 series, no hardware mesh shaders), NVIDIA, and Intel GPUs are not targeted right now.
- **Native performance only (no upscaling focus yet):** All current work targets locked **native 1440p (`2560x1440`, `VESPER_RENDER_SCALE=1.0`, HW RT) at 30 FPS**. We do not care about upscaling (FSR / DLSS / XeSS) or frame generation yet, and tuning PRs for upscalers will wait until native 1440p performance is locked in.
- **Low-end builds are not supported right now:** Active testing targets higher-spec AMD systems with **16 GB+ VRAM**, **32 GB+ system RAM**, an **AVX2 CPU**, and **PCIe Resizable BAR / SAM enabled**. Lower-end builds, 8-12 GB VRAM cards, and Series S / low-RAM configs are unsupported at this stage.

| Requirement | Current Target |
|---|---|
| **OS** | Windows 11 x64 (24H2+ recommended; 23H2 requires Developer Mode for `GPU_UPLOAD` heaps) |
| **GPU** | AMD Radeon RX 6000 / 7000 / 9000 series (RDNA 2+, Mesh Shaders, SM 6.6, **16 GB+ VRAM**, SAM/ReBAR ON) |
| **CPU / RAM** | Modern AVX2 x64 CPU, **32 GB+ system RAM**, NVMe SSD |
| **Runtime** | DirectX 12 Agility SDK `1.614.1` (bundled in release ZIPs under `D3D12\`) |

---

## What's in `v0.9.1`

- **2-step launcher onboarding (`VesperLauncher.exe`):** Compact **Step 1: System Prechecks** (hardware readiness, Agility SDK, Developer Mode, ReBAR, paths) followed by **Step 2: Build Cache**.
- **Resumable cache preparation:** Stopping shader or pipeline preparation now keeps completed work (`warm-done.txt`) and resumes on the next run instead of restarting from 0%. Stages run sequentially across worker threads without shader/pipeline GPU contention.
- **Runtime fixes (`vesper.exe`):** Honors host memory pressure when returning idle CPU snapshots, restricts trusted dirty-mip reads to the selected texture span, separates sparse shadow refresh requests across submission planning, and ships with remapped paths and stripped symbols.
- **Launcher updates & crash triage:** Top-of-page **Download & Apply Update** banner (opt-in auto-update, off by default), plus integrated Fluxer crash-report linking and local telemetry ZIP packaging.
- **Built-in tooling from `v0.9.0`:** Portable `VesperLauncher.exe`, 7-scene deterministic benchmark suite (`VESPER_BENCH_SCRIPT`), input record/replay (`VESPER_INPUT_RECORD` / `VESPER_INPUT_PLAY`), isolated AMD shader disk cache (`driver-cache`, cutting cold `D3D12CreateDevice` init from 25.45 s to 66 ms), and the in-game `F3` HUD / `~` Control Center.

---

## Getting Started

1. Download **`Vesper-v0.9.1-win64.zip`** from [GitHub Releases](https://github.com/monte-alt/vesper/releases/latest) and verify its checksum against **`SHA256SUMS.txt`**:
   ```powershell
   Get-FileHash .\Vesper-v0.9.1-win64.zip -Algorithm SHA256
   ```
   *(Already on `v0.9.0`? Use **Updates -> Check for Updates -> Download & Apply Update** inside `VesperLauncher.exe`.)*
2. Extract the ZIP anywhere **outside** a git repository (for example, `D:\Vesper\`).
3. Run **`VesperLauncher.exe`**. It manages its own portable `vesper\` directory (`cache\`, `data\`, `telemetry\`, `launcher.json`) alongside `vesper.exe` and DirectX 12 Agility SDK `1.614.1`.
4. Point **Paths** at your own lawful title directory, clear any red items in **Step 1: System Prechecks**, finish **Step 2: Build Cache**, and launch **Play** or **Benchmark**.

> **In-Game Hotkeys:** `~` Control Center · `F3` Cycle Telemetry HUD (or Peek during loading) · `F2` Mouse Look

---

## Benchmarking & Submitting Telemetry

> [!TIP]
> **Finish cache preparation before recording benchmarks.** Cold shader translation and driver PSO compilation cause heavy CPU spikes that skew p95 frame times and 1% lows. Re-run **Build Cache** after every Vesper release or AMD driver update.

1. **Prepare cache:** Complete **Step 2: Build Cache** in `VesperLauncher.exe`. If you stop midway, the next run resumes from where it left off.
2. **Verify prechecks:** Confirm **SAM / Resizable BAR**, **WDDM 3.1+**, **Windows Developer Mode** (required on Win11 23H2), and **Agility SDK `1.614.1`** are green.
3. **Run native Series X tests:**
   - **7-Scene Suite (`Benchmark` tab):** Runs the automated 7-scene native 1440p HW RT circuit and writes a composite scorecard (`Avg FPS`, `p50`, `p99`, `1% Low`).
   - **Open-World Drive (`Home` tab):** Use **1440p Native · HW RT** with telemetry enabled and drive for 5-10 minutes.
4. **Share results:** Telemetry is local-only and never auto-uploads. Open a [Telemetry & Benchmark Report](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml), paste `summary.txt`, and attach your `vesper_report_*.zip`.

---

## Benchmarks

All numbers below were measured on **Windows 11 Pro**, **AMD Ryzen 7 5800X3D (8C/16T)**, **32 GB DDR4**, and **AMD Radeon RX 9070 XT (16 GB VRAM, SAM/ReBAR ON)** using **DirectX 12 Agility SDK `1.614.1`** at **Native Series X `2560x1440` (`VESPER_RENDER_SCALE=1.0`, HW RT)** with zero upscaling and zero frame generation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/perf-progression-dark.svg?v=5">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/perf-progression-light.svg?v=5">
  <img src="docs/media/perf-progression-dark.svg?v=5" alt="Vesper Native 1440p HW RT Driving Telemetry Progression">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/cpu-ram-dark.svg?v=5">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/cpu-ram-light.svg?v=5">
  <img src="docs/media/cpu-ram-dark.svg?v=5" alt="Vesper Stall Elimination and RX 9070 XT Native 1440p Snapshot">
</picture>

### 7-Scene Deterministic Suite (`1440p Native · HW RT`, Warmed Cache)

Captured on RX 9070 XT 16 GB at true native `2560x1440` (`VESPER_RENDER_SCALE=1.0`, `VESPER_HW_BVH=1`, zero upscaling):

| Scene | Avg FPS | p50 Frame Time | p99 Frame Time | 1% Low |
|---|---:|---:|---:|---:|
| 1 · Coastal Highway Cruise | `20.92 FPS` | `44.6 ms` | `109.5 ms` | `9.13 FPS` |
| 2 · Financial District (Sunset RT) | `13.75 FPS` | `61.0 ms` | `165.9 ms` | `6.03 FPS` |
| 3 · Dense Downtown Drive (Midday) | `12.48 FPS` | `70.4 ms` | `263.7 ms` | `3.79 FPS` |
| 4 · Downtown Street Walk | `18.47 FPS` | `52.3 ms` | `113.5 ms` | `8.81 FPS` |
| 5 · Neon Boulevard (Twilight) | `14.82 FPS` | `63.8 ms` | `141.1 ms` | `7.09 FPS` |
| 6 · High-Speed Aerial Flyover | `22.90 FPS` | `38.9 ms` | `98.2 ms` | `10.18 FPS` |
| 7 · Open-Water Speedboat Run | **`29.85 FPS`** | **`33.2 ms`** | **`49.1 ms`** | **`20.37 FPS`** |
| **7-Scene Composite** | **`19.03 FPS`** | - | - | **`6.57 FPS`** |

### Open-World Driving Progression (`1440p Native · HW RT`)

| Milestone | p50 FPS (ms) | p95 Frame Time | p99 / 1% Low | Frames > 100 ms | Main Change |
|---|---:|---:|---:|---:|---|
| Phase 0 (`8daed29`) | 18.27 (54.7 ms) | 216.4 ms | 436.1 ms (2.29 FPS) | 23.52% | Unoptimized baseline (`25` collapse windows) |
| Phase 1A (`04e1a70`) | 18.26 (54.8 ms) | 176.4 ms (`-18.5%`) | 313.6 ms (3.19 FPS) | 20.94% | Pre-warmed `128 MiB` `SEND_OWN` slab (`862.9 ms -> 2.1 ms`) |
| Phase 1B (`52bda3b`) | 16.71 (59.8 ms) | 154.2 ms (`-28.7%`) | 233.9 ms (4.28 FPS) | 20.17% | Coalesced `xmem` mapping (`WrPushLock` `35.9% -> 4.1%`) |
| Phase 1C (`45635f9`) | **20.69 (48.3 ms)** | 131.3 ms (`-39.3%`) | 221.4 ms (4.52 FPS) | 11.29% | O(log N) alias map, zero-alloc residency (`0` collapse windows) |
| **`v0.9.0` (`710a73f`)** | **20.08 (49.8 ms)** | **87.5 ms (`-59.6%`)** | **154.7 ms (6.46 FPS · `+182%`)** | **2.57% (`-89.1%`)** | **BVH/VRAM deadlock fix, O(1) CleanCache, `66 ms` D3D12 init** |

*Note: `v0.9.1` builds on the `v0.9.0` runtime baseline with memory-pressure snapshot, dirty-mip span, and sparse shadow refresh fixes plus launcher/cache-prep work. Next performance milestone is locked native 1440p 30 FPS.*

---

## Build From Source

### 1. Toolchain & Prerequisites
- **OS & Hardware:** Windows 11 x64, AVX2 CPU, AMD Radeon RDNA 2+ GPU (16 GB+ VRAM / 32 GB+ RAM recommended), SAM/ReBAR enabled.
- **Rust:** [rustup](https://rustup.rs/) (`rust-toolchain.toml` pins **`1.98.1-x86_64-pc-windows-msvc`**) + Visual Studio C++ Build Tools.
- **DirectX 12 Agility SDK `1.614.1`:** Place `D3D12Core.dll` under `D3D12\` next to `vesper.exe`.

### 2. Clone, Configure & Build
```powershell
git clone https://github.com/monte-alt/vesper.git
cd vesper

# Copy example config and point `game_dir` at your lawful dump (outside the repo)
Copy-Item vesper.example.toml vesper.toml

# Build optimized native release binary
$env:RUSTFLAGS = "-C target-cpu=native"
cargo +1.98.1-x86_64-pc-windows-msvc build --release --locked --bin vesper
```

### 3. Verify Policy & Tests
```powershell
cargo +1.98.1-x86_64-pc-windows-msvc test -p xtask --locked
cargo +1.98.1-x86_64-pc-windows-msvc test --workspace --locked
```

### 4. Supported Native Presets

| Profile | Target & Scale | Ray Tracing | Use |
|---|---|---|---|
| **1440p Native · HW RT** | Series X · `2560x1440`, `1.0x` | **HW RT** (`VESPER_HW_BVH=1`, `VESPER_BVH_BUILDER=1`) | **Primary target** for benchmarking and tuning |
| **1080p Native · HW RT** | Series X · `1920x1080`, `1.0x` | **HW RT** | Lower pixel-load comparison on Series X path |
| **1440p Native · Non-RT Fast** | Series X · `2560x1440`, `1.0x` | **Raster** (`VESPER_HW_BVH=0`, `VESPER_BVH_NO_HIT=1`) | Raster-only comparison baseline |
| **Clean Play · Zero Telemetry** | Series X · `2560x1440`, `1.0x` | **HW RT** | Play with CSV/DRED/PIX logging off |

*Upscaler and low-RAM/Series S presets are not actively supported while native 1440p 30 FPS is the focus.*

<details>
<summary>Verified <code>VESPER_*</code> runtime switches emitted by the launcher</summary>

All switches below are checked against Rust sources by `cargo test -p xtask`:

- **Display, HUD & Loading:** `VESPER_PRESET=auto`, `VESPER_RENDER_SCALE=1.0`, `VESPER_OUTPUT=2560x1440` (or `1920x1080`), `VESPER_BORDERLESS=1`, `VESPER_PANEL=1`, `VESPER_KBM_PC=1`, `VESPER_METER_OCCLUDED=1`, `VESPER_SKIP_INTRO=1`, `VESPER_LOADING_SCREEN=1` (set `0` for stock loading screen)
- **Ray Tracing & Ambient:** `VESPER_HW_BVH`, `VESPER_BVH_BUILDER`, `VESPER_BVH_NO_HIT`, `VESPER_BVH_INPUT_SKIP=0`, `VESPER_BVH_MAX_MB=1536`, `VESPER_AMBIENT`, `VESPER_AMBIENT_AIR`, `VESPER_AMBIENT_REFLECT`, `VESPER_AMBIENT_FLOOR`, `VESPER_HDR_SCRUB=1`
- **Command Lists, Barriers & Indirects:** `VESPER_MESH_LAUNCH=1`, `VESPER_ENHANCED_CLAMP=1`, `VESPER_COALESCE_BARRIERS=1`, `VESPER_DISPATCH_RUNS=1`, `VESPER_INDIRECT_MERGE=0`, `VESPER_INDIRECT_BATCH=2`, `VESPER_INDIRECT_WINDOW=1`, `VESPER_PARALLEL_LISTS=1`, `VESPER_THIN_BAKE=1`, `VESPER_TABLE_BATCH=1`, `VESPER_LIST_THREADS=8`, `VESPER_LANE_CORE=0`, `VESPER_MERGE_LISTS=192`, `VESPER_LIST_POOL_MAX=384`, `VESPER_SUBMIT_FRAMES=2`, `VESPER_JOIN_PARTS=16`, `VESPER_DSTORAGE_IO=direct`
- **Memory, ReBAR & Renderer Porting:** `VESPER_REBAR_STAGING=1`, `VESPER_REBAR_WINDOW_MB=0`, `VESPER_REBAR_UPLOAD=0`, `VESPER_INPLACE=0`, `VESPER_PORT_EXPAND=1`, `VESPER_INPLACE_HOT=1`, `VESPER_INPLACE_HOT_MB=512`, `VESPER_PORT_CONSTANTS=1`, `VESPER_PORT_DESCRIPTORS=1`, `VESPER_PORT_CBV=1`, `VESPER_PORT_JOURNAL=1`, `VESPER_PORT_RT=1`, `VESPER_PORT_GUARD=1`, `VESPER_GPU_ONLY_COPYBACK=2`, `VESPER_MAP_THREADS=1`, `VESPER_GPU_DETILE=1`, `VESPER_PARTIAL_DETILE=1`, `VESPER_TEXBACK_FREE=1`, `VESPER_SEND_OWN`, `VESPER_SEND_OWN_SLAB_MB`
- **Residency & Anti-Stutter Pacing:** `VESPER_RESIDENCY=1`, `VESPER_PRESSURE_PHYSICAL=1`, `VESPER_PRESSURE_FREE_MB=1536`, `VESPER_SECTION_TRIM`, `VESPER_BUFFER_IDLE_MS`, `VESPER_WAIT_RESIDENT=textures`, `VESPER_TEXTURE_NO_WAIT=1`, `VESPER_TEXTURE_STAGE_MS=6`, `VESPER_TEXTURE_STAGE_MB=64`, `VESPER_TEXTURE_CATCHUP=1`, `VESPER_DEFER_FREE_FRAMES=2`, `VESPER_MEMORY_CARD_MB=1792`, `VESPER_CARD_WINDOWS_MB=1536`, `VESPER_WINDOW_BUDGET_MB=1024`
- **Shader Tuning & Diagnostics:** `VESPER_RDNA_WAVE32=2`, `VESPER_NARROW_BARRIER=1`, `VESPER_LDS_INIT_HOIST=1`, `VESPER_FAST_RCP=1`, `VESPER_SHADER_OPT=3007`, `VESPER_D3D12_DRED=light`, `VESPER_PIX_MARKERS=1`, `VESPER_FRAME_CSV`, `VESPER_BENCH_SCRIPT`, `VESPER_INPUT_RECORD`, `VESPER_INPUT_PLAY`

</details>

---

## Reporting Issues & Contributing

- **Benchmarks & Telemetry (AMD Radeon):** [Telemetry & Benchmark Report](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml)
- **Launcher Bug (`VesperLauncher.exe`):** [Launcher Bug Report](https://github.com/monte-alt/vesper/issues/new?template=bug_launcher.yml)
- **Runtime / In-Game Bug (`vesper.exe`):** [Runtime Bug Report](https://github.com/monte-alt/vesper/issues/new?template=bug_runtime.yml)
- **Claim a Roadmap Task:** Check [ROADMAP.md](ROADMAP.md) and open a [Task Claim](https://github.com/monte-alt/vesper/issues/new?template=claim_task.yml)

### Docs
- [docs/architecture.md](docs/architecture.md) - Crate map, memory layout, and renderer-porting pipeline
- [docs/ray-tracing.md](docs/ray-tracing.md) - Hardware BVH4 ray-tracing architecture
- [docs/replay.md](docs/replay.md) - Single-frame GPU capture & replay debugging
- [docs/asset-policy.md](docs/asset-policy.md) - Clean-room repository rules
- [docs/brand/BRAND.md](docs/brand/BRAND.md) - Brand tokens and SVG marks
- [CONTRIBUTING.md](CONTRIBUTING.md) · [ROADMAP.md](ROADMAP.md) · [LICENSE](LICENSE) (GPL-3.0)
