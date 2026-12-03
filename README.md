<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/hero-dark.svg?v=6">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/hero-light.svg?v=6">
  <img src="docs/media/hero-dark.svg?v=6" alt="Vesper v0.9.2 - AMD Radeon DirectX 12 Compatibility Runtime for Windows x64">
</picture>

<div align="center">

**[Join the Vesper community on Fluxer](https://fluxer.gg/vn3HEm5r)** for project updates, setup help, and AMD Radeon benchmark reports.

[![Release: v0.9.2](https://img.shields.io/badge/Release-v0.9.2-DC3E42?style=flat-square&labelColor=101216)](https://github.com/monte-alt/vesper/releases/latest)
[![GPU: AMD Radeon RDNA 2+](https://img.shields.io/badge/GPU-AMD%20Radeon%20(RDNA%202%2B)-DC3E42?style=flat-square&labelColor=101216)](#current-scope--requirements)
[![Target: Native 1440p 30 FPS](https://img.shields.io/badge/Target-Native%201440p%2030%20FPS-16191F?style=flat-square&labelColor=101216)](#benchmarks-v091-vs-v092)
[![City Stress Avg: 21.41 FPS (+28.4%)](https://img.shields.io/badge/City%20Stress-21.41%20FPS%20(%2B28.4%25)-2EC27E?style=flat-square&labelColor=101216)](#benchmarks-v091-vs-v092)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-2EC27E?style=flat-square&labelColor=101216)](LICENSE)

**Clean-room Windows x64 DirectX 12 compatibility and renderer-porting runtime for Xbox Series ("Scarlett") titles, built in Rust for AMD Radeon GPUs.**

[Download v0.9.2](https://github.com/monte-alt/vesper/releases/latest) · [Current Scope](#current-scope--requirements) · [v0.9.1 vs v0.9.2 Benchmarks](#benchmarks-v091-vs-v092) · [Build From Source](#build-from-source) · [Submit Telemetry](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml)

</div>

---

> [!IMPORTANT]
> **Bring Your Own Lawful Dump.** Vesper ships zero game files, proprietary executables, decrypted assets, keys, or downloads. Everything runs locally against user-supplied files under strict static clean-room checks (`cargo test -p xtask`). See [docs/asset-policy.md](docs/asset-policy.md).

---

## Current Scope & Requirements

Read this before downloading or opening an issue:

- **AMD Radeon port:** Vesper targets **AMD Radeon RDNA 2, RDNA 3, and RDNA 4 GPUs** (RX 6000, RX 7000, and RX 9000 series). The runtime relies on AMD hardware BVH ray-node intersection (`VESPER_HW_BVH=1`), Shader Model 6.6, and hardware Mesh Shaders. RDNA 1 (RX 5000 series, no hardware mesh shaders), NVIDIA, and Intel GPUs are not targeted right now.
- **Native performance first (no upscaling focus yet):** All current work targets locked **native 1440p (`2560x1440`, `VESPER_RENDER_SCALE=1.0`, HW RT) at 30 FPS**. We do not care about upscaling (FSR / DLSS / XeSS) or frame generation yet, and upscaler PRs will wait until native 1440p performance is solid.
- **Low-end builds are not supported right now:** Active testing targets higher-spec AMD systems with **16 GB+ VRAM**, **32 GB+ system RAM**, an **AVX2 CPU**, and **PCIe Resizable BAR / SAM enabled**. Lower-end builds, 8-12 GB VRAM cards, and Series S / low-RAM configs are unsupported at this stage.

| Requirement | Current Target |
|---|---|
| **OS** | Windows 11 x64 (24H2+ recommended; 23H2 requires Developer Mode for `GPU_UPLOAD` heaps) |
| **GPU** | AMD Radeon RX 6000 / 7000 / 9000 series (RDNA 2+, Mesh Shaders, SM 6.6, **16 GB+ VRAM**, SAM/ReBAR ON) |
| **CPU / RAM** | Modern AVX2 x64 CPU, **32 GB+ system RAM**, NVMe SSD |
| **Runtime** | DirectX 12 Agility SDK `1.614.1` (bundled in release ZIPs under `D3D12\`) |

---

## What's New in `v0.9.2`

- **+28.4% average FPS & 70.3% fewer severe hitches:** City stress-suite average jumped from `16.67` to `21.41 FPS`, 1% lows rose from `7.40` to `9.21 FPS` (`+24.5%`), 0.1% lows rose from `4.10` to `6.92 FPS` (`+68.8%`), and >=100 ms hitches fell from `175` to `52` (`0` hitches in dense downtown midday driving).
- **5.25 GB lower peak RAM commit & 2.62 GB less shared GPU spillover:** Peak private commit dropped from `40.8 GB` to `35.6 GB` and shared GTT spillover dropped from `11.9 GB` to `9.3 GB` via disabled speculative unused PSO prewarming (`VESPER_SPECULATIVE_EARLY=0`), dynamic deferred-free tightening under memory pressure, `xmem` unmap eviction, two-tier fence-retired texture pooling, and capped DirectStorage worker threads (`VESPER_DSTORAGE_THREADS`).
- **Faster CPU submission & streaming:** Split texture/buffer descriptor tracking, parallel preludes, close-time refresh compaction, direct CBV/descriptor lookups, GDDR6 UAV placement with narrower barriers, and RX 9070 XT CopyQueue TDR safety (`VESPER_COPY_QUEUE=0`). Mean texture streaming latency dropped from `2,091 ms` to `790 ms` (half under `66 ms`).
- **Loading screen stall fixed:** Replaced draw-count heuristics with a direct loading-state check, removed the 8-second minimum display hold when intro skip is enabled, and added a compact corner loading widget when stock intros are left on.
- **Live Streaming Feed overlay:** Added an optional DirectStorage and texture-queue HUD card in the `~` Control Center (`Overlay` tab, `VESPER_STREAM_DIAG`).
- **Lazy memory section splitting (`PR #17`):** Splits large lazy title-memory allocations into 64 MiB sections (`VESPER_SECTION_MB`).
- **Simplified launcher presets (`VesperLauncher.exe` `v0.9.2`):** Removed FSR and Series S profiles. The launcher now ships 3 native Series X HW RT presets (**4K**, **1440p**, **1080p**) synced to the `v0.9.2` runtime tuning. Ray tracing and telemetry can be toggled directly in the launcher.
- **No shader cache rebuild required:** Upgrading from `v0.9.1` keeps your existing compiled shader cache intact.

---

## Getting Started

1. Download **`Vesper-v0.9.2-win64.zip`** from [GitHub Releases](https://github.com/monte-alt/vesper/releases/latest) and verify its checksum against **`SHA256SUMS.txt`**:
   ```powershell
   Get-FileHash .\Vesper-v0.9.2-win64.zip -Algorithm SHA256
   ```
   *(Already on `v0.9.0` or `v0.9.1`? Open **Updates -> Check for Updates -> Download & Apply Update** inside `VesperLauncher.exe`.)*
2. Extract the ZIP anywhere **outside** a git repository (for example, `D:\Vesper\`).
3. Run **`VesperLauncher.exe`**. It manages its own portable `vesper\` directory (`cache\`, `data\`, `telemetry\`, `launcher.json`) alongside `vesper.exe` and DirectX 12 Agility SDK `1.614.1`.
4. Point **Paths** at your own lawful title directory, clear any red items in **Step 1: System Prechecks**, finish **Step 2: Build Cache**, and launch **Play** or **Benchmark**.

> **In-Game Hotkeys:** `~` Control Center · `F3` Cycle Telemetry HUD (or Peek during loading) · `F2` Mouse Look

---

## Benchmarking & Submitting Telemetry

> [!TIP]
> **Finish cache preparation before recording benchmarks.** Cold shader translation and driver PSO compilation cause heavy CPU spikes that skew p95 frame times and 1% lows. Re-run **Build Cache** after every AMD driver update or fresh install.

1. **Prepare cache:** Complete **Step 2: Build Cache** in `VesperLauncher.exe`. Stopping midway preserves completed pipelines and resumes on the next run.
2. **Verify prechecks:** Confirm **SAM / Resizable BAR**, **WDDM 3.1+**, **Windows Developer Mode** (required on Win11 23H2), and **Agility SDK `1.614.1`** are green.
3. **Run native Series X tests:**
   - **Benchmark (`Benchmark` tab):** Runs the automated in-engine suite on your selected native HW RT preset and writes a composite scorecard.
   - **Open-World Drive (`Home` tab):** Use **1440p Native · HW RT** with telemetry enabled and drive for 5-10 minutes.
4. **Share results:** Telemetry is local-only and never auto-uploads. Open a [Telemetry & Benchmark Report](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml), paste `summary.txt`, and attach your `vesper_report_*.zip`.

---

## Benchmarks: `v0.9.1` vs `v0.9.2`

All measurements below were captured on **Windows 11 Pro**, **AMD Ryzen 7 5800X3D (8C/16T)**, **32 GB DDR4**, and **AMD Radeon RX 9070 XT (16 GB VRAM, SAM/ReBAR ON)** using **DirectX 12 Agility SDK `1.614.1`** at **Native Series X `2560x1440` (`VESPER_RENDER_SCALE=1.0`, HW RT)** with zero upscaling, zero frame generation, and **20/20 Visual QA PASS** on both builds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/perf-progression-dark.svg?v=6">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/perf-progression-light.svg?v=6">
  <img src="docs/media/perf-progression-dark.svg?v=6" alt="Vesper v0.9.1 vs v0.9.2 Native 1440p HW RT Benchmark Comparison">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/cpu-ram-dark.svg?v=6">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/cpu-ram-light.svg?v=6">
  <img src="docs/media/cpu-ram-dark.svg?v=6" alt="Vesper v0.9.1 vs v0.9.2 Hitch, Streaming, and Memory Improvements">
</picture>

### Head-to-Head Summary (`1440p Native · HW RT` City Stress Suite)

| Metric | `v0.9.1` Baseline | **`v0.9.2`** | Change |
|---|---:|---:|---:|
| **Composite Avg FPS** | `16.67 FPS` | **`21.41 FPS`** | **`+28.4%`** |
| **Median (p50) FPS / Frame Time** | `18.38 FPS` (`54.4 ms`) | **`22.75 FPS` (`44.0 ms`)** | **`+23.8%`** |
| **1% Low (p99 Frame Time)** | `7.40 FPS` (`135.2 ms`) | **`9.21 FPS` (`108.5 ms`)** | **`+24.5%`** |
| **0.1% Low (p99.9 Frame Time)** | `4.10 FPS` (`243.9 ms`) | **`6.92 FPS` (`144.5 ms`)** | **`+68.8%`** |
| **Max Frame Time** | `314.3 ms` | **`189.3 ms`** | **`-39.8%`** |
| **Hitches >= 100 ms** | `175` | **`52`** | **`-70.3%`** |
| **Peak Private Commit RAM** | `40.8 GB` | **`35.6 GB`** | **`-5.25 GB (-12.9%)`** |
| **Peak Shared GPU Memory (GTT)** | `11.9 GB` | **`9.3 GB`** | **`-2.62 GB (-22.0%)`** |
| **Mean Texture Latency (`texlate`)** | `2,091 ms` (half `<500 ms`) | **`790 ms` (half `<66 ms`)** | **`-62.2%`** |
| **Memory `no_pages` Events** | `1` | **`0`** | **Eliminated** |
| **Visual QA** | `PASS (20/20)` | **`PASS (20/20)`** | **Lossless** |

### Per-Scene Breakdown (`v0.9.1` vs `v0.9.2`, `1440p Native · HW RT`)

| Scene | `v0.9.1` Avg (1% Low / >=100 ms) | **`v0.9.2` Avg (1% Low / >=100 ms)** | Avg FPS Delta |
|---|---:|---:|---:|
| 1 · Coastal Highway Settle | `21.83 FPS` (`9.97` / `3`) | **`23.89 FPS`** (`8.67` / `6`) | `+9.4%` |
| 2 · Financial District (Sunset RT) | `16.77 FPS` (`7.03` / `49`) | **`20.17 FPS`** (`8.35` / `32`) | `+20.3%` |
| 3 · Dense Downtown Drive (Midday) | `15.22 FPS` (`6.99` / `77`) | **`23.60 FPS`** (`12.89` / **`0`**) | **`+55.1%`** |
| 4 · Neon Boulevard (Twilight) | `16.53 FPS` (`8.12` / `46`) | **`19.76 FPS`** (`9.21` / `14`) | `+19.5%` |
| **Composite (All 4 Scenes)** | **`16.67 FPS` (`7.40` / `175`)** | **`21.41 FPS` (`9.21` / `52`)** | **`+28.4%`** |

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

### 4. Launcher Presets (`VesperLauncher.exe`)

| Preset | Target & Resolution | Ray Tracing | Notes |
|---|---|---|---|
| **4K Native · HW RT** | Series X · `3840x2160`, `1.0x` | **HW RT** (`VESPER_HW_BVH=1`, `VESPER_BVH_BUILDER=1`) | Native 4K Series X |
| **1440p Native · HW RT** | Series X · `2560x1440`, `1.0x` | **HW RT** (`VESPER_HW_BVH=1`, `VESPER_BVH_BUILDER=1`) | **Primary target** for benchmarking and tuning |
| **1080p Native · HW RT** | Series X · `1920x1080`, `1.0x` | **HW RT** (`VESPER_HW_BVH=1`, `VESPER_BVH_BUILDER=1`) | Lower pixel-load Series X comparison |

*Ray tracing and telemetry logging can be toggled directly in the launcher (`Graphics` and `Telemetry` tabs). FSR and Series S profiles have been removed while native Series X performance is the focus.*

<details>
<summary>Verified <code>VESPER_*</code> runtime switches emitted by the launcher</summary>

All switches below are checked against Rust sources by `cargo test -p xtask`:

- **Display, HUD & Loading:** `VESPER_PRESET=rx9070xt`, `VESPER_RENDER_SCALE=1.0`, `VESPER_OUTPUT=2560x1440` (`3840x2160` / `1920x1080`), `VESPER_BORDERLESS=1`, `VESPER_PANEL=1`, `VESPER_KBM_PC=1`, `VESPER_METER_OCCLUDED=1`, `VESPER_SKIP_INTRO=1`, `VESPER_LOADING_SCREEN=1` (set `0` for stock loading screen), `VESPER_STREAM_DIAG`
- **Ray Tracing & Ambient:** `VESPER_HW_BVH`, `VESPER_BVH_BUILDER`, `VESPER_BVH_NO_HIT`, `VESPER_BVH_INPUT_SKIP=0`, `VESPER_BVH_MAX_MB=1792`, `VESPER_AMBIENT`, `VESPER_AMBIENT_AIR`, `VESPER_AMBIENT_REFLECT`, `VESPER_AMBIENT_FLOOR`, `VESPER_HDR_SCRUB=1`
- **Command Lists, Barriers & Indirects:** `VESPER_MESH_LAUNCH=1`, `VESPER_ENHANCED_CLAMP=1`, `VESPER_COALESCE_BARRIERS=1`, `VESPER_DISPATCH_RUNS=1`, `VESPER_INDIRECT_MERGE=0`, `VESPER_INDIRECT_BATCH=2`, `VESPER_INDIRECT_WINDOW=1`, `VESPER_PARALLEL_LISTS=1`, `VESPER_THIN_BAKE=1`, `VESPER_TABLE_BATCH=1`, `VESPER_LIST_THREADS=8`, `VESPER_LANE_CORE=0`, `VESPER_MERGE_LISTS=192`, `VESPER_LIST_POOL_MAX=384`, `VESPER_SUBMIT_FRAMES=1`, `VESPER_COPY_QUEUE=0`, `VESPER_JOIN_PARTS=16`, `VESPER_DSTORAGE_IO=direct`, `VESPER_DSTORAGE_THREADS`
- **Memory, ReBAR & Renderer Porting:** `VESPER_REBAR_STAGING=1`, `VESPER_REBAR_WINDOW_MB=0`, `VESPER_REBAR_UPLOAD=0`, `VESPER_INPLACE=0`, `VESPER_PORT_EXPAND=1`, `VESPER_INPLACE_HOT=1`, `VESPER_INPLACE_HOT_MB=512`, `VESPER_PORT_CONSTANTS=1`, `VESPER_PORT_DESCRIPTORS=1`, `VESPER_PORT_CBV=1`, `VESPER_PORT_JOURNAL=1`, `VESPER_PORT_RT=1`, `VESPER_PORT_GUARD=1`, `VESPER_GPU_ONLY_COPYBACK=2`, `VESPER_MAP_THREADS=1`, `VESPER_GPU_DETILE=1`, `VESPER_PARTIAL_DETILE=1`, `VESPER_TEXBACK_FREE=1`, `VESPER_SECTION_MB`, `VESPER_SEND_OWN`, `VESPER_SEND_OWN_SLAB_MB`
- **Residency & Anti-Stutter Pacing:** `VESPER_RESIDENCY=1`, `VESPER_PRESSURE_PHYSICAL=1`, `VESPER_PRESSURE_FREE_MB=1536`, `VESPER_SECTION_TRIM`, `VESPER_BUFFER_IDLE_MS`, `VESPER_WAIT_RESIDENT=textures`, `VESPER_TEXTURE_NO_WAIT=1`, `VESPER_TEXTURE_STAGE_MS=6`, `VESPER_TEXTURE_STAGE_MB=64`, `VESPER_TEXTURE_CATCHUP=1`, `VESPER_TEXTURE_ROOM_PERCENT=88`, `VESPER_TEXTURE_KEEP_PERCENT=85`, `VESPER_SPECULATIVE_EARLY`, `VESPER_MEMORY_CARD_MB=1792`, `VESPER_CARD_WINDOWS_MB=1536`, `VESPER_WINDOW_BUDGET_MB=1024`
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
