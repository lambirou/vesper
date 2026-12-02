# Repository Guidelines

## Project Structure & Module Organization

Vesper is a Rust workspace (edition 2024, toolchain pinned in `rust-toolchain.toml`). Runtime crates live in `crates/`: `vesper-gpu` translates D3D12 calls, `vesper-loader` maps the title image, `vesper-hle` implements the console API surface, and so on. The command-line front end is `apps/vesper`. `xtask/` holds repository maintenance (asset policy and test runner). Test fixtures are standalone crates in `tests/fixtures/`. Architecture notes live in `docs/`. Game data never enters the repository; `vesper.toml` points to paths outside it.

## Build, Test, and Development Commands

- `cargo build --release --locked --bin vesper`: optimized runtime binary.
- `cargo build --profile diag -p vesper --features diagnostics`: release-level build with diagnostics.
- `cargo xtask policy`: checks the asset policy (file types, sizes, binary content).
- `cargo xtask test-fast [--gpu]`: fast regression suite; `--gpu` adds live D3D12 tests that need supported hardware.
- `cargo xtask install-hooks`: makes the pre-commit hook run `policy --staged`.

## Coding Style & Naming Conventions

Format code with `cargo fmt`. `rustfmt.toml` sets a 100-column width and field init shorthand. Keep Clippy clean under `-D warnings`; lint levels live in the root `Cargo.toml`. Justify each `unsafe` block with a `// SAFETY:` comment. Use snake_case for functions and modules and CamelCase for types. Keep identifiers and comments technical, using terms such as Scarlett, Xbox Series, and DirectX 12.

## Testing Guidelines

Run these three checks before opening a pull request:

```powershell
cargo test -p xtask --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked -- --test-threads=1
```

Tests that need real game files read their paths from environment variables and skip when those are unset. Assert on properties, not snapshots, and name tests after the behavior they check, for example `physical_pages_survive_remap`. GPU, barrier, memory, and scheduling changes also need Before/After benchmark numbers from identical hardware.

## Commit & Pull Request Guidelines

Commits follow Conventional Commit prefixes with an optional scope, such as `feat(gpu):`, `fix(hle,gpu):`, `perf(gpu):`, `test(xmem):`, `docs:`, and `chore:`. Write the subject in the imperative mood.

Each pull request needs:

- A claimed task ID (`VSP-XX`) in the title or body, plus a linked Task Claim issue (`#NNN`). The `pr-intake` check fails without both.
- A completed template: summary, AI-assistance disclosure, and the verification checklist.
- A Before/After benchmark table for performance, GPU, or memory changes.
- A diff limited to the files claimed for that task.
- Green CI and three distinct non-author `APPROVED` reviews (`peer-review-gate`) before maintainer review.

## Clean-Room & Safety Rules

Never commit executables, DLLs, memory dumps, decrypted assets, keys, or screenshots from game data. Do not name third-party studios, commercial franchises, or proprietary executables in code, comments, commits, or PR text; `pr-intake` scans for them. Do not disable `VESPER_WAIT_RESIDENT=textures` or `VESPER_INDIRECT_CLAMP`, and do not cull valid geometry to raise FPS.

