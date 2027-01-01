# 3Tone — Rust engine core, editor and tools

3Tone is an independent, cross-platform game engine and authoring toolkit
(PC, consoles, mobile direction). The Rust crate in this directory is the
target codebase: every engine system is hand-written, the core has **no
third-party crate dependencies**, and system window/render/audio/network
APIs are reached only through hand-written adapters at the platform
boundary (`platform_*.rs`). The older C++ tree is kept for reference and is
not part of the Rust build.

## Principles

- **Zero dependencies in the core.** No `serde`, no windowing/audio/GPU
  crates, no external math or compression libraries. OGON, JSON exchange,
  DSP, math, assets, networking and the graph runtime are implemented
  locally.
- **OGON-first data model.** **OGON — Open Graph Object Notation** is the
  native format for graphs, scenes, native assets, editor projects,
  scenario documents and GA IR. JSON remains only as an explicit external
  interchange/import format where converters expose it (a cleanup task
  removes legacy JSON fallbacks from internal paths).
- **GA as the engine's mathematical language.** Geometric Algebra
  (`Cl(p,q,r)` — PGA3D/CGA3D, motors, versors, operators, fields) is the
  central geometry/transform layer; legacy vector/quaternion/matrix types
  stay at the GPU/UI boundary.
- **Safe core, isolated FFI.** `unsafe` is confined to thin
  `platform_*.rs` adapters; public APIs return typed errors.
- **Production discipline.** Bounded inputs, checked arithmetic,
  deterministic ordering, real-time-safe audio callbacks, transactional
  mutations and tests for success, rejection and boundaries.
- **Russian-first UI, English optional.** The editor and CLI are localized;
  RU is the default locale, EN is switchable.

## Build and run

Requires a stable Rust toolchain (edition 2021, `rust-version = 1.70`).
Native backends link only against system libraries present on the target
OS. On Linux install the development symlinks first:

```sh
sudo apt-get install -y libx11-dev libgl1-mesa-dev libasound2-dev
```

```sh
cd 3tone
cargo check
cargo test --lib
cargo test --bins
cargo test --examples

# Editor (Win32/WGL or X11/GLX, RU default / EN toggle)
cargo run --example editor
# Open an existing project directory/manifest
cargo run --example editor -- --project path/to/project.ogon

# CLI examples
cargo run -- --version
cargo run -- --help
cargo run -- validate-graph path/to/graph.ogon
cargo run -- run-graph path/to/graph.ogon
cargo run -- inspect-ogon path/to/file.ogon
cargo run -- inspect-scene path/to/scene.native.ogon
cargo run -- validate-scene path/to/scene.native.ogon
cargo run -- inspect-ga path/to/module.ogon
cargo run -- run-ga path/to/module.ogon --entry main 1.0 2.0
cargo run -- import-fbx model.fbx out.native.3pak
cargo run -- import-mesh model.obj out.3msh
cargo run -- import-texture image.png out.3tex
cargo run -- pack out.3pak name=path ...
cargo run -- bake config.json out.3pak

# Headless / native smoke and render checks
cargo run -- headless-smoke-no-audio 8
cargo run -- native-smoke-no-audio 8
cargo run -- native-render-check
```

## Editor (`examples/editor`)

A native Win32/WGL (or X11/GLX) workbench built on the engine's own UI,
render and scene layers:

- **Workspaces**: Мир (World), Узлы (Nodes), Локация (Location), Риггинг
  (Rigging), Ассеты (Assets), Диагностика (Diagnostics). Dock panels can be
  moved, resized, floated and closed; layouts persist in the project.
- **World / Location**: scene outliner with layer filter/search/visibility,
  real 3D viewport, click picking, hover/selection brackets, Move/Rotate/
  Scale gizmos (Local/Global, snapping, `Q/W/E/R`, `L`), Inspector
  transforms/config, environment kit presets/seed/parameters, camera
  orbit/pan/zoom, `F` focus and `Home` reset, undo/redo.
- **Nodes**: typed node graph editor (constants, Gain, procedural
  Checker/Noise textures, SceneOutput) with port validation, drag/marquee/
  link creation, parameter inspector and execution through the engine
  `Graph`/`Executor`.
- **Rigging**: skeleton hierarchy, joints/limits, weights
  (assign/paint/normalize/auto), skinning preview (synthetic/native),
  undo/batch groups.
- **Project Manager**: project directory with `project.ogon`,
  `scenes/location.native.ogon`, `assets/`, `scripts/`, `saves/`; New /
  Open / Save As with an in-editor directory browser, bounded recent
  projects, `--project <dir-or-project.ogon>`.
- **Assets/Diagnostics**: built-in procedural assets + folder scan,
  console, frame profiler, diagnostics summary, global search and command
  palette.
- **LAN co-op session (in progress, T-288/T-289)**: host-authoritative
  `collab` engine with revisioned operations, chunked snapshots (4 MiB),
  object leases and live preview, host-local edit/replace, presence and
  host autosave to `scenes/location.native.ogon`. The editor integration
  is under active development; the concept is documented in
  `docs/LOCATION_COOP_DESIGN.md`.
- **Limitations (tracked in `docs/LIMITS_AUDIT.md`)**: not a full DCC yet —
  animation timeline/dope sheet, audio workspace, material/shader graph,
  Story/Developer IDE layers and advanced modeling are planned layers.

## GA-native backend (`ga_backend/`)

The proprietary GA-native multi-backend is developed **in parallel with
the external OpenGL renderer** (OpenGL is not replaced by it):

- Own SSA IR for Clifford algebras `Cl(p,q,r)` (≤6D / 64 blades):
  `GeomMul`, `Sandwich`, `Exp`, scalar ops, validation and typed errors.
- Lowering GA → scalar SSA (including blade-0 projection for mixed scalar/
  return contexts, deterministic `Exp` guard) and `ga_clifford` oracles.
- Backend contract `Backend::emit`:
  - **CPU fallback/reference**: deterministic `3TBC` bytecode + safe
    scalar interpreter, plus deterministic batch/parallel execution
    (`execute_module_batch[_parallel]`, `uses_simd=false` — no unsafe
    intrinsics).
  - **NVPTX**: deterministic PTX 8.0 (`sm_80`) emitter; the real CUDA
    Driver API path (`platform_cuda.rs`, `nvcuda.dll`, `cuModuleLoadData`,
    kernel launch, buffers) and GPU↔CPU parity are in progress (T-304),
    tested on the reference RTX 3060. GPU execution is never faked: when
    no driver/device is available the API returns typed
    `DriverUnavailable`.
  - **AMDGPU/HSA** (native vendor path, `/dev/kfd`/HIP) is planned after
    CUDA; SPIR-V/Vulkan are deliberately not used — native vendor
    notations/code are the GA-native equivalent.
- OGON serialization of IR (`ogon_bridge.rs`), RU/EN alias layer
  (`ga_backend_aliases.rs`), CLI `inspect-ga` / `run-ga`.
- Status and roadmap: `docs/GA_BACKEND_STATUS.md`.

## Architecture map

| Area | Modules |
| --- | --- |
| Core graph/runtime | `lib.rs`, `runtime.rs`, `nodes.rs`, `factory.rs`, `types.rs`, `baking.rs`, `json.rs`, `ogon.rs`, `ogon_graph.rs` |
| GA math & operators | `ga.rs`, `ga_clifford.rs`, `cga.rs`, `cga_deform.rs`, `ga_field.rs`, `ga_operators.rs`, `ga_ik.rs`, `ga_scene.rs`, `ga_lighting.rs`, `ga_acoustics.rs`, `ga_precomputed.rs` |
| GA-native backend | `ga_backend/` (`ir`, `lower`, `runtime`, `registry`, `ogon_bridge`, `backend/{cpu_simd,nvptx}`), `platform_cuda.rs` (in progress) |
| Scenes/assets | `native_scene.rs`, `native_asset.rs`, `environment_kit.rs`, `mesh_edit.rs`, `mesh_import.rs`, `fbx.rs`, `fbx_rig.rs`, `image.rs`, `font.rs`, `pack.rs`, `compress.rs`, `assets.rs`, `resource.rs` |
| Animation/rig | `skeleton.rs`, `skinning.rs`, `animation.rs`, `animation_controller.rs`, `ga_animation.rs`, `morph.rs`, `lod.rs`, `ik_chain.rs` |
| Audio | `audio.rs`, `audio_nodes.rs`, `audio_graph.rs`, `audio_asset.rs`, `audio_bridge.rs`, `dsp.rs`, `spatial.rs` |
| Render/platform | `render.rs`, `shader.rs`, `shader_dsl.rs`, `platform_gl.rs`, `platform_win32.rs`, `platform_wasapi.rs`, `platform_x11.rs`, `platform_alsa.rs`, `platform_net.rs`, `platform.rs`, `headless.rs`, `native.rs` |
| UI/editor/play | `ui_core.rs`, `ui_immediate.rs`, `ui_text.rs`, `ui_dock.rs`, `ui_dock_ui.rs`, `ui_render.rs`, `ui_hud.rs`, `ui_hud_anim.rs`, `ui_node_editor.rs`, `ui_dialogue.rs`, `dialogue.rs`, `scenario.rs`, `particles.rs`, `game.rs`, `input.rs`, `profile.rs`, `examples/editor/` |
| Networking/co-op | `net.rs`, `net_sim.rs`, `collab.rs`, `location_ops.rs` |
| CLI | `main.rs` (`threetone`) |

See `RUST_MIGRATION.md` for the migration/release-hardening plan,
`CHANGELOG.md` for release notes, `docs/ARCHITECTURE.md` for the product
architecture, and `docs/RELEASE_READINESS.md` / `docs/PARALLEL_TRACKS.md`
for current release readiness and parallel tracks.

## Verification status

Last full gate run recorded before the current parallel wave (01.01.2027
17:47 GMT+3): `cargo fmt --check`, `cargo clippy --all-targets -- -D
warnings`, `cargo test --lib` (2167 passed, 4 ignored), `cargo test
--bins`, `cargo test --examples` (11/113/43/48), MSRV 1.70 `check
--all-targets`, rustdoc `-D warnings`, `native-render-check`,
`headless-smoke-no-audio 5`, `native-smoke-no-audio 5` — all green at that
commit. The following wave (OGON bridges, editor Project Manager, limits,
co-op/collab engine, GA backend/PTX/first GPU driver tests, Scenario core)
adds many tests and is pending its final full-gate run; see the shift
journal for per-module facts. Do not treat unreviewed in-progress work as
released.

Rust 1.70 is the minimum supported version; CI checks it separately.

## Supported targets

| Target | Window / input | Graphics | Audio | Status |
| --- | --- | --- | --- | --- |
| Windows x64 | Win32 (`user32`) | WGL + shared OpenGL renderer (`opengl32`) | WASAPI shared mode (`ole32`) | Primary; native smoke, render/offscreen checks, CUDA GPU driver path (in progress), MSRV/gates verified |
| Linux x64 | X11 (`libX11`) | GLX + shared OpenGL renderer (`libGL`) | ALSA PCM (`libasound`) | Native smoke/render checks under Xvfb + Mesa software GL; gates/MSRV verified |
| macOS, consoles, mobile | — | — | — | Buildable stub; portable core/headless build and run |

## License

MIT. See `LICENSE` (proprietary license migration is a separate owner
decision, tracked as T-009).
