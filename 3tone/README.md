# 3Tone — Rust engine core

3Tone is an independent, cross-platform game engine (PC, consoles, mobile). The Rust
crate in this directory is the future of the engine: every engine system is
hand-written, the core has **no third-party crate dependencies**, and system
window/render/audio APIs are reached only through hand-written adapters at the platform
boundary. The older C++ tree in the repository is kept for reference but is not part of
the Rust build and is not the migration target.

## Principles

- **Zero dependencies in the core.** No `serde`, no windowing/audio/GPU crates. JSON,
  DSP, math, assets, and the graph are implemented locally.
- **Cross-platform by construction.** Engine logic is platform-neutral; concrete
  backends are `#[cfg]`-gated and implement small contracts (`Window`,
  `GraphicsContext`, `AudioOutput`, `Platform`).
- **Real-time safety.** Audio processing uses caller-owned buffers with no allocation,
  locking, or panicking on the callback.
- **Safe core, isolated FFI.** `unsafe` is confined to thin platform adapter modules;
  the engine core is safe Rust.

## Build and run

Requires a stable Rust toolchain (edition 2021, `rust-version = 1.70`). Native backends
link only against system libraries that are already present on the target OS. On Linux
install the development symlinks first:

```sh
sudo apt-get install -y libx11-dev libgl1-mesa-dev libasound2-dev
```

```sh
cd 3tone
cargo test --all-targets
cargo clippy --all-targets -- -D warnings
cargo fmt --check

cargo run -- --version
cargo run -- validate-graph path/to/graph.json
cargo run -- run-graph path/to/graph.json

# Full native host path without an OS window or audio device (safe on CI):
cargo run -- headless-smoke 8
cargo run -- headless-smoke-no-audio 8
# Bounded run with allocation-free per-phase frame and audio callback timings.
cargo run -- headless-profile 8
cargo run -- native-profile 8

# Windows: real Win32 window + WGL context + WASAPI output.
# Linux (X11): X11 window + GLX context + ALSA output.
# The smoke app uploads a UV mesh, a texture and a material, then draws an
# indexed triangle; `no-audio` keeps the same window/render path without audio.
cargo run -- native-smoke 120
cargo run -- native-smoke-no-audio 120

# Render the textured scene once and verify both default back-buffer and offscreen
# framebuffer pixels via glReadPixels.
cargo run -- native-render-check
```

## Supported targets

| Target | Window / input | Graphics | Audio | Status |
| --- | --- | --- | --- | --- |
| Windows x64 | Win32 (`user32`) | WGL + shared OpenGL renderer (`opengl32`) | WASAPI shared mode (`ole32`) | Native smoke, render/offscreen pixel checks, gates and MSRV verified |
| Linux x64 | X11 (`libX11`) | GLX + shared OpenGL renderer (`libGL`) | ALSA PCM (`libasound`) | Native smoke, render/offscreen pixel checks (Xvfb + Mesa software GL), gates and MSRV verified |
| macOS, consoles, mobile | — | — | — | Buildable stub; core crate and headless platform build and run |

Rust 1.70 is the minimum supported version; CI checks it separately from the stable
toolchain jobs.

On a headless Linux host the native smoke can run under Xvfb with Mesa software GL:

```sh
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s '-screen 0 800x600x24 +extension GLX' \
  cargo run -- native-smoke-no-audio 3
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s '-screen 0 800x600x24 +extension GLX' \
  cargo run -- native-render-check
```

## Architecture map

| Module | Responsibility |
| --- | --- |
| `lib.rs` | Graph storage, validation, versioned JSON persistence |
| `json.rs` | Strict RFC 8259 reader/writer with depth, length, and duplicate-key limits |
| `runtime.rs`, `nodes.rs`, `factory.rs`, `types.rs` | Typed values (including shared texture/mesh assets), kernels, conversion registry, executor |
| `math.rs`, `ga.rs`, `ga_acoustics.rs`, `ga_lighting.rs`, `dsp.rs` | Legacy/boundary vector/quaternion/matrix math; central Geometric Algebra core (PGA3D, motors, multivectors); GA geometric acoustics/lighting PoCs (sound × space mesh, light × geometry/material); biquad filters with allocation-free blocks |
| `audio.rs`, `audio_nodes.rs`, `audio_graph.rs`, `audio_bridge.rs`, `audio_asset.rs`, `spatial.rs` | PCM buffers, device contracts, processors (sine/noise/gain/pan/biquad/clip source/mixer), linear audio graph/offline render, versioned audio presets, core-graph→audio-graph bridge, 3D spatialization, WAV import/export |
| `assets.rs`, `image.rs`, `font.rs`, `ui_text.rs`, `ui_core.rs`, `ui_immediate.rs`, `ui_ga.rs`, `ui_dock.rs`, `ui_render.rs`, `pack.rs`, `baking.rs`, `resource.rs` | Texture/mesh formats, caches, dependency-free PNG/BMP/TGA image import, TrueType font parsing/glyph rasterization/text textures, deterministic `3PAK` asset packs, graph baking/subgraph replacement, generational handles |
| `nodes.rs`, `factory.rs`, `types.rs` | Built-in graph kernels (constants, math, conversions, Gain, CheckerTexture, NoiseTexture, TextTexture, AssetNode with native/image/obj types) and conversion registry |
| `shader.rs` | GLSL 110/120 shader source validation, reflection, library, standard material shader generation |
| `render.rs` | Camera math, materials, render scene, owned command buffer, resource upload/release `Renderer` contract |
| `game.rs`, `ui.rs`, `input.rs`, `examples.rs` | Scene/objects, game loop, input state, Doodle Jump sample |
| `headless.rs` | Software renderer, virtual host, offline audio, `HeadlessPlatform` |
| `platform.rs` | Platform-neutral contracts and backend selection |
| `platform_gl.rs` | Shared OpenGL renderer used by WGL and GLX contexts: GLSL 120 standard material shader path with fixed-function fallback |
| `platform_win32.rs`, `platform_wasapi.rs` | Hand-written Win32/WGL and WASAPI FFI adapters |
| `platform_x11.rs`, `platform_alsa.rs` | Hand-written X11/GLX and ALSA FFI adapters |
| `native.rs` | `NativeHost`, `ClearApp`, `SceneApp`: portable game loop, resource uploads, and command-buffer drawing |
| `profile.rs` | Fixed-capacity, allocation-free frame profiler plus lock-free audio callback stats |
| `main.rs` | `threetone` CLI (graphs, smoke/profile, render check, `import-texture`, `import-mesh`, `pack`, `inspect-pack`) |

See `RUST_MIGRATION.md` for the migration plan and release gates, `CHANGELOG.md` for the
current Rust release notes, and `THIRD_PARTY.md` for the dependency and license
inventory.

## License

MIT. See `LICENSE`.
