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

Requires a stable Rust toolchain (edition 2021, `rust-version = 1.70`).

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

# Windows only: real Win32 window + WGL context + WASAPI output.
# The smoke app uploads a UV mesh, a texture and a material, then draws an
# indexed triangle; `no-audio` keeps the same window/render path without audio.
cargo run -- native-smoke 120
cargo run -- native-smoke-no-audio 120
```

## Architecture map

| Module | Responsibility |
| --- | --- |
| `lib.rs` | Graph storage, validation, versioned JSON persistence |
| `json.rs` | Strict RFC 8259 reader/writer with depth, length, and duplicate-key limits |
| `runtime.rs`, `nodes.rs`, `factory.rs`, `types.rs` | Typed values, kernels, conversion registry, executor |
| `math.rs`, `dsp.rs` | Column-major 3D math; biquad filters with allocation-free blocks |
| `audio.rs`, `audio_nodes.rs`, `audio_asset.rs` | PCM buffers, device contracts, processors, WAV import/export |
| `assets.rs`, `resource.rs` | Texture/mesh formats, caches, generational handles |
| `render.rs` | Camera math, materials, render scene, owned command buffer, resource upload/release `Renderer` contract |
| `game.rs`, `ui.rs`, `input.rs`, `examples.rs` | Scene/objects, game loop, input state, Doodle Jump sample |
| `headless.rs` | Software renderer, virtual host, offline audio, `HeadlessPlatform` |
| `platform.rs` | Platform-neutral contracts and backend selection |
| `platform_win32.rs`, `platform_wasapi.rs` | Hand-written Win32/WGL and WASAPI FFI adapters |
| `native.rs` | `NativeHost`, `ClearApp`, `SceneApp`: portable game loop, resource uploads, and command-buffer drawing |
| `main.rs` | `threetone` CLI |

See `RUST_MIGRATION.md` for the migration plan and release gates.

## License

MIT. See `LICENSE`.
