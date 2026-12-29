# Rust migration and release hardening

3Tone is an independent, cross-platform engine (PC, consoles, mobile). The Rust crate is the future of the engine: all engine systems are hand-written with no third-party dependencies; only system render/audio/window APIs are integrated at the platform boundary, through hand-written adapters. The legacy C++ tree remains in the repository but is not the migration target and is not linked into the Rust build.

A complete rewrite is a sequence of independently testable migrations, not a safe one-shot replacement. This slice moves the graph's foundational data model, persistence, and invariants to Rust. Persistence uses the engine's own strict RFC 8259 JSON reader/writer (`json.rs`), so the core builds with only the Rust standard library.

## Current Rust slice

The Rust CLI supports `threetone --version`, `threetone validate-graph <file.json>`, and `threetone run-graph <file.json>` for portable core graphs.

- Safe, deterministic graph storage with stable IDs.
- Port bounds/type checking and one connection per input.
- Cycle rejection that leaves the graph unchanged on failure.
- Topological ordering, downstream invalidation traversal, node removal.
- Unit tests for core graph invariants.
- A deterministic graph executor with typed runtime values, per-node or reusable kind-level kernels, checked input/output contracts, targeted root/subgraph evaluation, and a bounded-worker parallel DAG mode for independent topological layers.
- An explicit extensible type-conversion registry with checked integer/number conversions, validated custom conversions, and atomic insertion of serializable converter nodes into graphs.
- Persistable node parameters, a validated node-definition factory, and reusable built-in kernels for scalar constants/arithmetic, gain, 3D vector operations, and quaternion interpolation.
- A dependency-free column-major 3D math layer with vector normalization, quaternions, slerp, and matrix transforms.
- A Rust biquad DSP implementation covering all seven existing filter modes, parameter validation, reset, and allocation-free block processing.
- Versioned JSON graph persistence with transactional loading, ID validation, and rejection of unsupported schema versions, backed by a hand-written strict JSON parser/writer (no `serde`/`serde_json`; depth, length, duplicate-key, and malformed-number validation).
- Platform-neutral scene/object state and input event snapshots, ready for native window/input adapters without embedding GLFW types in engine logic.
- Checked camera projection/view math, render scenes, an owned command buffer with lifecycle validation, renderer backend contracts, and generational resource handles that reject stale GPU/audio references.
- Validated interleaved PCM buffers and audio device/backend contracts; audio callbacks explicitly carry real-time safety requirements.
- Audio node processors for sine/noise generation, gain, multichannel mixing, constant-power panning, and per-channel biquad filtering; processing uses caller-owned buffers without callback-time allocation.
- WAV asset import (PCM16 and IEEE float32) and float32 WAV export with chunk-boundary, alignment, size, and loop-metadata validation.
- CPU-side texture/mesh assets with bounded, versioned little-endian formats, mesh validation, typed concurrent caches, and filesystem persistence.
- A host-driven game loop with clamped frame deltas and guaranteed shutdown on returned errors, plus UI button/slider interaction and linear layout primitives.
- A deterministic, headless Doodle Jump gameplay simulation with seeded platform generation, collision/jump handling, scrolling, score, and frame-time validation.
- Headless platform adapters: a recording software renderer, a scripted virtual game host with bounded frames and input playback, an offline audio device with sample-exact capture, and validated key bindings for GLFW-compatible key codes.
- A cross-platform `platform` layer with `Window`, `GraphicsContext`, and `AudioOutput` contracts. The first hand-written backend is Win32 (`user32` window/message loop + `opengl32`/WGL clear-and-swap context); other targets use a buildable stub until their adapters are added. FFI is isolated in `platform_win32.rs`; the core remains safe, dependency-free Rust.
- A hand-written WASAPI shared-mode render client (`platform_wasapi.rs`): COM `IMMDeviceEnumerator`/`IMMDevice`/`IAudioClient`/`IAudioRenderClient` declared locally, SDK-verified GUID values and vtable slots, float32 endpoint with format conversion, one preallocated buffer reused on the render thread, no allocation/locking/panic in the callback, processor returned to the owner on stop, device errors surfaced via `last_error`.
- A native host (`native.rs`) that plugs platform window/graphics/audio into the portable `GameLoop`: swap-on-end-frame, bounded frame count, monotonic clock, and a `ClearApp` demo. `SceneApp` exercises the resource path end to end: uploads a mesh and material by generational handle, records `SetCamera`/`Clear`/`DrawIndexed` commands in an owned buffer, and releases all renderer resources after the loop (including on loop errors). The WGL backend now performs real indexed triangle drawing with camera/model matrices, material colour, RGBA8 texture sampling (`glTexImage2D` + UV coordinates), depth testing, and `glGetError` validation instead of clear-only smoke. Mesh assets are versioned at v2 with per-vertex UVs; older v1 meshes are rejected explicitly. `threetone native-smoke <frames>` exercises the full Win32/WGL/WASAPI stack; `native-smoke-no-audio <frames>` runs the same window/render path without opening an audio device.
- A dependency-free `HeadlessPlatform` implementing the same `Platform` contracts (scripted window, recording renderer, `NullAudioOutput`). `threetone headless-smoke <frames>` runs the identical host path on CI without a window or audio device (`headless-smoke-no-audio` also supported).

## Migration order

1. **Core graph and execution** — port the graph contract, typed values, node registry, executor, cache invalidation, and versioned serialization. Define golden compatibility fixtures before replacing persisted formats.
2. **Assets and platform layer** — ownership-safe asset handles, filesystem abstraction, lifecycle and error reporting.
3. **Audio** — preserve real-time constraints; no allocation, locks, or panics on the audio callback. Compare DSP output against reference fixtures.
4. **Rendering** — separate renderer API from backend; port resource lifetimes before GPU implementation. Require headless tests and backend smoke tests.
5. **Game and UI** — entity/scene lifecycle, input routing, and examples.
6. **Cutover and release** — retire the C++ tree only after feature parity, documented migration of user data, clean builds on supported platforms/consoles/mobile, CI, tests, and a reproducible release artifact. Platform adapters (system window/render/audio APIs) are added per target while the core stays dependency-free.

## Release gates (not yet met)

- Rust toolchain installed and CI runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test`. These pass locally on Windows (66 lib + 3 CLI tests), including `headless-smoke` through the real CLI binary. `cargo run -- native-smoke 3` now presents the resource-backed scene through Win32/WGL with WASAPI audio started and stopped successfully on this Windows host; visual output of the window is still unverified.
- Supported OS/compiler/backend matrix documented and built from clean checkouts.
- No known data loss in graph serialization; schema versioning and compatibility tests.
- Audio callback and render loop profiled; shutdown/device-loss paths tested.
- User-facing build/run instructions, license/dependency inventory, changelog, and release packaging.

The local environment now has a stable Rust toolchain (1.95). `cargo test --all-targets` (66 lib + 3 CLI tests), `cargo clippy --all-targets -- -D warnings`, and `cargo fmt --check` all pass from `3tone/`. The crate keeps `rust-version = 1.70`, so MSRV compatibility must be rechecked when adding new standard-library APIs. WASAPI real-device start/stop and WGL textured resource drawing are verified via `native-smoke` on Windows. The remaining gates (visible window verification, second platform backend, platform matrix, clean-checkout builds, profiling, packaging, docs/license inventory) are still open.
