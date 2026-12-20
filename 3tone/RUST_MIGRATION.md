# Rust migration and release hardening

The existing engine is a C++17 application with rendering, audio, game, UI, and a node graph. A complete rewrite is a sequence of independently testable migrations, not a safe one-shot replacement. This first slice adds a dependency-free Rust crate and moves the graph's foundational data model and invariants to Rust. The C++ application remains intact during the transition.

## Current Rust slice

- Safe, deterministic graph storage with stable IDs.
- Port bounds/type checking and one connection per input.
- Cycle rejection that leaves the graph unchanged on failure.
- Topological ordering, downstream invalidation traversal, node removal.
- Unit tests for core graph invariants.
- A deterministic graph executor with typed runtime values, per-node or reusable kind-level kernels, and checked input/output contracts.
- An explicit extensible type-conversion registry with checked integer/number conversions and custom conversion validation.
- Persistable node parameters and reusable built-in kernels for integer/float constants, checked integer addition, numeric addition, and gain.
- A Rust biquad DSP implementation covering all seven existing filter modes, parameter validation, reset, and allocation-free block processing.
- Versioned JSON graph persistence with transactional loading, ID validation, and rejection of unsupported schema versions.
- Platform-neutral scene/object state and input event snapshots, ready for native window/input adapters without embedding GLFW types in engine logic.
- Checked camera projection/view math, render scenes, an owned command buffer with lifecycle validation, and renderer backend contracts that keep OpenGL/Vulkan integration outside the portable core.
- Validated interleaved PCM buffers and audio device/backend contracts; audio callbacks explicitly carry real-time safety requirements.
- Audio node processors for sine/noise generation, gain, multichannel mixing, constant-power panning, and per-channel biquad filtering; processing uses caller-owned buffers without callback-time allocation.
- WAV asset import (PCM16 and IEEE float32) and float32 WAV export with chunk-boundary, alignment, size, and loop-metadata validation.
- CPU-side texture/mesh assets with bounded, versioned little-endian formats, mesh validation, typed concurrent caches, and filesystem persistence.
- A host-driven game loop with clamped frame deltas and guaranteed shutdown on returned errors, plus UI button/slider interaction and linear layout primitives.

## Migration order

1. **Core graph and execution** — port the graph contract, typed values, node registry, executor, cache invalidation, and versioned serialization. Define golden compatibility fixtures before replacing persisted formats.
2. **Assets and platform layer** — ownership-safe asset handles, filesystem abstraction, lifecycle and error reporting.
3. **Audio** — preserve real-time constraints; no allocation, locks, or panics on the audio callback. Compare DSP output against reference fixtures.
4. **Rendering** — separate renderer API from backend; port resource lifetimes before GPU implementation. Require headless tests and backend smoke tests.
5. **Game and UI** — entity/scene lifecycle, input routing, and examples.
6. **Cutover and release** — remove old C++ only after feature parity, documented migration of user data, clean builds on supported platforms, CI, tests, and a reproducible release artifact.

## Release gates (not yet met)

- Rust toolchain installed and CI runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test`.
- Supported OS/compiler/backend matrix documented and built from clean checkouts.
- No known data loss in graph serialization; schema versioning and compatibility tests.
- Audio callback and render loop profiled; shutdown/device-loss paths tested.
- User-facing build/run instructions, license/dependency inventory, changelog, and release packaging.

The repository environment used to create this slice did not have `rustc` or `cargo`; tests could not be executed locally. Install the stable Rust toolchain and run the release gates before treating this as production-ready.
