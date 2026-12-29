# Dependency and license inventory

The `threetone` Rust crate has **no third-party crate dependencies**. `Cargo.toml` has an
empty `[dependencies]` table and `Cargo.lock` contains only the `threetone` package
itself. All engine systems (JSON, DSP, math, assets, graph runtime, renderer command
layer, headless backends, profiler) are implemented in this repository.

## Rust crate license

The Rust engine crate is licensed under MIT; see `LICENSE`.

## System libraries linked by platform adapters

Only operating-system libraries that ship with the target OS are linked, and only from
the `#[cfg]`-gated platform adapter modules (`platform_win32.rs`, `platform_wasapi.rs`,
`platform_gl.rs`, `platform_x11.rs`, `platform_alsa.rs`):

| Target | Library | Used for | Provider / license |
| --- | --- | --- | --- |
| Windows | `user32`, `kernel32`, `gdi32` | Window creation, message loop, input translation, WGL pixel format/context | Microsoft Windows SDK (system components) |
| Windows | `opengl32` | OpenGL 1.1 rendering and WGL context entry points | Microsoft / GPU driver (system component) |
| Windows | `ole32` | COM initialization and `IMMDeviceEnumerator` creation | Microsoft Windows SDK (system components) |
| Linux | `X11` | Xlib window, events, GLX context | system package `libx11-dev` |
| Linux | `GL` | OpenGL rendering, GLX/GL entry points | system package `libgl1-mesa-dev` (or vendor GL driver) |
| Linux | `asound` | ALSA PCM playback | system package `libasound2-dev` |

These libraries are dynamically linked from the host OS and are not vendored or
redistributed by this crate. Review the license of the system components on the target
distribution when redistributing binaries.

## Legacy C++ tree and vendored headers

Files outside the Rust crate (`3tone/src`, `3tone/include`, `3tone/docs`, legacy Python
collection scripts) are kept for historical reference only. They are excluded from the
Cargo package and are not compiled, linked, or used by `threetone`. Vendored third-party
headers that exist in `3tone/include` (for example Khronos headers, nlohmann/json,
miniaudio, stb, and bundled fonts) belong to the legacy tree and are **not** part of the
Rust build or its distribution package.

## Rust toolchain

Builds use the standard Rust toolchain (stable or MSRV 1.70). No third-party crates,
build scripts, or procedural macros are required.
