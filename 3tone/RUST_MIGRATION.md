# Rust migration and release hardening

3Tone is an independent, cross-platform engine (PC, consoles, mobile). The Rust crate is the future of the engine: all engine systems are hand-written with no third-party dependencies; only system render/audio/window APIs are integrated at the platform boundary, through hand-written adapters. The legacy C++ tree remains in the repository but is not the migration target and is not linked into the Rust build.

A complete rewrite is a sequence of independently testable migrations, not a safe one-shot replacement. This slice moves the graph's foundational data model, persistence, and invariants to Rust. **OGON (Open Graph Object Notation) is the native format going forward** for graphs, scenes, native assets, editor projects, scenario documents and GA IR; the engine's own strict RFC 8259 JSON reader/writer (`json.rs`) remains only for explicit external import/export adapters and must not be treated as a second native format. The core builds with only the Rust standard library.

## Current Rust slice (status 01.01.2027)

The Rust CLI supports `threetone --version`, graph/scene/OGON/GA inspection and
conversion commands (`validate-graph`, `run-graph`, `inspect-ogon`,
`convert-graph`, `convert-scene`, `validate-scene`, `inspect-scene`,
`inspect-ga`, `run-ga`), asset import/pack/bake/audio commands, and
headless/native smoke/profile/render checks. JSON remains accepted only as
explicit external interchange where converters expose it; internal
editor/project/scene/asset/IR paths target OGON (legacy JSON fallback
cleanup is tracked as T-302).

Highlights of the 31.12.2026–01.01.2027 production wave (details in
`docs/TASKS.md`, `docs/shifts/2026-01-01.md`, `CHANGELOG.md`):

- **Production hardening batch T-193..T-268**: 70+ engine/editor/tool modules
  audited for limits, NaN/Inf, overflow, determinism, typed errors and tests
  (lib tests grew from 1790 to 2167 at the 17:47 gate snapshot).
- **Editor (T-221/T-222, T-282/T-283/T-286)**: native workbench with
  World/Nodes/Location/Rigging/Assets/Diagnostics workspaces, direct viewport
  manipulation (picking, Move/Rotate/Scale gizmos, snapping, Inspector,
  undo/redo), Project Manager with real project directories and OGON
  project/location files, RU/EN, 1280×800 and 1024×640 live-accepted.
- **OGON**: `ogon.rs` parser/serializer/model, `ogon_graph.rs` Graph↔OGON and
  CLI, `ogon_bridge.rs` GA IR↔OGON, scene/native-asset/editor-project OGON
  bridges; no legacy `#!agon` baggage.
- **GA-native multi-backend**: `ga_backend/` SSA IR for `Cl(p,q,r)`,
  lowering (`GeomMul`/`Sandwich`/`Exp`/scalar projection), Clifford oracles
  (`ga_clifford.rs`), `3TBC` CPU bytecode/runtime + deterministic batch
  fallback, backend registry/facade, OGON IR bridge, RU/EN alias layer, CLI
  `inspect-ga`/`run-ga`. Real CUDA driver in `platform_cuda.rs` (PTX kernel
  ABI + GPU/CPU parity) is in progress (T-304); AMDGPU/HSA is the next
  vendor-native target; SPIR-V/Vulkan are intentionally not used.
- **Co-op location editing (in progress, T-285..T-295/T-288/T-289)**:
  `collab.rs` host-authoritative document session (revisions, presence,
  roles, object leases, live preview, chunked 4 MiB snapshots over UDP,
  host-local edit/replace), `location_ops.rs` typed `LocationOp` +
  `LocationDocument`, LAN transport helpers in `platform_net.rs`. Editor
  integration (T-288) and two-machine LAN acceptance (T-289) are in progress,
  not yet claimed as released.
- **Scenario/Story engine core (T-294a)**: `scenario.rs`
  (`ScenarioDocument` chapters/scenes/objectives/variables/dialogues,
  validation, reachability); OGON serialization is T-294b; Story IDE UI is
  planned.
- **Limits wave (T-296..T-300)**: rig joints 64→256 (GPU palette boundary
  64 documented; 8-influence path pending), environment/terrain/texture,
  audio, dialogue/DSL, mesh/morph/FBX/native asset, animation, render/light/
  acoustics and editor limits raised with symbolic boundary tests; master
  audit in `docs/LIMITS_AUDIT.md`.
- **JSON cleanup (T-302, pending)**: remove JSON auto-fallback/legacy load
  from editor and internal paths; keep only an explicit external converter
  if the owner decides it is needed.

The remaining old bullet list below records the earlier slices and is kept
as historical detail.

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
- Linear audio processing graph (`audio_graph.rs`): ordered processor stages with explicit prepare/unprepared contracts, allocation-free `process_block`, reset, and offline rendering to `AudioAsset` or float32 WAV; `SpatialProcessor` wraps 3D spatialization as a processor stage.
- Audio IO processors (`audio_nodes.rs`): `AudioClipSource` replays WAV/`AudioAsset` clips with prepare-time channel conversion and linear resampling, looping, seeking, and allocation-free `process`; `MixerProcessor` sums multiple prepared sources with per-source gains through a preallocated scratch buffer.
- Dependency-free image import (`image.rs`): strict PNG parser with hand-written zlib/INFLATE (stored/fixed/dynamic Huffman), CRC-32/Adler-32 checks, PNG filters 0-4, palette/tRNS and 8-bit color types, plus BMP 24/32-bit and TGA uncompressed/RLE decoders; imported images become RGBA8 `TextureAsset`s and can be cached through `AssetManager::load_texture_image`.
- Dependency-free TrueType support (`font.rs`): sfnt table parsing (`head`, `hhea`, `maxp`, `hmtx`, `cmap` 4/12, `loca`, `glyf`), simple and composite glyph outlines, contour flattening, 4x4 supersampled non-zero-winding rasterization to coverage masks (`GlyphBitmap`), and single-line `Font::render_text` RGBA8 textures; OTTO/CFF fonts are rejected explicitly.
- Geometric Algebra core (`ga.rs`, ADR-011): central math apparatus for 3Tone — allocation-free `Pga3d`, generated blade product rules (`Ga10`, `Ga11`, `Cga3d`), geometric/wedge/contraction/reverse/involute/conjugate operations, grade/norm/normalize, `Motor` rigid transformations (axis-angle, matrix, quaternion, compose, inverse, slerp, sandwich), and PGA point/vector/plane conversions with typed validation and algebraic tests. Legacy `Vector3`/`Quaternion`/`Matrix4` remain the boundary/compatibility layer while subsystems migrate to GA (T-041..T-046).
- GA graph values and kernels: `Value::Pga3d`/`Value::Motor` with strict tagged JSON persistence and registered PGA kernels (constant, geometric product, wedge, left contraction, reverse, grade, normalize, construct motor, versor transform, motor slerp, point transform/extract).
- GA spatial audio: `Spatializer`/`SpatialListener` use `Motor` poses (identity/translation/rotation/composition), derive directions and pan/rear/distance gains through GA operations, expose `set_listener_pose`/`set_source_pose`, and preserve the real-time `SpatialProcessor` contract.
- GA camera: `render::Camera` stores its pose as a `Motor`, computes `look_at`/view from GA with cached boundary matrices, and exposes `pose`/`set_pose`.
- GA renderables: `Renderable.transform` is a `Motor`, converted to the GPU `Mat4` boundary in `RenderScene::record`/headless `record_scene` with typed errors and transactional command recording.
- Mesh v3/lighting: optional normals with v3 encode/v2 decode, OBJ `vn` import, lit GLSL 120 shader variants and a GL lit draw path with fallback to the existing shader/fixed-function paths.
- GA mesh transforms: `MeshAsset::transformed`/`transformed_in_place` and `translate`/`rotate` helpers use `Motor::apply_point` for positions and `Motor::transform_direction` for normals.
- GA geometric acoustics (`ga_acoustics.rs`): deterministic CPU proof-of-concept of the cross-domain "sound × space mesh" operator — GA planes/points, plane-sandwich reflections, image-source multi-bounce paths, occlusion/material transmission/absorption, and typed limits/errors.
- Font kerning: optional TrueType `kern` format-0 horizontal parsing with `kerning`/`kerning_scaled`, applied in `render_text` and `layout_text` (wrapping-aware).
- GA geometric lighting (`ga_lighting.rs`): CPU reference shading operator built on `Pga3d` — GA normals/planes, point/directional lights, Lambert diffuse, Blinn-Phong specular, shadow rays with bias, material/ambient/emissive and typed errors.
- UI text quads (`ui_text.rs`): `TextShaper`/`BasicTextShaper` produce glyph quads (logical pixels, atlas UVs, color, DPI) from `Font` + `layout_text` + `FontAtlas`.
- Spatial Doppler (`spatial.rs`): speed of sound, Doppler enable flag, listener/source velocities and GA-projected `doppler_factor()` (playback-rate factor; auto pitch-shift/resampling remains future work).
- GA object algebra base (`ga_field.rs`): domain-role `GaValue` + schema-1 JSON, dense 3D `GaField` with allocation-free sampling, `GaOperator`/`MotorOperator` (ADR-013).
- GA animation (`ga_animation.rs`): eased `MotorTrack` keyframe sampling built on `Motor::slerp` (deterministic keyframe tracks).
- PGA motor blending (T-070): `Motor::project_unit`/`normalize_unit` (DQS Study normalization), `Motor::blend` (sign-aligned weighted motor blend), and `Motor::nlerp` (explicit GA/DQS interpolation, no Quaternion/Matrix4 path).
- Skeleton/Pose (`skeleton.rs`, T-071): `SkeletonAsset`/`Joint`/`JointLimits`/`RestJoint`/`Pose` with validated hierarchical motors, rest/bind/inverse-bind invariants, and allocation-free deterministic FK.
- CPU skinning (`skinning.rs`, T-072): `SkinWeights`/mode/error, `SkinInstance` palette and preallocated outputs, PGA-LBS and PGA-DQS kernels with normals/tangents and non-allocating hot loop.
- Animation clips (`animation.rs`, T-073): `AnimationClip`/`Track`/keys, f64 timeline, Step/Linear/Slerp/Nlerp sampling, loop modes, `AnimationPlayer` cursor cache and fixed-step playback.
- GPU LBS skinning (T-074): `standard_material_shader_skinned_lit`, `DrawSkinned`, skinned mesh/palette resources, GL+headless backends and platform forwarding; live-verified on RTX 3060.
- FBX materials/textures (`fbx.rs`, T-062b): `parse_fbx_materials`, `FbxMaterial`/`FbxMaterialTexture`/`FbxBlobRef`/`blob_bytes` (zero-copy embedded PNG blobs, PBR slot links, limits), verified on `cat.fbx`.
- FBX hierarchy/settings (`fbx.rs`, T-062c): `FbxGlobalSettings`/`FbxAxisSystem`, `FbxRotationOrder`/`euler_degrees_to_motor`, `FbxTransform`/`FbxModel`/`FbxHierarchy`, `parse_fbx_global_settings`/`parse_fbx_hierarchy` with cycle detection and `local_rigid_motor`.
- FBX skinning (`fbx.rs`, T-062d): `parse_fbx_skinning`, `FbxSkin`/`FbxCluster`/`FbxSkinningType`/`FbxLinkMode`, `FbxMesh::control_point_indices` (CP→vertex remap for UV splits/fans); verified on real `cat.fbx` (0 skins, 1.47M vertices mapped to 382,588 CPs).
- Dialogue system (`dialogue.rs`, T-065): strict JSON schema, conditions/effects, deterministic state and transactional `DialogueSession` with cached view.
- Particle system (`particles.rs`, T-063, Arena Agent): deterministic CPU simulation on GA emitter motors, preallocated pool, allocation-free update, typed config/errors and render-instance extraction.
- Isometric world core (`iso_world.rs`, T-066a, Arena Agent + fixes): TileMap/doors, grid/world/isometric transforms, A* pathfinding, IsoWorld entities, collision/sliding movement with GA facing, interaction queries (NPC/door/item).
- GA UI geometry adapter (`ui_ga.rs`): `GaUiPoint`/`GaUiRect`/`GaUiTransform`/`GaUiClip` with Motor-based rigid transforms, documented dilation for scale, hit-testing via inverse GA transform (T-053).
- GA graph integration (`runtime.rs`, `nodes.rs`): `Value::GaValue`/`Value::GaField` and kernels `GaFieldSample`/`GaValueFromPga3d`/`GaValueToPga3d`/`GaFieldRole`.
- UI core foundation (`ui_core.rs`, UI-050): deterministic `UiId`, `UiInput`/`UiEvent`, `UiMemory`, geometry/themes, `UiDrawList` with ordered batches/clip stack/texture requests/side effects, `UiRouter` (headless tests).
- Headless UI software renderer (`ui_render.rs`, UI-054a): `UiDrawList` → RGBA8 `UiSurface`/`TextureAsset` with premultiplied blend, scissor, atlas sampling and ordered batches (GL UI adapter UI-054b remains).
- Immediate-mode UI (`ui_immediate.rs`, UI-052): `Ui` with button/checkbox/slider widgets, `Response`/`ResponseFlags`, keyboard/mouse focus/drag, disabled states and themed draw output.
- UI text integration (`ui_text.rs`, UI-051b): shaped glyph quads pushed into `UiDrawList` with atlas texture requests and end-to-end headless rendering.
- Dock model (`ui_dock.rs`, UI-053): split tree/tabs/floating panels, deterministic layout and strict schema-1 JSON persistence.
- Retained HUD tree (`ui_hud.rs`, UI-055): generational arena, anchor/flex layout, hit-testing, draw-list backgrounds and schema-1 JSON.
- HUD animation/bindings (`ui_hud_anim.rs`, UI-056): deterministic tweens/sequences/springs, pause/resume, `HudData`/`HudBinder` text/visibility bindings and motion-to-placement helper.
- Node editor view (`ui_node_editor.rs`, UI-057): typed graph view with cycle-checked links, GA pan/zoom camera, hit-testing, drag/marquee/link-drag and minimap.
- Dock UI (`ui_dock_ui.rs`, UI-053b): dock draw list, splitter resize, tab activate/close/move, drag-to-dock/float and floating drag.
- Typed material descriptions (`material.rs`, `shader.rs`, T-058a): named typed parameters/texture slots validated against typed shader reflection with strict schema-1 JSON (GL binding T-058b remains).
- Execution scheduler (`execution.rs`, T-035a): FixedStep/FrameBarrier/Adaptive frame execution over core `Executor` with deterministic guards and errors.
- Asset pack loading (`assets.rs`, T-034b): `AssetManager::mount_pack`/`unmount_pack`/`pack_entries`/`load_pack_texture`/`load_pack_mesh` with typed pack cache keys, limits and errors.
- LZ compression codec (`compress.rs`, T-039a): deterministic `3LZ1` `compress`/`decompress` with strict validation and limits.
- Mesh import conventions (`mesh_import.rs`, T-061): RH/LH Y/Z-up coordinate conversion via GA, unit scale, UV flip, winding reversal and normal normalization; `from_obj_with_options`.
- Binary FBX 7.x importer (`fbx.rs`, T-062a): `parse_fbx_meshes`/`FbxMesh`/`FbxError` (nodes/properties/arrays, geometry/polygons, normals/UV mappings, Model transforms/Connections), GA conversion via `MeshImportOptions`.
- UI GL adapter (`render.rs`, `native.rs`, `platform_gl.rs`, UI-054b): `Renderer::submit_ui` with GLSL 120 UI shader, premultiplied blend, scissor and temporary atlases; Win32/X11 wrappers forward it (live GL check done).
- Arena demo logic (`arena_demo.rs`, DEMO-002a): deterministic 3D arena game state built on GA points/motors (movement, orbs, hazards, lives/cooldown, timer, win/lose).
- Content kernels and asset packs: `CheckerTexture` and `TextTexture` graph kernels, `AssetNode` types `"image"`/`"obj"`, and a deterministic versioned `3PAK` archive (`pack.rs`) with CRC-32 validated blob/texture/mesh entries.
- AssetManager search paths and unified auto-loading (`assets.rs`): canonical ordered search paths, `resolve_path`, `load_texture_auto`/`load_mesh_auto` with shared canonical cache across native/image/OBJ loaders, and cache inspection/eviction/clear APIs.
- Scene persistence: versioned transactional `Scene::to_json`/`Scene::from_json` with deterministic object records, ID/next_id invariants, and finite transform validation.
- Audio presets (`audio_graph.rs`): strict versioned JSON (`schema_version: 1`) for `AudioStage` chains including one-level `Mixer` sources, with validation and `AudioPreset::build()` into a prepared `AudioGraph`; CLI asset commands `import-texture`, `import-mesh`, `pack`, `inspect-pack`, `render-audio`, `validate-audio-preset` expose image/OBJ import, `3PAK` packaging, and offline audio rendering.
- Core graph to audio graph bridge (`audio_bridge.rs`): linear `"audio"`-port chains (`AudioSine`, `AudioWhiteNoise`, `AudioClip`, `AudioGain`, `AudioPanner`, `AudioBiquad`, `AudioSpatial`) and `AudioMixer` stages (source-only inputs ordered by port, `gainN` parameters) are validated and translated into a prepared `AudioGraph`.
- UI text layout (`ui.rs`): `layout_text` (explicit newlines and space-based word wrapping) and `render_text_layout` to RGBA8 textures; PNG export `encode_png`/`save_png` and CLI `export-texture` complete the image round trip.
- Shader source layer (`shader.rs`): GLSL 110/120 validation, uniform/attribute reflection, deterministic library, and standard material shader generation; procedural `NoiseTexture` kernel and CLI `unpack` with path-traversal checks.
- Render-scene recording (`RenderScene::record`) with transactional validation, and deterministic single-page `Font::build_atlas` glyph packing.
- OpenGL shader path in `platform_gl.rs`: proc-loaded GL 2.0 shader functions compile the standard material programs and render indexed draws through `glDrawElements` with uniforms/client arrays, falling back to fixed-function when shader setup is unavailable; PNG import covers 1/2/4/8-bit indexed and grayscale plus 8-bit RGB/RGBA.
- 3D spatial audio (`spatial.rs`): listener position/orientation validation, source positioning, inverse distance attenuation with minimum-distance clamp, constant-power stereo panning, rear attenuation, and allocation-free mono-to-stereo processing into caller-owned buffers.
- Graph baking (`baking.rs`): deterministic upstream dependency collection, evaluation of a root subgraph through the executor with custom kernel registration, persistence of the resulting texture/mesh asset, rewiring downstream connections to a new `AssetNode`, and cleanup of subgraph nodes no longer referenced outside. Runtime `Value::Texture`/`Value::Mesh` carry shared assets through the graph, backed by the `AssetNode` kernel and the caching `AssetManager`; inline asset values are explicitly rejected by JSON parameter serialization.
- WAV asset import (PCM16 and IEEE float32) and float32 WAV export with chunk-boundary, alignment, size, and loop-metadata validation.
- CPU-side texture/mesh assets with bounded, versioned little-endian formats, mesh validation, typed concurrent caches, and filesystem persistence.
- A host-driven game loop with clamped frame deltas and guaranteed shutdown on returned errors, plus UI button/slider interaction and linear layout primitives.
- A deterministic, headless Doodle Jump gameplay simulation with seeded platform generation, collision/jump handling, scrolling, score, and frame-time validation.
- Headless platform adapters: a recording software renderer, a scripted virtual game host with bounded frames and input playback, an offline audio device with sample-exact capture, and validated key bindings for GLFW-compatible key codes.
- A cross-platform `platform` layer with `Window`, `GraphicsContext`, and `AudioOutput` contracts. Hand-written backends exist for Windows (`user32` window/message loop + `opengl32`/WGL context + WASAPI) and Linux (`libX11` window/event loop + GLX context + ALSA PCM); remaining targets use a buildable stub until their adapters are added. Both GPU backends share the safe-context `platform_gl.rs` fixed-function OpenGL translation unit and convert native key/mouse events to the same GLFW-compatible codes. FFI is isolated in the `platform_*` modules; the core remains safe, dependency-free Rust.
- A hand-written WASAPI shared-mode render client (`platform_wasapi.rs`): COM `IMMDeviceEnumerator`/`IMMDevice`/`IAudioClient`/`IAudioRenderClient` declared locally, SDK-verified GUID values and vtable slots, float32 endpoint with format conversion, one preallocated buffer reused on the render thread, no allocation/locking/panic in the callback, processor returned to the owner on stop, device errors surfaced via `last_error`.
- A hand-written X11/GLX/ALSA backend (`platform_x11.rs`, `platform_alsa.rs`): Xlib event translation (keys, buttons, scroll, focus, resize, WM_DELETE_WINDOW), GLX double-buffered visual/context creation with a shared OpenGL renderer, and an ALSA float32 PCM worker thread using a preallocated buffer, XRUN recovery, processor return on stop, and error propagation. `native-smoke` runs the full X11/GLX/ALSA path under Xvfb with Mesa software GL and a null ALSA device.
- A native host (`native.rs`) that plugs platform window/graphics/audio into the portable `GameLoop`: swap-on-end-frame, bounded frame count, monotonic clock, and a `ClearApp` demo. `SceneApp` exercises the resource path end to end: uploads a mesh and material by generational handle, records `SetCamera`/`Clear`/`DrawIndexed` commands in an owned buffer, and releases all renderer resources after the loop (including on loop errors). The WGL/GLX backends now perform real indexed triangle drawing with camera/model matrices, material colour, RGBA8 texture sampling (`glTexImage2D` + UV coordinates), depth testing, and `glGetError` validation instead of clear-only smoke. Offscreen render targets are supported through `Renderer::upload_render_target` (color texture + depth renderbuffer framebuffer; FBO entry points resolved via `wglGetProcAddress`/`glXGetProcAddressARB`) and `DrawCommand::SetRenderTarget`, with the headless renderer validating target handles and the boxed-renderer adapter forwarding every trait method. Mesh assets are versioned at v2 with per-vertex UVs; older v1 meshes are rejected explicitly. `threetone native-smoke <frames>` exercises the full Win32/WGL/WASAPI stack; `native-smoke-no-audio <frames>` runs the same window/render path without opening an audio device.
- A dependency-free `HeadlessPlatform` implementing the same `Platform` contracts (scripted window, recording renderer, `NullAudioOutput`). `threetone headless-smoke <frames>` runs the identical host path on CI without a window or audio device (`headless-smoke-no-audio` also supported).
- An allocation-free frame and audio-callback profiler (`profile.rs`): a fixed ring buffer records per-phase frame timings (input, update, render, present, total) from `GameLoop` without heap allocation, while lock-free atomic audio counters (callbacks, frames, average/max callback time) are published by the WASAPI, ALSA, and null audio backends through `AudioOutput::stats`. `threetone native-profile <frames>` and `threetone headless-profile <frames>` print the summaries.

## Migration order

1. **Core graph and execution** — port the graph contract, typed values, node registry, executor, cache invalidation, and versioned serialization. Define golden compatibility fixtures before replacing persisted formats.
2. **Assets and platform layer** — ownership-safe asset handles, filesystem abstraction, lifecycle and error reporting.
3. **Audio** — preserve real-time constraints; no allocation, locks, or panics on the audio callback. Compare DSP output against reference fixtures.
4. **Rendering** — separate renderer API from backend; port resource lifetimes before GPU implementation. Require headless tests and backend smoke tests.
5. **Game and UI** — entity/scene lifecycle, input routing, and examples.
6. **Cutover and release** — retire the C++ tree only after feature parity, documented migration of user data, clean builds on supported platforms/consoles/mobile, CI, tests, and a reproducible release artifact. Platform adapters (system window/render/audio APIs) are added per target while the core stays dependency-free.

## Release gates (status 01.01.2027)

**Last complete green snapshot (01.01.2027 17:47 GMT+3, commit 3259a84):**
`cargo fmt --check` exit 0; `cargo clippy --all-targets -- -D warnings`
exit 0; `cargo test --lib` **2167 passed, 0 failed, 4 ignored**;
`cargo test --bins` 13 passed; `cargo test --examples` 11/113/43/48;
`cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets` exit 0;
`RUSTDOCFLAGS='-D warnings' cargo doc --no-deps` exit 0;
`native-render-check`, `headless-smoke-no-audio 5`,
`native-smoke-no-audio 5` ok.

The parallel wave after that snapshot (OGON bridges/CLI, editor Project
Manager, limits, co-op `collab`/`location_ops`, GA registry/CPU batch, PTX
kernel ABI, `platform_cuda`, Scenario core) has per-module test results in
the shift journal but **has not yet had its final full-gate run**; external
clippy/test debt from concurrent modules is still being cleaned. Do not
mark the newer wave as released until the owner runs the full gates and
commits the accepted set.

Open release items: finish T-288/T-289 LAN co-op integration and two-machine
acceptance; finish T-304a/b real CUDA path on the reference RTX 3060 and
GPU↔CPU parity; clean clippy/test debt after the limits wave; T-302 JSON
removal decision/execution; T-009 license/proprietary decision; final
release build/smoke, documentation and clean-checkout CI. Historical gate
notes from the first slice follow.

- Rust toolchain installed and CI runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test`. These pass locally on Windows (88 lib + 3 CLI tests) and in WSL Ubuntu (87 lib + 3 CLI tests; one Windows-only key-mapping test), including `headless-smoke` through the real CLI binary. `cargo run -- native-smoke 3` presents the resource-backed scene through Win32/WGL with WASAPI audio on Windows, and through X11/GLX with ALSA (Xvfb + Mesa software GL + null ALSA device) on Linux. `cargo run -- native-render-check` verifies both the default back-buffer pixels and the offscreen framebuffer render-target pixels through `glReadPixels` on Windows (WGL) and Linux (GLX under Xvfb/Mesa) and reports identical centre/corner RGBA values for both paths; human visual inspection of the interactive window remains open.
- Supported OS/compiler/backend matrix documented and built from clean checkouts.
- No known data loss in graph serialization; schema versioning and compatibility tests.
- Render loop and audio callback profiled (allocation-free `FrameProfiler` and `AudioStatsCell` in `profile.rs`); shutdown/device-loss paths covered by automated tests (app render failure triggers shutdown + resource release, audio processor prepare/process failures propagate and allow restart, worker error -> `last_error`/stop path exercised in native smoke).
- User-facing build/run instructions (`README.md`), license/dependency inventory (`THIRD_PARTY.md`), changelog (`CHANGELOG.md`), and Cargo package manifest (`include` list) are present; final release packaging/publication still depends on clean-checkout CI runs and pushing local commits.

The local environment now has a stable Rust toolchain (1.95) and a 1.70.0 MSRV toolchain. `cargo test --all-targets` (88 lib + 3 CLI tests on Windows; 87 lib + 3 CLI tests on Linux), `cargo clippy --all-targets -- -D warnings`, and `cargo fmt --check` all pass from `3tone/`; `cargo +1.70.0 check --all-targets` also passes cleanly on both Windows and Linux (lint configuration is expressed as crate attributes because Cargo 1.70 predates the `[lints]` table). WASAPI real-device start/stop and WGL textured resource drawing are verified via `native-smoke` on Windows; X11/GLX/ALSA native smoke is verified in WSL under Xvfb with Mesa software GL and a null ALSA device. The remaining gates (visible window/pixel verification, macOS/console/mobile adapters, rerunning the expanded CI matrix, clean-checkout builds, profiling, packaging, docs/license inventory) are still open.
