# Changelog

## Unreleased ? 02.01.2027 wave 10 (recovered, gates 14:05 GMT+3 green)

### Added
- **Editor:** Localization QA UI (`localization_ui.rs`), Replay/QA Inspector UI (`replay_ui.rs`), Play/Test mode UI (`playtest_ui.rs`), DCC rig save/load `scenes/mesh.rig.ogon` + IK controls, Ragdoll preview/UI, Materials workspace, Animation workspace, Story/Scenario runtime preview.
- **Engine systems:** MaterialLibrary, procedural MaterialGraph, GA-DCC sculpt brushes + texture paint, VFX ParticleConfig/PresetLibrary/snapshot + GPU instanced particles (GL 4.6 readback) + CUDA/PTX particle step, HDR Radiance RGBE + OpenEXR codecs, glTF nodes/scenes/cameras/COLOR_0/TANGENT, audio DSP effects + DAW (DawProject/MIDI/WAV), realtime WASAPI transport/capture/loopback, color grading CPU/GL/CUDA (RTX 3060), PBR texture maps, AI BT Utility/Perception + NavGrid FlowField/crowd + NavGrid OGON, Game Scene/PlaytestState OGON + PlaytestRunner, physics SpringDistance, spring/ragdoll tests, Video/NLE core, QA replay diff/UI/CLI, script/plugin CLI, cook compression + verify-pack, HTML docs/audit (`docs/GA_FIRST_UNIFIED_OBJECTS_AUDIT.md`).
- **Recovery:** restored all tracked wave-10 files from OpenCode snapshot blobs after an external rollback; fixed merge conflicts (HDR+EXR, effects+realtime audio, glTF scenes/cameras+colors/tangents, main CLI commands) and clippy/dead-code cleanup.

### Gates (02.01.2027 ~14:05 GMT+3)
- fmt ok; clippy --all-targets -D warnings ok; MSRV 1.70 --all-targets ok; cargo doc ok.
- test --all-targets: lib **3220 passed, 0 failed, 4 ignored**; bins 47; editor 238; iso_rpg 43; lan_demo 48; arena_demo 11.
- Real GL: pbr-render-check `rgba(38,229,89,255)` / `rgba(213,73,38,255)`; particle-render-check RTX 3060 GL 4.6 `left=rgba(229,22,22,232) right=rgba(20,203,41,214)` 1 draw call; native-render-check ok; headless/native smokes ok.
- Real WASAPI: audio-play-check 0 underruns; audio-capture-check input+loopback capture ok.


All notable changes to the Rust implementation of 3Tone are recorded here.

## Unreleased — 31.12.2026–02.01.2027 (gates 02.01.2027 01:05 GMT+3 green)

### Added

- **OGON — Open Graph Object Notation** (`ogon.rs`): strict parser/model/
  serializer with nodes, hyperedges, ports/roles, attributes, references,
  base64, metadata, include safety, schema/template/stream support and
  deterministic canonical output; legacy `#!agon` is explicitly rejected.
- **Graph/Value OGON bridge** (`ogon_graph.rs`): Graph↔OGON with
  validation and round-trip; CLI `inspect-ogon`, `convert-graph`;
  `validate-graph`/`run-graph` accept `.ogon`.
- **Editor workbench** (T-221/T-222): World/Nodes/Location/Rigging/Assets/
  Diagnostics workspaces, Outliner/Viewport/Inspector/bottom dock, direct
  viewport manipulation (PBR-independent level scene picking, Move/Rotate/
  Scale gizmos, Local/Global, snapping, Inspector transforms, undo/redo),
  live-accepted at 1280×800 and 1024×640 RU/EN.
- **Project Manager** (T-282/T-283/T-286): project directories with
  `project.ogon`, `scenes/location.native.ogon`, `assets/`, `scripts/`,
  `saves/`; New/Open/Save As via in-editor directory browser; bounded
  recent projects; `--project <dir-or-project.ogon>`; JSON import/export
  retained only as explicit conversion.
- **OGON scene and native asset bridges** (`native_scene.rs`,
  `native_asset.rs`), CLI `convert-scene`, `.ogon` support in
  `validate-scene`/`inspect-scene`; OGON Location save/load in the editor.
- **GA-native backend** (`ga_backend/`): SSA IR for `Cl(p,q,r)` (≤6D),
  `GeomMul`/`Sandwich`/`Exp` + multivector ops (`GaAdd/GaSub/GaScale/Reverse/
  GradeProject/Wedge/LeftContraction`) lowering, `3TBC` CPU bytecode/runtime,
  unrolled 4-lane batch path, lowering optimizer (const-fold/CSE/DCE; T-314
  fixture 18 415→5 008 instr., -72.8%), backend registry with `Amdgpu`
  honest skeleton, OGON IR bridge, RU/EN aliases, Clifford oracles, real
  CUDA/PTX runtime (`platform_cuda.rs`, `GpuRuntime`, parity CPU↔GPU on
  RTX 3060) and CLI `inspect-ga`/`run-ga --backend auto|cpu|nvptx|amdgpu`.
- **Co-op location engine + editor** (T-285..T-295, T-290a): `collab.rs`
  host-authoritative session (revisions, roles, presence, object leases,
  live preview relay, chunked snapshots up to 4 MiB with NACK/retry over
  UDP, session token/invite v4, per-peer rate-limit/audit); `location_ops`
  transactional ops; `net_sim` deterministic latency/jitter/loss/dup/reorder;
  editor LAN host/join one-click UI (`3LDB` discovery) — live two-machine
  LAN edit acceptance 02.01.2027; session token CLI/UI wiring pending T-290c.
- **Scenario/Story engine core + workspace** (T-294a/b/c): `scenario.rs`
  (`ScenarioDocument`, chapters/scenes/objectives/variables/dialogues,
  validation/reachability), OGON `scripts/story.scenario.ogon`, editor Story
  workspace (CRUD, validate, dialogue preview via `DialogueSession`).
- **Production rig/IK/render/editor wave**: T-296b influences 4→8
  (skinning/native/FBX/shader/render/GL/headless with legacy-4 compat);
  T-078 two-bone analytic IK + pole/look-at/soft/blend; T-088 CGA tissue
  R&D prototype (`cga_tissue.rs`); CGA-CUDA shows/bench (T-312..T-316);
  editor font readability (2× TTF atlas, pixel snap, contrast, 1.32 scale)
  and Story/World layout fixes.
- **API cleanup** (T-302a/b): CLI and editor/project/scene/location/Project
  Manager are OGON-first; legacy JSON API/buttons removed (residual in-memory
  DockLayout bridge tracked as T-302c).
- **Production hardening batch T-193..T-268**: validation/limits/NaN/Inf/
  determinism/typed errors/tests across engine, editor and tool modules.

### Changed

- **Limits wave (T-296..T-300)**: rig joint limit `skeleton::MAX_JOINTS`
  64→256 (GPU palette remains 64, documented boundary); environment kit
  objects/lights/particles/terrain/texture/scale ranges; audio WAV 512 MiB/
  384 kHz/16 ch, buses/mixer/stages; dialogue/DSL; mesh edit/morph/FBX/
  native asset; animation tracks/keys/controller parameters; materials/
  GL cache/lighting/acoustics/deform; editor graph/history/search/content
  limits. Master audit: `docs/LIMITS_AUDIT.md`.
- **Editor minimap removed** (owners' decision: decorative and unused).
- Engine meshes/skinning/animation/network/UI modules hardened with typed
  errors and boundary tests; `font.rs` synthetic Cyrillic format-12 tests,
  raster/atlas limits; `mesh_edit.rs` UTF-8 repaired; `ga_clifford.rs`
  null-vector PGA3D semantics corrected.
- JSON is being demoted to explicit external interchange only; internal
  formats target OGON-first (legacy JSON fallback removal tracked as T-302).

### In progress / not yet released

- T-290b/c: co-op UI lobby/history/comments/review and CLI `--session-token`/
  invite wiring into editor `main.rs`/`model.rs`.
- T-302c: residual in-memory `DockLayout↔JsonValue` bridge in `editor/model.rs`
  and `ui_dock`.
- T-303f: real SIMD kernels (AVX2/SSE/NEON) and mask-aware sparse lowering;
  T-305b AMDGPU ISA/HSA execution (honest typed skeleton exists).
- T-009 license decision (proprietary vs current MIT in `3tone/LICENSE`).
- Post-feature-freeze roadmap T-317..T-337 and **T-338 GA-DCC (in-engine
  GA-Blender, approved feature)** in `docs/ROLES_CJM_GAPS.md`.


### 02.01.2027 — ночная волна (gates 02:57 GMT+3 green)

- **GA-DCC / встроенный GA-Blender:** новый `ga_dcc.rs` (примитивы
  Box/Plane/Cylinder/UvSphere/Torus, DccDocument/CommandHistory, строгий
  OGON `3tone.ga.dcc.mesh`, OGON round-trip/отказы) + workspace «Модель»
  в редакторе (`dcc.rs`: примитивы, extrude/inset/bevel/loop-cut/weld/flip/
  normals, undo/redo, validate, save/load `scenes/mesh.ga.dcc.ogon`,
  wireframe-превью), `T-338a1/a2`.
- **Asset pipeline:** `asset_pipeline.rs` (manifest `3tone.asset.manifest`,
  детерминированный FNV-1a64, зависимости/циклы, безопасные пути, атомарный
  импорт/reimport-plan, `assets/manifest.ogon`) + Asset Browser в Assets
  workspace (`assets_ui.rs`), `T-317a/b`.
- **Cook/релиз:** `cook_project` (детерминированный 3PAK с
  `cook/manifest.ogon`,атомарная запись, лимиты, path-safety, `saves/`
  исключён) + CLI `cook <project_dir> <out.3pak>`, `T-328a`.
- **Interchange:** glTF 2.0 importer/exporter (`.gltf`/`.glb`, embedded
  base64/внешние .bin с path-safety, accessors/stride/normalized,
  TRIANGLES/STRIP/FAN, материалы/primitive ranges, round-trip, лимиты),
  `gltf.rs` 51 тест, `T-326a/b`.
- **AI/навигация:** `navgrid.rs` (A* 4/8 без срезания углов, LOS, string
  pulling, nearest_walkable, distance_field) и `ai.rs` (behavior tree +
  blackboard + steering/follow_path), `T-324a/b`.
- **Render PBR-фундамент:** `PbrMaterialParams` + CPU BRDF (GGX/Schlick/
  Smith) + GLSL 120/330 PBR lit-шейдеры, `T-323a`.
- **Audio MIDI:** `midi.rs` (SMF format 0/1, VLQ/running status/meta/sysex,
  TempoMap, MidiTimeline, MidiSequencer loop/seek, note pairs), `T-320a`.
- **GPU/SIMD:** `platform_simd.rs` (SSE2/AVX2 4/8-lane + NEON + scalar
  fallback, bit-exact parity), AVX2 8-lane и SIMD в parallel batch;
  `uses_simd` честный; mask-aware/lazy lowering GA IR (`T-303f/g/h`).
- **Co-op/редактор:** `--session-token`/invite (`host:port#token`) в
  editor CLI/model, invite в панели сессии; кодеки `DockLayout` OGON
  (JSON-мост удалён из editor/model), T-290c/T-302c.
- **Editor UI:** Workspace::Model/DCC, Asset Browser в Assets, адаптивный
  top bar на 7 воркспейсов, RU/EN строки, тесты editor 176.


### 02.01.2027 — волна 2 (Animation workspace, PBR skinned, physics/ragdoll, glTF textures)

- **Animation workspace** (T-319a): 8-й воркспейс «Анимация», панель
  таймлайна/треков/ключей/событий, play/pause/loop/scrub, preview через
  `AnimationPlayer`, сохранение/загрузка клипа строгим OGON
  (`format "3tone.animation.clip"`, schema 1, `@AnimationClip`/`@MotorTrack`/
  `@ScalarTrack`/`@EventMarker`), RU/EN.
- **PBR рендер** (T-323a/b/c): PBR metallic-roughness ядро (CPU BRDF +
  GLSL 120/330), `Material.pbr`, non-skinned и skinned (LBS+DQ) PBR в
  `platform_gl`/headless, честные ошибки при недоступной программе, реальная
  GL-компиляция проверена; исправлен `u_view` во фрагменте.
- **Физика** (T-325a/b): `ConstraintKind::AngularLimit`/`AngularMotor`
  (конус/мотор с ограничением момента, JSON round-trip) и `ragdoll.rs`
  (ragdoll из `SkeletonAsset+Pose`, Hinge+AngularLimit, step_fixed/reset/
  impulses/kinematic root).
- **Материалы** (T-318a): нативный OGON-кодек `MaterialDesc`
  (`3tone.material`, все типы `MaterialValue`/textures, canonical, JSON reject).
- **glTF 2.0** (T-326a/b/c): importer/exporter .gltf/.glb, images/textures/
  samplers/PBR-материалы, embedded PNG data URI/BIN bufferView, round-trip,
  лимиты/typed-ошибки (`gltf.rs` 62 теста).
- **GA-DCC UV** (T-338b1): planar/box/cylindrical/spherical UV-проекции,
  `pack_uv_rects` (детерминированный shelf), `validate_uv_document`.
- **AI/QA/Audio/Locale** (T-324a/b, T-330a, T-320a/b, T-327a): NavGrid A*,
  Behavior Tree+blackboard+steering, Replay/Record OGON, MIDI SMF parser +
  offline-синтез PCM/WAV, plural/format/pseudo-l10n.
- **Editor/Assets** (T-317a/b, T-328a): asset pipeline core + Asset Browser
  UI, CLI `cook` проекта в 3PAK.


### 02.01.2027 — волна 3 (Materials UI, UV bake, ragdoll per-joint, glTF skins/animations)

- **Materials UI** (T-318b): панель Materials в Assets workspace — библиотека
  OGON `assets/materials/*.material.ogon`, PBR-редактирование, texture slots,
  extra-параметры, swatches.
- **UV texture bake** (T-338b2): `dcc_bake.rs` — растрирование UV-треугольников
  в TextureAsset (Constant/Checker/Gradient/FacePalette), padding/dilation,
  PNG helpers, лимиты/typed-ошибки.
- **Ragdoll** (T-325c): `JointRagdollOverride`/`JointShapeOverride`,
  `from_skeleton_with_overrides`, per-joint масса/форма/ось/лимиты/kinematic.
- **glTF 2.0** (T-326d): иерархия/мировые матрицы узлов, skins/IBM,
  animations (LINEAR/STEP → `AnimationClip` Track::Motor), typed-ошибки.


### 02.01.2027 — волна 4 (co-op review UI, AI FollowPath, scenario runtime)

- **Co-op review UI** (T-290b): аудит/история сессии (bounded), ревью-
  комментарии с OGON `saves/review.ogon` (`3tone.coop.review`), секции
  session modal, RU/EN.
- **AI** (T-324c): `AiValue::Path`, BT-узел `FollowPath` (steering по пути из
  blackboard, Running/Success/Failure, лимиты/валидация).
- **Scenario runtime** (T-332a): `StoryRuntime` — сцены/цели/переменные/
  события/диалоги через DialogueSession, транзакционность, OGON state
  `3tone.story.runtime_state`.


### 02.01.2027 — волна 5 (DCC UV/bake UI, glTF animation export/cubic, PBR GL check)

- **DCC UV/bake UI** (T-338b3): UV-проекции/validate/pack, запекание
  процедурных текстур в PNG (`assets/textures/`) из DCC-панели.
- **glTF 2.0** (T-326e): экспорт nodes/skins/animations (.gltf/.glb),
  CUBICSPLINE Hermite→`AnimationClip`.
- **PBR GL check** (T-323d): CLI `pbr-render-check` проверяет реальный
  рендер PBR и skinned PBR на OpenGL.


### 02.01.2027 — волна 6 (Story runtime UI, script/plugin runtime, AI perception/utility, DCC rig core)

- **Story runtime preview** (T-332b): Play-режим в Story workspace поверх
  `StoryRuntime`, состояние/цели/переменные/диалоги/OGON.
- **Script/plugin runtime** (T-331a): OGON manifest `3tone.plugin.manifest`,
  `ScriptRuntime` sandbox DSL handlers с лимитами/capabilities, OGON bundle.
- **AI** (T-324d): Perception (range/FOV/LOS/memory) и Utility AI.
- **DCC rig core** (T-338c1): `DccRig` auto_bind/from_explicit и деформация
  позой (LBS/DQS) для превью без мутации bind-меша.


### 02.01.2027 — волна 7 (DCC rig UI, glTF sparse/morph, replay CLI)

- **DCC rig UI** (T-338c2): привязка скелета/повороты суставов/LBS-DQS/
  деформированный wireframe в DCC-панели.
- **glTF 2.0** (T-326f): sparse accessors и morph targets (import/export/
  round-trip).
- **QA** (T-330b): CLI `replay-inspect`/`replay-verify`.


### 02.01.2027 — волна 8 (Animation timeline, DCC rig OGON/IK, ragdoll OGON state)

- **Animation workspace** (T-319b): клик/drag scrub, выбор ключей/событий,
  дублирование/интерполяция/навигация.
- **GA-DCC** (T-338c3): OGON-кодек `DccRig` и IK-помощник (`solve_ik_pose`).
- **Physics** (T-325e): OGON config/state ragdoll + snapshot/restore.

## 0.5.0

### Added

- Zero-dependency core crate (`rust-version = "1.70"`) with hand-written strict JSON
  reader/writer, typed graph runtime, node factory, conversion registry, executor with
  reusable kernels and bounded-worker parallel DAG evaluation.
- Column-major 3D math, quaternions, camera projection/view matrices, scene/object model,
  input state, UI layout controls, and the Doodle Jump sample simulation.
- Graph baking: subgraph dependency collection, execution to texture/mesh assets,
  persistence, `AssetNode` replacement/rewiring, and cleanup of unreferenced nodes.
- Audio layer: validated PCM buffers, audio backend/device contracts, WAV import/export,
  sine/noise sources, gain, mixing, constant-power panning, per-channel biquads with
  allocation-free block processing, and 3D spatialization (distance/rear attenuation and
  constant-power stereo panning).
- Linear audio processing graph (`audio_graph.rs`): ordered `AudioProcessor` stages,
  graph-level prepare/reset/process contracts, allocation-free `process_block`, and
  offline rendering to `AudioAsset` or float32 WAV; `SpatialProcessor` adapts 3D
  spatialization to the same processor contract for stereo and mono outputs.
- Audio IO processors (`audio_nodes.rs`): `AudioClipSource` plays an `AudioAsset`/WAV
  clip with one-time prepare-time channel conversion and linear resampling,
  allocation-free playback, looping, seeking, end-of-clip silence, and reset;
  `MixerProcessor` sums multiple prepared sources with per-source gains using a
  preallocated scratch buffer and no callback-time allocation.
- Audio presets (`audio_graph.rs`): `AudioStage`/`AudioSourceStage`/
  `AudioMixerSource`/`AudioPreset` with strict versioned JSON (`schema_version: 1`),
  file I/O, validation, and `AudioPreset::build()` into a prepared `AudioGraph`
  (Sine/WhiteNoise/Gain/Panner/Biquad/Spatial/Clip/Mixer).
- CLI asset pipeline: `import-texture`, `import-mesh`, `pack`, and
  `inspect-pack` commands built on `image.rs`, OBJ import, and `3PAK`; audio
  preset commands `render-audio <preset> <out.wav> <seconds>` and
  `validate-audio-preset <preset>`.
- Core graph to audio graph bridge (`audio_bridge.rs`): `build_audio_graph`
  translates linear `"audio"`-port chains of `AudioSine`, `AudioWhiteNoise`,
  `AudioClip`, `AudioGain`, `AudioPanner`, `AudioBiquad`, `AudioSpatial`, and
  `AudioMixer` nodes (source-only inputs ordered by port with `gainN` parameters)
  into a prepared `AudioGraph` with strict parameter and topology validation.
- Versioned scene persistence (`game.rs`): `Scene::to_json` / `Scene::from_json`
  with deterministic schema 1, transactional loading, ID/next_id validation, finite
  transform checks, and strict rejection of unknown or missing fields.
- Content graph kernels (`nodes.rs`): deterministic `CheckerTexture` generator,
  `TextTexture` node using `Font::render_text` with cached parsed fonts, and
  `AssetNode` import types `"image"` (PNG/BMP/TGA) and `"obj"` (Wavefront OBJ).
- AssetManager pipeline (`assets.rs`): ordered canonical search paths,
  `resolve_path`, format-sniffing `load_texture_auto`/`load_mesh_auto`, shared
  canonical cache across all loaders with race-safe insertion, cache
  inspection/eviction/clear, and `AssetError::InvalidSearchPath`.
- Versioned asset pack archive (`pack.rs`): deterministic `3PAK` v1 writer/reader
  with sorted entries, CRC-32 payload verification, typed texture/mesh/blob entries,
  limits, and file I/O (`PackWriter`/`PackReader`); public
  `TextureAsset::to_bytes/from_bytes` and `MeshAsset::to_bytes/from_bytes`.
- Dependency-free TrueType font support (`font.rs`): sfnt table parsing (head,
  hhea, maxp, hmtx, cmap 4/12, loca, glyf), simple and composite glyph outlines,
  quadratic contour flattening, deterministic 4x4 supersampled non-zero-winding
  rasterization to `GlyphBitmap` coverage masks, RGBA expansion, and single-line
  `render_text` textures.
- Command buffer validation (`render.rs`): `push` rejects non-finite camera/model
  matrices, non-finite clear colours, and clear depths outside `0..=1`.
- PNG decoder fix (`image.rs`): dynamic Huffman canonical code construction no
  longer counts unused symbols, enabling real-world 8-bit PNGs; regression test
  with a dynamic DEFLATE block.
- Render-scene recording (`render.rs`): `RenderScene::validate` and
  `RenderScene::record` with transactional validation of transforms, clear
  colour/depth, mesh index counts, and camera/clear/draw command emission;
  single-page `Font::build_atlas` shelf-packing glyph coverage into RGBA8
  textures with metrics.
- OpenGL shader path (`platform_gl.rs`): proc-loaded GL 2.0 shader entry points
  compile/link the standard GLSL 120 material programs and draw indexed meshes
  through client vertex arrays and uniforms, transparently falling back to the
  fixed-function pipeline when shaders are unavailable.
- PNG low bit-depth support (`image.rs`): 1/2/4/8-bit indexed and grayscale PNGs
  with packed samples, PNG filters for sub-byte pixels, grayscale scaling, and
  palette/tRNS handling.
- Dialogue UI panel (`ui_dialogue.rs`, T-065b): reusable Russian-ready
  dialogue panel over `Ui`/`UiDrawList` with wrapped text, portrait initial,
  choices/disabled/hover/selection, keyboard/mouse navigation, cached layout,
  transactional session actions and headless tests.
- Russian localization and native Cyrillic (LOC-001a): editor UI fully
  Russian by default (EN toggle, project language field), Russian 5x7
  Cyrillic fallback glyphs, localized arena demo UI, Cyrillic TTF shaping/
  kerning/layout tests, Cyrillic UTF-8 path save/load/content tests.
- Russian localization layer (`locale.rs`, `ui_dialogue.rs`, `main.rs`,
  LOC-001b): `Locale` (`Ru` default, optional `En`), `DialogueStrings`,
  `DialogueUiConfig::for_locale`, Russian dialogue hints/errors and Russian
  CLI help/usage/messages including `--help`.
- Particle rendering (`shader.rs`, `render.rs`, `platform_gl.rs`, `headless.rs`,
  T-063b): `particle_billboard_shader` (textured soft sprite / untextured
  soft disc), `DrawCommand::DrawParticles`, preallocated particle batch
  upload/update, additive/alpha blending with depth-test/no-write, GL and
  headless validation and tests.
- Isometric RPG world core (`iso_world.rs`, T-066a, Arena Agent + fixes):
  `TileMap`/doors, grid/world and isometric projection, deterministic A*
  pathfinding, `IsoWorld`/entities, character movement with radius
  collision/sliding/substeps and GA facing motors, interaction queries for
  NPC/door/item; 62 headless tests.
- Dynamic lighting (`render.rs`, `shader.rs`, `platform_gl.rs`, `headless.rs`,
  T-064): `RenderLighting`/`PointLight` (ambient + directional + up to 8
  point lights with quadratic range falloff) and `DrawCommand::SetLighting`;
  lit and skinned-lit GLSL 120 shaders updated with world position and point
  light uniforms; GL and headless backends; default rendering unchanged.
- Universal editor (`examples/editor`, EDITOR-001): runnable native GUI
  (`cargo run --example editor`) with dock panels (3D Viewport, Node Graph,
  Inspector, Console, Content Browser, Profiler), real graph execution,
  node graph drawing helpers (`NodeEditor::build_draw_list`) and JSON
  project save/load.
- Particle system (`particles.rs`, T-063, Arena Agent): deterministic
  SplitMix64 RNG, preallocated `ParticleSystem` with allocation-free
  `update`, GA emitter pose (`Motor::apply_point`/`transform_direction`),
  gravity/drag integration, lifecycle/size/color/rotation curves, burst/rate
  emission, render-instance fill helper, typed limits/errors and 22 tests.
- Dialogue system (`dialogue.rs`, T-065): strict JSON schema via own
  `json.rs`, `DialogueGraph`/`DialogueSession`/`DialogueState` with
  conditions (`flag`/`not`/`all`/`any`/`var_compare`/`has_item`), effects
  (`set_flag`/`set_var`/`add_var`/`give_item`/`take_item`/`emit_event`),
  cached `DialogueView`, transactional transitions, events and headless tests.
- FBX hierarchy and global settings (`fbx.rs`, T-062c): `FbxGlobalSettings`/
  `FbxAxisSystem` (units, axes, time spans), `FbxRotationOrder` +
  `euler_degrees_to_motor` (6 Euler orders on GA motors), `FbxTransform`/
  `FbxModel`/`FbxHierarchy` with cycle detection and `local_rigid_motor`,
  `parse_fbx_global_settings`/`parse_fbx_hierarchy`, typed errors.
- FBX skinning extraction (`fbx.rs`, T-062d): `parse_fbx_skinning` with
  `FbxSkin`/`FbxCluster`/`FbxSkinningType`/`FbxLinkMode` (weights per
  control point, bind matrices, link mode, OO connections), and
  `FbxMesh::control_point_indices` mapping output vertices back to control
  points across UV/normal splits and fans.
- FBX materials and embedded textures (`fbx.rs`, T-062b): `FbxMaterial`,
  `FbxMaterialTexture`, zero-copy `FbxBlobRef`/`blob_bytes`,
  `parse_fbx_materials` with Material/Texture/Video/Content parsing,
  OP/OO connections, sanitization/limits and real `cat.fbx` verification.
- GPU LBS skinning (`shader.rs`, `render.rs`, `platform_gl.rs`, `headless.rs`,
  T-074): GLSL 120 skinned lit shaders with `u_bone[64]`/`a_joints`/
  `a_weights`, `DrawCommand::DrawSkinned`, skinned mesh/palette upload and
  transactional update, model-space skinning with no per-draw allocations,
  headless validation and native forwarding (win32/x11/native context).
- Animation clips and playback (`animation.rs`, T-073): validated
  `AnimationClip` with Motor/Scalar tracks and event markers, Step/Linear/
  Slerp/Nlerp sampling, Clamp/Loop/PingPong time normalization, stateless
  sampling and cursor-cached `AnimationPlayer` (fixed-step, pause, speed,
  seek, no allocations in sampling).
- CPU skinning (`skinning.rs`, T-072): canonical top-4 `SkinWeights`,
  `SkinInstance` with preallocated palette/position/normal/tangent buffers,
  deterministic PGA-LBS and PGA-DQS (`Motor::blend`) kernels, tangent
  orthogonalisation, transactional validation and candy-wrapper oracle tests.
- PGA3D skeleton/Pose (`skeleton.rs`, T-071): immutable `SkeletonAsset`
  (topological joints, rest/bind/inverse-bind motors, limits/flags,
  validation), `RestJoint`/`from_rest_pose`, allocation-free `Pose` FK
  (`update_world`/`reset_to_rest`), typed `SkeletonError`.
- PGA3D motor blending (`ga.rs`, T-070): `Motor::project_unit`/
  `normalize_unit` (dual-quaternion Study normalization), `Motor::blend`
  (sign-aligned DQS with reference-motor selection and weight validation),
  and `Motor::nlerp` (explicit GA interpolation without quaternion/matrix path).
- Binary FBX 7.x mesh importer (`fbx.rs`, T-062a): strict binary node/property
  parser (32/64-bit headers, raw/zlib arrays via own inflate, bounded limits),
  `Geometry` meshes with polygons/normals/UV mappings, `Model` transforms and
  `Connections` metadata, GA conversion via `MeshImportOptions`, typed
  `FbxError`; verified on the real 202 MB `cat.fbx` (7400, 1.47M verts).
- Mesh import conventions (`mesh_import.rs`, `assets.rs`, T-061): canonical
  engine coordinates (RH Y-up, meters, top-left UV, CCW), RH/LH and Y/Z-up
  conversion via GA points/planes/motors, unit scale, UV flip, winding
  reversal on handedness change, normals normalization, `MeshAsset::converted`
  and `from_obj_with_options`.
- LZ compression codec (`compress.rs`, T-039a): deterministic lossless `3LZ1`
  block codec (`compress`/`decompress`) with bounded LZ77 matching, strict
  malformed-input validation, overlap copies, limits and typed errors.
- Asset pack loading (`assets.rs`, `pack.rs`, T-034b): `AssetManager` can mount
  3PAK archives, list entries, and load/cache textures/meshes from packs with
  typed errors, unmount eviction and mount limits.
- Execution scheduler (`execution.rs`, T-035a): deterministic frame scheduler
  over `Executor` with FixedStep accumulator/cap/dropped, FrameBarrier parallel
  workers and Adaptive deterministic worker selection, plus graph/output
  guards and typed errors.
- Typed material descriptions (`shader.rs`, `material.rs`, T-058a): typed
  shader reflection (`ShaderUniformKind`/`uniform_types`, conflict errors),
  `MaterialDesc` with validated named scalar/vector/matrix parameters and
  sampler texture slots, `validate_against(reflection)` and strict schema-1
  JSON round-trip.
- Dock UI (`ui_dock.rs`, `ui_dock_ui.rs`, UI-053b): splitter handles/resize/leaf
  hit-test, dock draw list (leaves/tabs/close/splitters/floating/preview),
  pointer interactions for resize/activate/close/move-tab/float/dock/floating
  drag with typed errors and headless rendering tests.
- Node editor view (`ui_node_editor.rs`, UI-057): headless graph canvas with
  typed ports/links (type/duplicate/self/cycle checks), pan/zoom camera via
  `GaUiTransform`, screen-space hit-testing, node drag, marquee selection,
  link drag and minimap.
- HUD animation/bindings (`ui_hud_anim.rs`, UI-056): deterministic
  `HudAnimator` (eased tweens, sequences, fixed-step springs, pause/resume),
  `HudData`/`HudBinder` text/visibility bindings and motion applied to
  placements.
- Retained HUD tree (`ui_hud.rs`, UI-055): generational `HudNodeId` arena,
  typed node components, anchor/flex layout, z-ordered hit-testing,
  draw-list backgrounds/borders and strict schema-1 JSON persistence.
- Win32 exact client size (`platform_win32.rs`): window is created with
  `AdjustWindowRectEx` outer dimensions and `GetClientRect` client size so
  viewport/UI hit-testing match the requested logical client size (e.g.
  1100×720).
- Arena demo audio (`examples/arena_demo.rs`, T-060): real-time-safe
  `DemoAudio` processor synthesizing ambient pad and UI/game event voices
  via lock-free `SharedAudio` atomics, wired to `create_audio_output` with
  graceful no-device fallback and headless processor tests.
- Playable arena example (`examples/arena_demo.rs`, DEMO-002b): native 3D
  arena demo with main menu, controls panel, HUD, pause/result screens,
  procedural lit meshes/textures, third-person camera, GA motor poses and UI
  rendered through `ui_immediate`/`ui_text`/`Renderer::submit_ui` (with
  software fallback).
- Arena demo logic (`arena_demo.rs`, DEMO-002a): deterministic 3D arena
  collection/dodge gameplay state on GA points/motors (player movement/boost/
  bounds, orb collection and LCG respawn, bouncing hazards, lives/cooldown,
  timer, win/lose, error validation, headless tests).
- UI GL rendering (`render.rs`, `native.rs`, `platform_gl.rs`, Win32/X11
  wrappers): `Renderer::submit_ui` draws `UiDrawList` with a GLSL 120 UI
  shader, premultiplied alpha blending, scissor clipping, temporary glyph
  atlases and strict batch order, restoring GL state after use.
- Dock layout model (`ui_dock.rs`): binary split tree with tabs and stable
  `PanelId`s, floating panels, open/close/split/move/float/dock operations,
  deterministic layout, min-size/limit invariants and strict schema-1 JSON.
- UI text in draw lists (`ui_text.rs`): `push_shaped_text`/`shape_and_draw_text`/
  `draw_text` emit `UiShader::Text` quads with DPI/origin and register the
  glyph atlas in `TextureRequests` (conflict-checked, atomic preflight).
- Immediate-mode UI (`ui_immediate.rs`): `Ui` context over `ui_core` with
  `Button`/`Checkbox`/`Slider` widgets, `Response`/`ResponseFlags`, hover/
  press/click/focus/Tab/Enter/Space, slider drag capture, disabled states,
  theme-driven draw-list output and DPI scaling.
- Headless UI software renderer (`ui_render.rs`): `UiSurface` RGBA8,
  `render_draw_list`/`render_to_texture` with premultiplied-alpha blending,
  scissor clipping, glyph atlas bilinear sampling, strict batch order and
  typed errors.
- UI core (`ui_core.rs`): shared UI foundation — deterministic IDs, input
  events/state, retained memory with checkpoint/rollback, geometry/color/
  themes with strict JSON, draw list with ordered adjacent batching, clip
  stack, texture requests, side effects, layer/modal input router and limits.
- GA graph values/kernels (`runtime.rs`, `nodes.rs`): `Value::GaValue` with
  schema-1 JSON round-trip, `Value::GaField` shared handle (inline JSON
  rejected), kernels `GaFieldSample`, `GaValueFromPga3d`, `GaValueToPga3d`,
  `GaFieldRole`.
- GA UI geometry adapter (`ui_ga.rs`): GA points/rects/transforms
  (Motor rigid T*R + documented axial dilation S), GA clip point containment
  and boundary corners for pixel-space draw lists (T-053).
- GA animation tracks (`ga_animation.rs`): easing curves, validated motor
  keyframes, deterministic `MotorTrack::sample` via `Motor::slerp` with
  clamping, limits and typed errors.
- GA values/fields/operators (`ga_field.rs`): `DomainRole`, `GaValue` with
  strict schema-1 JSON, `GaField` dense 3D PGA3D grid (limits, validated
  geometry, nearest/trilinear allocation-free sampling with edge clamp),
  object-safe `GaOperator` and `MotorOperator` role-remapping sandwich.
- Spatial Doppler (`spatial.rs`): `Spatializer` speed of sound, Doppler
  enable flag, listener/source velocities and GA-based `doppler_factor()` with
  analytic sign convention, clamping and typed errors; `SpatialProcessor`
  delegation (audio processing remains gain-only and allocation-free).
- UI glyph quads (`ui_text.rs`): `TextShaper` facade and `BasicTextShaper`
  shaping `Font`/`layout_text`/`FontAtlas` into logical-pixel glyph quads with
  normalized UVs, RGBA color, DPI-aware raster size, wrapping/kerning, typed
  errors and limits (Latin/Cyrillic now, complex shaping later via facade).
- GA geometric lighting PoC (`ga_lighting.rs`): deterministic CPU "light ×
  geometry/material" operator — GA triangle planes/normals, point/directional
  lights, Lambert diffuse and Blinn-Phong specular via geometric products,
  GA-plane/barycentric shadow rays with bias, material/ambient/emissive,
  HDR overflow checks, limits and typed `LightError`.
- Font kerning (`font.rs`, `ui.rs`): TrueType `kern` v0 format-0 horizontal
  parser (optional table, validated limits/errors), `Font::kerning`/
  `kerning_scaled`, and kerning-aware `Font::render_text`/`ui::layout_text`
  (positions, width, wrapping/reflow).
- GA geometric acoustics PoC (`ga_acoustics.rs`): cross-domain "sound × space
  mesh" operator built on `Pga3d` — triangle planes via GA wedge/dual,
  plane sandwich reflection, image-source multi-bounce tracing, occlusion/
  transmission/absorption materials, deterministic limits/diagnostics and
  typed errors.
- GA mesh transforms (`assets.rs`): `MeshAsset::transformed(&Motor)`,
  `transformed_in_place`, `translate`/`rotate` helpers transforming positions
  as points and normals as translation-invariant directions via `Motor`,
  with normalization/validation and `AssetError::Ga(GaError)`.
- Mesh v3 and lighting (`assets.rs`, `shader.rs`, `platform_gl.rs`): optional
  per-vertex normals with `3MSH` v3 encoding and v2 decoding, OBJ `vn` support,
  GLSL 120 lit shader variants (`standard_material_shader_lit`) with Lambert
  light uniforms, and a best-effort GL lit draw path with fallback.
- GA renderables (`render.rs`, `headless.rs`): `Renderable.transform` is a
  `Motor` pose, converted to a GPU `Mat4` only at `RenderScene::record`/
  `record_scene` boundaries with typed validation (`TransformError`/
  `RenderSceneError::InvalidTransform`) and transactional command recording.
- GA camera (`render.rs`): `Camera` stores its pose as a `Motor` (camera-to-world)
  with cached view/projection boundary matrices, `pose()`/`set_pose()`,
  GA-driven `look_at` equivalent to the reference view matrix, and transactional
  pose validation.
- GA spatial audio (`spatial.rs`): `SpatialListener`/`Spatializer` store `Motor`
  poses; position/orientation/direction/gains computed through GA operations
  with unchanged distance/rear/constant-power coefficients; new pose setters/
  getters and processor delegates.
- GA boundary semantics (`ga.rs`, `math.rs`): explicit point/direction/plane
  conversions, `Motor::transform_direction` via ideal points (translation
  invariant), `Pga3d` array/Vector3 helpers, equivalence tests for
  Motor↔Quaternion/Matrix4, and `math.rs` documented as the boundary/
  compatibility layer (ADR-011).
- GA graph integration (`runtime.rs`, `nodes.rs`): `Value::Pga3d` / `Value::Motor`
  with strict tagged JSON serialization (16 finite coefficients), and core
  kernels `ConstantMultivectorPGA`, `GeometricProductPGA`, `WedgePGA`,
  `LeftContractionPGA`, `ReversePGA`, `GradePGA`, `NormalizePGA`,
  `ConstructMotorPGA`, `VersorTransformPGA`, `SlerpPGA`, `TransformPointPGA`,
  `ExtractPointPGA`.
- Geometric Algebra core (`ga.rs`): dependency-free allocation-free `Pga3d`
  (16 coefficients), generated blade product rules for `Ga10`/`Ga11`/`Cga3d`,
  geometric product, wedge, left contraction, reverse/involute/conjugate,
  grade extraction, norm/normalize, `Motor` (translation/rotation/from
  axis-angle/compose/inverse/matrix/quaternion/slerp/sandwich), PGA point/
  vector/plane conversions, typed `GaError` validation, and 15 algebraic tests.
- Shader source layer (`shader.rs`): GLSL 110/120 validation,
  `ShaderProgram::reflect`, deterministic `ShaderLibrary`, and standard material
  program generation (`standard_material_shader`) matching the vertex/UV/albedo/
  texture contract.
- Procedural `NoiseTexture` graph kernel (deterministic seeded value-noise/fBm)
  and CLI `unpack <pack.3pak> <dir>` with path-traversal protection.
- UI text layout (`ui.rs`): `layout_text` with explicit lines and word wrapping at
  spaces, `TextLayout`/`TextGlyph` metrics, and `render_text_layout` into a
  transparent RGBA8 texture using the font rasterizer; CLI `export-texture`
  writes deterministic PNG files.
- Dependency-free image import (`image.rs`): strict PNG decoder with local
  zlib/INFLATE (stored, fixed, dynamic Huffman), CRC-32/Adler-32 validation, PNG
  filters 0-4, palette/tRNS and 8-bit color types; BMP 24/32-bit and TGA
  uncompressed/RLE (true-color and grayscale) decoders; `AssetManager::load_texture_image`
  converts imported images to cached `TextureAsset` RGBA8 data.
- Assets and resources: versioned mesh v2 (with per-vertex UVs) and RGBA8 texture
  formats, typed concurrent caches, filesystem persistence, and generational handles.
- Renderer contracts: owned command buffer, render scenes, materials, texture sampling,
  camera/model transforms, resource upload/release, and offscreen render targets
  (`Renderer::upload_render_target`, `DrawCommand::SetRenderTarget`) with framebuffer
  completeness validation.
- Cross-platform `platform` contracts (`Window`, `GraphicsContext`, `AudioOutput`,
  `Platform`) with real backends:
  - Windows: Win32 window/message input, WGL/OpenGL context, WASAPI shared-mode output.
  - Linux: X11 window/events, GLX/OpenGL context, ALSA PCM output.
  - Shared fixed-function OpenGL renderer (`platform_gl.rs`) with RGBA8 textures, depth
    testing, `glReadPixels` readback, and FBO offscreen targets.
  - Buildable stub on targets without a native adapter.
- Native host (`NativeHost`, `SceneApp`) integrating platform window/graphics/audio with
  the portable game loop, including cleanup of GPU resources on loop errors.
- Headless platform: recording software renderer, scripted virtual host, offline null
  audio device with sample-exact capture, and validated key bindings.
- Allocation-free profiling: ring-buffer frame phase timings and lock-free audio
  callback statistics exposed through `AudioOutput::stats`.
- CLI commands: `--version`, `validate-graph`, `run-graph`, `native-smoke`,
  `native-smoke-no-audio`, `native-profile`, `headless-smoke`,
  `headless-smoke-no-audio`, `headless-profile`, and `native-render-check`.
- CI workflow with Windows/Linux/macOS gate matrix, Linux Xvfb/Mesa native smoke and
  render check, and a dedicated MSRV 1.70 check job.
- Documentation: `README.md` build/run instructions, `RUST_MIGRATION.md` plan and release
  gates, and `THIRD_PARTY.md` dependency/license inventory.

### Verification

- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and
  `cargo test --all-targets` pass on Windows and Linux (WSL Ubuntu).
- `cargo +1.70.0 check --all-targets` passes on both platforms.
- Native smoke and render/offscreen pixel checks run on Windows (Win32/WGL/WASAPI) and
  Linux under Xvfb with Mesa software GL and ALSA null device.
