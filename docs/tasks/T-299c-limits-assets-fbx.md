# T-299c — LIMITS-ASSETS: mesh_edit/morph/FBX/native_asset (free `cheapseek/iceman-contributor-free`)

Причина: `docs/LIMITS_AUDIT.md` §4: `mesh_edit.rs` 65k вершин/32 слота
материалов, `morph.rs` 64 цели/100k вершин, `fbx.rs` файл 256 МБ
(`cat.fbx` 202 МБ) /64 меша /64 anim stack/1M ключей, `native_asset.rs`
строки/материалы/сабмеши/текстуры.

## Ограничения
- Файлы (только они): `3tone/rust/src/mesh_edit.rs`,
  `3tone/rust/src/morph.rs`, `3tone/rust/src/fbx.rs`,
  `3tone/rust/src/native_asset.rs` (без lib.rs/main/examples/прочих файлов/
  docs/git; другие агенты правят editor/audio/render/rig/env/collab).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `mesh_edit.rs`: `MAX_EDIT_VERTICES` 65_536 → 1_000_000;
   `MAX_EDIT_FACES` 131_072 → 4_000_000; `MAX_EDIT_EDGES` 262_144 →
   8_000_000; `MAX_FACE_VERTICES` 64 → 256; `MAX_UNDO_HISTORY` 256 → 512;
   `MAX_MATERIAL_SLOTS` 32 → 128; `MAX_MATERIAL_NAME_BYTES` 64 → 128;
   `MAX_MATERIAL_REF_BYTES` 256 → 512; `MAX_BATCH_COMMANDS` 64 → 256;
   `MAX_STABLE_ID` оставить (1M вершин помещаются в u32 IDs; проверить).
2. `morph.rs`: `MAX_MORPH_TARGETS` 64 → 256; `MAX_MORPH_NAME_BYTES`
   64 → 128; `MAX_MORPH_VERTICES` 100_000 → 1_500_000;
   `MAX_SPARSE_DELTAS_PER_TARGET` 100_000 → 1_500_000.
3. `native_asset.rs`: `MAX_NATIVE_ANIMATIONS` 64 → 512;
   `MAX_NATIVE_MATERIALS` 256 → 1024; `MAX_NATIVE_SUBMESHES` 1024 → 4096;
   `MAX_NATIVE_METADATA_ENTRIES` 256 → 1024;
   `MAX_NATIVE_MATERIAL_PARAMETERS` 64 → 256;
   `MAX_NATIVE_MATERIAL_TEXTURES` 32 → 64; `MAX_NATIVE_STRING_LEN`
   128 → 256; `MAX_NATIVE_METADATA_VALUE_LEN` 512 → 2048; vertices/indices/
   joints/limits not ослаблять (joints уже 256 из T-296a; не трогать).
4. `fbx.rs`: `MAX_FBX_FILE_BYTES` 256 MiB → **1 GiB**; `MAX_FBX_MESHES`
   64 → 1024; `MAX_FBX_MATERIALS` 256 → 1024; `MAX_FBX_TEXTURES/VIDEOS`
   1024 → 4096; `MAX_FBX_MODELS` 4096 → 16_384; `MAX_FBX_SKINS` 64 → 256;
   `MAX_FBX_CLUSTERS_PER_SKIN` 256 → 1024; `MAX_FBX_CLUSTER_WEIGHTS`
   1M → 16M; `MAX_FBX_ANIMATION_STACKS` 64 → 512;
   `MAX_FBX_ANIMATION_LAYERS` 16 → 64; `MAX_FBX_ANIMATION_CHANNELS`
   1024 → 8192; `MAX_FBX_ANIMATION_KEYS_PER_CURVE/TOTAL` 1M → 16M;
   `MAX_FBX_BLEND_SHAPES` 64 → 256; `MAX_FBX_BLEND_SHAPE_CHANNELS`
   256 → 1024; `MAX_FBX_BLEND_SHAPE_TARGETS` 256 → 1024;
   `MAX_FBX_NODE_NAME_LEN`/`MAX_FBX_NAME_CHARS`/`MAX_FBX_MESH_NAME_CHARS`/
   `MAX_FBX_MODEL_NAME_CHARS` 128 → 256; `MAX_FBX_NODES` 65_536 → 262_144;
   `MAX_FBX_PROPERTIES` 1M → 4M; `MAX_FBX_BLOB_BYTES` 1MiB → 16MiB;
   `MAX_FBX_ARRAY_BYTES` 128MiB → 512MiB; `MAX_FBX_DEPTH` 64 и
   safety-лимиты не ослаблять; проверить overflow/checked-арифметику.
5. Тесты: обновить старые граничные тесты символически/под новые
   константы; добавить проверки новых границ (ровно max проходит,
   max+1 — typed ошибка с limit) без гигантских аллокаций (для mesh/morph/
   FBX используйте валидацию/заголовки/минимальные структуры, не
   материализуйте 1M+ элементов без необходимости; если тест требует
   границы — разумно/документировано); round-trip/OGON/JSON существующие
   не ломать; детерминизм; benchmark-smoke без `Instant`.
6. Проверки: `cargo test --lib mesh_edit::`, `morph::`, `fbx::`,
   `native_asset::`, `cargo check`, `cargo clippy --all-targets -- -D
   warnings` (0 ошибок в ваших файлах; внешние игнорируй/сообщи; другие
   агенты правят иные модули), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без
   мусора/отчётов в repo.
