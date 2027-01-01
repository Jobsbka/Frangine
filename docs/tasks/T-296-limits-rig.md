# T-296a — LIMITS-RIG-JOINTS: поднять лимит суставов 64 → 256 (free `cheapseek/beam-contributor`)

Причина: `docs/LIMITS_AUDIT.md` §1: `skeleton::MAX_JOINTS = 64` душит
современные риги (100–300+ суставов), а редактор уже разрешает 256 —
движок и редактор расходятся. Первый шаг — снять лимит суставов (влияния
4/8 — отдельной задачей позже).

## Ограничения
- Файлы (только они): `3tone/rust/src/skeleton.rs`,
  `3tone/rust/src/animation.rs`,
  `3tone/rust/src/animation_controller.rs`,
  `3tone/rust/src/native_asset.rs`,
  `3tone/rust/src/fbx_rig.rs`,
  `3tone/rust/src/ik_chain.rs`, `3tone/rust/src/asset_lint.rs`
  (и только в объёме, нужном для лимита суставов; без `skinning.rs`
  MAX_INFLUENCES, lib.rs, main.rs, examples/editor, docs, git).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. Поднять `skeleton::MAX_JOINTS` с 64 до **256** (единый источник истины).
   Убедиться, что от него автоматически берутся:
   - `native_asset::MAX_NATIVE_JOINTS`,
   - `animation::MAX_RETARGET_MAPPINGS` (и все массивы `[_; MAX_JOINTS]`,
     staged/commit/masks),
   - `animation_controller` (LayerMask/weights/pose/fade_from и т.п.),
   - `fbx_rig` (лимиты/ошибки/сообщения/док-комментарии «64» → «256»),
   - `ik_chain` (если ограничивает 64 — согласовать с MAX_JOINTS),
   - `asset_lint`/документация/ошибки.
   Проверить размеры массивов/стек (не создавать гигантские стековые
   копии; где нужно — `Vec`/`Box` с лимитом или аккуратные фиксированные
   массивы 256) и производительность; `Motor`/`Pose` структуры — как
   сейчас; не ломать публичные API/JSON-схемы (версии/форматы должны
   читать старые скелеты с ≤64 суставами без миграции; новые — до 256).
2. Обновить существующие тесты, которые ожидают `MAX_JOINTS`/64
   (ошибки limit, fbx_rig 64, animation controller mask, asset_lint
   max_joints и т.п.); добавить тест: скелет/анимация/контроллер/asset с
   >64 и ровно 256 суставами проходят (если разумно по памяти), 257 —
   typed ошибка с limit=256; JSON/native round-trip с 200+ суставами;
   детерминизм; benchmark-smoke без `Instant`.
3. Проверки: `cargo test --lib skeleton::`, `animation::`,
   `animation_controller::`, `native_asset::`, `fbx_rig::`, `ik_chain::`,
   `asset_lint::`, `cargo test --lib`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние игнорируй/сообщи; помни, параллельно T-293 правит collab.rs/
   location_ops.rs, а T-288 может начать examples/editor), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc --no-deps`,
   rustfmt по своим файлам. Отчёт по Agents.md; без мусора/отчётов в repo.
