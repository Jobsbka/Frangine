# T-296b — LIMITS-RIG-INFLUENCES: путь influences 4→8 (skinning/native/FBX/GPU) (paid DeepSeek)

Контекст: `LIMITS_AUDIT.md` §1: `skinning.rs MAX_INFLUENCES=4`, тогда как
редактор (`examples/editor/rigging.rs`) обещает 8 влияний; GPU-шейдер
(`shader.rs`, GLSL 120/330) и vertex format (`render.rs`, `platform_gl.rs`,
`headless.rs`) рассчитаны на 4 (`a_joints`/`a_weights` vec4). Нужно
согласованно поддержать до 8 влияний на всех слоях с обратной
совместимостью для 4-влияниевых мешей/ассетов и typed лимитами.

## Ограничения
- Файлы (только они): `3tone/rust/src/skinning.rs`,
  `3tone/rust/src/native_asset.rs`, `3tone/rust/src/fbx_rig.rs`,
  `3tone/rust/src/fbx.rs` (только если маппинг влияний),
  `3tone/rust/src/shader.rs`, `3tone/rust/src/platform_gl.rs`,
  `3tone/rust/src/headless.rs`, `3tone/rust/src/render.rs`,
  `3tone/rust/src/asset_lint.rs` (только если линт/формат),
  `3tone/examples/editor/rigging.rs` (только константы/адаптация, без
  app/model/lang/main/story — T-294c активен там). Без collab/net_sim/
  editor model/app/lang/main/story/docs/git.
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe` (FFI/unsafe только
  существующий platform_gl).

## Задача
1. **Данные/CPU**: `skinning.rs`: поднять/сделать конфигурируемым лимит
   влияний до 8 (`MAX_INFLUENCES=8`, `SkinWeights` с 8 слотами или
   vec4×2 layout с обратной совместимостью чтения 4-влияниевых данных;
   `MAX_RAW_INFLUENCES` сохранить/поднять по смыслу; LBS и DQS считают
   8 влияний, детерминизм, zero-alloc hot path в пределах preallocated).
   Сохранить поведение для <=4 влияний (существующие тесты/параметры).
2. **Форматы/импорт**: `native_asset.rs` (OGON/JSON формат весов —
   версия/обратная совместимость: старые 4-влияниевые файлы читаются,
   новые до 8, валидация/лимиты/typed ошибки; `asset_lint` при
   необходимости), `fbx_rig.rs` (top-8 влияний: `max_influences` до 8,
   по умолчанию 8/или конфиг с сохранением существующих тестов на 4 —
   задокументировать; `report.max_influences`), `fbx.rs` если нужно.
3. **GPU/вершины**: `shader.rs` GLSL 120/330 skinning: поддержка 8
   влияний (например два атрибута `a_joints`/`a_weights` + `a_joints2`/
   `a_weights2` vec4, либо эквивалент; reflection/validation/линты;
   старые 4-влияниевые вершины работают с нулевыми вторыми весами);
   `render.rs` (`Vertex`/skin attributes, палитра `u_bone[N]`,
   лимиты), `platform_gl.rs` (VAO/VBO layout, attrib locations, upload),
   `headless.rs` (CPU/headless skinning parity/vertex path).
   Проверить `SKINNED_MAX_JOINTS=64` не ломать; обновить docs-комментарии/
   тесты лимитов (T-296a задокументировал 64); новые лимиты согласованы
   с `skeleton::MAX_JOINTS=256`? (палитра GPU 64 пока остаётся, если
   UBO не вводится — не расширять за рамки задачи).
4. `examples/editor/rigging.rs`: привести константы/конверсию к
   движковому контракту (MAX_INFLUENCES=8 уже есть — проверить, что
   использует движковые типы/лимиты; только точечные правки).
5. Тесты: skinning LBS/DQS 8 влияний vs эталон/оракул, 4-влияниевая
   совместимость; native_asset round-trip 4/8 и отказ >8/битых; FBX
   rig top-8; shader validate/reflect; platform_gl/headless/render
   тесты обновить/добавить; все существующие тесты этих модулей
   проходят; benchmark-smoke без Instant; детерминизм. Проверки:
   `cargo test --lib skinning::`, `native_asset::`, `fbx_rig::`,
   `fbx::`, `shader::`, `platform_gl::`, `headless::`, `render::`,
   `asset_lint::`, `cargo test --example editor`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние T-294c/T-088/T-078 игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc
   --no-deps`, rustfmt. Отчёт по Agents.md с результатами/test counts/
   рисками; без мусора/отчётов в repo.
