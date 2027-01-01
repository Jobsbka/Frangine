# T-300c — LIMITS-RENDER-BOX: убрать clippy `large_enum_variant` для `DrawCommand::SetLighting` (paid DeepSeek)

Причина: после T-300b (`MAX_RENDER_POINT_LIGHTS` 8→16) `RenderLighting`
стал тяжёлым, и full `cargo clippy --all-targets -- -D warnings` падает на
`render.rs` (`large_enum_variant`: `DrawCommand::SetLighting(RenderLighting)`).
Это блокирует финальные гейты волны и пуш LAN-сборки.

## Ограничения
- Файлы (только они): `3tone/rust/src/render.rs`,
  `3tone/rust/src/headless.rs`, `3tone/rust/src/platform_gl.rs`,
  `3tone/rust/src/environment_kit.rs` (если реально нужно),
  `3tone/examples/lan_demo/render_scene.rs`,
  `3tone/examples/iso_rpg/render_scene.rs`,
  `3tone/examples/editor/location_scene.rs`,
  `3tone/examples/editor/app.rs` (только места `DrawCommand::SetLighting`).
  Без main.rs (T-304b3), lib.rs/cga_gpu (T-312), ga_backend (T-303c),
  platform_net/shader/morph (T-307), platform_cuda, examples/3d, docs/git.
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`.

## Задача
1. Убрать `large_enum_variant` без `#[allow]` и без изменения поведения
   рендера: сделать payload `DrawCommand::SetLighting` компактным
   (например `Box<RenderLighting>` или иная индирекция по согласованию с
   контрактом; публичный API — по решению задачи, допустимо сменить
   вариант на `SetLighting(Box<RenderLighting>)` и обновить все
   конструкторы/паттерны в разрешённых файлах и тестах).
   - Real-time контракт: `DrawCommand` — данные командного буфера (не
     аудио-колбэк); аллокация при построении команды допустима, но
     документируй; в горячем цикле рендера без новых аллокаций (при
     обработке команды — только чтение).
   - Валидация `SetLighting` в `render.rs`/`headless.rs`/`platform_gl.rs`
     сохраняется (те же ошибки/лимиты 16 lights); тесты обновить под
     новый payload (без ослабления проверок).
2. Проверить, что другие `clippy`-замечания в этих файлах не появились
   (например `box_default` и т.п.).
3. Проверки: `cargo test --lib render::`, `headless::`, `platform_gl::`,
   `environment_kit::`; `cargo test --example editor`, `--example iso_rpg`,
   `--example lan_demo` (если временно ломает сборка из-за активных
   T-303c/T-304b3/T-312 — сообщить/повторить); `cargo check`;
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние от активных агентов игнорируй/сообщи); `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`; `cargo doc
   --no-deps`; rustfmt по изменённым файлам. Отчёт по Agents.md с
   фактическими результатами/test counts/рисками; без мусора/отчётов в repo.
