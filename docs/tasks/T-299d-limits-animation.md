# T-299d — LIMITS-ANIM: animation/animation_controller/ga_animation (free `cheapseek/beam-contributor`)

Причина: `docs/LIMITS_AUDIT.md` §1: `animation.rs` tracks 1024/keys 65k,
`animation_controller.rs` states 64/transitions 256/layers 8/params 32/
sockets 16/NLA 256, `ga_animation.rs` 4096 ключей — тесно для персонажей
и анимационных контроллеров.

## Ограничения
- Файлы (только они): `3tone/rust/src/animation.rs`,
  `3tone/rust/src/animation_controller.rs`,
  `3tone/rust/src/ga_animation.rs` (без lib.rs/main/examples/прочих файлов/
  docs/git; другие агенты правят scenario/ga_backend/mesh/fbx/editor).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `animation.rs`: `MAX_TRACKS` 1024 → 4096; `MAX_KEYS_PER_TRACK`
   65_536 → 1_048_576; `MAX_CLIP_NAME_LEN` 128 → 256;
   `MAX_COMPRESSION_SAMPLES` 65_536 → 1_048_576; `MAX_RETARGET_MAPPINGS`
   остаётся `MAX_JOINTS` (256); проверить overflow/checked-арифметику
   размеров буферов (не аллоцировать гигантские массивы в тестах).
2. `animation_controller.rs`: `MAX_STATES` 64 → 512; `MAX_TRANSITIONS`
   256 → 2048; `MAX_LAYERS` 8 → 32; `MAX_BLEND_ENTRIES` 16 → 64;
   `MAX_BOOL_PARAMS`/`MAX_FLOAT_PARAMS` 32 → 128;
   `MAX_TRIGGER_PARAMS` 16 → 64; `MAX_EVENT_BUFFER` 64 → 256;
   `MAX_SOCKETS` 16 → 64; `MAX_NLA_STRIPS` 256 → 1024;
   `MAX_STATE_NAME_LEN`/`MAX_SOCKET_NAME_LEN` 128 → 256.
   Учитывать, что controller использует массивы `[_; MAX_JOINTS]`
   (joints уже 256) — не увеличивать их; новые лимиты не должны ломать
   стек/производительность.
3. `ga_animation.rs`: `MAX_KEYFRAMES` 4096 → 65_536.
4. Тесты: обновить старые hardcoded граничные тесты на символические
   константы/новые границы; добавить проверки ровно max/max+1 для новых
   лимитов без гигантских аллокаций (валидация/минимальные структуры;
   где нужно создать много состояний/треков — умеренный размер или
   проверка валидации констант/границ); сохранить существующие
   функциональные тесты/детерминизм; benchmark-smoke без `Instant`.
5. Проверки: `cargo test --lib animation::`, `animation_controller::`,
   `ga_animation::`, `cargo check`, `cargo clippy --all-targets -- -D
   warnings` (0 ошибок в ваших файлах; внешние игнорируй/сообщи),
   `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без мусора/отчётов
   в repo.
