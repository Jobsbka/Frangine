# T-297a — LIMITS-ENV: поднять artistic-лимиты окружения/локации (free `cheapseek/iceman-contributor-free`)

Причина: `docs/LIMITS_AUDIT.md` §2: художественные диапазоны
`environment_kit.rs`/`native_scene.rs` слишком тесные (scale 0.2..8, glow
4, terrain res 128/size 256, texture 256, objects 1024, particles 128 и
т.д.). Нужно поднять разумные дефолты (без потери safety-валидации и
производительности), затем отдельно — `ProjectLimits` (T-297b).

## Ограничения
- Файлы (только они): `3tone/rust/src/environment_kit.rs`,
  `3tone/rust/src/native_scene.rs` (без examples/editor, lib.rs, main.rs,
  других rust/src, docs, git — их могут править другие агенты).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. Поднять константы (единые для environment_kit/native_scene, проверить
   ссылки/тесты/дефолты):
   - `MAX_KIT_OBJECTS`: 1024 → 16_384;
   - `MAX_KIT_LIGHTS`: 64 → 256; `MAX_NATIVE_PARTICLES`/`MAX_KIT_PARTICLES`:
     128 → 1024;
   - `MAX_WATER_BASINS`: 16 → 64; `MAX_DYNAMIC_MODULES`: 96 → 512;
     `MAX_DYNAMIC_SLOTS`: 24 → 128;
   - `MIN_PARAMS_SCALE`/`MAX_PARAMS_SCALE`: 0.2..8.0 → **0.01..1000.0**;
     `MAX_PARAMS_GLOW`: 4.0 → 64.0;
   - `MIN_TEXTURE_SIZE`/`MAX_TEXTURE_SIZE`: 8..256 → 8..2048;
     `MAX_SUBDIVISIONS`: 64 → 256;
   - террейн: resolution 4..128 → 4..1024; size 2..256 → 2..16_384;
     height scale 32 → 1024; terraces 12 → 64; paths 8 → 32; biomes 16 → 64;
   - sky: stars 4096 → 16_384; dome radius 8..512 → 1..16_384; moon size
     0.01..0.6 → 0.001..8.0;
   - reflection resolution 64..2048 → 64..4096;
   - `MAX_ID_CHARS` 96 → 128; `MAX_MODULE_VERTICES` 65_536 → 262_144,
     `MAX_MODULE_INDICES` 196_608 → 786_432; `MAX_KIT_TOTAL_VERTICES`
     1.5M → 4M, `MAX_KIT_TOTAL_INDICES` 4.5M → 12M (если тесты/память
     позволяют; иначе меньше и сообщи);
   - `native_scene::MAX_SCENE_MATERIALS` 128 → 1024; `MAX_SCENE_NAME_CHARS`
     128 → 256; JSON/OGON safety-лимиты не ослаблять без нужды (JSON 4MB
     можно 16MB, глубина/узлы safety).
2. Проверить генерацию/валидацию: новые диапазоны не ломают
   environment presets/масштабы/тесты; все значения по-прежнему обязаны
   быть finite/в диапазоне, ошибки typed RU.
3. Обновить тесты, которые проверяют старые границы (limit+1 теперь новое
   значение; не делать огромных аллокаций в тестах — используйте
   минимальные проверки/валидацию без материализации 16k сложных
   объектов, где возможно; для объектов/партиклов можно проверить
   границы валидацией конфигурации). Добавить тесты: новые границы
   (ровно min/max проходят, за границей — ошибка), генерация локации с
   новыми scale/terrain параметрами, round-trip OGON/JSON с новыми
   значениями (если применимо), детерминизм, benchmark-smoke без
   `Instant`.
4. Проверки: `cargo test --lib environment_kit::`, `native_scene::`,
   `cargo check`, `cargo clippy --all-targets -- -D warnings` (0 ошибок в
   ваших файлах; внешние игнорируй/сообщи; параллельно T-293 правит
   collab.rs/location_ops.rs), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без
   мусора/отчётов в repo.
