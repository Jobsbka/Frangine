# T-333a — VFX-001a: ParticleConfig/ParticleSystem OGON-кодек, пресеты и детерминированный snapshot

Контекст: CJM-скоркарта (`docs/ROLES_CJM_GAPS.md`): VFX/частицы — прореха
(ядро `particles.rs` есть, но нет OGON-сериализации/пресетов/сохранения
состояния; zero-soft-vendor — только собственная система). Нужно
production-ядро VFX-пресетов и снимков в `particles.rs` (zero-deps, лимиты,
typed-ошибки, детерминизм, тесты).

## Файлы (только этот)
- `3tone/rust/src/particles.rs`
Без правок lib.rs/других rust/src (editor — T-327b; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; material.rs — T-318d;
gltf.rs — T-326h; image.rs — T-326i; audio_graph.rs — T-320g; game.rs —
T-321a), docs, git.

## Задача
1. Изучить `particles.rs` (`ParticleConfig`, `ParticleError`, `Particle`,
   `ParticleSystem`, `fill_render_instances`, `emit_burst`/`update`/`reset`,
   лимиты/seed/детерминизм) и `ogon.rs`.
2. OGON-кодек `ParticleConfig` (аддитивно; JSON API не обязателен, но если
   есть — оставить/не ломать; OGON-first):
   - `ParticleConfig::to_ogon_string/from_ogon_string` (+ document версии
     при необходимости) формат `"3tone.vfx.particle_config"`, schema 1,
     canonical/детерминизм, round-trip всех полей (`capacity`, `emit_rate`,
     `burst_count`, `lifetime_range`, `speed_range`, `direction`,
     `cone_angle_degrees`, `position_jitter`, `gravity`, `drag`,
     `size_start/end`, `color_start/end`, `rotation_range`,
     `angular_velocity_range`, `seed`); строгий разбор узла (ровно один
     корневой узел, обязательные поля, unknown/missing/дубликаты/битые
     типы/NaN/Inf/переполнения/лимиты размера и чисел отклоняются typed
     ошибкой), JSON reject (`#{}`/JSON-строка), `validate()` при импорте
     (невалидный конфиг → typed ошибка); лимиты размера OGON-строки/чисел;
     ошибки через `ParticleError` (Display/Error) или отдельный typed enum
     с Display/Error.
   - `VfxPreset`/`ParticlePresetLibrary`? Минимум: `ParticlePreset
     { name, description?, config }` с валидацией имени (ASCII/латиница/
     `_`/`-`, лимит длины), `ParticlePreset::to_ogon_string/from_ogon_string`
     (`"3tone.vfx.preset"`, schema 1) и `ParticlePresetLibrary` (`BTreeMap`
     по имени, add/replace/get/names/len, `to_ogon_string/from_ogon_string`
     `"3tone.vfx.library"`, schema 1, дубликаты/лимиты/JSON reject) +
     встроенные детерминированные пресеты (`fire`, `smoke`, `sparks`,
     `magic`?) с валидными конфигами (задокументируй состав/значения).
3. Детерминированный snapshot/restore состояния `ParticleSystem`:
   - `ParticleSystemSnapshot`/`VfxSnapshot` содержащий config + все
     активные частицы (позиция/скорость/возраст/время жизни/размер/цвет/
     rotation/angular velocity/seed-состояние RNG — изучив поля `Particle`
     и `ParticleSystem`, чтобы продолжить симуляцию бит-в-бит; если
     внутреннее RNG состояние недоступно — добавь приватное поле/геттер
     или сохраняй всё необходимое) + счётчики/stats; `ParticleSystem::
     snapshot() -> ParticleSystemSnapshot`, `snapshot_to_ogon_string`/
     `from_ogon_string` (`"3tone.vfx.particle_snapshot"`, schema 1,
     canonical/детерминизм, лимиты `MAX_PARTICLES`, ошибки, JSON reject);
     `ParticleSystem::restore(&snapshot) -> Result<..., ParticleError>`
     (транзакционно: ошибка не мутирует систему). Продолжение симуляции
     после snapshot→OGON→restore→update должно быть детерминированно
     идентично контрольному прогону (позиции/цвета/счётчики бит-в-бит или
     в строгом допуске — задокументируй; цель — бит-в-бит при том же
     RNG-состоянии).
   - Ограничения: snapshot не аллоцирует сверх лимитов, без паник;
     сохранение/восстановление не ломают paused/emitter pose? (если emitter
     pose `Motor` в snapshot — сериализуй по OGON или задокументируй
     дефолт; лучше включить, если просто).
4. Тесты: config OGON round-trip всех полей/детерминизм/canonical; JSON
   reject; unknown/missing/дубликаты/битые типы/NaN/Inf/лимиты/валидация
   (seed 0/u64::MAX, capacity границы, отрицательные значения); пресеты
   (встроенные валидны/уникальны/детерминированы, library round-trip/
   дубликаты/ошибки/лимиты); snapshot/restore: пустая система, после
   burst/update, paused, продолжение симуляции совпадает с контролем
   (несколько шагов), restore битого/JSON/невалидного не мутирует,
   лимит частиц/размера; существующие тесты particles зелёные. Без
   unwrap/expect/panic/TODO/новых allow в production-коде; zero-deps;
   MSRV 1.70; safe Rust.
5. Проверки: `cargo test --lib particles::`, `cargo check`, `rustfmt
   --edition 2021 src\particles.rs`, clippy по particles.rs; полные гейты
   не запускать. Если crate временно не собирается из-за чужих WIP —
   проверь модуль изолированно (как другие агенты) и сообщи в отчёте.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (VFX UI/GPU-частицы — позже).
Без коммитов/push.
