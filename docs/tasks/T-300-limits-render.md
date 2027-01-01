# T-300a — LIMITS-RENDER: материал/свет/акустика/деформ (free `opencode/iceman-free`)

Причина: `docs/LIMITS_AUDIT.md` §5: тесные dev-лимиты материалов, света,
GL-кэша, акустики и CGA-деформа.

## Ограничения
- Файлы (только они): `3tone/rust/src/material.rs`,
  `3tone/rust/src/render.rs`, `3tone/rust/src/platform_gl.rs`,
  `3tone/rust/src/ga_lighting.rs`, `3tone/rust/src/ga_acoustics.rs`,
  `3tone/rust/src/cga_deform.rs` (и только правки лимитов/тестов/ошибок;
  без lib.rs/main/examples/docs/git; другие агенты правят collab/
  location_ops, rig, env, dialogue/dsl — не пересекается).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `material.rs`: name 128→256; parameters 64→256; textures 16→64;
   JSON 256 KiB→1 MiB (import/export safety, не внутренний формат).
2. `render.rs`/`platform_gl.rs`: `MAX_RENDER_POINT_LIGHTS` 8→16 (если
   шейдерный путь/юниформы реально поддерживают; проверить константы
   шейдера/юниформы и память uniform; если 16 ломает GLSL/uniform —
   поднять настолько, насколько безопасно, и задокументировать);
   `MAX_CACHED_PROGRAMS` 64→256; particle batch оставить 65 536 (safety).
3. `ga_lighting.rs`: `MAX_LIGHTS` 16→64; `MAX_OCCLUDER_TRIANGLES`
   2048→16_384; `MAX_OCCLUDER_SPHERES` 256→2048; `MAX_PROBE_SAMPLES`
   512→4096; `MAX_SHININESS` 1024→4096 (MIN 1 оставить); intensity/
   shadow safety-лимиты не ослаблять.
4. `ga_acoustics.rs`: `MAX_TRIANGLES` 1024→16_384; `MAX_VERTICES`
   4096→65_536; `MAX_REFLECTIONS` 4→16 (DEFAULT_MAX_REFLECTIONS оставить 1
   или поднять аккуратно, обновив тесты/ожидания); `MAX_PATHS_LIMIT`
   128→1024; `MAX_CANDIDATE_SEQUENCES` 65_536→262_144; `DEFAULT_MAX_PATHS`
   16→32 и `DEFAULT_MAX_CANDIDATES` 4096→8192 (если тесты/производительность
   позволяют; иначе оставить дефолты и сообщить).
5. `cga_deform.rs`: `MAX_DEFORM_VERTICES` 16_384→65_536;
   `MAX_DEFORM_TRIANGLES` 32_768→131_072; `MAX_DEFORM_EDGES`
   65_536→262_144; `MAX_CONSTRAINT_ITERATIONS` 64→256 (safety dt оставить).
6. Тесты: обновить старые граничные тесты под новые константы (без
   гигантских аллокаций/долгих циклов — проверяйте валидацию конфигурации
   и границы там, где возможно; для ровно лимита/лимит+1 не создавайте
   чрезмерных структур); добавить проверки новых границ, успешной работы
   материалов/света/акустики/деформа на повышенных значениях (разумный
   масштаб), детерминизм, benchmark-smoke без `Instant`; убедиться, что
   существующие функциональные тесты не сломаны.
7. Проверки: `cargo test --lib material::`, `render::`, `platform_gl::`,
   `ga_lighting::`, `ga_acoustics::`, `cga_deform::`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние игнорируй/сообщи; параллельные агенты правят другие модули),
   `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без мусора/отчётов
   в repo.
