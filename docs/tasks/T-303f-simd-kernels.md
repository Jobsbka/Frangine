# T-303f — GA-BACKEND-016: настоящие SIMD-ядра CPU backend

Контекст: T-303d добавил честный unrolled 4-lane scalar batch, но
`uses_simd=false`, SIMD-инструкций нет. Нужны реальные безопасные обёртки
`std::arch` в `platform_simd.rs` (unsafe только в `platform_*.rs`) и
использование в CPU runtime с честным capability-флагом.

## Файлы (только эти)
- `3tone/rust/src/platform_simd.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod platform_simd;`/cfg при
  необходимости)
- `3tone/rust/src/ga_backend/backend/cpu_simd.rs`
- `3tone/rust/src/ga_backend/runtime.rs`
- `3tone/rust/src/ga_backend/registry.rs` (capability/тесты)
- `3tone/rust/src/ga_backend/backend/mod.rs` (только если нужно)
Без правок остальных rust/src, editor, docs, git.

## Задача
1. `platform_simd.rs`:
   - `#[cfg(target_arch = "x86_64")]` AVX2 и SSE2 пути (runtime
     `is_x86_feature_detected!("avx2")`, fallback SSE2/scalar), для aarch64 —
     NEON (`std::arch::aarch64`), на прочих платформах — safe scalar fallback.
   - Безопасный публичный API: capability-запрос (`has_avx2()`/`best_kind()`
     или эквивалент) и 4-lane f32 операции: add, sub, mul, div, maybe
     mul_add? (только IEEE-точные порядки; без FMA, если меняет бит-результат),
     abs/neg/min/max при необходимости. Никаких аллокаций/паник; входы/выходы
     слайсы фиксированной длины/checked; `unsafe` только вокруг intrinsics
     под cfg в этом файле. Zero-deps, MSRV 1.70.
   - Тесты: bit-exact parity с scalar на детерминированных и краевых
     значениях (NaN/Inf/-0.0/subnormal), длины 0/1/3/4/5/7/8/…, fallback
     принудительно (если возможно) или тест скалярной ветки.
2. `runtime.rs`/`cpu_simd.rs`:
   - Встроить SIMD-путь в горячий batch/unrolled 4-lane путь (IR и bytecode,
     где семантика поэлементная и порядок операций совпадает со scalar);
     сохранить лимиты, валидацию, first-index error, детерминизм и
     побитовое совпадение с текущим scalar/байткодом (не ухудшать ошибки).
     Не ломать существующие тесты `ga_backend::`.
   - Capability: `CpuSimdBackend`/registry должны честно сообщать
     `uses_simd` (true на x86_64 с AVX2/SSE2 или aarch64 NEON, false на
     fallback) — обновить существующие тесты, которые ожидали `false`.
3. Проверки: `cargo test --lib ga_backend::` (все), `cargo test --lib
   platform_simd::`, `cargo test --bins` (run-ga/GPU тесты), `cargo check`,
   `rustfmt --edition 2021` по своим файлам; при необходимости точечный
   clippy по своим файлам. Полные гейты не запускать.
   production-grade: без unwrap/expect/panic/TODO в библиотечном коде,
   без новых зависимостей, unsafe только в platform_simd.rs.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
фактические команды/результаты, риски (включая честность capability и
bit-exact parity). Без коммитов/push.
