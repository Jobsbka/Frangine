# T-303h — GA-BACKEND-018: реальные AVX2 8-lane ядра + SIMD в parallel batch

Контекст: T-303f добавил `platform_simd.rs` (SSE2/AVX2 detection, 4-lane
операции `[f32;4]`, NEON, scalar fallback) и SIMD в sequential batch (IR +
bytecode); при этом на AVX2 используются 128-bit 4-lane операции, а
`execute_*_batch_parallel` остался scalar-per-item. Нужно расширить SIMD до
реальных AVX2 256-bit 8-lane (`[f32;8]`) и подключить SIMD в parallel
worker-чанки, сохранив bit-exact parity/scalar fallback/лимиты/детерминизм.

## Файлы (только эти)
- `3tone/rust/src/platform_simd.rs`
- `3tone/rust/src/ga_backend/runtime.rs`
- `3tone/rust/src/ga_backend/backend/cpu_simd.rs`
- `3tone/rust/src/ga_backend/registry.rs`
Без правок других rust/src (lib.rs не трогать!), editor, docs, git.
(Другие агенты работают в `rust/src/asset_pipeline.rs`+`lib.rs` и
`examples/editor/*`.)

## Задача
1. `platform_simd.rs`:
   - Добавить 8-lane API (`add8/sub8/mul8/div8/neg8/abs8/min8/max8` над
     `[f32; 8]`), на x86_64 AVX2 — реальные `_mm256_*` intrinsics под
     `#[target_feature(enable="avx2")]` (вызов только после runtime
     `is_x86_feature_detected!("avx2")`; на не-AVX2 — честный scalar
     fallback, не SSE-обман); на других платформах scalar fallback.
   - Сохранить 4-lane API для совместимости; `#![allow(unsafe_code, ...)]`
     как в platform_*.rs, unsafe только вокруг intrinsics; без аллокаций/
     паник; IEEE f32 без FMA (bit-exact с scalar).
   - Тесты: bit-exact parity 8-lane vs scalar на детерминированных и
     краевых значениях (NaN/Inf/-0.0/subnormal), длины/границы, fallback;
     capability честный (`best_kind()`/новая `has_avx2_8lane()` или
     эквивалент).
2. `runtime.rs`:
   - В sequential batch (IR + bytecode) использовать 8-lane AVX2, когда
     доступен (обработка хвоста/остатка 4/1 lane детерминированно),
     иначе 4-lane/скаляр; сохранить порядок ошибок first-index по lane
     0..N, лимиты `MAX_BATCH_ITEMS`, валидацию workers, детерминизм и
     bit-exact результаты (сравнить с текущим scalar/4-lane в тестах на
     репрезентативных входах).
   - В `run_batch_parallel`/parallel-чанках подключить тот же SIMD-путь
     (если безопасно по контракту first-index error: ошибки по индексам
     собрать детерминированно, вернуть ошибку минимального глобального
     индекса; без изменения контракта существующих тестов); если
     параллельный SIMD-контракт требует осторожности — реализовать
     детерминированную сборку ошибок и покрыть тестами.
   - Без изменений ABI/slots/формата 3TBC; без новых unwrap/expect/TODO/
     allow (кроме platform-файла).
3. `cpu_simd.rs`/`registry.rs`: обновить capability-описания/тесты под
   AVX2 8-lane (честно: `uses_simd` true при наличии SIMD; описание может
   упоминать 4/8-lane). Тесты: `cargo test --lib ga_backend::`,
   `cargo test --lib platform_simd::`, `cargo test --bins`; при
   возможности зафиксировать замер (не обязателен, но полезен) и
   убедиться, что latency/throughput не хуже 4-lane; `rustfmt`, clippy по
   своим файлам. Полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
