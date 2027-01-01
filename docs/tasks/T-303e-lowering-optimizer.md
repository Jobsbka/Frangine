# T-303e — GA-BACKEND-014: оптимизация lowering GA IR (CSE/const-fold/DCE/разреженность) (free `cheapseek/iceman-contributor-free`)

Контекст: T-314/T-315 показали, что наш наивный lowering разворачивает
CGA `2× Sandwich + 2× GeomMul` в **18 415 инструкций / 15 208 f32-оп** на
элемент; Vulkan/glslc -O обгоняет наш PTX в ~4.75×. Нужен первый
оптимизационный проход в lowering, не меняющий семантику/ABI/поведение
существующих ops.

## Ограничения
- Файл (только он): `3tone/rust/src/ga_backend/lower.rs` (и только
  additive helper'ы/тесты внутри него; без ir.rs/runtime.rs/registry.rs/
  backend/*/ogon_bridge.rs/lib.rs/примеров/docs/git — T-303d активен в
  runtime/registry/cpu_simd/main; T-296b skinning/shader/render; T-088
  cga_tissue/lib.rs; T-294c editor; T-078 ik_chain).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`; детерминизм.

## Задача
1. В `lower.rs` добавить детерминированные проходы после разворачивания
   GA-операций в скалярный SSA (и/или во время него):
   - **constant folding**: `Const` + `FAdd/FMul/FDiv/FSqrt/FSin/FCos` с
     конечными аргументами → `Const` (NaN/Inf/деление на 0 — сохранять
     рантайм-семантику/ошибки, не сворачивать в тишину; проверить, как
     runtime обрабатывает DivisionByZero/NonFinite — folding только там,
     где результат гарантированно тот же/ошибка та же; при сомнении не
     сворачивать);
   - **CSE**: одинаковые `(op, inputs, ty/mask/const)` → один Value;
     детерминированный порядок (BTreeMap/индекс);
   - **DCE**: удалить инструкции, чьи dst не используются ни в других
     инструкциях, ни в `Store`, ни в `ret` (осторожно с побочными:
     Const/FAdd/... pure; Store/Ret сохранять; Load? читаем слот — если
     влияет на память/порядок, не удалять без уверенности; лучше не
     трогать Load/Store);
   - **sparse/blade-0 проекция**: для `ret`/scalar-потребителей не
     вычислять все 32 блейда, если итоговому потребителю нужен только
     blade 0? (В текущем lowering `GeomMul`/`Sandwich`/`Exp` вычисляют
     полный multivector; можно хотя бы не генерировать блейды маски вне
     `ty.mask` и пропускать нулевые пары; проверить эквивалентность
     текущим тестам/oracle; если полный multivector промежуточно нужен —
     оптимизировать через DCE/CSE/свёртку констант и исключение
     нулевых коэффициентов).
   - Новые IR ops T-303c (`GaAdd/GaSub/GaScale/Reverse/GradeProject/
     Wedge/LeftContraction`) тоже должны проходить те же проходы и
     сохранять parity.
2. Инварианты: `lower_ga_ops(&module)` результат валиден
   (`Module::validate`), детерминирован (побайтово одинаков), семантика
   для всех существующих тестов/oracle/GPU parity сохраняется (ret blade
   0, ошибки DimensionMismatch/SignatureMismatch/InvalidGrade/лимиты),
   PTX kernel ABI не меняется; лимиты значений/инструкций соблюдаются
   (DCE/CSE уменьшают, не увеличивают сверх MAX_*).
3. Тесты в `lower.rs`: const-fold (включая NaN/Inf/div0 осторожность),
   CSE (дублирующиеся цепочки схлопываются), DCE (мёртвые вычисления
   удаляются, Store/ret сохраняются), sparse/нулевые коэффициенты (если
   реализовано), детерминизм, существующие 118 ga_backend тестов (в
   т.ч. lower::tests::new_ops_* и GPU parity) проходят; замер до/после:
   число lowered инструкций и f32-оп/элемент на fixture T-314
   (`2× Sandwich + 2× GeomMul + Store/Load`) — добавить тест/benchmark-
   smoke без Instant, который считает и проверяет, что оптимизация
   реально уменьшает число инструкций (зафиксировать фактические
   числа в отчёте; можно также прогнать `cargo run --example
   ga_cga_bench -- --count 4096 --repeat 1` с осторожностью к времени).
4. Проверки: `cargo test --lib ga_backend::` (все 118+),
   `cargo test --lib ga_cga_bench`? нет; `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (0 ошибок в вашем файле; внешние
   T-294c/T-296b/T-088/T-078/T-303d игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc
   --no-deps`, rustfmt. Отчёт по Agents.md с фактическими числами
   (до/после инструкций/f32-оп, тесты, риски); без мусора/отчётов в repo.
