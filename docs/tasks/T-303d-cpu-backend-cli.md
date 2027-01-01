# T-303d — GA-BACKEND-015: CPU batch/SIMD-путь и CLI `--backend` для `run-ga` (free `cheapseek/beam-contributor`)

Контекст: `ga_backend` уже имеет реестр (`BackendId::CpuSimd/Nvptx/
Amdgpu`, `Auto`→GPU/CPU, `select_backend`, `run_with_backend`), CPU
batch/parallel (`execute_module_batch[_parallel]`, `CpuSimdBackend` 3TBC
bytecode, `uses_simd=false`), CLI `run-ga --gpu` (T-304b3). Нужно:
настоящий батчевый/auto-векторизуемый CPU-путь (без unsafe/стд-интринсик
— unrolled 4-lane/батч-ядра, честно `uses_simd=false` до доказанного
SIMD) + CLI выбор бэкенда `--backend auto|cpu|nvptx|amdgpu` (для
`run-ga`), сохранив `--gpu` как алиас nvptx/явного GPU.

## Ограничения
- Файлы (только они): `3tone/rust/src/ga_backend/backend/cpu_simd.rs`,
  `3tone/rust/src/ga_backend/runtime.rs`,
  `3tone/rust/src/ga_backend/registry.rs`,
  `3tone/rust/src/ga_backend/backend/mod.rs`,
  `3tone/rust/src/ga_backend/mod.rs`,
  `3tone/rust/src/main.rs` (только additive разбор `--backend` для
  `run-ga` + CLI-тесты; сохранить T-302a/T-304b3 тесты!). Без lower.rs/
  ir.rs/ogon_bridge.rs/editor/collab/docs/git (T-303e активен в lower.rs,
  T-294c в editor, T-296b skinning/shader/render, T-088 cga_tissue/lib,
  T-078 ik_chain).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe` (unsafe запрещён в
  core; никаких `std::arch` intrinsics — только безопасные батч-циклы).

## Задача
1. **CPU batch kernels (`cpu_simd.rs`/`runtime.rs`)**:
   - батчевое исполнение скалярного lowered IR на CPU с обработкой
     нескольких элементов (lane/батч) в одном проходе: как минимум
     честный unrolled 4-lane цикл для generic scalar ops
     (`Const/FAdd/FMul/FDiv/FSqrt/FSin/FCos` + slots) с теми же
     ошибками/guards (DivisionByZero/NonFinite/ArityMismatch/Unknown/
     limits), детерминизм; bytecode `3TBC` batch путь тоже (или чанки
     по элементам с preallocated буферами); `uses_simd` честно `false`,
     если нет доказанной SIMD-векторизации; benchmark-smoke без Instant
     (сравнить с текущим интерпретатором по числу инструкций/тактов
     нельзя без Instant, поэтому просто детерминизм/корректность +
     зафиксировать в отчёте, что ускорение не заявляется без замеров).
   - без лишних аллокаций на элемент (буферы на батч/чанк), лимиты
     MAX_BATCH_ITEMS/памяти сохранить; ошибки типизированы.
2. **CLI `--backend` (`main.rs`)**: `run-ga <module.ogon> [--entry X]
   [--backend auto|cpu|nvptx|amdgpu] [--gpu] [входы...]`:
   - `--backend auto` = `BackendRequest::Auto` (GPU при доступной CUDA,
     иначе CPU fallback, с честным сообщением? вывод результата тот же);
   - `cpu` = CPU путь (как сейчас без --gpu); `nvptx`/`--gpu` = реальный
     GPU путь (`GpuRuntime`/CUDA), нет GPU → typed DriverUnavailable exit 2;
   - `amdgpu` = typed DriverUnavailable/NotAvailable честно (T-305a);
   - взаимоисключение `--gpu` и `--backend` не cpu/nvptx → понятная
     русская ошибка exit 2; `--help` обновить; сохранить все
     существующие CLI-тесты (bins 23+, включая T-302a/T-304b3 GPU-тест
     на RTX 3060).
3. Тесты: CPU batch parity с `execute_module`/`execute_module_batch`
   (1/32/512/2048, ошибки/порядок/детерминизм/чанки), bytecode batch
   parity, registry/`run_with_backend` не ломать (ga_backend 118+),
   CLI `--backend auto/cpu/nvptx/amdgpu`, `--gpu`, конфликтные опции,
   help; существующие тесты проходят.
4. Проверки: `cargo test --lib ga_backend::`, `cargo test --bins`,
   `cargo check`, `cargo clippy --all-targets -- -D warnings` (0 ошибок
   в ваших файлах; внешние T-303e/T-294c/T-296b/T-088/T-078 игнорируй/
   сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md с фактическими
   результатами/test counts/честным статусом (что реально ускорено, а
   что нет)/рисками; без мусора/отчётов в repo.
