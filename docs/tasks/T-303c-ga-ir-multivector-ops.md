# T-303c — GA-BACKEND-013: multivector linear/algebra ops в IR и lowering (free `cheapseek/iceman-contributor-free`)

Причина: GA IR умеет только `GeomMul`/`Sandwich`/`Exp` + scalar; `ret`
по-прежнему скалярный (проекция на blade 0). Для полноценного GA-языка
(граф/DSL/редактор, T-046/T-098/T-099 и GPU-путь T-305) нужны базовые
мультивекторные операции, которые lowered в тот же скалярный SSA и потому
работают и на CPU, и на реальном CUDA-пути без смены PTX kernel ABI.

## Ограничения
- Файлы (только они): `3tone/rust/src/ga_backend/ir.rs`,
  `3tone/rust/src/ga_backend/lower.rs`,
  `3tone/rust/src/ga_backend/ogon_bridge.rs`,
  `3tone/rust/src/ga_backend/mod.rs` (реэкспорты) и, только при
  необходимости аддитивно, `3tone/rust/src/ga_backend/runtime.rs` /
  `backend/nvptx.rs` / `backend/cpu_simd.rs` / `backend/mod.rs` /
  `ga_backend_aliases.rs`. Без lib.rs/main.rs/platform_cuda/cga_gpu.rs/
  editor/docs/git (T-304b3 правит main.rs, T-312 — cga_gpu/lib/example,
  T-307 — platform_net/shader/morph, T-289 — editor/collab).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`.

## Задача
1. **IR (`ir.rs`)**: аддитивно добавить инструкции (имена/поля на усмотрение
   реализации, но с doc-контрактами/валидацией/лимитами):
   - `GaAdd` (по-блейдовое сложение) и `GaSub`;
   - `GaScale` (умножение multivector на скалярное значение);
   - `Reverse` (обращение: знак блейда по `grade*(grade-1)/2`);
   - `Grade` (проекция на заданный grade; валидный диапазон 0..=dim);
   - `Wedge` (внешнее произведение) и `LeftContraction`/`Inner`
     (внутреннее по контракту `ga_clifford`, знаки/метрика как в
     `ga_clifford::blade_product`).
   Валидация: типы/маски/длины блейдов, сигнатура, SSA-порядок,
   лимиты значений/инструкций, конечность; ошибки — существующие/новые
   типизированные `IrError` с RU/EN локализацией.
2. **Lowering (`lower.rs`)**: свернуть новые инструкции в скалярный SSA
   (блейд-в-блейд суммы/произведения по таблицам `ga_clifford`, без
   дублирования неверных формул), с `LimitExceeded`/`Unsupported` где
   уместно; `GeomMul`/`Sandwich`/`Exp`/scalar/`ret`-проекция на blade 0 —
   **без изменения поведения и PTX ABI** (T-304b1/b2/b3 не ломать).
   `apply_*`/mixed scalar инструкции продолжают работать как раньше.
3. **OGON-мост (`ogon_bridge.rs`)**: сериализация/десериализация новых
   инструкций в каноническом OGON (`@Inst` c `op`/алиасами), round-trip,
   отказ неизвестных/битых форм; обновить `ga_backend_aliases` при
   необходимости (RU/EN имена op).
4. **Тесты** (настоящие, с оракулами `ga_clifford`/ручным расчётом):
   - parity новых операций с `ga_clifford`/эталоном на PGA3D и CGA3D
     (включая метрики с null-базисами), нулевые/единичные/пустые маски;
   - lowering→CPU runtime end-to-end (результат совпадает с эталоном);
   - lowering→реальный GPU (`execute_module_gpu_batch`, RTX 3060; skip
     только `NotAvailable`) для представимого модуля с новыми ops — parity
     с CPU в допуске (sin/cos approx, арифметика exact);
   - OGON round-trip новых инструкций, детерминизм, битые входы/ошибки
     (dimension mismatch, невалидный grade, nonfinite, лимит);
   - benchmark-smoke без `Instant`; существующие 111 `ga_backend::` и
     20 `ogon_bridge` тестов проходят.
5. Проверки: `cargo test --lib ga_backend::`,
   `cargo test --lib ga_backend_aliases::`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt по изменённым файлам.
   Отчёт по Agents.md с фактическими результатами/test counts/рисками;
   без мусора/отчётов в repo.
