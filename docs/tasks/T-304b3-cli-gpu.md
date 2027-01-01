# T-304b3 — GA GPU: реальный `run-ga --gpu` в CLI (free `opencode/deepseek-v4.1-flash-free`)

Причина: T-304b2 дал реальный `GpuRuntime`/`execute_module_gpu_batch`
(111 тестов `ga_backend::`, RTX 3060 sm_86, драйвер 13030, parity с CPU).
CLI `run-ga` всё ещё при `--gpu` возвращает typed `DriverUnavailable` из
T-284. Нужно, чтобы `--gpu` реально исполнял модуль на CUDA через новый
runtime, а `--gpu` без GPU — честная typed ошибка (exit 2).

## Ограничения
- Файл (только он): `3tone/rust/src/main.rs` (CLI `run-ga` + CLI-тесты).
  Без lib.rs/ga_backend/platform_cuda/cga_gpu.rs/editor/прочих файлов/docs/git.
  В main.rs уже есть правки T-302a (CLI только OGON + тесты JSON-отказов) —
  их нужно сохранить и не ломать; при конфликте не откатывать, дописывать
  аккуратно.
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`.

## Задача
1. `run-ga <module.ogon> [--entry <имя>] [--gpu] [входы...]`:
   - без `--gpu` — прежний CPU-путь (`execute_module`/`CpuRuntime`) без
     изменений поведения/вывода;
   - с `--gpu` — реальное исполнение через GPU-рантайм (`GpuRuntime`/
     `execute_module_gpu_batch`/`run_with_backend` — использовать
     публичный API из `ga_backend::*`, не дублировать PTX-логику);
     вывод результата в том же формате, что CPU (значение/ret None/multi-
     outputs, что поддерживает CLI); детерминированный повтор;
   - ошибки: нет GPU/драйвера → typed `DriverUnavailable`/ошибка
     доступности (ясное русское сообщение, exit 2, без паники/фейкового
     CPU-результата под видом GPU); ошибки lowering/неизвестный entry/
     арность/nonfinite/CUDA → понятная русская ошибка exit 2;
   - `--help`: `--gpu` описан как «реальное исполнение на NVIDIA CUDA
     (PTX через platform_cuda); без GPU — ошибка».
2. Тесты в `main.rs`:
   - CPU-путь `run-ga` прежний и детерминированный (существующие тесты
     сохранить/адаптировать);
   - `--gpu` на этой машине (RTX 3060) реально исполняет OGON IR модуль
     (например `add`/`a*b+c`), выход совпадает с CPU-эталоном; повтор
     побайтово/значение детерминирован; тест пропускается только если
     `cuda_probe()==Err(NotAvailable)`/нет устройств (на этой машине не
     skip);
   - `--gpu` с битым/неизвестным/неверной арностью/nonfinite → exit 2 и
     понятное сообщение без паники;
   - существующие CLI-тесты T-302a (`validate-graph`/`run-graph`/
     `validate-scene`/`inspect-scene` JSON-отказ, convert-*) и все прочие
     bin-тесты проходят.
3. Проверки: `cargo test --bins` (все bin-тесты, включая T-302a и новые;
   если `cga_gpu.rs` временно ломает сборку из-за активного T-312 — не
   трогать чужой файл, сообщить/повторить позже), `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в main.rs;
   внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt `rust/src/main.rs`.
   Отчёт по Agents.md с фактическими результатами/test counts/доказательством
   GPU; без мусора/отчётов в repo.
