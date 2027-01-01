# T-304b1 — GA GPU: валидный PTX kernel ABI в `nvptx.rs` (free `opencode/deepseek-v4.1-flash-free`)

Причина: `docs/tasks/T-304-gpu-cuda.md` (T-304b). Текущий
`ga_backend/backend/nvptx.rs` генерирует невалидный для запуска PTX:
`.func name()` без параметров и неопределённый символ `slots`, нет
привязки к потоку/входу/выходу. До интеграции с реальным CUDA-драйвером
(T-304a/T-304b2) нужен корректный kernel ABI, детерминированно
эмитируемый из lowered scalar IR.

## Ограничения
- Файл (только он): `3tone/rust/src/ga_backend/backend/nvptx.rs`
  (тесты в модуле; без lib.rs/main/runtime/platform_cuda/прочих файлов/
  docs/git; T-304a параллельно правит `platform_cuda.rs`/lib.rs —
  не пересекается).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. Переписать `emit_ptx(module: &Module) -> Result<Vec<u8>, BackendError>`:
   - Валидация модуля/lowering; GA-инструкции после lowering запрещены
     (ошибка `UnsupportedInst`).
   - Для каждой функции модуля эмитировать валидное CUDA-ядро
     `.visible .entry <sanitized>(.param .u64 p_in, .param .u64 p_out,
     .param .u64 p_slots, .param .u32 p_n)` (PTX 8.0, `.target sm_80`,
     `.address_size 64`; имена параметров не конфликтуют с регистрами).
   - Внутри: thread index `idx = %ctaid.x * %ntid.x + %tid.x`; guard
     `idx < n` (`setp.ge.u32`/`@p bra EXIT`), иначе `ret`; загрузка
     параметров функции из `p_in` (layout `[n][param_count]` f32, offset
     `(idx*param_count + i)*4` через `.u64` регистры/`mul.wide.u32`/
     `add.s64`); слоты `Load/Store` из `p_slots` (layout
     `[n][slot_count]` f32, `slot_count` = max slot referenced +1 или 1;
     если слотов нет — не обращаться к p_slots); вычисления lowered IR
     (`Const/FAdd/FMul/FDiv/FSqrt/FSin/FCos/Load/Store`), корректные
     регистры `.reg .f32/.u32/.u64/.pred`, литералы `0fXXXXXXXX`;
     результат `ret`: `st.global.f32 [p_out + idx*4], %f{ret}`; если
     `ret=None` — детерминированно записать `0.0` (или задокументированный
     вариант — выбрать и протестировать).
   - Корректные метки/уникальные имена/санитизация имён функций
     (PTX-совместимые идентификаторы, без коллизий; ошибка на пустое/
     недопустимое имя); никаких неопределённых символов (`slots`, `in`,
     `out`).
   - Детерминизм: побайтово одинаковый PTX при повторном вызове.
2. Тесты (`#[cfg(test)]`, без CUDA/GPU — реальная загрузка будет в T-304b2):
   - golden/структурные проверки простого scalar IR (`FAdd/FMul/Const/
     Load/Store`): наличие `.version 8.0`, `.target sm_80`,
     `.address_size 64`, `.visible .entry`, `.param .u64`, `%ctaid.x`,
     `%ntid.x`, `%tid.x`, `setp.ge.u32`, `ld.param.u64`, `ld.global.f32`,
     `st.global.f32`, корректные имена/операнды; отсутствие неопределённых
     `slots`/`.func` без параметров/`ld.global` без адреса;
   - GA-модуль (`GeomMul`/`Sandwich`/`Exp`) после lowering эмитится без
     ошибок и содержит ожидаемые арифметические инструкции; неподдерживаемая/
     невалидная функция → typed ошибка;
   - детерминизм, несколько функций/слотов/`ret=None`, санитизация имён,
     benchmark-smoke без `Instant`; существующие тесты `ga_backend::`
     (включая CPU/registry/batch) не ломать.
3. Проверки: `cargo test --lib ga_backend::`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в nvptx.rs;
   внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md;
   без мусора/отчётов в repo.
