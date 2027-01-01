# T-088 — CGA-002: CGA-прототип мягких тел/ткани с конформными деформерами (R&D, free `opencode/iceman-free`)

Контекст: `docs/GA_DIRECTIONS.md` §3.6 (T-088, R&D-спайк): CGA даёт
естественные конформные деформации (translator/dilator/rotor/motor),
сохраняющие углы/окружности; нужен детерминированный прототип мягкого
тела/ткани с CGA-деформерами и ограничениями (без интеграции в основной
рендер/физику до ADR/отчёта). Сейчас `cga_deform.rs` — CPU-солвер
треугольного меша/cloth; нового CGA-прототипа частиц/связей с
конформными деформерами нет.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/cga_tissue.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod cga_tissue;` + doc-строка),
  новый `3tone/examples/cga_tissue.rs` (демо/бенчмарк CLI). Без других
  rust/src/*/examples/docs/git (T-294c editor, T-296b skinning/shader/
  render, T-078 ik_chain активны на своих файлах).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`; детерминизм.

## Задача
1. **`cga_tissue.rs`**:
   - детерминированная fixed-dt симуляция мягкого тела/ткани на CPU:
     частицы/узлы + связи/ограничения (distance/area или mass-spring/PBD
     с фиксированными итерациями) + **CGA-деформеры**: применение
     CGA-версоров (`crate::cga::translator`/`rotator`/`dilator`/
     `transform_point`/`transform_sphere`) как локальных/глобальных
     конформных деформеров к узлам/областям (например «локальный
     dilator/rotator» вокруг точки/оси, ограниченный радиусом; жёсткие
     якоря; boundary). Не смешивать с треугольным `cga_deform.rs` —
     самостоятельный новый модуль; можно использовать `cga` API.
   - интеграция: semi-implicit Euler / PBD, gravity, damping, drag,
     ограничения, CGA-деформеры как positional/transform constraint;
     safety: NaN/Inf/overflow, лимиты узлов/связей/шагов/силы,
     `zero-alloc` в `step` (буферы preallocated), typed `TissueError`
     (RU Display+Error, Clone/Debug/PartialEq).
   - API: `TissueConfig`, `TissueSim::new(config)`, `step()`,
     `apply_cga_deformer(...)`, `positions()/energies()`, `stats()`,
     `snapshot`/`restore` (детерминизм); сравнение с «классическим»
     mass-spring/XPD без CGA? (как требует §3.6: хотя бы метрика
     сохранения объёма/углов и тест, что CGA-версор сохраняет углы между
     векторами/сферы; сравнение времени шага CPU).
   - Метрики: узлы/связи, шаги/сек, ms/шаг, энергия/деформация, объём
     (сохраняется/дрейф в допуске), число вызовов CGA.
2. **`examples/cga_tissue.rs`**: CLI-демо: создаёт решётку/сферу из
   узлов/связей, прогоняет N шагов с гравитацией и CGA-деформерами
   (например локальный dilator/rotator двигается по времени), печатает
   метрики (шаги, узлы, ms/step, объём/энергию, детерминизм-хеш),
   `--steps/--nodes/--help`, русские сообщения, exit 0/2, без паники.
3. Тесты (`cga_tissue::`): детерминизм по seed/конфигу (побитово),
   zero-alloc/отсутствие лишних аллокаций в step по возможности
   (проверить через Capacity/reserve/счётчики или задокументировать),
   NaN/Inf/лимиты/ошибки typed RU, CGA-версор сохраняет углы/форму
   (тест на паре векторов/сфере/локальном деформере), ограничения
   (растяжение не превышает предел), объём/энергия в допуске,
   benchmark-smoke без Instant (детерминированный прогон).
4. Проверки: `cargo test --lib cga_tissue::`, `cargo test --lib cga::`,
   `cargo run --example cga_tissue`, `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (0 ошибок в ваших файлах; внешние
   T-294c/T-296b/T-078 игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc --no-deps`,
   rustfmt. Отчёт по Agents.md с фактическими метриками/числом тестов/
   честным статусом (R&D, не production-интеграция)/рисками; без
   мусора/отчётов в repo.
