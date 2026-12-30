# T-035 — Execution backends: fixed-step / frame-barrier / adaptive scheduler + guards

Статус: done (T-035a принят 30.12.2026 после ревью; process-sandbox/вытесняющие
таймауты — T-035b, не-цель; полные гейты — в конце смены). Получено:
2026-12-30 13:13 GMT+3. Возвращено: 2026-12-30 13:15 GMT+3. Длительность
(факт): 2 мин.

## Результат приёмки (T-035a)
- `execution.rs`: `StepMode` (FixedStep/FrameBarrier/Adaptive), валидация
  step_seconds `0.0001..=1.0`, max_steps `1..=64`, workers/max_workers
  `1..=64` -> `InvalidPolicy`; `ExecutionLimits` (Default 4096/16384/65536,
  верхние границы `MAX_*_LIMIT`, validate -> `InvalidLimits`);
  `ExecutionScheduler` (new/with_limits/mode/limits/accumulator_seconds/
  frame_count/reset/execute_frame), `FrameExecution` (steps,
  simulated_seconds, dropped_seconds, workers, outputs), `ScheduleError`
  (Display+Error+source+From<ExecutionError>).
- `execute_frame(&mut self, graph:&Graph, executor:&Executor<'_>, dt)`:
  валидация dt finite `0..=1`; guards до исполнения (nodes/connections/
  output_values по объявленным output_types) -> `LimitExceeded` без
  исполнения/мутации; FixedStep: f64-аккумулятор, steps=floor((acc+dt)/step)
  cap max, при cap остаток срезается до `<step`, dropped_seconds = срезанное
  кратное шага; 0 шагов -> граф не исполняется, outputs/workers пусты;
  FrameBarrier: ровно 1 `run_parallel(workers)` (включая dt=0), simulated=0,
  аккумулятор не используется; Adaptive: план как FixedStep,
  workers=((nodes+7)/8).clamp(1,max_workers) детерминированно, каждый шаг
  run_parallel, workers per-step; outputs последнего шага; состояние
  коммитится только после успешного выполнения всех шагов (при ошибке
  executor'а accumulator/frame не меняются, outputs не возвращаются;
  side-effects уже выполненных kernel'ов не откатываются — задокументировано).
- 15 тестов `execution::` (валидация политик/лимитов, FixedStep dt=0/
  накопление/кап/dropped/стабильность/reset/детерминизм/сравнение с
  executor.run, FrameBarrier 1 шаг/dt=0/ошибки dt без мутации/workers 1 vs 4,
  Adaptive workers 1/3/4/план=Fixed/outputs=run, guards nodes/connections/
  outputs без исполнения/мутации, ошибка kernel с сохранением состояния,
  Display/Error/source/From); `cargo test --lib` — 613 passed; `cargo clippy
  --lib --tests -- -D warnings` — 0 ошибок.
- Принятые ограничения/риски: step_seconds=1/60 как f32 чуть больше точной
  1/60 (dt=1.0 даёт 59 шагов до cap — точность f32-политики); output_values
  guard статический по объявленным типам; `graph`/`executor` не связаны
  типом (ограничение публичного API Executor; контракт «тот же граф»
  задокументирован); process-sandbox/вытесняющие таймауты — T-035b.
Основание: легаси `ArxCore` (`fixed_step_backend`, `frame_barrier_backend`,
`adaptive_policy`, sandbox/performance monitor — см. `docs/LEGACY_ANALYSIS.md`
§2), `runtime.rs` (`Executor::run/run_parallel/run_to`, `ExecutionError`,
`Value`), `graph` DAG (без циклов). Зависит от core Graph/Executor (done).
Не ломать DAG-инварианты и существующий `Executor`.

## Цель
Новый zero-dependency модуль `3tone/rust/src/execution.rs`: детерминированный
**планировщик исполнения кадра** поверх `Executor` с тремя режимами:
1. **FixedStep** — аккумулятор времени, фиксированный шаг `step_seconds`,
   до `max_steps_per_frame` шагов за кадр (стабильная симуляция, защита от
   spiral of death);
2. **FrameBarrier** — ровно одно исполнение графа за кадр (барьер кадра) с
   `workers` параллельными воркерами (`Executor::run_parallel`);
3. **Adaptive** — fixed-step по времени, но число воркеров на шаг
   выбирается детерминированно из размера/ширины графа (без wall-clock/
   потоков/RandomState) в пределах `1..=max_workers`.
Плюс детерминированные **guards** (бюджеты): лимиты шагов/узлов/связей/
выходных значений; ошибки без паник/частичных мутаций. Процессная изоляция/
вытесняющий таймаут kernel'ов (sandbox/timeout) — осознанно **не-цель**
T-035a (в one-process Rust нельзя безопасно прервать произвольный kernel
без кооперации/процессов; задокументировать, отдельная T-035b при
необходимости).

## Объём (новый файл `3tone/rust/src/execution.rs` + одна строка
`pub mod execution;` в `lib.rs`; другие файлы не трогать)
1. **Типы/лимиты**:
   - `StepMode` (enum, Copy/Debug/PartialEq):
     * `FixedStep { step_seconds: f32, max_steps_per_frame: u32 }`
     * `FrameBarrier { workers: usize }`
     * `Adaptive { step_seconds: f32, max_steps_per_frame: u32,
       max_workers: usize }`
     валидация: `step_seconds` finite в `0.0001..=1.0`; `max_steps_per_frame`
     `1..=64`; `workers`/`max_workers` `1..=64`; иначе
     `ScheduleError::InvalidPolicy`.
   - `ExecutionLimits { max_graph_nodes: usize, max_graph_connections: usize,
     max_output_values: usize }` (Default: 4096/16384/65536; validate: все
     `>0`, разумные верхние границы? checked; ошибки `InvalidLimits`).
   - `ExecutionScheduler { mode: StepMode, limits: ExecutionLimits,
     accumulator: f64, frame: u64 }`:
     * `new(mode: StepMode) -> Result<Self, ScheduleError>` (default limits),
       `with_limits(mode, limits) -> Result<Self, ScheduleError>`,
       `mode()`, `limits()`, `accumulator_seconds() -> f32`,
       `frame_count() -> u64`, `reset()` (accumulator=0, frame=0);
     * `execute_frame(&mut self, executor: &Executor<'_>,
       dt_seconds: f32) -> Result<FrameExecution, ScheduleError>` (Executor
       берётся готовым: с зарегистрированными kernels; `run`/`run_parallel`
       вызываются по шагам; Graph DAG не меняется; `Executor` не требует
       `&mut` для run — проверить сигнатуры);
       валидация `dt_seconds` finite `0.0..=1.0` (иначе `InvalidDeltaTime`,
       состояние не мутирует);
       проверка guards по графу до исполнения: `executor.graph()`? — если
       нет публичного доступа к Graph из Executor, принять `graph: &Graph`
       отдельным параметром `execute_frame(&mut self, graph: &Graph,
       executor: &Executor<'_>, dt_seconds: f32)` (проверить API
       `Executor` и выбрать; задокументируй) — `nodes().count() <=
       max_graph_nodes`, `connections().count() <= max_graph_connections`
       (иначе `LimitExceeded { kind, actual, limit }` без мутации состояния);
     * семантика:
       - **FixedStep**: `accumulator += dt` (в f64); `steps =
         min(floor(accumulator / step), max_steps_per_frame)`;
         `accumulator -= steps * step`; если после cap остаток `>= step`
         (т.е. `steps == max_steps_per_frame` и долг остался), срезать излишек
         до `< step` и вернуть его как `dropped_seconds` (детерминированно;
         задокументируй формулу); выполнить `steps` шагов (если `steps==0`
         — граф не исполняется, outputs пусты); на каждом шаге `executor.run()`
         (детерминированно); outputs последнего шага вернуть;
       - **FrameBarrier**: ровно 1 исполнение за кадр: `executor.run_parallel(workers)`
         (или `run()` при workers==1 — проверить, что run_parallel(1)
         эквивалентен); `steps=1`, `accumulator` не используется (остаётся
         прежним/0); `simulated_seconds` — задокументировать (0.0 или dt?
         предпочтительно 0.0: барьер кадра не продвигает фиксированное
         время);
       - **Adaptive**: как FixedStep по шагам/аккумулятору, но на каждый шаг
         `workers` выбирается детерминированно из графа: например
         `workers = ((node_count + 7) / 8).clamp(1, max_workers)` (или по
         ширине слоёв; главное — детерминированно и задокументировано);
         выполнить `executor.run_parallel(workers)`; вернуть
         `workers_per_step: Vec<usize>` (в `FrameExecution`; пусто для
         FixedStep/0 шагов) — либо `workers: Vec<usize>` всегда
         (для FixedStep — [1; steps]?) — выбери и задокументируй;
       - ошибки `ExecutionError` маппить в `ScheduleError::Execution(...)`
         (при ошибке состояние аккумулятора? — реши/задокументируй:
         предпочтительно атомарно: вычислить план/новый accumulator, при
         ошибке исполнения не коммитить состояние? Но шаги уже выполнили
         side-effects; вернуть ошибку без изменения `frame`/accumulator или
         с фиксацией? — задокументируй и покрой тестом);
       - `frame += 1` при успешном кадре (включая 0 шагов Fixed/Adaptive?
         — да, кадр прошёл).
   - `FrameExecution { steps: u32, simulated_seconds: f32,
     dropped_seconds: f32, workers: Vec<usize> (или max_workers_used?),
     outputs: BTreeMap<NodeId, Vec<Value>> }` (Clone/Debug/PartialEq;
     outputs — результат последнего исполненного шага; для 0 шагов пусто;
     для FrameBarrier workers=[workers]?).
   - `ScheduleError: Display + Error + source(ExecutionError)` (+
     `From<ExecutionError>`): `InvalidPolicy`, `InvalidLimits`,
     `InvalidDeltaTime`, `LimitExceeded { kind: &'static str/String,
     actual: usize, limit: usize }`, `Execution(ExecutionError)`,
     `NumericOverflow` — без паник.
2. **Тесты** (`#[cfg(test)]`, headless, детерминированные; использовать
   core Graph с простыми Constant/Add kernels через `register_core_kernels`
   или собственные `NodeKernel` в тестах):
   - валидация политик (step_seconds NaN/Inf/0/отрицательный/>1; max_steps 0/
     65; workers 0/65) -> InvalidPolicy без мутации; limits invalid;
   - FixedStep: dt=0 -> 0 шагов/outputs пусто/frame++; dt=0.01 при step=1/60:
     накопление до шага (несколько кадров -> 1 шаг на нужном кадре),
     `simulated_seconds = steps*step`, точность f64/аккумулятор; dt=1.0 при
     max_steps=4 -> steps=4, dropped_seconds>0, аккумулятор < step
     (проверить формулу/детерминизм), следующий кадр не взрывается;
     outputs равны результату executor.run() на этом графе; повтор
     идентичен; reset();
   - FrameBarrier: всегда 1 шаг, workers=[workers], outputs корректны,
     dt=0 -> всё равно 1 шаг, dt NaN/Inf/отрицательный/>1 -> InvalidDeltaTime
     без мутации; workers 1/4 дают одинаковые outputs (детерминизм
     параллельного DAG);
   - Adaptive: step/accumulator как Fixed; workers выбираются по размеру
     графа (например 1 узел -> workers=1, много узлов -> >1 до max_workers);
     outputs совпадают с последовательным `Executor::run()`; детерминизм
     workers/outputs;
   - guards: граф с > max_graph_nodes -> LimitExceeded без исполнения/
     мутации; > max_graph_connections -> LimitExceeded; > max_output_values
     (например 1 узел с 2 выходами/output values лимит 1) -> LimitExceeded
     (до/после исполнения? — проверить, что ошибка и состояние/выходы не
     возвращаются частично; если проверка после исполнения — задокументируй
     и проверь состояние); ошибки ядра (незарегистрированный kind ->
     ExecutionError) -> ScheduleError::Execution, состояние согласно
     выбранной политике; `ScheduleError: Display + Error + source`;
   - отсутствие panic/unwrap/unsafe/allow в библиотечном коде; `cargo test
     --lib` зелёные; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
3. **Оформление**: doc-комментарии на английском; контракт шагов/аккумулятора/
   dropped/порядка/guards/атомарности ошибок/adaptive workers — в module docs.
   Файлы только `execution.rs` + строка в `lib.rs`; не трогай docs/CHANGELOG/
   README/другие модули; MSRV 1.70. Локально: rustfmt, `cargo test --lib
   execution::`, `cargo test --lib`, `cargo check`, `cargo clippy --lib
   --tests -- -D warnings`. Полные гейты не запускай. Отчёт по Agents.md с
   временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `execution.rs`/
  `lib.rs`.
- Планировщик не исполняет реальный `Executor` (фиктивные outputs/шаги),
  недетерминированные адаптивные workers (время/потоки/RandomState),
  «spiral of death» без cap/dropped, потеря/дублирование шагов, паника на
  NaN dt/плохой политике/лимитах, отсутствие ограничений графа/вывода.
- Тесты только на happy path; нет проверок cap/dropped, guards, ошибок без
  мутации, детерминизма, параллельного барьера.

## Не-цели
- Вытесняющие таймауты/процессный sandbox kernel'ов (T-035b при
  необходимости; в one-process Rust без кооперации невозможно безопасно
  прервать произвольный kernel; здесь — детерминированные бюджеты/лимиты);
  циклические/stateful графы (DAG остаётся); wall-clock профилирование;
  изменение core Graph/Executor API без необходимости.
