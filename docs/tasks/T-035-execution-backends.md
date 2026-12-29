# T-035 — Execution backends / планировщик (черновик по мотивам ArxCore/ArxOrxtr)

Статус: draft (нужна декомпозиция и ADR перед выдачей). P2.

## Что есть в легаси (ArxCore / ArxTech)
- `backend.hpp`: `ExecutionModeAC {FrameSync, RealTime, FrameBarrier, FixedStep,
  Cyclic}`, `ExecutorConfigAC { mode, worker_threads, fixed_hz,
  max_catchup_seconds, enable_interpolation, max_iterations,
  convergence_threshold, enable_convergence_check }`, `IExecutorBackendAC
  {initialize, schedule, wait_completion, reset, name}`, `BackendRegistryAC`
  (регистрация фабрик бэкендов).
- `FixedStepBackendAC`: аккумулятор `fixed_dt`, clamp `max_catchup`, прогон
  нескольких шагов за кадр, опциональная интерполяция состояния
  (prev/current state cache), сохранение/восстановление `time.delta` в
  контексте.
- `FrameBarrierBackendAC`: пул воркеров + барьер по слоям/зависимостям,
  `wait_completion`.
- `CyclicGraphBackendAC`: итерации до `max_iterations` для графов с циклами,
  проверка сходимости по `convergence_threshold`, порядок по топосорту или
  insertion order при цикле.
- `RealTimeBackendAC`: линейный прогон топосорта без ожидания (best-effort),
  ошибки узлов логируются и не валят кадр.
- `ArxOrxtr`: `OrchSession` (узлы/теги/сервисы), `Scheduler`, `IExecutionPolicy`
  (FrameSync/Async/Adaptive, приоритеты, can_execute), `IErrorHandler`,
  `ISandbox`, `PerformanceMonitor` (per-node avg, frame ms, fps),
  `GraphDefinition` (node defs + connections + external inputs/outputs).

## Ограничения 3Tone
- Наш `Graph` — строгий DAG: цикличность запрещена инвариантом; нельзя
  ломать это. Cyclic-режим (если нужен) должен быть отдельным типом графа/ADR
  (например `StatefulGraph` с явными входными/выходными state-портами).
- Core `Executor` детерминирован и безопасен; нужны checked-таймауты/бюджеты
  без паник, без фоновых потоков-сирот.
- Real-time узлы (аудио) не должны попадать в общий планировщик с
  аллокациями/локами.

## Предложение декомпозиции (обсудить)
1. `FixedStepClock` (чистая математика, без графа): фиксированный шаг,
   аккумулятор, clamp catchup, `alpha` для интерполяции; тесты на границы.
2. `Executor`/`Graph` политики исполнения: таймаут на узел/граф (в отдельном
   потоке? или кооперативно — только если kernel поддерживает), ошибки
   узлов как значения/агрегация, `NodeMetadata {pure, volatile, thread_safe}`.
3. Backend registry в Rust (trait `ExecutionBackend` + BTreeMap фабрик) —
   только когда появятся 2+ реальных бэкенда, иначе преждевременно.
4. Sandbox/лимиты и performance monitor — после появления реальных
   многопоточных сценариев.

## Не делать
- Не добавлять «игровые» абстракции без конкретного продукта-потребителя.
- Не вводить глобальные синглтоны/статические реестры как в легаси.
