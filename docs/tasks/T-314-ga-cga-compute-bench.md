# T-314 — GA-CGA-BENCH-001: массовый конформный compute на GA-мультибеке (CUDA) + замер (free `opencode/iceman-free`)

Причина: владелец 01.01.2027 хочет увидеть не только рендер, но и
**сколько компьюта** реально тратит наш GA/GPU-стек: массовые операции
`Cl(4,1,0)` (CGA) через собственный GA IR → lowering → PTX на RTX 3060,
с parity CPU↔GPU и честными метриками. Это же показывает путь к
конформным деформациям тканей (T-088 — R&D, честно: это не cloth-солвер,
а доказательство массового конформного преобразования точек/сфер на GPU).

## Ограничения
- Файл (только он): новый `3tone/examples/ga_cga_bench.rs` (пример CLI;
  менять Cargo.toml не нужно — examples discover автоматически).
  Без lib.rs/ga_backend/* /platform_cuda/cga_gpu/cga_showcase/main.rs/
  editor/docs/git: активный T-303c правит ga_backend, T-313 — новый
  cga_showcase/platform_cuda/lib; ваш пример использует только уже
  публичный API `threetone::ga_backend::*` и `threetone::platform_cuda`.
  Если публичный API уже меняется T-303c и временно не компилируется —
  не трогать чужие файлы, сообщить/повторить.
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe` (в примере-бенчмарке
  `Instant` допустим, но без паник/`unwrap` в рантайме CLI — ошибки
  печатать и exit 2).

## Задача
1. Пример `ga_cga_bench.rs` (аргументы `--count <n>`, `--repeat <r>`,
   `--entry`, возможно `--gpu`/`--cpu`; разумные дефолты, напр. 1 000 000
   элементов) строит через публичный API `ga_backend` модуль OGON IR/IR
   для `Cl(4,1,0)` CGA:
   - применение CGA-версора (sandwich `S * p * reverse(S)`, либо цепочка
     `GeomMul`/`Sandwich`/`Exp` + новые multivector ops, если T-303c уже
     доступны) к массиву конформных точек/сфер: модуль батчится через
     `execute_module_gpu_batch` по n элементов (входы `[n][params]`,
     слоты/выходы) — реальный GPU-путь CUDA/PTX;
   - эталон CPU (`CpuRuntime`/`execute_module_batch*` по lowered IR);
   - проверка parity GPU↔CPU (допуск задокументирован; арифметика exact,
     sin/cos — в допуске) и детерминизм повтора;
   - метрики: n, params, инстансы/операции IR на элемент, точное число
     GA/скалярных операций (посчитать из lowered IR), wall-time GPU/CPU
     (несколько повторов, min/avg/median), элементы/сек, оценка
     throughput (например млн blаде-операций/сек или MFLOP-эквивалент по
     числу f32-операций в lowered IR — честно формулировать, без
     «GPU FLOPS» из воздуха), ускорение CPU/GPU, device/driver.
     Время GPU: допустим wall-time вокруг синхронного GPU-вызова; если
     в platform_cuda появится events API (T-313) — можно использовать
     только если он публичный и компилируется, иначе wall-time.
   - вывод — компактная читаемая таблица/строки (русские подписи),
     exit 0; ошибки/нет GPU → typed DriverUnavailable/сообщение, exit 2,
     без паники. `--help`.
2. Проверки: `cargo run --example ga_cga_bench -- --count 65536 --repeat 3`
   (реальный RTX 3060, реальные метрики), больший прогон (например
   1 000 000 — если быстро, зафиксировать факт в отчёте), `cargo check
   --example ga_cga_bench`, `cargo clippy --all-targets -- -D warnings`
   (0 ошибок в вашем файле; внешние активные T-303c/T-313 игнорируй/
   сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check --example
   ga_cga_bench`, rustfmt `examples/ga_cga_bench.rs`. Отчёт по Agents.md
   с фактическими метриками (n, GPU ms, элементы/с, CPU ms, ускорение,
   device, parity), рисками; без мусора/отчётов в repo.
