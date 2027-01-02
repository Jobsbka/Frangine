# T-333c — VFX-001c: CUDA/PTX compute-ядро интеграции частиц (реальный RTX/GPU паритет)

Контекст: требование владельца — production-путь на реальном железе (NVIDIA
RTX 3060, CUDA/PTX); CPU — только reference. `particles.rs` (T-333a) имеет
`ParticleSystem`/`ParticleConfig`/`Particle`/пресеты/OGON snapshot; T-333b
делает GL-рендер частиц. Нет GPU-compute шага симуляции частиц. Нужно
CUDA/PTX-ядро интеграции частиц (до `MAX_PARTICLES` = 65 536) с реальным
запуском на RTX 3060 и паритетом с CPU-формулой `particles.rs`
(`v += (gravity - drag * v) * dt`, `pos += v * dt`, age/lifetime/alpha?
изучи `particles.rs` `update`), zero-deps, safe Rust вне platform_*.rs,
typed ошибки, без unwrap/expect/TODO/новых allow.

## Файлы (только эти)
- `3tone/rust/src/cuda_particles.rs` (новый)
- `3tone/rust/src/lib.rs` (только добавить `pub mod cuda_particles;` в
  алфавитном месте; не трогать чужие строки; там уже есть `cuda_grade`/
  `material_graph`/`video`)
**НЕ трогать** `particles.rs` (T-333a готова; только читать), `shader.rs`/
`platform_gl.rs`/`headless.rs`/`render.rs` (T-333b), `gltf.rs`/`assets.rs`
(T-326j), `physics.rs` (T-325f), `material_graph.rs` (T-338b4), `audio*`/
`platform_wasapi.rs`/`main.rs` (T-320i), `cuda_grade.rs`, `examples/editor/*`,
docs, git. Новый unsafe не добавлять; использовать существующий public API
`platform_cuda` (`CudaContext`/`CudaModule::load_ptx`/`CudaFunction::launch`/
`CudaBuffer::alloc_f32/copy_from_f32/copy_to_f32`/`CudaArg`/`cuda_probe`).

## Задача
1. Изучить `particles.rs` (`Particle` поля: position/velocity/age/lifetime/
   color/size/rotation/...; `ParticleSystem::update(dt)` точную формулу
   интеграции/затухания/размера/цвета, gravity/drag/лимиты; `MAX_PARTICLES`),
   `platform_cuda.rs`, `cga_gpu.rs` (паттерн PTX 8.0/sm_80 строки, launch,
   probe/skip), `cuda_grade.rs` (T-322d — образец нового CUDA-модуля,
   обработки ошибок/тестов/паритета).
2. В `cuda_particles.rs`:
   - Типы/ошибки: `CudaParticleError` (`Display`/`Error`/`source`,
     NotAvailable/Cuda/InvalidInput/InvalidConfig/Limit/NonFiniteInput/
     OutputMismatch и т.п.); лимиты (<= MAX_PARTICLES, конечные dt/gravity/
     drag, checked размеры SoA/AoS буферов).
   - Публичный API (SoA или AoS — выбери и задокументируй; удобнее SoA
     буферы f32: position xyz, velocity xyz, age, lifetime (+ rotation/
     angular velocity/размер/цвет, если покрываешь — минимум pos/vel/age/
     lifetime/rotation)):
     - `GpuParticleConfig`/`GpuParticleStepParams { dt, gravity [f32;3],
       drag }` + валидация;
     - `GpuParticleBuffers` (host-структуры/SoA Vec f32, создание из
       `&ParticleSystem`? если просто — `from_system(&ParticleSystem)` /
       `to_system`? не обязательно; минимум `GpuParticleState` с векторами) +
       `step_gpu(&GpuParticleStepParams, &GpuParticleState) ->
       Result<GpuParticleState, CudaParticleError>`: создаёт CUDA-контекст/
       загружает PTX/копирует SoA в device/`launch` (1 thread на частицу,
       256 threads/block, grid по ceil(n/256))/синхронизирует/копирует
       обратно; пустой список частиц → пустой результат без launch/panic;
       `cuda_particles_available()/probe`.
     - PTX kernel: обновление по формуле `particles.rs` (velocity +=
       (gravity - drag*velocity)*dt; position += velocity*dt; age += dt;
       rotation += angular_velocity*dt; если в CPU есть другая семантика —
       сверься с `particles::ParticleSystem::update`, чтобы паритет был по
       факту; dead/expired частицы: политика — помечать age>=lifetime или
       сохранять; задокументируй, что делает GPU step (напр. интегрирует
       все слоты; удаление/спавн — CPU/отдельный этап). `ex2`/обычная
       арифметика f32; без div-by-zero (drag clamp/формула).
   - Тесты:
     - CPU-only: валидация ошибок (NaN/Inf dt/gravity/drag, negative dt?
       (dt>=0), > MAX_PARTICLES, неверные длины, пустой, NotAvailable путь
       не паникует), PTX строка непустая/NUL/.entry/.version.
     - Реальный CUDA (на этой машине RTX 3060, тест должен фактически
       запускаться и печатать/проверять; если CUDA недоступна — корректный
       skip с сообщением, но здесь ожидается реальный запуск): паритет с
       CPU reference (реализуй в модуле `cpu_step_reference` с той же
       формулой) для 1, 7, 256, 257, 1024, 65536 частиц, dt/gravity/drag
       разные (0 drag, большой drag, отрицательная gravity, нулевая),
       допуск (цель <=1e-4 отн./абс; фактическую дельту приведи);
       детерминизм двух запусков; результат != вход при активном dt;
       проверка нескольких блоков; приведи фактические max_abs_diff/время
       (можно замерить `Instant`/CudaEvent, фактические цифры в отчёт).
     - `cargo test --lib cuda_particles::`, `cargo check`, rustfmt, clippy по
       модулю, MSRV 1.70; если общий crate ломается чужими WIP — изолированная
       копия (с `platform_cuda.rs`/`particles.rs` из рабочего дерева) и
       фактический вывод; полные гейты не запускать.
3. Ограничения: zero-deps; MSRV 1.70; safe Rust (FFI через platform_cuda);
   без паник/переполнений; без новых allow.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (обязательно фактические результаты CUDA-запуска:
устройство/паритет/время/размеры), риски/что не покрыто (интеграция в
ParticleSystem/спавн/GPU-рендер — позже). Без коммитов/push.
