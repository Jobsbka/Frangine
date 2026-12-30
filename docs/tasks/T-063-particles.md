# T-063 — Система частиц: детерминированная CPU-симуляция на GA/моторах

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Исполнитель: Arena Agent (внешний бесплатный, ветка
`arena/b4801730-frangine`, коммит `6daa9f5`), запущен 30.12.2026 14:39,
ветка запушена 15:04 GMT+3 (были повторные отклонения сервиса AI;
файлы созданы в ветке и забраны/проверены владельцем). P1. Основание:
обратная связь владельца по DEMO-002/003
(«система частиц … надо расширять и довозить»), `docs/DEMOS.md` DEMO-003,
`docs/ANIMATION_RESEARCH.md` (не-MVP, production-grade).

## Цель
Новый модуль `3tone/rust/src/particles.rs` (+ строка `pub mod particles;` в
`lib.rs`; другие файлы не трогать): production-grade детерминированная
CPU-симуляция частиц без аллокаций в горячем шаге и без сторонних
зависимостей: конфиг эмиттера (лимиты/валидация), пул частиц фиксированной
ёмкости, детерминированный RNG (свой, seed), спавн (rate + burst),
интеграция (гравитация/сопротивление), кривые размера/цвета/поворота,
время жизни, статистика; эмиттер в мире через `Motor`/GA (позиция/направление
через `Motor::apply_point`/`transform_direction`), без `Quaternion`/`Matrix4`
math path. Рендер-билборды/интеграция в DEMO — отдельным инкрементом
(T-063b/DEMO-003), но API должен отдавать видимые частицы для рендера.

## Объём (только `3tone/rust/src/particles.rs` новый + `pub mod particles;`
в `3tone/rust/src/lib.rs`; другие файлы/docs не трогать)
1. **Константы/лимиты:** `MAX_PARTICLES` (напр. 65_536), `DEFAULT_CAPACITY`
   или capacity задаётся в `new` (1..=MAX_PARTICLES, иначе типизированная
   ошибка), `PARTICLES_VERSION` не обязателен.
2. **`ParticleConfig`/`EmitterConfig`** (Clone/Debug/PartialEq; `Default`):
   - `capacity: usize`/`max_particles` (1..=MAX_PARTICLES);
   - `emit_rate: f32` (частиц/сек, finite >= 0);
   - `burst_count: u32` (опционально; burst-спавн);
   - `lifetime_range: [f32; 2]` (сек, finite >0, min<=max);
   - `speed_range: [f32; 2]` (м/с, finite >=0, min<=max);
   - `direction: [f32; 3]` (нормализуемое направление; zero -> ошибка),
     `cone_angle_degrees: f32` (0..=180, finite);
   - `position_jitter: [f32; 3]` (радиусы/амплитуды, finite >=0);
   - `gravity: [f32; 3]` (м/с², finite);
   - `drag: f32` (1/с, finite >=0);
   - `size_start`/`size_end` (finite >=0);
   - `color_start`/`color_end`: `[f32; 4]` (RGBA finite, 0..=1 clamp или
     проверка? — валидировать finite, clamp 0..=1 при спавне/выборке),
   - `rotation_range`/`angular_velocity_range` (рад/с, опционально);
   - `seed: u64` (детерминированный RNG; 0 допустим).
   - `validate(&self) -> Result<(), ParticleError>` — все проверки
     (NaN/Inf/отрицательные/диапазоны/zero direction/cone/лимиты);
     `ParticleError` (Debug/Clone/PartialEq/Display+Error): `InvalidCapacity`,
     `InvalidRate`, `InvalidLifetime`, `InvalidSpeed`, `InvalidDirection`,
     `InvalidConeAngle`, `InvalidJitter`, `InvalidGravity`, `InvalidDrag`,
     `InvalidSize`, `InvalidColor`, `InvalidRotation`, `NonFiniteDelta`,
     `CapacityExceeded`/`InvalidConfig` и т.п. — без паник.
3. **Детерминированный RNG** (приватный, напр. SplitMix64/PCG/xorshift64*):
   `next_u64`, `next_f32` в `[0,1)`, диапазоны `[min,max]`, сфера/конус
   (равномерно по телесному углу или документированный детерминированный
   метод; учитывать pole/zero direction), без `rand`/системного времени/
   `HashMap`; одинаковый seed + одинаковые вызовы -> бит-в-бит одинаковые
   значения.
4. **`Particle`** (Clone/Copy?/Debug/PartialEq): `alive: bool`,
   `position: [f32;3]`, `velocity: [f32;3]`, `age: f32`, `lifetime: f32`,
   `size: f32`, `rotation: f32`, `angular_velocity: f32`, `color: [f32;4]`
   (или геттеры; поля pub или методы — документировать), `seed`/индексы не
   обязательны. Позиция — world space (или emitter-local с `Motor`? —
   выбрать: эмиттер задаёт `Motor`-позу, спавн-позиция = pose.apply_point
   локального джиттера, направление = pose.transform_direction(local dir);
   симуляция в world space; документировать).
5. **`ParticleSystem`** (или `ParticleEmitter`): `new(config: ParticleConfig)
   -> Result<Self, ParticleError>` (валидация, preallocate пул ровно
   capacity — аллокация только здесь); `emit_burst(&mut self, count: u32) ->
   Result<usize, ParticleError>`/`spawn(count)`; `set_emitter_pose(&mut
   self, pose: Motor) -> Result<(), ParticleError>` (finite; pose эмиттера);
   `update(&mut self, dt: f32) -> Result<UpdateStats, ParticleError>`
   (dt finite >=0; если paused/rate=0 — без спавна; accumulator rate*dt;
   **без аллокаций/Vec::push/String/HashMap в update**; интеграция
   semi-implicit Euler или аналитический drag — задокументировать формулу:
   `v += (gravity - drag*v)*dt`, `p += v*dt`; детерминированный порядок
   обхода индексов; обновление age/lifetime, size/color/rotation по
   `age/lifetime` (clamp), удаление по истечении (alive=false);
   спавн в свободные слоты с курсором/поиском, при переполнении — не
   превышать capacity, считать `dropped`/`rejected` в статистике; RNG
   используется только при spawn; никакого `Instant::now()`); `reset()` (все dead, rng/seed/
   accumulator сброшены к началу); `pause/resume`/`paused` (опционально);
   `particles(&self) -> &[Particle]`, `alive_count()`, `capacity()`,
   `config()`, `emitter_pose()`; `spawn_one`/внутренние helper'ы; видимые
   частицы для рендера: `particles()`/`alive_count()` + опционально
   `fill_render_instances(&self, out: &mut [ParticleInstance]) -> Result<usize,
   ...>` где `ParticleInstance { position, size, rotation, color }` (без
   аллокаций; capacity out проверяется) — для T-063b/демо.
   - **Детерминизм:** при одинаковых config/seed/pose/dt последовательность
     состояний бит-в-бит одинакова; `update` с фиксированным шагом 1/60
     1000 раз — finite/без паник/стабильное число живых; `reset` возвращает
     точно начальное состояние (тот же первый кадр).
   - **Лимиты/транзакционность:** ошибки validation/dt не меняют состояние;
     count спавна ограничивается capacity (переполнение -> счётчик dropped,
     не паника и не рост пула).
6. **Оформление/проверки:** doc-комментарии на английском (формулы
   интеграции, RNG, интерполяция size/color, pose/GA, детерминизм, лимиты,
   zero-alloc update, не-MVP: лимиты расширяемы). MSRV 1.70, zero-deps,
   без `unsafe`/`#[allow]`/`unwrap()`/`expect()`/`panic!`/`TODO` в
   библиотечной части (в тестах `unwrap` можно). Тесты `#[cfg(test)]`:
   - validate: все ошибки конфига (capacity 0/>MAX, NaN/Inf/отрицательные
     rate/lifetime/speed/jitter/gravity/drag/size/color, min>max, zero
     direction, cone<0/>180, невалидный pose?); ошибки не меняют систему;
   - детерминизм: два `ParticleSystem` с одинаковым seed/config/pose дают
     бит-в-бит одинаковые частицы после 1000 фиксированных шагов; разные
     seed различаются; reset -> повтор первого кадра;
   - спавн: emit_rate 60/сек за 1 сек ~60 частиц (с допуском на accumulator),
     rate=0 -> 0, burst_count -> ровно burst (в пределах capacity),
     переполнение capacity -> dropped/alive<=capacity без паники;
     lifetime истекает -> alive=false и слоты переиспользуются;
   - движение: gravity без drag — аналитическая проверка `p(t)`/`v(t)`
     (допуск 1e-3) на 1-шаговом/нескольких шагах; drag уменьшает скорость
     (знак/монотонность/аналитика если возможно); direction/cone: частицы
     внутри конуса (угол <= cone/2 + допуск), pose `Motor` translation/
     rotation корректно двигает/вращает спавн (point/direction через GA);
   - кривые: size/color/rotation интерполируются по age/lifetime, на
     границах clamp, значения finite/в color 0..1; fill_render_instances
     без аллокаций/проверка capacity;
   - нагрузка: capacity 4096, 1000 шагов — конечные значения, alive <=
     capacity, без NaN; dt=0/NaN/Inf/negative -> ошибка/без изменений;
   - `cargo test --lib particles::`, `cargo test --lib` (745+),
     `cargo check`, `cargo clippy --lib --tests -- -D warnings` (0 ошибок),
     rustfmt `rust/src/particles.rs rust/src/lib.rs`. Полные гейты не
     запускай; commit не делай; отчёт по Agents.md с временем, API/
     формулами/тестами и рисками.

## Результат приёмки (T-063)
- `particles.rs` (новый модуль, `pub mod particles;` в `lib.rs`):
  `MAX_PARTICLES=65_536`, `DEFAULT_CAPACITY=1024`; `ParticleError`
  (Display+Error, все `Invalid*`/`NonFiniteDelta`/`CapacityExceeded`/
  `InvalidPose`/`InvalidConfig`); `ParticleConfig` + `validate`/`is_valid`
  (capacity, emit_rate, burst_count, lifetime/speed/size/rotation ranges,
  cone, jitter, gravity, drag, directions, color, seed — finite/диапазоны).
- Собственный детерминированный SplitMix64 RNG (`next_u64`/`next_f32`,
  диапазоны, solid-angle cone sampling, pole-safe basis; без rand/времени/
  HashMap); `Particle { alive, position, velocity, age, lifetime, size,
  rotation, angular_velocity, color }`; `ParticleInstance`, `UpdateStats`.
- `ParticleSystem::new(config)` — единственная аллокация (preallocate пул
  ровно capacity); `emit_burst`/`spawn`/`burst`, `set_emitter_pose(Motor)`
  (GA `Motor::apply_point`/`transform_direction`), `update(dt)` (dt finite
  >=0; paused no-op; semi-implicit Euler `v += (gravity - drag*v)*dt`,
  `p += v*dt`; age/lifetime; интерполяция size/color/rotation; удаление
  по lifetime; переиспользование слотов; rate accumulator; переполнение ->
  dropped-счётчик, не паника; без аллокаций/Vec::push/String/HashMap в
  update), `reset` (RNG/seed/accumulator/counters/paused; pose/config
  сохраняются), `pause`/`resume`, геттеры particles/alive_count/capacity/
  config/emitter_pose/счётчики, `fill_render_instances(&mut [ParticleInstance])`
  без аллокаций (CapacityExceeded без частичной записи).
- 22 теста `particles::` (валидация всех ошибок, детерминизм 1000 фикс-
  шагов/разные seed/reset, rate 60/сек ~60, burst/переполнение/lifetime/
  переиспользование, аналитика gravity/drag, cone/direction/pose Motor,
  кривые size/color/rotation, fill_render_instances, capacity 4096/1000
  шагов, NaN/Inf/negative dt, Display/Error/source);
  `cargo test --lib particles::` — 22 passed; `cargo test --lib` — 828
  passed; `cargo clippy --lib --tests -- -D warnings` — 0; rustfmt ok.
- Источник: Arena Agent PR/ветка `arena/b4801730-frangine` (6daa9f5);
  локально перенесены `particles.rs` и строка `pub mod particles;` в
  `lib.rs`, проверено владельцем.
- Не сделано/дальше: рендер-билборды/инстансинг/шейдер частиц и
  интеграция в `arena_demo.rs`/DEMO-003 (T-063b — отдельная задача);
  коллизии/материалы/JSON-сериализация — позже.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/`#[allow]`/
  новые зависимости/правки вне `particles.rs`/`lib.rs`.
- RNG на системном времени/`HashMap`/недетерминированный порядок; аллокации/
  `Vec::push` в `update`; отсутствие валидации config/dt (NaN/Inf/отрицательные
  проходят молча); превышение capacity/паника при переполнении; нет
  интерполяции size/color/rotation или нет удаления/переиспользования слотов;
  `Quaternion`/`Matrix4` math path вместо `Motor`; тесты только на happy path/
  без детерминизма/аналитики движения/переполнения/ошибок.

## Не-цели
- GPU/инстансинг/шейдеры частиц (T-063b/позже), интеграция в `arena_demo.rs`
  и DEMO-003 (отдельные задачи), коллизии с геометрией/материалами (позже),
  сохранение в JSON/бинарный формат (при необходимости отдельно).
