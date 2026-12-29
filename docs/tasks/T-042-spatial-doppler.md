# T-042 — Spatial audio: Doppler-фактор и скорость звука (GA)

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 00:32 GMT+3. Возвращено: 2026-12-30 00:32
GMT+3. Длительность (факт): 1 мин.

## Результат приёмки
- `spatial.rs`: константы `DEFAULT_SPEED_OF_SOUND=343.0`,
  `MIN/MAX_SPEED_OF_SOUND=1..=100000`, `MIN/MAX_DOPPLER_FACTOR=0.05..=20.0`;
  `SpatialError::{InvalidSpeedOfSound, InvalidVelocity}`;
  `Spatializer::{set_speed_of_sound, speed_of_sound, set_doppler_enabled,
  doppler_enabled, set_listener_velocity, listener_velocity,
  set_source_velocity, source_velocity, doppler_factor}` и делегирующие
  обёртки `SpatialProcessor`; `AudioProcessor::process` не изменён
  (gain-only, без аллокаций).
- **Уточнение знака формулы (ревью):** `u` направлен от слушателя к
  источнику, поэтому классическая формула — `factor = (c + v_l·u) /
  (c + v_s·u)`: источник, движущийся к слушателю, имеет `v_s·u < 0` и
  знаменатель `c - |v_s·u|` -> `factor > 1` (приближение повышает частоту);
  удаление -> `< 1`. В исходном черновике ТЗ знак в формуле был ошибочным,
  примеры/требования были верными; субагент исправил формулу корректно.
- `doppler_factor`: disabled/нулевые скорости/совпадающие позиции -> `1.0`;
  `u`/проекции через `Pga3d` (вектор/нормализация/геометрическое
  произведение); знаменатель `<= 1e-6` или нефинитный результат ->
  `InvalidVelocity`; clamp `MIN..=MAX`; без аллокаций; формула/единицы/знак
  задокументированы.
- 21 тест `spatial::` (disabled, знаки/формулы на +X/-X, оба движутся,
  поперечная скорость=1, наклонный вектор/проекция, скорость звука 340/343,
  границы/ошибки без мутации, NaN/Inf, совпадающие позиции, clamp,
  v_s>=c -> InvalidVelocity, делегирование процессора, Display/Error);
  `cargo test --lib` — 286 passed; `cargo clippy --lib --tests -- -D warnings`
  — 0 ошибок.
- Задокументированное ограничение: `doppler_factor()` — чистый запрос для
  масштабирования частоты/скорости воспроизведения хостом; автоматический
  pitch-shift/resampling в gain-only `process` не входит (отдельная задача).
Основание: легаси `3tone/src/sound/ga_spatial.hpp/.cpp`
(`setSpeedOfSound`, `setDopplerEnabled`, скорость звука по умолчанию 343.0),
`docs/LEGACY_ANALYSIS.md` (§3, T-033/T-042), ADR-011 (GA-математика).
Зависит от T-040/T-045 (done). Файлы: только `3tone/rust/src/spatial.rs`
(и, при необходимости, docs/CHANGELOG/README не трогать — их обновит владелец).

## Цель
Добавить в `Spatializer`/`SpatialProcessor` скорость звука и Doppler-фактор
(приближение/удаление источника и слушателя) на GA-геометрии, как в легаси
`ga_spatial`, не ломая существующие API/тесты и real-time инварианты.
Автоматический pitch-shift/resampling не входит в задачу (см. не-цели):
`doppler_factor()` — это коэффициент масштабирования частоты/скорости
воспроизведения для хоста/источника; `process_mono_to_stereo`/`SpatialProcessor`
остаются gain-only без аллокаций/состояния.

## Объём (`3tone/rust/src/spatial.rs`)
1. Константы (pub с doc):
   - `DEFAULT_SPEED_OF_SOUND = 343.0`, `MIN_SPEED_OF_SOUND = 1.0`,
     `MAX_SPEED_OF_SOUND = 100_000.0` (м/с);
   - `MIN_DOPPLER_FACTOR`/`MAX_DOPPLER_FACTOR` (например `0.05`/`20.0`) —
     защитный clamp от сингулярности.
2. `SpatialError`: добавить варианты `InvalidSpeedOfSound`, `InvalidVelocity`
   (Display уже через Debug-формат; проверь/дополни при необходимости);
   никаких паник.
3. `Spatializer` (поля с дефолтами: `speed_of_sound = 343.0`,
   `doppler_enabled = false`, `listener_velocity = [0,0,0]`,
   `source_velocity = [0,0,0]`):
   - `set_speed_of_sound(f32) -> Result<(), SpatialError>` (finite,
     `MIN..=MAX`, при ошибке не мутирует), `speed_of_sound() -> f32`;
   - `set_doppler_enabled(bool)`, `doppler_enabled() -> bool`;
   - `set_listener_velocity(Point3)`, `set_source_velocity(Point3)` (finite,
     при ошибке не мутируют), геттеры `listener_velocity()`,
     `source_velocity()`;
   - `doppler_factor(&self) -> Result<f32, SpatialError>`:
     * если `!doppler_enabled` или обе скорости нулевые — `1.0`;
     * `u` — единичное GA-направление от слушателя к источнику (мировые
       позиции из поз `apply_point([0,0,0])`; разность как `Pga3d::vector`,
       нормализация GA; при `|d| <= 1e-6` — `1.0` без деления на ноль);
     * проекции скоростей через GA: `v_l·u`, `v_s·u` (скалярная часть
       геометрического произведения / эквивалент на `Pga3d`);
     * формула классического Doppler:
       `factor = (c + v_l·u) / (c + v_s·u)`, где `u` направлен от слушателя
       к источнику (источник, движущийся к слушателю: `v_s·u < 0` ->
       знаменатель `c - |...|` -> factor > 1; слушатель, движущийся к
       источнику: `v_l·u > 0` -> числитель `c + ...` -> factor > 1);
       (знак в формуле исправлен при приёмке — см. раздел результата);
     * если знаменатель `<= 1e-6` (источник движется к слушателю со
       скоростью >= c — нефизично) -> `Err(SpatialError::InvalidVelocity)`;
     * clamp factor в `MIN_DOPPLER_FACTOR..=MAX_DOPPLER_FACTOR`; проверить
       finite, иначе `InvalidVelocity`; при ошибке не паниковать;
     * задокументировать формулу/знак/единицы/политику clamp в doc-комментарии
       (и в module docs).
4. `SpatialProcessor`: делегирующие обёртки `set_speed_of_sound`,
   `speed_of_sound`, `set_doppler_enabled`, `doppler_enabled`,
   `set_listener_velocity`, `set_source_velocity`, `doppler_factor` (API
   `AudioProcessor::process` не менять; gain-only, без аллокаций).
5. Тесты (`#[cfg(test)]`, аналитические):
   - disabled (даже при скоростях) -> 1.0;
   - источник на +X от слушателя (`u=+X`): `v_s=(-10,0,0)` -> factor
     `c/(c-10)` > 1; `v_s=(+10,0,0)` -> `c/(c+10)` < 1; слушатель
     `v_l=(+10,0,0)` -> `(c+10)/c` > 1; `v_l=(-10,0,0)` -> `(c-10)/c` < 1;
     оба одновременно — произведение/формула;
   - поперечная скорость (перпендикулярно u) -> 1.0; наклонный вектор
     (например, источник (3,4,0), скорость вдоль/против направления) —
     проверка проекции `cos`/нормировки;
   - `set_speed_of_sound`: валидное значение меняет фактор (например, 340 ->
     точные дроби), границы `MIN..=MAX`; NaN/Inf/0/отрицательное/слишком
     большое -> `InvalidSpeedOfSound`, прежнее значение сохраняется;
   - `set_listener_velocity`/`set_source_velocity`: NaN/Inf -> `InvalidVelocity`
     без мутации; нормальные значения сохраняются;
   - совпадающие позиции -> 1.0; экстремальная скорость источника
     (c-1) -> clamp `MAX_DOPPLER_FACTOR`; `v_s >= c` к слушателю ->
     `InvalidVelocity`; конечный результат всегда finite;
   - `SpatialProcessor` делегирование и что `process` по-прежнему работает
     (существующие тесты зелёные);
   - существующие тесты `spatial::` и все `cargo test --lib` зелёные;
     `Display`/`Error` для новых ошибок; отсутствие `unwrap()` в библиотечном
     коде.
6. **GA**: вычисления направления/проекций — через `Pga3d`/GA-операции
   (не вводить отдельный параллельный мат-аппарат; существующие helper'ы
   `cross/normalize` для ориентации не ломать). Никаких аллокаций в
   `process`/`gains`/`doppler_factor`.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `spatial.rs`.
- Неверный знак/направление Doppler (проверка: приближение -> factor > 1,
  удаление -> factor < 1), деление на ноль/NaN при совпадающих позициях или
  `c=0`, паника/бесконечность при v>=c, отсутствие clamp/ошибок.
- Аллокации/состояние/локи в `AudioProcessor::process`, поломка существующих
  тестов/API.
- Тесты только на happy path; отсутствие тестов на знак, границы, ошибки,
  disabled, поперечную скорость и clamp.

## Не-цели
- Автоматический pitch-shift/resampling в `process_mono_to_stereo`/
  `SpatialProcessor` (нужен stateful-ресемплер с буфером/задержкой —
  отдельная задача); изменение `SpatialGains`/структуры `SpatialProcessor`
  ломающим API способом; другие файлы.
