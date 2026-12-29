# T-045 — Миграция звука/пространственных формул на GA

Статус: todo (после T-041/T-043; можно совмещать с T-042 Doppler). P0.
ADR-011 п.5. Центральный матаппарат: позы, направления, затухание, панорама.

## Цель
Перевести `spatial.rs` (и связанные аудио-формулы) на `Motor`/`Pga3d` из
`ga.rs`, сохранив real-time инварианты (без аллокаций/локов/паник в `process`),
существующие публичные API и точность/детерминизм существующих тестов.

## Текущее состояние
- `spatial.rs`: `Spatializer` хранит listener_position, orientation
  (forward/up/right), source_position как `[f32;3]`, считает relative
  direction через вычитание/dot/cross, gains через cos/sin pan, distance/rear
  attenuation; `SpatialProcessor` адаптирует к AudioProcessor.
- `ga.rs`: `Motor` (translation/rotation/from_axis_angle/apply_point/
  transform_direction после T-043; композиция), `Pga3d` point/plane/vector.
- `audio_graph::AudioStage::Spatial` сериализует позиции/ориентации.

## Объём
1. **`Spatializer` на GA**:
   - Внутреннее состояние: `listener_pose: Motor`, `source_pose: Motor`
     (или эквивалент); listener/source positions/orientation выводятся из
     моторов, а не хранятся дублирующими массивами.
   - Добавить API `set_listener_pose(Motor) -> Result<...>`,
     `set_source_pose(Motor)`, геттеры поз (возвращать `Motor`/копию);
     существующие `set_listener_position`, `set_listener_orientation`,
     `set_source_position` реализовать через моторы (`translation`,
     `rotation`/матрица→мотор) и сохранить валидацию/ошибки `SpatialError`.
   - Расчёт relative-направления/расстояния/панорамы/заднего затухания через
     GA-операции (сэндвич/точки/плоскости/направления; без ad-hoc дублирующей
     векторной математики) с теми же коэффициентами, что сейчас (чтобы
     существующие тесты/аудио-выходы остались эквивалентными в пределах
     допуска). Явно задокументировать соглашения (какая ось forward/right/up,
     знак pan, rear attenuation, дистанционное затухание).
   - Валидация: non-finite/вырожденные позы/оси -> `SpatialError` без
     изменения предыдущего состояния (атомарно); допустимые tolerance.
2. **Real-time**: `SpatialProcessor::prepare/process/reset` без аллокаций,
   локов, паник; `gains()` остаётся детерминированным; никаких новых
   выделений в `process`.
3. **Audio graph/preset**: проверить совместимость `AudioStage::Spatial`
   (`audio_graph.rs`) с новым `Spatializer`: сериализация/сборка работают как
   раньше; при желании добавить опциональные поля позы-мотора, но не ломать
   schema v1 (обратная совместимость или новая версия с тестами).
4. **Тесты в `spatial.rs`**:
   - существующие тесты (centered source, right pan, rear attenuation,
     orientation rotation, invalid pose) остаются зелёными (возможно с
     допусками, не ослаблять смысл);
   - новые: `set_listener_pose(Motor)`/`set_source_pose(Motor)` эквивалентны
     позиционным сеттерам для одинаковой позы; композиция поворота+переноса
     даёт ожидаемое направление/панораму; `transform_direction`/точки
     корректно влияют на pan/distance; ошибки non-finite/нулевой оси
     атомарны; `SpatialProcessor` одиночный/стерео/моно без регрессий.
5. **Файлы**: `spatial.rs` (основное), при необходимости `audio_graph.rs`
   (только совместимость/тесты) и `ga.rs` только если не хватает helper'а из
   T-043 (лучше сначала T-043). Не трогай docs/CHANGELOG/README. Без
   зависимостей/unsafe, MSRV 1.70; локальные проверки: rustfmt,
   `cargo test --lib spatial::`, `cargo test --lib audio`, `cargo check`.
   Отчёт по Agents.md с временем.

## Не-цели
- Doppler/скорость звука — T-042 (после GA-миграции); рендер/меши — T-044.
- Ломать `AudioSpec`/`SpatialProcessor` контракт или вводить аллокации.

## Критерии приёмки
- Звук внутренне использует GA-позы/операции, а не параллельную векторную
  математику; поведение существующих тестов сохранено; ревью владельца.
