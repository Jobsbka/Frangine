# T-044a — Камера на GA (Motor-поза), view — граница для backend

Статус: done (принято 30.12.2026; полные гейты — в конце смены). P0
(миграция 3D на GA, ADR-011 п.5, T-044). Зависит от T-040/T-043/T-045 (done).
Получено: 2026-12-30 00:03 GMT+3. Возвращено: 2026-12-30 00:03 GMT+3.
Длительность (факт): <1 мин.

## Результат приёмки
- `render.rs::Camera`: хранит `pose: Motor` (camera-to-world, forward -Z,
  up +Y, right +X) + кэш `view` и `projection`; `Default` identity.
- `look_at` строит rigid позу через `Motor::from_matrix`, `view` из
  `pose.inverse().to_matrix()`; сохранены `CameraError::DegenerateView` и
  транзакционность; `set_perspective`, `view()/projection() -> &Mat4`
  без изменений API.
- Добавлены `pose()`, `set_pose(Motor)` с валидацией/транзакционностью.
- Тесты: 10 render (эквивалентность look_at эталонной view-матрице,
  set_pose/axis-angle, композиция, Default, ошибки degenerate/NaN/overflow без
  мутации, RenderScene::record с GA-камерой); `cargo test --lib` — 206 passed.

## Цель
Перевести `render.rs::Camera` на `Motor` из `ga.rs` как единственный источник
позы камеры; `view`-матрица и `projection` остаются границей для GPU
(`Renderer`/`DrawCommand::SetCamera`), но вычисляются из мотора.

## Текущее состояние
- `Camera { view: Mat4, projection: Mat4 }`; `set_perspective`, `look_at`,
  `view()`, `projection()`; используется в `native.rs`, `render.rs::record`,
  тестах; `RenderScene::record` пишет `SetCamera`.
- `ga.rs`: `Motor::from_matrix/to_matrix/inverse/compose/from_axis_angle/slerp`.

## Объём
1. Внутреннее состояние камеры: `pose: Motor` (camera-to-world; локальный
   forward = -Z, up=+Y, right=+X, как в OpenGL/нашей `look_at`), кэш
   `view: Mat4`, `projection: Mat4`. `Default` = identity.
2. `look_at(eye, center, up)` строит rigid позу (side/corrected_up/-forward +
   eye) через `Motor::from_matrix` (или эквивалент), сохраняет существующие
   проверки/ошибки `CameraError::DegenerateView` и транзакционность (при ошибке
   не менять состояние). `view()` вычисляется из `pose.inverse().to_matrix()`
   и должен совпадать со старым `look_at` (тест эквивалентности с допуском).
3. Публичные GA-методы: `pose(&self) -> Motor`, `set_pose(Motor) ->
   Result<(), CameraError>` (валидировать finite/валидность мотора,
   транзакционно), можно `translate/rotate` (через compose), если чисто;
   `set_perspective` без изменений. `view()`/`projection()` сохраняют
   сигнатуры `-> &Mat4`.
4. Тесты в `render.rs`: старые тесты зелёные; `look_at` эквивалентность
   view-матрице (набор eye/center/up); `set_pose(Motor::from_axis_angle(...))`
   даёт ожидаемые view/точки; композиция поз; `Default`; ошибки
   degenerate/NaN/невалидный мотор не меняют предыдущую позу/view;
   `RenderScene::record` с камерой работает как раньше.
5. Файлы: только `3tone/rust/src/render.rs`. Не трогать docs/CHANGELOG/README/
   main.rs/platform_gl.rs/ga.rs/другие. Без зависимостей/unsafe, MSRV 1.70.
   Локально: rustfmt, `cargo test --lib render::`, `cargo test --lib`,
   `cargo check`. Отчёт по Agents.md с временем.

## Не-цели
- Менять `Renderer`/backend/GL; менять `Renderable`/сцену (T-044b);
  projection на GA (перспективная проекция остаётся матрицей на границе).
