# T-044b — Renderable/RenderScene на GA-моторах

Статус: done (принято 30.12.2026; полные гейты — в конце смены). P0
(миграция 3D на GA, ADR-011 п.5, T-044). Зависит от T-040/T-043/T-044a (done).
Получено: 2026-12-30 00:05 GMT+3. Возвращено: 2026-12-30 00:06 GMT+3.
Длительность (факт): 1 мин.

## Результат приёмки
- `render.rs`: `Renderable.transform: Motor` (object-to-world, источник
  истины), `Renderable::new/identity/model_matrix`, `TransformError`
  (`InvalidPose`/`NonFiniteMatrix`), `RenderSceneError::InvalidTransform`;
  `RenderScene::validate` проверяет представимость позы; `record` получает
  GPU-матрицу `motor.to_matrix()` до записи в `CommandBuffer` (транзакционно,
  ошибки overflow/невалидной позы без мутации буфера).
- `headless.rs::record_scene` использует `model_matrix()` с транзакционной
  проверкой; тесты обновлены/добавлены (identity/translation/rotation/
  composition, эквивалентность apply_point, overflow, порядок команд).
- GPU-контракты `DrawCommand`/`Renderer`/`Mat4` не менялись; 2D `Transform2D`
  не трогался; `cargo test --lib` — 210 passed.

## Цель
Хранить трансформ `Renderable` как `Motor` (rigid pose объект-в-мир), а
`Mat4` model-матрицу получать только на границе `RenderScene::record` /
`DrawCommand::DrawIndexed` (GPU-контракт). 2D `Transform2D` игрового слоя не
трогаем (осознанная граница; 2D-GA — отдельное решение).

## Текущее состояние
- `render.rs`: `Renderable { mesh: ResourceHandle, material: ResourceHandle,
  transform: Mat4 }`; `RenderScene::add`, `validate`, `record(...)` пишет
  `DrawCommand::DrawIndexed { model: renderable.transform, ... }`.
- `headless.rs` (`record_scene`, тесты), `render.rs::tests` конструируют
  `Renderable { transform: identity() }`; `native.rs::SceneApp` использует
  DrawCommand напрямую (не Renderable) — проверить и обновить только если
  нужно.
- `ga.rs`: `Motor` (identity/translation/rotation/from_matrix/to_matrix/
  compose/apply_point), `Motor::to_matrix` возвращает column-major `Mat4`.

## Объём
1. `Renderable` хранит `transform: Motor` (или `pose: Motor` с сохранением
   имени `transform` для минимальной миграции; выбери и задокументируй) —
   единый источник истины; `Renderable::new(mesh, material, motor)` /
   `Default`/identity помощники, `model_matrix(&self) -> Result<Mat4, ...>`
   (или кэшируемый `to_matrix`) — граница для GPU.
2. `RenderScene::validate` проверяет представимость позы (например,
   `to_matrix`/finite; при необходимости добавь типизированную ошибку
   `InvalidTransform` или используй существующую; не паниковать).
3. `RenderScene::record`: model-матрица для `DrawCommand::DrawIndexed` —
   `motor.to_matrix()` (ошибка -> `RenderSceneError` с понятным вариантом);
   порядок команд/транзакционность сохранить (при ошибке буфер не меняется).
4. Обновить все использования `Renderable` в `render.rs`, `headless.rs`
   (tests/record_scene), других модулях (найди grep'ом). Не ломать
   `native.rs`/GL/backend API; при необходимости добавить helper-конверсии, но
   `Renderer`/`DrawCommand` оставить на Mat4 (граница GPU).
5. Тесты:
   - `Renderable` с Motor(identity/translation/rotation/composed) ->
     `record` даёт ожидаемую model-матрицу (сравнение с Motor::to_matrix) и
     корректные команды; `apply_point`/model matrix эквивалентность;
   - ошибки/невалидные позы/overflow -> ошибка без изменения CommandBuffer;
   - существующие render/headless тесты обновлены и зелёные;
   - `record_scene` в headless работает.
6. Файлы: `render.rs`, при необходимости `headless.rs` (только использования
   Renderable/тесты), другие только если компиляция требует (не менять
   платформы/GL). Не трогать docs/CHANGELOG/README/ga.rs/main.rs. Без
   зависимостей/unsafe, MSRV 1.70. Локально: rustfmt, `cargo test --lib
   render::`, `cargo test --lib headless::`, `cargo test --lib`, `cargo check`.
   Отчёт по Agents.md с временем.

## Не-цели
- Переводить 2D `Transform2D`/game на GA; менять GPU-контракты; трогать
  platform_gl/platform_*.
