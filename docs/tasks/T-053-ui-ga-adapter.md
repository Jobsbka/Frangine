# T-053 — GA-адаптер UI: точки/трансформации/clip/hit-test на GA (2D-граница)

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 00:44 GMT+3. Возвращено: 2026-12-30 00:46
GMT+3. Длительность (факт): 2 мин.

## Результат приёмки
- `ui_ga.rs`: `GaUiPoint`/`GaUiRect` (валидация, corners TL/TR/BR/BL,
  contains_local включительно, intersect только положительная площадь),
  `GaUiTransform` (translation/rotation/scale; жёсткая часть — `Motor`
  rotation([0,0,1], angle) + translation, `apply_point`/`apply_vector`/
  `apply_rect_corners`; масштаб — документированный осевой dilation `T*R*S`;
  `compose`/`inverse` возвращают `InvalidTransform` для непредставимого
  non-uniform scale + неосевого поворота; `inverse_apply_point` работает для
  всех валидных `T*R*S`), `GaUiClip` (обратная GA-трансформация + локальный
  rect с допуском 1e-4 на границе; `intersect_with` — консервативный AABB,
  явно задокументировано), `UiGaError: Display + Error + source + From<GaError>`.
- Соглашения: логические пиксели/y вниз; `+90°` вокруг `+Z` переводит
  (1,0)->(0,1) (как `Motor::rotation([0,0,1], PI/2)`); scale `1e-4..=1e4`;
  без аллокаций в apply_point/contains_point/apply_vector; без unsafe/
  зависимостей/unwrap в библиотечном коде.
- 15 тестов `ui_ga::` (identity/translation/rotation/scale/T*R*S/углы/вектор,
  compose/inverse/inverse_apply_point, rect contains/intersect/corners, clip
  внутри/снаружи/граница/поворот 45°/scale/translation, ошибки NaN/Inf/scale/
  size/overflow, Display/source/From, детерминизм bit-identical);
  `cargo test --lib` — 352 passed; `cargo clippy --lib --tests -- -D warnings`
  — 0 ошибок.
- Принятые ограничения: публичные поля `GaUiPoint`/`GaUiRect` (методы
  защищены проверками); `compose/inverse` ограничены формой `T*R*S`;
  `intersect_with` — AABB-аппроксимация, не polygon clip; интеграция с
  `ui_core`/UI-054 — отдельный шаг после ревью UI-050.
Основание: решение владельца продукта (30.12.2026) в ADR-012:
UI внутри — тоже GA-модель движка; геометрия/трансформации/hit-test/clip
выражаются через GA (2D-проективная подалгебра / ограничение PGA3D на
плоскость z=0), а наружу в `UiDrawList`/Renderer отдаётся только пиксельная
граница. ADR-013/`docs/GA_OBJECT_ALGEBRA.md`. Зависит от T-040/T-043 (done);
не зависит от `ui_core` (интегрируется в UI-054/T-053b).

## Цель
Новый zero-dependency модуль `3tone/rust/src/ui_ga.rs`: GA-адаптер для
внутренней 2D-геометрии UI поверх `Pga3d`/`Motor`:
- точки/прямоугольники/углы — через `Pga3d::point(x, y, 0.0)` и GA-операции;
- жёсткие трансформации (перенос/поворот вокруг Z) — `Motor` (сэндвич);
- **масштаб** — скалярный/осевой dilation (не rigid-мотор; документировать:
  `Motor` не умеет non-uniform scale, поэтому scaling применяется как
  линейный GA-оператор над координатами до/после мотора);
- clip-проверка/hit-test — через обратную трансформацию GA-точки и проверку
  локального прямоугольника; `to_quad` — проекция GA-углов в логические
  пиксели (граница для `UiDrawList`/UI-054).
Никаких сторонних зависимостей/строковых ID/глобального состояния.

## Объём (новый файл `3tone/rust/src/ui_ga.rs` + одна строка
`pub mod ui_ga;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `GaUiPoint { x: f32, y: f32 }` (finite-валидация; `new`, `to_array`,
     `apply_transform`?); `GaUiRect { x: f32, y: f32, width: f32, height: f32 }`
     (finite, width/height > 0; `new`, `contains_local`, `corners() ->
     [GaUiPoint; 4]` в порядке TL/TR/BR/BL, `intersect(&other) ->
     Option<GaUiRect>` для axis-aligned clip).
   - `GaUiTransform { translation: [f32; 2], rotation: f32, scale: [f32; 2] }`
     (или приватные поля + конструкторы/геттеры; валидация: все finite,
     scale components > 0 и в разумных пределах (например `1e-4..=1e4` или
     документированный лимит), rotation finite (не ограничивать по
     величине? нормализовать или просто finite; задокументируй; лучше
     принимать любой finite, вычислять cos/sin через f64 при необходимости);
     * `identity()`, `translation(tx, ty) -> Result<Self, UiGaError>`,
       `rotation(angle) -> Result<Self, UiGaError>`,
       `scale(sx, sy) -> Result<Self, UiGaError>`,
       `new(translation, rotation, scale) -> Result<Self, UiGaError>`;
     * `compose(&self, rhs: &Self) -> Result<Self, UiGaError>` (сначала
       применяется `rhs`, затем `self`; порядок/формула задокументированы;
       композиция scale/rotation/translation должна быть согласована с
       `apply_point`: `compose(a,b).apply_point(p) == a.apply_point(b.apply_point(p))`
       для представимых трансформаций; если комбинировать rotation+non-uniform
       scale в одном `scale=[sx,sy]` — честно задокументируй, что `GaUiTransform`
       представляет affine-преобразование вида `T * R * S` (translation после
       rotation, rotation после осевого scale), и проверь тестами
       `apply_point`/`inverse`/`compose` для этой формы);
     * `inverse(&self) -> Result<Self, UiGaError>` (обратимая для
       положительных scale; проверить `inverse.apply_point(apply_point(p)) ≈ p`);
     * `apply_point(&self, point: GaUiPoint) -> Result<GaUiPoint, UiGaError>`
       — через GA: точка `Pga3d::point(x, y, 0.0)`, осевой dilation
       `(x*scale.x, y*scale.y)` (документировать как линейный GA-оператор),
       затем `Motor::rotation([0,0,1], rotation)` + `Motor::translation(tx,ty,0)`
       (`compose`/`apply_point`), извлечь x/y; проверить finite; ошибки GA
       маппить;
     * `inverse_apply_point`/через `inverse().apply_point`;
     * `apply_rect_corners(&self, rect: &GaUiRect) -> Result<[GaUiPoint; 4], UiGaError>`
       (TL/TR/BR/BL после трансформации; для boundary/quad);
     * `apply_vector(&self, v: [f32;2]) -> Result<[f32;2], UiGaError>` (без
       переноса: scale+rotation, через GA-вектор/Motor.transform_direction;
       для scale — скалярно; проверить finite) — для направлений/нормалей.
   - `GaUiClip { rect: GaUiRect, transform: GaUiTransform }`:
     * `new(rect, transform) -> Result<Self, UiGaError>`;
     * `contains_point(&self, world_point: GaUiPoint) -> Result<bool, UiGaError>`
       — обратная трансформация точки в локальные координаты клипа и
       `rect.contains_local(local)`; граница включительная (задокументируй);
     * `intersect_with(&self, other: &GaUiClip) -> Result<Option<GaUiRect>,
       UiGaError>` или axis-aligned пересечение clip-прямоугольников в
       мировых координатах/локальных — выбери простой, документированный и
       протестированный вариант (например, `GaUiClip::contains_point` для
       одной клип-области + `GaUiRect::intersect` для AABB; не обещай
       произвольного polygon clip, если не реализуешь).
   - `UiGaError`: `Display + Error` (+ `From<GaError>`/`source`),
     `NonFinite`, `InvalidSize`, `InvalidScale`, `InvalidTransform`,
     `NumericOverflow`, `Ga(GaError)` (или эквивалент; без паник).
2. **GA-требования**: жёсткая часть — только `Pga3d`/`Motor` (точки
   `Pga3d::point`, поворот/перенос сэндвичем/`Motor::apply_point`, направления
   `transform_direction`); допускаются скалярные проверки/композиции после
   GA-операций. Не вводить второй quaternion/vector-путь; `Mat4` не нужен.
   Все публичные методы — детерминированные, без аллокаций в `apply_point`/
   `contains_point`/`apply_vector`, checked/finite-проверки, лимиты.
3. **Тесты** (`#[cfg(test)]`, строгие аналитические):
   - identity; translation (2,3) точки (1,1) -> (3,4); rotation 90° вокруг Z:
     (1,0)->(0,1) (или (0,-1)? — согласуй с `Motor::rotation([0,0,1], PI/2)`
     и задокументируй ориентацию); scale (2,3) на (1,1)->(2,3);
     non-uniform scale + rotation + translation (порядок T*R*S) на точках/
     углах rect; `apply_rect_corners` TL/TR/BR/BL; `apply_vector` не зависит
     от translation;
   - `compose`: `a.compose(b).apply_point(p) == a.apply_point(b.apply_point(p))`
     на наборе точек/трансформаций; `inverse` round-trip для представимых
     трансформаций (identity/translation/rotation/scale и комбинаций);
     `inverse` и `compose` проверяют ошибки scale/finite;
   - `GaUiRect`: contains_local (внутри/на границе/снаружи), intersect
     (пересечение/касание/нет/клamp); corners;
   - `GaUiClip`: точка внутри/снаружи с identity/translation/rotation/scale
     трансформацией; включительная граница; NaN/Inf -> ошибка; hit-test
     прямоугольника, повёрнутого на 45° (точка, которая в AABB, но вне
     повёрнутого прямоугольника -> false; точка внутри повёрнутого -> true);
   - ошибки: NaN/Inf в точке/rect/transform/scale, width/height <=0, scale=0/
     отрицательный/огромный/слишком малый, rotation NaN/Inf, overflow при
     применении (огромные координаты -> конечный результат или
     `NumericOverflow` по политике), `Display`/`Error`/`source`;
   - детерминизм; отсутствие `unwrap()`/`panic!`/`unsafe`/`#[allow]` в
     библиотечном коде; `cargo test --lib` зелёные; `cargo clippy --lib
     --tests -- -D warnings` — 0 ошибок.
4. **Оформление**: doc-комментарии на английском; контракт координат
   (логические пиксели, y вниз как в UI; rotation вокруг Z, знак как у
   `Motor::rotation([0,0,1], angle)`), порядок T*R*S, dilation vs motor,
   включительность границ clip, граница `to_quad` — в module docs. Файлы
   только `ui_ga.rs` + строка в `lib.rs`; не трогай docs/CHANGELOG/README/
   другие модули. Без зависимостей/unsafe, MSRV 1.70. Локально: rustfmt,
   `cargo test --lib ui_ga::`, `cargo test --lib`, `cargo check`,
   `cargo clippy --lib --tests -- -D warnings`. Полные гейты не запускай.
   Отчёт по Agents.md с временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне разрешённого
  объёма.
- Трансформации в обход GA (чистые matrix/quaternion формулы, дублирующие
  `Motor`), неверный порядок T*R*S/знак поворота, отсутствие валидации
  scale/NaN/overflow, паника на вырожденном scale.
- Тесты только на happy path; нет тестов на поворот+scale+clip/hit-test,
  compose/inverse, ошибки, границы.

## Не-цели
- Интеграция в `ui_core.rs` (UI-050, ветка Arena) и `UiDrawList` (UI-054) —
  отдельный шаг после ревью `ui_core`; polygon clipping/arbitrary clipping
  masks; 3D-перспектива UI; анимации/трансформационные стеки (UI-052+).
