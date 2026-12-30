# T-062c — FBX Model hierarchy, `GlobalSettings` и RotationOrder/transform helpers

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 15:06 GMT+3. Возвращено: 2026-12-30 15:22 GMT+3.
Длительность (факт): 16 мин (бесплатная модель
`opencode/deepseek-v4.1-flash-free#max`).

## Результат приёмки (T-062c)
- `fbx.rs`: `FBX_KTIME_TICKS_PER_SECOND=46186158000`; `FbxRotationOrder`
  (Xyz/Xzy/Yzx/Yxz/Zxy/Zyx/SphericXyz; from_code/code/as_str/Display;
  разбор из P-записей/прямых узлов); `euler_degrees_to_motor` (6 порядков,
  `R = Rc·Rb·Ra`, только `Motor::rotation`/`compose`, finite/NaN/
  SphericXyz/Ga -> типизированные ошибки);
  `FbxAxisSystem` (up/front/coord axis 0..=2, signs ±1, validate, new,
  Default Y+/Z+/X+); `FbxGlobalSettings` (unit_scale_factor,
  original_unit_scale_factor, axis_system, time_span_start/stop, validate,
  canonical_unit_scale=unit/100, Default; `parse_fbx_global_settings` с
  Properties70/60, Original* fallback, defaults);
  `FbxTransform` (translation/rotation_degrees/scaling, rotation_order,
  pre/post rotation, rotation/scaling offset/pivot, geometric T/R/S,
  inheritance_type; Properties70/60 и прямые узлы; finite/InheritType 0..=2;
  is_simple()), `FbxModel { id, name, subtype, parent: Option<i64>,
  transform } + local_rigid_motor(unit_scale)` (T*unit_scale + R(order),
  T.compose(R); advanced/scaling!=1/невалидный unit_scale ->
  UnsupportedTransform/InvalidTransform),
  `FbxHierarchy { global, models } + roots()/find_by_id()/find_by_name()` +
  `parse_fbx_hierarchy` (все Objects/Model, порядок Objects, OO child→parent,
  parent id 0 = scene root -> None, unknown parent/duplicate id/multiple
  parents/cycles (self/2/3/длинные, итеративно) -> ошибки, MAX_FBX_MODELS=
  4096, санитизация имён ≤128/fallback model_<i>); новые FbxError с
  Display/Error::source; parse_fbx_meshes/materials не сломаны.
- 29 новых тестов `fbx::` (всего 67): 6 RotationOrder golden/ошибки,
  GlobalSettings синтетика/fallback/ошибки, hierarchy (LimbNode/Null/Mesh,
  Properties70/прямые узлы, advanced transforms, local_rigid_motor,
  multiple roots, unknown parent/duplicates/cycles, лимит, усечения),
  cat.fbx gracefully-skip: UnitScaleFactor=1.0, Original=1.0, UpAxis=1/+1,
  FrontAxis=2/+1, CoordAxis=0/+1, TimeSpanStart=0, Stop=46186158000,
  canonical_unit_scale=0.01; 1 Model id 810690937 name "material" subtype
  "Mesh" parent None translation [0,0,0] scaling [100,100,100]
  rotation≈[-4.325711e-6,0,0] RotationOrder=XYZ, local_rigid_motor ->
  UnsupportedTransform (scaling != 1); `cargo test --lib fbx::` — 67
  passed; `cargo test --lib` — 857 passed; `cargo clippy --lib --tests -- -D
  warnings` — 0; rustfmt ok.
- Риски/замечания: два gracefully-skip теста на реальном `cat.fbx` в
  локальной среде (файл присутствует) добавляют ~14 с к `cargo test --lib`
  (на чистом CI без файла пропускаются); полное запекание FBX transform с
  non-uniform scale/pivots/geometric в вершины/суставы — следующий этап
  (T-062d/импортёр); parent id 0 трактуется как scene root (задокументировано
  и покрыто тестом).
Основание: `docs/ANIMATION_RESEARCH.md` §2.1/§2.5/§7.1 (T-062c),
`docs/tasks/T-062a-fbx-importer.md`, T-062b (`fbx.rs` материалы/блобы).
Зависит от T-062a/T-062b (в main). Файл: только `3tone/rust/src/fbx.rs`.

## Цель
Расширить `fbx.rs`: разбор `GlobalSettings` (единицы/оси/TimeSpan),
`Objects/Model` (все значимые узлы, не только Mesh), иерархии по
`Connections OO` с обнаружением циклов/битых ссылок, всех FBX transform
свойств (`Lcl T/R/S`, `RotationOrder`, `PreRotation`/`PostRotation`,
`RotationOffset`/`RotationPivot`, `ScalingOffset`/`ScalingPivot`,
`GeometricTranslation`/`Rotation`/`Scaling`, `InheritType`), и GA-хелпер
`euler_degrees_to_motor` для 6 порядков Эйлера + `local_rigid_motor` для
простых TRS. `parse_fbx_meshes`/`parse_fbx_materials` и их тесты не ломать;
`cat.fbx` проверяется (graceful skip при отсутствии). Всё без копирования
R-блобов/без паник, MSRV 1.70, zero-deps.

## Факты по `cat.fbx` (проверено)
`GlobalSettings/Properties70`: `UpAxis=1` (+Y), `FrontAxis=2` (+Z),
`CoordAxis=0` (+X), `UnitScaleFactor=1.0`, `OriginalUnitScaleFactor=1.0`,
`TimeSpanStart=0`, `TimeSpanStop=46186158000`. `Objects/Model`: id
`810690937`, имя `material`, subtype `Mesh`, `Lcl Scaling=(100,100,100)`,
`Lcl Rotation≈(-4.325711e-6,0,0)`, `Lcl Translation` отсутствует (default
0); связь `OO` Geometry→Model (id 20811875→810690937), корневого родителя
у Model нет.

## Объём (только `3tone/rust/src/fbx.rs`; тесты в `#[cfg(test)]` там же)
1. **`FbxRotationOrder`** (Copy/Debug/PartialEq/Eq): `Xyz`, `Xzy`, `Yzx`,
   `Yxz`, `Zxy`, `Zyx`, `SphericXyz`; `from_code(u32) -> Result<Self,
   FbxError>` (0..=6, иначе типизированная ошибка), `code()`, `as_str()`;
   `parse_rotation_order` из свойства (int/double/enum — документировать).
2. **GA-хелпер Эйлера:** `pub fn euler_degrees_to_motor(rotation_degrees:
   [f32; 3], order: FbxRotationOrder) -> Result<Motor, FbxError>`:
   - finite-проверка; `SphericXyz` -> `FbxError::UnsupportedRotationOrder`
     (или аналог) без паники;
   - 6 порядков: зафиксируй и задокументируй композицию (для `XYZ`:
     `R = Rz · Ry · Rx` при применении к вектору-столбцу, т.е. сначала X,
     затем Y, затем Z; в `Motor`: `rz.compose(&ry)?.compose(&rx)` —
     проверить тестами на точках); XZY/YZX/YXZ/ZXY/ZYX аналогично
     «порядок применения A,B,C => R = Rc·Rb·Ra» (или общепринятая
     Autodesk convention — зафиксировать в doc и покрыть golden-тестами);
   - без Quaternion/Matrix4 в новой логике, только `Motor::rotation`/
     `compose`; ошибки `GaError` -> `FbxError::Ga`/аналог (типизированно).
   - тесты: для всех 6 порядков известные повороты (например, 90° вокруг
     X и Y) -> `apply_point` на тестовых точках совпадает с ручным
     матричным/векторным расчётом (допуск 1e-4); нулевые углы -> identity;
     NaN/Inf -> ошибка; SphericXyz -> ошибка.
3. **`FbxAxisSystem`/`FbxGlobalSettings`** (Clone/Debug/PartialEq):
   - `FbxAxisSystem { up_axis: u8, up_axis_sign: i8, front_axis: u8,
     front_axis_sign: i8, coord_axis: u8, coord_axis_sign: i8 }` (или enum
     Axis X/Y/Z + знак; валидировать ось 0..=2, знак ±1; default по FBX
     — Y up/+1, Z front/+1, X coord/+1);
   - `FbxGlobalSettings { unit_scale_factor: f32 (или f64), original_unit_scale_factor,
     axis_system: FbxAxisSystem, time_span_start: i64, time_span_stop: i64 }`;
     `unit_scale_factor` finite >0; `original_unit_scale_factor` finite >0
     (default 1.0); `time_span_start/stop` finite/int i64, start<=stop
     (default 0/46186158000); `canonical_unit_scale(&self) -> f32`
     (`unit_scale_factor / 100.0`, метры; документировать, что это
     единицы файла, а `Model Lcl Scaling` — отдельный множитель);
     `axis_system` геттеры/валидация;
   - `parse_fbx_global_settings(data: &[u8]) -> Result<FbxGlobalSettings,
     FbxError>` (нет GlobalSettings/Properties70 -> default с
     документированием или ошибка? — рекомендуется default FBX с
     валидацией; отсутствующие свойства берут default; битые типы/границы
     -> FbxError; читать `P`-записи `UnitScaleFactor`, `OriginalUnitScaleFactor`,
     `UpAxis`/`UpAxisSign`, `FrontAxis`/`FrontAxisSign`, `CoordAxis`/
     `CoordAxisSign`, `OriginalUpAxis`/`OriginalFrontAxis` (если нет
     UpAxis — fallback на Original*), `TimeSpanStart`/`TimeSpanStop`).
4. **`FbxModel`/`FbxTransform`/иерархия:**
   - `FbxTransform` (Clone/Debug/PartialEq; default FBX):
     `translation: [f32;3]` (0), `rotation_degrees: [f32;3]` (0),
     `scaling: [f32;3]` (1), `rotation_order: FbxRotationOrder` (Xyz),
     `pre_rotation_degrees: [f32;3]`, `post_rotation_degrees: [f32;3]`,
     `rotation_offset: [f32;3]`, `rotation_pivot: [f32;3]`,
     `scaling_offset: [f32;3]`, `scaling_pivot: [f32;3]`,
     `geometric_translation: [f32;3]`, `geometric_rotation_degrees: [f32;3]`,
     `geometric_scaling: [f32;3]` (1), `inheritance_type: u32` (0..=2?,
     валидировать/документировать), `has_advanced_transforms: bool` или
     метод `is_simple()` (все pre/post/pivots/offsets/geometric — default,
     scaling == [1,1,1], inherit == 0); все компоненты finite (NaN/Inf ->
     ошибка); парсинг `Properties70`/`Properties60` и прямых дочерних узлов
     (`Lcl Translation/Rotation/Scaling` уже есть в `fbx.rs`; добавить
     `RotationOrder`, `PreRotation`, `PostRotation`, `RotationOffset`,
     `RotationPivot`, `ScalingOffset`, `ScalingPivot`,
     `GeometricTranslation/Rotation/Scaling`, `InheritType` — типы
     int/double/enum, аккуратно);
   - `FbxModel { id: i64, name: String, subtype: String (очищенный
     `subtype` `"Mesh"`/`"LimbNode"`/`"Null"`/...), parent: Option<i64>,
     transform: FbxTransform }` (достаточно `parent: Option<i64>`; или
     `children` — не обязательно); санитизация имени как в mesh/material
     (≤128/fallback `model_<i>`); `FbxModel::local_rigid_motor(&self,
     unit_scale: f32) -> Result<Motor, FbxError>`: если `!transform.is_simple()`
     или `unit_scale` не finite/>0 -> `UnsupportedTransform`/
     `InvalidTransform` (типизированно, документировать); иначе
     `T*unit_scale -> translator`, `R(order) -> euler_degrees_to_motor`,
     `Motor = translation.compose(&rotation)` (T*R — rotation first then
     translation, как `Motor::from_axis_angle`); scaling не входит (Motor
     rigid; для cat.fbx scaling 100 — вызывающий учитывает отдельно/
     unit_scale); тесты golden.
   - `FbxHierarchy`/`FbxSceneNodes` (Clone/Debug/PartialEq):
     `global: FbxGlobalSettings`, `models: Vec<FbxModel>` (в порядке
     `Objects`/id или топологически — детерминированно), `roots()`/
     `find_by_id(id)`/`find_by_name(name)` helpers; `parse_fbx_hierarchy
     (data: &[u8]) -> Result<FbxHierarchy, FbxError>`:
     * `Objects/Model` все subtype (Mesh/LimbNode/Null/и др.), id/имя/
       subtype/transform (Properties70/Properties60 или прямые узлы);
     * `Connections` `OO`: Model→Model (child→parent) — построить
       `parent`; игнорировать `OP`/связи с не-Model; неизвестный parent id
       -> `UnknownParent { model, parent }` или parent=None с
       предупреждением? — выбрать: ошибка `InvalidHierarchy`/типизированная
       (для production-строгости лучше ошибка, если parent id задан, но
       отсутствует среди Model; документировать); дубли/несколько
       родителей -> ошибка; **циклы** (self-parent/взаимный/длинный) ->
       `HierarchyCycle` без бесконечного цикла/паники; root — parent=None
       (может быть несколько корней — допустимо в FBX-сцене; документировать);
     * лимит моделей `MAX_FBX_MODELS` (напр. 4096) -> `TooManyModels`/
       `LimitExceeded`; `MAX_FBX_MODEL_NAME_CHARS=128`;
     * битый файл/усечения/невалидный transform -> FbxError; без паник;
     * `FbxTransform`/`FbxModel`/`FbxHierarchy` `to_import_hint`? — не
       обязательно; достаточно публичных полей/геттеров.
   - существующие `parse_fbx_meshes`/`parse_fbx_materials` не ломать;
     `parse_model_transform` можно переиспользовать/расширить (помнить,
     что `FbxMesh`-поля `translation/rotation_degrees/scale` уже публичны —
     их семантику сохранить).
5. **Тесты (`#[cfg(test)]` в `fbx.rs`; синтетический builder + реальный
   `cat.fbx` graceful skip):**
   - `euler_degrees_to_motor`: все 6 порядков golden (90° X/Y/Z и
     комбинации, точки), zero/identity, NaN/Inf, SphericXYZ -> ошибка;
   - GlobalSettings: синтетика с P-записями (все поля, Original* fallback,
     defaults при отсутствии, NaN/negative UnitScaleFactor, неверные оси/
     знаки, TimeSpanStart>Stop -> ошибки; типы int/double/enum); на
     `cat.fbx` (если есть): UnitScaleFactor=1.0, UpAxis=1/+1, FrontAxis=2/
     +1, CoordAxis=0/+1, TimeSpanStart=0, TimeSpanStop=46186158000,
     canonical_unit_scale=0.01;
   - FbxHierarchy: синтетика root→mid→child (LimbNode/Null/Mesh), parent
     ids, имена/сабтипы, transform поля (Properties70 и прямые узлы,
     PreRotation/PostRotation/Pivots/Geometric/InheritType), local_rigid_motor
     golden (translation/rotation/order/unit_scale; advanced/scale ->
     ошибка), несколько корней, дубль/несколько родителей, неизвестный
     parent id, self-parent/циклы (2/3 узла) -> ошибка без зависания,
     >MAX_FBX_MODELS, битые типы/усечения; на `cat.fbx`: 1 Model id
     810690937, name "material", subtype "Mesh", parent None, scaling
     [100,100,100], rotation≈[-4.325711e-6,0,0], translation [0,0,0],
     local_rigid_motor? — scaling !=1 => UnsupportedTransform или
     документированный результат (уточнить);
   - существующие 38 тестов `fbx::` (meshes/materials) зелёные;
     `cargo test --lib fbx::`, `cargo test --lib` (828+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0 ошибок), rustfmt
     `rust/src/fbx.rs`. Полные гейты не запускай; commit не делай; отчёт
     по Agents.md с временем/API/тестами/результатом cat.fbx/рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/`#[allow]`/
  новые зависимости/правки вне `fbx.rs`.
- Только Mesh-модели (теряются LimbNode/Null/промежуточные узлы); парсинг
  только по именам вместо `Connections OO`; отсутствие cycle detection
  (зависание/переполнение стека); фиксированный XYZ и игнор RotationOrder;
  без учёта `PreRotation`/`PostRotation`/pivots/geometric/InheritType
  (молчаливое отбрасывание); `Quaternion`/`Matrix4` math path в
  `euler_degrees_to_motor`/`local_rigid_motor`; путаница `UnitScaleFactor`
  и `Lcl Scaling`; паника на битом файле/NaN; поломка `parse_fbx_meshes`/
  `parse_fbx_materials`; тесты только на happy path/без cat.fbx.

## Не-цели
- Skin/Cluster/весовая привязка (T-062d), анимационные кривые (T-062e),
  запекание полного FBX transform с non-uniform scale/pivots в вершины
  (интеграция/следующий этап), ASCII FBX, материалы/текстуры (T-062b уже
  сделаны), JSON-сериализация.
