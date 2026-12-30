# T-062d — FBX Skin/Cluster: Deformer, веса control points, bind-матрицы и CP→vertex mapping

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 16:36 GMT+3. Возвращено: 2026-12-30 16:46 GMT+3.
Длительность (факт): 10 мин (платный субагент; каркас ранее писался
бесплатными моделями).

## Результат приёмки (T-062d)
- `fbx.rs`: `FbxMesh.control_point_indices` (CP→vertex remap для fan/UV-
  разрезов; длина == vertices; значения < CP count; helper
  `control_point_of_vertex`/`validate_control_point_indices`),
  `FbxSkinningType {Linear,Rigid,DualQuaternion}` (Default Linear, parse/as_str),
  `FbxLinkMode {Normalize,TotalOne,Additive}` (Default Normalize, parse),
  `FbxCluster { link_model_id, indexes, weights, transform, transform_link,
  transform_associate_model, link_mode }` (column-major [f32;16], checked
  double→f32, длины/индексы/веса/уникальность индексов, `weight_for`),
  `FbxSkin { geometry_id, skinning_type, clusters,
  control_point_influences }`, `parse_fbx_skinning(data)` (Deformer Skin/
  Cluster, OO Skin→Geometry/Cluster→Skin/Cluster→Model, ошибки
  SkinMissingGeometry/DuplicateSkinForGeometry/ClusterMissingSkin/
  UnknownClusterLink/InvalidSkinConnection/MultipleParents/дубли id,
  идемпотентные дубли OO, лимиты MAX_FBX_SKINS/MAX_FBX_CLUSTERS_PER_SKIN/
  MAX_FBX_CLUSTER_WEIGHTS, пусто/без Deformer -> Ok(vec![])); FbxError новые
  варианты Display/Error/source; `parse_fbx_meshes`/`materials`/`hierarchy`
  не сломаны.
- Исправлен баг в синтетических тестах (неверное кодирование последнего
  индекса квада `-4` → CP 3 вместо завершения; заменено на корректный
  `[0,1,-3,0,2,3,-2]`, 7 вершин, `control_point_indices == [0,1,2,0,2,3,1]`);
  clippy-замечания fbx.rs устранены без `#[allow]` (derive Default +
  задействованы импорты/helper в тестах); добавлены недостающие тесты по ТЗ
  (ошибки/лимиты/мутации/усечения/пустой файл/несколько Skin/BlendShape
  игнор/weight_for/control_point_influences/Display/source).
- Проверки (в изолированной temp-копии с HEAD-версиями чужих файлов, т.к.
  T-063b параллельно правил render/shader/platform_gl/headless):
  `cargo test --lib fbx::` — 83 passed (включая реальный cat.fbx);
  `cargo test --lib` — 913 passed; `cargo check --all-targets` — ok;
  rustfmt ok; clippy — в fbx.rs 0, остаётся pre-existing large_enum_variant
  в platform_gl.rs (чинить в полных гейтах/отдельно).
- Реальный cat.fbx: `parse_fbx_skinning` — 0 скинов; `parse_fbx_meshes` —
  1 меш, 1 470 774 вершины, control_point_indices.len == 1 470 774, все
  < 382 588, 382 588 уникальных CP (первый 6108, последний 374 611).
- Риски/замечания: глобальный лимит MAX_FBX_CLUSTER_OBJECTS=16384
  практически недостижим раньше MAX_FBX_NODES (защитный); полная
  конвертация FBX-весов в `skinning::SkinWeights`/`SkeletonAsset` и
  bind-палитру — следующий интеграционный этап; в основном дереве на
  момент возврата временно не собиралось из-за T-063b (проверено в
  temp-копии; после T-063b повторить локальные проверки).
Основание: `docs/ANIMATION_RESEARCH.md` §2.1/§7.1 (T-062d),
T-062a/T-062c (`fbx.rs`: парсер, mesh/model/material/hierarchy), T-071/
T-072 (`skeleton.rs`/`skinning.rs` — целевые структуры для интеграции).
Зависит от T-062a/T-062c (в main). Файл: только `3tone/rust/src/fbx.rs`.

## Цель
Расширить `fbx.rs`: разбор `Deformer (Skin)` / `Deformer (Cluster)`
(`Indexes`/`Weights`/`Transform`/`TransformLink`/`TransformAssociateModel`,
`SkinningType`, `LinkMode`), связей `OO` Skin→Geometry, Cluster→Skin,
Cluster→Model(LimbNode), и **маппинга control points → выходные вершины**
(UV-разрезы: одна control point -> несколько выходных вершин с одинаковыми
весами). `parse_fbx_meshes`/`materials`/`hierarchy` не ломать; реальный
`cat.fbx` (без Skin — ожидается пустой результат/0 скинов). Интеграция в
`SkinWeights`/`SkeletonAsset`/рендер — следующий этап (T-062e/T-066/демо);
здесь — строгое извлечение данных и CP→vertex remap.

## Объём (только `3tone/rust/src/fbx.rs`; тесты в `#[cfg(test)]` там же)
1. **CP→vertex mapping в `FbxMesh`:** добавить публичное поле
   `pub control_point_indices: Vec<u32>` (по одному индексу control point
   на каждую выходную вершину `mesh.vertices`, та же длина; каждое значение
   `< control_point_count`, где control_point_count = число вершин
   `Vertices/3`; для fan-триангуляции/полигонов каждый выходной угол
   получает индекс той CP, на которую ссылается `PolygonVertexIndex`).
   Обновить конструктор `FbxMesh` в `parse_fbx_meshes`/тестах; существующее
   поведение полей (name/mesh/translation/rotation/degrees/scale) и 67
   тестов `fbx::` не ломать (тесты, создающие `FbxMesh` литералом, если
   есть — обновить). Валидировать длину/диапазон.
2. **Публичные типы (имена уточнить, задокументировать):**
   - `FbxSkinningType { Linear, Rigid, DualQuaternion }` (Copy/Debug/
     PartialEq/Eq; parse из `Skin` child/properties `SkinningType`
     ("Linear"/"Rigid"/"DualQuaternion" или пусто -> Linear? — default
     Linear, неизвестное -> `UnsupportedSkinningType`/типизированная
     ошибка); `as_str`).
   - `FbxLinkMode { Normalize, TotalOne, Additive }` (Copy/Eq; parse из
     `Cluster` `Properties70` `P "Mode"` string/или default Normalize;
     неизвестное -> `UnsupportedLinkMode`; документировать, что Additive/
     TotalOne сохраняются, но полная поддержка Normalize — позже).
   - `FbxCluster { pub link_model_id: Option<i64>, pub indexes: Vec<u32>,
     pub weights: Vec<f32>, pub transform: [f32; 16], pub transform_link:
     [f32; 16], pub transform_associate_model: Option<[f32; 16]>, pub
     link_mode: FbxLinkMode }` (Clone/Debug/PartialEq; матрицы column-major,
     как FBX/OpenGL; double->f32 checked finite; массивы/свойства `Indexes`
     int[], `Weights` double[]; длины равны, иначе `InvalidCluster`;
     индексы < control_point_count геометрии (если геометрия известна) или
     без проверки до привязки? — при наличии owning Geometry проверить
     `< cp_count` -> `ClusterIndexOutOfRange`; веса finite и >=0 (или
     допустить >1? — для Normalize веса обычно 0..1; принимать finite
     >=0, отрицательные/NaN/Inf -> ошибка); дубли индексов в одном
     кластере — документировать (агрегировать/ошибка; предпочтительно
     ошибка `DuplicateClusterIndex` или детерминированное суммирование —
     выбрать и покрыть тестом); `transform`/`transform_link` обязательны
     (отсутствие -> `MissingClusterTransform`), `transform_associate_model`
     опционально; проверка 16 элементов/finite).
   - `FbxSkin { pub geometry_id: i64, pub skinning_type: FbxSkinningType,
     pub clusters: Vec<FbxCluster> }` (Clone/Debug/PartialEq; geometry_id —
     id owning `Geometry`; лимиты `MAX_FBX_SKINS` (напр. 64),
     `MAX_FBX_CLUSTERS_PER_SKIN` (напр. 256), `MAX_FBX_CLUSTER_WEIGHTS`
     (напр. 1_000_000 на кластер/суммарно?) — выбрать/задокументировать;
     превышение -> `TooManySkins`/`TooManyClusters`/`LimitExceeded`).
   - `pub fn parse_fbx_skinning(data: &[u8]) -> Result<Vec<FbxSkin>,
     FbxError>`: находит `Objects/Deformer` subtype `"Skin"`/`"Cluster"`,
     `OO`-связи: Skin→Geometry (child Skin -> parent Geometry), Cluster→Skin
     (child Cluster -> parent Skin), Cluster→Model/LimbNode (child Cluster ->
     parent Model; id модели или `None`, если связи нет? — лучше
     `link_model_id: Option<i64>` и отсутствие связи -> None/или ошибка
     `ClusterMissingLink`? — выбрать: отсутствие link model допустимо как
     None с документированием; ссылка на несуществующий Model id, если
     объект Model не найден — ошибка/или всё равно id? — проверить по
     Objects/Model id; лучше типизированная ошибка `UnknownClusterLink` для
     битой ссылки, None только если связи нет); связи на неизвестные id
     пропускать/ошибаться — документировать (рекомендуется: OO связи,
     относящиеся к Skin/Cluster с неизвестным parent — ошибка
     `InvalidSkinConnection`; не относящиеся — игнор); несколько Skin на
     одну Geometry — ошибка `DuplicateSkinForGeometry` или допустимо?
     (рекомендуется ошибка/или список; документировать); Skin без
     Geometry -> `SkinMissingGeometry`; Cluster без Skin -> игнор/ошибка;
     Skin с 0 clusters допустим? (да/нет — документировать); skin/geometry
     id должны быть в Objects; циклы/дубли не паниковать; лимиты; пустой
     файл/без Deformer -> `Ok(Vec::new())`.
   - **Хелперы для весов:** `FbxCluster::weight_for(&self, control_point:
     u32) -> Option<f32>` (поиск/или BTreeMap? — для тестов/интеграции;
     можно документировать O(n) или построить `weights_for_control_point
     (&self, cp)->Option<f32>`), и, если просто, `FbxSkin::control_point_
     influences(&self, cp: u32) -> Vec<(Option<i64> / usize, f32)>`
     (детерминированный порядок кластеров; без паник; можно не делать,
     если основной API даёт clusters/indexes/weights). `FbxMesh::
     control_point_of_vertex(&self, vertex: usize) -> Option<u32>` helper.
3. **Совместимость с существующим:** `parse_fbx_meshes` заполняет
   `control_point_indices`; `parse_fbx_materials/hierarchy/global_settings`
   не меняются по семантике; `FbxError` новые варианты с Display/Error
   (Debug; source для Asset/Ga сохранить); `FbxMesh` PartialEq/Clone/Debug
   с новым полем; документация module docs обновить (Skin/Cluster subset,
   CP mapping, Transform semantics, limits).
4. **Тесты (`#[cfg(test)]`; синтетический builder + реальный `cat.fbx`
   graceful skip):**
   - синтетика 7400/7500: Geometry (Vertices/UV split/PolygonVertexIndex
     с fan-треугольниками/квадом), Model(Mesh), Deformer Skin (Linear/
     Rigid/DualQuaternion/unknown), 2+ Cluster с `Indexes`/`Weights`/
     `Transform`/`TransformLink`/`TransformAssociateModel`/Mode, Connections
     (Skin→Geometry, Cluster→Skin, Cluster→Model); проверить:
     `parse_fbx_skinning` -> geometry_id, skinning_type, 2 кластера,
     link_model_id, индексы/веса, матрицы (значения/column-major/finite),
     link_mode; `FbxMesh.control_point_indices`: для UV-разреза одна CP
     встречается в нескольких выходных вершинах, все индексы в диапазоне,
     длина == vertices; `weight_for`/`influences`; два Skin на разные
     Geometry — ок; skin без clusters/связей; отсутствие связей/неизвестные
     id/дубли/несколько родителей -> типизированные ошибки/документированное
     поведение; ошибки: длины Indexes!=Weights, индекс за границей CP,
     отрицательный/NaN/Inf вес, отсутствие Transform/TransformLink,
     не 16 элементов, NaN в матрице, неизвестный Skin/Cluster subtype
     (игнор?), Skin без Geometry, Cluster без Skin, >лимитов, битые
     усечения/мутации -> Result без паник;
   - существующие 67 тестов `fbx::` зелёные (обновить литералы FbxMesh
     при необходимости); `parse_fbx_meshes` на синтетике с Skin
     по-прежнему возвращает меш с корректным `control_point_indices`;
   - реальный `cat.fbx` (graceful skip): `parse_fbx_skinning` -> пустой
     Vec (0 скинов/кластеров), `parse_fbx_meshes` по-прежнему 1 меш
     1 470 774 вершины, control_point_indices все < 382 588 и длина ==
     1 470 774 (проверить первые/последние/уникальные CP);
   - `cargo test --lib fbx::` (67+), `cargo test --lib` (857+),
     `cargo check`, `cargo clippy --lib --tests -- -D warnings` (0 ошибок),
     rustfmt `rust/src/fbx.rs`. Полные гейты не запускай; commit не делай;
     отчёт по Agents.md с временем/API/тестами/рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/`#[allow]`/
  новые зависимости/правки вне `fbx.rs`.
- Веса по polygon vertex вместо control points (потеря весов при UV-разрезах/
  fan-триангуляции); отсутствие `control_point_indices`/неверная длина;
  нет разбора Transform/TransformLink/TransformAssociateModel или
  double->f32 без проверки; нет валидации длин/индексов/весов/лимитов;
  паника/зависание на битых связях/циклах; поломка `parse_fbx_meshes`/
  `materials`/`hierarchy`/67 старых тестов; тесты только happy path/без
  UV-split/без cat.fbx.

## Не-цели
- Полная конвертация весов в `skinning::SkinWeights`/top-4 и сборка
  `SkeletonAsset`/палитры (следующий этап/T-062e+/импортёр), анимационные
  кривые (T-062e), Additive/TotalOne skinning runtime, морфы (T-062f),
  рендер/DEMO-003.
