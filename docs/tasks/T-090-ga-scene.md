# T-090 — Единая сцена PGA+CGA и `SceneQuery`

Статус: ТЗ для реализации (P1, после T-087/T-084; учитывать T-091 в `cga.rs`).
Основание: `docs/GA_DIRECTIONS.md` §3.8, `docs/ADR/ADR-015-precomputed-ga-core.md`,
`docs/ADR/ADR-016-ga-object-operator-architecture.md` (D-016-01..10).

## Цель

Закрыть разрыв между PGA3D-позой (`Motor`) и CGA3D-геометрией запросов:
- **`Motor` (PGA3D) — единственный источник истины** для жёсткой позы
  объекта (позиция + ориентация). Вторая копия позы в CGA не хранится.
- CGA3D — **адаптер/запросный слой**: точки, плоскости, сферы, фрустум,
  аналитические запросы (ray/segment/plane/sphere), классификация.
- Сцена хранит примитивы с `Motor`-позой; CGA-представление вычисляется
  на месте (on demand) из `Motor` + локальной формы.
- Minkowski/STA (`Cl(3,1)`) остаётся отдельным исследовательским слоем;
  `Cl(4,2)` в основную сцену не тащим.

## Обязательные инварианты

1. Нет дублирования позы: сцена/узлы хранят `Motor`, не пару
   `Motor` + `Cga3d`-позу; кэш CGA-версии допустим только как
   производное значение с явной инвалидацией при смене `Motor`.
2. Конверсия `Motor -> CGA-версор` точная для SE(3) (translator ∘ rotator),
   обратимая на чистой изометрии; масштаб/дилатация и не-жёсткие версоры
   отклоняются типизированной ошибкой при обратной конверсии.
3. Все входы валидируются: finite, ненулевые нормали/оси, радиус >= 0,
   допустимые epsilon (> 0, finite), переполнения/вырожденность — типизированные
   ошибки (`Display + Error`, сообщения на русском), без паник/`unwrap`.
4. Детерминизм: порядок объектов/результатов запросов стабилен (по
   `GeometryId`/индексу), ошибки не оставляют частичных мутаций сцены.
5. Zero-deps, MSRV 1.70, bounded hot path: запросы без лишних аллокаций
   (итераторы/фиксированные буферы), без `HashMap`/`dyn` в горячем цикле.

## Адаптеры `cga.rs` (добавить после мержа T-091, чтобы не конфликтовать)

- `embed_motor(motor: &Motor) -> Result<Cga3d, CgaError>` — точное
  представление жёсткой позы как CGA-версора (SE(3)).
- `motor_from_cga_versor(versor: &Cga3d) -> Result<Motor, CgaError>` —
  обратное извлечение для чистых изометрий; отклонять dilator/масштаб
  и вырожденные/не-единичные версоры. Round-trip:
  `Motor::identity`, translation, rotation, composition, blend/slerp-поза.
- `embed_point(&Motor, local: [f32; 3]) -> Result<Cga3d, CgaError>` (или
  явные `embed_point/embed_plane/embed_sphere` + обратные проекции) —
  семантика согласована с `cga::point/plane/sphere/extract_*`.
- Не менять существующие публичные функции/конвенции `cga.rs`.

## Новый модуль `ga_scene.rs` (и экспорт в `lib.rs`)

Минимальный контракт (имена/поля можно уточнять, но сохранить разделение):

```rust
pub struct GeometryId(pub u32);

pub enum SceneShape {
    Point,                       // локальная точка в начале координат
    Sphere { radius: f32 },      // локальная сфера в начале координат
    Plane { normal: [f32; 3], offset: f32 }, // локальная плоскость (z=0? см. конвенцию)
}

pub struct SceneObject {
    pub id: GeometryId,
    pub pose: Motor,             // единственный источник истины позы
    pub shape: SceneShape,
}

pub struct Scene { /* объекты, стабильный порядок; методы add/update/remove/iter */ }

pub enum SceneError { /* InvalidPose, InvalidShape, InvalidQuery, UnknownId, ... */ }

pub struct CgaFrustum { /* 6 плоскостей/или PgaFrustum + CGA-проекции */ }

pub struct SceneQuery<'a> { /* ссылка на Scene + query-параметры */ }
```

Требуемые операции:
- `Scene::add_point(pose: Motor)`, `add_sphere(pose: Motor, radius)`,
  `add_plane(pose: Motor, normal, offset)` (локальная форма + поза) и
  `update_pose(id, Motor)`/`remove(id)`; проверка конечности/валидности.
- `CgaFrustum::from_motor_planes([Motor; 6])` или `from_pga_frustum` +
  `classify_point`/`classify_sphere`/`intersects` с parity к
  `ga::PgaFrustum` (same `FrustumContainment` семантика: Outside/Intersecting/
  Inside; inward normals, epsilon).
- `SceneQuery`:
  - `ray_intersect(ray: &CgaRay)` / `segment_intersect` по сцене:
    точки/сферы/плоскости, результаты содержат `GeometryId`, `t`,
    точку/нормаль (мировые), стабильно отсортированы по `t`, затем `id`;
  - `nearest_hit`, `any_hit`/`occluded` (для теней), `query_frustum`
    (точки/сферы: Inside/Intersecting/Outside или список видимых);
  - `sphere_overlap`/`point_in_sphere` при необходимости.
- Внутри запросов использовать CGA3D (T-087/T-091) для сфер/плоскостей,
  не подменять их приблизительными AABB-эвристиками; для точек допустим
  PGA/CGA parity.

## Тесты (обязательные)

- Unit: адаптеры `embed_motor`/`motor_from_cga_versor`: identity, translation,
  rotation, composition, round-trip в пределах `1e-5`; отказ на non-finite,
  dilator, вырожденный версор.
- Scene: add/update/remove, стабильный порядок, откат при ошибке (сцена не
  изменилась), дубликат id/неизвестный id.
- Query: попадание/промах луча в point/sphere/plane с трансформированной
  позой (translation+rotation), nearest/any/occluded, segment, сортировка
  при равных `t` по id, границы t=0 / t=1, касание сферы, луч изнутри
  сферы, параллельный плоскости луч.
- Frustum: parity `CgaFrustum` vs `PgaFrustum` на граничных точках/сферах
  (центр внутри, сфера пересекает, снаружи, на плоскости).
- Регресс: без `unsafe`, без аллокаций в горячем запросе (проверить код),
  детерминизм повторных запусков.
- Локальные проверки: `rustfmt --edition 2021`, `cargo test --lib ga_scene::`,
  `cargo test --lib cga::`, `cargo clippy --lib --tests -- -D warnings`
  (по затронутым файлам). Полные гейты — владелец в конце смены.

## Что не трогать

`ga.rs::Motor` конвенции и API; существующие `cga.rs` функции/семантику;
`render.rs` GPU-путь до T-085/T-086/T-091 parity; `ga_field.rs` (T-097);
`audio_graph::process_block`; UI. Не добавлять `Cl(4,2)`/Minkowski в сцену.

## Зависимости/порядок

T-087 (готово), T-084 (готово), T-091 ч.1 (`cga.rs` ray/segment/circle —
сначала смержить), затем `ga_scene.rs` + адаптеры `cga.rs`.
