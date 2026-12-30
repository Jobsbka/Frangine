# T-091b — Аналитические CGA/PGA-запросы в CPU-свете и куллинге сцены (T-091 ч.2)

- **Приоритет:** P1
- **Исполнитель:** Arena Agent (внешний бесплатный, ветка/PR от `main` в `Jobsbka/Frangine`)
- **ТЗ получено:** 2026-12-31 00:15 GMT+3
- **Статус:** in-progress (передано Arena Agent)

## Цель

Интегрировать готовые аналитические CGA/PGA-запросы T-091 ч.1 (`CgaRay`, `CgaSegment`,
`ray_sphere_intersection`, `ray_plane_intersection`, `segment_sphere_intersection`,
`segment_plane_intersection`, `ray_circle_intersection`, `ray_...` нормали/точки) и
T-090 (`Scene`, `SceneQuery`, `CgaFrustum`) в CPU-путь освещения и запросов/куллинга
сцены. Без сторонних зависимостей, `unsafe`, ослабления линтов; MSRV 1.70; типизированные
ошибки (`enum` + `Display` + `Error`), детерминированный порядок, тесты на успех/границы/отказы.

## Объём

Менять только `3tone/rust/src/cga.rs`, `3tone/rust/src/ga_lighting.rs`,
`3tone/rust/src/ga_scene.rs` и тесты в этих модулях.

1. **`ga_lighting.rs` — аналитические сферические окклюдеры:**
   - расширить `LightingScene` API для сферических окклюдеров (новый конструктор/метод
     `with_sphere_occluders`/`set_sphere_occluders`), сохранив полную совместимость
     существующего `new(...)` с треугольным мешем;
   - валидация конечности центра/радиуса, `radius > 0`, лимит числа сфер (константа +
     типизированная ошибка), транзакционность (без частичных мутаций при ошибке);
   - тени point/directional через аналитический луч/сегмент к сфере из `cga.rs` с
     `shadow_bias` и `max_shadow_distance`; сферы и треугольники работают вместе,
     порядок детерминирован;
   - тесты: сфера между светом и точкой → `shadowed` и нулевой diffuse/specular; сфера
     за поверхностью/мимо/дальше `max_shadow_distance` не тенит; граничное касание;
     point + directional; parity с треугольным оракулом; NaN/Inf/radius<=0/лимит.
2. **`ga_scene.rs` — куллинг/запросы:**
   - аналитический frustum culling/выборка видимых объектов через `CgaFrustum` со
     стабильным порядком `GeometryId`, переиспользуя существующие classify/intersects/
     segment/ray API без дублирования формул;
   - покрыть тестами существующие occlusion/segment-запросы; тесты на внутри/снаружи/
     границу frustum, касание сферы плоскости, NaN/Inf, пустую сцену, детерминизм.
3. **`cga.rs`** — только необходимые безопасные helper-функции для интеграции (например,
   shadow-ray/точка-нормаль попадания) с валидацией/тестами; существующий API не ломать.
4. Детерминированные parity-тесты CGA против классического аналитического/матричного
   оракула; при уместности — простой micro-benchmark без внешних крейтов (без заявлений
   «быстрее матриц» без замеров).

## Проверки (локальные; полные гейты — владелец в конце смены)

- `cargo test --lib cga::`, `cargo test --lib ga_lighting::`, `cargo test --lib ga_scene::`
- `cargo check`, `cargo +1.70.0 check --lib`
- `rustfmt --edition 2021` по своим файлам; clippy по своим модулям без новых предупреждений

## Не-цели

- GPU-путь/шейдеры, замена треугольных окклюдеров, T-092/T-093, любые изменения
  `docs/`, `examples/`, `3tone/examples/`, `net.rs`, `third_person_camera.rs`, `кир/`,
  `gres/`, бинарников и untracked-ассетов.

## Ревью владельца (2026-12-31 00:42 GMT+3) — возврат на фикс

Ветка `arena/37586ee7-frangine` @ `6afcda5`: `cga::` 39, `ga_lighting::` 27,
`ga_scene::` 15, `animation_controller::` 26 (файл веткой не затронут, тесты зелёные
на `d9f10bd`), `cargo clippy --lib --tests -- -D warnings` и `cargo +1.70.0 check --lib`
в отдельном worktree — ok. Нарушений zero-deps/unsafe/allow не найдено.

Найден баг в `CgaFrustum::classify_plane`: при ненулевом масштабе `normal`
нормализуется только вектор нормали, но `offset` не делится на его длину, поэтому
плоскость меняется (`normal·x = offset` → после нормализации `offset /= |normal|`).
Тест `classify_plane([0,0,4], 20)` проходит случайно. Возвращено Arena Agent:
исправить + добавить тесты `[0,0,4]` с offset 4 (касание `z=1` → Intersecting),
offset 0 (пересечение → Intersecting), offset -8 (`z=-2` → Outside) и наклонную
не-единичную нормаль; запушить в ту же ветку. После фикса — повторный fetch/тесты и
интеграция в main.

## Приёмка владельца (2026-12-31 00:51 GMT+3) — ПРИНЯТО

Arena Agent запушил фикс `8760a44` (rescale offset + overflow validation + тест
`frustum_plane_classification_rescales_offset`). Повторно в отдельном worktree:

- `cargo test --lib ga_scene::` — 16 passed;
- `cargo test --lib cga::` — 39 passed; `ga_lighting::` — 27 passed;
- `cargo test --lib animation_controller::` — 26 passed (файл не затронут веткой);
- `cargo test --lib` — 1403 passed (после нормализации CRLF->LF артефакта сцены в
  свежем worktree: на Windows `core.autocrlf=true` ломает line-ending-sensitive
  `courtyard_artifact_matches_generator`; на основном checkout с LF тест зелёный —
  отдельный риск инфраструктуры, не T-091b);
- `cargo clippy --lib --tests -- -D warnings` — ok;
- `cargo +1.70.0 check --lib` — ok.

Интегрировано в `main` (fast-forward на `8760a44`) и запушено в `origin/main`;
локальная ветка `wip/demo004-polish` и её изменения не тронуты. GPU-путь/бенчмарки
производительности не заявляются.
