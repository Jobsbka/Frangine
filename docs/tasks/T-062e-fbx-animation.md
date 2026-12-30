# T-062e — FBX Animation: AnimationStack/Layer/CurveNode/Curve → данные клипов

Статус: in-progress (ТЗ 30.12.2026 17:10 GMT+3, передаётся Arena Agent).
Приоритет: P1. Основание: `docs/ANIMATION_RESEARCH.md` §2.1, §7.1 (T-062e),
`docs/tasks/T-062c-fbx-hierarchy-settings.md`, `docs/tasks/T-062d-fbx-skin-cluster.md`,
`docs/tasks/T-073-animation-clip-player.md`; нужен для проверки экспорта
анимаций Blender→FBX и для rigged-кота (T-062h).

## Цель
Добавить в `3tone/rust/src/fbx.rs` строгое извлечение FBX-анимаций:
`AnimationStack` → `AnimationLayer` → `AnimationCurveNode` → `AnimationCurve`,
`OP`-связи с `Model` (`Lcl Translation` / `Lcl Rotation` / `Lcl Scaling`) и
осями `d|X`/`d|Y`/`d|Z`; KTime i64 → секунды; `KeyValueFloat`,
`KeyAttrFlags`/интерполяция, `Default`; объединение sparse-ключей X/Y/Z;
Euler по `RotationOrder` + continuity unwrap. Только парсер/данные и
headless-тесты; рендер/интеграция в `SkeletonAsset`/`AnimationClip` — дальше
(T-062h/T-075).

## Ограничения
- Работать только в `3tone/rust/src/fbx.rs` (публичные типы/функция в этом
  модуле; `lib.rs` менять не нужно). Не трогать `main.rs`, `examples/`,
  `tools/`, `fbx_rig*`, другие модули ядра, `Cargo.toml`, `gres/`.
- Zero-deps, edition 2021, MSRV 1.70 (без API новее 1.70), `unsafe`
  запрещён (только `platform_*.rs`), в библиотечном коде без `unwrap()`/
  `expect()`/`panic!`/`#[allow]` без обоснования; doc-комментарии на
  английском, ошибки типизированные (`FbxError` + `Display`/`Error`),
  детерминизм (BTreeMap/порядок Objects/связей, без HashMap в hot path).
- Не ломать существующие `parse_fbx_meshes`/`materials`/`hierarchy`/
  `skinning` и их тесты. Локальные проверки: `cargo test --lib fbx::`,
  `cargo check`, `rustfmt --edition 2021 rust/src/fbx.rs`; полные гейты не
  запускать (владелец в конце смены).

## Публичный контракт (имена можно уточнить в сторону ясности, но зафиксировать в doc)
- `pub fn parse_fbx_animation(data: &[u8]) -> Result<FbxAnimation, FbxError>`
  (или `Vec<FbxAnimationStack>`): разбирает `Objects`/`Connections` через
  существующий бинарный парсер `fbx.rs` (переиспользовать внутренние
  `parse_document`/`FbxNode`/`FbxProperty`, не писать второй парсер файла).
  Если `AnimationStack`/`AnimationLayer`/`AnimationCurve*` в файле нет —
  `Ok` с пустым списком стеков (статический `cat.fbx` — регресс-тест).
- `FbxAnimation` / `FbxAnimationStack` (take): `name` (санитизированное имя
  из `AnimStack::<name>`), `layers: Vec<FbxAnimationLayer>`, границы
  `local_start_seconds`/`local_stop_seconds` (`LocalStart`/`LocalStop` из
  `Properties70`, если заданы; иначе из `GlobalSettings` `TimeSpanStart/Stop`
  или min/max ключей), `duration_seconds = stop - start` (finite >= 0,
  `TimeSpanStop-Start` в KTime с точностью f64, не f32).
- `FbxAnimationLayer`: `name`, `channels: Vec<FbxAnimationChannel>`
  (CurveNode в порядке Objects/связей).
- `FbxAnimationChannel`: `target_model_id: i64` (OP-связь на `Model`),
  `property: FbxAnimationProperty` (`Translation`, `Rotation`, `Scaling` —
  из `"Lcl Translation"`/`"Lcl Rotation"`/`"Lcl Scaling"`), оси X/Y/Z
  (`curves: [Option<FbxAnimationCurve>; 3]` или эквивалент), методы:
  - `union_times_ticks()` / `union_times_seconds()` — детерминированное
    объединение времён ключей X/Y/Z (sorted, unique, i64 KTime без потерь);
  - `sample_values_at(time_ticks: i64) -> Result<[f32; 3], FbxError>` (или
    `f64`) — значение каждой оси на общем гриде: отсутствующая ось/ключи
    дают `Default` кривой (по умолчанию 0.0), интерполяция step/linear
    (cubic — по поддержке/политике ниже), за границами — крайние ключи;
  - `sample_euler_motor_at(time_ticks, rotation_order: FbxRotationOrder) ->
    Result<Option<Motor>, FbxError>` — для `Rotation`: unwrap углов по оси
    (соседние ключи не прыгают через ±180°), затем
    `euler_degrees_to_motor(degrees, rotation_order)` (SphericXYZ —
    типизированная ошибка существующим путём). Для Translation/Scaling —
    `None` или явная ошибка/метод; зафиксировать в doc.
- `FbxAnimationCurve`: `axis` (`X/Y/Z`), `default: f32`, `keys:
  Vec<FbxAnimKey>` (строго возрастающие `time_ticks: i64`,
  `time_seconds: f64 = ticks as f64 / FBX_KTIME_TICKS_PER_SECOND as f64`,
  `value: f32`, `interpolation: FbxAnimInterpolation`), `keys.len()` =
  `KeyValueFloat.len()` = `KeyTime.len()` (иначе типизированная ошибка).
- `FbxAnimInterpolation { Step, Linear, Cubic }` — из `KeyAttrFlags`
  (сопоставление флагов FBX/Blender задокументировать; `KeyAttrFlags`
  отсутствует у простых записей — разумный дефолт Linear; weighted/cubic
  флаги: Cubic поддержать как данные и при сэмплировании явно
  задокументировать поведение — hermite/линейная аппроксимация/ошибка, без
  молчаливого игнорирования; неизвестные биты — типизированная ошибка или
  явное предупреждение в структуре, но не тихий пропуск).
- `FbxAnimationWarning`/`warnings: Vec<String>` допустимо для
  неподдержанных, но известных свойств (например, weighted tangents), с
  детерминированным порядком; ошибки структуры — `FbxError` (добавить
  варианты с понятными именами, обновить `Display`/`source`, не ломать
  существующие варианты).
- Лимиты (публичные `const`): максимум стеков/слоёв/каналов/кривых/ключей
  на кривую (например 64 стеков, 16 слоёв, 1024 канала, 1_000_000 ключей
  всего) с `LimitExceeded`/типизированной ошибкой; checked-арифметика по
  времени/памяти, не паниковать на огромных counts/битом вводе.

## Семантика
- `KeyTime` — i64 KTime, `1 сек = FBX_KTIME_TICKS_PER_SECOND (46186158000)`;
  хранить i64 до конвертации в f64 секунды (f32 не использовать для
  времени). Проверять сортировку/дубликаты/конечность значений.
- X/Y/Z кривые могут иметь разные времена — общий грид = union времён;
  недостающие оси на гриде считаются по `Default`/крайним ключам; sparse
  ключи не теряются.
- Euler: значения — градусы в `RotationOrder` модели; перед конвертацией в
  мотор делать continuity unwrap по каждой оси (последовательность ключей),
  затем существующий `euler_degrees_to_motor` (все 6 порядков, golden).
- Связи: `C: "OO", <Layer>, <Stack>`; `C: "OO", <CurveNode>, <Layer>`;
  `C: "OP", <CurveNode>, <Model>, "Lcl Translation"|...`;
  `C: "OP", <Curve>, <CurveNode>, "d|X"|"d|Y"|"d|Z"`. Битые/висячие
  ссылки, неизвестное свойство/ось, дубликаты (две кривые на одну ось,
  два CurveNode на один Model+property в одном слое) — типизированная
  ошибка, без частичного результата. CurveNode с 0/частичными осями:
  допустимо (default для отсутствующих), зафиксировать.
- Реальные файлы Blender FBX (7.4 binary, `AnimStack::...`,
  `KeyAttrFlags`/`KeyAttrDataFloat`/`KeyAttrRefCount`, время в KTime) —
  целевой формат; `cat.fbx` без анимаций — пустой результат.

## Тесты (обязательны, синтетические бинарные фикстуры в `#[cfg(test)]` fbx.rs)
Использовать существующие тестовые билдеры FBX-документа (`TestNode`/
`encode_*`/`single_geometry_fbx` и т.п. в конце fbx.rs) или расширить их:
- KTime→секунды: 0, 1 сек, дробные кадры 30 fps, длинный таймлайн (f64,
  без потери i64; отрицательное/невалидное время — ошибка);
- один stack/layer/curve X+Y+Z: ключи читаются, значения/времена точны,
  порядок детерминирован;
- sparse X/Y/Z с разными временами: union грид sorted/unique, значения
  отсутствующих осей = Default/крайние;
- интерполяция: step держит предыдущее значение, linear интерполирует,
  cubic/weighted — согласно выбранной документированной политике
  (ошибка/данные+поведение), неизвестный флаг — ошибка/предупреждение;
- связи: несколько слоёв/каналов, OP на Translation/Rotation/Scaling,
  Curve→CurveNode оси X/Y/Z; битые ссылки/неизвестный property/ось/
  дубликаты/цикл (если применимо) → типизированные ошибки;
- Euler: golden для всех 6 `RotationOrder` через канал Rotation
  (`sample_euler_motor_at`), continuity unwrap на переходе 170°→-170°
  (результат 170°→190°), `SphericXYZ` — ошибка;
- валидация массивов: KeyTime/KeyValueFloat разной длины, не возрастающие
  времена, NaN/Inf, битый `Default`, пустые ключи (политика: пустая кривая
  = default или ошибка — зафиксировать), превышение лимитов/огромные counts
  без паники/OOM;
- отсутствие анимаций (валидный FBX без AnimationStack; при наличии
  локального `3tone/examples/3d/cat.fbx` не требовать его в тестах) → пустой
  результат;
- существующие fbx-тесты зелёные (`cargo test --lib fbx::`), без регрессий.

## Отчёт
Форма Agents.md: время получения/возврата GMT+3, длительность, статус,
изменённые файлы, что сделано, фактически запущенные команды/результаты,
открытые вопросы/риски. Коммит/ветка/PR — как обычно для Arena Agent
(`arena/<id>-frangine`), только `fbx.rs`.
