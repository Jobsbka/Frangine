# UI-056 — `ui_hud_anim`: анимации/твины/spring/последовательности и биндинги HUD

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 01:36 GMT+3. Возвращено: 2026-12-30 01:39 GMT+3.
Длительность (факт): 3 мин.

## Результат приёмки
- `ui_hud_anim.rs`: `HudProperty` (Opacity/OffsetX/OffsetY/Scale),
  `HudMotion` (opacity clamp 0..=1, scale 0.01..=100, offset finite,
  validate/apply), `HudTween`/`HudAnimator` поверх `(HudNodeId, HudProperty)`
  в BTreeMap: `tween` с `ga_animation::Easing` (старт от текущего значения,
  замена активного, duration=0 мгновенно, отрицательная/NaN ->
  InvalidDuration), `sequence` (1..=64 шага, нулевые сегменты мгновенно),
  `spring` (semi-implicit Euler, f64 подшаг 1/120, аккумулятор остатка,
  порог 1e-3 по позиции/скорости, лимит 256 подшагов, stiffness/damping в
  (0,1000]), `update(dt)` (валидация finite 0..=0.5 включая паузу до
  мутаций, dt=0 no-op, стадия+коммит — атомарно), `pause/resume`,
  `clear_property` (сброс в default), `reset_node`, `clear`, `motion`,
  `is_animating`, `active_count`, `active_tween`; лимиты
  MAX_ANIMATED_NODES=1024/MAX_ACTIVE_TRACKS=4096.
- `HudValue` (Text/Number finite/Bool), `HudData` (BTreeMap, лимиты ключей
  128 байт/текста 4096/1024 ключей), `HudBindingKind` (Text/Visible),
  `HudBinder` (одна привязка на (node,kind), замена при повторе, лимит
  1024): Text из Text/Number (`format!("{n}")`), Bool для Text и не-Bool
  для Visible -> BindingTypeMismatch, отсутствующий ключ — no-op с проверкой
  liveness узла, `apply` двухфазный (план -> мутации, без частичных
  изменений), unknown/stale -> UnknownNode.
- `apply_motion`/`motion_rect`: scale вокруг центра rect + translate offset,
  `AnimatedPlacement { placement, opacity }`; `HudAnimError: Display+Error+
  source+From<HudError/UiError>`.
- 23 теста `ui_hud_anim::` (tween/easing/середина/завершение/замена/
  duration=0/ошибки dt без мутации, sequence, spring сходимость/
  детерминизм разбиения dt/pause/resume, bindings text/number/bool/missing/
  type error/unknown node/атомарность, apply_motion, Display/Error/source,
  тест-страж library_source_has_no_forbidden_patterns); `cargo test --lib` —
  541 passed; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
- Принятые ограничения: JSON для HudData/HudBinder/анимаций не делается
  (не-цель); motion-записи живут до reset_node/clear; spring с порогом 1e-3
  и bounds (0,1000]; `clear_property` сбрасывает в default.
Основание: `docs/UI_RESEARCH.md`, ADR-012 (HUD states/animations, детерминизм
dt, bindings health/score/menu state), `docs/tasks/UI-051-057-plan.md`
(UI-056), UI-055 (`ui_hud.rs` — `HudNodeId`/`HudTree`/`HudPlacement`/
`HudStyle` — готов), `ga_animation.rs` (`Easing` — переиспользовать!).
Зависит от UI-055/`ga_animation`.

## Цель
Новый zero-dependency модуль `3tone/rust/src/ui_hud_anim.rs`:
- детерминированный **HudAnimator** поверх `HudNodeId`: tween'ы скалярных
  свойств (`Opacity`, `OffsetX`, `OffsetY`, `Scale`) с `Easing` из
  `ga_animation`, цепочки tween'ов (timeline/sequence), детерминированный
  spring (с фиксированным внутренним подшагом), пауза/возобновление,
  `motion(node) -> HudMotion` (текущие значения);
- **биндинги данных**: `HudData` (типизированные значения Text/Number/Bool)
  + `HudBinding` (`Text`/`Visible`) + `apply_bindings(&mut HudTree,
  &HudData)` для HUD-текста/видимости (health/score/menu state);
- helper применения `HudMotion` к `HudPlacement` (offset/scale вокруг центра)
  для отрисовки.
Без окна/потоков/времени; headless-тесты покадрово; никаких паник.

## Объём (новый файл `3tone/rust/src/ui_hud_anim.rs` + одна строка
`pub mod ui_hud_anim;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `HudProperty { Opacity, OffsetX, OffsetY, Scale }` (Copy/Eq); дефолтные
     значения `HudMotion { opacity: 1.0, offset: [0,0], scale: 1.0 }`
     (валидация/нормализация: opacity clamp 0..=1? scale >0? — задокументируй
     политику; например opacity clamp `0..=1`, scale clamp `0.01..=100`,
     offset finite, иначе ошибка/`NumericOverflow`).
   - `HudMotion { opacity: f32, offset: [f32; 2], scale: f32 }`
     (Default — opacity 1, offset 0, scale 1; `get(property) -> f32`,
     `set(property, value)` с валидацией/clamp).
   - `HudTween` (private/public read-only?): `node: HudNodeId`,
     `property: HudProperty`, `from: f32`, `to: f32`, `elapsed: f32`,
     `duration: f32`, `easing: Easing` (из `ga_animation`); создаётся через
     `HudAnimator::tween(...)`.
   - `HudSequence`/`play_sequence(node, property, steps: &[(f32, f32,
     Easing)])` — цепочка сегментов `(target_value, duration, easing)`:
     по завершении сегмента стартует следующий от текущего значения;
     лимит шагов (например 64), длительности finite >0? (0 допустима как
     мгновенный переход? — реши/задокументируй; предпочтительно duration
     finite `>0` или `>=0` с немедленным завершением).
   - `HudSpring` (spring-анимация свойства к цели): параметры stiffness/
     damping finite >0 (разумные пределы), target, current velocity/value;
     обновление детерминированным фиксированным подшагом (например,
     `SPRING_FIXED_STEP = 1/120`, semi-implicit Euler или аналитическая
     формула; число подшагов = floor(accumulated/dt), остаток аккумулируется
     к следующему `update`, чтобы результат не зависел от разбиения dt на
     куски — задокументируй и протестируй!). Spring считается завершённым
     при `|value-target| < eps && |velocity| < eps` (порог); лимит подшагов
     на вызов (защита от huge dt).
   - `HudAnimator`: `new()`, `tween(node, property, target, duration, easing)
     -> Result<(), HudAnimError>` (старт от текущего значения свойства; если
     для node/property уже есть активный tween — заменить; `duration` finite
     `>=0`/`>0` по политике; лимит активных твинов/узлов), `sequence(...)`,
     `spring(node, property, target, stiffness, damping)`,
     `update(dt: f32) -> Result<(), HudAnimError>` (dt finite `0..=0.5`? —
     задокументируй; ошибка без мутации; обновляет все твины/цепочки/
     пружины детерминированно в стабильном порядке (BTreeMap по node/
     property); завершённые удаляются/помечаются), `clear_property(node,
     property)`/`reset_node(node)`/`clear()`, `motion(node) -> HudMotion`
     (для неанимируемого узла — Default), `is_animating()`,
     `active_count()`, `pause()`, `resume()`, `is_paused()` (в паузе
     `update` валидирует dt? — реши/задокументируй: валидирует, но время не
     продвигает; либо no-op Ok).
   - `HudValue { Text(String), Number(f32), Bool(bool) }` (Clone/Debug/
     PartialEq; Number finite-валидация), `HudData` (BTreeMap<String,
     HudValue>; `new`, `set_text/set_number/set_bool`, `get`, `remove`,
     `clear`, len/is_empty; лимит ключей/размера текста).
   - `HudBindingKind { Text, Visible }`, `HudBinding { node: HudNodeId,
     key: String, kind: HudBindingKind }` (или enum `HudBindingTarget`);
     `HudBindingSet`/`Vec<HudBinding>`? — реши: `HudBinder` с `bind(node,
     key, kind) -> Result<(), ...>` (лимиты, дубликаты), `apply(&self,
     tree: &mut HudTree, data: &HudData) -> Result<(), HudAnimError>`:
     * `Text`: `HudValue::Text(s)` -> `tree.set_text(node, s)`,
       `Number(n)` -> форматирование (например `format!("{n:.0}")` или
       `format!("{n}")` — задокументируй; предпочтительно целое без .0 для
       score, но общее правило: `format!("{n}")` с finite; реши и покрой
       тестом), `Bool` -> `"true"/"false"`? (или ошибка типа);
       отсутствие ключа — no-op (документируй) или ошибка `MissingKey`?
       выбери no-op, чтобы HUD не падал при старте без данных;
       `tree.set_text` для несуществующего/удалённого узла -> ошибка
       `HudError`/`HudAnimError` (маппить);
     * `Visible`: `Bool(b)` -> `tree.set_visible(node, b)`; неверный тип —
       ошибка `BindingTypeMismatch`/no-op (задокументируй; предпочтительно
       ошибка);
     * ошибки не оставляют частичных изменений? (по возможности: проверить
       все биндинги/ключи/типы до применения или откатывать; если просто —
       валидировать все цели/типы заранее; задокументируй).
   - `apply_motion(placement: &HudPlacement, motion: &HudMotion) ->
     Result<HudPlacement, HudAnimError>` (clone placement: rect translate на
     offset, scale вокруг центра rect; проверить finite/положительный размер;
     `opacity` возвращается отдельно? — `HudPlacement` не имеет opacity;
     можно вернуть `AnimatedPlacement { placement: HudPlacement, opacity:
     f32 }` или helper `motion_rect(rect, motion) -> Result<Rect>` +
     `HudAnimator::motion`; выбери и задокументируй; для отрисовки opacity
     нужна фронтенду).
   - `HudAnimError: Display + Error + source` (+ `From<HudError>`/`From<
     UiError>`/`From<GaError>` при необходимости): `NonFinite`/`InvalidDelta
     Time`/`InvalidDuration`/`InvalidParameter`/`TooManyAnimations`/
     `UnknownNode`/`BindingTypeMismatch`/`NumericOverflow`/`Hud(HudError)` —
     без паник.
2. **Тесты** (`#[cfg(test)]`, headless, покадрово):
   - `HudMotion` default/get/set/clamp/validation;
   - tween: opacity/offset/scale за 1.0с при Linear (середина 0.5 -> среднее
     значение), Smoothstep/EaseInQuad (проверить `ga_animation::Easing::
     apply`), завершение по времени (значение == target, твин удаляется),
     повторный tween с того же значения, замена активного tween,
     duration=0/NaN/Inf -> ошибка/мгновенно по политике, dt NaN/Inf/
     отрицательный/>0.5 -> `InvalidDeltaTime` без мутации;
   - sequence: 2-3 сегмента, переходы между сегментами по времени, финал;
   - spring: сходится к target за разумное время, значение/скорость finite,
     детерминизм при разбиении dt на разные куски (одинаковое суммарное
     время -> близкие/идентичные значения с учётом остатка; проверь
     политику), pause останавливает прогресс, resume продолжает;
   - pause/resume: tween не двигается в паузе, после resume продолжается;
     update в паузе валидирует dt; clear/reset;
   - bindings: HudTree с узлом текста/видимости, HudData(score=7, health,
     visible bool, text), apply -> set_text/set_visible; Number формат,
     Bool/тип-ошибка, отсутствующий ключ no-op, stale/unknown node ->
     ошибка без паники, дубликат bind -> ошибка/замена (задокументируй);
   - apply_motion: rect offset/scale вокруг центра, opacity; ошибки NaN/
     отрицательный scale;
   - `HudAnimError: Display + Error + source`; детерминизм (два animator с
     одинаковыми вызовами дают идентичные HudMotion); отсутствие panic/
     unwrap/unsafe/allow в библиотечном коде; `cargo test --lib` зелёные;
     `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
3. **Оформление**: doc-комментарии на английском; контракт времени/dt/
   fixed-step spring/политика завершения/форматирования биндингов/JSON (JSON
   в этой задаче не нужен — задокументируй) — в module docs. Файлы только
   `ui_hud_anim.rs` + строка в `lib.rs`; не трогай docs/CHANGELOG/README/
   другие модули; MSRV 1.70. Локально: rustfmt, `cargo test --lib
   ui_hud_anim::`, `cargo test --lib`, `cargo check`, `cargo clippy --lib
   --tests -- -D warnings`. Полные гейты не запускай. Отчёт по Agents.md с
   временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне
  `ui_hud_anim.rs`/`lib.rs`.
- Недетерминированный spring/анимации (зависимость от wall-clock/потоков/
  RandomState), tween без easing/завершения, паника на NaN/огромном dt/
  неизвестном узле, биндинги без применения/типовых проверок, `HudMotion`
  не применяется к placements, тесты только на happy path.
- Тесты только на существование; нет проверок середины/завершения/pause/
  детерминизма/ошибок.

## Не-цели
- Редактор HUD/сериализация анимаций в JSON (позже при необходимости);
  UI-055 `ui_hud.rs` изменения; рендер текста HUD; сложные кривые/IK;
  интеграция в `examples/arena_demo.rs` (HUD демо уже immediate; при
  желании отдельная задача).
