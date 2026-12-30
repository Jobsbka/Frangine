# T-075 — AnimationController: состояния, переходы, crossfade, события, сокеты

Статус: in-progress (ТЗ 30.12.2026 17:46 GMT+3, передаётся Arena Agent).
Приоритет: P1. Основание: `docs/ANIMATION_RESEARCH.md` §4.3–4.9, §7.2 (T-075),
`docs/tasks/T-073-animation-clip-player.md`, `T-071`, `T-072`, `T-074`,
`docs/ADR/ADR-014-animation-rig-pga.md`, `docs/DEMOS.md` DEMO-003a.

## Цель
Добавить в движок детерминированный `AnimationController` поверх
`AnimationClip`/`AnimationPlayer`/`Pose`/`SkeletonAsset`: состояния с клипами,
переходы по параметрам (bool/float/trigger), crossfade между позами,
blend 1D, слои/маски/аддитив, кольцевой буфер событий (hit/footstep),
извлечение root motion (in-place/delta), сокеты (world-позиция сустава),
pause/scrubbing. Новый модуль `3tone/rust/src/animation_controller.rs`
(подключение `pub mod animation_controller;` в `lib.rs`), без изменений
существующих `animation.rs`/`skeleton.rs`/`skinning.rs` (если нужен
небольшой публичный доступор — минимально и обоснованно).

## Ограничения
- Только `3tone/rust/src/animation_controller.rs` + одна строка `pub mod` в
  `lib.rs` (и при необходимости минимальные аддитивные методы в
  `animation.rs`/`skeleton.rs`, без ломания API/тестов). Не трогать
  `fbx.rs`, `fbx_rig.rs`, `examples/`, `dialogue*`, `platform*`, другие
  файлы; не коммить в main (работать в ветке Arena `arena/<id>-frangine`).
- Zero-deps, edition 2021, MSRV 1.70, без `unsafe`, без `unwrap()/expect()/
  panic!` в библиотечном коде, без `#[allow]` без обоснования; doc-комментарии
  на английском; типизированные ошибки `enum` + `Display` + `Error`.
- **Real-time:** `update(dt)`/`sample_pose`/`sample_socket`/`drain_events` —
  без аллокаций в куче в установившемся режиме (все буферы/массивы
  выделяются в `new`/`set_*`/`add_state`/`add_transition`; ёмкости —
  публичные лимиты/константы). Детерминизм: только переданный `dt`/время,
  без `Instant::now()`, `HashMap` в горячем пути; `BTreeMap`/индексы.
- Лимиты (публичные `const`): `MAX_STATES`, `MAX_TRANSITIONS`,
  `MAX_LAYERS`, `MAX_EVENTS` (ring buffer), `MAX_TRIGGERS`, разумные
  значения; превышение — типизированная ошибка, не паника.

## Контракт (имена можно уточнить, но зафиксировать в doc/тестах)
- `AnimationController::new(skeleton: &SkeletonAsset) -> Result<Self, AnimationControllerError>`
  — преаллоцирует позы/буферы; хранит ссылку/владеемый скелет? (лучше
  передавать `&SkeletonAsset` в методы sample/update или хранить Arc —
  выбери и задокументируй; без аллокаций в кадре).
- Состояния: `add_state(name/StateId, clip: AnimationClip, loop_mode: LoopMode) -> Result<StateId, ...>`;
  `set_default_state(StateId)`; состояние хранит клип и собственный
  `AnimationPlayer`/время; `state_time(StateId)`, `current_state()`,
  `set_state(StateId)` (мгновенно), `play`/`pause`/`set_speed`/`set_paused`.
- Параметры: `set_bool(name/ParamId, bool)`, `set_float`, `set_trigger(name)`
  (trigger живёт один кадр/потребляется переходом детерминированно),
  `clear_trigger`; имена через интернированные индексы/строки без поиска
  строк в кадре (parse/validate при добавлении).
- Переходы: `add_transition(from, to, condition, crossfade_seconds)`:
  condition = bool-параметр/float-сравнение/trigger/exit-time (можно
  комбинация `all/any/not`); проверка конечности/>=0 crossfade, лимитов.
  Переходы из `Any`/`from` состояния проверяются в детерминированном
  порядке добавления; первый подходящий запускает crossfade; прерывание
  текущего перехода новым переходом корректно (без рывков/скачков времени).
- Crossfade: на протяжении `t ∈ [0,1]` поза = смесь поз source/target;
  использовать `Motor::nlerp`/`Motor::blend` (PGA, без Quaternion/Mat4 math
  в ядре; sign-alignment/Study condition — существующие методы `ga.rs`);
  на `t=1` состояние = target, transition завершён; `t=0`/ошибки
  транзакционны. Время целевого клипа идёт с начала (или с offset —
  задокументируй) во время crossfade.
- Blend 1D: `add_blend_1d(param, threshold/clips/...)` или эквивалент:
  два соседних клипа по порогам, интерполяция `nlerp`/`blend` по
  нормализованному `t`; границы/выход за диапазон — clamp; без
  аллокаций; тест середины и концов.
- Слои/маски: `add_layer(name, clip, weight, mask)` (маска — битовая/
  массивные веса суставов, заранее выделенная; `additive` флаг или
  override); семантика: базовый слой → override/аддитив в порядке слоёв;
  маска выключает влияние на суставы (вес 0 → rest/базовая поза);
  веса слоёв суммируются/нормализуются по контракту; без аллокаций.
- События: `AnimationClip::events()` (EventMarker) — буфер фиксированной
  ёмкости `MAX_EVENTS`, при пересечении времени события (в т.ч. loop wrap)
  событие попадает в буфер **один раз** за проход; `drain_events`/`take_events`
  возвращает срез/итератор; при переполнении — детерминированный
  счётчик dropped или ошибка (задокументировать; без паники).
  `footstep`/`hit` на нужном времени проверяются golden-тестом (включая
  2+ loop: не дублировать/не терять на wrap, `dt` большой — не пропускать
  события? зафиксировать семантику для dt > длительности).
- Root motion: `root_motion`/`take_root_delta(&mut self) -> Result<Motor, ...>`
  — дельта корневого сустава (позиция+поворот) за кадр/цикл; опция
  `in_place` (удалять translation из root-трека позы, отдавать delta
  отдельно) и `extract`; повторный вызов без нового update не дублирует
  delta; при crossfade — консистентно (delta целевого/смешанной позы).
  Golden: за цикл walk root_delta == root_speed * duration (в пределах
  допуска), поворот/масштаб не теряются; при `in_place` вершины/поза не
  уезжают дважды.
- Сокеты: `socket_world(index/name) -> Result<Motor, ...>` (мировая поза
  сустава с учётом текущей позы/слоёв/root motion); `socket_name`/поиск по
  имени при добавлении/validate, не в кадре; golden: `socket_world ==
  pose.world()[joint]` (или * actor root motor, если контроллер хранит
  actor-трансформ; задокументируй конвенцию).
- `update(dt: f32) -> Result<UpdateReport, ...>`: проверка finite/>=0,
  ошибка без частичной мутации; обновляет время/переходы/события/root
  delta; возвращает краткий отчёт (state/transition/events count и т.п.);
  `sample_pose(&mut Pose)` пишет итоговую позу в заранее выделенный `Pose`
  (без аллокаций), `sample_into(&mut [Motor])` при необходимости.
- Ошибки: `AnimationControllerError` (`UnknownState`, `DuplicateState`,
  `InvalidTransition`, `NoDefaultState`, `BadTime`, `TooMany*`, `MaskSize`,
  `ClipSkeletonMismatch`, `Layer*`, `SocketNotFound` и т.п.), `Display`
  (русские пользовательские сообщения по LOC-001c — как в `ui_dialogue`,
  но можно и понятные; внутренние имена английские) + `Error`.

## Тесты (обязательны, `#[cfg(test)]`, headless, без окна)
Строить скелет 3–6 суставов и клипы программно (как в `animation.rs`):
- Idle→Walk→Idle: переход по bool/trigger, crossfade 0.2 c: в середине поза
  == смесь (проверить golden/допуск), до/после — точные позы; прерывание
  перехода новым переходом; trigger сбрасывается после одного перехода.
- Blend 1D: пороги/середина/края/clamp; маски/слои (override/aditive/weight
  0/1/промежуточный); несовпадение размера маски → ошибка.
- События: hit/footstep в clip с 2+ loop — ровно один раз на цикл; wrap;
  pause не эмитит; переполнение буфера детерминировано; drain очищает.
- Root motion: in_place vs extract, golden дельты за цикл/кадр, нет
  дублирования при повторном take; crossfade root motion без NaN/скачков.
- Sockets: поза сустава/имя, ошибка неизвестного сокета, обновление после
  update.
- Ошибки/лимиты: NaN/Inf/отрицательный dt, превышение MAX_*, дубликаты,
  переходы на неизвестные состояния, ошибка не оставляет частичных мутаций.
- Детерминизм: одинаковая последовательность вызовов → бит-идентичные позы
  и события; 1000 тиков без NaN; проверка отсутствия аллокаций в кадре
  (например, счётчик/повторное использование буферов или тест на
  стабильность capacity; без nightly-фич).
- Существующие тесты `animation::`/`skeleton::`/`skinning::` зелёные;
  `cargo test --lib animation_controller::`, `cargo check`, `rustfmt
  --edition 2021 rust/src/animation_controller.rs`; полные гейты не
  запускать (владелец в конце смены).

## Отчёт
Форма Agents.md: время получения/возврата GMT+3, длительность, статус,
файлы, что сделано, фактические проверки, риски/открытые вопросы. Только
ветка Arena/PR, без изменений чужих файлов.
