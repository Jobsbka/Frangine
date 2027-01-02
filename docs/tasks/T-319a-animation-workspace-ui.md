# T-319a — ANIM-EDITOR-001a: Animation workspace в редакторе

Контекст: ядро анимации богатое (`animation.rs`: `AnimationClip`, `Track`
(Motor/Scalar), `MotorKey`/`ScalarKey`, `Interpolation`, `EventMarker`,
`LoopMode`, `AnimationPlayer`; `animation_controller.rs`: state machine/
layers/masks; `skeleton.rs`/`skinning.rs`/`morph.rs`), но в редакторе нет
рабочего места аниматора (`docs/ROLES_CJM_GAPS.md` T-319 P0/P1). В Rigging
workspace есть скелет/веса/превью, но нет таймлайна/ключей/клипов.

## Файлы (только editor)
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/anim_ui.rs` (новый: состояние/логика/отрисовка
  Animation-панели по образцу story.rs/dcc.rs/assets_ui.rs)
- `3tone/examples/editor/main.rs` (только mod anim_ui)
Без правок `rust/src/**` (другие агенты работают в ga_dcc.rs, locale.rs,
replay.rs+lib.rs), docs, git.

## Задача
1. Workspace `Animation` (RU «Анимация», EN «Animation», persisted id
   `"animation"`; 8-й в `Workspace::ALL`; обновить top bar массив
   `[Rect; 8]`/`ws_widths`/gap-логику/адаптивную ширину, Panel::ALL/
   PanelId::named, WorkspaceContext/DocumentKind, все исчерпывающие match,
   search/descriptors/layout-тесты 1024×640 и 1280×800 — по образцу
   недавнего T-338a2 Model/DCC workspace). Default layout: Outliner +
   Animation-панель + Inspector + Console.
2. `anim_ui.rs` состояние/логика:
   - документ анимации (клип(ы)/один клип): создать новый клип/выбрать
     (например default clip с длительностью 1.0s, loop mode), список
     треков (joint target / scalar), ключи (time/value/interpolation),
     события (time/name), текущее время/скраб, play/pause/loop, скорость,
     выбранный трек/ключ.
   - Редактирование: добавить/удалить ключ в текущем времени (для
     выбранного сустава/канала — MotorKey (translation/rotation через
     Motor/PGA3D или готовый helper) / ScalarKey; интерполяция
     Linear/Step/Cubic?), изменить время/значение, удалить трек/клип?
     (минимум: клип, треки, ключи, события, loop, play/scrub).
   - Предпросмотр: сэмплирование через `AnimationPlayer`/`sample_pose` по
     текущему времени и показ позы/углов/статистики в панели/Inspector
     (и/или в existing rigging viewport preview — не ломая rigging);
     визуальный таймлайн (линейка времени, дорожки, ключи-маркеры, линии
     playhead) через UiDrawList, клики по таймлайну/ключам/кнопкам.
   - Сохранение/загрузка в проект строго OGON (`scenes/animation.clip.ogon`
     или `scripts/...` — через существующий OGON/`NativeAsset` animation
     или собственный строгий формат; JSON отвергается; атомарная запись
     как Story/DCC; ошибки в статус/лог без паники).
   - Локализация RU/EN (RU основная), читаемость шрифтов как Story/DCC;
     ошибки валидации (дубликаты/NaN/Inf/время вне диапазона/неизвестный
     сустав) — typed/в статус, без паники.
3. Тесты в `anim_ui.rs`/model/app: создание/редактирование клипа/треков/
   ключей/событий, сэмплирование позы/интерполяция, play/scrub/loop,
   save/load OGON round-trip + отказ JSON/битого, ошибки не мутируют
   состояние, детерминизм; переключение Workspace::Animation и раскладка
   1280×800/1024×640, draw_list.validate(), клики кнопок/таймлайна,
   RU/EN; `cargo test --example editor` все зелёные (~176+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO в production-коде, zero-deps, MSRV 1.70, без новых
   allow. Живой визуал проверит владелец по скриншоту.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно на экране/как проверить, риски. Без
коммитов/push.
