# T-338c2 — GA-DCC-003b: rig/skin превью в DCC-панели редактора

Контекст: T-338c1 добавил в `ga_dcc.rs` `DccRig::auto_bind/from_explicit/
deform_positions/deform_mesh/deform_document_preview` (auto weights top-8,
LBS/DQS через `skinning`/`skeleton`, fingerprint, errors). Нужно показать
rig/деформацию в DCC workspace (T-338c GA-Blender).

## Файлы (только editor)
- `3tone/examples/editor/dcc.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/lang.rs`
Без правок `rust/src/**` (другие агенты: `gltf.rs` — T-326f; `replay.rs`+
`main.rs` — T-330b), docs, git.

## Задача
1. Состояние rig в `DccWorkspaceState`/`dcc.rs`:
   - Скелет/поза для привязки: взять существующий скелет Rigging workspace
     (`model.rigging`/`SkeletonAsset`/`Pose` — изучить API rigging.rs/model)
     либо создать/использовать детерминированную демо-цепочку из 2-4
     суставов, если пользовательского скелета нет; кнопка Bind Auto
     (`DccRig::auto_bind`), статус (vertex_count/joint_count/макс. влияний/
     сумма весов), ошибки (PoseMismatch/EmptyMesh/лимиты) в статус/лог без
     паники/мутации bind-документа.
   - Поза/управление: выбранный сустав + угол/поворот (слайдер/кнопки
     -/+ или пресеты) → обновить `Pose` (через существующие API skeleton/
     pose/rigging), пересчитать деформированные позиции через
     `DccRig::deform_document_preview`/`deform_positions` (LBS/DQS переключатель
     `SkinningMode`), показать в wireframe-превью DCC (использовать
     деформированный preview, не мутируя bind-документ); кнопка Reset pose.
   - Если просто: сохранить/загрузить веса/rig в OGON рядом с DCC-документом
     или хранить в состоянии сессии (минимум in-memory preview; если
     сохраняете — строгий OGON/атомарность).
2. UI DCC-панели (RU/EN, читаемость, 1024×640 и 1280×800):
   - секция Rig/Skin: Bind, выбор сустава, изменение угла/поворота, LBS/DQS
     переключатель, Reset, статистика/статус/ошибки; превью показывает
     деформацию; существующие примитивы/операции/UV/bake/OGON save/load не
     ломать; draw_list.validate() ok.
3. Тесты в `dcc.rs`/app/model: auto_bind на Box/Plane + тестовый скелет,
   изменение угла двигает preview-позиции (и bind-документ не меняется),
   LBS/DQS finite/различия, ошибки bind/позы/нет скелета не паникуют,
   клики/отрисовка/RU-EN/размеры; `cargo test --example editor` все зелёные
   (~201+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70; safe Rust. Живой
   визуал проверит владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
