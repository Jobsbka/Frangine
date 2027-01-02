# T-338c4 — GA-DCC-003d: сохранение rig OGON + IK-UI в DCC-панели

Контекст: T-338c1/c2/c3 — `DccRig` (auto_bind/deform), DCC rig UI, OGON
rig (`3tone.ga.dcc.rig`) и `solve_ik_pose`/`solve_ik_pose_with_solution`
в `ga_dcc.rs`. Rig в редакторе пока in-memory; IK не выведен в UI.

## Файлы (только editor)
- `3tone/examples/editor/dcc.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/lang.rs`
Без правок `rust/src/**` (другие агенты: gltf.rs, ai.rs, physics.rs,
material_graph.rs+lib.rs, main.rs/plugin/script_runtime, shader/render/
platform_gl/headless/material), docs, git.

## Задача
1. Rig save/load:
   - В `DccWorkspaceState`: save rig в проект через
     `DccRig::to_ogon_string` → атомарная запись
     `<project_dir>/scenes/<doc_id>.rig.ogon` (или `mesh.rig.ogon` —
     задокументируй; temp+rename), load через `DccRig::from_ogon_str` с
     проверкой skeleton/pose/mesh (DccRig::from_ogon_str + повторная
     проверка vertex_count/pose/skeleton; ошибки Format/BindMismatch/
     PoseMismatch/JSON в статус/лог без паники и без замены текущего rig
     при ошибке), кнопки Save rig/Open rig в DCC rig-секции; при
     project load/auto? минимум кнопки + тесты.
2. IK:
   - Выбор IK-цепочки (например, последние 2-3 сустава demo/editor
     скелета или выбранный сустав+родитель+предок), цель IK (смещение
     target по X/Y/Z кнопками ±0.05/±0.1 от текущей позиции конца цепочки),
     кнопка Solve IK (solve_ik_pose / solve_ik_pose_with_solution с
     two-bone/FABRIK, лимиты итераций/tolerance), обновляет Pose и
     деформированный preview; статус (converged/error/итерации); ошибки
     (нет цепочки/недостижимая цель/невалидные индексы) в статус/лог без
     паники/частичной мутации; кнопка Reset IK/pose.
   - Совместимость с существующими bind/pose/UV/bake/OGON save/load.
3. UI (RU/EN, читаемость, 1024×640/1280×800, клиппинг/перенос кнопок):
   кнопки Save/Load rig, IK target/solve/reset, статус; draw_list.validate()
   ok; существующие 205+ тестов editor зелёные.
4. Тесты в dcc.rs/app/model: rig save→load round-trip в temp-проекте
   (успех/битый/JSON/ошибка не мутирует), IK solve на demo-цепочке
   (converged/конечная позиция в допуске; недостижимая цель; ошибки),
   preview меняется без мутации bind; UI smoke/RU-EN/размеры; temp-файлы
   чистить. `cargo test --example editor` все зелёные.
5. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70; safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
