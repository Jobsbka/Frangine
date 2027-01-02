# T-338e — GA-DCC-004a: Sculpt-кисти/деформеры (Draw/Inflate/Grab/Smooth/Flatten/Pinch)

Контекст: GA-DCC — утверждённая P0-фича (собственный встроенный DCC вместо
внешнего Blender). Есть `ga_dcc.rs` (примитивы/EditableMesh/UV/bake/rig/IK),
`mesh_edit.rs` (`EditableMesh`: вершины/топология/нормали/adjacency?),
`cga_deform.rs` (CGA-деформеры/симуляция), но нет sculpt-кистей. Нужно
production-ядро sculpt-кистей (zero-deps, лимиты, typed ошибки, детерминизм,
тесты) в **новом модуле** `dcc_sculpt.rs` (или аддитивно в `ga_dcc.rs`, если
проще — но без раздувания; предпочтительно новый модуль + строка в lib.rs).
Ориентир качества — Blender Sculpt/Displacement: brush falloff, symmetry,
smooth/flatten/pinch, transactional, нормали/adjacency, лимиты; без паник.

## Файлы (только эти)
- `3tone/rust/src/dcc_sculpt.rs` (новый) ИЛИ `ga_dcc.rs` (если модуль не
  нужен — тогда без правки lib.rs)
- `3tone/rust/src/lib.rs` (только `pub mod dcc_sculpt;` в алфавитном месте,
  если создаёшь новый модуль; не трогать чужие строки `cuda_*`/`video`/
  `material_graph`)
Без правок других rust/src (shader/platform_gl/headless/render — T-333b;
image.rs — T-326k; audio*/platform_wasapi/main.rs — T-320j; physics.rs —
T-325f; gltf/assets/material_graph/cuda_* готовы; examples/editor/*), docs,
git.

## Задача
1. Изучить `mesh_edit.rs` (`EditableMesh`/VertexId/индексы/позиции/нормали/
   adjacency/selection/команды/лимиты/ошибки), `ga_dcc.rs` (DccError/
   EditableMesh use/OGON/тесты), `cga_deform.rs` (если полезно).
2. В `dcc_sculpt.rs` (модуль с doc-контрактом):
   - Типы: `SculptBrushKind` (Draw/Inflate/Grab/Smooth/Flatten/Pinch — можно
     +Crease), `SculptBrush { kind, center: [f32;3], radius: f32, strength:
     f32, direction?: [f32;3] / normal?, falloff: f32 (0..=1 sharpness/softness),
     symmetry: SculptSymmetry { x: bool, y?: bool, z?: bool } или
     mirror_x: bool, selected_only: bool? }`, `SculptReport { affected_vertices,
     moved, max_displacement, ... }`; валидация: center/direction finite,
     radius >0 finite/лимит, strength finite/диапазон (напр. -1..=1 или
     magnitude <= лимит), falloff finite/диапазон, пустой/огромный radius;
     typed `SculptError` (`Display`/`Error`, обёртка `DccError`/mesh error).
   - `apply_sculpt_brush(mesh: &mut EditableMesh, brush: &SculptBrush) ->
     Result<SculptReport, SculptError>`:
     - выбор вершин в сфере radius (с учётом mirror X симметрии: применять
       к зеркальным точкам/вершинам в радиусе; задокументируй, как ищешь
       зеркальную вершину: по координатам/ближайшей или через mirror-пару —
       детерминированно, без O(n^2) при больших? лимит вершин/проверка;
       можно пространственный hash/grid или линейный проход с лимитом —
       задокументируй);
     - falloff (smoothstep/квадратичный/гауссов — выбери, детерминируй,
       `falloff` управляет sharpness);
     - операции: Draw (смещение вдоль нормали вершины или brush.direction,
       если задан), Inflate (вдоль нормали на strength*falloff), Grab
       (единое смещение direction*strength*falloff или по радиусу), Smooth
       (Laplacian к среднему соседей, 1..N итераций? хотя бы 1/параметр
       iterations; сохранять объём/без overshoot clamp), Flatten (к
       плоскости центра/средней нормали), Pinch (к центру кисти);
     - топология/индексы/UV/нормали: не менять топологию; после перемещения
       пересчитать/обновить нормали, если EditableMesh это поддерживает;
       вернуть отчёт; транзакционность: при ошибке (невалидные данные/NaN/
       переполнение/лимит) mesh не мутируется (сначала валидация/план,
       применять в конце);
     - детерминизм (одинаковый вход → бит-в-бит одинаковые позиции),
       никаких аллокаций сверх лимитов (проверка размеров), безопасное
       целочисленное индексирование без паник.
   - `SculptSession`/`SculptStroke` (опционально, если просто): накопление
     dabs/stroke, undo/restore снимка (positions snapshot/Vec), лимит
     dabs/памяти; OGON-кодек настроек кисти/симметрии (`3tone.ga.dcc.sculpt`,
     schema 1) — если успеваешь; иначе отчёт/Тесты.
   - Тесты: валидация brush (NaN/Inf/radius<=0/strength/falloff/лимиты);
     Draw/Inflate/Grab/Smooth/Flatten/Pinch на кубе/плоскости/сфере:
     вершины внутри радиуса двигаются, вне — нет (или минимально), falloff
     монотонный (ближе к центру сильнее), symmetry X зеркалит движение,
     Grab двигает группу, Smooth уменьшает sharp edge/не двигает граничные
     закреплённые? (если нет pinned — просто проверка), Flatten выравнивает,
     Pinch сближает к центру; топология/индексы не изменились; нормали
     конечны; повторный вызов детерминирован; ошибки не мутируют mesh;
     пустой/1-вершинный mesh; лимит радиуса/вершин; существующие тесты
     mesh_edit/ga_dcc зелёные. Rustfmt/clippy/MSRV 1.70; полные гейты не
     запускать. Без unwrap/expect/panic/TODO/новых allow; zero-deps; safe.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (UI-кисть/viewport/GPU — позже).
Без коммитов/push.
