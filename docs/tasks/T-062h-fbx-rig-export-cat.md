# T-062h — Риг кота (Blender → FBX), проверка экспорта/импорта и DEMO-003

Статус: in-progress (ТЗ 30.12.2026 17:07 GMT+3). Приоритет: P1.
Основание: запрос владельца «коту надо сделать скелет и засунуть его в демо,
проверяем им как работает экспорт»; `docs/ANIMATION_RESEARCH.md` §7.1/7.4;
T-062a..d (FBX importer mesh/materials/hierarchy/skin), T-071..T-074
(SkeletonAsset/Pose/Skinning/GPU LBS), `docs/tasks/DEMO-003-isometric-rpg.md`.

## Контекст
- `3tone/examples/3d/cat.fbx` (202 МБ, untracked) — статический T-pose меш
  бронированного кота-воина (1 материал, 4 встроенных 8K PNG), **без**
  Deformer/Skin/Cluster/LimbNode/AnimationStack.
- `3tone/examples/3d/cat_obj/` — тот же меш в OBJ (382 604 v / 490 258 f,
  рост ~1.07 м, T-pose) + PBR-текстуры (base/normal/roughness/metallic).
- Blender 5.3.1 установлен: `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`.
- В движке есть `parse_fbx_meshes` (canonical mesh + CP map),
  `parse_fbx_materials`, `parse_fbx_hierarchy` (global settings/models/simple
  rigid local motors), `parse_fbx_skinning` (`FbxSkin`/`FbxCluster`,
  Indexes/Weights/Transform/TransformLink/LinkMode), `SkeletonAsset`,
  `Pose`, `SkinInstance`, `SkinWeights`, GPU `DrawSkinned`.
  Сборки `SkeletonAsset`/`SkinWeights` из FBX пока нет; FBX Animation
  (T-062e) пока todo.

## Этап A — риг кота в Blender и экспорт FBX (без правок Rust-ядра)
- Скрипт `3tone/tools/blender/rig_cat.py` (Python для `blender -b -P`,
  детерминированный, с понятными ошибками; запускается из репозитория).
- Загрузить `cat_obj` OBJ (или `cat.fbx`, если OBJ неудобен; масштаб/оси
  привести к рост ~1.0–1.1 м, Y-up, персонаж стоит на земле).
- Скелет (armature, ~16–24 деформирующих костей, имена латиницей
  `root/hips/spine/chest/neck/head/shoulder_l/upper_arm_l/forearm_l/hand_l/.../
  thigh_l/shin_l/foot_l/...`): позиции подобрать по геометрии T-pose
  (hips ~0.42, chest ~0.65, neck ~0.82, head ~0.92, руки вдоль ±X, ноги
  вниз; допускается уточнение по bounding box/рендеру). Иерархия
  родитель→ребёнок, rest pose = T-pose.
- Веса: automatic weights (heat) или детерминированный fallback по
  расстоянию до сегментов костей; каждая вершина имеет ≥1 вес, сумма = 1,
  не более 4 влияний (normalize/limit total 4); проверить, что все вершины
  покрыты и деформация в тестовой позе (например, поднять руку/ногу) не
  «рвёт» меш (визуальный рендер/скриншот в
  `C:\Users\zorge\AppData\Local\Temp\opencode\gui\shots\cat_rig_*.png`).
- Анимации: actions `Idle` (loop, ~2 с: дыхание/лёгкое покачивание головы/
  хвоста/рук) и `Walk` (loop, ~1 с: шаг ногами/руками, лёгкий bob);
  выставить на NLA/export all actions. Ключи — кости armature (rotation/
  location), fps 30.
- Экспорт: `3tone/examples/3d/cat_rigged.fbx` (untracked, НЕ коммитить
  бинарники) через FBX exporter Blender 5.3 (найти актуальный оператор:
  `bpy.ops.export_scene.fbx` или `bpy.ops.wm.fbx_export`; binary 7400,
  selected mesh+armature, `add_leaf_bones=False`, `bake_anim=True`,
  `bake_anim_use_all_actions=True`, `path_mode='AUTO'`/`embed_textures=False`,
  без 8K PNG внутри — текстуры отдельно). Применить трансформы (scale 1,
  rotation 0) до экспорта, axis_forward='-Z', axis_up='Y' (как в cat.fbx).
- Дополнительно: уменьшенная albedo-текстура `3tone/examples/3d/cat_rigged_albedo.png`
  (1024×1024, из `cat_obj/texture_pbr_20260108.png`, untracked) для демо;
  при наличии нормали/roughness можно уменьшить или не использовать.
- Проверка экспорта: повторно импортировать `cat_rigged.fbx` в чистый
  Blender и убедиться: mesh + armature + кости + vertex groups + actions/
  takes на месте, веса нормализованы (≤4, сумма 1), файл читается. Вывести
  фактические размеры/количество вершин/костей/экшенов/размер файла и
  использованный оператор экспорта. При возможности проверить парсером
  движка (не меняя `rust/src`): например, временным Rust-примером вне
  репозитория или сообщить параметры для этапа B (mesh count, skin count,
  clusters, CP count, has animation stacks).

## Этап B — импорт рига в движок и кот в DEMO-003 (после этапа A/DEMO-003)
- Новый модуль движка (например `fbx_rig.rs` или расширение `fbx.rs`):
  сборка из `parse_fbx_meshes`/`parse_fbx_hierarchy`/`parse_fbx_skinning`
  в `SkeletonAsset` + `Vec<SkinWeights>` (маппинг CP→output vertex, top-4
  нормализация, bind-проверка `W_rest * inv_bind ≈ I`, единицы/оси/масштаб
  согласованы с canonical mesh; типизированные ошибки, без паник;
  `ImportReport` со сводкой). Тесты на синтетике/экспортированном
  `cat_rigged.fbx` (если файла нет в CI — синтетическая фикстура/условный
  тест, но без «зелёного» пропуска критичных проверок).
- При необходимости T-062e (FBX AnimationStack/Layer/CurveNode/Curve →
  AnimationClip) — если нужно для Idle/Walk из экспортированного FBX;
  минимально: KTime→сек, Euler per RotationOrder, sparse union, linear/step,
  clip tracks в моторы. Если объём велик — сначала skeleton+skin+procedural
  idle/walk в демо, T-062e отдельным инкрементом (зафиксировать в отчёте).
- Демо `examples/iso_rpg`: загрузить `cat_rigged.fbx` (если файл есть
  локально; путь искать в `examples/3d/`/`3tone/examples/3d/`; иначе
  fallback на процедурного персонажа, чтобы чистый чекаут и тесты работали).
  Кот — герой или NPC/спутник в DEMO-003: GPU-скиннинг `DrawSkinned`,
  палитра из `Pose`/`SkinInstance` (idle/walk анимации), текстура
  `cat_rigged_albedo.png`, динамический свет/частицы/диалоги как у демо;
  проверить визуально (скриншот в temp, не в репозиторий) и отсутствие
  регрессий тестов/CLI.
- Документация: `docs/ANIMATION_RESEARCH.md` §7.4 (факт: теперь есть
  rigged-фикстура), `docs/TASKS.md`, `CHANGELOG`, `docs/shifts/2026-12-30.md`;
  артефакты Blender-скрипта — в репозиторий, крупные FBX/PNG — нет.

## Ограничения
- Zero-deps, MSRV 1.70, `unsafe` только в `platform_*.rs`, без паник/
  `unwrap()` в библиотечном коде, типизированные ошибки, детерминизм,
  тесты на успех/отказы. Полные гейты — владелец в конце смены.
