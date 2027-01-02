# T-338c1 — GA-DCC-003a: GA-DCC rig/skin core (bind weights + pose deform)

Контекст: T-338a1..b3 — DCC mesh/OGON/UV/bake; `skeleton.rs`
(SkeletonAsset/Pose/MAX_JOINTS=256), `skinning.rs` (SkinWeights 8 influences,
Skinning/Palette/LBS/DQS, pack), `ik_chain.rs`. Для T-338c (риг/анимация в
своём GA-Blender) нужно ядро привязки скелета к DCC-мешу и деформации позой
для превью. Новый функционал в `ga_dcc.rs` (без изменения lib.rs), zero-deps,
детерминизм, лимиты, typed-ошибки.

## Файлы (только этот)
- `3tone/rust/src/ga_dcc.rs`
Без правок lib.rs/других rust/src (editor — clippy-агент; plugin/script_runtime/
ai — свежая волна), docs, git. `skinning.rs`/`skeleton.rs` только читать;
использовать их публичные API.

## Задача
1. В `ga_dcc.rs` (аддитивно, docs, typed `DccError` или новый `DccRigError`
   с Display/Error):
   - `AutoWeightOptions` (max_influences<=8, falloff/radius scale/power,
     min_weight, falloff по расстоянию до bone segment, limits) и
     `DccRig { skeleton_id/name?, joint_count, weights: Vec<SkinWeights>,
     bind_mesh_fingerprint? }`:
     - `DccRig::auto_bind(&DccDocument, skeleton: &SkeletonAsset, pose: &Pose,
       options) -> Result<DccRig, ...>`: проверить пиксели/лимиты/конечность
       (doc mesh vertex count, skeleton joints>0 <=MAX_JOINTS, pose
       соответствует skeleton, finite позиции), вычислить для каждой вершины
       до 8 влияний по расстоянию до сегментов (joint->parent или joint
       origin; детерминированный tie-break по joint index, веса
       нормализованы sum=1, min_weight отсечение), лимиты; ошибки
       (EmptyMesh/EmptySkeleton/PoseMismatch/NonFinite/LimitExceeded/
       InvalidOptions/VertexLimit) — без частичных мутаций.
     - `DccRig::from_explicit(doc, skeleton, pose, weights)` (проверить
       длину == vertex_count, валидность skinning::SkinWeights) и
       `weights()`/`vertex_count()`/`joint_count()`.
     - `DccRig::deform_positions(&self, doc: &DccDocument, skeleton:
       &SkeletonAsset, pose: &Pose) -> Result<Vec<[f32;3]>, ...>` или
       `deform_mesh(...) -> Result<MeshAsset, ...>`: через
       `skinning::Skinning`/SkinInstance (LBS или DQS по опции) построить
       палитру из pose (`update_palette`/аналог), применить к bind vertices
       (позиции + нормали), вернуть деформированные позиции/нормали (и/или
       MeshAsset) детерминированно, finite, с лимитами; проверка pose/skeleton
       и совпадения вершин (bind doc vertex count == weights len).
     - `deform_document_preview`? опционально: вернуть новый `EditableMesh`
       с деформированными позициями/нормалями (не мутируя bind-документ) —
       для UI-превью; можно только `Vec<[f32;3]>`.
   - Тесты: 2-3-суставный тестовый скелет (создать SkeletonAsset/Pose по
     API skeleton.rs), Box/Plane из `build_primitive` + project_uvs:
     auto_bind → weights.len == vertex_count, сумма весов ~1, <=8 влияний,
     детерминизм/повторный bind бит-идентичен; identity pose → позиции
     совпадают с bind; поворот сустава двигает удалённые вершины/не двигает
     связанные с другим суставом (разумные допуски); LBS vs DQS различие/
     finite; from_explicit ошибки длины/невалидных весов; ошибки
     empty/mismatch/NaN/limits/options; большие/граничные меши в лимитах,
     без unwrap/expect/panic/TODO/новых allow; zero-deps; MSRV 1.70; safe
     Rust.
2. Проверки: `cargo test --lib ga_dcc::`, `cargo test --lib skinning::`,
   `cargo test --lib skeleton::`, `cargo check`, `rustfmt --edition 2021
   src\ga_dcc.rs`, clippy по ga_dcc.rs; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (UI-интеграция — T-338c2). Без
коммитов/push.
