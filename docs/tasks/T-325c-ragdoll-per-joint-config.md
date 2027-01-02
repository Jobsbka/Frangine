# T-325c — PHYS-003c: per-joint конфиг ragdoll (лимиты/оси/массы)

Контекст: T-325b реализовал `ragdoll.rs` (Ragdoll из SkeletonAsset+Pose,
Hinge+AngularLimit, step_fixed/reset_to_pose/impulses/kinematic root), но
угловые лимиты/оси/массы/формы задаются одним общим `RagdollConfig`.
Нужно аддитивно расширить per-joint настройками (без ломки текущего API и
тестов) для анатомически разных суставов/конечностей.

## Файлы (только этот)
- `3tone/rust/src/ragdoll.rs`
Без правок lib.rs (T-338b2 занят), других rust/src (editor — T-318b),
docs, git.

## Задача
1. Добавить аддитивные типы/поля:
   - `JointRagdollOverride`/`PerJointConfig` (или `RagdollJointConfig`):
     опциональные `mass_scale`/`radius_scale`/`shape` (Sphere/Cuboid с
     half_extents), `angular_limit_deg: Option<(f32,f32)>`,
     `local_axis: Option<[f32;3]>`, `pin_kinematic: bool`/`motor`?
     (минимум: масса/форма/угловой лимит/локальная ось), валидация finite/
     диапазонов/лимитов.
   - В `RagdollConfig` аддитивно `joint_overrides: Vec<(usize,
     JointRagdollOverride)>` или `BTreeMap<usize, ...>` (определи, чтобы
     `Default`/существующие литералы `RagdollConfig { ... }` не ломались:
     если литералы в тестах используют все поля без `..Default`, сделай
     отдельный конструктор/метод `with_joint_overrides` или добавь
     `#[non_exhaustive]`? Лучше новый метод `Ragdoll::from_skeleton_with_overrides(
     skeleton, pose, config, overrides: &BTreeMap<usize, JointRagdollOverride>)`
     + существующий `from_skeleton` делегирует с пустой картой — не ломает
     API/тесты).
   - Применить overrides при создании тел/суставов: масса/размеры/форма,
     угловые лимиты/ось при создании `AngularLimit` (ось в локальных осях
     body_a/body_b; проверить sign/конвенцию physics T-325a), kinematic
     root override (если поддерживается physics motion), валидация
     индексов суставов (unknown joint → typed ошибка), NaN/Inf/лимиты
     (`MAX_JOINTS`, `MAX_CONSTRAINTS` с учётом per-joint).
   - Тесты: overrides меняют массу/радиус/форму/угловой предел/ось
     (проверить через поведение/ширину угла/ускорение гравитации), два
     сустава с разными лимитами ведут себя по-разному, неизвестный индекс/
     NaN/невалидная ось/отрицательная масса/слишком много overrides →
     ошибки без частичных изменений, детерминизм, существующие 13 тестов
     ragdoll зелёные, reset_to_pose сохраняет overrides. Без unwrap/expect/
     panic/TODO/новых allow; zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib ragdoll::`, `cargo test --lib physics::`,
   `cargo check`, `rustfmt --edition 2021 src\ragdoll.rs`, clippy по
   ragdoll.rs при возможности; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
