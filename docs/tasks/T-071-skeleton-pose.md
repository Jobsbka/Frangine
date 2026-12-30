# T-071 — `skeleton.rs`: `SkeletonAsset`, `Joint`, `JointLimits`, `Pose` (FK на PGA3D)

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 14:10 GMT+3. Возвращено: 2026-12-30 14:13 GMT+3.
Длительность (факт): 3 мин.

## Результат приёмки (T-071)
- `skeleton.rs` (новый модуль, `pub mod skeleton;` в `lib.rs`):
  `MAX_JOINTS=64`, `MAX_JOINT_NAME_LEN=128`, `SKELETON_VERSION=1`, допуск
  bind/unit-моторов `1e-3`.
- `JointLimits` (min/max euler/trans, enabled; validate finite всегда,
  min<=max при enabled; Default), `Joint` (pub name/parent/rest_local/
  bind_world/inv_bind/deform/socket/limits), `RestJoint` +
  `SkeletonAsset::from_rest_pose` (FK bind_world по rest_local,
  inv_bind=bind_world.inverse(), затем строгий `new`), `SkeletonAsset::new`
  (1..=MAX_JOINTS, root на 0 единственный, parent<i, уникальные непустые
  имена ≤128 без control-символов, limits, finite unit-моторы,
  bind_world≈FK и bind_world*inv_bind≈identity; без частичных мутаций);
  getters joints/joint/len/is_empty/version/find_joint/root/validate.
- `SkeletonError`: Debug/Clone/PartialEq/Display+Error+source; варианты
  EmptySkeleton/TooManyJoints/InvalidParent/MultipleRoots/EmptyName/
  NameTooLong/InvalidName/DuplicateName/InvalidLimits/InvalidMotor/
  InconsistentBind/InconsistentInverseBind/LengthMismatch/InvalidIndex/
  UnsupportedVersion/Ga(GaError)+From.
- `Pose`: preallocated local/world ровно len + пустой morph_weights; new/
  reset_to_rest (транзакционно, откат local при ошибке FK)/update_world
  (линейный проход, стековый буфер [Motor; 64], без аллокаций/рекурсии/
  строк/HashMap, коммит world только после успеха)/local/local_mut/
  set_local с проверкой индекса/world/world_joint/morph_weights(_mut).
- 12 тестов `skeleton::` (3-уровневая иерархия root→mid→end: bind≈FK,
  bind*inv_bind≈I, find_joint/root/len/version, детерминизм; Pose rest ==
  bind_world; изменение local mid/root двигает поддерево, golden
  apply_point; аналитический FK поворот 90°+переносы; 1000 прогонов
  finite/стабильность; все категории ошибок incl. LengthMismatch без
  мутаций/set_local вне диапазона/битый from_rest_pose; Display/Error/
  source; Clone/PartialEq); `cargo test --lib skeleton::` — 12 passed;
  `cargo test --lib` — 697 passed; `cargo clippy --lib --tests -- -D
  warnings` — 0.
- Риски/замечания: `InvalidMotor` защитно реализован, но через публичные
  конструкторы `Motor` недостижим (тест без unsafe невозможен;
  валидация присутствует); `reset_to_rest` пересчитывает FK (совпадает с
  bind_world из from_rest_pose бит-в-бит, для ручного new — в пределах
  1e-3); JSON-сериализация — T-071b (не входит).
Основание: `docs/ANIMATION_RESEARCH.md` §3.1–3.2, §7.2; ADR-014;
`docs/tasks/T-070-motor-blend-dqs.md` (принят, `93975dd`, `Motor::blend`/
`nlerp`/`project_unit` в `ga.rs`). Зависит от T-070/T-040/T-043.

## Цель
Новый модуль `3tone/rust/src/skeleton.rs` (+ `pub mod skeleton;` в `lib.rs`):
immutable `SkeletonAsset` (иерархия joints в topological order, rest/bind/
inverse bind на `Motor`, лимиты/flags, валидация, лимиты размера) и
mutable preallocated `Pose` с детерминированной FK-аккумуляцией без
аллокаций (`world[i] = world[parent].compose(local[i])`). JSON-сериализация
— отдельно (T-071b), в этой задаче не нужна. Без GPU/рендера/FBX.

## Объём (только `3tone/rust/src/skeleton.rs` + строка `pub mod skeleton;`
в `3tone/rust/src/lib.rs`; другие файлы не трогать)
1. **Константы/лимиты:** `MAX_JOINTS: usize = 64` (базовый лимит палитры, расширяемый UBO/texture;
   как в исследовании), `MAX_JOINT_NAME_LEN: usize = 128`; публичные/документированные.
2. **`JointLimits`** (Copy/Debug/PartialEq; `Default` — `enabled=false`,
   широкие/нулевые границы): поля `min_euler: [f32;3]` (градусы),
   `max_euler: [f32;3]`, `min_trans: [f32;3]`, `max_trans: [f32;3]`,
   `enabled: bool`; `validate(&self) -> Result<(), SkeletonError>`:
   finite, `min <= max` по всем осям (для euler/trans); `disabled` limits
   тоже должны быть finite (или игнорировать? — задокументировать: finite
   всегда); при желании `is_valid()`.
3. **`Joint`** (Clone/Debug/PartialEq): публичные поля:
   - `name: String` (непустое, ≤128 символов, без control-символов
     `char::is_control`, trim? — валидировать; имена уникальны в скелете);
   - `parent: Option<u16>`;
   - `rest_local: Motor` (локальный rest-трансформ относительно parent);
   - `bind_world: Motor` (мировой bind-трансформ в bind pose);
   - `inv_bind: Motor` (обратный bind; rigid, `Motor`);
   - `deform: bool` (участвует в скиннинге), `socket: bool` (точка
     привязки/сокет);
   - `limits: JointLimits`.
4. **`SkeletonAsset`** (Clone/Debug/PartialEq): `joints: Vec<Joint>` +
   `version: u32` (константа `SKELETON_VERSION = 1`) + методы:
   - `new(joints: Vec<Joint>) -> Result<Self, SkeletonError>` — строгая
     валидация до возврата (никаких частичных мутаций):
     * `1..=MAX_JOINTS` суставов;
     * topological order: joint[0] — единственный root (`parent == None`);
       для `i > 0` `parent = Some(p)` с `p < i`; self-parent/out-of-range/
       второй root/цикл -> `SkeletonError`; 
     * имена: непустые, ≤128 chars, без control-символов, уникальные;
     * limits валидны;
     * `rest_local`, `bind_world`, `inv_bind` — конечные unit-моторы
       (finite коэффициенты; `bind_world * inv_bind ≈ identity` в разумном
       допуске, например 1e-3 через `Motor::approx_eq`/`apply_point`;
       `bind_world` согласован с FK из `rest_local`: для root
       `bind_world ≈ rest_local`, для child
       `bind_world[i] ≈ bind_world[parent].compose(&rest_local[i])` с
       допуском 1e-3) — расхождение -> `InconsistentBind`/`InconsistentInverseBind`
       (типизированно, с индексом сустава);
     * число joints <= MAX_JOINTS, иначе `TooManyJoints`.
   - `from_rest_pose(rest_joints: Vec<RestJoint>) -> Result<Self, SkeletonError>`
     (или `Joint::from_rest` + конструктор — имя на усмотрение, но
     задокументировать): удобный конструктор, где задаются только
     name/parent/rest_local/deform/socket/limits, а `bind_world` считается
     FK по `rest_local`, `inv_bind = bind_world.inverse()`; результат
     проходит те же инварианты `new`. `RestJoint` — публичная структура
     (или `Joint::rest(...)`); без дублирования логики валидации.
   - getters: `joints(&self) -> &[Joint]`, `joint(&self, index: usize) ->
     Option<&Joint>`, `len()`/`is_empty()`/`version()`,
     `find_joint(&self, name: &str) -> Option<u16>` (O(n) только для
     импорта/отладки, не для кадра; задокументировать), `root()` (индекс 0),
     `validate(&self) -> Result<(), SkeletonError>` (повторная проверка).
   - без `Vec::push`/аллокаций в рантайм-методах `Pose`.
5. **`Pose`** (Clone/Debug/PartialEq): preallocated состояние экземпляра:
   - поля (можно private с доступами): `local: Vec<Motor>` (длина =
     joints.len()), `world: Vec<Motor>` (длина = joints.len()),
     `morph_weights: Vec<f32>` (preallocated, пока пустой/нулевой длины —
     задел под T-077; либо `Vec::new()` без аллокаций в кадре);
   - `new(skeleton: &SkeletonAsset) -> Self` — выделяет ровно len слотов
     (local/world), заполняет rest_local/identity или rest? —
     `reset_to_rest` в конце; `try_new` не обязателен (Vec::try_reserve
     можно использовать, но конструктор может вернуть Result при OOM?
     лучше `new` с `Vec::with_capacity`/`vec!` — в конструкторе аллокации
     допустимы; в `update_world` — нет);
   - `reset_to_rest(&mut self, skeleton: &SkeletonAsset) -> Result<(), SkeletonError>`:
     проверка `skeleton.len() == self.local.len()` (иначе `LengthMismatch`,
     без частичных изменений), копирование `rest_local` в `local`, вызов
     `update_world` (или world = bind_world; проверить, что совпадает);
   - `update_world(&mut self, skeleton: &SkeletonAsset) -> Result<(), SkeletonError>`:
     * проверить длины local/world == skeleton.len() до изменений (иначе
       `LengthMismatch`; состояние не менять);
     * FK одним линейным проходом в topological order:
       `world[i] = match parent { None => local[i], Some(p) => world[p].compose(&local[i]) }`;
     * **без аллокаций** (никаких Vec/String/Box/format!/HashMap внутри;
       для транзакционности при ошибке `compose` можно использовать
       фиксированный стековый буфер `[Motor; MAX_JOINTS]` (Motor — Copy),
       затем скопировать в `self.world`; при ошибке `world` не меняется);
     * ошибки `compose` (overflow) -> типизированная `SkeletonError::Ga`
       (или `NonFinite`), без паники;
     * детерминизм: одинаковые local/skeleton -> бит-в-бит одинаковый world;
   - `local(&self) -> &[Motor]`, `local_mut(&mut self) -> &mut [Motor]`
     (или `set_local(&mut self, index: usize, motor: Motor) -> Result<(), SkeletonError>`
     с проверкой индекса; можно оба; если `local_mut` — без проверки длины?),
     `world(&self) -> &[Motor]`, `world_joint(&self, index: usize) ->
     Option<&Motor>`, `morph_weights(&self) -> &[f32]`,
     `set_morph_weights`/`morph_weights_mut` (проверка длины/finite, если
     просто — можно задел без логики);
   - `update_world` не должен пересчитывать/аллоцировать; `Pose` можно
     переиспользовать после `reset_to_rest`/изменения `local`.
6. **Ошибки `SkeletonError`** (Debug/Clone?/PartialEq?/Display+Error+source;
   варианты с индексами/именами, без String-склейки там, где можно):
   `EmptySkeleton`, `TooManyJoints`, `InvalidParent { joint, parent }`,
   `MultipleRoots`/`NotRooted`, `EmptyName`/`NameTooLong`/`InvalidName`/
   `DuplicateName` (или общий `InvalidName`), `InvalidLimits { joint }`,
   `InconsistentBind { joint }`, `InconsistentInverseBind { joint }`,
   `LengthMismatch`, `InvalidIndex`, `Ga(GaError)` (+ `From<GaError>`,
   `source` для Ga); Display на английском; без паник.
7. **Оформление/проверки:** doc-комментарии на английском (инварианты,
   topological order, rest vs bind, transactional errors, no-alloc FK,
   units/degrees, MAX_JOINTS); без `unsafe`/`#[allow]`/`unwrap()`/`expect()`/
   `panic!`/`TODO` в библиотечной части (в тестах `unwrap` допустим),
   zero-deps, MSRV 1.70. Тесты (`#[cfg(test)]`):
   - `from_rest_pose` 3-уровневой иерархии (root→mid→end с поворотами/
     переносами): `bind_world` == FK, `bind_world * inv_bind ≈ identity`,
     `find_joint`/root/len/version; детерминизм `new` на тех же данных;
   - `Pose::new/reset_to_rest/update_world`: world == bind_world в rest;
     изменить `local[mid]` (поворот/перенос) -> `world[mid]` и `world[end]`
     совпадают с ручным `bind_world[parent].compose(&local)` (golden точка
     через `apply_point`); root-модификация двигает всё поддерево;
     повторный `update_world` без изменений — бит-в-бит тот же результат;
     1000 прогонов/несколько поз — стабильность/finite; `local_mut`/
     `set_local` проверки индексов;
   - ошибки: пустой скелет, >MAX_JOINTS, self-parent/out-of-range parent/
     parent>=i/второй root, пустое/длинное/control/дублирующееся имя,
     NaN/Inf или min>max в limits, битый bind_world / неверный inv_bind
     (но вернуть без паник), `Pose` с чужим skeleton -> `LengthMismatch`
     без частичных изменений, `set_local` вне диапазона; `from_rest_pose`
     с битым parent -> ошибка; все ошибки Display+Error, `source` для Ga;
     `Clone`/`PartialEq` работают;
   - `cargo test --lib skeleton::`, `cargo test --lib` (685+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0 ошибок), rustfmt.
     Полные гейты не запускай; commit не делай; отчёт по Agents.md.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечной части,
  `#[allow]`/`unsafe`/новые зависимости, правки вне `skeleton.rs`/`lib.rs`.
- Нет валидации parent/topological order/names/limits/bind-инвариантов;
  `Pose::update_world` аллоцирует/рекурсивен/использует `HashMap`/строки;
  `world` считается через `Matrix4`/`Quaternion` вместо `Motor::compose`;
  ошибки не типизированы или теряют индекс/причину; частичные мутации при
  ошибке `LengthMismatch`; тесты только на happy path.

## Не-цели
- JSON-сериализация `SkeletonAsset`/`Pose` (T-071b), FBX/glTF-импорт
  (T-062c..e), skinning/веса (T-072), IK (T-078), анимационные клипы (T-073),
  GPU/рендер (T-074).
