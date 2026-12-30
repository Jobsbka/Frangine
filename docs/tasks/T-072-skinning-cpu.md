# T-072 — `skinning.rs`: CPU-эталон PGA-LBS + PGA-DQS, веса, нормали/касательные

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 14:14 GMT+3. Возвращено: 2026-12-30 14:19 GMT+3.
Длительность (факт): 5 мин.

## Результат приёмки (T-072)
- `skinning.rs` (новый модуль, `pub mod skinning;` в `lib.rs`):
  `MAX_INFLUENCES=4`, `SkinningMode::{Lbs, DualQuaternion}` (Default=Lbs),
  `SkinWeights{joints:[u16;4], weights:[f32;4]}` с
  `canonicalize`/`from_influences` (finite/≥0, отброс ≤ EPS, слияние
  дубликатов суставов, сортировка по весу/индексу, top-4, Σ>EPS,
  нормализация, пустые слоты 0), `validate(joint_count)`, `rigid`, `sum`,
  `is_empty`; `SkinningError` (LengthMismatch/InvalidWeight/
  DegenerateWeights/InvalidJoint/DegenerateNormal/OutputTooSmall/
  Skeleton(SkeletonError)/Ga(GaError), Display+Error+source+From,
  Debug/Clone/PartialEq).
- `SkinnedVertex`/`skin_vertex` (бесплатная функция-вершина) и
  `SkinInstance`: preallocated palette/positions/normals/tangents +
  work-буферы (транзакционность), `new`, `update_palette` (стековый staging
  `[Motor; MAX_JOINTS]`, `palette[j]=world[j]*inv_bind[j]`, без аллокаций),
  `skin`, `skin_with_tangents`, getters palette/positions/normals/tangents/
  vertex_count/capacity/joint_count; в цикле по вершинам нет аллокаций/
  Vec::push/String/HashMap/форматирования; предвалидация длин/всех весов/
  буфера/конечности входов; ошибки не оставляют частичных мутаций.
- PGA-LBS: позиции f64-аккумулятор Σ w·apply_point + checked f32; нормали
  Σ w·transform_direction + normalize с детерминированным fallback на первое
  влияние (weight>0) при вырождении (twist 180°), затем DegenerateNormal;
  касательные — transform_direction + ортогонализация Грама–Шмидта +
  normalize. PGA-DQS: влияния weight>0 -> `Motor::blend` (T-070 sign
  alignment/Study projection), затем apply_point/transform_direction;
  касательные ортогонализуются; ошибки Ga -> SkinningError::Ga.
- Меш без нормалей: позиции обновляются, normals()/tangents() пустые,
  буферы переиспользуются для последующих мешей с нормалями.
- 20 тестов `skinning::` (canonicalize/tie/top-4/микровеса/дубликаты/
  ошибки/validate/rigid; candy-wrapper oracle: LBS 90°≈0.7071r, 180°≈0;
  DQS 90°/180°≈r; fallback нормали twist 180°; identity/bind; 1 влияние vs
  apply_point/transform_direction; 2/3/4 влияния vs независимый эталон;
  antipodal 2π/>180°; translation/rotation/composed; нормали/касательные
  unit/ортогональность/degenerate; меш без нормалей; 1000 поз finite/
  детерминизм/переиспользование буферов; LengthMismatch/InvalidJoint/
  OutputTooSmall/InvalidWeight/DegenerateWeights/DegenerateNormal/Ga/
  Skeleton, Display+Error+source, транзакционность);
  `cargo test --lib skinning::` — 20 passed; `cargo test --lib` — 717
  passed; `cargo clippy --lib --tests -- -D warnings` — 0.
- Риски/замечания: ошибки canonicalize/validate вне контекста вершины
  сообщают vertex=0 (как JointLimits::validate; в skin — реальный индекс);
  касательные через отдельный skin_with_tangents (в MeshAsset касательных
  пока нет), при отсутствии нормалей только трансформируются/нормируются;
  `SkinInstance::new` держит work-буферы ради транзакционности (память 2×;
  оптимизация/стриминг — позже); `MAX_INFLUENCES=4` — начальный layout,
  расширение JOINTS_1/WEIGHTS_1 отдельно.
Основание: `docs/ANIMATION_RESEARCH.md` §1.3–1.5, §3.3, §3.5, §7.2;
ADR-014; T-070 (`Motor::blend`/`nlerp` в `ga.rs`, принят `93975dd`);
T-071 (`skeleton.rs`: `SkeletonAsset`/`Pose`). Зависит от T-070/T-071.

## Цель
Новый модуль `3tone/rust/src/skinning.rs` (+ `pub mod skinning;` в `lib.rs`):
канонические веса скиннинга (`SkinWeights`, top-4, сортировка/перенормировка,
валидация), CPU-эталон **PGA-LBS** и **PGA-DQS** (через `Motor::blend`),
расчёт палитры `S_j = W_j · inv_bind_j` из `SkeletonAsset`/`Pose`,
скиннинг позиций/нормалей/касательных в preallocated буферы без аллокаций
в горячем методе, детерминизм и headless-тесты с analytic oracle
(candy-wrapper). Без GPU/шейдеров/FBX.

## Объём (только `3tone/rust/src/skinning.rs` + строка `pub mod skinning;`
в `lib.rs`; другие файлы не трогать)
1. **Константы/типы:**
   - `MAX_INFLUENCES: usize = 4` (top-4 скиннинг; задел на 8 не нужен в API
     или документировать).
   - `SkinningMode { Lbs, DualQuaternion }` (Copy/Debug/PartialEq;
     `Default` = LBS? — выбрать/задокументировать; для персонажей DQS —
     опция).
   - `SkinWeights` (Clone/Copy?/Debug/PartialEq): `joints: [u16; 4]`,
     `weights: [f32; 4]`; конструктор `SkinWeights::canonicalize(&[(u16, f32)])
     -> Result<Self, SkinningError>` (или `from_influences`):
     * валидация finite/неотрицательных весов; `weight <= EPSILON`
       отбрасываются (или <0 ошибка; NaN/Inf/negative -> `InvalidWeight`);
     * сортировка по убыванию веса, tie — по возрастанию индекса сустава
       (детерминизм);
     * берём top-4 (лишние влияния отбрасываются; можно вернуть флаг/счётчик
       отброшенных или метод `canonicalize_with_dropped` — не обязательно);
     * сумма > EPSILON, иначе `DegenerateWeights`/`InvalidWeight`;
     * нормализация `w_i /= sum`;
     * пустые слоты: `weights=0.0`, `joints=0` (документировать);
     * `validate(&self, joint_count: usize) -> Result<(), SkinningError>`:
       длины/индексы `< joint_count` (для слотов с weight>0), finite/>=0,
       сумма ≈1 (допуск), нет NaN; `is_empty`/`sum`.
     * `SkinWeights::rigid(joint: u16) -> Self` (1.0 на сустав, если удобно).
   - `SkinBinding`/`SkinData` (или просто срезы `&[SkinWeights]`):
     документировать контракт: weights.len() == mesh.vertices.len();
     можно структуру `SkinMesh<'a>`/`SkinInput`, но не обязательно.
   - `SkinningError` (Debug/Clone/PartialEq/Display+Error+source):
     `LengthMismatch { weights, vertices }`, `InvalidWeight { vertex }`,
     `DegenerateWeights { vertex }`, `InvalidJoint { vertex, joint }`,
     `DegenerateNormal { vertex }`, `OutputTooSmall { ... }`,
     `Skeleton(SkeletonError)`/`Ga(GaError)` (+From, source) — без паник.
2. **Палитра и CPU-скиннинг:**
   - `placeholder`/API: `SkinInstance`/`SkinBuffers` (имя на усмотрение,
     задокументировать): создаётся один раз на инстанс с `SkeletonAsset`
     (или `joint_count`) и `vertex_count`; содержит preallocated
     `palette: Vec<Motor>`, `positions: Vec<[f32; 3]>`,
     `normals: Vec<[f32; 3]>`, опционально `tangents: Vec<[f32; 3]>`.
     Методы:
     * `new(skeleton: &SkeletonAsset, vertex_count: usize) -> Self` (или
       `with_capacity`; аллокации только здесь);
     * `update_palette(&mut self, skeleton: &SkeletonAsset, pose: &Pose)
       -> Result<(), SkinningError>`: проверить длины (joint_count ==
       skeleton.len() == pose.world().len(), иначе `LengthMismatch`/`Skeleton`);
       `palette[j] = pose.world()[j].compose(&skeleton.joints()[j].inv_bind)?`;
       без аллокаций; при ошибке — без частичных изменений (сначала
       проверить длины; compose ошибки редки — можно писать в palette
       после проверки; либо стековый буфер `[Motor; MAX_JOINTS]` как в
       Pose; детерминизм).
     * `skin(&mut self, mesh: &MeshAsset, weights: &[SkinWeights], mode:
       SkinningMode) -> Result<(), SkinningError>` (или `skin_with_normals`):
       проверки: `mesh.vertices.len() == weights.len() == positions.len()`
       (иначе `LengthMismatch`/`OutputTooSmall`); `weights[i].validate(
       palette.len())` (или проверить индексы в цикле — до мутаций! чтобы
       ошибка не оставляла частичный вывод: провалидировать все веса и
       нормали входа заранее, затем писать; либо задокументировать
       транзакционность через предвалидацию); если у меша есть нормали и
       буфер normals достаточного размера — считать нормали, иначе пустой
       normals / ошибка (выбрать и задокументировать; лучше: `normals`
       переиспользуется/ресурс, при отсутствии нормалей у меша — не
       трогать/очистить; при наличии — длина должна совпадать, иначе
       `OutputTooSmall`).
       **Внутри цикла по вершинам — никаких аллокаций/Vec/String/Box/
       HashMap/format!/Vec::push; только срезы/фиксированные массивы.**
       * `SkinningMode::Lbs` (PGA-LBS): для каждой вершины:
         `v' = Σ_i w_i * palette[j_i].apply_point(v)` (взвешенная сумма
         преобразованных точек; f64-аккумулятор для точности, checked f32);
         нормаль: `n' = normalize(Σ_i w_i * palette[j_i].
         transform_direction(n))`; если нормаль вырождена (длина <= EPSILON,
         например twist 180° 50/50) — детерминированный fallback: нормаль
         первого влияния с weight>0 (или исходная нормаль, нормализованная);
         если и она вырождена — `DegenerateNormal { vertex }`; касательные
         (если поддержать): тот же transform_direction + ортогонализация
         к нормали (Грама–Шмидта) + normalize, при вырождении — ошибка/fallback.
       * `SkinningMode::DualQuaternion` (PGA-DQS): собрать влияния
         `(palette[j_i], w_i)` (до 4; пропускать weight==0), вызвать
         `Motor::blend(&influences)` (T-070: sign alignment, Study
         projection; ошибки `GaError` -> `SkinningError::Ga`, без паник),
         затем `v' = M.apply_point(v)`, нормаль `normalize(M.
         transform_direction(n))`; касательная — `transform_direction(T)`
         + ортогонализация/нормализация; нулевые веса пропускаются.
       * Нормализация нормалей/касательных — `normalize` с проверкой
         finite/нулевой длины (без `unwrap`).
       * `positions()`/`normals()`/`palette()` getters (срезы);
         `vertex_count()`/`joint_count()`/`mode`; опционально `reset()`.
       * `Pose`/`SkeletonAsset` не мутируются; `SkinInstance` можно
         переиспользовать для многих кадров/поз без реаллокаций;
         `skin` детерминирован (одинаковые входы -> бит-в-бит одинаковые
         positions/normals).
   - Возможно, бесплатная функция `skin_vertex(vertex, normal, weights,
     palette, mode) -> Result<(...), SkinningError>` для тестов/эталона;
     не обязательна, но удобна.
3. **Тесты (`#[cfg(test)]`):** без GPU, детерминированные:
   - `SkinWeights::canonicalize`: >4 влияний -> top-4 по весу (tie — меньший
     joint), нормализация суммы 1; нулевые/микро-веса отброшены; пустой/
     отрицательный/NaN/Inf вес -> ошибка; `validate` ловит индекс >= joint_count,
     NaN, сумму!=1; порядок входов не влияет на результат; `rigid`.
   - **Analytic oracle candy-wrapper**: два сустава, палитра/скелет с
     вращениями вокруг оси на `±θ/2` (или pose mid с поворотом θ, веса
     50/50 vertex на радиусе r): LBS при θ=90° даёт радиус `r·cos(45°) ≈
     0.7071r` (допуск 1e-4), при θ=180° — `≈0`; DQS при θ=90° и 180° —
     радиус `≈ r` (допуск 1e-4/1e-3; 180° sign ambiguity допустима, но
     радиус/finite проверяются); вершины вне оси/вдоль оси — корректны.
   - **Identity/bind**: pose = rest/bind -> palette = identity -> LBS/DQS
     выдают исходные позиции/нормали (допуск 1e-5); 1 влияние =
     `palette.apply_point`/`transform_direction`; 2/3/4 влияния —
     сверка с независимым эталоном (в тесте: LBS сумма через `apply_point`,
     DQS через `Motor::blend` + apply_point); antipodal/поворот >180°
     без NaN; translation-only/rotation-only/composed; несколько вершин с
     разными весами; нормали и касательные (если реализованы): единичная
     длина/ортогональность, вырожденный случай twist 180° LBS -> fallback
     без NaN; меш без нормалей; `SkinInstance` переиспользование (1000
     кадров/поз, разные позы — finite, детерминизм бит-в-бит при
     одинаковых входах); `LengthMismatch` (веса != вершины, pose !=
     skeleton), `InvalidJoint`, `OutputTooSmall`/малый буфер, ошибки
     `Display+Error+source`, без частичных мутаций при предвалидации;
   - `cargo test --lib skinning::`, `cargo test --lib` (685+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0), rustfmt. Полные гейты
     не запускай; commit не делай; отчёт по Agents.md.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!` в библиотечной части,
  `#[allow]`/`unsafe`/новые зависимости, правки вне `skinning.rs`/`lib.rs`.
- DQS через наивное `sum w*motor`/`Motor::normalize()` вместо
  `Motor::blend`; LBS как смесь моторов (путаница алгоритмов); отсутствие
  top-4 нормализации/валидации весов; аллокации/`Vec::push`/`String`/
  `HashMap` в `skin`/`update_palette`; паника на вырожденной нормали/
  нулевых весах/битом индексе; `Quaternion`/`Matrix4` math path; тесты
  только на happy path/без candy-wrapper oracle.

## Не-цели
- GPU палитра/шейдеры (T-074/T-076), FBX import весов (T-062d), morph
  targets (T-077), IK (T-078), переписывание `ga.rs` (`Motor::blend` уже
  принят), JSON-сериализация весов (T-071b/позже).
