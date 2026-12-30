# T-070 — PGA3D: DQS-нормализация и смешивание моторов + `nlerp` (OQ-01/OQ-02)

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 14:05 GMT+3. Возвращено: 2026-12-30 14:09 GMT+3.
Длительность (факт): 4 мин.

## Результат приёмки (T-070)
- `ga.rs`: `Motor::project_unit(&Pga3d)` / `Motor::normalize_unit(&self)` —
  dual-quaternion нормализация: `q_r = (-e23, e13, -e12, scalar)`,
  `q_d = (e1e0, e2e0, e3e0, e1230)` (pure translation
  `T=1+0.5(tx e1e0+ty e2e0+tz e3e0)` → `q_r=(0,0,0,1)`,
  `q_d=0.5(tx,ty,tz,0)`); `len=|q_r|`; `q_r'=q_r/len`;
  `q_d'=(q_d - q_r'⟨q_r',q_d⟩)/len`; проверки finite/even/len>EPSILON →
  `NonFinite`/`InvalidMotor`/`DegenerateMotor`; без аллокаций/`Quaternion`/
  `Matrix4`.
- `Motor::blend(&[(Motor,f32)])`: валидация весов (finite/≥0/Σ>EPS;
  нормализация весов), опорный мотор = max вес (tie — меньший индекс),
  sign alignment по 4D dot вращательных частей, сумма 8 even-коэффициентов
  в f64 + checked f32, `normalize_unit`; zero-weight игнорируются; ошибки
  типизированы; детерминизм.
- `Motor::nlerp(&self, other, t)`: `t` finite, clamp `0..=1`, sign alignment
  `other` к `self`, `(1-t)·self+t·other` в f64 + `normalize_unit`;
  endpoints/clamp/antipodal; без Quaternion/Matrix4.
- 10 новых тестов `ga::` (round-trip identity/rotation/translation/composed,
  явная проверка dual-маппинга, Study condition `⟨q_r,q_d⟩≈0`, `M·~M`
  unit, масштабирование 2×/-1×/1e30/extreme, ошибки zero/NaN/odd/overflow;
  blend 1/2/3/4 влияний vs независимый DQ-oracle в тесте, antipodal
  `M/-M`, `R/-R`, twist 180° 50/50: радиус сохраняется, LBS-эталон ~0;
  перестановка входов ≤1e-5; Σw=2.0; zero-weight; невалидные веса/моторы;
  LCG 160 комбинаций; nlerp endpoints/середина/clamp/antipodal/детерминизм/
  ошибки); `cargo test --lib ga::` — 44 passed; `cargo test --lib` — 685
  passed; `cargo clippy --lib --tests -- -D warnings` — 0; rustfmt ok.
- Риски/замечания: twist ровно 180° имеет standard shortest-arc
  неоднозначность знака угла (радиус/объём сохраняются, тест допускает оба
  знака); общий знак коэффициентов `blend` не канонизируется (при точном
  равенстве весов и antipodal-опорных моторах перестановка может дать `-M`
  с тем же rigid-трансформом — задокументировано; для разных весов
  коэффициенты совпадают). `sclerp`/`Rotor` — T-082; `SkeletonAsset/Pose` —
  T-071.
Основание: `docs/ANIMATION_RESEARCH.md` (§1.3, §4.2, §8 OQ-01/OQ-02),
`docs/ADR/ADR-014-animation-rig-pga.md`, текущий `3tone/rust/src/ga.rs`
(`Pga3d` — 16 коэффициентов, `Motor` — even versor: scalar + spatial
bivectors + ideal bivectors + pseudoscalar; `from_multivector`/`normalize`
требуют `M·~M` скаляр и НЕ подходят для сырой смеси; `slerp` сейчас через
`Quaternion` + линейный перенос). Зависит от T-040/T-043/T-044d (в main).

## Цель
Добавить в `ga.rs` математически корректное **смешивание rigid-моторов**
для скиннинга/animation (PGA-DQS, OQ-01) и **`nlerp`** (OQ-02), не меняя
существующую семантику `Motor::slerp`/`MotorTrack` и не вводя второй
math path (`Quaternion`/`Matrix4` в ядре не использовать для новой логики,
кроме проверки/эталона в тестах). Это фундамент T-071/T-072 (Skeleton/Pose/
skinning) и DEMO-003.

## Математический контракт (задокументировать в doc-комментариях `ga.rs`)
1. **Проблема.** Линейная комбинация `B = Σ w_i · M_i` unit-моторов уже не
   unit-мотор: в dual-quaternion виде (`q = q_r + ε q_d`) условия
   единичности: `||q_r|| = 1` и `⟨q_r, q_d⟩ = 0` (Study condition).
   Существующий `Motor::normalize()` (через `M·~M = scalar`) на сырой сумме
   вернёт `InvalidMotor`/`DegenerateMotor` — его использовать нельзя.
2. **Новый публичный API (имена можно уточнить, но задокументировать):**
   - `Motor::normalize_unit(&self) -> Result<Motor, GaError>` (или
     `Motor::project_unit(mv: &Pga3d)`/`Motor::from_unchecked`-вариант):
     проекция even-мультивектора на многообразие unit-моторов по
     dual-quaternion нормализации:
     * проверить finite и «even» (нечётные коэффициенты = 0; иначе
       `InvalidMotor`/`NonFinite`);
     * разложить на вращательную `q_r` (4 компонента: scalar + spatial
       bivectors) и dual-часть `q_d` (4 компонента: ideal bivectors +
       pseudoscalar) в соответствии с принятым в `ga.rs` базисом
       (`to_quaternion`/`from_quaternion` уже задают знаки/порядок `q_r`;
       отображение `q_d` вывести и проверить тестами: pure translation
       `T = 1 + 0.5(tx·e1e0 + ty·e2e0 + tz·e3e0)` должен давать
       `q_r = 1`, `q_d = 0.5·(tx,ty,tz,0)` в quaternion-координатах — знаки/
       порядок зафиксировать и покрыть round-trip-тестом);
     * `len = |q_r|`; если `len <= EPSILON` или не finite ->
       `DegenerateMotor`/`NonFinite`;
     * `q_r' = q_r / len`;
     * `q_d' = (q_d - q_r' * ⟨q_r', q_d⟩) / len` (эквивалент деления на
       dual-норму `|q_r| + ε⟨q_r,q_d⟩/|q_r|`; проверить, что
       `⟨q_r', q_d'⟩ = 0`);
     * собрать `Motor` из `q_r'` и `q_d'` (все 16 коэффициентов, чётные
       позиции; проверить `M·~M` — scalar 1 / pseudoscalar 0 в пределах
       допуска, или проверить `approx` по коэффициентам; результат должен
       проходить существующие `Motor`-инварианты и `apply_point`).
   - `Motor::blend(influences: &[(Motor, f32)]) -> Result<Motor, GaError>`
     (или `blend_motors`): DQS-смешивание:
     * пустой список/все веса 0/отрицательный/NaN/Inf вес -> типизированная
       ошибка (`DegenerateMotor`/`NonFinite`/новый вариант, если нужно;
       без паник); сумма весов > EPS, нормализовать веса внутри (или
       требовать Σ=1? — лучше нормализовать `w_i /= Σw` и задокументировать);
     * опорный мотор = влияние с максимальным весом; при равенстве — с
       минимальным индексом в срезе (детерминизм);
     * sign alignment: для каждого влияния, если inner product вращательных
       частей `⟨R_i, R_ref⟩ < 0` (4D dot по `q_r`; при равенстве 0 —
       оставить знак), взять `-M_i` (все 8 чётных коэффициентов с минусом;
       `-M` — тот же rigid-трансформ);
     * `B = Σ w_i · aligned(M_i)` (сумма 8 even-коэффициентов в f64-аккумуляторе
       для точности, затем checked f32);
     * `Motor::normalize_unit(B)`.
     * Свойства (тесты): результат finite, unit, `apply_point`/`transform_direction`
       работают; один вход = тот же трансформ; antipodal входы (`M2` → `-M2`)
       дают тот же результат; перестановка входов — совпадение в допуске
       (1e-5); 2 влияния 50/50 twist 180° сохраняют радиус (в отличие от
       LBS `r·cos(θ/2)`); 3–4 влияния детерминированы; нулевые веса
       игнорируются; сумма весов != 1 нормализуется.
   - `Motor::nlerp(&self, other: &Motor, t: f32) -> Result<Motor, GaError>`:
     * `t` finite; для `t` вне `0..=1` — clamp к `[0,1]` (или reject —
       выбрать и задокументировать; предпочтительно clamp как у slerp-подобных
       интерполяций, но проверить существующий `slerp` и согласовать);
     * sign alignment `other` относительно `self` (4D rotor dot < 0 -> `-other`),
     * `B = (1-t)·self + t·other`, `normalize_unit(B)`;
     * `t=0`/`t=1` возвращают (в пределах допуска) исходные моторы;
       результат finite/unit; не использует `Quaternion`/`Matrix4`.
3. **Совместимость:** существующие `Motor::normalize`, `from_multivector`,
   `slerp`, `compose`, `apply_point`, `to_matrix`, `from_matrix` и все
   текущие тесты `ga::` не менять по семантике (можно только добавить
   doc-ссылку). `#[derive]`/API-стиль как в `ga.rs`. Никаких `unwrap()`/
   `expect()`/`panic!`/`unsafe`/`#[allow]`/`TODO` в библиотечной части
   (в тестах `unwrap` допустим).
4. **Тесты (`#[cfg(test)]` в `ga.rs`), минимум:**
   - `normalize_unit`: identity/rotation/translation round-trip; unit
     `M·~M`/Study condition (можно проверить через коэффициенты/геометрическое
     произведение: `M * reverse(M)` scalar with zero non-scalar/pseudoscalar
     within tolerance, и `⟨q_r,q_d⟩≈0`); нулевой/NaN/odd/огромный -> ошибка;
     масштабированный мотор (2·M) нормализуется к тому же трансформу;
   - `blend`: 1 влияние; 2 влияния translation/rotation/composed vs
     независимый эталон (в тесте можно реализовать независимый
     dual-quaternion путь через примитивные f64-операции/Quaternion для
     сверки — только в тестах); antipodal (`M` и `-M`; `R` и `-R`);
     twist 180° 50/50: точка на радиусе `r` остаётся на радиусе `r`
     (DQS), а LBS-эталон в тесте (`Σ w·apply_point`) даёт `≈0`; 3/4
     влияния; перестановка; нулевые/невалидные веса; сумма весов 2.0;
     все нулевые -> ошибка; NaN/Inf моторы -> ошибка; 100+ случайных
     детерминированных комбинаций (LCG) — finite/unit без паник;
   - `nlerp`: endpoints, середина rotation (сравнить с ожидаемым
     нормализованным кватернионом/или `slerp` при малом угле в допуске),
     antipodal (`nlerp(M, -M, 0.5)` не NaN), clamp/валидация `t`, determinism;
   - существующий `ga::` тест-набор зелёный; `cargo test --lib` (675+),
     `cargo check`, `cargo clippy --lib --tests -- -D warnings` — 0 ошибок;
     `rustfmt --edition 2021 rust/src/ga.rs`. Полные гейты не запускай.
5. **Оформление:** doc-комментарии на английском (математика/инварианты/
   ошибки/детерминизм/почему не `normalize()`); только `3tone/rust/src/ga.rs`;
   docs/CHANGELOG/RUST_MIGRATION не трогать (обновит владелец); без новых
   зависимостей; MSRV 1.70. Отчёт по Agents.md с временем, формулами/API/
   тестами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, правки вне `ga.rs`.
- «DQS» как наивное деление 8 коэффициентов на норму или вызов
  `Motor::normalize()` на сырой смеси; отрицание Study condition; отсутствие
  sign alignment (antipodal схлопывает в 0/NaN); порядок входов меняет
  результат существенно; веса не валидируются; `nlerp` через
  `Quaternion`/`Matrix4`; сломан существующий `slerp`/`normalize`/тесты;
  тесты только на happy path.

## Не-цели
- `sclerp`/screw-exp/log (T-082), `Rotor`-тип, SkeletonAsset/Pose/skinning
  (T-071/T-072), изменение `ga_animation.rs`/узлов, GPU, FBX — отдельные
  задачи; изменение существующей семантики `Motor::slerp`.
