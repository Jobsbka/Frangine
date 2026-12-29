# T-044d — GA-анимация: ключевые кадры моторов, easing, детерминированная выборка

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 00:38 GMT+3. Возвращено: 2026-12-30 00:39
GMT+3. Длительность (факт): 1 мин.

## Результат приёмки
- `ga_animation.rs`: `Easing` (Linear/Step/EaseInQuad/EaseOutQuad/
  EaseInOutQuad/Smoothstep; строгий `apply` 0..=1, `as_str`/`parse`),
  `MotorKeyframe` (валидация времени/нормализация мотора),
  `MotorTrack::new` (непустой, лимит `MAX_KEYFRAMES=4096`, времена finite
  `>=0` строго возрастают, нормализация поз, детерминированный порядок
  ошибок), `keys/easing/duration/sample/sample_with`, `AnimError: Display +
  Error + source + From<GaError>`.
- `sample`: NaN/Inf -> `InvalidTime`; конечное время <= первого (включая
  отрицательное) clamp к первому, >= последнего — к последнему; точный ключ
  возвращается без интерполяции; внутри сегмента `u` в f64/clamp, easing,
  существующий `Motor::slerp` (decoupled rotor-slerp + линейный перенос),
  проверка finite результата; бинарный поиск, без аллокаций/мутаций.
- Соглашения задокументированы: `duration()` одно-ключевого трека = 0.0;
  clamp времени; семантика Step; `InvalidPose`-ветка защитная (safe API не
  даёт сконструировать невалидный Motor), `AllocationFailed`
  зарезервирован — отмечено в отчёте/ревью.
- 23 теста (easing endpoints/midpoints/монотонность/ошибки, new: empty/limit/
  NaN/negative/duplicate/descending/duration, sample: clamp/точные ключи/
  translation(10)->5/поворот 90°->45° через apply_point/несколько сегментов/
  Step/override/NaN Inf/overflow/детерминизм, Display/Error/source/From);
  `cargo test --lib` — 337 passed; `cargo clippy --lib --tests -- -D warnings`
  — 0 ошибок.
Основание: ADR-011 (GA-моторы — единый аппарат поз/анимации; decoupled
rotor-slerp + линейный перенос), T-044 (сцена/камера/анимация), легаси
`spline`/`meshanim`/`timeline` в Werkkzeug/GenThree (идея ключевых кадров).
Зависит от T-040/T-044a/b/c (done).

## Цель
Новый zero-dependency модуль `3tone/rust/src/ga_animation.rs` (или
`animation.rs`? — имя `ga_animation.rs`, чтобы подчеркнуть GA-аппарат):
детерминированные треки ключевых кадров **моторов** (`MotorKeyframe`/
`MotorTrack`) с easing и выборкой позы через `Motor::slerp` (существующий
decoupled slerp: rotor-slerp + линейный перенос) — без сторонних библиотек,
без фаззи-времени/потоков, с лимитами и типизированными ошибками. Это
фундамент анимации сцены/камеры/HUD-поз в GA-модели движка.

## Объём (новый файл `3tone/rust/src/ga_animation.rs` + одна строка
`pub mod ga_animation;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `Easing` (enum `Copy + Eq + PartialEq`): `Linear`, `Step` (значение 0 до
     конца сегмента, 1 в конце/на ключе), `EaseInQuad`, `EaseOutQuad`,
     `EaseInOutQuad`, `Smoothstep` (3t²−2t³); `apply(&self, t: f32) ->
     Result<f32, AnimError>`: `t` finite, `0..=1` (вне диапазона ->
     `InvalidParameter`? или clamp? — выбери и задокументируй; предпочтительно
     строгая ошибка `InvalidEasing`/`InvalidParameter`), результат finite
     `0..=1`; `as_str`/`parse` при необходимости (без JSON-обязательств).
     `Default` — `Linear`.
   - `MotorKeyframe { pub time: f32, pub pose: Motor }` — валидация: time
     finite `>= 0.0`, pose finite/валидный (unit) мотор; `new(time, pose)`.
   - `MotorTrack { keys: Vec<MotorKeyframe>, easing: Easing }` (поля
     приватные или pub с инвариантом; лучше приватные + конструкторы):
     * `LIMITS`: `MAX_KEYFRAMES = 4096` (или разумный лимит), max duration
     не ограничивать отдельно, но `time` finite;
     * `new(keys: Vec<MotorKeyframe>, easing: Easing) ->
       Result<Self, AnimError>`: непустой список (0 -> `EmptyTrack`), строго
       возрастающие времена (`t[i] < t[i+1]`, иначе `UnsortedKeys`/
       `DuplicateKeyTime`/`InvalidKeyTime`), лимит, валидация каждого мотора
       (finite + unit/нормализуемость: `Motor::normalize` или
       `validate_motor`; невалидный -> `InvalidPose`/`InvalidMotor`),
       без паник/checked;
     * `from_sorted`/`push`/`insert_key` (если просто: вставка с сохранением
       сортировки/атомарностью; иначе только `new` + `keys()`/`easing()`/
       `duration()`);
     * `keys(&self) -> &[MotorKeyframe]`, `easing() -> Easing`,
       `duration() -> f32` (время последнего ключа; для одного ключа 0.0),
       `is_empty` не нужен (валидный трек непуст);
     * `sample(&self, time: f32) -> Result<Motor, AnimError>`:
       * `time` finite (NaN/Inf -> `InvalidTime`), отрицательное время —
         clamp к первому ключу (или ошибка — выбери и задокументируй;
         предпочтительно clamp: до первого ключа = первая поза, после
         последнего = последняя поза);
       * точное совпадение с ключом (в пределах epsilon? лучше точное
         сравнение + проверка; при `time == key.time` вернуть pose ключа);
       * между ключами `i, i+1`: `u = (time - t_i)/(t_{i+1} - t_i)` в `f64`,
         eased = `self.easing.apply(u as f32)`, поза = `keys[i].pose.slerp(
         &keys[i+1].pose, eased)` (использовать **существующий**
         `Motor::slerp`; ошибки GA маппятся в `AnimError`); результат
         проверить finite/валидность; детерминированно;
       * `sample_with(&self, time: f32, easing: Easing)` при желании —
         переопределение easing без мутации трека;
     * `slerp` на существующем motor — не переписывать GA-математику и не
       добавлять второй quaternion/vector-путь; вся поза — `Motor`.
   - `AnimError`: `Display + Error` (+ `From<GaError>`/`source`), варианты:
     `EmptyTrack`, `TooManyKeys { count, max }`, `InvalidKeyTime { index }`
     (NaN/Inf/отрицательное), `NonIncreasingKeyTime { index }` (дубликат/
     убывание), `InvalidPose { index, source: GaError }`, `InvalidTime`,
     `InvalidEasing`, `NumericOverflow`, `AllocationFailed`; без паник.
   - Дополнительно (если просто и полезно): `ScalarKeyframe { time, value }`/
     `ScalarTrack` для скалярных параметров (opacity/weights) с той же
     валидацией/easing/линейной интерполяцией? — **необязательно**; если
     делаешь, то с тестами; иначе не добавляй.
2. **Тесты** (`#[cfg(test)]`, строгие аналитические):
   - `Easing::apply`: endpoints 0/1 для всех, midpoints (Linear=0.5,
     Smoothstep(0.5)=0.5, EaseInQuad(0.5)=0.25, EaseOutQuad(0.5)=0.75,
     EaseInOutQuad(0.5)=0.5, Step(0.5)=0), монотонность на сетке, NaN/Inf/вне
     `0..=1` -> ошибка, детерминизм;
   - `MotorTrack::new`: 0 ключей -> EmptyTrack; >лимита -> TooManyKeys;
     NaN/Inf/отрицательное время -> InvalidKeyTime; равные/убывающие времена
     -> NonIncreasingKeyTime; невалидный/NaN мотор -> InvalidPose;
     валидный трек — duration/keys/easing;
   - `sample`: время до первого (включая отрицательное/clamp) -> первая
     поза; после последнего -> последняя; точные ключи -> точная поза;
     середина между identity и translation(10,0,0) -> translation(5,0,0)
     (линейный перенос slerp); середина между identity и rotation 90° вокруг
     Z -> rotation 45° (проверить `apply_point([1,0,0])` ≈ (√2/2, √2/2, 0));
     композиция rotation+translation на середине — согласованность с
     `Motor::slerp` при том же t и с easing; несколько ключей (3+) —
     правильный сегмент; `Step` держит позу до конца сегмента; NaN/Inf время
     -> InvalidTime; extreme time/overflow -> ошибка/конечный результат;
     детерминизм (два вызова равны); трек не мутируется;
   - `Display`/`Error`/`source`; отсутствие `unwrap()` в библиотечном коде;
     существующие тесты `cargo test --lib` зелёные; `cargo clippy --lib
     --tests -- -D warnings` — 0 ошибок.
3. **Оформление**: doc-комментарии на английском; контракт времени/единиц,
   clamp вне диапазона, семантика Step/easing, decoupled slerp, лимиты — в
   module docs. Файлы только `ga_animation.rs` + строка в `lib.rs`; не трогай
   docs/CHANGELOG/README/другие модули. Без зависимостей/unsafe, MSRV 1.70.
   Локально: rustfmt, `cargo test --lib ga_animation::`, `cargo test --lib`,
   `cargo check`, `cargo clippy --lib --tests -- -D warnings`. Полные гейты
   не запускай. Отчёт по Agents.md с временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне разрешённого
  объёма.
- Собственная quaternion/vector-интерполяция в обход `Motor`/`Motor::slerp`,
  неверная работа с границами/сегментами/временами, паника/overflow на
  NaN/Inf/огромных временах, отсутствие валидации/лимитов.
- Тесты только на happy path; нет тестов на easing endpoints/midpoints,
  ошибки, границы, сегменты, детерминизм.

## Не-цели
- Таймлайн/плеер/события/смешивание нескольких треков/скиннинг/иерархии
  костей (следующие задачи); интерполяция скаляров (если не сделана);
  JSON-сериализация клипов; UI-анимации (UI-056); изменение `ga.rs`/`render`.
