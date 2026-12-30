# T-073 — `animation.rs`: `AnimationClip`, типизированные треки/ключи, сэмплер и `AnimationPlayer`

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 14:20 GMT+3. Возвращено: 2026-12-30 14:25 GMT+3.
Длительность (факт): 5 мин.

## Результат приёмки (T-073)
- `animation.rs` (новый модуль, `pub mod animation;` в `lib.rs`):
  `ANIMATION_VERSION=1`, `MAX_TRACKS=1024`, `MAX_KEYS_PER_TRACK=65536`,
  `MAX_CLIP_NAME_LEN=128`; `Interpolation::{Linear(default), Step, Slerp,
  Nlerp}`; `MotorKey`, `ScalarKey`, `Track::{Motor{joint,keys}, Scalar{
  target,keys}}` (+TrackKind/target/key_count); `EventMarker{time,id}`;
  `LoopMode::{Clamp(default), Loop, PingPong}`.
- `AnimationClip::new` — строгая валидация: имя непустое ≤128 без control,
  duration finite >0, tracks 1..=MAX_TRACKS, keys 1..=MAX_KEYS_PER_TRACK
  (пустые -> EmptyKeys), time finite ∈[0,duration] строго возрастают,
  значения finite, допустимая интерполяция (Motor: Step/Nlerp/Slerp;
  Scalar: Step/Linear; иное -> UnsupportedInterpolation), уникальные
  каналы (DuplicateTrack), events finite ∈[0,duration] неубывающие;
  `name/version/duration/tracks/events/sample_time/validate_skeleton/
  sample_pose_stateless/sample_scalars_into`.
- `AnimationError` (Debug/Clone/PartialEq/Display+Error+source; все
  требуемые варианты + EmptyKeys + From<SkeletonError>/From<GaError>).
- Loop-нормализация: Clamp [0,duration], Loop rem_euclid (граница duration
  ->0), PingPong период 2*duration отражение; отрицательные/большие t
  корректны; non-finite -> NonFiniteInput.
- Выборка: до первого — первый, после последнего — последний, точное
  совпадение — значение ключа; сегмент по интерполяции левого ключа;
  Step держит левое значение; scalar Linear — f64 + checked f32; Motor
  Nlerp/Slerp через `Motor::nlerp`/`Motor::slerp`; только целевые слоты,
  без update_world, без частичных мутаций (стековые staging-массивы),
  zero-alloc.
- `AnimationPlayer`: new (prealloc cursors), rebind, reset/restart,
  time/duration/speed/paused/loop_mode/finished, set_time, advance
  (fixed-step, pause, speed 0.5/2.0/negative/zero, overflow ->
  NonFiniteInput, Clamp finished по границе в направлении движения,
  Loop/PingPong не finished), play/pause/set_paused/set_speed/
  set_loop_mode, sample_pose, sample_scalars; cursor cache (локальный
  сдвиг вперёд/на шаг назад, binary-search fallback на seek/больших
  скачках), результат бит-в-бит совпадает со stateless; внутри advance/
  set_time/sample_* нет аллокаций/Quaternion/Matrix4/Instant.
- 16 новых тестов `animation::` (всего с `ga_animation` фильтр `animation::`
  — 39 passed): валидация/лимиты/дубликаты/события/validate_skeleton,
  транзакционность, Motor Step/Nlerp/Slerp/Linear-error, scalar Linear/
  Step, точные ключи/середина/до/после, все loop-режимы с отрицательными/
  большими t, stateless vs player (вперёд/seek назад/wrap/pingpong/
  несколько треков/суставов, бит-в-бит), только целевые суставы, golden
  reset_to_rest+sample+update_world, 1000 fixed-step тиков (0.5/2.0/-1.0/
  PingPong), pause/resume/restart/set_time/finished/NonFiniteInput,
  rebind, Display/Error/source; `cargo test --lib` — 733 passed;
  `cargo clippy --lib --tests -- -D warnings` — 0.
- Риски/замечания: `Interpolation::Linear` для Motor отклоняется на
  валидации (не алиас nlerp; при необходимости легко добавить); `finished`
  у Clamp с отрицательным speed ставится и при достижении 0 (симметрично
  duration, задокументировано), seek в конец сбрасывает finished до
  следующего advance; sample_pose/sample_scalars требуют cursors длины
  tracks клипа (смена клипа с другим числом треков -> rebind, иначе
  LengthMismatch).
Основание: `docs/ANIMATION_RESEARCH.md` §4.1–4.2, §4.9, §7.2; ADR-014;
T-070 (`Motor::nlerp`), T-071 (`SkeletonAsset`/`Pose`), существующий
`ga_animation.rs` (`MotorTrack`/`MotorKeyframe`/`Easing` — не ломать).
Зависит от T-070/T-071 (в main).

## Цель
Новый модуль `3tone/rust/src/animation.rs` (+ `pub mod animation;` в `lib.rs`):
production-grade клипы анимации с типизированными треками (моторы суставов
и скалярные каналы), детерминированной выборкой без аллокаций в кадре,
валидацией данных и `AnimationPlayer` (время в секундах f64, fixed-step
advance, скорость, пауза, loop-режимы, cursor cache). Никаких `Quaternion`/
`Matrix4` в новой логике; `Easing` можно переиспользовать из
`ga_animation.rs` (только чтение). Это фундамент T-075 (state machine/
crossfade/events/root motion), T-062e (FBX curves) и DEMO-003.

## Объём (только `3tone/rust/src/animation.rs` + строка `pub mod animation;`
в `3tone/rust/src/lib.rs`; другие файлы не трогать)
1. **Константы/типы:**
   - `MAX_TRACKS`, `MAX_KEYS_PER_TRACK` (публичные лимиты, напр. 1024/65536 —
     выбрать/задокументировать), `ANIMATION_VERSION: u32 = 1`.
   - `Interpolation { Step, Linear, Slerp, Nlerp }` (Copy/Debug/PartialEq;
     `Default` = Linear? — задокументировать): для Motor-треков допустимы
     Step/Slerp/Nlerp (и Linear = nlerp? — явно определить: `Nlerp` —
     `Motor::nlerp`, `Slerp` — существующий `Motor::slerp`, `Linear` для
     Motor — алиас nlerp или ошибка `UnsupportedInterpolation`; лучше
     явно: Motor поддерживает Step/Nlerp/Slerp, Linear для Motor = ошибка
     валидации или документированно nlerp; выбрать одно); для скалярных
     треков — Step/Linear (Slerp/Nlerp -> ошибка валидации).
   - `MotorKey { time: f64, value: Motor, interpolation: Interpolation }`
     (Clone/Debug/PartialEq); `ScalarKey { time: f64, value: f32,
     interpolation: Interpolation }`.
   - `Track::Motor { joint: u16, keys: Vec<MotorKey> }` и
     `Track::Scalar { target: u16, keys: Vec<ScalarKey> }` (или отдельные
     `MotorTrackData`/`ScalarTrackData`; pub enum с вариантами —
     документировать). `Track::kind()`/target/joint/key count helpers.
   - `EventMarker { time: f64, id: u32 }` (Clone/Debug/PartialEq) — только
     хранение/валидация сортировки (time ∈ [0,duration], finite, порядок);
     диспетчеризация событий — T-075.
   - `AnimationClip` (Clone/Debug/PartialEq): `name: String` (непустое,
     ≤128, без control-символов?), `version: u32` (=1),
     `duration: f64` (>0, finite; допускается 0? лучше >0 или >=0 с
     документированием; отрицательная/NaN/Inf -> ошибка), `tracks:
     Vec<Track>`, `events: Vec<EventMarker>`.
     Конструктор `AnimationClip::new(name, duration, tracks, events) ->
     Result<Self, AnimationError>` (строгая валидация до возврата; можно
     `with_tracks`/builder):
     * `tracks.len() <= MAX_TRACKS`, у каждого трека `1..=MAX_KEYS_PER_TRACK`
       ключей, имя/версия валидны;
     * ключи: `time` finite, `>= 0`, `<= duration`, строго возрастают
       (дубликаты/непорядок -> `InvalidKeyTime { track, key }`), значения
       конечны (Motor уже unit; scalar finite);
     * `joint < MAX_JOINTS`? (валидировать против skeleton при сэмплинге;
       в `new` — против `u16` и, если передать `joint_count`? проще:
       `sample_pose` валидирует `joint < skeleton.len()`, а `new` —
       базовые инварианты; можно `validate(&self, skeleton)` helper);
     * дубликаты каналов (два Motor-трека на один joint или два Scalar на
       один target) -> `DuplicateTrack { ... }` (однозначность;
       детерминизм);
     * события: finite, `0..=duration`, неубывающий порядок (или
       сортируем/валидируем; дубликаты времени допустимы);
     * методы `duration()`, `tracks()`, `events()`, `name()`, `version()`,
       `validate_skeleton(&self, skeleton: &SkeletonAsset) ->
       Result<(), AnimationError>` (joint/target индексы в диапазоне).
   - `AnimationError` (Debug/Clone/PartialEq/Display+Error+source):
     `EmptyName`/`NameTooLong`/`InvalidName`, `InvalidDuration`,
     `InvalidTime`, `EmptyTracks`, `TooManyTracks`, `TooManyKeys`,
     `InvalidKeyTime { track, key }`, `NonFiniteValue { track, key }`,
     `UnsupportedInterpolation { track }`, `DuplicateTrack { ... }`,
     `InvalidJoint { track, joint }`, `InvalidEvent { index }`,
     `LengthMismatch { ... }`, `Skeleton(SkeletonError)`, `Ga(GaError)`
     (+From/source), `NonFiniteInput` для player; без паник.
2. **Сэмплирование (без аллокаций, детерминизм):**
   - `AnimationClip::sample_time` helper: нормализация времени по
     `LoopMode { Clamp, Loop, PingPong }`:
     * `Clamp` — время фиксируется в `[0, duration]` (или `Once`: играет
       один раз, в конце удерживает последний кадр; отдельный `finished`
       у player);
     * `Loop` — `t.rem_euclid(duration)` (для отрицательных/больших t
       тоже корректно; `duration>0`), на границе — детерминированно;
     * `PingPong` — период `2*duration`, отражение `t` в `[0,duration]`
       (для отрицательных/больших t);
     * non-finite t -> `NonFiniteInput`.
   - Выборка трека:
     * до первого ключа -> первый; после последнего -> последний
       (clamp к ключам); точное совпадение времени -> значение ключа
       (без интерполяции);
     * интерполяция по `interpolation` левого ключа сегмента (или
       правого? — явно задокументировать: интерполяция хранится в ключе,
       который задаёт сегмент до следующего; Step — держит значение
       левого ключа; Linear scalar — lerp f32/f64 с checked finite;
       Nlerp — `Motor::nlerp` (clamp t 0..1 уже есть); Slerp — существующий
       `Motor::slerp`; проверить, что результат finite/ошибки пробрасываются);
     * easing: опционально clip-wide `Easing` (из `ga_animation.rs`) или
       per-key; на первом инкременте достаточно per-key interpolation +
       опционально `Easing::Linear`; если добавляешь `easing: Easing` в
       `AnimationClip` — валидировать и применять к `u` до интерполяции;
       не усложняй.
   - `AnimationClip::sample_pose_stateless(&self, time: f64,
     loop_mode: LoopMode, pose: &mut Pose, skeleton: &SkeletonAsset) ->
     Result<(), AnimationError>`: без курсоров (binary search на трек,
     zero allocations); проверка длин/индексов; записывает только
     `pose.local_mut()[joint]` для Motor-треков (остальные суставы не
     трогает — caller делает `reset_to_rest` перед вызовом, если нужно;
     задокументировать контракт); **не вызывает** `pose.update_world`
     (это отдельно) или вызывает? — лучше не вызывать (чистая выборка);
     scalar-треки: `sample_scalars_into(&self, time, loop_mode, out:
     &mut [f32], skeleton: &SkeletonAsset)` (zero allocations; проверка
     length/целей; не перезаписывает нетрекаемые слоты или пишет только
     трекаемые — задокументировать).
   - `ClipSampler`/`AnimationPlayer`: cursor cache для O(1)/амортизированной
     выборки без бинарного поиска каждый кадр:
     * `AnimationPlayer::new(clip: &AnimationClip) -> Self` (или
       `for_clip`): prealloc cursors `Vec<usize>` длины tracks (аллокация
       здесь), время 0, speed 1.0, paused false, loop_mode Clamp, finished
       false; `rebind(&mut self, clip)`/`reset` (переиспользование буфера
       без реаллокации, если длина совпадает/через resize — вне кадра);
     * `time()`, `set_time(t) -> Result`, `advance(dt: f64) ->
       Result<(), AnimationError>` (dt finite; fixed-step вызывающий код;
       paused — время не меняется; speed finite (может быть 0..); при
       Clamp по достижении duration -> `finished=true`, время clamp;
       Loop — wrap, `finished` false; PingPong — отражение; отрицательный
       speed/обратное воспроизведение — поддержать или явно
       задокументировать/валидировать; `finished()` сбрасывается при
       seek/restart/loop? — определить);
     * `play()`, `pause()`, `set_paused(bool)`, `set_speed(f64)`,
       `set_loop_mode(LoopMode)`, `restart()`, `finished()`;
     * `sample_pose(&mut self, clip: &AnimationClip, pose: &mut Pose,
       skeleton: &SkeletonAsset) -> Result<(), AnimationError>` и
       `sample_scalars(&mut self, clip, out: &mut [f32], skeleton)` —
       используют cursor cache (монотонный проход по времени; при
       переходе назад/seek/loop — корректируют курсор, без бинарного
       поиска при обычном воспроизведении вперёд; результат обязан совпадать
       с `sample_pose_stateless` в допуске/бит-в-бит при одинаковых
       входах — задокументировать; ошибки не оставляют частичных
       мутаций pose? — предвалидация/стейджинг или явный контракт; лучше
       предвалидация и staged-копирование затронутых слотов, но без
       аллокаций; можно проверять всё до записи);
     * `sample_pose` не мутирует `clip`/`skeleton`; повторные вызовы на
       том же времени дают тот же результат (детерминизм); `advance` без
       wall-clock; `AnimationPlayer` можно переиспользовать 1000+ кадров
       без аллокаций в sample/advance;
   - Никаких `Vec::push`/`String`/`HashMap`/`format!`/`Box` внутри
     `sample_*`/`advance`/`set_time` (аллокации только в `new`/`new`
     клипа/валидации).
3. **Оформление/проверки:** doc-комментарии на английском (формат времени
   f64 сек, ключи/интерполяция, loop-политика, контракт «кого трогает
   sample», cursor cache, zero-alloc, ошибки/лимиты, детерминизм,
   не-MVP: лимиты расширяемы). MSRV 1.70, zero-deps, без `unsafe`/
   `#[allow]`/`unwrap()`/`expect()`/`panic!`/`TODO` в библиотечной части
   (в тестах `unwrap` допустим). Тесты `#[cfg(test)]`:
   - валидация клипа: пустое/длинное/control имя, duration <=0/NaN/Inf,
     пустые треки, >MAX_TRACKS, >MAX_KEYS_PER_TRACK, time<0/time>duration/
     NaN/непорядок/дубликат, nonfinite scalar, Slerp/Nlerp на scalar ->
     ошибка, дубликаты каналов, события вне диапазона/непорядок/NaN,
     `validate_skeleton` (joint/target вне skeleton), Display/Error/source;
   - выборка Motor-трека: Step/Nlerp/Slerp/Linear (согласно контракту),
     точные ключи/середина/до первого/после последнего; скалярный трек
     Linear/Step; границы/большие времена/отрицательное время; loop
     Clamp/Loop/PingPong (включая несколько периодов/отрицательные t);
     детерминизм (повторные вызовы бит-в-бит);
   - `sample_pose_stateless` vs `AnimationPlayer::sample_pose` на серии
     времён (вперёд, назад после seek, loop wrap, pingpong) — одинаковые
     результаты (в допуске/бит-в-бит) для несколько треков/суставов;
     `sample_pose` меняет только целевые суставы; `reset_to_rest` +
     `sample_pose` + `update_world` golden; несколько клипов/скелетов;
   - player: advance fixed-step 1000 тиков, speed 0.5/2.0/обратный,
     pause/resume, set_time/restart/seek, finished у Clamp, Loop/PingPong
     не finished; ошибки NonFiniteInput; переиспользование без паник;
     отсутствие аллокаций в цикле sample/advance (по коду/повторному
     использованию буферов + детерминизм; если есть способ проверить
     аллокации — хорошо);
   - `cargo test --lib animation::`, `cargo test --lib` (717+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0 ошибок), rustfmt.
     Полные гейты не запускай; commit не делай; отчёт по Agents.md.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!` в библиотечной части,
  `#[allow]`/`unsafe`/новые зависимости, правки вне `animation.rs`/`lib.rs`.
- Нет валидации ключей/треков/имён/дубликатов/событий; time как f32 с
  потерей точности длинных таймлайнов; `HashMap`/`String`/`Vec::push`/
  `format!`/`sort_by` в sample/advance; линейная интерполяция роторов через
  коэффициенты вместо `Motor::nlerp`/`slerp`; отсутствие cursor cache
  (бинарный поиск каждый кадр) или несовпадение с stateless; `Quaternion`/
  `Matrix4` math path; `Instant::now()`/wall-clock; паника/частичная
  мутация при ошибке; тесты только на happy path/без loop/seek/назад.

## Не-цели
- State machine/crossfade/слои/маски/events dispatch/root motion/retargeting
  (T-075/T-080), FBX-парсинг кривых (T-062e), JSON-сериализация клипов
  (отдельная задача), GPU skinning (T-074/T-076), изменение
  `ga_animation.rs`/`skeleton.rs`/`skinning.rs`.
