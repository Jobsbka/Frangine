# T-270..T-272 — проприетарный GA native мультибекенд (OGON/GA IR) + RU/EN алиасы

Основание: план владельца (`pasted-text-1.txt`, 01.01.2027) — поднять
собственный GA-native бекенд `ga_backend` параллельно внешнему рендеру
(OpenGL не трогаем). Инварианты `Agents.md`: zero-deps, MSRV 1.70,
edition 2021, safe Rust; `unsafe` только в `platform_*.rs` (в этих задачах
`unsafe` не нужен); без production `unwrap/expect/panic/todo/TODO/FIXME` и
необоснованных `#[allow]`; typed ошибки с `Display`/`Error`; детерминизм;
тесты успеха/отказов/границ; benchmark-смоук без `Instant`.

Владелец добавит `pub mod ga_backend;` / `pub mod ga_backend_aliases;` /
`pub mod ga_clifford;` в `lib.rs` после интеграции — агенты `lib.rs` НЕ
трогают. Пока модули не подключены в `lib.rs`, тесты запускать через
временный standalone-harness (`rustc --edition 2021 --test ...` или
временный crate с `#[path]`), временные файлы только в `%TEMP%`, удалять.

## T-270 — GA-BACKEND-001: IR + lowering + backend/cpu/nvptx + runtime (free `cheapseek/beam-contributor`)

Файлы: только новый каталог `3tone/rust/src/ga_backend/`:
`mod.rs`, `ir.rs`, `lower.rs`, `backend/mod.rs`, `backend/nvptx.rs`,
`backend/cpu_simd.rs`, `runtime.rs` (без других файлов; `lib.rs` не трогать).

1. **IR (`ir.rs`)** — SSA для Clifford-алгебр `Cl(p,q,r)`:
   - `Signature {p,q,r}` (PGA3D = 3,0,1), `dimension()`, лимиты: размерность
     `<= 6` (число блейдов `2^dim <= 64`), typed ошибки на превышение/NaN;
   - `BladeMask(u64)`: бит i = активный блейд i (для dim=4 — 16 блейдов;
     `full(dim)` должен возвращать маску всех `2^dim` блейдов, а не `dim`
     битов; проверить переполнение сдвига!);
   - `GaType {sig, mask}`, `Value(u32)`, `Inst`:
     `GeomMul`, `Sandwich`, `Exp`, `FAdd`, `FMul`, `Load`, `Store`
     (и необходимые скалярные операции/константы для lowering);
   - `Function` (name/params/insts/ret), `Module` (functions);
   - валидация IR: уникальность/SSA-определения, типы/маски/сигнатуры,
     лимиты инструкций/функций/значений; typed `IrError` с `Display`/`Error`
     (русские сообщения в стиле крейта).
2. **Lowering (`lower.rs`)** — `lower_ga_ops` / валидация:
   - реальное разложение `GeomMul` по базисным блейдам `e_i` с точными
     знаками и метрикой `(+p, -q, 0r)` (Clifford product; таблица/алгоритм
     для dim<=6, без заглушек);
   - `Sandwich` = `m * a * reverse(m)` (reverse со знаками по grade);
     `Exp` — детерминированное разложение/точное вычисление для
     бивектора/мотора в допустимых пределах (задокументировать контракт,
     typed ошибка при неподдерживаемом входе, не fake);
   - после lowering в функции не остаётся GA-инструкций; скалярные
     `FAdd/FMul/Load/Store` с временными SSA-значениями; лимит на число
     lowering-инструкций; транзакционность (исходная функция не портится
     при ошибке).
3. **Backends**:
   - `backend/mod.rs`: `trait Backend { fn name(&self)->&'static str;
     fn emit(&self, &Module)->Result<Vec<u8>, BackendError>; }`,
     `BackendError` (`UnsupportedSignature`, `LoweringFailed`,
     `UnsupportedInst`, `EmitFailed(String)`, лимиты) + `Display`/`Error`;
   - `backend/nvptx.rs` — детерминированный текстовый PTX 8.0 sm_80
     эмиттер для lowered scalar IR (`FAdd/FMul/Load/Store/константы/ret`);
     корректные объявления `.reg .f32`, имена, отсутствие паник/unwrap;
     ошибка на не-lowered/неподдерживаемые инструкции; golden-тесты;
   - `backend/cpu_simd.rs` — безопасный CPU fallback (без `unsafe`-
     интринсиков; авто-векторизуемые циклы): детерминированный компактный
     байткод (magic/version/endianness) или эквивалентный исполняемый
     формат + typed ошибки; runtime умеет его исполнить; тесты совпадения
     с CPU-эталоном.
4. **Runtime (`runtime.rs`)**: безопасный CPU-исполнитель lowered/bytecode
   IR с детерминированными результатами; GPU runtime trait/адаптеры — только
   safe-контракт и typed `RuntimeError::DriverUnavailable` (без фиктивного
   выполнения и без `unsafe`; реальные `cuModuleLoadData`/`/dev/kfd` — в
   `platform_*.rs` следующей задачей). Без `unsafe` в этой задаче.
5. **Тесты/оракулы**: Cl(p,q,r) сигны/знаки (e1*e1=+1/e2*e2=-1/дуальные=0),
   PGA3D `GeomMul`/`Sandwich`/`Exp` против `crate::ga::Motor` (или
   аналитических формул), round-trip/валидация, ошибки/лимиты, NVPTX golden,
   CPU bytecode/исполнитель == эталон, детерминированный benchmark-smoke
   без `Instant`.
6. Проверки: standalone temp-harness для `ga_backend` (или после wiring
   владельцем `cargo test --lib ga_backend::`), `rustfmt --edition 2021` по
   всем файлам, отсутствие production unwrap/expect/panic/TODO/unsafe/allow.
   Отчёт по Agents.md с фактическими командами/результатами.

## T-271 — GA-BACKEND-002: RU/EN alias-слой для GA backend (free `cheapseek/iceman-contributor-free`)

Файл: новый `3tone/rust/src/ga_backend_aliases.rs` (только он; `lib.rs` не
трогать). Проблема: backend/чатбот англицентричен; нужна прослойка алиасов
RU/EN, чтобы обе языковые группы могли удобно работать с backend/IR/CLI/
редактором.

- `BackendLocale { Ru, En }` (RU по умолчанию), `AliasTerm`/`TermId` для
  канонических сущностей: сигнатуры (`Signature`/`Сигнатура`), типы
  (`GaType`/`ТипGA`), маски (`BladeMask`/`МаскаБлейдов`), инструкции
  (`GeomMul`/`ГеомУмн`/`ГеомПроизв`, `Sandwich`/`Сэндвич`, `Exp`/`Экспонента`,
  `FAdd`/`Слож`, `FMul`/`Умн`, `Load`/`Загрузка`, `Store`/`Запись`, и т.д.),
  backend'ы (`nvptx`/`PTX`, `cpu-simd`/`ЦПУ`, `amdgpu`/`ГПУ-AMD`),
  ошибки (`UnsupportedSignature`/`НеподдерживаемаяСигнатура` и т.д.),
  поля/термины (`dst`, `src`, `mask`, `signature`, `module`, `function`,
  `instruction`, `lowering`, `runtime`, ...).
- Таблица алиасов: canonical English ID, RU-метка/алиасы (кириллица),
  EN-метка/алиасы (латиница), краткое RU/EN описание; нормализация ввода:
  trim/case-insensitive/ё→е, поддержка дефисов/подчёркиваний/пробелов;
  `resolve_term(input) -> Option<TermId>` принимает английские и русские
  алиасы; `label(TermId, BackendLocale)`, `description(...)`,
  `translate_error_kind(...)`/`localize_error_key`; список всех терминов
  детерминирован; неизвестный alias — typed `AliasError` с русским/EN
  сообщением.
- Интеграционный контракт для `ga_backend`: канонические Rust-идентификаторы
  и проволочные имена остаются английскими (код/совместимость), а
  пользовательские подписи/ошибки/справка/текстовый ввод принимают оба
  языка; ошибки `BackendError`/`IrError`/`RuntimeError` имеют RU-текст по
  умолчанию и EN-перевод через alias-слой (функция `localize_error` по
  ключу/классу, без зависимости от `ga_backend`, чтобы модули собирались
  независимо). Задокументировать миграцию/подключение (владелец добавит
  `pub mod ga_backend_aliases;` и свяжет в `ga_backend`).
- Zero-deps/safe; без unwrap/expect/panic/TODO/new allow; MSRV 1.70;
  тесты RU/EN алиасов, нормализации, неизвестных, детерминизма,
  benchmark-smoke без времени. Проверки standalone rustc/rustfmt; отчёт.

## T-272 — GA-BACKEND-003: `ga_clifford.rs` — басис/таблицы/оракулы Clifford (free `opencode/nemotron-3.5-lightning-free`)

Файл: новый `3tone/rust/src/ga_clifford.rs` (только он; `lib.rs` не трогать).

- Самостоятельное zero-deps safe-Rust ядро Clifford-алгебры для backend:
  `CliffordSignature {p,q,r}` (валидация/лимит dim<=6), `BasisBlade`/битовые
  блейды, детерминированная таблица произведения базисных блейдов
  (`blade_product(i,j) -> Option<(sign, blade)>` / таблица), reverse/norm/
  grade/dual-операции, геометрическое произведение разреженных
  мультивекторов, sandwich, exp бивектора (для проверяемых случаев),
  лимиты/typed `CliffordError` с `Display`/`Error` (RU), отсутствие
  паник/unwrap/TODO.
- Оракулы/тесты: PGA3D Cl(3,0,1) (16 блейдов, e_i^2=+1, e4^2=0,
  антикоммутация, ассоциативность, reverse), сравнение с существующим
  `crate::ga` на моторах/точках/плоскостях (если доступно в standalone
  harness; иначе аналитические оракулы), границы dim/overflow/NaN,
  детерминированный benchmark-smoke без Instant. API должен быть удобен
  для использования/сверки `ga_backend/lower.rs` (T-270) — координация
  через владельца, без изменения чужих файлов.
- Проверки standalone rustc/rustfmt, отчёт по Agents.md.


## T-276 — GA-BACKEND-004: OGON-сериализация IR и RU/EN локализация ошибок backend (paid DeepSeek)

Файлы: только 3tone/rust/src/ga_backend/**, 3tone/rust/src/ga_backend_aliases.rs,
3tone/rust/src/ogon.rs (при необходимости — только аддитивные API; без
lib.rs/docs/прочих файлов, без коммитов).

1. **OGON bridge для GA backend**: новый модуль/файлы внутри ga_backend/
   (например ogon_bridge.rs + подключение в ga_backend/mod.rs):
   конвертация Module/Function/Inst/GaType/Signature/BladeMask/
   Value в OgonDocument/OgonGraph (узлы @Module/@Function/@Inst/
   @Signature/@GaType, гиперрёбра связей SSA def-use/ret/params, атрибуты
   типов/масок/чисел), и обратная конвертация OGON → IR с валидацией;
   детерминированный порядок (узлы/атрибуты/рёбра), round-trip
   Module→OGON→Module без потери семантики (включая lowered scalar IR и
   GA-инструкции), typed ошибки моста, тесты успеха/отказов/границ/
   round-trip/детерминизма. Использовать существующий crate::ogon API
   без дублирующего парсера; без JSON.
2. **RU/EN локализация и алиасы**: IrError, LowerError, BackendError,
   RuntimeError, BackendError-варианты и пользовательские подписи
   должны иметь русский текст по умолчанию (в стиле крейта) и английский
   через BackendLocale::En/метод localized(locale); связать
   ga_backend_aliases с backend: канонические English ID остаются, но
   ошибки/названия инструкций/бэкендов/терминов локализуются и принимают
   RU/EN алиасы (`resolve_term`) — чтобы обе языковые группы работали с
   бекендом. Не ломать существующие сигнатуры; новые методы аддитивны.
3. **Проверки**: cargo test --lib ga_backend::, cargo test --lib ogon::,
   cargo test --lib ga_backend_aliases::, cargo test --lib ga_clifford::,
   cargo clippy --all-targets -- -D warnings (в новых/изменённых файлах
   0 ошибок; внешние игнорируй), cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets, rustfmt, cargo doc --no-deps при возможности. Без
   production unwrap/expect/panic/TODO/new allow/unsafe.

## T-279 — GA-BACKEND-006: закрыть ограничения lowering/runtime и end-to-end выполнение (free `cheapseek/beam-contributor`)

Файлы (только они): `3tone/rust/src/ga_backend/**`,
`3tone/rust/src/ga_backend_aliases.rs`, `3tone/rust/src/ga_clifford.rs`
(без `lib.rs`/`main.rs`/docs/прочих файлов).

1. **Lowering GA↔scalar/ret**: устранить известное ограничение
   `lower_ga_ops`: если результат GA-инструкции используется скалярной
   инструкцией или `ret`, lowering не должен выдавать невалидный IR —
   реализовать корректную проекцию/конверсию (например, извлечение
   компоненты/нормы/скаляра или явная typed ошибка `LowerError` с
   документированным контрактом там, где проекция невозможна); проверить
   `ret` для всех поддерживаемых типов и смешанные GA/scalar функции.
2. **Runtime end-to-end**: прогнать `Module` (включая GA-инструкции и
   lowered scalar IR) через lowering → backend (CPU) → runtime с
   проверкой результатов на оракулах (`ga_clifford`/аналитика), typed
   ошибки без паник; исправить найденные баги (индексация, деление на 0,
   NaN/Inf-политика, переполнение сдвигов масок, лимиты).
3. **`Exp`/точность**: для `Exp` (и других тригонометрических/трансцендентных
   lowering-функций) добавить корректную range reduction/проверку домена или
   документированный typed отказ для больших аргументов; тесты точности на
   представимых значениях (без зависимости от времени), границы/NaN/Inf.
4. **Тесты**: успех/отказы/границы/детерминизм/round-trip OGON→IR→lower→
   runtime; существующие 46+ тестов `ga_backend` и тесты `ogon`/
   `ga_clifford`/`ga_backend_aliases` не ломать.
5. **Проверки**: `cargo test --lib ga_backend::`, `cargo test --lib ogon::`,
   `cargo test --lib ga_backend_aliases::`, `cargo test --lib ga_clifford::`,
   `cargo clippy --all-targets -- -D warnings`, `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt. Production без
   unwrap/expect/panic/TODO/new allow/unsafe; отчёт по Agents.md.

## T-281 — GA-BACKEND-006b: тесты приёмки T-279 (free `opencode/nemotron-3.5-lightning-free`)

Файлы (только они): `3tone/rust/src/ga_backend/**`,
`3tone/rust/src/ga_backend_aliases.rs`, `3tone/rust/src/ga_clifford.rs`
(без `lib.rs`/`main.rs`/docs/прочих файлов). Ревью T-279 показало, что
production-исправления внесены без новых тестов (счётчики 46/12 не выросли).

Добавить детерминированные тесты (имена/структура по стилю модуля):
- lowering: GA-значение, используемое в scalar-инструкции и в `ret`,
  проецируется на blade 0; смешанная GA/scalar функция валидна и
  выполняется; `ret` всех поддерживаемых типов; ошибка/отказ lowering не
  оставляет частичных мутаций;
- runtime: end-to-end `Module (GA + lowered scalar) -> lower -> CPU backend
  -> runtime` с оракулами `ga_clifford`/аналитикой; guards `ret` вне
  диапазона (`InvalidValue`), `FSqrt` отрицательного/NaN/Inf
  (`NonFinite(src)`), деление на 0/переполнение сдвигов/лимиты;
- `ga_clifford`: null-векторные произведения (`e1*e0`, `e0*e1` ненулевые,
  общий null-базис даёт ноль), ассоциативность/антикоммутация на
  null-содержащих блейдах; регрессия исходного ошибочного оракула;
- `Exp`: точность на представимых аргументах (до/на границе range),
  typed `NonFinite` на больших аргументах, детерминизм; benchmark-smoke без
  `Instant`.
Проверки: `cargo test --lib ga_backend::`, `cargo test --lib ga_clifford::`,
`cargo test --lib ga_backend_aliases::`, `cargo test --lib ogon::`,
`cargo clippy --all-targets -- -D warnings`, `cargo
+1.70.0-x86_64-pc-windows-gnu check --all-targets`, rustfmt. Production без
новых unwrap/expect/panic/TODO/allow/unsafe; отчёт по Agents.md.

## T-284 — GA-BACKEND-007: CLI для GA-backend OGON IR (paid DeepSeek)

Файл (только он): `3tone/rust/src/main.rs` (CLI-команды и тесты; без
`lib.rs`/`ga_backend/**`/docs/прочих файлов, без git; `ga_backend` уже
подключён и экспортирует `ogon_to_module`, `lower_ga_ops`,
`execute_module`, `CpuRuntime`, `GpuRuntime`, `RuntimeError`). Учитывай:
другие агенты сейчас правят `native_scene.rs`/`native_asset.rs`/ga-тесты —
полная сборка может временно падать на чужих файлах; работай аккуратно, при
необходимости проверяй в изолированной temp-копии (без мусора в репозитории).

1. **Команда `inspect-ga <module.ogon>`**: разобрать OGON-модуль через
   `ga_backend::ogon_to_module`, вывести детерминированную русскую сводку:
   сигнатуры/функции, параметры, `ret`, количество инструкций, GA/scalar
   инструкции, маски/типы; exit 0/2 как у остальных CLI-команд; ошибки
   разбора/валидации — понятные, без паник.
2. **Команда `run-ga <module.ogon> [--entry <name>] [--gpu] [inputs...]`**:
   `--entry` (по умолчанию первая функция/`main` по контракту `Module`),
   входные `f32` (поддержать десятичные/`nan`/`inf` с понятной ошибкой на
   нечисловом), `--gpu` вызывает `GpuRuntime` и печатает typed
   `DriverUnavailable` (exit 2, без фейкового исполнения); CPU-путь:
   `ogon_to_module -> lower_ga_ops -> execute_module` (или `CpuRuntime`),
   печать результатов/ошибок (`NonFinite`, `InvalidValue`, `UnknownFunction`,
   `LoweringFailed` и т.п.) с русской локализацией по умолчанию.
3. **CLI-тесты** в `main.rs`: успешный `inspect-ga`/`run-ga` на синтетическом
   OGON-модуле (создать во временном файле в `%TEMP%`/tempdir и удалить),
   `--gpu` → отказ `DriverUnavailable`, неверный вход/entry/OGON — exit 2,
   `--help` содержит новые команды; детерминизм; без новых зависимостей.
4. **Проверки**: `cargo test --bins`, `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (в main.rs 0 ошибок; внешние игнорируй и
   сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt
   `rust/src/main.rs`. Production без unwrap/expect/panic/TODO/new allow/
   unsafe; отчёт по Agents.md.

## T-281b — GA-BACKEND-006c: переделать тесты T-281 (free `opencode/iceman-free`)

T-281 (lightning) отклонён ревью: тесты-«для галочки» и с ошибками
(`assert!(func.ret.is_some() || true)`, тавтологии, неверные ожидания масок
`e2*e0 = +e20` с mask 9 вместо 10, нет runtime e2e/Exp/FSqrt/ret guards,
тестовые файлы не компилировались/не запускались, создан мусор в корне
репозитория — уже удалён). Файлы (только они): `3tone/rust/src/ga_backend/**`,
`3tone/rust/src/ga_clifford.rs` (тесты в тех же модулях; без lib/main/docs/
git; `native_scene.rs` временно может ломать общую сборку — если это так,
проверь изолированно или повтори после фикса, сообщи в отчёте).

Заменить слабые тесты T-281 настоящими детерминированными тестами:
- lowering: GA-значение в scalar-инструкции реально заменяется на blade 0
  SSA ID (проверить конкретный operand `Inst::FAdd{lhs/rhs}` после lowering,
  а не тавтологию); смешанная GA+scalar функция: конкретные значения/результат
  исполнения через runtime, без undefined SSA; `ret` для скалярного/GA
  значений — конкретное ожидаемое поведение projection; ошибка lowering
  (undefined value/неподдерживаемая инстр.) возвращает typed ошибку и не
  мутирует модуль (сравнение `Module` до/после);
- runtime: e2e `Module(GA + scalar) -> lower_ga_ops -> CPU backend/runtime`
  с конкретным числовым оракулом (GeomMul/Exp/Sandwich на простых значениях),
  `ret` вне диапазона -> `RuntimeError::InvalidValue(id)`, `FSqrt`(-1/NaN/Inf)
  -> `NonFinite(src)`, деление на 0/переполнение/лимиты;
- `ga_clifford`: корректные ожидания для null-базиса PGA3D (проверить по
  фактической конвенции `CliffordSignature`: `e0^2=0`, `e1*e0` и `e0*e1`
  ненулевые противоположные, `e2*e0` mask = `2|8`; общий null-бит даёт ноль,
  ассоциативность на 3 блейдах, антикоммутация, регресс старого неверного
  оракула);
- `Exp`: проверить точность на 0/малых/средних аргументах (сравнить с
  `f32::exp`/аналитикой в разумном допуске), поведение на большом аргументе
  (typed ошибка/NonFinite), детерминизм; benchmark-smoke без `Instant`.
Не менять существующие осмысленные тесты; не ослаблять проверки. Удалить
слабые/неверные тесты T-281 и заменить их. Проверки: `cargo test --lib
ga_backend::`, `cargo test --lib ga_clifford::`, `cargo test --lib
ga_backend_aliases::`, `cargo test --lib ogon::`, `cargo clippy --all-targets
-- -D warnings` (0 ошибок в ваших файлах; внешние игнорируй), `cargo
+1.70.0-x86_64-pc-windows-gnu check --all-targets`, rustfmt. Отчёт с
фактическими результатами и числом тестов; без мусорных файлов в корне!
