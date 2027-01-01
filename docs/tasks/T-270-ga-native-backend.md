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
   RU/EN алиасы (
esolve_term) — чтобы обе языковые группы работали с
   бекендом. Не ломать существующие сигнатуры; новые методы аддитивны.
3. **Проверки**: cargo test --lib ga_backend::, cargo test --lib ogon::,
   cargo test --lib ga_backend_aliases::, cargo test --lib ga_clifford::,
   cargo clippy --all-targets -- -D warnings (в новых/изменённых файлах
   0 ошибок; внешние игнорируй), cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets, rustfmt, cargo doc --no-deps при возможности. Без
   production unwrap/expect/panic/TODO/new allow/unsafe.
