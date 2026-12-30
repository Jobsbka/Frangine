# T-058 — Именованные параметры/текстуры материала + типизированная рефлексия шейдера (JSON)

Статус: done (T-058a принят 30.12.2026 после ревью; GL-биндинг — отдельная
T-058b; полные гейты — в конце смены). Получено: 2026-12-30 13:09 GMT+3.
Возвращено: 2026-12-30 13:12 GMT+3. Длительность (факт): 3 мин.

## Результат приёмки (T-058a)
- `shader.rs`: `ShaderUniformKind` (Float/Vec2/Vec3/Vec4/Int/Bool/Mat2/Mat3/
  Mat4/Sampler2D/SamplerCube/Other, `from_glsl`/`glsl_name`/Display),
  `ShaderUniform { name, kind }`, `ShaderReflection.uniform_types` (сортировано/
  дедуп, согласовано с `uniforms`) + `uniform_kind(name)`;
  `ShaderError::ConflictingUniformType { name, first, second }`; парсер
  top-level `uniform [precision] <type> <name>[, ...]` (precision пропускается,
  массивы/инициализаторы -> базовый тип/имя без `[]`; одинаковый тип в двух
  stage дедуплицируется, разный — ошибка). 17 тестов `shader::`.
- `material.rs`: `MaterialValue` (Float/Vec2/Vec3/Vec4/Int/Bool/Mat3/Mat4,
  finite-валидация, kind()), `MaterialDesc` (name `[A-Za-z0-9_.-]+`,
  parameters BTreeMap<GLSL id, MaterialValue>, textures BTreeMap<sampler id,
  slot `[A-Za-z0-9_.-]+`>; лимиты 128/64/16; атомарные set/remove/validate);
  `validate_against(&ShaderReflection)`: unknown uniform, Other-тип ->
  UnsupportedUniformType, несовпадение типа -> TypeMismatch {expected,
  actual}, sampler в parameters и не-sampler в textures ловятся типами;
  `MaterialError: Display + Error + source + From<JsonError>`; JSON schema 1
  `{schema:1,name,parameters:{name:{type,value}},textures:{sampler:slot}}`
  (строгие ключи/типы/длины/конверсия f64->f32/i32/NaN/идентификаторы/
  слоты/лимиты/дубликаты, детерминированная pretty-сериализация,
  round-trip всех типов). 12 тестов `material::`.
- Соглашения/риски: матрицы `Mat2`/sampler в `MaterialValue` отсутствуют
  намеренно (mat2 -> TypeMismatch expected Mat2, sampler в parameters ->
  TypeMismatch expected Sampler2D, Other -> UnsupportedUniformType); слоты
  текстур без `/` (пути — отдельное расширение при необходимости);
  `from_json` требует все 4 поля schema-1; проверки: `cargo test --lib` —
  598 passed, `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
- Дальше: T-058b — GL-биндинг `MaterialDesc` (custom shader/upload/apply
  uniforms+textures, native-проверка) и замена/расширение стандартного
  материала при необходимости.
Основание: `docs/LEGACY_ANALYSIS.md` (свежие находки 30.12: `render/material.cpp`
— именованные текстуры/униформы `int/f32/bool/vec3/vec4/mat4`; идея T-058),
`shader.rs` (рефлексия имён униформов/атрибутов, `ShaderProgram`,
`standard_material_shader(_lit)`), `json.rs` (строгий JSON), ADR-009/007.
Зависит от T-017/T-024/T-032 (done).

## Цель
Добавить типизированный слой **описания материала** (не `std::any`-подход
легаси): `MaterialDesc` с именованными типизированными параметрами
(`Float/Vec2/Vec3/Vec4/Int/Bool/Mat3/Mat4`) и логическими слотами текстур,
проверкой по **типизированной рефлексии** шейдера (`shader.rs` — расширить
`ShaderReflection` типами униформов) и строгой JSON-схемой 1. Это фундамент
для будущего generic-материала/GL-биндинга (T-058b) и shader DSL (T-037);
GL-биндинг в этой задаче не делается (не-цель), но валидация использует
реальные программы `standard_material_shader(false/true)` и
`standard_material_shader_lit(false/true)`.

## Объём
Файлы: `3tone/rust/src/shader.rs` (расширение рефлексии), новый
`3tone/rust/src/material.rs` + одна строка `pub mod material;` в `lib.rs`;
другие файлы не трогать.
1. **`shader.rs` — типизированная рефлексия** (совместимо с существующим API;
   при необходимости обновить тесты-литералы `ShaderReflection`):
   - `ShaderUniformKind` (Copy/Eq/Hash/Debug): `Float`, `Vec2`, `Vec3`,
     `Vec4`, `Int`, `Bool`, `Mat2`, `Mat3`, `Mat4`, `Sampler2D`,
     `SamplerCube`, `Other` (или похожий enum; маппинг GLSL-типов
     `float/vec2/vec3/vec4/int/bool/mat2/mat3/mat4/sampler2D/samplerCube`,
     прочие -> `Other`; precision-квалификаторы `highp/mediump/lowp` при
     парсинге объявлений пропускать; массивы/reference? — если просто,
     имя без `[]`, тип как базовый; задокументируй).
   - `ShaderUniform { name: String, kind: ShaderUniformKind }` (Eq/Ord для
     детерминированного порядка); `ShaderReflection::uniform_types:
     Vec<ShaderUniform>` (отсортировано по имени, дедуплицировано; если один
     uniform объявлен в обоих stage с разными типами -> `ShaderError`?
     или детерминированное правило (например, первый/ошибка); лучше ошибка
     `ShaderError::...`/несовместимый тип, но не ломать существующие
     программы: проверь, что u_* в vertex/fragment не дублируются с разными
     типами) + метод `uniform_kind(&self, name: &str) ->
     Option<ShaderUniformKind>`; существующее `uniforms: Vec<String>`
     сохранить (согласовано с uniform_types; добавь тест).
   - Парсер `collect_declarations` расширить аккуратно (не ломать
     существующие 11+ тестов shader/шрифтов): uniform-объявления
     `uniform <qualifiers?> <type> <name>[, <name2>];` в top-level
     vertex/fragment; атрибуты/варьинги как раньше; тесты на типы для
     `standard_material_shader(true/false)` и `standard_material_shader_lit
     (true/false)` (например, `u_albedo` -> Vec4, `u_texture` ->
     Sampler2D, `u_use_texture` -> Int, `u_projection/u_view/u_model` ->
     Mat4; lit uniforms — какие типы, проверить по коду).
2. **`material.rs`**:
   - `MaterialValue` (enum, Clone/Copy/Debug/PartialEq):
     `Float(f32)`, `Vec2([f32;2])`, `Vec3([f32;3])`, `Vec4([f32;4])`,
     `Int(i32)`, `Bool(bool)`, `Mat3([f32;9])`, `Mat4([f32;16])` — конструкторы/
     валидация finite (NaN/Inf -> `MaterialError::NonFinite`), `kind() ->
     ShaderUniformKind`.
   - `MaterialDesc` (или `MaterialParams`): `name: String` (непустое,
     разумная длина <=128, допустимые символы — буквы/цифры/`_`/`.`/`-`?),
     `parameters: BTreeMap<String, MaterialValue>`, `textures:
     BTreeMap<String, String>` (логический слот/имя текстуры -> имя
     sampler-униформа? или наоборот: `sampler_name -> texture_slot`;
     выбери очевидную семантику и задокументируй: ключ — имя sampler-
     униформа в шейдере (например `"u_texture"`), значение — логическое имя
     текстуры/ассета (например `"checker"`)), лимиты: `MAX_PARAMETERS = 64`,
     `MAX_TEXTURES = 16`, длина имён <=128, допустимые GLSL-идентификаторы
     (строгая проверка `[A-Za-z_][A-Za-z0-9_]*`, без ключевых слов? — не
     обязательно) для имён параметров/sampler; операции `new(name)`,
     `set_value(name, value) -> Result<(), MaterialError>`,
     `remove_value(name)`, `value(name)`, `parameters()`,
     `set_texture(sampler, texture_slot) -> Result<(), MaterialError>`,
     `remove_texture(sampler)`, `texture(sampler)`, `textures()`,
     `validate_against(&self, reflection: &ShaderReflection) ->
     Result<(), MaterialError>`:
     * все `parameters` должны существовать в `reflection.uniforms` и их
       `kind()` совпадать с `reflection.uniform_kind(name)` (кроме
       `Other`? — если тип `Other`, разрешить? лучше ошибка
       `UnsupportedUniformType`; задокументируй); неизвестный параметр ->
       `UnknownUniform(name)`, несовпадение -> `TypeMismatch { name,
       expected, actual }`;
     * все `textures`: имя должно быть в reflection и иметь `Sampler2D`
       (иначе `UnknownUniform`/`TypeMismatch`/`NotSampler`); попытка задать
       текстуру для не-sampler или параметр для sampler-униформа ->
       ошибка (`TypeMismatch`/`TextureSlotInvalid`);
     * `MaterialDesc::validate()` базовые инварианты (лимиты/имена/finite) —
       вызывать при всех мутациях/из JSON; ошибки без частичных мутаций
       (проверка до вставки);
     * `bound_sorted()`/итераторы в детерминированном порядке (BTreeMap уже
       сортирует).
   - `MaterialError` (`Clone? Debug Eq?` — f32 в TypeMismatch? используй
     строки/kind — `Display + Error + From<JsonError>`): `NonFinite`,
     `InvalidName`/`InvalidIdentifier`, `NameTooLong`, `TooManyParameters`,
     `TooManyTextures`, `UnknownUniform(String)`,
     `TypeMismatch { name: String, expected: ShaderUniformKind, actual:
     MaterialValueKind/ShaderUniformKind }`, `TextureSlotInvalid(String)`,
     `Duplicate...`, `InvalidJson`/`UnsupportedSchema`, `NumericOverflow` —
     без паник.
   - **JSON** schema 1 (через `crate::json`, строго):
     `{"schema":1,"name":"...","parameters":{"u_albedo":{"type":"vec4",
     "value":[r,g,b,a]}, "u_use_texture":{"type":"int","value":1}, ...},
     "textures":{"u_texture":"checker"}}` (или массив записей с именами —
     выбери и задокументируй; важно строгая проверка типов/длин/
     неизвестных полей/версии/идентификаторов/дубликатов/лимитов/finite);
     `to_json`/`from_json`/`to_json_str`/`from_json_str`; round-trip всех
     типов значений (Float/Vec2/Vec3/Vec4/Int/Bool/Mat3/Mat4), параметров,
     текстур; ошибки не оставляют частичного состояния.
3. **Тесты** (`shader.rs`, `material.rs`; строгие):
   - shader: типы униформов для standard/lit shake-программ (u_albedo Vec4,
     u_texture Sampler2D, u_use_texture Int, u_projection/view/model Mat4,
     lit-униформы согласно коду), `uniform_kind` неизвестного -> None,
     `uniforms` согласован с `uniform_types`, precision-квалификатор/
     несколько деклараций/дубликаты, несовместимый тип одного uniform в
     двух stage (если реализовано — ошибка/политика), старые тесты shader
     зелёные;
   - material: name/identifier validation, set/remove/лимиты параметров и
     текстур/типы значений/finite, validate_against на
     `standard_material_shader_lit(true)` (валидный набор u_albedo Vec4,
     u_use_texture Int, u_texture -> "checker"; ошибки: неизвестный
     параметр, неверный тип (Float вместо Vec4, Mat3 вместо Mat4),
     sampler в parameters, non-sampler в textures, лимиты); JSON round-trip
     для всех типов + отказы (schema=2, неизвестный ключ/тип, неверная
     длина массива, NaN, дубликат/битый идентификатор, лимиты, не-объект);
     `MaterialError: Display + Error + source(JsonError)`; детерминизм;
     отсутствие panic/unwrap/unsafe/allow в библиотечном коде; `cargo test
     --lib` зелёные; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
4. **Оформление**: doc-комментарии на английском; контракт JSON/семантики
   `textures`/типов/ошибок — в module docs. Файлы только `shader.rs`,
   `material.rs`, `lib.rs`; не трогай docs/CHANGELOG/README/другие модули;
   MSRV 1.70. Локально: rustfmt изменённых файлов, `cargo test --lib
   shader::`, `cargo test --lib material::`, `cargo test --lib`, `cargo
   check`, `cargo clippy --lib --tests -- -D warnings`. Полные гейты не
   запускай. Отчёт по Agents.md с временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне разрешённого
  объёма.
- `MaterialValue` без типов/валидации finite, `validate_against` не
  использует типизированную рефлексию (только имена) или не ловит type
  mismatch/sampler, JSON без строгой проверки/round-trip, паника на
  NaN/плохом идентификаторе/неизвестном uniform/битом JSON, `std::any`-
  подход/строковые ключи без валидации.
- Тесты только на happy path; нет проверок типов/отказов/round-trip/
  детерминизма/лимитов.

## Не-цели
- GL-биндинг `MaterialDesc` в `platform_gl.rs`/`Renderer` (T-058b: выбор
  custom shader, загрузка/установка uniforms/текстур, native-проверка);
  замена существующего `render::Material` (albedo+texture) — остаётся для
  стандартного пути; shader DSL (T-037); материалы-узлы графа (T-031).
