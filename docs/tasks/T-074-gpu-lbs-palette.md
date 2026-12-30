# T-074 — GPU LBS skinning: скиннинг-шейдер, матричная палитра, `upload_skinned_mesh`/палитра и `DrawSkinned`

Статус: done (принято 30.12.2026 после ревью и живой GL-проверки; полные
гейты — в конце смены). Получено: 2026-12-30 14:27 GMT+3. Возвращено:
2026-12-30 14:32 GMT+3. Длительность (факт): 5 мин.

## Результат приёмки (T-074)
- `shader.rs`: `SKINNED_MAX_JOINTS=64` (тест равенства `skeleton::MAX_JOINTS`),
  `standard_material_shader_skinned_lit(use_texture)` — GLSL 120 LBS:
  attributes `a_position/a_uv/a_normal/a_joints/a_weights`, uniforms
  `u_projection/u_view/u_model/u_albedo` (+`u_texture/u_use_texture`),
  light, `uniform mat4 u_bone[64]`; 4 влияния, нормали через `mat3(bone)` +
  clamp/fallback, skinning в model space, `u_model` один раз; textured/
  untextured имена; тесты отражения/уникальности/детерминизма.
- `render.rs`: `DrawCommand::DrawSkinned { mesh, material, model,
  index_count, palette }` (+ `CommandBufferError::InvalidIndexCount`,
  проверка non-finite model/index_count), `Renderer::{upload_skinned_mesh,
  upload_skinned_palette, update_skinned_palette}` с дефолтными ошибками,
  валидаторы `validate_skinned_mesh`/`validate_skinned_palette`/
  `skinned_max_joint_used`/`motor_to_palette_matrix` (нормали обязательны,
  веса top-4 против 64, finite unit `Motor` → `to_matrix` на границе),
  проброс в `Box<T>`, транзакционность, тесты.
- `platform_gl.rs`: `SkinnedMeshData` (предвычисленные плоские массивы
  positions/uvs/normals/joints/weights + indices, `max_joint_used`),
  `PaletteData` (`[f32;16*N]` column-major + joint_count), загрузка
  skinned-программ, проверка `GL_MAX_VERTEX_UNIFORM_COMPONENTS` (64*16+64
  reserved), `DrawSkinned` в `submit` без аллокаций в успешном hot path:
  проверки handles/index_count/joint range, выбор textured/untextured,
  `uniform_matrix_4fv(u_bone, joint_count, ...)`, 5 атрибутов,
  `draw_elements`, восстановление state/texture/program; `DrawIndexed` не
  изменён; release_resource/release_all чистят skinned-ресурсы; тесты
  helper'ов без GL.
- `headless.rs`: карты skinned_meshes/palettes, upload/update/release,
  валидация DrawSkinned в submit (транзакционно), тесты.
- **Исправлено при ревью (владелец):** `ContextRenderer` (`native.rs`) и
  обёртки `WglContext`/`GlxContext` (`platform_win32.rs`,
  `platform_x11.rs`) не пробрасывали новые skinned-методы Renderer
  (через `NativeHost`/`with_context_renderer` DrawSkinned получал
  «renderer does not support skinned mesh uploads»); добавлен проброс
  `upload_skinned_mesh`/`upload_skinned_palette`/`update_skinned_palette`.
- **Живая GL-проверка на RTX 3060 (временный проект
  `%TEMP%\opencode\skin_gl_check`, не в репозитории):** окно 128×128,
  треугольник с `SkinWeights::rigid(0)`, материал зелёный, identity
  palette → `center=[0,185,0,255] corner=[0,0,255,255]`; после
  `update_skinned_palette` с `Motor::translation(2,0,0)` → `center=[0,0,255,255]`
  (треугольник ушёл из центра) — shader компилируется/линкуется на реальном
  драйвере, dynamic uniform array `u_bone[64]` работает, палитра
  обновляется без реаллокации, `u_model` применяется один раз. Все проверки
  true. `cargo run -- native-render-check` (субагент) — ok (существующий
  lit/DrawIndexed путь).
- Локальные проверки: `cargo test --lib shader::` 20, `render::` 37,
  `headless::` 16, `platform_gl::` 11; `cargo test --lib` — 745 passed;
  `cargo clippy --lib --tests -- -D warnings` — 0; `cargo build --bin
  threetone` — ok; rustfmt ok.
- Риски/замечания: 64 сустава — начальный лимит GLSL 120 uniform-палитры
  (typed error при нехватке uniform; >64 — UBO/texture в T-076, не потолок);
  живая проверка выполнена на треугольнике/одной палитре, полный скелетный
  персонаж/несколько инстансов — в DEMO-003/T-076; GL-клиентские массивы
  (без VBO) — как и существующий путь; `#[allow]` в platform_gl.rs —
  существовавшие ранее (dead_code полей render target, submit too_many_lines),
  новые allow не добавлялись.
Основание: `docs/ANIMATION_RESEARCH.md` §3.3–3.4, §3.6, §7.2; ADR-014;
T-072 (`skinning.rs`: `SkinWeights`, `SkinInstance`, CPU LBS/DQS — эталон),
T-073 (`animation.rs`), T-071 (`skeleton.rs`), существующий GL-путь
(`render.rs`, `shader.rs`, `platform_gl.rs`, `headless.rs`). Зависит от
T-071/T-072 (в main). Не MVP: 64 сустава — начальный bounded-лимит
палитры с проверкой/типизированной ошибкой и планом расширения
(UBO/texture — T-076), не потолок; hot-path без аллокаций.

## Цель
Добавить в движок рендер скинненых мешей на OpenGL (LBS matrix palette,
GLSL 120) с CPU-эталоном T-072, без аллокаций в кадре:
- новый GLSL-шейдер `standard_material_shader_skinned_lit(use_texture)`
  (lit, skinning в model/actor space, `u_model` ровно один раз);
- команда `DrawCommand::DrawSkinned { mesh, material, model, index_count,
  palette }` (ресурсы-хендлы, не сырые указатели);
- `Renderer` API: `upload_skinned_mesh(handle, mesh, weights)` (кэш
  CPU-массивов для клиентских вершин/атрибутов, валидация), палитра
  (`upload_palette`/`update_palette` или эквивалент — документировать
  контракт обновления без реаллокаций) с `palette[j] = W_j * inv_bind_j`
  (готовые `Motor` или `Mat4`-граница);
- GL-реализация в `platform_gl.rs` (клиентские массивы из кэша, без
  Vec-аллокаций на draw; `uniform_matrix_4fv` массива `u_bone[N]`;
  нормали — взвешенная сумма `mat3(bone)*normal`, normalize; albedo/
  texture/light как в lit-шейдере), `Headless`-обработка команды
  (принять/валидировать/не ломать существующие тесты), unit-тесты.

## Объём (файлы: `shader.rs`, `render.rs`, `platform_gl.rs`, `headless.rs`;
при необходимости минимально `lib.rs`/`main.rs` только для тестов/экспорта;
НЕ трогать `ga.rs`, `skeleton.rs`, `skinning.rs`, `animation.rs` и docs)
1. **`shader.rs`:**
   - `pub fn standard_material_shader_skinned_lit(use_texture: bool) ->
     ShaderProgram` — GLSL 120, детерминированный, имя
     `standard_skinned_lit_untextured`/`standard_skinned_lit_textured`;
   - attributes: `a_position` vec3, `a_uv` vec2, `a_normal` vec3,
     `a_joints` vec4, `a_weights` vec4; uniforms: существующие
     `u_projection`, `u_view`, `u_model`, `u_albedo`, `u_texture`/
     `u_use_texture` (для textured), `u_light_dir`/`u_light_color`/
     `u_ambient`, плюс `uniform mat4 u_bone[64];` (константа
     `SKINNED_MAX_JOINTS = 64`/`MAX_SKIN_JOINTS`; сверить с
     `skeleton::MAX_JOINTS` или задокументировать равенство 64);
   - vertex logic (LBS): 4 влияния, `mat4 skin = m0*w.x + ...` (или
     `vec4 p = Σ w_i * (u_bone[int(joint_i)] * vec4(a_position,1.0))`,
     normal `n = Σ w_i * mat3(u_bone[int(joint_i)]) * a_normal`),
     `v_normal = mat3(u_model) * normalize(n)` (если n нулевой — шейдер
     не паникует; CPU-эталон даёт fallback; GPU-нормаль normalize с
     защитой от 0? GLSL normalize(0) даёт NaN — предусмотреть
     `length(n) > 1e-6 ? normalize(n) : vec3(0.0,1.0,0.0)` или
     эквивалент), `gl_Position = u_projection * u_view * u_model *
     vec4(p,1.0)` — **skinning в model space, u_model один раз**;
     fragment — тот же Lambert/текстурный расчёт, что
     `standard_material_shader_lit` (albedo × texture × (ambient +
     max(dot(normalize(v_normal), normalize(u_light_dir)),0)*light_color));
   - тесты в `shader.rs`: имена/уникальность, наличие атрибутов/униформы
     `u_bone`, `a_joints`, `a_weights`, отсутствие `#version 330`,
     детерминизм, отличия textured/untextured, валидация через
     `validate_source` (если применимо).
2. **`render.rs`:**
   - `DrawCommand::DrawSkinned { mesh: ResourceHandle, material:
     ResourceHandle, model: Mat4, index_count: u32, palette:
     ResourceHandle }`; `CommandBuffer::push` валидирует finite `model`
     (как DrawIndexed), `index_count`? (0/переполнение — по возможности
     на границе); другие команды не меняются;
   - `Renderer` trait: новые методы с дефолтными ошибками (как
     `upload_mesh`):
     * `upload_skinned_mesh(&mut self, handle: ResourceHandle, mesh:
       &MeshAsset, weights: &[SkinWeights]) -> Result<(), String>`
       (валидировать: mesh непустой, индексы в диапазоне, размеры
       weights == vertices.len(), `SkinWeights::validate(MAX_JOINTS)`/
       корректные индексы, нормали обязательны? — если lit-шейдер:
       требовать mesh.has_normals() и normals.len==vertices.len(), иначе
       типизированная ошибка/fallback; документировать);
     * `upload_skinned_palette(&mut self, handle: ResourceHandle,
       palette: &[Motor]) -> Result<(), String>` и/или
       `update_skinned_palette(&mut self, handle, palette)` (контракт:
       создание/обновление без реаллокации при том же joint_count;
       валидировать 1..=MAX_JOINTS, finite unit `Motor`; хранить
       конвертацию `Motor::to_matrix()` (граница GPU) в contiguous
       buffer; отклонять неверный размер при update; ошибки не оставляют
       частичных изменений);
     * проброс в `impl Renderer for Box<T>`; release_resource/
       release_all должны освобождать и skinned-ресурсы/палитры.
   - unit-тесты `render.rs` (если есть тестовый mock Renderer —
     обновить/добавить): запись DrawSkinned в CommandBuffer, валидация
     non-finite model, дефолтные методы трейта возвращают ошибку,
     перенос через Box<Renderer>.
3. **`platform_gl.rs`:**
   - добавить хранение skinned-мешей и палитр (BTreeMap по
     `ResourceHandle`): `SkinnedMeshData` с предвычисленными плоскими
     массивами для клиентского пути (`positions`, `uvs`, `normals`,
     `joints` как [f32;4] на вершину, `weights` [f32;4], `indices`),
     аллокации только на upload; `PaletteData` с `[f32; 16*N]`
     (column-major mat4) и `joint_count`;
   - загрузить shader-программы skinned (lit textured/untextured) в
     `shaders` (по аналогии с lit); получить `u_bone`/`a_joints`/
     `a_weights` locations; проверить наличие (ошибка инициализации/фолбэк
     при отсутствии); по возможности проверить `GL_MAX_VERTEX_UNIFORM_VECTORS`/
     `COMPONENTS` и вернуть понятную ошибку/отключить skinned-путь,
     если 64 матриц не помещаются (не паниковать);
   - `upload_skinned_mesh`/`upload_skinned_palette`/`update_skinned_palette`/
     `release_resource`/`release_all`; `DrawSkinned` в `submit`:
     * проверить mesh/material/palette handles, index_count <= indices.len(),
       `palette.joint_count == skinned.mesh_joint_count`/matches skeleton/
       max_joint_used < joint_count (иначе типизированная строка-ошибка);
     * **без аллокаций** в кадре: использовать предвычисленные массивы
       `SkinnedMeshData` и `PaletteData`; никаких `Vec::with_capacity`/
       `to_vec`/`format!` в успешном пути (ошибки — можно);
     * забиндить skinned-программу (texture -> textured, иначе
       untextured), выставить uniforms (`u_projection`, `u_view`,
       `u_model`, `u_albedo`, light, texture), загрузить палитру одним
       `uniform_matrix_4fv(u_bone, palette.joint_count, 0, ptr)` (проверить
       сигнатуру в `ShaderApi`; при необходимости грузить 0..64 или
       ровно joint_count), включить атрибуты `a_position`/`a_uv`/
       `a_normal`/`a_joints`/`a_weights` (vec4), `draw_elements`;
       отключить/восстановить state как в `draw_indexed_shader`;
       `u_model` применяется один раз (skinning в model space);
     * fallback: если шейдеры недоступны — понятная ошибка (не тихий
       пропуск); существующий `DrawIndexed` путь не меняется.
   - тесты в `platform_gl.rs` (без окна, где возможно): конвертация
     `Motor`-палитры в матрицы (можно вынести helper-функцию
     `palette_motor_to_matrices` и тестировать), валидация ошибок
     handles/размеров (если есть тесты рендерера без GL — по аналогии с
     существующими; иначе — unit-тесты helper'ов + shader).
4. **`headless.rs`:** обработать `DrawCommand::DrawSkinned` в `submit`
   (проверить handle'ы skinned-меша/материала/палитры в headless-картах
   или явно поддержать/вернуть понятную ошибку; не ломать существующие
   headless-тесты/рендер; если проще — зарегистрировать карты
   `skinned_meshes`/`palettes` и пропускать/учитывать draw). Добавить
   тест, что DrawSkinned валидируется/принимается без паники.
5. **Оформление/проверки:** doc-комментарии на английском; без
   `unsafe` вне `platform_gl.rs`, без `#[allow]`/новых зависимостей/
   `unwrap()`/`expect()`/`panic!`/`TODO` в библиотечной части (в тестах
   `unwrap` можно); MSRV 1.70. Локально: rustfmt изменённых файлов,
   `cargo test --lib shader::`, `cargo test --lib render::`,
   `cargo test --lib headless::`, `cargo test --lib` (733+), `cargo check`,
   `cargo clippy --lib --tests -- -D warnings` (0 ошибок), `cargo build
   --bin threetone`; при возможности — `cargo run -- native-render-check`
   (не блокируйся, если окно/GL недоступны; сообщи результат). Полные
   гейты не запускай; commit не делай; отчёт по Agents.md с временем,
   API/шейдером/тестами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!` в библиотечной части,
  `#[allow]`/новые зависимости/`unsafe` вне `platform_gl.rs`, правки
  `ga.rs`/`skeleton.rs`/`skinning.rs`/`animation.rs`/docs.
- Скиннинг на CPU перед каждой отрисовкой вместо GPU palette; `u_model`
  применяется дважды (skinning в world + model); палитра не из
  `W_j * inv_bind_j` или без конвертации `Motor → Mat4` на границе;
  аллокации/`Vec::with_capacity`/`to_vec`/`format!` в успешном `DrawSkinned`
  hot path; отсутствие валидации handles/размеров/лимита 64/нехватки
  uniform (паника/тихий пропуск); нормали не преобразуются/NaN при
  нулевой нормали; сломан существующий `DrawIndexed`/lit/UI/headless;
  тесты только на happy path/без проверки шейдера и команд.

## Не-цели
- GPU DQS/motor palette (T-076), UBO/texture-палитра >64 (T-076/расширение),
  skinning-normal maps/касательные на GPU (T-077/позже), PBR/материалы
  T-058b, динамический свет T-064, FBX-скелет (T-062c..e), изменение
  CPU-эталона T-072.
