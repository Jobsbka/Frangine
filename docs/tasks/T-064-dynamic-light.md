# T-064 — Динамический свет: несколько point/directional источников в GL/CPU pipeline

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Исполнитель: `opencode/iceman-free` (после неудач на free/Groq/OpenRouter),
получено ~16:24, возвращено 16:31 GMT+3 (7 мин фактической доработки;
частичный каркас ранее писался T-064 на flint до лимита).

## Результат приёмки (T-064)
- `render.rs`: `MAX_RENDER_POINT_LIGHTS=8`, `PointLight`, `RenderLighting`
  (ambient/direction/direction_color + `[PointLight;8]` + count; Default =
  прежнее освещение, 0 point; validate/normalized_direction/with_point_light),
  `DrawCommand::SetLighting` + `CommandBufferError::InvalidLighting`
  (валидация до добавления команды, состояние сохраняется до следующего
  SetLighting); тесты 42 passed.
- `shader.rs`: lit и skinned-lit (textured/untextured) GLSL 120:
  `varying v_world_pos`, `u_point_pos[8]` vec4 (xyz+range),
  `u_point_color[8]` vec4 (rgb), `u_point_light_count` int; фиксированный
  цикл 0..8 с `if (i < count)`, затухание `max(0,1-dist/range)^2`,
  diffuse; ambient+directional+points; unlit не затронут; reflection/тесты
  20 passed.
- `platform_gl.rs`: `lighting: RenderLighting` в GlRenderer (default, не
  сбрасывается в begin_frame); загрузка uniform locations point-lights для
  lit/skinned, `glUniform4fv` в ShaderApi, `pack_lighting` helper + тесты;
  `SetLighting` в submit с валидацией; загрузка массивов/счёта в
  bind_shader_draw_state; тесты 14 passed.
- `headless.rs`: хранение/валидация/применение SetLighting, getter, тесты
  19 passed.
- Проверки: `cargo check` ok, `cargo build --bin threetone` ok,
  `native-render-check` ok (default путь без SetLighting: center
  rgba(64,255,64,255), corner rgba(5,5,13,255)); `cargo test --lib` —
  900 passed, 2 failed только в чужих незавершённых FBX-тестах T-062d
  (`control_point_indices_uv_split_and_fan`,
  `skin_synthetic_file_with_uv_split_fan_two_clusters`); clippy в изменённых
  T-064 участках чист (остаются чужие fbx.rs и старый UiShaderState lint).
- Риски/замечания: лимит 8 point lights — начальный bounded-лимит GLSL 120
  (расширение UBO/texture/больше источников — отдельная задача); point lights
  только в lit/skinned lit (unlit/fixed-function не получают); визуальная
  проверка нескольких источников в сцене — при интеграции DEMO-003/позже.
Основание: обратная связь владельца по DEMO-002/003 (динамический свет:
факелы/лампы/день-ночь), `docs/ANIMATION_RESEARCH.md` (не-MVP), T-049
(`ga_lighting.rs` CPU GA-освещение — эталон), T-032/T-074 (lit/skinned GL
shaders). Зависит от T-074 (в main). Файлы: `shader.rs`, `render.rs`,
`platform_gl.rs`, `headless.rs` (и минимально `native.rs`/`platform_win32.rs`/
`platform_x11.rs` только если нужен проброс нового метода Renderer; НЕ
трогать `ga.rs`, `fbx.rs`, `iso_world.rs`, docs).
Не MVP: 8 point lights — начальный bounded-лимит с типизированной
валидацией/ошибкой и планом расширения (UBO/texture/больше источников), не
потолок; hot-path без аллокаций.

## Цель
Добавить в рендер-конвейер динамическое освещение: ambient + directional
(существующий) + до 8 point-источников (позиция world, цвет×интенсивность,
радиус действия) с квадратичным/плавным затуханием; lit и skinned-lit GLSL
120 шейдеры (текстурированные и нет) учитывают point lights; `DrawCommand::
SetLighting`/`RenderLighting`/`PointLight` (Copy, fixed array — без Vec),
валидация finite/range>0/count<=8/normalize direction; GL-загрузка в
uniform-массивы (`u_point_pos[8]` vec4 xyz+range, `u_point_color[8]` vec4
rgb*intensity, `u_point_light_count`), state per renderer (default —
прежний directional/ambient, 0 point); headless-хранение/валидация;
тесты; PNG/GL поведение без SetLighting не меняется (обратная
совместимость `native-render-check`). CPU-эталон `ga_lighting.rs` не
переписываем; при желании — helper-функция затухания/тесты.

## Объём
1. **`render.rs`:**
   - `pub const MAX_RENDER_POINT_LIGHTS: usize = 8;`
   - `pub struct PointLight { pub position: [f32;3], pub color: [f32;3],
     pub range: f32 }` (Copy/Clone/Debug/PartialEq; `Default` — выключенный:
     color [0,0,0], range 0? — лучше `PointLight::default()` с range=1/
     color 0 или `Option`; см. ниже) и `pub struct RenderLighting {
     pub ambient: [f32;3], pub direction: [f32;3] (направление НА источник
     или от? — согласовать с существующим DEFAULT_LIGHT_DIR; использовать
     ту же семантику, что в шейдере/Lambert: normalized(u_light_dir),
     dot(normal, light_dir) — документировать), pub direction_color:
     [f32;3], pub point_lights: [PointLight; MAX_RENDER_POINT_LIGHTS],
     pub point_light_count: u8 }` (Copy/Clone/Debug/PartialEq; `Default` —
     ambient/light/dir как существующие DEFAULT_* в platform_gl (или
     задокументированные значения, совпадающие с текущим поведением:
     проверить константы), point_light_count=0; методы `new_default()`,
     `validate(&self) -> Result<(), LightingCommandError/String?>`:
     finite все компоненты, direction non-zero finite (нормируется при
     загрузке/валидации), color/ambient/intensity >=0? (color clamping?
     — требовать finite >=0 для color/ambient; range finite >0 для
     активных point lights; `point_light_count <= 8`; лишние слоты >= count
     не валидируются/игнорируются или тоже finite? — валидировать все
     слоты или только активные; проще все активные, документировать);
     `with_point_light`/setter для удобства; `CommandBufferError` новый
     вариант `InvalidLighting` (или `NonFiniteLighting`/`InvalidLight`);
   - `DrawCommand::SetLighting(RenderLighting)` (Clone/Debug/PartialEq;
     CommandBuffer::push валидирует `RenderLighting::validate` -> ошибка
     `InvalidLighting` без добавления команды); HeadlessRenderer хранит
     `lighting: RenderLighting` (getter/доступ для тестов), `submit`
     применяет команду; `reset`? — дефолт при `begin_frame`/сбросе
     (документировать: default при новом рендерере, `SetLighting` меняет
     состояние до следующего `SetLighting`/`begin_frame`? — выбрать:
     состояние сохраняется между кадрами/до следующего SetLighting;
     `begin_frame` не сбрасывает, документировать; или сбрасывает в
     default каждый кадр — тогда DEMO-003 шлёт SetLighting каждый кадр;
     выбрать и покрыть тестом);
   - unit-тесты: default/validate (NaN/Inf/negative/zero direction/range<=0/
     count>8), CommandBuffer push/rollback, headless хранение.
2. **`shader.rs`:**
   - расширить `standard_material_shader_lit(use_texture)` (и при
     необходимости общие константы) и `standard_material_shader_skinned_lit
     (use_texture)`:
     * vertex: передавать `varying vec3 v_world_pos` = `(u_model *
     vec4(pos,1)).xyz` (для skinned — `(u_model * vec4(skinned.xyz,1)).xyz`);
       `v_normal` как раньше (mat3(u_model)*normal);
     * fragment (lit textured/untextured + skinned используют те же
       фрагменты): uniforms `u_light_dir`, `u_light_color`, `u_ambient`
       (как раньше) + `uniform vec4 u_point_pos[8]; uniform vec4
       u_point_color[8]; uniform int u_point_light_count;` (или vec3/float
       массив — но GL 120/существующий API; зафиксировать и проверить
       reflection);
       расчёт: `vec3 base_color = u_albedo.rgb * (texture if used);` (alpha
       как раньше); `vec3 lit = u_ambient + max(dot(normalize(v_normal),
       normalize(u_light_dir)),0.0) * u_light_color;` затем цикл
       `for (int i=0; i<8; i++) { if (i >= u_point_light_count) break;
       vec3 to = u_point_pos[i].xyz - v_world_pos; float dist =
       length(to); float range = max(u_point_pos[i].w, 1e-4); float att =
       max(0.0, 1.0 - dist/range); att = att*att; float diff =
       max(dot(normalize(v_normal), to / max(dist,1e-5)), 0.0); lit +=
       diff * u_point_color[i].rgb * att; }` (или эквивалентная формула;
       GLSL 120: dynamic `for` с break по uniform count — допустимо в
       GLSL 120? циклы с неконстантным условием в GLSL 120 могут не
       компилироваться на некоторых драйверах; безопаснее: `for (int i=0;
       i<8; i++) { if (i < u_point_light_count) { ... } }` — фиксированный
       цикл 0..8 с ветвлением; проверить live/компиляцию; документировать);
       `color.rgb *= lit;` — alpha не менять (как раньше);
     * unlit `standard_material_shader` не трогать (или SetLighting на него
       не влияет);
   - обновить существующие тесты `shader.rs` (reflection список uniforms
     для lit и skinned lit теперь включает point arrays/count; старые
     проверки поправить осознанно) + новые тесты: наличие/типы uniforms,
     v_world_pos, формула point lights, детерминизм, textured/untextured
     фрагменты обновлены, skinned использует те же фрагменты.
3. **`platform_gl.rs`:**
   - поля `lighting: RenderLighting` (default) в `GlRenderer`; при
     инициализации загрузить uniform locations для новых uniforms lit/
     skinned программ (`u_point_pos[0]`, `u_point_color[0]`,
     `u_point_light_count` — проверить, что `-1` не ломает: для lit/skinned
     обязательны; unlit — не нужны; если шейдер не содержит (старые?) —
     ошибка/учёт); добавить в `ShaderApi` загрузку необходимых функций
     (`glUniform4fv`/`glUniform1fv`/`glUniform1i` уже есть) через
     `load_proc!` с корректными сигнатурами, если их нет; `bind_shader_
     draw_state` (или новый helper) загружает lighting: `u_ambient`,
     `u_light_dir` (нормализованный), `u_light_color`, `u_point_light_
     count`, массивы `u_point_pos[0]` (vec4 xyz+range) и `u_point_color[0]`
     (vec4 rgb, w=1/0) через `uniform_4fv` одним вызовом (или per-element
     `uniform_4f`); для unlit не грузить; состояние `self.lighting`
     обновляется при `DrawCommand::SetLighting` (валидировано в
     CommandBuffer, но submit тоже проверяет, т.к. команда может прийти
     напрямую через `submit(&[...])`; вернуть ошибку без паники);
     `release_all`/`release_resource` не затрагиваются;
   - тесты helper'а преобразования `RenderLighting -> ([f32;4*8],[f32;4*8],
     count, dir_normalized, ...)` без GL (публичный/`pub(crate)` helper),
     валидация ошибок, что default равен прежним константам; существующие
     тесты platform_gl зелёные; `native-render-check` не сломан.
   - при необходимости проброс в `native.rs`/`platform_win32.rs`/
     `platform_x11.rs` — новых методов Renderer нет (SetLighting —
     DrawCommand, submit уже проброшен), поэтому не требуется.
4. **`headless.rs`:** хранение lighting (default при new; обработка
   `DrawCommand::SetLighting` в submit с валидацией; getter для тестов),
   unit-тесты: default, SetLighting меняет, invalid отклоняется без
   изменения состояния, несколько команд подряд.
5. **Оформление/проверки:** doc-комментарии на английском (семантика
   direction/ambient/point, формула затухания, лимит 8/расширяемость,
   default-совместимость, состояние между кадрами, не-MVP). MSRV 1.70,
   zero-deps, без `unsafe` вне `platform_gl.rs`, без `#[allow]`/новых
   зависимостей/`unwrap()`/`expect()`/`panic!`/`TODO` в библиотечной части
   (в тестах `unwrap` можно). Локально: rustfmt изменённых файлов;
   `cargo test --lib shader::`, `render::`, `headless::`, `platform_gl::`;
   `cargo test --lib` (857+); `cargo check`; `cargo clippy --lib --tests --
   -D warnings` (0 ошибок); `cargo build --bin threetone`; при возможности
   `cargo run -- native-render-check` (не блокируйся, сообщи результат).
   Полные гейты не запускай; commit не делай; отчёт по Agents.md с
   временем, API/шейдерами/тестами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe` вне platform_gl/
  `#[allow]`/новые зависимости/правки вне разрешённых файлов.
- Только CPU-эталон без GL-шейдеров; point lights не влияют на lit/
  skinned-lit шейдеры (или только untextured); `Vec` в DrawCommand/hot
  path; отсутствие валидации NaN/Inf/range/ direction/count; падение/
  молчаливый пропуск при >8 источников; `u_model`/world_pos неверны
  (например, свет в model space без u_model); сломан существующий
  native-render-check/цвет при 0 point lights; не обновлены тесты
  reflection/старые тесты; нет тестов headless/валидации/GL helper.

## Не-цели
- Тени/карты теней, spot lights, IBL/PBR, UBO/больше 8 источников (план
  расширения), изменение `ga_lighting.rs` CPU (эталон уже есть), интеграция
  в DEMO-003 (отдельная задача), скиннинг-нормали/материалы T-058b.
