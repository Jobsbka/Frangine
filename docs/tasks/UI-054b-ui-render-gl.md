# UI-054b — GL-адаптер UI-батчей: `Renderer::submit_ui` (alpha blend, scissor, атласы)

Статус: done (принято 30.12.2026 после ревью, доработки форварда Win32/X11 и
живой проверки на GL; полные гейты — в конце смены). Получено: 2026-12-30
01:14 GMT+3. Возвращено: 2026-12-30 01:17 GMT+3. Длительность (факт): 3 мин.

## Результат приёмки
- `render.rs`: `Renderer::submit_ui(list, atlases, viewport)` с явной
  default-ошибкой (не тихий no-op), doc-контракт (вызов после сцены до
  end_frame, порядок батчей, premultiplied blend ONE/ONE_MINUS_SRC_ALPHA,
  scissor, временные атласы, fallback на `ui_render`), форвард в `Box<T>`,
  тест default-ошибки через `Box<dyn Renderer>`.
- `native.rs`: `ContextRenderer::submit_ui` форвардит в GraphicsContext, тест
  через `with_context_renderer`.
- `platform_gl.rs`: GLSL 120 UI-шейдер (a_pos/a_uv/a_color, u_viewport/
  u_texture/u_textured; Rect без текстуры, Text/Sdf alpha-coverage×rgb;
  premultiplied output), ленивая компиляция с кэшем ошибок/логов, валидация
  до GL (viewport!=0, list.validate, индексы/конечность/scissor/атласы),
  scissor floor/ceil clamp + Y-flip в GL, временные GL-текстуры атласов
  GL_LINEAR/CLAMP_TO_EDGE с удалением (RAII cleanup и при ошибке),
  client-side interleaved buffer pos2/uv2/color4 f32 + u32 indices,
  glGetError-проверки, восстановление GL-состояния (blend/scissor/attrib/
  program/texture/depth). 7 unit-тестов чистых helper'ов.
- `platform_win32.rs`/`platform_x11.rs`: добавлен только форвард
  `WglContext::submit_ui`/`GlxContext::submit_ui` в GlRenderer (X11 путь
  компилируется только на Linux — проверить на Linux-гейте/CI).
- Проверки: `cargo test --lib` — 477 passed; `cargo clippy --lib --tests -- -D
  warnings` — 0 ошибок; `cargo run -- native-smoke-no-audio 2` и
  `native-render-check` — ok; **живая проверка UI-054b на GL**:
  временный `gl_check` (create_render_target → begin/submit/clear/submit_ui/
  end → read_pixels) сохранил `%TEMP%\opencode\ui_gl_check.png`: видны
  полупрозрачная синяя панель (alpha blend над тёмным clear), красный квад,
  зелёный квад, обрезанный scissor до левой половины, текст из двух атласов
  (белый/голубой) через alpha-coverage — шейдер скомпилировался и работает.
- Соглашения/риски: GL-состояние после submit_ui — program 0, texture 0,
  attrib arrays off, blend/scissor off, depth on, cull off; временные текстуры
  удаляются; X11-форвард не проверен на Windows; на полупрозрачном offscreen
  таргете premultiplied blend может отличаться от straight-RGBA8 `ui_render`
  по RGB (на непрозрачном фоне эквивалентно).
Основание: UI-054a (`ui_render.rs` — эталон blend/UV/edge/scissor), UI-050
(`ui_core.rs` — `UiDrawList`/`UiBatch`/`UiVertex`/`UiShader`/`ClipRect`),
`docs/ADR/ADR-012-ui-systems.md` (UI-батчи в Renderer, premultiplied alpha,
scissor/clip, атласы), `docs/tasks/UI-051-057-plan.md` (UI-054). Зависит от
UI-050/UI-054a (в main). Нужно для настоящего UI поверх 3D (DEMO-002).

## Цель
Добавить в контракт `Renderer` метод отрисовки UI-батчей и реализовать его
в `platform_gl.rs` через собственный GLSL 120 UI-шейдер с premultiplied
alpha blending, scissor и выборкой глифовых атласов, сохранив fallback/
совместимость существующего рендера и MSRV 1.70. UI-054a остаётся
headless-эталоном/fallback; GL-путь должен давать тот же визуальный
результат (цвет/alpha/порядок/scissor) на живом контексте.

## Объём
Файлы: `3tone/rust/src/render.rs`, `3tone/rust/src/native.rs`,
`3tone/rust/src/platform_gl.rs` (при необходимости минимально
`3tone/rust/src/headless.rs`, если trait default требует; другие файлы не
трогать).
1. **`render.rs`**:
   - В `pub trait Renderer` добавить метод с default-реализацией:
     ```rust
     fn submit_ui(
         &mut self,
         list: &crate::ui_core::UiDrawList,
         atlases: &std::collections::BTreeMap<u32, crate::assets::TextureAsset>,
         viewport: [u32; 2],
     ) -> Result<(), String> {
         let _ = (list, atlases, viewport);
         Err("UI submit is not supported by this renderer".into())
     }
     ```
     (можно оформить без `#[allow]`; импорты по стилю file).
   - Default должен быть явной ошибкой (не тихим no-op), чтобы неподдерживающий
     backend не терял UI молча; headless/тестовые рендереры при желании могут
     переопределить (можно не делать в этой задаче — default Err; задокументируй
     в doc-комментарии, что UI-054a software renderer — отдельный headless путь).
2. **`native.rs`**:
   - `ContextRenderer` (adapter над `GraphicsContext`) должен форвардить
     `submit_ui` в `self.inner.submit_ui(...)` (trait upcasting недоступен на
     1.70, как и для остальных методов).
   - Публичный `NativeHost`/`GameApplication` уже даёт `&mut dyn Renderer` в
     `on_render`, так что приложение сможет вызвать `renderer.submit_ui(...)`.
3. **`platform_gl.rs`** — реализация `Renderer::submit_ui`:
   - Загрузить/скомпилировать собственный GLSL 120 UI-шейдер (лениво при
     первом вызове или в существующей инициализации; хранить в
     `GlRenderer`/эквиваленте как `Option`/кэш; при ошибке компиляции/линковки
     вернуть понятную Err, не паниковать):
     * vertex shader: `attribute vec2 a_pos; attribute vec2 a_uv; attribute
       vec4 a_color; uniform vec2 u_viewport; varying vec2 v_uv; varying vec4
       v_color; gl_Position = vec4(a_pos.x / u_viewport.x * 2.0 - 1.0,
       1.0 - a_pos.y / u_viewport.y * 2.0, 0.0, 1.0); v_uv = a_uv; v_color =
       a_color;`
     * fragment shader: `uniform sampler2D u_texture; uniform int u_textured;
       varying ...; void main() { vec4 c = v_color; if (u_textured != 0) {
       vec4 t = texture2D(u_texture, v_uv); c.rgb *= t.rgb; c.a *= t.a; }
       gl_FragColor = vec4(c.rgb * c.a, c.a); }` (премноженный выход;
       Rect: u_textured=0; Text/Sdf: u_textured=1, alpha-coverage по атласу
       как в `ui_render.rs`).
     * использовать существующие GL function loader/типы `platform_gl.rs`
       (glCreateShader/glShaderSource/glCompileShader/glGetShaderiv/
       glGetShaderInfoLog/glAttachShader/glLinkProgram/glUseProgram/
       glGetUniformLocation/glGetAttribLocation/glUniform1i/glUniform2f/
       glVertexAttribPointer/glEnableVertexAttribArray/glDisableVertexAttribArray/
       glDrawElements/glEnable/glDisable/glBlendFunc/glScissor и т.п.; если
       каких-то функций нет в загрузчике — добавь с корректной сигнатурой
       под Windows/Linux; `unsafe` только здесь с `# Safety`-комментариями).
   - Валидация до рисования: `list.validate()` (или ручная проверка) — ошибки
     в Err; проверить `viewport[0/1] > 0` (иначе Err или safe no-op —
     задокументируй; лучше Err("UI viewport is zero")); проверить индексы
     вершин/батчей (список уже валидирован, но защитно), проверить наличие
     атласа для Text/Sdf (`Missing UI atlas` Err), проверить размеры атласа
     (TextureAsset уже валиден), лимиты; паники недопустимы.
   - Рисование:
     * `glDisable(GL_DEPTH_TEST)`, `glDisable(GL_CULL_FACE)`,
       `glEnable(GL_BLEND)`, `glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`,
       `glDisable(GL_SCISSOR_TEST)` по умолчанию;
     * для каждого батча в порядке `list.batches`:
       - scissor: если `batch.scissor` Some(clip) — вычислить целочисленный
         прямоугольник в физических пикселях (ClipRect из ui_core уже
         валидирован; пересечь с viewport, outward/floor-ceil или round —
         задокументируй согласованно с UI-054a/ClipRect; GL scissor origin
         bottom-left: `glScissor(x, viewport_h - (y + h), w, h)`), включить
         GL_SCISSOR_TEST; иначе выключить; пустой clip -> пропустить батч;
       - выбрать GL-текстуру атласа по `batch.atlas_id` из `atlases`
         (загрузить `TextureAsset` во временную GL-текстуру RGBA8 с
         GL_LINEAR/GL_CLAMP_TO_EDGE; для Rect текстура не нужна), запомнить
         для удаления в конце вызова (не течь);
       - сформировать interleaved vertex buffer (pos2/uv2/color4 f32; цвет
         `Color` в 0..=1) и index buffer `u32` из `batch.vertices/indices`;
         загрузить через client-side arrays или VBO (сообразно
         существующему GL-коду; можно использовать glBufferData с
         GL_ARRAY_BUFFER/GL_ELEMENT_ARRAY_BUFFER, но тогда аккуратно с
         существующим состоянием/привязками);
       - выставить `u_viewport` (f32), `u_textured` (0/1), sampler unit 0+
         `glActiveTexture`/`glBindTexture` (если используешь unit 0 — bind);
         `glDrawElements(GL_TRIANGLES, batch.indices.len() as i32,
         GL_UNSIGNED_INT, ptr)`; проверить ошибки `glGetError` (вернуть Err
         при ошибке GL, освободив временные ресурсы);
     * в конце (в т.ч. при ошибке — RAII/аккуратный cleanup): удалить
       временные текстуры, отключить vertex attrib arrays, `glBindTexture(0)`,
       `glUseProgram(0)`, `glDisable(GL_BLEND)`, `glDisable(GL_SCISSOR_TEST)`,
       восстановить `glEnable(GL_DEPTH_TEST)` (если это стандартное состояние
       рендерера; проверь существующий draw path), не оставить scissor/blend
       висеть на следующих кадрах. Никаких паник, `unsafe` — только с
       `# Safety`-комментариями, в пределах `platform_gl.rs`.
   - Ограничения: GL 120 compatibility; если шейдер не скомпилировался в
     среде — `submit_ui` возвращает Err с текстом (вызывающий может
     использовать software fallback UI-054a через текстуру); не ломать
     существующие GL shader/fixed/lit пути и их fallback. Временные
     текстуры/буферы освобождаются.
4. **Тесты/проверки**:
   - unit-тесты в `render.rs`/`platform_gl.rs` для доступной без GL логики
     (например, default `submit_ui` возвращает Err на тестовом Renderer;
     если вынесешь чистые helper'ы преобразования координат/scissor/цвета в
     `platform_gl.rs` — покрой их тестами: scissor flip Y, NDC conversion,
     color normalization, empty batch skip; без GL-контекста).
   - `cargo test --lib`, `cargo check`, `cargo clippy --lib --tests -- -D
     warnings` — 0 ошибок; rustfmt изменённых файлов; полные гейты/нативную
     проверку GL выполняет владелец в конце смены (но если можешь запустить
     `cargo run -- native-smoke-no-audio 2`/`native-render-check` локально без
     полного гейта — сообщи результат; не блокируйся, если окружение не
     даёт окно).
   - Владелец затем проверит нативное окно с UI-демо (меню поверх 3D) и
     добавит запись в журнал смены.
5. **Оформление**: doc-комментарии на английском; контракт `submit_ui`
   (когда вызывать, порядок, состояния GL, fallback) — в `render.rs`/
   `platform_gl.rs`; MSRV 1.70, zero-deps. Отчёт по Agents.md с временем,
   соглашениями и рисками; **не делать commit**.

## Признаки игрушечной реализации (не принимать)
- Заглушка `submit_ui -> Ok(())` без рисования; отсутствие alpha blend/
  scissor/атласов/порядка батчей; паника/`unwrap` в библиотечном коде;
  `unsafe` вне `platform_gl.rs` без `# Safety`; утечка GL-текстур/буферов;
  поломка существующих shader/fixed/lit путей; `#[allow]` без обоснования;
  изменение файлов вне разрешённого объёма.
