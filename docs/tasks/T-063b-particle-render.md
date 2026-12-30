# T-063b — Рендер частиц: billboard-шейдер, буфер инстансов, `DrawParticles`

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Исполнитель: `opencode/iceman-free`, получено ~16:40, возвращено 16:55
GMT+3 (~15 мин). P1. Основание: T-063 (`particles.rs` CPU-симуляция готова,
`ParticleInstance { position, size, rotation, color }`, `fill_render_instances`),
обратная связь владельца по DEMO-003 (частицы), `docs/ANIMATION_RESEARCH.md`
(не-MVP). Зависит от T-063 (в main), T-074 (GL shader/attribute pipeline).
Файлы: `shader.rs`, `render.rs`, `platform_gl.rs`, `headless.rs` (при
необходимости минимально `particles.rs` — не обязательно; НЕ трогать
`fbx.rs`, `iso_world.rs`, `shader/render` других задач — на момент запуска
убедиться, что T-064 уже влит/не конфликтует, иначе координировать).

## Цель
Рендер частиц на OpenGL (GLSL 120) через собственные билборд-квады:
`ParticleInstance` (позиция, размер, поворот в плоскости экрана, RGBA) →
камера-ориентированный квад в view-space; текстурный и беcтекстурный
(мягкий диск) варианты; alpha/additive blending; depth test без записи
глубины; preallocated CPU-буферы без аллокаций в кадре; `DrawCommand::
DrawParticles` + `Renderer::{upload_particle_batch, update_particle_batch}`
(контракт как у skinned palette); headless-валидация; тесты; живая
GL-проверка владельцем. Не MVP: capacity 1..=65536 bounded с типизированной
ошибкой, расширяемо; hot-path без Vec-аллокаций.

## Объём
1. **`render.rs`:**
   - `DrawCommand::DrawParticles { buffer: ResourceHandle, material:
     ResourceHandle, model: Mat4, count: u32, additive: bool }` (Clone/Debug/
     PartialEq; CommandBuffer::push: model finite; count == 0? — разрешить
     или ошибка, документировать; новые команды не ломают существующие);
   - `Renderer` trait новые методы с дефолтными ошибками:
     * `upload_particle_batch(&mut self, handle: ResourceHandle, capacity:
       usize) -> Result<(), String>` (capacity 1..=65536, иначе ошибка;
       аллокация только здесь; handle уникален);
     * `update_particle_batch(&mut self, handle: ResourceHandle, particles:
       &[ParticleInstance]) -> Result<(), String>` (handle существует;
       len <= capacity; все поля finite, size >= 0, color 0..=1? —
       валидировать finite, clamp/требовать 0..=1; ошибки без частичных
       изменений: валидировать всё до записи; без реаллокаций; обновляет
       count);
     * `release_resource`/`release_all` освобождают batches; `Box<T>`
       forwarding; unit-тесты CommandBuffer/Box/default errors.
2. **`shader.rs`:**
   - `particle_billboard_shader(use_texture: bool)` (или один с
     `u_use_texture`; выбрать и задокументировать, имена
     `particle_billboard_untextured/textured`): GLSL 120:
     * attributes: `a_center` vec3, `a_corner` vec2 (-1..1), `a_color`
       vec4, `a_params` vec3 (size, rotation_radians, unused 0);
     * uniforms: `u_projection`, `u_view`, `u_model`, для textured —
       `u_texture`/`u_use_texture`; без lighting;
     * vertex: `world = u_model*vec4(a_center,1)`, `view = u_view*world`;
       поворот corner на rotation в XY; `view.xy += rotated * size`;
       `gl_Position = u_projection * view`; `v_uv = a_corner*0.5+0.5`;
       `v_color = a_color`;
     * fragment textured: `vec4 t = texture2D(u_texture, v_uv);
       gl_FragColor = vec4(v_color.rgb * t.rgb, v_color.a * t.a);`
       untextured: мягкий диск `d=length(v_uv-0.5)*2.0;
       alpha=clamp(1.0-d,0.0,1.0); alpha=alpha*alpha*(3.0-2.0*alpha)
       (smoothstep); gl_FragColor = vec4(v_color.rgb, v_color.a*alpha);`
       (без NaN, без деления на 0);
     * тесты: валидность/Reflection/детерминизм/наличие атрибутов/униформ/
       формул, отсутствие `#version 330`, textured/untextured различия.
3. **`platform_gl.rs`:**
   - хранить `particle_batches: BTreeMap<ResourceHandle, ParticleBatchData>`:
     `capacity`, `count`, preallocated плоские массивы на 6 вершин/частицу
     (2 треугольника: corners (-1,-1),(1,-1),(1,1),(-1,-1),(1,1),(-1,1)) для
     `a_center` (f32×3), `a_corner` (f32×2), `a_color` (f32×4), `a_params`
     (f32×3), плюс статический индексный массив `Vec<u32>` на 6*capacity
     (0,1,2,3,4,5,...; строится при upload, не в кадре);
   - загрузить particle shader-программы (textured/untextured) в shaders при
     init, получить locations; проверить наличие/ошибка;
   - `upload_particle_batch`/`update_particle_batch`: валидация, заполнение
     массивов (без реаллокаций; при ошибке буфер не меняется), count;
   - `DrawParticles` в submit: проверить buffer/material handles, count <=
     batch.count (и >0? — если 0, ничего не рисовать/успех), model finite;
     выбрать textured/untextured по material.texture; забиндить программу,
     uniforms (`u_projection`, `u_view`, `u_model`, texture), включить
     blending (`glEnable(GL_BLEND)`, `glBlendFunc(GL_SRC_ALPHA,
     additive ? GL_ONE : GL_ONE_MINUS_SRC_ALPHA)`), `glDepthMask(GL_FALSE)`
     (depth test остаётся), установить 4 attribute pointers из
     preallocated массивов (`vertex_attrib_pointer` stride 0, отдельные
     массивы), `draw_elements(GL_TRIANGLES, 6*count, GL_UNSIGNED_INT,
     indices.as_ptr())`, отключить атрибуты, восстановить
     `glDepthMask(GL_TRUE)`, `glBlendFunc(GL_SRC_ALPHA,
     GL_ONE_MINUS_SRC_ALPHA)`, `glDisable(GL_BLEND)`, texture=0, program=0;
     **никаких Vec-аллокаций/format! в успешном hot path**; проверить
     наличие glBlendFunc/glDepthMask в платформенных биндингах (если их нет
     в текущем API — использовать существующие обёртки/добавить безопасный
     вызов в platform_gl; `unsafe` только здесь); ошибки — типизированные
     строки, без паник; существующие DrawIndexed/DrawSkinned/UI не ломать;
   - helper-функции заполнения квадов (`fill_particle_vertices` и т.п.) —
     pub(crate)/private + unit-тесты без GL (координаты/цвета/параметры/
     индексы/границы/ошибки).
4. **`headless.rs`:** карты `particle_batches` (capacity/count/instances
   или только capacity/count), `upload_particle_batch`/
   `update_particle_batch` (валидация/finite/size/color/len<=capacity),
   `DrawParticles` в submit (проверка handles/count/model, `additive`
   принимается), `release_resource`/`release_all`; тесты (default/валидные/
   ошибки/неизвестный handle/count>count/после release), существующие
   headless-тесты зелёные.
5. **Оформление/проверки:** doc-комментарии на английском (формат квадов/
   атрибутов, blending, depth, billboard-формула, лимиты/расширяемость,
   zero-alloc hot path, не-MVP). MSRV 1.70, zero-deps, без `unsafe` вне
   platform_gl.rs, без `#[allow]`/новых зависимостей/`unwrap()`/`expect()`/
   `panic!`/`TODO` в библиотечной части (в тестах `unwrap` можно).
   Локально: rustfmt изменённых файлов; `cargo test --lib shader::`,
   `render::`, `headless::`, `platform_gl::`; `cargo test --lib` (857+);
   `cargo check`; `cargo clippy --lib --tests -- -D warnings` (0 ошибок);
   `cargo build --bin threetone`; при возможности `cargo run --
   native-render-check` (не блокируйся, сообщи). Полные гейты не запускай;
   commit не делай; отчёт по Agents.md с временем/API/шейдерами/тестами/
   рисками.

## Результат приёмки (T-063b)
- `shader.rs`: `particle_billboard_shader(use_texture)` — GLSL 120
  `particle_billboard_untextured/textured`: attributes `a_center` vec3,
  `a_corner` vec2, `a_color` vec4, `a_params` vec3 (size, rotation);
  uniforms `u_projection/u_view/u_model` (+`u_texture/u_use_texture` для
  textured); billboard в view-space (поворот corner в XY, масштаб size),
  `v_uv = corner*0.5+0.5`; textured `texture2D * v_color`, untextured
  мягкий круг `smoothstep` без NaN/делений; тесты reflection/контракта/
  детерминизма/регистрации (shader:: 23 passed).
- `render.rs`: `DrawCommand::DrawParticles { buffer, material, model,
  count, additive }` (model finite; count==0 — no-op); `Renderer::
  upload_particle_batch(handle, capacity)` (1..=65536, уникальный handle,
  аллокация только здесь) и `update_particle_batch(handle, &[ParticleInstance])`
  (len<=capacity, finite position/size/rotation/color, size>=0, color
  clamp 0..=1, транзакционно, без аллокаций); `Box<T>` forwarding;
  константы/helper `MAX_PARTICLE_BATCH_CAPACITY=65536`,
  `PARTICLE_VERTICES_PER_INSTANCE=6`, `PARTICLE_FLOATS_PER_VERTEX=12`,
  `normalize_particle_instance`/`fill_particle_vertices`; render:: 47 passed.
- `platform_gl.rs`: `GlParticleShaderProgram` (textured/untextured, best-
  effort при init), `particle_batches` с preallocated interleaved CPU
  буфером (`capacity * 6 * 12` f32); upload/update без реаллокаций в кадре;
  `DrawParticles`: проверка handles/material/texture/count<=batch.count,
  blend additive/alpha (`SRC_ALPHA, ONE/ONE_MINUS_SRC_ALPHA`), depth test
  остаётся, `glDepthMask(GL_FALSE)` на draw и восстановление, 4 attribute
  pointers, `glDrawArrays(GL_TRIANGLES, 0, 6*count)`, восстановление
  attribs/texture/program/blend/depth mask; release_all/release_resource
  чистят batches; добавлены GL константы/externs (`GL_SRC_ALPHA`,
  `glDepthMask`, `glDrawArrays`), импорт констант; platform_gl:: 14 passed.
- `headless.rs`: `particle_batches` (capacity/count), upload/update с теми
  же валидациями (транзакционно), DrawParticles в submit (handles/material/
  texture/model/count/additive), release/release_all; тесты; headless:: 21
  passed.
- Проверки: `cargo test --lib` — 985 passed, 0 failed; `cargo check` ok;
  `rustfmt` ok; `cargo clippy --lib --tests -- -D warnings` — единственная
  ошибка `clippy::large_enum_variant` на существующем `UiShaderState` в
  platform_gl.rs (не относится к T-063b; исправляется отдельным мелким
  фиксом/полными гейтами); native-render-check отдельно не запускался
  (частицы визуально проверить в DEMO-003/живой сцене).
- Риски/замечания: CPU interleaved client arrays (6 вершин/частицу,
  без VBO/instancing) — preallocated, без аллокаций в draw/update; для
  больших батчей позже persistent VBO/instancing; count==0 — no-op;
  particle shaders best-effort (ошибка компиляции -> явная ошибка
  DrawParticles, без тихого fallback); визуальная GL-проверка частиц —
  в DEMO-003/T-063b-визуал.
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe` вне platform_gl/
  `#[allow]`/новые зависимости/правки вне разрешённых файлов.
- Частицы не рисуются/не используют `ParticleInstance` (фиктивные данные);
  аллокации/Vec::push/format! в успешном DrawParticles/update; отсутствие
  blending/depth-политики (чёрные квадраты/непрозрачные); билборд не в
  view-space/ломается при камере; `u_model` не применяется/дважды; нет
  валидации handles/capacity/count/finite/size/color; падение при >capacity
  или release; сломан существующий рендер/UI/native-render-check; нет
  headless/shader/helper тестов.

## Не-цели
- GPU-симуляция частиц/инстансинг/VBO/шейдерные эмиттеры, текстурирование
  атласов частиц/сортировка/прозрачность order-independent, интеграция в
  DEMO-003 (отдельная задача), изменение T-063 CPU-симуляции (кроме
  импорта `ParticleInstance`), T-064 lights (если T-064 уже влит —
  не конфликтовать).
