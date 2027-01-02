# T-333b — VFX-001b: GPU-рендер частиц на реальном OpenGL (instancing + readback-проверка)

Контекст: требование владельца — production-путь на реальном железе (OpenGL/
GPU), не CPU-игрушки. Есть `particles.rs` (T-333a: `ParticleConfig`/пресеты/
snapshot, `ParticleSystem::fill_render_instances` → `ParticleInstance`),
`shader.rs` (`particle_billboard_shader(use_texture)`), `platform_gl.rs`
(`GlRenderer`, существующие GL-вызовы/загрузка процедур, `pbr-render-check`
подход), `headless.rs`/`render.rs` (команды/записи батчей частиц),
`main.rs` (CLI-проверки на реальном GL). Нужно реальное GPU-инстансинг
рисование частиц: загрузка инстанс-буфера (модельная матрица/позиция/размер/
цвет/UV/rotation), GL-программа с инстанс-атрибутами, draw call instanced,
readback проверка пикселей, сохранение существующего CPU/headless контракта.
Zero-deps, safe Rust вне platform_gl.rs, typed ошибки, без новых allow/
unwrap/expect/TODO.

## Файлы (только эти)
- `3tone/rust/src/shader.rs`
- `3tone/rust/src/platform_gl.rs`
- `3tone/rust/src/headless.rs`
- `3tone/rust/src/render.rs`
- `3tone/rust/src/main.rs` (CLI проверка; НЕ трогать чужие WIP-строки
  T-330e/T-320i — если main.rs ещё занят другим агентом, согласуй/сообщи)
**НЕ трогать** `particles.rs` (T-333a готова, но не менять API без
необходимости; если нужен геттер — минимально аддитивно и согласуй),
`physics.rs` (T-325f), `material_graph.rs` (T-338b4), `cuda_grade.rs`/
`lib.rs` (T-322d), `audio_*`/`platform_wasapi.rs` (T-320i), `video.rs`,
`examples/editor/*`. Без новых зависимостей; GL-вызовы только в
platform_gl.rs (через proc loader), без паник через FFI.

## Задача
1. Изучить:
   - `particles.rs`: `ParticleInstance` (поля/формат), `fill_render_instances`
     (capacity/лимиты/детерминизм), `ParticleConfig` (color/size/rotation),
     `ParticleSystem`;
   - `shader.rs`: `particle_billboard_shader` (GLSL 120/330? атрибуты/
     uniforms `u_view`/`u_projection`/`u_texture`/цвет/размер/rotation),
     `ShaderProgram`/reflection/тесты;
   - `platform_gl.rs`: загрузка процедур (`load_proc!`), создание буферов/
     VAO/VBO/атрибутов, uniform upload, `GlRenderer` draw-путь частиц/
     `DrawCommand`/`upload_*`/`read_pixels`, как устроен `pbr-render-check`
     в `main.rs`; `headless.rs` — запись/валидация particle batch;
     `render.rs` — `DrawCommand`/`MAX_PARTICLE_BATCH_CAPACITY`/батчи.
2. Реализовать реальный GPU-путь частиц:
   - В `shader.rs`: инстанс-версия billboard-шейдера (120/330) с обычными
     vertex-атрибутами квада (corner/uv) + per-instance атрибутами
     (позиция/размер/цвет/rotation/uv-фрейм или модельная матрица) и
     uniforms view/projection/texture; валидация/reflection/тесты. Сохранить
     обратную совместимость существующей функции/тестов (если
     `particle_billboard_shader` используется в других местах — не ломать
     её контракт; добавь новую функцию/вариант).
   - В `platform_gl.rs`: буферы/VAO для квада и инстанс-буфера, загрузка
     процедур (`glGenBuffers/glBindBuffer/glBufferData/glBufferSubData/
     glVertexAttribPointer/glEnableVertexAttribArray/glVertexAttribDivisor/
     glDrawArraysInstanced/…` через существующий `load_proc!`; для GL 120 —
     доступность `glVertexAttribDivisor`/`glDrawArraysInstanced` проверить и
     вернуть typed/понятную ошибку, если драйвер не поддерживает; на этой
     машине RTX 3060 ожидается поддержка). Публичный API `GlRenderer`
     (напр. `render_particles(&mut self, view, projection, instances) ->
     Result<ParticleGpuStats, String>` или через существующий pipeline):
     подготовка буферов без лишних аллокаций в draw-цикле (переиспользовать
     capacity), загрузка инстансов, draw instanced, статистика
     (instance_count/draw_calls/uploaded_bytes), освобождение ресурсов в
     Drop/delete, ошибки без паник.
   - `headless.rs`/`render.rs`: если нужно, добавить/расширить запись
     particle batch/команды (без поломки существующих тестов): headless
     должен принимать `ParticleInstance` батч/`DrawCommand` и валидировать
     (лимиты/NaN/размеры) детерминированно; GlRenderer draw-команда для
     частиц использует GPU-путь.
   - `main.rs`: CLI `particle-render-check` (по образцу `pbr-render-check`):
     создаёт реальный GL-контекст/окно как pbr-render-check, рендерит сцену
     с частицами (несколько частиц с разными цветами/позициями/размерами;
     использовать `ParticleSystem`/`fill_render_instances` или инстансы
     напрямую), читает пиксели `read_pixels` и проверяет: частицы видны
     (пиксели не фон/не все нули), цвета соответствуют заданным (допуск
     разумный, с учётом текстуры/альфы/билинеара — задокументируй),
     несколько частиц перекрываются/складываются корректно, пустой батч —
     фон, ошибка/недоступность GL — exit 2 с RU-сообщением; вывод фактических
     пикселей/статистики, exit 0 при успехе. help RU/тесты аргументов.
3. Проверки на реальном GL (обязательно):
   - `cargo run -- particle-render-check` (или изолированно, если lib ещё
     ломается чужими WIP): приведи фактические пиксели/статистику/exit code;
     убедись, что default `pbr-render-check` не сломан (если можешь
     запустить).
   - Тесты: shader reflection/инстанс-атрибуты/варианты 120/330; pure
     helpers упаковки инстанс-буфера (размер/шаг/данные/determinism/NaN/
     лимиты; zero instances → пустой draw/ошибка по контракту); headless
     batch validation; существующие тесты shader/platform_gl/headless/render
     зелёные (изолированно при необходимости, фактический вывод);
     rustfmt/clippy по своим файлам; MSRV 1.70 check. Полные гейты не
     запускать.
4. Ограничения: zero-deps; MSRV 1.70; unsafe только в platform_gl.rs
   (существующий allow-лист не расширять); без unwrap/expect/panic/TODO в
   production-коде; никаких внешних библиотек/шейдерных компиляторов.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (обязательно фактические GL-пиксели/вывод
particle-render-check), риски/что не покрыто (GPU-compute обновление частиц/
косметические текстуры — позже). Без коммитов/push.
