# T-024 — Шейдерный путь в GL-рендерере с fallback

Статус: done (native GL проверен в полном гейте 30.12.2026 02:40 GMT+3).
P1.

## Результат полного гейта (30.12.2026 02:40)
- `cargo run -- native-smoke-no-audio 3` — ok (`smoke: presented 3 frames on
  win32 (no-audio)`), `native-render-check` — ok (`win32 default
  center=rgba(64,255,64,255) corner=rgba(5,5,13,255) offscreen center=...
  corner=...`); живой шейдерный путь (включая lit/UI `submit_ui`) работает,
  fallback не потребовался; `cargo test --all-targets` — 562 lib + 6 CLI,
  `cargo +1.70.0 check --all-targets` — ok.
- Дополнительно DEMO-002b (`examples/arena_demo.rs`) и UI-демо проверены на
  живом GL (скриншоты в журнале смены); T-032 lit-путь также подтверждён.
Исполнитель: субагент, приёмка — владелец.
Получено: 2026-12-29 23:31 GMT+3. Возвращено: 2026-12-29 23:32 GMT+3.
Длительность (факт): 1 мин.

## Результат (`platform_gl.rs`)
- `ShaderApi` (GL 2.0 entry points через существующий proc loader, с защитой от
  sentinel-значений `wglGetProcAddress`), включая `glGetAttribLocation`.
- `ShaderState`: компиляция/линковка `standard_material_shader(false/true)`,
  проверка `u_projection/u_view/u_model/u_albedo/a_position` и для textured —
  `u_texture/u_use_texture/a_uv`; при любой ошибке все объекты удаляются,
  `shaders = None` (fixed-function fallback).
- `DrawIndexed` в шейдерном режиме: column-major матрицы, albedo, текстура
  unit 0, client arrays позиций/UV (`glVertexAttribPointer`), `glDrawElements`,
  отключение атрибутов, `glUseProgram(0)`. Fixed-function путь сохранён без
  изменений и используется при недоступности шейдеров.
- `delete_textures_for_drop`/`release_all` удаляют программы без двойного
  удаления; ошибки probe очищаются в `new()`.
- Локально: `rustfmt` ok, `cargo check` ok, `cargo test --lib` — 157 passed.
- **Владелец:** diff просмотрен; живой GL-путь (native-render-check / native-smoke
  на Windows и Linux/Xvfb) будет проверен в конце смены ~02:40; при проблемах
  будет либо исправлен, либо откачен на fallback.
