# T-024 — Шейдерный путь в GL-рендерере с fallback

Статус: accepted locally / needs native verification (29.12.2026; native
проверка — в полном гейте ~02:40). P1.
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
