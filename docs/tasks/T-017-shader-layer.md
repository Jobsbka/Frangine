# T-017 — Шейдерный слой (GLSL 110/120): валидация, рефлексия, библиотека

Статус: done (принято 29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: субагент, приёмка — владелец.
Получено: 2026-12-29 23:29 GMT+3. Возвращено: 2026-12-29 23:30 GMT+3.
Длительность (факт): 1 мин.

## Результат
- `shader.rs` + `lib.rs` (`pub mod shader`):
  - `ShaderError` (пустой/слишком большой исходник, NUL/недопустимые символы,
    незакрытый комментарий, отсутствие/некорректная/неподдерживаемая версия,
    отсутствие main, несбалансированные скобки, дубликат имени).
  - `ShaderProgram { name, vertex, fragment }` с `validate()` и `reflect()`
    (top-level `uniform`/`attribute` из обеих стадий, дедупликация, сортировка).
  - `ShaderReflection { uniforms, attributes }`.
  - `ShaderLibrary` (`BTreeMap`, регистрация с валидацией, дубликаты — ошибка).
  - `standard_material_shader(use_texture)`: GLSL 120 исходники
    `standard_untextured`/`standard_textured` с `a_position`/`a_uv`,
    `v_uv`, `u_projection`/`u_view`/`u_model`/`u_albedo`, а для textured —
    `u_texture`/`u_use_texture`; эквивалент текущего fixed-function контракта.
- 11 тестов; локально `cargo test --lib shader::` — 11 passed.
- Владелец исправил неиспользуемый импорт `AudioAsset` в main.rs, который
  всплыл при `cargo check` субагента.
