# T-032 — Mesh v3: нормали, OBJ vn, lit-шейдеры и GL lit-путь

Статус: done (принято 30.12.2026; native GL-проверка — в полном гейте
~02:40). P1. Получено: 2026-12-30 00:06 GMT+3. Возвращено: 2026-12-30
00:08 GMT+3. Длительность (факт): 2 мин.

## Результат приёмки
- `assets.rs`: `MeshAsset` с `normals: Option<Vec<[f32;3]>>`, `with_normals`/
  `normals()/has_normals()`; формат `3MSH` v3 (флаг нормалей) пишется всегда,
  декодер поддерживает v2 и v3, v1/неизвестные -> Unsupported, NaN/truncated/
  flags -> ошибки; OBJ парсит `vn`/`v/vt/vn`/`v//vn` (отрицательные индексы),
  смешанные грани -> InvalidMesh; 21 тест assets.
- `shader.rs`: `standard_material_shader_lit(use_texture)` (GLSL 120,
  `a_normal`, `mat3(u_model)`, Lambert с `u_light_dir`/`u_light_color`/
  `u_ambient`, textured/untextured), validate/reflect/library; 13 тестов
  shader.
- `platform_gl.rs`: lit-программы компилируются best-effort (ошибка lit не
  ломает standard/fixed path), `DrawIndexed` с нормалями использует lit-путь
  при доступности, дефолтный свет normalize([1,1,1])/white/ambient 0.15,
  корректное удаление программ; `cargo test --lib` — 215 passed.
- Риск: живой GL lit-путь проверить в полном гейте (native-render-check);
  untextured lit допускает отсутствие a_uv.
Идея из легаси `nodes/rendern/render_nodes.cpp` (Material shader с
нормалью/светом) и Werkkzeug-материалов; согласуется с ADR-011 (нормали —
GA-направления, трансформация мотором) и T-024 (GL shader path + fallback).

## Цель
Добавить мешам опциональные нормали (формат `3MSH` v3 с обратной
совместимостью v2), импорт `vn` из OBJ, lit-варианты стандартного GLSL 120
шейдера и освещённый GL-путь с fallback. Без сторонних зависимостей/unsafe,
MSRV 1.70.

## Объём
1. **`assets.rs` — Mesh v3**:
   - `MeshAsset { vertices, normals: Option<Vec<[f32;3]>>, indices }` (или
     приватное поле + аксессор; публичные поля существующих вершин/индексов
     сохранить; если меняется литерал структуры — обнови всех пользователей).
   - `MeshAsset::new` создаёт без нормалей (совместимость); добавить
     `with_normals(self, normals) -> Result<Self, AssetError>` (длина ==
     vertices.len(), все finite, иначе `InvalidMesh`), `normals() ->
     Option<&[[f32;3]]>`, `has_normals()`.
   - Binary format: v3 magic `3MSH\0\0\0\x03`: vertex_count u32, index_count
     u32, normal_flag u8 (0/1), reserved 3 байта? (можно u32 flags), затем
     вершины (20 байт каждая), индексы, если flag==1 — нормали (12 байт
     каждая) в порядке вершин; проверка конечности при decode; лимиты как
     раньше. Декодер поддерживает v2 (`3MSH\0\0\0\x02`, без нормалей) и v3;
     v1/неизвестные версии -> `UnsupportedFormat`. `to_bytes` пишет v3 (или v2
     без нормалей — выбери и задокументируй; предпочтительно всегда v3 с
     flag=0/1 или v2 для совместимости; не ломай тесты `old format versions`).
   - OBJ: парсить `vn x y z` (finite, в хранилище), формы `f v/vt/vn`,
     `v//vn`; если во всех ссылках граней есть vn — формировать normals
     per-vertex (по одной вершине на ссылку грани, как сейчас; индексы vn
     проверять/поддерживать отрицательные); если нигде нет vn — normals None;
     смешанные грани (часть с vn, часть без) -> `InvalidMesh`; лимиты/ошибки
     без паник. `AssetNode`/`MeshAsset::from_obj` совместимость.
   - Тесты: v2 decode roundtrip (старый формат), v3 с нормалями roundtrip,
     v1/битый/truncated/NaN reject, OBJ с vn (все формы/отрицательные),
     смешанный OBJ reject, existing tests зелёные.
2. **`shader.rs` — lit-шейдеры**:
   - `standard_material_shader_lit(use_texture: bool) -> ShaderProgram` (или
     расширь `standard_material_shader` параметром? не ломай существующий API;
     добавь новую функцию/варианты): GLSL 120 с `a_normal` (vec3), varying
     `v_normal`; в vertex: `v_normal = mat3(u_model) * a_normal;` (модель
     rigid — моторы без масштаба; задокументируй); во fragment: простая
     Lambert-модель с `u_light_dir` (vec3), `u_light_color` (vec3),
     `u_ambient` (vec3): `diff = max(dot(normalize(v_normal),
     normalize(u_light_dir)), 0.0); color.rgb *= u_ambient + diff *
     u_light_color;`; textured/untextured варианты; validate/reflect работают;
     имена `standard_lit_untextured` / `standard_lit_textured`.
   - Тесты: validate/reflect (a_normal,u_light_dir,u_light_color,u_ambient),
     детерминизм, наличие normal/light формул, library registration.
3. **`platform_gl.rs` — lit path с fallback**:
   - В `ShaderState` дополнительно компилировать lit-программы (untextured/
     textured) из shader.rs; при любой ошибке лит-программ — не ломать базовый
     shader path/fixed-function (fallback: basе standard shader/fixed path).
   - В `DrawIndexed`: если у mesh есть нормали И lit-программа доступна —
     использовать lit-программу (a_position, a_normal, a_uv при текстуре),
     выставить `u_light_dir` (дефолт normalize([1,1,1])) и
     `u_light_color [1,1,1]`, `u_ambient [0.15,0.15,0.15]` (или разумные
     значения, задокументировать), рисуя как обычно; иначе — текущий путь.
     Не ломать existing textured/untextured scene без нормалей
     (`native-render-check` должен быть зелёным).
   - Программы удалять в release_all/Drop без двойного удаления.
4. **Файлы**: `assets.rs`, `shader.rs`, `platform_gl.rs` (+ обновить
   существующие тесты/конструктора Renderable? нет, это T-044b уже done).
   Не трогать docs/CHANGELOG/README/ga.rs/main.rs/audio*/nodes? nodes использует
   MeshAsset конструктор — если ломается, минимально поправь только
   конструктор; лучше сохранить API. Без зависимостей/unsafe, MSRV 1.70.
   Локально: rustfmt изменённых файлов, `cargo test --lib assets::`,
   `cargo test --lib shader::`, `cargo test --lib`, `cargo check`.
   Отчёт по Agents.md с временем, соглашениями и рисками. Полные гейты
   (native-render-check) — владелец в конце смены (~02:40).

## Не-цели
- PBR/тени/несколько источников света; менять GPU-контракт Renderer; GA-слой
  для normals в ядре (нормали — boundary-массивы f32, преобразуются мотором
  на CPU/в шейдере).
