# T-323e — REND-PBR-001e: PBR texture maps (metallic-roughness/emissive/occlusion)

Контекст: T-323a/b/c/e? PBR metallic-roughness ядро/шейдеры/GL/headless/skinned
готовы; `Material` хранит один albedo texture (`u_texture`). Нужны PBR
текстурные карты (glTF-совместимые: metallicRoughness G=roughness/B=metallic,
emissive RGB, occlusion R) с реальной выборкой в GLSL 120/330 (non-skinned и
skinned LBS/DQ), валидацией handle и тестами/GL-проверкой.

## Файлы (только эти)
- `3tone/rust/src/render.rs`
- `3tone/rust/src/platform_gl.rs`
- `3tone/rust/src/headless.rs`
- `3tone/rust/src/shader.rs`
(при необходимости `3tone/rust/src/material.rs` — только additive helper)
Без правок main.rs/editor/lib.rs/других файлов (T-338c4 editor, T-326g gltf,
T-324e ai, T-325f physics, T-338b4 material_graph+lib, T-331b main),
docs, git.

## Задача
1. `render.rs`:
   - Аддитивный тип `PbrTextureSlots { metallic_roughness: Option<
     ResourceHandle>, emissive: Option<ResourceHandle>, occlusion:
     Option<ResourceHandle> }` (Copy/Debug/Default/PartialEq) и поле в
     `Material`: `pub pbr_textures: PbrTextureSlots` (или Option; все
     существующие конструкторы `new/with_texture/with_pbr*` инициализируют
     default; добавить builder `with_pbr_textures(...)`/`with_pbr_texture...`;
     проверить, что все литералы Material в коде компилируются — их мало/
     только конструкторы). Валидация: pbr_textures допустимы только при
     `pbr.is_some()`? (или игнорируются без pbr — задокументируй и
     проверь typed ошибку/игнор; лучше ошибка в upload при pbr None? решить
     и покрыть тестом).
2. `headless.rs`: `upload_material` валидирует, что все handle из
   pbr_textures загружены (textures/render targets) и pbr присутствует;
   транзакционно; тесты valid/invalid/missing handle/no pbr.
3. `shader.rs`: PBR fragment shaders (120/330 textured/untextured? — проще
   расширить существующие PBR lit шейдеры uniforms: `sampler2D
   u_metallic_roughness_map`, `u_emissive_map`, `u_occlusion_map`,
   `int u_has_mr_map/u_has_emissive_map/u_has_occlusion_map`; учитывать
   `u_use_texture` для base color как раньше; в main(): base_color из
   u_albedo**u_texture; metallic/roughness из u_metallic/u_roughness *
   map (glTF MR: roughness=G, metallic=B); emissive = u_emissive +
   map.rgb*??? (glTF emissive factor * texture.rgb) c clamp >=0; occlusion
   умножает ambient (или игнорировать? минимум ambient *= mix(1, occ.r,
   u_occlusion_strength? — проще occ.r с 1.0 default)); normal_scale/нормал-
   карта без тангентов не входит (документируй). Все новые uniforms
   объявлять с fallback default (0/1) — если шейдер не использует карту,
   цвет не меняется (existing tests/GL check!). Reflection/контрактные
   тесты.
   - Skinned PBR (LBS/DQ) — те же uniforms/семантика (переиспользовать
     PBR fragment или обновить все PBR fragment constants).
4. `platform_gl.rs`:
   - Загрузить PBR программы; получить uniform locations новых samplers/
     flags (обязательны? опционально, если шейдер без карт; проверка
     reflection); в upload_material проверять handle карт загружены
     (textures отрисованы) и pbr задан; при draw PBR (non-skinned/skinned)
     активировать texture units 1..3 (добавить `glActiveTexture` в FFI/
     ShaderApi — только существующий FFI-паттерн), привязать карты, выставить
     sampler uniforms (1/2/3) и flags; unit 0 — base texture как сейчас;
     после draw вернуть active texture 0/отвязать хвосты, чтобы не ломать
     последующие draws (в т.ч. UI/reflections); при отсутствии карт
     выставлять flags=0 (шейдеры должны игнорировать сэмплеры).
   - Pure-тесты валидации/выбора программы/flags; реальная GL-проверка:
     `cargo run --quiet -- pbr-render-check` должен остаться exit 0
     (non-skinned+skinned PBR без карт); если возможно, добавить в
     `pbr-render-check`? main.rs запрещён (T-331b) — вместо этого можно
     проверить через временный smoke? В отчёте укажи, что GL-компиляция
     новых PBR шейдеров проверена (если не можешь — честно).
5. `material.rs` (если надо): helper для PbrMaterialParams normal/occlusion
   не менять контракт.
6. Проверки: `cargo test --lib material::`, `shader::`, `render::`,
   `headless::`, `platform_gl::`; `cargo run --quiet -- pbr-render-check`;
   `cargo check`; `rustfmt --edition 2021` по своим файлам; clippy по своим
   файлам; полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust
   (unsafe только существующие FFI-блоки platform_gl), без unwrap/expect/
   TODO/новых allow в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (вкл. вывод pbr-render-check), риски/что не покрыто.
Без коммитов/push.
