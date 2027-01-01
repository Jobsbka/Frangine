# T-323a — REND-PBR-001a: PBR metallic-roughness ядро (материал + шейдер + CPU BRDF)

Контекст: `docs/ROLES_CJM_GAPS.md` (T-323 P0/P1): рендер сейчас Lambert-only
(`shader.rs` `standard_material_shader_lit`), нет PBR-материалов/карт.
Нужно production-ядро metallic-roughness PBR (zero-deps, детерминизм,
GLSL 120 под текущий GL-путь), не ломая существующий Lambert-путь.

## Файлы (только эти)
- `3tone/rust/src/material.rs`
- `3tone/rust/src/shader.rs`
Без правок render.rs/platform_gl.rs/headless.rs/editor, другиx rust/src,
docs, git. (Другие агенты: `navgrid.rs`/`gltf.rs` готовы; clippy-агент —
asset_pipeline/ga_dcc/pack/ui_dock; T-317b — examples/editor/*; T-330a —
новый replay.rs+lib.rs.)

## Задача
1. `material.rs`:
   - `PbrMaterialParams` (или `PbrMaterial`): `base_color: [f32;4]`,
     `metallic: f32` [0,1], `roughness: f32` [min..=1], `emissive: [f32;3]`
     >=0 finite, `normal_scale`/`occlusion_strength` опционально; строгая
     валидация NaN/Inf/диапазонов; typed `MaterialError` (расширить
     аддитивно или новый `PbrMaterialError` с `Display`/`Error`).
   - `PbrMaterialParams::validate`, `to_parameters`/`apply_to(&mut
     MaterialDesc)` (записывает uniform-параметры `u_albedo` vec4,
     `u_metallic` float, `u_roughness` float, `u_emissive` vec3; имена
     согласованы с шейдером; без ломки существующих параметров), `Default`
     (разумный диэлектрик roughness ~0.5..0.6), `from_material_desc`?
     (опционально; валидировать если есть).
   - CPU-эталон BRDF для parity/тестов: `pbr_brdf(light_dir: [f32;3],
     view_dir: [f32;3], normal: [f32;3], base_color, metallic, roughness,
     light_color) -> Result<[f32;3], ...>` или функции
     `distribution_ggx(n_dot_h, roughness)`, `geometry_smith_schlick_ggx`,
     `fresnel_schlick(cos_theta, f0)`, `pbr_direct_light(...)`; f64-расчёт
     с финитной проверкой и клампами (n·l<=0 -> 0), детерминизм; тесты
     (F0 для dielectric/metal, energy/monotonicity, grazing Fresnel,
     roughness limits, zero light, NaN/Inf отказ).
2. `shader.rs`:
   - `standard_material_shader_pbr_lit(use_texture: bool) -> ShaderProgram`
     (GLSL 120): контракт стандартного lit-шейдера (attributes
     `a_position`,`a_uv`,`a_normal`; uniforms `u_projection`,`u_view`,
     `u_model`,`u_albedo`,`u_texture`/`u_use_texture` при textured,
     `u_light_dir`,`u_light_color`,`u_ambient`,`u_point_pos[16]`,
     `u_point_color[16]`, плюс `u_metallic`,`u_roughness`,`u_emissive`);
     во фрагменте Cook-Torrance GGX + Lambert diffuse + Fresnel Schlick +
     ambient/point lights (те же 16 точек/затухание как lit), нормаль
     `normalize(v_normal)` с safety fallback; без `pow` отрицательных
     оснований; детерминированная формула.
   - `standard_material_shader_pbr_lit_330(use_texture: bool)` — тот же
     контракт для GLSL 330 (`in`/`out`, `texture()`) если возможно/в
     рамках; иначе честно задокументируй только 120 и покрой тестами.
   - Функции reflection/`ShaderProgram` поля (name/hash/source) как у
     существующих; тесты: uniforms/attributes/name/hash уникальны,
     source содержит GGX/Fresnel/Schlick/металлик/roughness/emissive,
     нет запрещённых конструкций (`#version` корректный), shader_source_hash
     стабилен/детерминирован, отличия textured/untextured, валидация
     reflection через существующий API, PBR не меняет Lambert-шейдеры
     (их тесты зелёные).
3. Проверки: `cargo test --lib material::`, `cargo test --lib shader::`,
   `cargo check`, `rustfmt --edition 2021 src\material.rs src\shader.rs`,
   clippy по своим файлам при возможности; полные гейты не запускать.
   Zero-deps, MSRV 1.70, safe Rust, без unwrap/expect/TODO/новых allow.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (интеграция в Renderer/platform_gl
— следующая задача T-323b). Без коммитов/push.
