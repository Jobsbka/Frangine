# T-323c — REND-PBR-001c: скиннинговый PBR (LBS + DQ) в шейдерах/GL

Контекст: T-323a дал PBR-фрагмент/шейдеры (GLSL 120/330) для non-skinned
материалов; T-323b подключил `Material.pbr` в render/headless/platform_gl,
но `DrawSkinned` с PBR намеренно возвращает ошибку «not supported yet».
Нужно добавить PBR для скиннинга (LBS и DQ, 8 влияний/64 сустава, как
существующие skinned-шейдеры), сохранив все не-PBR пути.

## Файлы (только эти)
- `3tone/rust/src/shader.rs`
- `3tone/rust/src/platform_gl.rs`
- `3tone/rust/src/render.rs`
- `3tone/rust/src/headless.rs`
Без правок lib.rs (T-325b активен), editor (T-319a активен), других
rust/src, docs, git.

## Задача
1. `shader.rs`:
   - Добавить PBR-шейдеры для скиннинга, зеркаля существующие
     `standard_material_shader_skinned_lit(use_texture)` и
     `standard_material_shader_skinned_dq_lit(use_texture, version)`:
     `standard_material_shader_pbr_skinned_lit(use_texture)` (LBS,
     `u_bone[64]`, `a_joints/a_weights/a_joints2/a_weights2`, 8 влияний) и
     `standard_material_shader_pbr_skinned_dq_lit(use_texture, version)`
     (DQ real/dual palette, sign alignment/Study projection, тот же
     vertex-контракт); PBR fragment = Cook-Torrance GGX/Lambert/Fresnel/
     emissive/16 point lights + `u_view` (ОБЯЗАТЕЛЬНО объявить
     `uniform mat4 u_view;` во фрагменте — в non-skinned PBR это уже
     исправлено), uniforms `u_albedo/u_metallic/u_roughness/u_emissive/
     u_light_dir/u_light_color/u_ambient/u_point_pos[16]/u_point_color[16]/
     u_point_light_count`; имена/хэши уникальны, тесты reflection/validate
     (обязательные uniforms/attributes, PBR-формулы, Lambert/skinned
     non-PBR шейдеры не изменены).
2. `platform_gl.rs`:
   - Компилировать/кэшировать PBR skinned LBS и DQ программы (GLSL 120/330
     fallback как у существующих skinned; GLSL 120 для PBR skinned/DQ уже
     ok или 120+330). Учитывать ограничение uniform-компонент для палитры
     (как load_skinned_programs/load_skinned_dq_programs); при нехватке —
     честная ошибка pbr_skinned_error.
   - В DrawSkinned с `material.pbr.is_some()` выбирать PBR skinned/DQ
     программу по режиму скиннинга; выставлять PBR uniforms (metallic/
     roughness/emissive; albedo=base_color) и существующие палитру/свет/
     текстуру; при отсутствии PBR skinned программы — честная ошибка (не
     тихий Lambert). `DrawSkinned` с `pbr: None` — прежний путь без
     изменений. Убрать старую ошибку «not supported» для PBR skinned.
   - Pure-тесты валидации/выбора программ/контрактов.
3. `render.rs`/`headless.rs`: проверить/обновить валидацию Material.pbr для
   DrawSkinned (headless уже валидирует pbr в upload/draw); тесты
   скиннингового PBR draw/upload (валидный/невалидный pbr), старые тесты
   зелёные; документация контракта.
4. Проверки: `cargo test --lib shader::`, `render::`, `headless::`,
   `platform_gl::`, `material::`; `cargo check`; `rustfmt --edition 2021`
   по своим файлам; clippy по своим файлам; полные гейты не запускать.
   Без unwrap/expect/TODO/новых allow в production-коде; zero-deps;
   MSRV 1.70; safe Rust (unsafe только существующие FFI-блоки platform_gl).
   Если реальная GL-компиляция PBR skinned не проверяется unit-тестами —
   явно укажи в отчёте (владелец проверит живым GL).

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
