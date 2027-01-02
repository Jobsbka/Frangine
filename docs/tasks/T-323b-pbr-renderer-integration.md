# T-323b — REND-PBR-001b: интеграция PBR в Renderer/headless/platform_gl

Контекст: T-323a добавил `PbrMaterialParams` + CPU BRDF в `material.rs` и
шейдеры `standard_material_shader_pbr_lit` / `..._lit_330` в `shader.rs`
(uniforms `u_albedo`, `u_metallic`, `u_roughness`, `u_emissive`, плюс
стандартные light/point/month uniforms). Сейчас `render::Material` хранит
только `albedo`+`texture`; `platform_gl` рисует Lambert lit-шейдером.
Нужно аддитивно подключить PBR-материалы к существующему конвейеру.

## Файлы (только эти)
- `3tone/rust/src/render.rs`
- `3tone/rust/src/platform_gl.rs`
- `3tone/rust/src/headless.rs`
(при необходимости минимально `3tone/rust/src/material.rs` — только
docs/helper, без ломки API T-323a)
Без правок других rust/src, editor (T-319a активен), docs, git.

## Задача
1. `render.rs`:
   - аддитивно расширить `Material`: `pub pbr: Option<PbrMaterialParams>`
     (PbrMaterialParams Copy; `Material` остаётся Copy); `Material::new`/
     `with_texture` ставят `None`; новые конструкторы/билдеры:
     `Material::pbr(params: PbrMaterialParams) -> Result<Self, String>`
     (albedo = params.base_color, валидация через params.validate()),
     `Material::with_pbr_texture(params, texture)`,
     `Material::with_pbr(mut self, params) -> Result<Self, String>` (для
     цепочки с with_texture); валидация finite/диапазонов (typed строковые
     ошибки как существующий стиль render.rs).
   - Проверить, что существующие конструкторы/тесты не ломаются (поле
     `pbr: None`).
2. `headless.rs`:
   - `upload_material`: валидировать `material.pbr` (если Some) через
     `validate()` до вставки; ошибка транзакционна (материал не
     регистрируется) и содержит контекст; `update_material`/повторный
     upload обрабатывает pbr так же; записанный/возвращаемый Material
     сохраняет pbr (Copy); тесты: upload с валидным/невалидным pbr
     (NaN/металлик>1/roughness<0.04/отрицательный emissive), draw с pbr
     material, существующие тесты headless зелёные.
3. `platform_gl.rs`:
   - Скомпилировать/кэшировать PBR lit-программы (`standard_material_shader_pbr_lit(false/true)`)
     при инициализации (аналогично существующим lit-программам, GLSL 120;
     при желании 330 fallback — как устроены существующие программы).
     Добавить структуру/локации uniform'ов (`u_albedo`, `u_metallic`,
     `u_roughness`, `u_emissive`, `u_light_dir`, `u_light_color`,
     `u_ambient`, `u_point_pos/color`/count — по фактическому контракту
     T-323a шейдера, проверить reflection/исходник). Если PBR-программа не
     скомпилировалась — сохранить typed причину; для материалов с pbr Some
     возвращать ошибку при загрузке/отрисовке честно (не тихо рисовать
     Lambert); для pbr None путь полностью прежний (Lambert), все
     существующие тесты platform_gl и `native-render-check` зелёные.
   - В `submit`/`draw_indexed_shader` (для non-skinned DrawIndexed; skinned
     PBR можно честно оставить на потом/T-323c с ошибкой или fallback —
     задокументируй) выбирать PBR-программу, когда `material.pbr.is_some()`;
     устанавливать uniform'ы PBR из `PbrMaterialParams` (albedo/metallic/
     roughness/emissive; текстура/use_texture как у lit); свет/камера — по
     существующей логике (view/projection/model/light uniforms); проверить
     соответствие имён шейдеру T-323a; тесты pure/reflection/validation
     (без реального GL-контекста, где возможно; если есть fake GL в
     тестах — использовать), плюс убедиться, что старый Lambert путь и
     `native-render-check` не изменились.
   - Без unwrap/expect/TODO/новых allow в production-коде; zero-deps;
     MSRV 1.70; safe Rust (`unsafe` только существующие FFI-блоки в
     platform_gl.rs).
4. Проверки: `cargo test --lib material::`, `shader::`, `render::`,
   `headless::`, `platform_gl::`; `cargo check`; `rustfmt --edition 2021`
   по своим файлам; clippy по своим файлам при возможности; полные гейты
   не запускать. Если реальная GL-компиляция PBR шейдера не проверяется в
   unit-тестах — явно укажи в отчёте, что нужно проверить
   `native-render-check`/GL.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
