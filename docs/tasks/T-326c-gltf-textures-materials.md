# T-326c — INTERCHANGE-001c: glTF 2.0 textures/images/materials (PBR-поля)

Контекст: `gltf.rs` (T-326a/b) импортирует/экспортирует геометрию и
базовые материалы/primitive ranges (51 тест), но игнорирует `images`,
`textures`, `samplers` и PBR-текстурные поля материалов
(`pbrMetallicRoughness.metallicFactor/roughnessFactor/baseColorTexture/
metallicRoughnessTexture`, `normalTexture`, `occlusionTexture`,
`emissiveTexture`, `emissiveFactor`). Нужно расширить импорт/экспорт
текстур/материалов (zero-deps, лимиты, typed-ошибки, round-trip).

## Файлы (только этот)
- `3tone/rust/src/gltf.rs`
Без правок lib.rs, других rust/src, editor (T-319a clippy активен), docs, git.

## Задача
1. Модель/импорт:
   - `GltfImage`/`GltfTexture` (name/source/image index/sampler?,
     `TextureAsset` декодированный), `GltfTextureRef { texture: usize,
     tex_coord: Option<u32>, scale: Option<f32>, strength: Option<f32> }`
     (нормализованные ссылки на textures; индексы валидируются).
   - Расширить `GltfMaterial` аддитивно (новые `pub` поля с дефолтами):
     metallic_factor/roughness_factor (0..1), emissive_factor [f32;3],
     base_color_texture/normal_texture/occlusion_texture/emissive_texture/
     metallic_roughness_texture: Option<GltfTextureRef>; alphaCutoff?
     опционально; существующие name/base_color_factor/double_sided/
     alpha_mode сохранить.
   - Расширить `GltfAsset` аддитивно: `textures: Vec<GltfTexture>` (или
     images+textures) — проверить, что существующие тесты/создания
     `GltfAsset` в gltf.rs обновляются; внешние вызовы не ломать (если поля
     публичные — обновить все места в gltf.rs).
   - Парсинг `images`: `uri` data URI (`data:image/png;base64,...`) или
     внешний файл относительно .gltf (безопасный путь/base_dir loader с
     лимитами/path-safety, как buffers), или `bufferView` (из GLB/BIN
     буфера, mimeType проверяется); декодировать PNG/BMP/TGA через
     `crate::image::{decode_image/decode_png/...}` (лимиты размеров/
     пикселей/байт; неподдерживаемый формат/битые данные → typed
     unsupported/invalid image error); `samplers` можно игнорировать/
     сохранить wrap/filter summary (задокументируй).
   - `textures`: source image index валидируется; material texture refs
     (индексы textures, texCoord 0..=N лимит, positive scale/strength)
     валидируются; неизвестные/лишние поля — по существующему строгому
     стилю? (glTF обычно расширяемый; можно игнорировать неизвестные, но
     типы/диапазоны обязательны — зафиксируй контракт и покрыт тестами).
   - Экспорт: если `GltfAsset.textures` не пуст — уметь записать
     `images` (PNG data URI или bufferView? выбери embedded PNG data URI
     для .gltf и BIN/bufferView для .glb или задокументируй ограничение),
     `textures` и PBR texture refs/факторы в материалы; round-trip
     import→export→import сохраняет текстуры (TextureAsset dims/pixels) и
     факторы; если текстуры не экспортируются — честная typed-ошибка или
     явное задокументированное ограничение (лучше поддержать embedded PNG).
2. Лимиты/ошибки: размер изображения/пиксели/количество текстур/материалов/
   ссылок; NaN/Inf факторы; невалидные индексы; битый PNG/base64/URI;
   path traversal; JSON/OGON как раньше. Без unwrap/expect/panic/TODO/
   новых allow; zero-deps; MSRV 1.70; safe Rust.
3. Тесты (в gltf.rs): сгенерировать PNG в тесте через `image::encode_png`
   (небольшой 2×2), встроить data URI/base64 в .gltf и bufferView в .glb;
   импорт: textures/materials/факторы/refs/texCoord; round-trip export→
   import для .gltf/.glb с текстурами и без; ошибки (невалидный image
   index/texture index, битый PNG/base64, слишком большой image/лимиты,
   path traversal, NaN факторы, negative scale/strength); детерминизм;
   существующие 51 тест зелёные.
4. Проверки: `cargo test --lib gltf::`, `cargo test --lib image::`,
   `cargo check`, `rustfmt --edition 2021 src\gltf.rs`, clippy по gltf.rs;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
