# T-326k — IMAGE-002: OpenEXR scanline-кодек (NONE/RLE, HALF/FLOAT) в image.rs

Контекст: production HDR/VFX-пайплайну нужен OpenEXR (не только Radiance HDR
RGBE T-326i). Zero-deps: реализовать собственный EXR scanline-декодер/энкодер
(без внешних crates) в `image.rs` с typed ошибками/лимитами/тестами.
Поддержать最起码 реальные файлы: single-part scanline, compression NONE (0)
и RLE (1), каналы R/G/B (и A опционально) types HALF (1) / FLOAT (2),
channel order/offset в заголовке; ZIP/PIZ/DWAA/DEEP/tiled/multi-part —
typed Unsupported (задокументируй). Encode — детерминированный EXR
(compression NONE или RLE, HALF или FLOAT на выбор/параметр) + round-trip
с decode (допуск HALF). Zero-deps, MSRV 1.70, safe Rust, лимиты, без
unwrap/expect/panic/TODO/новых allow.

## Файлы (только этот)
- `3tone/rust/src/image.rs`
Без правок других rust/src (shader.rs/platform_gl.rs/headless.rs/render.rs —
T-333b; gltf.rs/assets.rs — T-326j; physics.rs — T-325f; material_graph.rs
готов; cuda_particles.rs+lib.rs — T-333c; audio*/platform_wasapi/main.rs —
T-320i готов; cuda_grade.rs готов; examples/editor/*), docs, git.

## Задача
1. Изучить `image.rs` (`HdrImage`/`HdrError`/RGBE HDR T-326i, лимиты
   пикселей/байтов, `TextureAsset`, стиль ошибок/тестов), спецификацию
   OpenEXR (magic 0x76 0x2F 0x31 0x01, version=2, header attributes
   name\0 type\0 size u32 data, end-of-header 0x00, channels list
   (name\0 pixel_type i32 pLinear u8 reserved[3] x_sampling i32 y_sampling
   i32), compression u8, dataWindow/displayWindow box2i (xMin,yMin,xMax,yMax),
   lineOrder, pixelAspectRatio, screenWindowCenter/Width; offset table u64
   per chunk/scanline-block; scanline block: y i32, data size i32, data;
   scanline order — channels in header order; для RLE: сначала predictor
   (delta от предыдущего байта, для планарных данных? изучи/реализуй по
   спецификации OpenEXR RLE: reorder? OpenEXR RLE применяет
   `reorder` только для ZIP? В impl OpenEXR RLE сжимает половину/канал
   после predictor+reorder как в ZIP; проверь точную спецификацию и
   задокументируй; если RLE рискован — минимум NONE + RLE по факту
   спецификации; ZIP → Unsupported).
2. API (аддитивно, с `ExrError` Display/Error или расширением HdrError):
   - `decode_exr(bytes: &[u8]) -> Result<ExrImage/HdrImage, ExrError>`:
     вернуть `HdrImage` (RGB linear, alpha теряется? если A есть — можно
     `ExrImage { width,height, pixels: Vec<[f32;4]> }` или HdrImage+alpha;
     выбери тип, задокументируй; минимум RGB из R/G/B в linear f32);
     валидация magic/version/header attributes (обязательные dataWindow/
     channels/compression; unknown attrs skip by size; duplicate/overflow/
     bad types → ошибка), dataWindow >0 размеры и лимиты (как HdrImage:
     <=16384 сторона, <=16M пикселей, input limit), channel types HALF/FLOAT,
     channel names R/G/B(/A) case, отсутствие R/G/B → ошибка; offset table
     bounds/overflow; scanline y range; chunk data size bounds; HALF→f32
     (конвертация half-to-float точная, включая subnormal/Inf/NaN → ошибка
     NonFiniteValue или clamp? лучше typed ошибка на NaN/Inf? решение
     задокументируй: EXR допускает inf/nan; для HdrImage (finite>=0)
     reject NonFinite/negative? HdrImage требует finite >=0; отрицательные
     EXR значения возможны для negative lights; либо clamp 0.. или error —
     выбери и задокументируй; для production лучше `ExrImage` хранит любые
     finite f32 (включая отрицательные), а `to_hdr_image()` валидирует
     >=0; HdrImage API не ломать).
   - `encode_exr(width,height, pixels: &[[f32;4]]/HdrImage, options?)`:
     `ExrCompression` (None/Rle), `ExrPixelType` (Half/Float) — выбери
     простой API `encode_exr(&HdrImage) -> Result<Vec<u8>, ExrError>` (HALF
     по умолчанию/ или FLOAT?) + `encode_exr_with_options`; детерминированный
     вывод: валидные EXR заголовок/attributes/channels/dataWindow/offset
     table/scanlines; half-encoding round-to-nearest/overflow clamp to
     max finite / inf? (NaN/Inf input → ошибка NonFiniteValue); RLE encoder
     (если реализован) должен корректно сжимать/декодироваться; аккуратно
     с байтовым порядком little-endian.
   - `save_exr/load_exr` файловые helpers (лимит размера, ошибки IO) по
     образцу HDR; `decode_exr_to_rgba8(exposure)`? опционально (через
     HdrImage::to_ldr_texture).
3. Тесты: encode→decode round-trip NONE HALF/FLOAT (допуск half; RGB/A;
   значения 0/1/0.5/HDR>1/subnormal/очень большие; отрицательные для
   ExrImage/FLOAT если поддерживаешь); ручные минимальные EXR-байты
   (header/offset/scanline) decode; RLE decode (runs/literals + predictor)
   и encode round-trip; dataWindow non-zero origin? (если поддерживаешь —
   тест; иначе Unsupported); ошибки: bad magic/version/compression
   (ZIP/PIZ/DWAA → Unsupported), нет R/G/B, битые атрибуты/размеры/
   overflow/offset/truncated/chunk size/dataWindow 0/negative/too large/
   limit/NaN/Inf; save/load/cleanup temp; существующие 37 тестов image
   зелёные. rustfmt/clippy/MSRV 1.70; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (ZIP/PIZ/tiled/multipart —
следующие задачи). Без коммитов/push.
