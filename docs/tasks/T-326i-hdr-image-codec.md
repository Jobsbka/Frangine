# T-326i — IMAGE-001: Radiance HDR (.hdr RGBE) decode/encode в image.rs

Контекст: CJM-карта (`docs/ROLES_CJM_GAPS.md`): для Lighting/Cinematic/
Material/Multimedia команд нужны HDR-текстуры; `image.rs` умеет PNG/BMP/TGA
(RGBA8), нет HDR/EXR. Радиантный HDR (RGBE) — компактный стандарт HDRI без
внешних зависимостей; EXR/форматы — отдельные задачи. Нужен production
кодек в `image.rs` (zero-deps, лимиты, typed-ошибки, тесты).

## Файлы (только этот)
- `3tone/rust/src/image.rs`
Без правок lib.rs/других rust/src (editor — T-327b; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; audio_nodes/dsp —
T-320e; navgrid.rs — T-324f; material.rs — T-318d; gltf.rs — T-326h;
pack.rs/main.rs готовы), docs, git.

## Задача
1. В `image.rs` аддитивно (typed `HdrError` или расширение ImageError с
   Display/Error; не ломать PNG/BMP/TGA API):
   - `HdrImage { width: u32, height: u32, pixels: Vec<[f32; 3]> (linear RGB,
     finite, >=0? допускать HDR любые finite/clamp?) }` или компактный
     RGBE-тип; лимиты width/height/pixels/bytes (напр. max 16384×16384/
     64M pixels/лимит памяти? разумные константы).
   - `decode_hdr(bytes: &[u8]) -> Result<HdrImage, HdrError>`:
     заголовок `#?RADIANCE`/`#?RGBE`, строки формата (`FORMAT=32-bit_rle_rgbe`
     обязательно; rejection 32-bit_rle_xyze/unsupported), пустая строка,
     resolution line `-Y H +X W` (поддержать стандартную ориентацию; +Y/-X
     варианты — либо корректная flip/ошибка UnsupportedOrientation;
     задокументируй), RLE scanlines (new RLE `2 2 hi lo`, литералы/run
     length, 4 компонента R/G/B/E, проверка длины/переполнений/обрыва),
     flat/old RLE fallback (если new RLE не используется — корректный
     разбор без паники), RGBE→float (ldexp/255 * 2^(e-128)), E=0 → 0;
     NaN/Inf/overflow (очень большой exponent) — clamp/typed ошибка;
     limits/truncated/trailing?/invalid header → typed ошибки.
   - `encode_hdr(image: &HdrImage) -> Result<Vec<u8>, HdrError>` /
     `save_hdr(path, image)`: детерминированный RGBE (плоский или RLE —
     выбери; можно flat для простоты, валидный Radiance HDR), header
     `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y H +X W\n`, конвертация
     linear RGB→RGBE (max component, mantissa/exponent rounding/clamp
     0..255), проверки finite/лимиты; round-trip decode(encode(x)) в
     допуске (RGBE квантование ~1/256 относительной точности).
   - Опционально `HdrImage::to_ldr_texture(exposure, gamma?)`? не
     обязательно; `decode_hdr_to_rgba8` (тонемаппинг/экспозиция) — если
     просто, полезно для preview; задокументируй формулу/clamp.
   - Тесты: flat HDR decode, RLE new-format decode (runs/literals/cross
     scanline), orientation -Y +X, header comments/blank lines, old RLE
     fallback, RGBE→linear значения (1.0/2.0/0.5/0/very large), encode
     header/размер/детерминизм, round-trip допуск (включая HDR>1 и
     subnormal/0), ошибки: bad magic/format/resolution/negative/dim 0/
     too large/truncated/overflow run/RLE length mismatch/NaN/Inf input/
     limit; существующие PNG/BMP/TGA тесты зелёные.
2. Проверки: `cargo test --lib image::`, `cargo check`, `rustfmt --edition
   2021 src\image.rs`, clippy по image.rs; полные гейты не запускать.
   Zero-deps, MSRV 1.70, safe Rust, без unwrap/expect/TODO/новых allow в
   production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (EXR/JPEG/16-bit PNG — отдельно).
Без коммитов/push.
