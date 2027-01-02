# T-338b2 — GA-DCC-002b: UV-растеризация / процедурное запекание текстур

Контекст: T-338a1/b1 сделали `ga_dcc.rs` (DccDocument, OGON, UV-проекции
planar/box/cylindrical/spherical, упаковка UV-ректов); T-338b (GA-DCC) —
свой текстуринг без внешних DCC. Нужно production-ядро запекания
процедурных текстур в UV-атлас (zero-deps, детерминизм, лимиты, typed-
ошибки, TextureAsset/PNG). Новый модуль `dcc_bake.rs` + lib.rs (lib.rs
свободен).

## Файлы (только эти)
- `3tone/rust/src/dcc_bake.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod dcc_bake;`)
Без правок editor (T-318b занят), других rust/src, docs, git.

## Задача
1. `dcc_bake.rs`:
   - Типы: `BakeSize { width: u32, height: u32 }`/лимиты (макс. 4096×4096,
     max_pixels, min 1), `BakeSource` (enum детерминированных процедурных
     источников без замыканий: `Constant([f32;4])`, `Checker { cell_px:
     u32, color_a: [f32;4], color_b: [f32;4] }`, `GradientU { left, right }`,
     `GradientV`, `FacePalette { colors: Vec<[f32;4]> }` — цвет по
     `MeshFace::material_index()` с fallback/wrap или ошибкой?;
     `RidgedNoise`/`Noise`? опционально), `BakeOptions { size, source,
     background: [f32;4], padding_px: u32, flip_v: bool? }`;
     `BakedTexture { texture: TextureAsset, filled_pixels, covered_triangles,
     skipped_degenerate, bounds? }`; `DccBakeError` (`Display`/`Error`:
     InvalidSize/LimitExceeded/NonFinite/InvalidUv/MissingUv/InvalidSource/
     Image(...)/Degenerate?...).
   - `bake_uv_atlas(doc: &DccDocument, options: &BakeOptions) ->
     Result<BakedTexture, DccBakeError>`:
     - пройти все грани `EditableMesh` (triangulation fan как `to_mesh_asset`),
       получить UV вершин; проверить finite/лимиты; UV вне [0,1] —
       clamp/wrap? задокументируй (например clamp с подсчётом/ошибка по
       опции); вырожденные UV-треугольники (нулевая площадь) — пропустить
       со счётчиком.
     - растеризация треугольников в RGBA8 буфер `width*height` с
       top-left/центроидным правилом без дыр/двойного покрытия (или
       детерминированный barycentric-тест inclusive; edge tie-break
       зафиксируй), вычисление UV в каждом пикселе/центре, цвет из
       `BakeSource` (clamp 0..1, конечный, альфа), запись/смешивание
       (перекрытия детерминированно: последний по порядку треугольника
       или max alpha? закрепи и покрой тестом); background заполняет
       пустые пиксели.
     - padding/dilation: расширить покрытые пиксели на `padding_px` без
       залезания на занятые (BFS/копирование ближайшего цвета,
       детерминированный порядок) — уменьшает швы; лимит padding (<=
       min(width,height)/4).
     - вернуть `TextureAsset::new(width, height, rgba8)` через
       `crate::image::TextureAsset` (валидировать API) + отчёт; helper
       `bake_uv_atlas_png(...)`/`write_png` опционально (через image::save_png).
   - Тесты: plane/box (UV-проекции из ga_dcc T-338b1) с Checker/Constant/
     GradientU/FacePalette — проверить конкретные пиксели в квадрантах/
     центрах треугольников, фон/padding, flip/UV orientation; два
     треугольника (fan) без дыр; вырожденный треугольник пропущен;
     перекрытие UV детерминировано; повторный вызов байт-идентичен;
     лимиты размеров/пикселей/padding/огромный документ; ошибки NaN/Inf
     цвета/UV/невалидный size/пустой mesh (валидная фоновая текстура или
     ошибка — задокументируй); PNG encode/decode round-trip (через
     image::encode_png/save_png в temp с cleanup, если делаем helper).
     Без unwrap/expect/panic/TODO/новых allow; zero-deps; MSRV 1.70; safe
     Rust.
2. Проверки: `cargo test --lib dcc_bake::`, `cargo test --lib ga_dcc::`,
   `cargo check`, `rustfmt --edition 2021 src\dcc_bake.rs src\lib.rs`,
   clippy по своим файлам при возможности; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
