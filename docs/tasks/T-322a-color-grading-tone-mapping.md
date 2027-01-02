# T-322a — LIGHT-001a: Tone mapping + color grading core (OGON) и CPU-применение в render.rs

Контекст: CJM-скоркарта (`docs/ROLES_CJM_GAPS.md`): Lighting/Cinematic — слабая
стадия; zero-soft-vendor — только собственная система. Есть HDR-кодек
(`image.rs`, T-326i) и PBR-рендер, нет общей модели тонмаппинга/цветокоррекции
(exposure, tone map, contrast/saturation/temperature/tint, vignette) с
OGON-сериализацией и CPU-применением для headless/превью/скриншотов. Нужно
production-ядро в `render.rs` (zero-deps, лимиты, typed-ошибки, детерминизм,
тесты).

## Файлы (только этот)
- `3tone/rust/src/render.rs`
Без правок lib.rs/других rust/src (game.rs — T-321a; particles.rs — T-333a;
ai.rs — T-324e; physics.rs — T-325f; gltf.rs — T-326h; material_graph.rs+
lib.rs — T-338b4; audio_graph.rs — T-320g; examples/editor/* — T-327b/T-325d/
T-338c4), docs, git.

## Задача
1. Изучить `render.rs` (Camera/Renderable/RenderLighting/PbrMaterialParams/
   Material/ошибки/OGON? тесты) и `ogon.rs`, `image.rs` (HDR/тонмаппинг
   контракты — не дублировать код без нужды).
2. Добавить в `render.rs` аддитивно (typed `ColorGradeError` или расширение
   с `Display`/`Error`; не ломать существующий API/тесты):
   - `ToneMapOperator` / `ToneMapping` (минимум: `None`/Linear clamp,
     `Reinhard`, `AcesFitted`, `Neutral`, опционально `Filmic`), и
     `ColorGradeSettings`:
     - `exposure_ev` (finite, разумный диапазон напр. -10..=10),
     - `tone_map`, `gamma` (finite, напр. 0.1..=4.0; учитывать sRGB OETF?
       выбери/задокументируй: линейный→sRGB или gamma),
     - `contrast` (0..=2), `saturation` (0..=2), `temperature` (-1..=1),
       `tint` (-1..=1) или `temperature_k`/RGB gain — задокументируй,
     - `vignette` (0..=1) + `vignette_inner/outer`? минимально intensity,
     - `white_point`/`lut`? не обязательно.
     `Default` (нейтральные значения), `validate()` (finite/диапазоны/
     лимиты), `apply_linear_rgb(&self, rgb: [f32;3], uv: Option<[f32;2]>) ->
     Result<[f32;3], ColorGradeError>` (линейный вход → tonemap+grade+
     vignette+sRGB? зафиксируй контракт: возвращает sRGB-encoded 0..=1 или
     linear? Лучше два метода: `grade_linear` (до tonemap, linear) и
     `tonemap_to_srgb`/`apply_to_srgb_u8` — чётко задокументируй).
   - CPU-применение буферов:
     - `apply_to_hdr_rgba(&self, pixels: &[[f32;4]], width, height) ->
       Result<Vec<[u8;4]>, ColorGradeError>` (HDR linear → tone map + grade +
       sRGB u8; проверки размеров/лимита пикселей/NaN/Inf входных
       компонентов — clamp/ошибка, задокументируй; альфа сохраняется/
       clamp 0..=1);
     - `apply_to_rgba8(&self, pixels: &[[u8;4]], width, height)` для LDR
       (sRGB→linear→grade→tonemap→sRGB; лимит пикселей/размеров, overflow
       width*height checked); детерминизм (одинаковый вход → одинаковые
       байты).
     - опционально `apply_to_image_asset` с `image::TextureAsset` (RGBA8) если
       просто/не ломает типы.
   - OGON-кодек `ColorGradeSettings`: `to_ogon_string/from_ogon_string` (+
     document версии), формат `"3tone.render.color_grade"`, schema 1,
     canonical/детерминизм, round-trip всех полей/операторов, JSON reject,
     строгий разбор (один узел, обязательные поля, unknown/missing/
     дубликаты/битые типы/NaN/Inf/переполнения/неизвестный оператор/лимиты
     размера строки и чисел → typed ошибка), валидация после импорта.
3. Тесты: дефолт/validate границы; каждый tone map (Reinhard/ACES/Neutral/
   Linear): 0→0, монотонность, >1 сжимается в <=1, finite; экспозиция
   (EV ±), контраст/насыщенность/температура/тинт/виньетка меняют пиксель
   ожидаемо (центр vs угол, серый остаётся серым при saturation=0, и т.п.);
   apply_to_hdr_rgba/apply_to_rgba8 размеры/overflow/лимиты/NaN/Inf/alpha/
   детерминизм; полный чёрный/белый/серый; OGON round-trip/canonical/JSON
   reject/битые/лимиты/невалидные значения; существующие тесты render
   зелёные. Без unwrap/expect/panic/TODO/новых allow в production-коде;
   zero-deps; MSRV 1.70; safe Rust.
4. Проверки: `cargo test --lib render::`, `cargo check`, `rustfmt --edition
   2021 src\render.rs`, clippy по render.rs; полные гейты не запускать. Если
   общий crate временно ломается чужими WIP-файлами — проверь модуль
   изолированно (как другие агенты) и сообщи в отчёте.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (GL post-process шейдер/UI — позже).
Без коммитов/push.
