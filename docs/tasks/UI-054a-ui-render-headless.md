# UI-054a — `ui_render`: headless software-растеризатор `UiDrawList` (blend, scissor, атласы)

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 00:56 GMT+3. Возвращено: 2026-12-30 00:58
GMT+3. Длительность (факт): 2 мин.

## Результат приёмки
- `ui_render.rs`: `UiSurface` (RGBA8 straight, лимиты 4096/8 388 608 пикселей,
  clear/pixel/to_texture/from_rgba8), `UiRenderError: Display + Error + source
  + From<UiError/AssetError>`, `render_draw_list`/`render_to_texture`.
- Растеризация: полная валидация списка/атласов до записи (ошибка не мутирует
  surface), строгий порядок батчей, scissor с outward-округлением и
  пересечением с поверхностью, индексы-тройки с проверкой диапазона/конечности,
  пропуск вырожденных, нормализация winding, барицентрика в f64, pixel-center
  top-left правило без дыр/двойного покрытия.
- Blend: premultiplied float с переводом в straight RGBA8 на выходе
  (`out_rgb_premul = src_rgb*src_a + dst_rgb*dst_a*(1-src_a)`, `out_a = ...`,
  rgb = premul/out_a, квантование round после шага); Text/Sdf — alpha-coverage
  из атласа через bilinear+clamp (`rgb = vertex.rgb*texel.rgb`,
  `alpha = vertex.a*texel.a`), Rect игнорирует атлас/UV, отсутствие атласа
  для Text/Sdf -> `MissingAtlas`.
- 20 тестов `ui_render::` (clear/Rect/alpha 50%/порядок A,B,A/слияние соседних/
  top-left/scissor частичный/вне/вложенный/дробный/Text 2x2 и 4x4/bilinear/
  clamp/модуляция/missing atlas/Sdf/ошибки surface/limit/индексы/NaN/truncated
  indices/вырожденные/CW/Display/source/to_texture/детерминизм байт-в-байт);
  `cargo test --lib` — 411 passed; `cargo clippy --lib --tests -- -D warnings`
  — 0 ошибок.
- Принятые ограничения: квантование на каждом шаге blend (дрейф ±1 при
  многократных наложениях); лимит пикселей 8 388 608 (< 4096²); Sdf — alpha
  coverage без distance-field; опциональный `SoftwareUiRenderer` не добавлен.
- Дальше: UI-054b — GL-адаптер UI-батчей (native-проверка), UI-052
  `ui_immediate` для меню/HUD (DEMO-002).
Основание: `docs/tasks/UI-051-057-plan.md` (UI-054), ADR-012 (UI-батчи:
premultiplied alpha, scissor clip, порядок батчей, UiMaterial/атласы), UI-050
(`ui_core.rs` уже в main), UI-051 (`ui_text.rs`). Зависит от UI-050/UI-051.

## Цель
Новый zero-dependency модуль `3tone/rust/src/ui_render.rs`: **headless
software-рендерер** списка `UiDrawList` в RGBA8-поверхность (и `TextureAsset`)
с premultiplied alpha blending, scissor-клипом, выборкой глифовых атласов и
строгим сохранением порядка батчей. Это даёт визуальную проверку UI без
GPU/окна (headless-сцены, тесты, скриншоты, будущий GL-адаптер UI-054b).

## Объём (новый файл `3tone/rust/src/ui_render.rs` + одна строка
`pub mod ui_render;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `UiSurface { width: u32, height: u32, rgba8: Vec<u8> }` (row-major RGBA8,
     straight? — **хранить итоговый буфер straight-alpha RGBA8** для
     `TextureAsset`/PNG, но внутри blending — premultiplied; задокументируй
     преобразование; `new(width,height) -> Result<Self, UiRenderError>`
     (лимиты: width/height 1..=4096, pixels*4 checked, разумный лимит
     пикселей, например <= 16_777_216), `clear([u8;4])`, `width/height`,
     `rgba8()/into_rgba8()`, `to_texture() -> TextureAsset` (через
     `TextureAsset::new`, ошибки маппить), `pixel(x,y) -> Option<[u8;4]>`).
   - `UiRenderError` (`Display + Error + source`): `InvalidSurfaceSize`,
     `LimitExceeded { what, limit }`/эквивалент, `MissingAtlas(u32)`,
     `InvalidBatch`/`InvalidIndex`, `NonFiniteGeometry`, `InvalidClip`,
     `Texture(crate::assets::AssetError)`/`From`, `Ui(UiError)`/`From` — без
     паник, checked-арифметика.
   - `SoftwareUiRenderer` (или функции `render_draw_list(surface, list,
     atlases)` + метод `render_to_surface`): stateless/настраиваемый; основной
     API:
     `pub fn render_draw_list(surface: &mut UiSurface, list: &UiDrawList,
     atlases: &BTreeMap<u32, TextureAsset>) -> Result<(), UiRenderError>`;
     `pub fn render_to_texture(list: &UiDrawList, width: u32, height: u32,
     atlases: &BTreeMap<u32, TextureAsset>, clear: [u8;4]) ->
     Result<TextureAsset, UiRenderError>`; можно добавить `SoftwareUiRenderer`
     struct с `render(&mut self, surface, list, atlases)` (reuse surface).
2. **Семантика рендера (документировать в module docs)**:
   - Батчи обрабатываются **строго в порядке `list.batches`**; для каждого
     батча используется `batch.scissor` (физические пиксели, `ClipRect` из
     `ui_core`, пересечение с границами поверхности; если clip пустой —
     батч пропускается); пиксели вне scissor не изменяются.
   - Треугольники: индексы батча (`u32`) группами по 3; индексы обязаны быть
     в пределах `batch.vertices` (иначе `InvalidIndex`/`InvalidBatch`);
     вершины finite (иначе `NonFiniteGeometry`); вырожденные/нулевые по
     площади треугольники пропускаются.
   - Интерполяция атрибутов (цвет `Color`, `uv`) барицентрическая в f32/f64;
     покрытие пикселя по правилу top-left/центру пикселя (задокументируй:
     например, sample at pixel center (x+0.5, y+0.5), inclusive edges
     согласованно, без дыр/двойного покрытия; для прямоугольных квадов из
     `UiDrawList::rect` результат должен быть точным).
   - **Blending (premultiplied alpha)**: цвет вершины/текстуры считать
     straight RGBA в 0..=1 -> `src_a`, `src_rgb_premul = rgb * src_a`;
     результат `dst_rgb = src_rgb_premul + dst_rgb * (1 - src_a)`,
     `dst_a = src_a + dst_a * (1 - src_a)` (внутри хранить premultiplied
     float/или straight пересчитывать; итог в surface — straight RGBA8:
     `rgb_out = dst_rgb / dst_a` при `dst_a>0`, alpha = dst_a*255, округление
     документировать; проверить тестом 50% наложения на непрозрачный фон).
   - `UiShader`:
     * `Rect` — заливка цветом вершин (атлас не требуется; `uv` игнорируется
       или не влияет);
     * `Text` — цвет вершины * выборка атласа `batch.atlas_id`: использовать
       `TextureAsset` RGBA8 (белый RGB + coverage в alpha из `FontAtlas`,
       см. `font.rs`); `coverage = texel.a / 255`; итоговая alpha =
       vertex.a * coverage, rgb = vertex.rgb (или texel.rgb * vertex.rgb —
       задокументируй; для `FontAtlas` texel RGB=255, так что оба варианта
       совпадают); UV выборка — **bilinear** или **nearest**? выбери и
       задокументируй (для качества UI текста предпочтителен bilinear с
       clamp-to-edge по UV в `[0,1]`; проверь тестом на 2x2/известной
       текстуре); отсутствие атласа для Text -> `MissingAtlas(atlas_id)`;
     * `Sdf` — минимум: использовать атлас как `Text` (coverage по alpha),
       либо задокументированный fallback; без заглушек-паник; тест.
   - Лимиты/защита: большие surface/индексы/overflow -> типизированные
     ошибки; никаких паник на любых входах (включая `UiDrawList` с
     невалидными индексами/пустыми батчами/NaN-вершинами, `width=0`).
   - Производительность: без аллокаций в расчёте пикселя; допускается
     аллокация итогового буфера; rasterizer детерминирован (одинаковые входы
     -> одинаковый буфер).
3. **Тесты** (`#[cfg(test)]`, строгие):
   - пустой список -> clear-цвет; один непрозрачный Rect -> точные пиксели
     внутри/снаружи; 50% alpha поверх непрозрачного фона -> ожидаемая
     смесь (straight RGBA8 с допуском ±1); два перекрывающихся квада —
     верхний побеждает;
   - scissor: квад частично обрезан clip-регионом -> пиксели вне clip не
     изменились; вложенный clip/all-clip-вне-экрана -> без изменений;
     `scissor` за границами поверхности клипуется безопасно;
   - порядок батчей: A(red), B(blue), A(green) — итог в перекрытии
     соответствует порядку (сценарий из UI-050b); соседние квады одного
     цвета/атласа в одном батче;
   - Text/атлас: сгенерировать `TextureAsset` 2x2/4x4 с alpha-маской
     (например, белый 255 alpha в центре, 0 по краям), `Text`-квад с
     vertex color/alpha -> проверить coverage/blend и bilinear/nearest
     (согласно выбранной политике) в известных пикселях; отсутствующий
     атлас -> `MissingAtlas`; Rect без атласа работает;
   - Sdf fallback/атлас — тест;
   - ошибки: surface 0/слишком большой/overflow; индексы вне диапазона;
     NaN/Inf вершины; неверный ClipRect? (ClipRect уже валидирован
     ui_core; проверь границы/нулевой размер); `UiRenderError: Display +
     Error + source`; `to_texture`/round-trip размеров;
   - детерминизм (два рендера байт-в-байт равны); существующие
     `cargo test --lib` зелёные; `cargo clippy --lib --tests -- -D
     warnings` — 0 ошибок; без `#[allow]`/`unsafe`/зависимостей/`unwrap()`
     в библиотечном коде.
4. **Оформление**: doc-комментарии на английском; в module docs явно
   задокументировать: straight vs premultiplied, формулу blend, выборку
   UV/атласа (bilinear/nearest, clamp), правило покрытия пикселя, scissor,
   порядок батчей, лимиты. Файлы только `ui_render.rs` + строка в `lib.rs`;
   не трогай docs/CHANGELOG/README/другие модули. MSRV 1.70. Локально:
   rustfmt, `cargo test --lib ui_render::`, `cargo test --lib`, `cargo check`,
   `cargo clippy --lib --tests -- -D warnings`. Полные гейты не запускай.
   Отчёт по Agents.md с временем, соглашениями (blend/UV/edge rule) и
   рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `ui_render.rs`/
  `lib.rs`.
- Игнорирование порядка батчей/scissor/атласов, «рендер» только
  прямоугольников без треугольников/индексов, blending не premultiplied или
  без учёта alpha, паники на невалидных входах/нулевой поверхности.
- Тесты только на happy path; нет проверок alpha-смеси, clip, порядка,
  атласов, ошибок, детерминизма.

## Не-цели
- GL-адаптер UI-батчей в `platform_gl.rs`/`Renderer` (UI-054b, отдельно,
  с native-проверкой в конце смены); текстовый шейпинг (UI-051a уже есть);
  SDF-генерация/сглаживание beyond alpha coverage; UI-фронтенды (UI-052+).
