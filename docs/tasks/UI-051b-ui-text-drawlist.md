# UI-051b — Текст в `UiDrawList`: `ShapedText` → Text-квады + атлас в `TextureRequests`

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 01:07 GMT+3. Возвращено: 2026-12-30 01:09
GMT+3. Длительность (факт): 2 мин.

## Результат приёмки
- `ui_text.rs`: `DEFAULT_TEXT_ATLAS_ID = 1`, `UiTextError::{InvalidOrigin,
  AtlasConflict{atlas_id}, Ui(UiError)}` (+From/source/Display),
  `push_shaped_text` (валидация ppp `MIN..=MAX_DPI_SCALE`/origin;
  пустой текст — 0 без запроса; Text-квады `(origin+rect)*ppp`, UV/цвет из
  TextQuad, индексы [0,1,2,0,2,3], `UiDrawList::push_quad`; атлас
  `TextureRequest` Rgba8 с дедупликацией и точной проверкой конфликта
  формата/размера/данных; атомарный preflight бюджетов до мутаций),
  `shape_and_draw_text`, `draw_text` (BasicTextShaper, ppp=request.dpi_scale).
- 21 тест `ui_text::` (AV ppp 1/2, вершины/UV/цвета/индексы/батч/TextureRequest,
  повтор без дубля, конфликты размера/данных/формата без мутаций, пустой текст,
  порядок Text A/Text B/Text A и Rect→Text→Rect, ошибки ppp/origin/overflow/
  UV/TooManyQuads/лимиты Batches/Textures/VerticesPerBatch с атомарностью,
  обёртки, end-to-end `ui_render::render_draw_list` с пикселями текста и
  детерминизмом); `cargo test --lib` — 441 passed; `cargo clippy --lib
  --tests -- -D warnings` — 0 ошибок.
- Принятые соглашения/риски: metadata-only TextureRequest с тем же atlas_id
  считается конфликтом; preflight дублирует проверки `UiDrawList`/`Textures`
  (при изменении их лимитов синхронизировать; покрыто тестами).
Основание: UI-051a (`ui_text.rs` — `ShapedText`/`TextQuad`/`TextShaper`),
UI-050 (`ui_core.rs` — `UiDrawList`/`UiQuad`/`UiShader::Text`/`TextureRequests`),
UI-054a (`ui_render.rs` — headless рендер текста по alpha-атласу). Зависит от
UI-050/UI-051a/UI-054a (все в main). Нужно для подписей меню/кнопок DEMO-002.

## Цель
Связать `ui_text` и `ui_core::UiDrawList`: `ShapedText` (глифовые квады +
`FontAtlas`) → Text-батчи в `UiDrawList` (UV/цвет/DPI/origin) и запись
атласа в `UiDrawList::textures` (`TextureFormat::Rgba8`), чтобы headless
`ui_render` и будущий GL-адаптер UI-054b рисовали реальный текст без ручных
текстурных квадов. Файлы: `3tone/rust/src/ui_text.rs` (+ при необходимости
минимальные `impl From<UiError>`/импорты в `ui_render.rs` не нужны; другие
файлы не трогать).

## Объём (`ui_text.rs`)
1. **Константа**: `pub const DEFAULT_TEXT_ATLAS_ID: u32 = 1;` (0 зарезервирован
   для `UiShader::Rect`/solid в `ui_immediate`; задокументируй).
2. **Ошибки**: расширить `UiTextError` вариантами `Ui(UiError)` (или
   эквивалент; `From<UiError>`, `source()`), `AtlasConflict { atlas_id: u32 }`
   (если в `TextureRequests` уже есть запрос с тем же `atlas_id`, но другими
   размерами/форматом/данными) и при необходимости `InvalidOrigin` (или
   использовать `InvalidGeometry` для NaN/Inf origin/ppp). Display/source —
   корректно, без паник.
3. **API**:
   - `pub fn push_shaped_text(list: &mut UiDrawList, shaped: &ShapedText,
     atlas_id: u32, origin: [f32; 2], pixels_per_point: f32) -> Result<usize,
     UiTextError>`:
     * валидация: `pixels_per_point` finite `>0` (разумный диапазон, например
       `0.25..=8.0` как в UI-051a, или общий `>0` — задокументируй; лучше
       `MIN_DPI_SCALE..=MAX_DPI_SCALE`), `origin` finite; иначе ошибка;
     * **атлас**: если `list.textures().get(atlas_id)` отсутствует — добавить
       `TextureRequest` с `TextureFormat::Rgba8`, `width=shaped.atlas.width`,
       `height=shaped.atlas.height`, `data=shaped.atlas.texture.rgba8.clone()`
       через `list.textures_mut().texture(...)` (ошибки `UiError` маппить);
       если уже есть — проверить совпадение формата/размеров/данных: при
       конфликте -> `AtlasConflict { atlas_id }` без частичных изменений
       (валидируй/проверь конфликт до добавления квадов); при совпадении
       (повторное использование того же атласа/шрифта) — не дублировать
       запрос; если `shaped.quads.is_empty()` — можно не добавлять запрос
       (реши и задокументируй; предпочтительно не добавлять лишний атлас для
       пустого текста, вернуть 0);
     * **квады**: для каждого `TextQuad` из `shaped.quads`:
       физические координаты вершин с учётом DPI и origin:
       `x0 = (origin[0] + rect[0]) * ppp`, `y0 = (origin[1] + rect[1]) * ppp`,
       `x1 = (origin[0] + rect[0] + rect[2]) * ppp`,
       `y1 = (origin[1] + rect[1] + rect[3]) * ppp`;
       проверить finite/переполнение (ошибка `InvalidGeometry`);
       `UiVertex` TL/TR/BR/BL: позиции `(x0,y0),(x1,y0),(x1,y1),(x0,y1)`,
       UV `(u0,v0),(u1,v0),(u1,v1),(u0,v1)` из `quad.uv`, цвет
       `Color::from_rgba8(quad.color)` (посмотри API `Color` в `ui_core.rs`;
       если конструктора нет — создать через публичные поля/метод; не менять
       `ui_core.rs`), flags 0; `UiQuad::new(atlas_id, UiShader::Text,
       vertices, [0,1,2,0,2,3])`; `list.push_quad(quad)?` (ошибки `UiError`
       маппить, лимиты/порядок батчей — как в `ui_core`);
       вернуть количество добавленных квадов;
     * порядок квадов = порядок `shaped.quads`; детерминизм; при ошибке
       (конфликт атласа/overflow/лимит) не оставлять частичных изменений в
       `list` (валидируй всё до мутаций или откатывай атомарно — задокументируй
       и протестируй: например, конфликт атласа проверяется до push;
       overflow/лимиты `push_quad` могут добавить часть квадов — для
       строгой атомарности проверь все координаты до первого push_quad;
       лимиты `UiDrawList` проверяются в push_quad; допустимо проверить
       `list.validate`/лимиты заранее или использовать временный список и
       слить; главное — ошибка не должна оставлять半-батч).
   - `pub fn shape_and_draw_text(font: &Font, request: &TextShapeRequest<'_>,
     shaper: &dyn TextShaper, list: &mut UiDrawList, atlas_id: u32,
     origin: [f32; 2], pixels_per_point: f32) -> Result<ShapedText,
     UiTextError>` (или без shaper — BasicTextShaper; удобно для DEMO-002):
     шейпит через `TextShaper::shape`, затем `push_shaped_text`; возвращает
     `ShapedText` (метрики/квады) или ошибку; если push не удался — вернуть
     ошибку; `list` не должен оставаться частично изменённым (см. выше).
   - Convenience: `pub fn draw_text(font: &Font, text: &str, font_size: f32,
     max_width: Option<f32>, dpi_scale: f32, color: [u8; 4], atlas_max_width:
     u32, list: &mut UiDrawList, origin: [f32; 2]) -> Result<ShapedText,
     UiTextError>` (опционально; использует BasicTextShaper + `pixels_per_point
     = dpi_scale`? — лучше явные параметры, не путай: `origin` в логических
     px, `dpi_scale` задаёт и растр, и `pixels_per_point`; задокументируй).
4. **Тесты** (`#[cfg(test)]` в `ui_text.rs`; синтетический TTF с `kern` из
   `font::test_support`, уже используется):
   - `push_shaped_text` для `"AV"`: 2 Text-квада в `UiDrawList` (`UiShader::Text`,
     atlas_id=1, 1 батч), вершины/UV соответствуют `ShapedText` с учётом
     origin и ppp (ppp=1 и ppp=2 — координаты в 2 раза больше), цвета
     `Color` совпадают с `[u8;4]`, индексы [0,1,2,0,2,3] локальные -> в
     батче 0..3; `list.validate()` ok; texture request один (`Rgba8`,
     размеры/данные = `shaped.atlas.texture.rgba8`);
   - повторный вызов с тем же атласом не дублирует request; конфликт
     (тот же atlas_id с другим размером/данными) -> `AtlasConflict`, список
     не изменён;
   - пустой текст/пробелы (0 квадов) -> 0, поведение с атласом по политике;
   - несколько текстов/квадов с разными atlas_id/цветами -> порядок батчей
     сохраняется (A белый, B красный, A белый -> 3 батча), порядок квадов;
   - Rect-квад + текст: разные shader/atlas -> порядок батчей Rect→Text→Rect;
   - ошибки: ppp NaN/Inf/0/отрицательный/вне диапазона, origin NaN/Inf,
     overflow координат (огромные rect/origin/ppp -> `InvalidGeometry`/ошибка
     без паники), `UiError` (лимит) маппится; атомарность при ошибке;
   - **end-to-end с `ui_render`**: `render_draw_list(&mut surface, &list,
     &atlases)` где `atlases` собрана из `TextureRequests` (TextureAsset из
     request.data), clear тёмный фон, текст белым `"AV"`; проверить, что
     появились пиксели с ненулевой яркостью/alpha внутри области текста и
     фон вне неё не изменён; детерминизм байт-в-байт; (если `ui_render`
     принимает только `BTreeMap<u32, TextureAsset>` — собрать карту из
     `list.textures()`);
   - существующие тесты `ui_text::`, `ui_render::`, все `cargo test --lib`
     зелёные; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок; без
     `#[allow]`/`unsafe`/зависимостей/`unwrap()` в библиотечном коде.
5. **Оформление**: doc-комментарии на английском; контракт координат
   (rect в `ShapedText` — логические px, origin логический, выход в
   физических px `* ppp`), атлас-запросы/конфликты, атомарность, порядок
   батчей — в module docs/док-комментариях. Файл только `ui_text.rs`; не
   трогай docs/CHANGELOG/README/другие модули. MSRV 1.70. Локально: rustfmt,
   `cargo test --lib ui_text::`, `cargo test --lib ui_render::`,
   `cargo test --lib`, `cargo check`, `cargo clippy --lib --tests -- -D
   warnings`. Полные гейты не запускай. Отчёт по Agents.md с временем,
   соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `ui_text.rs`.
- Квады без UV/атласа/цвета/DPI, атлас не регистрируется в `TextureRequests`
  или конфликты не проверяются, частичные мутации при ошибке, паника на
  NaN/пустом тексте/огромных координатах, обход `UiDrawList::push_quad`.
- Тесты только на happy path; нет end-to-end с `ui_render`, конфликтов
  атласа, ошибок/границ, порядка батчей, детерминизма.

## Не-цели
- Изменение `ui_core.rs`/`ui_render.rs`/`ui_immediate.rs`; кэш атласов между
  кадрами/несколькими шрифтами (следующий шаг UI-051c/UI-054b); GL-рендер
  текста; подписи виджетов внутри `Ui::button` (UI-052b/UI-054b); сложный
  shaping (фасад `TextShaper` уже есть).
