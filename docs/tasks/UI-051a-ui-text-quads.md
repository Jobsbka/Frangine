# UI-051a — Текст для UI: глифовые квады, TextShaper facade, DPI

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 00:28 GMT+3. Возвращено: 2026-12-30 00:30
GMT+3. Длительность (факт): 2 мин.

## Результат приёмки
- `ui_text.rs`: `TextShapeRequest` (логические единицы, DPI, цвет, лимиты),
  `TextQuad { rect, uv, color, glyph }`, `ShapedText { quads, atlas: FontAtlas,
  width/height/line_height, lines, font_size, dpi_scale }`, `UiTextError:
  Display + Error + source`, `TextShaper` (object-safe) + `BasicTextShaper` +
  `shape_text`.
- Алгоритм: валидация `font_size/dpi/max_width/atlas_max_width/длины текста`;
  `layout_text(font, text, pixel_size, max_width*dpi)` (кернинг/переносы/
  новые строки); `FontAtlas::build_atlas` по детерминированному `BTreeSet`
  символов с `glyph.is_some()`; квады `(glyph.x + left)/dpi`,
  `(baseline_y - top)/dpi`, UV по атласу; пропуск пробелов/отсутствующих/
  нулевых глифов (advance уже в layout); проверка finite/UV `[0,1]`/метрик;
  лимиты `MAX_TEXT_CHARS=16_384`, `MAX_QUADS=65_536`, DPI `0.25..=8`,
  `MAX_PIXEL_SIZE=1024`.
- 13 тестов (AV-кернинг/позиции/UV, пробелы/пустой/отсутствующий/смешанный
  текст, многострочность, DPI 1/2 и согласие с `layout_text`/
  `render_text_layout`, переносы, цвет, ошибки/границы, Display/source,
  детерминизм, UV `[0,1]`, порядок, полиморфизм `&dyn TextShaper`);
  `cargo test --lib ui_text::` — 13 passed; всего 276 lib-тестов;
  `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
- Задокументированные ограничения: базовый шейпер — латиница/кириллица с
  `kern`; сложный shaping подключается позже через `TextShaper`; атлас
  пересобирается на вызов без кэша (UI-054/`ui_theme`); квады — логические
  float, пиксельное округление на границе рендера; `MAX_QUADS` —
  defense-in-depth для будущих шейперов.
Основание: `docs/UI_RESEARCH.md` (5-слойный текст; латиница/кириллица;
TextShaper facade для сложных скриптов), `docs/ADR/ADR-012-ui-systems.md`,
`docs/tasks/UI-051-057-plan.md` (UI-051). Зависит от T-006/T-018/T-051a
(done). Не зависит от `ui_core` (Arena UI-050) — интегрируется позже в UI-054.

## Цель
Превратить `Font` + `layout_text` (с кернингом) + `FontAtlas` в
детерминированный список **глифовых квадов** для UI draw list (цвет/RGBA,
UV в атласе, логические координаты с учётом DPI), и ввести изолированный
**TextShaper facade**, чтобы сложный shaping (bidi/ligatures/ICU-подобный)
можно было добавить позже, не меняя UI-контракт. Сейчас реализуется базовый
собственный шейпер для латиницы/кириллицы (кернинг уже есть).

## Объём (новый модуль `3tone/rust/src/ui_text.rs` + одна строка
`pub mod ui_text;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `TextShapeRequest<'a> { text: &'a str, font_size: f32, max_width: Option<f32>,
     dpi_scale: f32, color: [u8; 4], atlas_max_width: u32 }` (можно builder/
     конструктор с валидацией; поля pub или геттеры — задокументируй).
     Валидация: `font_size` finite `>0` и `font_size*dpi_scale <= 1024`;
     `dpi_scale` finite в разумных пределах `0.25..=8.0`; `max_width` (если
     задан) finite `>0`; `atlas_max_width` `1..=4096`; длина текста в
     символах/байтах — лимит (например, `<= 16_384` символов); иначе
     типизированная ошибка.
   - `TextQuad { rect: [f32; 4] /* x,y,w,h в логических пикселях */,
     uv: [f32; 4] /* u0,v0,u1,v1 нормализованные */, color: [u8; 4],
     glyph: Option<u16> }` — `glyph` id для отладки/кэша; для пробела/
     отсутствующих глифов квад не создаётся.
   - `ShapedText { quads: Vec<TextQuad>, atlas: FontAtlas,
     width: f32, height: f32, line_height: f32, lines: usize,
     font_size: f32, dpi_scale: f32 }` — `width/height/line_height` в
     логических пикселях (`layout.* / dpi_scale`); `atlas.font_size` —
     физический `font_size*dpi_scale`.
   - `UiTextError: Display + Error` (обёртки `Font(FontError)`,
     `Text(TextError)` + `From`, плюс собственные: `InvalidSize`,
     `InvalidDpi`, `TextTooLong`, `TooManyQuads`, `MissingGlyph(char)`? —
     реши политику: отсутствующий глиф в `layout_text` даёт `glyph=None` и
     fallback-advance; для UI-шейпера лучше **не падать**, пропускать квад
     (placeholder уже учтён в layout) — задокументируй; если атлас не может
     собрать глиф — ошибка). Все размеры/лимиты проверяются, без паник.
   - `TextShaper` trait (object-safe facade): например
     `fn shape(&self, font: &Font, request: &TextShapeRequest<'_>) -> Result<ShapedText, UiTextError>;`
     `BasicTextShaper` (Default) — единственная реализация сейчас; в doc-
     комментарии явно указать, что сложные скрипты (bidi/ligatures/complex
     shaping) подключаются через этот facade позже, без изменения UI-кода.
     Удобная функция `shape_text(font, &request)` поверх `BasicTextShaper`.
2. **Алгоритм `BasicTextShaper`**:
   - `pixel_size = font_size * dpi_scale`, `max_width_px = max_width *
     dpi_scale`; `let layout = ui::layout_text(font, text, pixel_size,
     max_width_px)?` (кернинг/переносы/новые строки уже внутри).
   - Собрать строку уникальных символов из `layout.glyphs` с `glyph.is_some()`
     (детерминированно; можно `BTreeSet<char>`); `font.build_atlas(pixel_size,
     &chars, atlas_max_width)?`; при пустом наборе — пустой/1x1 атлас,
     `quads` пуст.
   - Для каждого `TextGlyph` с `Some(glyph_id)`: найти `AtlasGlyph` по `ch`
     (если отсутствует — ошибка/пропуск по политике); если `width==0 ||
     height==0` — пропустить; логические координаты:
     `x = (glyph.x + atlas_glyph.left as f32) / dpi_scale`,
     `y = (glyph.baseline_y - atlas_glyph.top as f32) / dpi_scale`,
     `w = atlas_glyph.width as f32 / dpi_scale`,
     `h = atlas_glyph.height as f32 / dpi_scale`;
     UV: `u0 = atlas_glyph.x / atlas.width`, `v0 = atlas_glyph.y / atlas.height`,
     `u1 = (atlas_glyph.x + atlas_glyph.width) / atlas.width`,
     `v1 = (atlas_glyph.y + atlas_glyph.height) / atlas.height` (проверь
     согласованность с `ui::render_text_layout`: `dest_x = glyph.x + left`,
     `dest_y = baseline_y - top`).
   - Проверить finite у всех координат/UV; `width = layout.width / dpi_scale`,
     `height = layout.height / dpi_scale`, `line_height = layout.line_height /
     dpi_scale`, `lines = layout.lines`.
   - Квады в порядке `layout.glyphs`; детерминизм при повторном вызове.
   - Лимиты: `MAX_TEXT_CHARS = 16_384`, `MAX_QUADS = 65_536`,
     `MAX_DPI_SCALE = 8.0`, `MIN_DPI_SCALE = 0.25` (или твои разумные
     константы с doc-обоснованием); превышение — типизированная ошибка.
3. **GA/граница**: `ui_text` — это boundary-формат глифовых квадов
   (логические пиксели/UV/цвет) для будущего `UiDrawList`; внутренние
   GA-трансформации/hit-test/clip делаются в `ui_core`/T-053, сюда GA не
   тащить искусственно. Doc-комментарий об этом обязателен.
4. **Тесты** (`#[cfg(test)]`, строгие):
   - синтетический TTF с `kern` (переиспользуй `font::test_support` или
     собственный билдер в тестах, если `test_support` pub(crate) доступен
     из `ui_text` — он `pub(crate)`): `"AV"` — 2 квада, позиции/UV внутри
     атласа, кернинг сдвигает второй квад; `"A V"` — пробел без квада;
     `"AV\nAV"` — 4 квада, разные строки;
   - DPI: `dpi_scale=2.0` -> `atlas.font_size=2*font_size`, логические
     координаты/ширина/высота в 2 раза меньше физических; `dpi_scale=1.0` —
     совпадение с `render_text_layout`/layout-метриками;
   - переносы `max_width`: несколько строк, ширина <= max_width (для
     переносимого текста), высота = lines*line_height;
   - цвет: RGBA в каждом кваде совпадает с запрошенным;
   - пустая строка/только пробелы/только отсутствующие глифы — 0 квадов,
     без паники; отсутствующий глиф в смешанном тексте не ломает остальные;
   - ошибки: NaN/Inf/<=0 font_size, слишком большой dpi/font_size* dpi,
     невалидный max_width/atlas_max_width, слишком длинный текст, атлас
     слишком мал/ошибка; `UiTextError: Display + Error`;
   - детерминизм (два вызова равны), UV в `[0,1]`, quads отсортированы по
     layout-порядку; `TextShaper` используется полиморфно (`&dyn TextShaper`);
   - существующие тесты `cargo test --lib` зелёные.
5. **Оформление**: doc-комментарии на английском, контракт/единицы/лимиты
   задокументированы. Файлы только `ui_text.rs` + строка в `lib.rs`; не трогай
   `ui.rs`/`font.rs`/docs/CHANGELOG/README. Без зависимостей/unsafe, MSRV 1.70,
   без `unwrap()` в библиотечном коде. Локально: rustfmt изменённых файлов,
   `cargo test --lib ui_text::`, `cargo test --lib`, `cargo check`,
   `cargo clippy --lib --tests -- -D warnings` (должен быть 0). Полные гейты
   не запускай. Отчёт по Agents.md с временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]` вместо исправления, `unsafe`/новые зависимости.
- Квады без UV/атласа, «текст в текстуру» вместо draw-list квадов, паника на
  отсутствующем глифе/пустой строке/больших размерах, отсутствие лимитов.
- Рассогласование с `render_text_layout`/`layout_text` (сдвиг baseline/top),
  DPI, влияющий только на атлас, но не на логические координаты (или наоборот).
- Тесты только на happy path; нет проверки кернинга/переносов/DPI/ошибок/
  детерминизма; изменение файлов вне разрешённого объёма.

## Не-цели
- Сложный shaping (bidi/ligatures/анимации текста/глифные кластеры) — через
  facade позже; рендер атласа на GPU/интеграция с `UiDrawList` — UI-054;
  иконки/emoji/цветные шрифты.
