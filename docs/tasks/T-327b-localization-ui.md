# T-327b — LOC-002b: Localization QA UI в редакторе (строки/переполнение/псевдо/каталог)

Контекст: T-327a — plural/format/pseudo/UI-width в `locale.rs`; T-327c —
`StringCatalog` (OGON `3tone.locale.catalog`, merge/QA). В редакторе нет
инструмента локализации: строки в `lang.rs` (Strings RU/EN), нет проверки
переполнения/отсутствующих/псевдолокализации/экспорта каталога.

## Файлы (только editor)
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/localization_ui.rs` (новый, по образцу story/dcc)
Без правок `rust/src/**` (T-324e ai, T-325f physics, T-338b4 material_graph+
lib, T-320e audio, T-324f navgrid, T-318d material, T-326h gltf, T-328c pack/
main), docs, git. (T-325d изменения rigging/app/model/lang уже завершены —
аккуратно дополнять.)

## Задача
1. Доступ к строкам: сделать таблицу всех строк `Strings` доступной вне
   `cfg(test)` (например `pub(crate) fn all_entries() -> &'static [(&'static
   str, &'static str, &'static str)]` или расширить `ALL_STRINGS` без
   cfg(test) — проверить macro `define_strings`; не ломать рантайм/тесты).
   `LocalizationState` в `localization_ui.rs`: кэш/список записей key/ru/en,
   фильтр поиска (по key/ru/en, лимит), выбранная строка, лимит ширины
   (units, дефолт разумный), отчёт overflow (через locale::display_units/
   fits_ui_width/overflow_ratio), псевдопревью (locale::pseudo_localize) для
   выбранной/всех строк, экспорт каталога OGON `scripts/strings.catalog.ogon`
   через locale::StringCatalog (RU/EN, атомарная запись, ошибки/лимиты в
   статус; JSON/битый не читать — экспорт; опционально validate/import не
   обязателен), статус/ошибка, bounded.
   - Проверка полноты: пустые строки/строки с одинаковым RU=EN? (подсветить
     количество), longest/overflowing entries, счётчики total/overflow.
2. UI панель `Panel::Localization` (persisted id `editor.localization`,
   доступная в Diagnostics workspace или Assets — не ломать 8 top-level
   workspace/адаптивный toolbar; добавить панель в Diagnostics default
   layout или отдельной кнопкой/секцией): список строк (key, RU/EN,
   units/overflow), поиск, выбор, псевдо-превью, лимит ширины +/-/edit,
   кнопка Export catalog; скролл/клиппинг, RU/EN строки, шрифты/читаемость
   1024×640/1280×800, draw_list.validate() ok.
3. Тесты в localization_ui.rs/model/app: all_entries непуст/уникальные
   ключи/нет пустых ru/en? (если есть — обработать), фильтр/выбор/overflow
   расчёт/псевдо-превью, export каталога в temp-проект (OGON parse через
   StringCatalog::from_ogon_string round-trip, cleanup), ошибки
   (нет project_dir/лимит) в статус, UI-отрисовка/клики/1024×640/1280×800/
   RU-EN; `cargo test --example editor` все зелёные (~212+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70; safe Rust. Живой
   визуал проверит владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
