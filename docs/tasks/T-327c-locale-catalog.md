# T-327c — LOC-002c: StringCatalog (OGON) + QA локализации в locale.rs

Контекст: T-327a добавил plural/format/pseudo-localization/UI-width в
`locale.rs`, но нет каталожного инструмента для командной локализации
(сбор строк, отсутствующие переводы, лишние ключи, проверка переполнения,
псевдолокализация каталога). Нужно production-ядро в `locale.rs` (zero-deps,
OGON, лимиты, typed-ошибки).

## Файлы (только этот)
- `3tone/rust/src/locale.rs`
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
ai.rs — T-324e; physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4;
main/plugin/script_runtime — T-331b; render/shader/platform_gl/headless/
material — T-323e; audio_nodes/dsp — T-320e; replay.rs — T-330d), docs, git.

## Задача
1. В `locale.rs` добавить (аддитивно, docs, typed `LocaleError` или
   расширение существующего):
   - `StringCatalog`: имя/id, locales (набор `Locale` RU/EN + произвольные
     коды? минимум RU/EN + validate), entries: `BTreeMap<String /*key*/,
     BTreeMap<Locale, String>>` (или структура), лимиты ключей/строк/
     длины/локалей, валидация ключей (ASCII/`.`/`_`/`-`, непустые, лимит),
     значений (UTF-8 длина/лимиты, запрет NUL/управляющих? определить).
   - Операции: `set(key, locale, text)`, `get`, `remove`, `keys`,
     `missing_keys(locale)`/`extra_keys(locale?)`, `validate()`,
     `pseudo_catalog(mode)` (псевдолокализация всех значений через
     pseudo_localize сохраняя плейсхолдеры), `check_ui_widths(locale,
     max_units_by_key/ограничение)` — отчёт по переполнению/overflow_ratio
     (использовать существующие display_units/fits_ui_width/overflow_ratio);
     `format_plural_entry`? не обязательно.
   - OGON: `to_ogon_string`/`from_ogon_string` (строгий `OgonDocument`,
     format `"3tone.locale.catalog"`, schema "1", canonical/детерминизм,
     JSON reject, round-trip всех локалей/ключей/строк, лимиты/отказы на
     дубликаты/лишние узлы/неизвестные локали/битые типы/NaN); плюс
     `merge_from(&other, overwrite: bool) -> MergeReport` (added/updated/
     skipped) с детерминизмом/валидацией.
   - Тесты: set/get/remove/валидация ключей/лимитов, missing/extra,
     merge (overwrite true/false/added/updated/skipped), pseudo_catalog
     (плейсхолдеры сохранены/детерминизм), check_ui_widths (короткие/
     длинные RU/EN), OGON round-trip/canonical/JSON reject/ошибки,
     существующие 30+ тестов locale зелёные; без unwrap/expect/panic/TODO/
     новых allow; zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib locale::`, `cargo check`, `rustfmt
   --edition 2021 src\locale.rs`, clippy по locale.rs; полные гейты не
   запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (UI-панель — позже). Без
коммитов/push.
