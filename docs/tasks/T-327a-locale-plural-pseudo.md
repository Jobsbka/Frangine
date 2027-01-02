# T-327a — LOC-002a: plural/formatting/pseudo-localization core в locale.rs

Контекст: по `docs/ROLES_CJM_GAPS.md` (T-327 P1) нет инструментов
локализации: склонений/плюрализации, форматирования чисел/дат,
псевдолокализации, проверки длины строк для UI. Есть `locale.rs` (RU/EN
строки) и `lang.rs` редактора; расширяем `locale.rs` аддитивно, без
ломания существующего API.

## Файлы (только этот)
- `3tone/rust/src/locale.rs`
Без правок lib.rs (занят T-330a), других rust/src, editor, docs, git.
(Другие агенты: `ga_dcc.rs` — T-338b1; `replay.rs`+lib.rs — T-330a.)

## Задача
1. В `locale.rs` добавить (аддитивно, с docs/тестами; typed ошибки RU/EN
   или `LocaleError` с Display/Error):
   - `PluralCategory` (Zero/One/Two/Few/Many/Other) +
     `plural_category(locale: Locale, count: i64/f64?)` для RU и EN
     (английский: 1 one иначе other; русский: 1/21/... one, 2-4/22-24 few,
     0/5-20/11-14 many, остальные many/other; negative/fraction — по
     контракту задокументируй); `plural_index`/`select_plural(forms:
     &[&str; ...], locale, count)` с безопасным fallback.
   - Форматирование чисел (`format_number(locale, value, decimals)` —
     десятичный разделитель RU `,` / EN `.`, grouping RU пробел / EN `,`
     или выбранный контракт, NaN/Inf/decimals>лимит — typed ошибка/
     детерминированный вывод, `-0.0` нормализация); форматирование даты/
     времени? (если просто: `format_date_iso`/duration "2 ч 5 мин" RU/EN
     с лимитами; опционально, но покрой тестами).
   - Псевдолокализация: `pseudo_localize(text: &str, seed? / mode)` —
     детерминированно расширяет/заменяет символы (акценты/удвоение
     гласных) сохраняя ASCII-плейсхолдеры `{0}`/`{name}`/теги? (не ломать
     плейсхолдеры!), лимит длины/входа; `pseudo_localize_catalog`?
     (опционально).
   - Проверка UI-длины: `fits_ui_width(text, max_units)` / `overflow_ratio`
     (оценка длины/ширины по символам/дисплею? просто
     `display_units`/`truncate_with_ellipsis`/`text_fits` с лимитами), для
     QA локализации.
   - `Locale` уже есть? Использовать существующий тип/расширить; не
     ломать существующие тесты locale::.
   - Тесты: plural RU/EN на 0,1,2,4,5,11,12,14,21,22,25,101,111,-1,1.5;
     format_number RU/EN (1234567.5, -0.0, 0.0, NaN/Inf отказ, decimals
     лимиты); псевдолокализация сохраняет `{name}`/`{0}`/ASCII-ключи,
     детерминизм, юникод/пустая строка/лимит; text fits/truncate on
     RU/EN/длинных строках; ошибки/границы. Без unwrap/expect/panic/TODO/
     новых allow; zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib locale::`, `cargo check`, `rustfmt
   --edition 2021 src\locale.rs`, clippy по locale.rs при возможности;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
