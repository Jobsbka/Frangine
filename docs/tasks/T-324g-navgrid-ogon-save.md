# T-324g — AI-001g: NavGrid OGON save/load (`3tone.ai.navgrid`) + атомарные файлы

Контекст: CJM-скоркарта: AI/NPC — средняя стадия; `navgrid.rs` (T-324a/f)
умеет A*/LOS/smoothing/distance field/FlowField/crowd, но сетка не
сериализуется — нельзя сохранить/загрузить навигационную карту локации.
Нужно production-ядро OGON-кодека NavGrid (zero-deps, лимиты, typed-ошибки,
дедетерминизм, тесты).

## Файлы (только этот)
- `3tone/rust/src/navgrid.rs`
Без правок lib.rs/других rust/src (game.rs готов T-321a; particles.rs —
T-333a; ai.rs — T-324e; physics.rs — T-325f; gltf.rs — T-326h;
material_graph.rs+lib.rs — T-338b4; audio_graph.rs готов T-320g; render.rs —
T-322a; midi.rs — T-320h; examples/editor/* — T-330c), docs, git.

## Задача
1. Изучить `navgrid.rs` (`NavGridConfig`, `Cell`, `NavGrid`, `NavError`,
   `from_ascii_rows`/`from_mask`, лимиты `MAX_GRID_*`, тесты) и `ogon.rs`.
2. Добавить аддитивно (typed `NavGridOgonError` или расширение `NavError`
   с `Display`/`Error`; не ломать существующие API/тесты):
   - `NavGrid::to_ogon_string(&self) -> Result<String, ...>` и
     `NavGrid::from_ogon_string(text: &str) -> Result<NavGrid, ...>` (+
     document версии), формат `"3tone.ai.navgrid"`, schema 1,
     canonical/детерминизм (повторная сериализация идентична, round-trip
     сохраняет config width/height/cell_size/origin/origin_cell? и все
     клетки walkable/blocked/стоимость если есть; изучи `Cell` — если есть
     cost/иные варианты, сохраняй их точно, иначе только walkable/blocked).
     Компактное представление сетки (например по строкам run-length/ASCII
     `#`/`.`/hex или иное — выбери и задокументируй), с лимитами размера
     OGON-строки/чисел/клеток (не позволяй гигантские аллокации до проверки
     лимитов; проверяй width/height/`MAX_GRID_CELLS`/checked multiplication).
   - Строгая валидация при импорте: metadata format/schema, ровно один узел
     `@NavGrid navgrid` (без tags/edges/data/table/schemas/templates),
     обязательные поля/типы/диапазоны/cell_size finite, origin finite,
     длина строк/клеток соответствует width*height, недопустимые символы/
     run'ы/переполнения → typed ошибка; JSON reject (`{`/`[`), пустой/
     oversized вход; `validate()`/инварианты NavGrid сохранены; ошибка не
     оставляет частичный объект.
   - `NavGrid::save_to_file(path)`/`load_from_file(path)` (атомарная запись
     temp+rename с cleanup при ошибке, лимит размера файла, UTF-8/ошибки
     IO — typed; директория не создаётся? задокументируй или создавай
     родителя безопасно — выбери и задокументируй).
   - Тесты: round-trip пустой/1×1/несколько клеток/стена/узкий проход/
     большая карта (напр. 128×128), canonical/детерминизм, from_ogon
     сохраняет find_path/flow_field поведение (путь/направления совпадают
     с исходной сеткой); JSON reject/битые metadata/неизвестные/отсутствующие/
     дубликаты/битые типы/NaN/Inf/отрицательные/overflow width*height/
     лимит клеток/неверная длина строк/неизвестный символ/oversized строка;
     save/load файла round-trip + cleanup temp при ошибке/отсутствующий файл/
     битый/JSON/oversized; существующие 26+ тестов navgrid зелёные.
   Без unwrap/expect/panic/TODO/новых allow в production-коде; zero-deps;
   MSRV 1.70; safe Rust.
3. Проверки: `cargo test --lib navgrid::`, `cargo check`, `rustfmt
   --edition 2021 src\navgrid.rs`, clippy по navgrid.rs; полные гейты не
   запускать. Если общий crate временно ломается чужими WIP — проверь
   модуль изолированно и сообщи в отчёте.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (NavGrid UI/редактор — позже).
Без коммитов/push.
