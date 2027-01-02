# T-318a — MAT-002a: нативный OGON-кодек MaterialDesc (материалы/библиотека)

Контекст: `material.rs` умеет `MaterialDesc` + `MaterialValue` (float/vec/
mat/int/bool), textures, validation, PBR params, но сериализация только
JSON (`to_json/from_json`). По OGON-first (T-302) материалам нужен строгий
OGON-кодек для библиотеки материалов/сохранения в проект и будущего
Materials workspace (T-318b).

## Файлы (только этот)
- `3tone/rust/src/material.rs`
Без правок lib.rs, других rust/src, editor (T-319a активен), docs, git.

## Задача
1. В `material.rs` добавить нативный OGON-кодек `MaterialDesc`:
   - `to_ogon_document(&self) -> Result<OgonDocument, MaterialError>` /
     `from_ogon_document(&OgonDocument) -> Result<Self, MaterialError>` +
     `to_ogon_string`/`from_ogon_str` (строгий `crate::ogon`, `format
     "3tone.material"`, `schema "1"`, версия; canonical/детерминированный
     вывод; JSON отвергается явно или ошибкой OGON-парсера; include
     reject).
   - Сериализация: name, parameters (все типы `MaterialValue`: Float/Vec2/
     Vec3/Vec4/Mat3/Mat4/Int/Bool — точный round-trip, finite-проверки,
     bool как bool, int как int, различение типов при чтении), textures
     (sampler→texture ref; лимиты/валидация), PBR? (MaterialDesc сам не
     хранит PbrMaterialParams, только параметры uniform'ов — сохраняем
     parameters/textures; если есть helper PbrMaterialParams::from/
     apply_to — не ломать).
   - Ошибки: расширить `MaterialError` аддитивными вариантами или
     использовать существующие (InvalidOgon/Ogon?) — типизированные,
     `Display`/`Error`; отказы: битый OGON/JSON, неверный format/schema/
     version, неизвестные/отсутствующие/дублирующиеся поля/параметры,
     неверные типы значений (float vs int), NaN/Inf, недопустимые имена
     uniform/sampler/текстур (лимиты существующие), пустое имя, лимиты
     количества параметров/текстур/размера, лишние узлы/атрибуты.
   - Round-trip: пустой материал, материал с разными типами значений/
     текстурами/кириллическим именем/юникодом, canonical повторный вывод
     байт-идентичен; `from_ogon_str(&to_ogon_string)` == self.
   - Тесты: все типы значений round-trip, порядок/детерминизм, canonical,
     JSON reject, все ошибки/лимиты, кириллица/UTF-8, textures round-trip,
     существующие JSON-тесты/API не ломаются; без unwrap/expect/panic/
     TODO/новых allow в production-коде; zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib material::`, `cargo test --lib ogon::`,
   `cargo check`, `rustfmt --edition 2021 src\material.rs`, clippy по
   material.rs при возможности; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
