# T-326e — INTERCHANGE-001e: glTF skins/animations export + CUBICSPLINE→clip

Контекст: T-326d импортирует nodes/skins/animations и конвертирует
LINEAR/STEP translation+rotation в `AnimationClip`, но экспорт skins/
animations возвращает `UnsupportedExport`, а `to_clip` отвергает
CUBICSPLINE. Нужно завершить обмен: экспорт skins/animations/nodes
(round-trip import→export→import) и детерминированная конвертация
CUBICSPLINE в существующие ключи `AnimationClip`.

## Файлы (только этот)
- `3tone/rust/src/gltf.rs`
Без правок lib.rs, других rust/src (editor — T-338b3; main.rs — T-323d),
docs, git.

## Задача
1. Экспорт `GltfAsset` .gltf/.glb:
   - Если `asset.nodes` не пуст — экспортировать `nodes` (name/children/
     transform TRS/matrix; world/scene roots/scenes), валидировать ссылки/
     циклы/limits; если пуст — прежнее поведение (nodes по meshes).
   - `skins`: экспортировать `skins` (joints node индексы, skeleton,
     inverseBindMatrices через новый MAT4 accessor/bufferView в общем
     буфере; identity опускается/пишется корректно), валидировать индексы/
     count/limits.
   - `animations`: экспортировать `animations` (channels/samplers: input
     times SCALAR float, output VEC3/VEC4 float, interpolation LINEAR/STEP/
     CUBICSPLINE с 3×values; target node/path; name), валидировать
     count/строго возрастающие времена/limits; убрать UnsupportedExport для
     skins/animations (оставить для реально неподдерживаемого, если есть).
   - Round-trip: export_gltf_json/export_glb → parse_gltf_json/load_gltf_bytes
     сохраняет nodes/skins/animations (times/values/interpolation/path/
     targets) и texture/mesh части; детерминизм; лимиты/overflow/ошибки
     (невалидные ссылки/NaN/недостающий buffer budget) typed.
2. `to_clip` CUBICSPLINE:
   - Поддержать `GltfInterpolation::CubicSpline` в `to_clip`: сегменты
     Hermite (in-tangent/out-tangent/value на каждый key; glTF cubic:
     output = [in_tangent, value, out_tangent] × component); детерминированно
     сэмплировать каждый сегмент в N подынтервалов (например 4, константа
     задокументирована) и строить `MotorKey` (translation/rotation
     отдельно/union времён как сейчас, Slerp/Linear; для rotation
     нормализовать/проецировать, fallback identity при нулевой норме) —
     либо точный Hermite для Vector3 и nlerp/slerp-аппроксимация для
     quaternion с проверкой finite; тесты: cubic curve проходит через
     ключевые значения/касательные, детерминизм, невалидные значения
     (NaN/неверный count) → typed ошибка, LINEAR/STEP не изменились.
   - `scale` path в to_clip: если `Track::Scalar` не может представить оси
     сустава — оставить typed UnsupportedAnimation с понятным сообщением
     (документировано); не ломать T-326d тесты.
3. Тесты: экспорт/round-trip nodes+skins+animations (.gltf и .glb),
   errors/limits, cubic to_clip (значения/касательные/детерминизм/ошибки),
   существующие 76 тестов зелёные.
4. Проверки: `cargo test --lib gltf::`, `cargo test --lib animation::`,
   `cargo check`, `rustfmt --edition 2021 src\gltf.rs`, clippy по gltf.rs;
   полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust, без
   unwrap/expect/TODO/новых allow в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
