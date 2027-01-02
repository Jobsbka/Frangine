# T-338f — GA-DCC-004b: Texture Paint core (слои/кисти/штампы/undo/OGON/PNG) в dcc_bake.rs

Контекст: GA-DCC — утверждённая P0-фича; `dcc_bake.rs` (T-318?) умеет
запекать UV-атлас (Checker/Gradient/FacePalette/PNG), но нет texture paint:
слоёв/кистей (мягкий круг/штамп с falloff/opacity/hardness), undo/snapshot,
PNG-экспорта, OGON-сохранения. Нужно production-ядро texture paint в
`dcc_bake.rs` (zero-deps, лимиты, typed ошибки, детерминизм, тесты).
Ориентир — Blender/Substance paint basics (soft brush, opacity/flow,
hardness, линейный/холст, undo), без CPU-замены GPU-viewport — ядро данных
и операций для DCC.

## Файлы (только этот)
- `3tone/rust/src/dcc_bake.rs`
Без правок других rust/src (dcc_sculpt.rs+lib.rs — T-338e; shader/
platform_gl/headless/render — T-333b; image.rs — T-326k; physics.rs —
T-325f; audio*/main.rs готовы; examples/editor/*), docs, git.

## Задача
1. Изучить `dcc_bake.rs` (DccBakeError/лимиты/TextureAsset/bake_uv_atlas/
   PNG-экспорт/тесты) и `image.rs` (TextureAsset/encode_png/save_png),
   `ogon.rs`.
2. Добавить аддитивно (typed `DccPaintError` или расширение с Display/Error):
   - `PaintLayer`/`PaintCanvas`: width/height (лимиты как bake: <=4096,
     <=16M пикселей), pixels `Vec<[f32;4]>` linear RGBA (finite, clamp
     0..=1? решить и задокументировать: хранить f32 linear 0..=1),
     `new`/`from_texture`/`to_texture`/`clear`; валидация/лимиты/NaN.
   - `PaintBrush { kind: SoftRound/Stamp? (минимум SoftRound/HardRound),
     center: [f32;2] (UV или пиксели? выбери пиксельные координаты или UV
     0..1 с преобразованием — задокументируй), radius: f32 (>0, лимит),
     hardness: f32 (0..=1), opacity: f32 (0..=1), color: [f32;4] (RGB/A),
     spacing?/flow? }`, `PaintStroke` (последовательность точек/дабов с
     brush + interpolation step по расстоянию, `apply_stroke(&mut canvas,
     &stroke) -> Result<PaintReport, ...>`), `dab` (одиночный штамп).
     Falloff: smoothstep/hardness (центр 1, край 0), alpha compositing
     source-over с opacity*falloff*color.a, RGB blend; детерминизм
     (повторный идентичный вызов → бит-в-бит); без выхода за границы
     (clip); транзакционность? ошибка валидации до мутации; лимит точек
     stroke/радиуса/памяти.
   - Undo/snapshot: `PaintSnapshot`/снимок слоя или history ограниченной
     глубины (`PaintHistory` с лимитом снимков/памяти) — push/undo/redo
     детерминированно; ошибка без частичной мутации.
   - OGON-кодек слоя/настройки? `PaintLayer::to_ogon_string`/`from_ogon_string`
     (`3tone.ga.dcc.paint_layer`, schema 1) — пиксели компактно (hex/base64/
     RLE — выбери; лимит размера OGON, JSON reject, strict). Если 16M
     пикселей в OGON слишком — разреши лимит OGON отдельный и/или
     сериализуй PNG? ТЗ хочет OGON-first; сделай строгий кодек с лимитом
     (напр. 8 MiB, для тестов/небольших слоёв) или бинарный 3PAK? Реши и
     задокументируй.
   - PNG: `export_png`/`save_png` через image::encode_png (sRGB/linear?
     задокументируй; clamp/convert), атомарная запись/лимиты/ошибки.
   - Тесты: new/from_texture/clear/валидация размеров/NaN/лимиты;
     dab в центре/на краю/hardness/opacity/радиус 0/большой радиус/clip за
     границы/прозрачный цвет/наложение двух дабов (source-over корректный);
     stroke с интерполяцией (линия непрерывна/детерминизм/лимит точек);
     undo/redo/глубина истории/ошибки без мутации; OGON round-trip/
     canonical/JSON reject/битые/лимиты; PNG export→decode round-trip/
     cleanup temp; существующие тесты dcc_bake зелёные. Rustfmt/clippy/
     MSRV 1.70; полные гейты не запускать. Без unwrap/expect/panic/TODO/
     новых allow; zero-deps; safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (GPU-кисть/viewport/нормал-карты —
позже). Без коммитов/push.
