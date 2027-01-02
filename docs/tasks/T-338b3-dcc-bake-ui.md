# T-338b3 — GA-DCC-002c: UV/запекание текстур в DCC-панели редактора

Контекст: T-338a1/a2 — `ga_dcc.rs` + DCC workspace; T-338b1 — UV-проекции/
упаковка; T-338b2 — `dcc_bake.rs` (bake_uv_atlas/BakeSource/TextureAsset/
PNG). В DCC-панели нет UV/запекания — связать ядро с UI (T-338b GA-DCC).

## Файлы (только editor)
- `3tone/examples/editor/dcc.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/lang.rs`
Без правок `rust/src/**` (`gltf.rs` — T-326e; `main.rs` — T-323d), docs, git.

## Задача
1. В `DccWorkspaceState`/`dcc.rs`:
   - состояние UV/bake: выбранный `UvProjection` (Planar{axis}/Box/
     Cylindrical/Spherical), `UvAxis`, `UvProjectionOptions` (scale/offset/
     wrap, безопасные дефолты), выбранный `BakeSource` (Constant/Checker/
     GradientU/GradientV/FacePalette с палитрой цветов по material slot),
     размер текстуры (128/256/512), padding, last bake report/status/error.
   - операции: `project_uvs` (через `ga_dcc` транзакционно, обновляет mesh,
     статус/ошибки), `pack_uv_rects` (собрать UV-rect/грани или
     задокументированный используемый набор — минимум вызвать/показать
     отчёт или использовать `validate_uv_document`), `bake_texture`:
     `dcc_bake::bake_uv_atlas(&doc,&options)` → `TextureAsset`, сохранить
     PNG в проект (`<project_dir>/assets/textures/<clip/mesh>_bake.png`
     через `image::encode_png` + атомарная запись temp+rename), статус с
     pixels/filled/covered/skipped/clamped, ошибки (нет документа/размер/
     лимит/NaN) в статус/лог без паники и без частичной мутации.
   - `validate_uv` (отчёт validate_uv_document в статус: out-of-range/
     degenerate/overlaps).
2. UI DCC-панели (RU/EN, читаемость):
   - секция UV/Texture: кнопки выбора проекции/оси/размера/источника,
     Project UV, Validate UV, Bake Texture, Preset цвета/палитра (для
     FacePalette — цвета слотов/дефолты), вывод статуса/отчёта; скролл/
     клиппинг/раскладка 1024×640 и 1280×800; кнопки кликабельны
     (ui_button ключи), draw_list.validate() ok.
   - В превью меша по возможности использовать обновлённые UV/цвет (не
     ломать wireframe); сохранить существующие примитивы/операции/OGON
     save/load.
3. Тесты в dcc.rs/app/model: project_uvs на Box меняет UV/OGON round-trip
   сохраняет UV; bake Checker/Gradient/FacePalette создаёт непустую
   текстуру/PNG-файл в temp-проекте (cleanup) с ожидаемыми пикселями/
   детерминизмом; ошибки (нет mesh/невалидные опции) не мутируют документ
   и пишут ошибку; клики кнопок/отрисовка/1024×640/1280×800/RU-EN;
   `cargo test --example editor` все зелёные (~196+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70; safe Rust. Живой
   визуал проверит владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
