# T-311 — CGA-001: аналитический рендер CGA-сферы (prototype, free `opencode/iceman-free`)

Причина: вопрос владельца 01.01.2027 — можно ли уже нарисовать сферу как
примитив CGA напрямую. В `cga.rs` уже есть CGA3D `Cl(4,1,0)`:
`sphere`, `transform_sphere`, `ray_sphere_intersection`, плоскости,
`CgaRay`; но рендер/редактор рисует только треугольные меши, а
GA-backend пока исполняет lowered scalar/GA IR. Нужен быстрый
production-grade проверяемый прототип **аналитического CGA-рендера
сферы** (CPU, zero-deps): доказать прямой путь CGA-примитив → изображение
без тесселяции в меш.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/cga_render.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod cga_render;` + doc-строка),
  новый `3tone/examples/cga_sphere.rs` (demo/CLI, без изменения Cargo.toml
  — Cargo examples discover автоматически). Без main.rs/collab/editor/
  прочих rust/src/docs/git (другие агенты правят editor/main/ga_backend/
  shader/morph/platform_net).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `cga_render.rs`:
   - `CgaCamera`/`CgaView` (позиция/цель/up/fov или явные лучи;
     валидация finite/ненулевой forward), `CgaScenePrimitive` (сфера
     `Cga3d` + материал: base color RGB, specular/ambient/опционально
     шахматный узор/эмиссия), `CgaAnalyticScene` с ограниченным числом
     сфер/плоскостей (лимиты, typed `CgaRenderError` RU Display+Error),
     добавление сферы из `cga::sphere(center, radius)` и/или
     `cga::embed_sphere(pose, local_center, radius)`;
   - трассировка: для каждого пикселя `cga::CgaRay` →
     `cga::ray_sphere_intersection` (и planes при наличии) → ближайшее
     попадание; нормаль в точке попадания через CGA-геометрию (или
     эквивалент из `CgaSphere`, задокументировать); простое
     детерминированное освещение (ambient + diffuse directional + опц.
     specular), фон/градиент/плоскость-пол; тени/отражения — не
     обязательны для MVP; антиалиасинг: детерминированный supersampling
     (например 2x2) или off;
   - **CGA-трансформация**: сцена должна уметь применить CGA-версор
     (`cga::translator`/`rotator`/`dilator`/`compose_versor`) к
     примитивам через `cga::transform_sphere` (или хранить
     преобразованные CGA-сферы) — демонстрировать, что примитив
     реально живёт в CGA, а не только в f32-центре/радиусе; тест:
     сфера, преобразованная версором (перенос+поворот+масштаб),
     рисуется в ожидаемом месте/размере (сравнение пикселей/bounding box
     центра масс);
   - вывод: `render_rgba(&self, width, height) -> Result<Vec<u8>,
     CgaRenderError>` (проверка лимитов width/height/pixels, 0/огромные
     размеры → typed ошибка, без OOM), плюс helper в `image.rs`-совместимый
     PNG: через `crate::image::save_png`/`encode_png` (или возврат
     `TextureAsset`/RGBA8) — без изменения image.rs; детерминизм
     (одинаковые входы → побайтово равный буфер); benchmark-smoke без
     `Instant`.
   - ограничения: max resolution (например 2048x2048), max spheres (64),
     max planes (16), max bounces/AA samples; все входы validate
     (NaN/Inf, нулевой радиус/направление, пустая сцена → фон).
2. `examples/cga_sphere.rs`:
   - без аргументов/с `--out <path>` рисует сцену с 2–3 CGA-сферами
     (одна через `embed_sphere(pose)`/CGA-версор), плоскостью-полом,
     светом → сохраняет PNG (по умолчанию в `%TEMP%/opencode/cga_sphere.png`
     или путь из аргумента; родительские каталоги не создавать вне
     temp/пути), печатает размер/путь; exit коды 0/2, ошибки русские;
     не паниковать.
   - без `main.rs` изменение: отдельный example.
3. Тесты (`cga_render::`):
   - сфера в центре кадра: центральный пиксель — цвет материала/освещения,
     углы — фон; сфера вне кадра/нулевой радиус/NaN → фон/typed ошибка;
   - `ray_sphere_intersection` ветка: попадание/промах/касание;
     ближайшая из двух сфер перекрывает дальнюю (z-порядок/глубина);
   - CGA-версор: перенос/поворот/масштаб через `transform_sphere` меняет
     положение/размер изображения предсказуемо (bbox/центр масс/семпл);
   - плоскость-пол и несколько примитивов, лимиты (resolution/spheres/
     planes), детерминизм, benchmark-smoke без `Instant`; PNG
     roundtrip/заголовок/size (использовать image encode/decode).
4. Проверки: `cargo test --lib cga_render::`, `cargo test --lib cga::`,
   `cargo check`, `cargo run --example cga_sphere -- --out
   <temp>/cga_sphere.png` (реальный PNG), `cargo clippy --all-targets --
   -D warnings` (0 ошибок в ваших файлах; внешние игнорируй/сообщи; другие
   агенты правят editor/main/ga_backend/etc), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc
   --no-deps`, rustfmt. Отчёт по Agents.md с фактическими результатами,
   размером PNG и путём (PNG во временной папке, не в repo); без мусора/
   отчётов в repo.
