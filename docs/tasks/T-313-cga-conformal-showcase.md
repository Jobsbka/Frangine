# T-313 — CGA-SHOWCASE-001: конформный CGA-пак сфер (Apollonian/Kleinian) на CUDA + GPU-тайминг (paid DeepSeek)

Причина: владелец 01.01.2027: «CGA открывает доступ к тканям и прочему —
что такого вау можем прогнать по GA-мультибеку, чтобы повосхищаться, и
замерить сколько компьюта потратилось». T-312 уже рендерит 8 CGA-сфер
аналитически через CUDA/PTX. Нужен зрелищный CGA-native демо-прогон:
**конформная упаковка сфер (Apollonian/Kleinian gasket), сгенерированная
CGA-инверсиями/версорами через `transform_sphere`**, с аналитической
GPU-трассировкой по CGA-коэффициентам (без мешей/полигонов), PNG +
честные метрики компьюта (CUDA events + wall time, пиксели, лучи,
сферы, пересечения/итерации в секунду, VRAM-буферы, grid/block).

## Ограничения
- Файлы (только они): новый `3tone/rust/src/cga_showcase.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod cga_showcase;` + doc-строка),
  `3tone/rust/src/platform_cuda.rs` (только аддитивно: CUDA events API
  `cuEventCreate/Record/ElapsedTime/Destroy` + тесты; существующие 8
  тестов и API не ломать), новый `3tone/examples/cga_showcase.rs`.
  Без lib-частей других модулей, cga_gpu.rs, main.rs, ga_backend/*,
  editor, platform_net/shader/morph, examples/3d, docs/git.
- Zero-deps, safe Rust (FFI/unsafe только в `platform_cuda.rs` внутри
  существующего FFI-модуля), MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`.

## Задача
1. **Генерация конформной упаковки сфер (`cga_showcase.rs`)**:
   - стартовые CGA-сферы через `crate::cga` (`sphere`, `embed_sphere`,
     версоры `translator`/`rotator`/`dilator`/`compose_versor`),
   - рекурсивная генерация пака: многократные CGA-инверсии/отражения
     сфер в фиксированных CGA-сферах (sandwich/`transform_sphere` с
     CGA-сферой-как-версором; проверить формулу экстракцией
     `extract_sphere`; инверсия сферы S: x ↦ S x S / норм. или
     задокументировать точную формулу), отбор сфер с радиусом > eps и
     в пределах bounding-сферы/кадра, дедупликация/стабильный порядок,
     лимит сфер (например до 512/1024; safety-лимит с typed ошибкой),
     детерминизм; глубина/число сфер параметризуемые.
   - Опционально: разные генерации (2–3 варианта версоров) или
     конформное «дыхание» — но MVP: одна детерминированная сцена.
2. **GPU-рендер (PTX через `platform_cuda`)**:
   - загрузить CGA-коэффициенты всех сфер (e1..e5 Cl(4,1,0), как T-312)
     + материалы/радиус-цвет (например цвет по размеру/глубине сферы),
     камеру; PTX 8.0 `sm_80` kernel: 1 поток/пиксель, grid
     `ceil(w*h/256)`, block 256; для каждого луча — перебор всех сфер
     (brute-force с ранним выходом по ближайшему t, корректная
     окклюзия/сортировка), геометрия из CGA-коэффициентов (формулы
     `alpha/inv/center/r^2` как в T-312), простое детерминированное
     освещение (ambient+diffuse+specular/фон), опционально floor/фон.
   - CPU-reference (тот же алгоритм через `cga::ray_sphere_intersection`
     или эквивалент) для parity-тестов и сравнения CPU vs GPU времени.
   - Метрики: `CudaEvent` (additive в platform_cuda.rs) для GPU-времени
     kernel (создание/record/elapsed/destroy, typed CudaError), плюс
     wall-time; вернуть typed `ShowcaseMetrics`/`ShowcaseReport`:
     width/height/pixels, sphere_count, max_bounces/iterations (если есть),
     gpu_kernel_ms, gpu_total_ms, wall_ms, mpix_per_sec, rays_per_sec,
     sphere_tests_per_sec (pixels*spheres/сек), buffer_bytes/vram,
     device_name/driver; без Instant в unit-тестах (только в примере/бенчмарке
     допустимо wall-time; CUDA events — основной GPU-таймер).
   - PNG через `crate::image` (`save_png`/`encode_png`); лимиты
     разрешения (например до 4096×4096 / MAX_PIXELS), score typed
     RU `CgaShowcaseError` Display+Error (NO GPU/драйвер → typed отказ
     без паники; на этой машине RTX 3060 — реально).
3. **Пример `examples/cga_showcase.rs`**:
   - по умолчанию без аргументов: рендерит сцену (например 1600×900 или
     1920×1080, напр. 256–512 сфер) в
     `%TEMP%/opencode/cga_showcase.png`; `--out <path>`, опционально
     `--width/--height/--spheres/--repeat <n>`; печатает GPU/драйвер,
     сферы, разрешение, PNG путь/размер, метрики (ms, MPix/s,
     пересечений/с, байты буферов) и краткий итог; exit 0/2, русские
     ошибки, без паники; PNG в repo не класть.
4. **Тесты (`cga_showcase::`)**:
   - генерация пака: все сферы валидны/конечны/радиус>0, детерминизм,
     лимиты/ошибки, инверсия действительно переводит сферу в сферу
     (сравнение `extract_sphere`), взаимная касательность/вложенность
     хотя бы для проверочной пары;
   - реальный GPU-рендер на RTX 3060 (skip только
     `cuda_probe()==Err(NotAvailable)`/нет устройств): PNG валиден,
     непустой/разнообразный (не все пиксели одинаковы), повтор
     побитово детерминирован; CPU-reference vs GPU parity в допуске
     (задокументирован, f32/approx), центр/фон/окклюзия;
   - CUDA events API: elapsed >= 0, ошибки invalid params typed;
   - метрики заполнены и консистентны (pixels = w*h, positive ms/
     throughput при реальном запуске), benchmark-smoke без Instant в
     тестах; лимиты/невалидные входы → typed RU ошибки без паник.
5. Проверки: `cargo test --lib cga_showcase::`, `cargo test --lib
   platform_cuda::`, `cargo test --lib cga::`, `cargo check`,
   `cargo run --example cga_showcase -- --out %TEMP%/opencode/cga_showcase.png`
   (реальный PNG + метрики на RTX 3060), `cargo clippy --all-targets --
   -D warnings` (0 ошибок в ваших файлах; внешние активные T-303c
   игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md с
   фактическими результатами/метриками/PNG путём/размером/GPU/рисками;
   без мусора/отчётов в repo.
