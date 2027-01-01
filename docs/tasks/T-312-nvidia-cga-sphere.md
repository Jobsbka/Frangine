# T-312 — CGA-GPU-001: рендер CGA-сферы через NVIDIA/CUDA (free `opencode/iceman-free`)

Причина: владелец 01.01.2027: CPU-прототип CGA-сферы не нужен — нужен
**именно NVIDIA путь**: CGA-сфера как примитив напрямую на GPU (RTX 3060,
CUDA Driver API `platform_cuda.rs`, PTX 8.0). Уже готовы/работают:
`cga.rs` (`Cl(4,1,0)`: `sphere`, `embed_sphere`, `transform_sphere`,
`ray_sphere_intersection`), `platform_cuda.rs` (реальный `cuModuleLoadData`/
`cuLaunchKernel` на RTX 3060, RTX 3060 sm_86, драйвер 13030),
`ga_backend/backend/nvptx.rs` (PTX kernel ABI). T-311 (CPU `cga_render.rs`)
отменён; остатки `pub mod cga_render;` из lib.rs удалены владельцем.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/cga_gpu.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod cga_gpu;` + doc-строка),
  новый `3tone/examples/cga_sphere_gpu.rs`. Без platform_cuda.rs/
  main.rs/ga_backend/editor/docs/git (T-304b2 правит ga_backend/
  platform_cuda additive; T-289 — examples/editor; T-302a — main.rs).
- Zero-deps, safe Rust (FFI/unsafe только внутри уже существующего
  `platform_cuda.rs`; новый код — safe), MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. **`cga_gpu.rs` — реальный NVIDIA/CUDA рендер CGA-сфер:**
   - `CgaGpuCamera` (позиция/цель/up/fov или базис лучей; finite/
     валидация), `CgaGpuSphere` — хранит CGA-сферу, построенную через
     `crate::cga::sphere`/`embed_sphere` и трансформированную CGA-версором
     (`translator`/`rotator`/`dilator`/`compose_versor` →
     `transform_sphere`), с материалом (base color, ambient/diffuse/
     specular); сцена: до N сфер (например 8) + опциональная плоскость-
     пол (CGA plane `cga::plane`); лимиты разрешения/сфер/памяти, typed
     `CgaGpuError` (RU Display+Error; NoDriver/NoDevice — typed отказ без
     паники, только если GPU реально недоступен).
   - **PTX-кернел** (генерируется нашей Rust-строкой/шаблоном, без
     внешних компиляторов; загружается через `platform_cuda::
     CudaModule::load_ptx`): `.version 8.0`, `.target sm_80`,
     `.address_size 64`, `.visible .entry render_cga_spheres(...)`;
     1D grid по пикселям (`%ctaid.x*%ntid.x+%tid.x`, `block=256`,
     `grid=ceil(w*h/256)`); на каждый пиксель — луч из камеры и
     **пересечение с CGA-сферой, представленной CGA-коэффициентами**
     (передать в GPU-буфер коэффициенты CGA-сферы/мультивектора,
     полученные из `cga.rs`; вывести/использовать в PTX формулу
     пересечения, эквивалентную `cga.rs::ray_sphere_intersection`; не
     подменять всё только f32 center/radius без CGA-представления —
     минимум: на GPU идут CGA-коэффициенты сферы, из которых PTX
     вычисляет геометрию/пересечение; задокументировать формулу и
     соответствие `cga.rs`), плоскости-пол, ближайшее попадание,
     освещение (ambient+diffuse directional+опц. specular), фон; вывод
     RGBA8 (или f32 RGBA → RGBA8 на CPU через `CudaBuffer::copy_to_f32`).
   - Проверка/обработка ошибок CUDA из `platform_cuda` (`CudaError` →
     `CgaGpuError`, RU/EN; без `unwrap`/паники; RAII буферы/модуль/
     контекст освобождаются).
   - CPU-эталон для тестов/parity: тот же рендер на CPU через
     `cga::ray_sphere_intersection` (можно приватная `#[cfg(test)]` или
     публичная `render_reference_cpu`, документировать) — GPU-результат
     сравнивать с CPU в разумном допуске (f32; простое освещение —
     допуск, детерминизм побитовый при повторе GPU).
   - PNG: сохранить результат через `crate::image` (`save_png`/
     `encode_png`) в `%TEMP%`/указанный путь; API `render_png(...)`/
     `render_rgba8(width,height,scene,camera)`.
2. **`examples/cga_sphere_gpu.rs`**: без консольных аргументов (или
   `--out <path>`) запускает реальный CUDA-рендер сцены 2–3 CGA-сфер
   (одна — через `embed_sphere(pose)`/CGA-версор) + пол-плоскость +
   направленный свет, пишет PNG (по умолчанию
   `%TEMP%/opencode/cga_sphere_gpu.png`), печатает имя GPU/драйвера,
   размер PNG и путь; exit 0/2, русские ошибки; если GPU недоступен —
   понятная typed ошибка, без паники; PNG в repo не класть.
3. **Тесты** (на этой машине RTX 3060 реально; skip только если
   `cuda_probe()==Err(NotAvailable)` — на этой машине не skip):
   - реальный запуск PTX kernel: выходной буфер не пуст, PNG валиден
     (сигнатура/размер/декодируется image);
   - сфера в центре: центральный пиксель — цвет сферы (с освещением),
     углы — фон; сфера вне кадра/нулевой радиус/NaN → фон/typed ошибка;
   - GPU vs CPU-reference parity: сравнение пикселей/канала в допуске
     (например max abs diff <= 0.02–0.05 из-за порядка f32/PTX;
     задокументировать), для простой сцены без спекуляра можно строже;
   - CGA-версор: перенос/поворот/масштаб через `transform_sphere` меняет
     bbox/центр масс/семпл GPU-изображения предсказуемо;
   - две сферы — ближняя перекрывает дальнюю; пол-плоскость виден;
     несколько сфер (до лимита), лимиты (разрешение/сферы/невалидные
     входы), повторный GPU-рендер побайтово детерминирован;
     benchmark-smoke без `Instant` в тестах; ошибки без паник/утечек.
4. Проверки: `cargo test --lib cga_gpu::`, `cargo test --lib cga::`,
   `cargo test --lib platform_cuda::`, `cargo check`,
   `cargo run --example cga_sphere_gpu -- --out <temp>/cga_sphere_gpu.png`
   (реальный PNG на RTX 3060), `cargo clippy --all-targets -- -D warnings`
   (0 ошибок в ваших файлах; внешние игнорируй/сообщи; параллельно идут
   T-289/T-304b2/T-302a/T-307), `cargo +1.70.0-x86_64-pc-windows-gnu
   check --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по
   Agents.md с фактическими результатами/test counts/имя GPU/путь PNG/
   размер/риски; без мусора/отчётов в repo.
