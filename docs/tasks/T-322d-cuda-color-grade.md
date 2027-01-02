# T-322d — LIGHT-001d: CUDA/PTX-ядро color grading/tone mapping (реальный RTX/GPU паритет с CPU)

Контекст: требование владельца — production-путь на реальном железе
(NVIDIA RTX 3060, CUDA/PTX), CPU — только reference/fallback. В
`platform_cuda.rs` есть драйвер/CUDA-контекст/загрузка PTX/запуск kernel
(используется в `cga_gpu.rs`), в `render.rs` (T-322a) есть CPU-эталон
`ColorGradeSettings` (`ToneMapOperator`: None/Linear, Reinhard, AcesFitted,
Neutral, Filmic; exposure_ev/white balance/contrast/saturation/vignette/gamma;
`apply_to_hdr_rgba`/`apply_to_rgba8`). Нужно CUDA/PTX-ядро, выполняющее тот же
tone mapping/color grading на GPU, с паритетом с CPU-эталоном и реальным
запуском на RTX 3060. Zero-deps (кроме собственного FFI в platform_cuda),
safe Rust вне platform_*.rs, typed ошибки, без unwrap/expect/TODO/новых allow.

## Файлы (только эти)
- `3tone/rust/src/cuda_grade.rs` (новый)
- `3tone/rust/src/lib.rs` (только добавить `pub mod cuda_grade;` в алфавитном
  месте; не трогать чужие строки `material_graph`/`video` и т.д.)
**НЕ трогать** `render.rs`, `shader.rs`, `platform_gl.rs`, `headless.rs`
(там T-322c), `main.rs` (T-330e), `particles.rs` (T-333a), `physics.rs`
(T-325f), `material_graph.rs` (T-338b4), `examples/editor/*` (free), docs,
git.

## Задача
1. Изучить `render.rs` (ColorGradeSettings: поля, диапазоны, validate,
   точный порядок математики/tonemap-полиномы, `apply_to_hdr_rgba`/
   `apply_to_rgba8` контракт — только чтение!), `platform_cuda.rs`
   (`CudaContext`/`CudaModule::load_ptx`/`CudaFunction::launch`/`CudaBuffer`/
   `CudaArg`/ошибки), `cga_gpu.rs` (как строится и запускается PTX-строка,
   как обрабатывается отсутствие CUDA), `ogon`/лимиты не нужны.
2. В `cuda_grade.rs` (новый модуль, `#![warn(...)]` наследуется от lib):
   - Типы/ошибки: `CudaGradeError` (`Display`/`Error`/`source`, варианты
     NotAvailable/Cuda/InvalidSettings/InvalidDimensions/Limit/NonFiniteInput/
     OutputMismatch и т.п.); лимиты (напр. max pixels/dimension как у
     ColorGradeSettings, checked width*height*4).
   - Публичный API (имена на усмотрение, но задокументируй):
     - `pub fn cuda_apply_color_grade_hdr(settings: &ColorGradeSettings,
       pixels: &[[f32; 4]], width: u32, height: u32) ->
       Result<Vec<[u8; 4]>, CudaGradeError>` — GPU-реализация того же
       контракта, что `ColorGradeSettings::apply_to_hdr_rgba` (вход linear
       HDR RGBA f32, выход RGBA8: exposure→WB→contrast→saturation→vignette
       (по uv центра пикселя?)→tonemap→gamma→clamp; alpha как в CPU-методе);
       валидация settings (`validate()`), dimensions/overflow/лимит, вход
       finite/длина (как CPU).
     - `pub fn cuda_apply_color_grade_rgba8(settings: &ColorGradeSettings,
       pixels: &[[u8; 4]], width: u32, height: u32) ->
       Result<Vec<[u8; 4]>, CudaGradeError>` (если просто; иначе только HDR,
       но ТЗ просит оба, если реализуемо тем же kernel/двумя проходами).
     - `pub fn cuda_grade_available() -> bool` / `probe` (через
       platform_cuda::cuda_probe/драйвер) с понятной ошибкой NotAvailable,
       если CUDA-устройства/драйвера нет (не паниковать).
   - PTX kernel (один thread на пиксель, 256 threads/block, grid по
     width*height; PTX-строка версией совместимой с драйвером — как в
     `cga_gpu.rs`, target sm_80/8.0 или аккуратнее; параметры: указатель
     на input f32 RGBA, output u8 RGBA, width/height, параметры grade
     (exposure/gamma/contrast/saturation/temperature/tint/vignette,
     tonemap op int, enabled) — packed f32/u32 аргументы или device buffer).
     Реализуй математику в PTX: `ex2.approx` для 2^x, `lg2.approx` +
     `ex2` для pow/gamma (или иной точный/приближённый способ; документируй),
     tonemap-операторы (Reinhard, ACES fitted, Neutral, Filmic, None) с
     теми же коэффициентами, что CPU; WB/contrast/saturation/vignette.
     Выход — u8 RGBA (округление как в CPU: clamp 0..1 * 255 round).
   - Проверка реального запуска: в модуле тесты/или отдельный pub fn
     `cuda_self_test`/тесты:
     - при наличии CUDA (на этой машине RTX 3060): загрузить kernel,
       выделить буферы, скопировать вход, `launch`, синхронизировать,
       скопировать выход; сравнить с `ColorGradeSettings::apply_to_hdr_rgba`
       на наборе пикселей/настроек (default/ACES/Reinhard/Neutral/Filmic,
       exposure ±, saturation 0/1.5, contrast, temp/tint, vignette, границы
       0/1/HDR>1/alpha) — допуск задокументируй (цель ≤1–2 LSB; если PTX
       approx даёт больше — честно зафиксируй фактическую дельту и выбери
       приемлемый допуск, но паритет должен быть осмысленным, не «любой»);
       прогнать на разрешении напр. 64×64/128×72 (несколько блоков),
       1×1, не кратных 256; проверить, что output не совпадает с input
       при включённом grade и совпадает при нейтральном? (нейтральный
       ACES не identity — проверяй с None/params по контракту CPU).
     - Если CUDA недоступна (нет драйвера/устройства) — тест должен
       корректно вернуть/скипнуть с сообщением, не падать; НО на этой
       машине ожидается реальный запуск — приведи фактические результаты
       (не выдумывай).
   - Тесты CPU-only части: валидация ошибок (NaN/Inf/плохие размеры/
     overflow/лимит/неверная длина/settings.validate()), NotAvailable путь
     не паникует; kernel PTX строка непустая/содержит `.entry`/NUL-терминатор;
     при реальном CUDA — parity/edge тесты; без unwrap/expect/panic/TODO/
     новых allow в production-коде; zero-deps; MSRV 1.70; safe Rust (FFI
     только через существующий platform_cuda, не добавлять новый unsafe вне
     platform_*.rs; если нужен новый CUDA helper — НЕ трогай
     platform_cuda.rs в этой задаче, используй существующий public API;
     если API не хватает — сообщи блокер).
3. Проверки: `cargo test --lib cuda_grade::`, `cargo check`, `rustfmt
   --edition 2021 rust/src/cuda_grade.rs rust/src/lib.rs`, clippy по
   модулю; `cargo +1.70.0 check --lib --tests` (или изолированно, если
   общий lib ломается чужими WIP — но тесты с реальным CUDA должны быть
   фактически запущены, приведи команду/вывод). Полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (обязательно фактические результаты CUDA-запуска и
паритета/пиксели/время), риски/что не покрыто (FBO/texture sharing,
видео-интеграция — позже). Без коммитов/push.
