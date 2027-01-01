# T-304 — GA GPU-first: реальный CUDA-драйвер в `platform_cuda.rs` и исполнение PTX (P0/P1)

Причина: владелец 01.01.2027: флагманский проект — всегда CPU+GPU с
перевесом в GPU; нельзя «топтаться на CPU». На машине проверено:
**NVIDIA GeForce RTX 3060 12 GB**, драйвер 610.88,
`C:\\Windows\\System32\\nvcuda.dll` и `vulkan-1.dll` присутствуют.
CPU-бекенд остаётся эталоном/fallback/parity, но основной путь —
реальный GPU через `platform_*.rs` (unsafe только там), zero-deps FFI.

## Сверка с утверждённой концепцией T-270 (pasted-text-1, 01.01.2027)

Утверждённая концепция: собственный **GA-native мультибекенд** `ga_backend`
параллельно внешнему рендеру (OpenGL не трогаем): SSA IR `Cl(p,q,r)`,
lowering `GeomMul`/`Sandwich`/`Exp` (+scalar), backend-контракт
`name/emit`, **NVPTX** эмиттер PTX + безопасный **CPU SIMD/bytecode
fallback** (без unsafe-интринсиков, авто-векторизуемые циклы), GPU runtime
в первой задаче — только safe-контракт + typed `DriverUnavailable`, а
**реальные `cuModuleLoadData` / `/dev/kfd` — в `platform_*.rs` следующей
задачей**; RU/EN alias-слой (canonical English IDs, алиасы RU/EN,
включая `nvptx`/`cpu-simd`/`amdgpu`), OGON-сериализация IR, zero-deps,
MSRV 1.70, safe Rust (unsafe только в `platform_*.rs`), детерминизм и
оракулы `ga_clifford`/PGA3D.
T-304a/b — ровно эта «следующая задача»: реальный CUDA Driver API
(`nvcuda.dll`, `cuModuleLoadData`/launch) в `platform_cuda.rs` и реальное
GPU-исполнение PTX с parity к CPU. CPU-бекенд — только эталон/fallback
(не отдельный CPU-трек); `amdgpu`/`/dev/kfd` — следующий GPU-таргет по
той же схеме; Vulkan/SPIR-V — возможное расширение позже, не замена
утверждённому NVPTX/AMDGPU фокусу.

## T-304a — `platform_cuda.rs`: безопасная обёртка CUDA Driver API

Файлы (только они): новый `3tone/rust/src/platform_cuda.rs`,
`3tone/rust/src/lib.rs` (только `pub mod platform_cuda;` + doc).
Без других rust/src/examples/docs/git.

Требования:
- Windows x64 (`cfg(target_os = "windows")`): динамическая загрузка
  `nvcuda.dll` через `LoadLibraryW`/`GetProcAddress` (Win32 FFI внутри
  `platform_cuda.rs`, без линковки nvcuda.lib, без крейтов). Не-Windows —
  безопасная заглушка, возвращающая typed `CudaError::NotAvailable`
  (позже Vulkan отдельно). Никаких паник через FFI, проверка null/ошибок,
  строки ошибок из `cuGetErrorName`/`cuGetErrorString`.
- Типы/ошибки: `CudaError` (`Clone, Debug, PartialEq`, русский `Display`
  + `Error`; варианты NotAvailable/Init/NoDevice/InvalidValue/
  Driver{code,name,message}/OutOfMemory/Compile/Launch/Sync/Limit/
  Unsupported), `CudaDeviceInfo { name, major, minor, total_memory_bytes? }`,
  `cuda_driver_version()`, `cuda_probe() -> Result<Vec<CudaDeviceInfo>,
  CudaError>` (`cuInit`, `cuDeviceGetCount/Get`, `cuDeviceGetName`,
  `cuDeviceGetAttribute` compute capability; не паниковать при 0 GPU).
- `CudaContext` (RAII, primary context `cuDevicePrimaryCtxRetain` +
  `cuCtxSetCurrent`/`cuDevicePrimaryCtxRelease_v2`, либо create/destroy;
  документировать потокобезопасность/один контекст):
  - `CudaModule::load_ptx(&self/&CudaContext, ptx: &[u8])` через
    `cuModuleLoadData` (PTX 8.0 / sm_80 JIT), `Drop` → `cuModuleUnload`;
  - `CudaFunction::find(module, name)` → `cuModuleGetFunction`;
  - `CudaBuffer`: `alloc(bytes/f32 len)`, `copy_from_f32`, `copy_to_f32`
    (`cuMemAlloc_v2`/`cuMemFree_v2`/`cuMemcpyHtoD_v2`/`cuMemcpyDtoH_v2`),
    `len`, `bytes`, `Drop` → free; zero-size/overflow/лимиты; ошибка не
    оставляет утечек;
  - `CudaFunction::launch(grid:(u32,u32,u32), block:(u32,u32,u32),
    shared_mem_bytes:u32, args: &[CudaArg])` → `cuLaunchKernel` +
    `cuCtxSynchronize`; `CudaArg` безопасные варианты (`DevicePtr(&CudaBuffer)`,
    `F32(f32)`, `U32(u32)`, `U64(u64)`, `I32(i32)` — достаточно для
    kernel ABI T-304b); проверка количества/типов аргументов, сборка
    `void** kernelParams` внутри без unsafe-утечек; ошибки typed;
  - опционально `CudaEvent`/стрим позже; сейчас default stream.
- Публичные контракты/лимиты задокументированы; production без
  unwrap/expect/panic/TODO/new allow/unsafe вне `platform_cuda.rs`.
- Тесты (`#[cfg(test)]`): на машине с NVIDIA реально выполнить:
  `cuda_probe` находит устройство (RTX 3060) и печатает/проверяет поля;
  загрузить минимальный PTX-кернел (например `.version 8.0 .target sm_80
  .address_size 64 .visible .entry add_one(.param .u64 in, .param .u64
  out, .param .u32 n)` с `%tid.x`/`%ctaid.x`, `add.f32 1.0`), выделить
  буферы, скопировать [1,2,3,4], запустить grid/block, sync, скопировать
  обратно → [2,3,4,5]; повтор/determinism; ошибки: битый PTX → Compile,
  несуществующая функция, нулевой/oversized buffer, неверные аргументы;
  buffer roundtrip/cleanup. Если GPU/драйвера нет (CI) — корректный
  skip после `cuda_probe() == Err(NotAvailable)`; на этой машине тест
  обязан реально пройти, не skip.
- Проверки: `cargo test --lib platform_cuda::`, `cargo check`,
  `cargo clippy --all-targets -- -D warnings` (0 ошибок в файлах задачи;
  внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
  --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md.

## T-304b — PTX kernel ABI + реальное GPU-исполнение GA-модулей

Файлы: `3tone/rust/src/ga_backend/backend/nvptx.rs`,
`ga_backend/runtime.rs`, `ga_backend/backend/mod.rs`,
`ga_backend/registry.rs`, `ga_backend/mod.rs` (аддитивно; зависит от T-304a).
- Исправить `nvptx.rs`: текущий PTX невалиден как kernel (`.func` без
  параметров, `slots` не объявлен). Генерировать валидный PTX 8.0:
  entry `.visible .entry <name>(.param .u64 in, .param .u64 out,
  .param .u64 slots, .param .u32 n)`; каждый поток (`%ctaid.x*%ntid.x+
  %tid.x`, guard `idx < n`) читает свои `params` из `in` (layout
  `[n][param_count]`), `slots` из `slots` (layout `[n][slot_count]`),
  исполняет lowered scalar IR, пишет `ret` в `out[idx]` (или 0.0/без
  записи при `None`); проверить PTX-синтаксис/регистры/типы (`.f32`,
  `ld.param.u64`/`ld.global.f32`/`st.global.f32`, address arithmetic) на
  реальном `cuModuleLoadData`/`cuLaunchKernel` RTX 3060.
- `GpuRuntime`/runtime: реальный запуск через `platform_cuda`:
  `execute_module_gpu_batch(module, entry, inputs_batch) -> Result<Vec<f32>,
  RuntimeError>` (или `ExecutionResult`-подобное; входы батча, lowering →
  PTX emit → module load → buffers → launch grid/block (например 256
  потоков, grid=ceil(n/256)) → sync → copy out); batch 1..=N, пустой batch
  → пустой результат/ошибка по контракту; лимиты; map `CudaError` в
  типизированные ошибки (`DriverUnavailable` только если GPU реально
  недоступен; Compile/Launch/Sync/OutOfMemory — отдельные typed варианты/
  сообщения, локализация RU/EN); `GpuRuntime::execute` (одиночный вход)
  использует тот же путь; CPU fallback в `registry` остаётся явным
  выбором, `Auto` предпочитает GPU при наличии устройства, иначе CPU
  (задокументировать; обновить `BackendDescriptor`: Nvptx available=true
  при наличии CUDA-устройства + имя/версия, иначе false с причиной).
- Parity-тесты (реальные на RTX 3060, skip без GPU): scalar/GA модули
  (GeomMul, Sandwich, Exp, смешанные scalar) на 1/нескольких/большом
  batch (например 512–2048 входов) — результаты GPU совпадают с CPU в
  допуске (f32; sin/cos approx может отличаться — задать разумный
  допуск и/или сравнивать точные арифметические ops bit-exact);
  ошибки (деление на 0/NonFinite/неизвестный entry/невалидный модуль) —
  typed; детерминизм повторных запусков; benchmark-smoke без `Instant`.
- Проверки: `cargo test --lib ga_backend::`, `platform_cuda::`,
  `cargo check`, `cargo clippy --all-targets -- -D warnings` (0 ошибок в
  файлах задачи; внешние игнорируй), MSRV check, doc, rustfmt. Отчёт.

## T-304c — GPU-first интеграция (после T-304a/b)
- CLI `--gpu` реально исполняет через CUDA (а не DriverUnavailable);
  `inspect-ga` показывает device/backend; GPU kernels для пакетных
  GA-полей/света/акустики (T-049/T-052/T-091), GPU Motor/DQ palette
  (T-076), GPU skinning/частицы; CPU — эталон/fallback. За ними —
  AMDGPU/HSA backend (`/dev/kfd`/HIP-путь) как второй вендорский нативный
  путь. SPIR-V/Vulkan не используем: нативные вендорские нотации/код
  (NVPTX/CUDA, AMDGPU/HSA) — это и есть аналог SPIR-V/Vulkan, но
  занативленный под GA (решение владельца 01.01.2027).
