# T-305a — GA-BACKEND-012a: AMDGPU/HSA путь — safe-обёртка `platform_hsa.rs` + backend/codegen контракт (free `opencode/iceman-free`)

Контекст: NVIDIA-путь GA-мультибекенда работает реально (`platform_cuda.rs`
+ `ga_backend/backend/nvptx.rs` + `runtime.rs` GPU batch, RTX 3060).
Решение владельца 01.01.2027: SPIR-V/Vulkan/Metal/DXIL/OpenCL не цели;
второй вендорский путь — **AMDGPU/HSA (`/dev/kfd`/HIP-путь)**. На этой
машине AMD GPU нет (только RTX 3060) и ОС Windows; поэтому честный
контракт + Linux-ветка под `#[cfg(target_os = "linux")]` с typed
`NotAvailable` на Windows/без AMD, без фейковых результатов. Реальные
GPU-тесты AMD — опционально skip (как CUDA skip на машинах без GPU).

## Ограничения
- Файлы (только они): новый `3tone/rust/src/platform_hsa.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod platform_hsa;` + doc-строка),
  новый `3tone/rust/src/ga_backend/backend/amdgpu.rs` + additive
  регистрация в `ga_backend/backend/mod.rs`, `ga_backend/mod.rs`
  (реэкспорт, enum BackendId/Registry additive — не ломать существующие
  значения/тесты!), новый `3tone/examples/amdgpu_probe.rs`. Без collab/
  editor/main.rs/platform_cuda/cga_gpu/cga_showcase/cga_beer/документов/git
  (T-290a, T-294c активны на своих файлах).
- Zero-deps, safe Rust снаружи FFI; `unsafe`/FFI только в `platform_hsa.rs`
  (как platform_cuda.rs; dynamic загрузка libhsa-runtime64.so / libkfd
  ioctl через std::fs на Linux; non-Linux/без AMD → typed `NotAvailable`).
  MSRV 1.70; production без `unwrap/expect/panic/TODO/FIXME/new allow/
  unsafe`.

## Задача
1. **`platform_hsa.rs`**: типизированный `HsaError` (RU Display+Error:
   NotAvailable/Init/NoDevice/InvalidValue/Driver/...); `hsa_probe()` —
   на Windows/non-Linux возвращает `Err(NotAvailable("..."))` (без паники);
   на Linux — best-effort проверка `/dev/kfd` + попытка загрузить HSA
   runtime (dlsym через libc? без crate: `dlopen` объявить вручную в
   `extern "C"` внутри linux FFI-модуля) и вернуть `Vec<HsaDeviceInfo>`
   (имя/тип/память) либо typed ошибку; безопасные RAII-заглушки/обёртки
   API под будущее исполнение (context/buffer/module/kernel либо явный
   typed `Unsupported` до реализации AMD ISA) — НЕ заявлять реальное
   исполнение PTX/HSA-кернелов, если его нет; тесты на этой машине:
   typed NotAvailable (Windows), отсутствие паник/утечек, error Display RU.
2. **`ga_backend/backend/amdgpu.rs` + registry**: `BackendId::Amdgpu`
   (additive; существующие CpuSimd/Nvptx значения и сериализация/тесты не
   ломаются), `AmdgpuBackend` эмиттер-контракт (на этом этапе: deterministic
   artifact с typed `BackendError::Unsupported`/`DriverUnavailable` или
   placeholder, честно задокументировать; НИКАКОГО фейкового GPU-исполнения),
   регистрация в каталоге/`backend_status_summary` (RU/EN) со статусом
   «AMDGPU/HSA: недоступно на этой машине/платформе»; `BackendRequest::Auto`
   на Windows/NVIDIA по-прежнему выбирает NVPTX/CPU, не Amdgpu; typed
   ошибки.
3. **`examples/amdgpu_probe.rs`**: печатает статус HSA/AMDGPU (на Windows:
   честно «HSA/AMDGPU недоступен: ...»), device info если есть; exit 0/2,
   русские сообщения, без паники.
4. Тесты: `platform_hsa::` (typed NotAvailable/валидация/Display RU),
   `ga_backend::` (новые тесты + существующие 118 проходят; registry
   status/catalog/Auto/select Amdgpu typed), `examples` smoke; проверки:
   `cargo test --lib platform_hsa::`, `cargo test --lib ga_backend::`,
   `cargo run --example amdgpu_probe`, `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (0 ошибок в ваших файлах; внешние
   T-290a/T-294c игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu
   check --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md
   с фактическими результатами/числом тестов/честным статусом/рисками; без
   мусора/отчётов в repo.
