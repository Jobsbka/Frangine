# T-315 — GA-BENCH-002: Vulkan compute vs проприетарный GA/NVPTX бекенд на одном и том же lowered IR (free `opencode/iceman-free`)

Причина: владелец 01.01.2027 хочет сравнение не CPU vs GPU, а
**Vulkan compute vs наш проприетарный GA-мультибек** на одной и той же
работе. Сравнение честное: один и тот же пониженный скалярный IR
(`lower_ga_ops` из GA IR, Cl(4,1,0) CGA) исполняется двумя путями на одной
RTX 3060:
- наш проприетарный путь: `ga_backend` → PTX-эмиттер → CUDA Driver API
  (`platform_cuda`, `execute_module_gpu_batch`);
- Vulkan compute (только **экспериментальный бенчмарк-референс**, НЕ
  продуктовый бекенд — решение владельца: Vulkan/SPIR-V в продукт не
  входит): тот же lowered IR транслируется benchmark-эмиттером в GLSL
  compute shader → `glslc` → SPIR-V → Vulkan compute pipeline через
  `vulkan-1.dll`; тот же layout буферов `p_in [n][params]`, `p_out [n]`,
  `p_slots [n][slot_count]`, тот же grid/1 поток на элемент.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/platform_vulkan.rs`
  (самодостаточный benchmark-only модуль, подключается примером через
  `#[path = "../rust/src/platform_vulkan.rs"] mod platform_vulkan;`, чтобы
  НЕ трогать `lib.rs` — его сейчас правит T-313), новый
  `3tone/examples/vulkan_vs_ga_bench.rs`. Без lib.rs/ga_backend/*/
  platform_cuda/cga_showcase/editor/main.rs/docs/git.
- Zero-deps, safe Rust снаружи FFI: `unsafe` и Win32/Vulkan FFI ТОЛЬКО
  внутри `platform_vulkan.rs` (как `platform_cuda.rs`; динамическая
  загрузка `vulkan-1.dll` через `LoadLibraryW/GetProcAddress`, non-Windows
  stub → typed NotAvailable, без паник через FFI). MSRV 1.70; production
  без `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`.
- `glslc` из Vulkan SDK (`C:\VulkanSDK\1.4.341.1\Bin\glslc.exe`, есть в
  PATH) — только для benchmark-компиляции GLSL→SPIR-V во временную папку
  `%TEMP%` (в движок/продукт зависимость не тащить; если glslc/SPIR-V
  недоступны — понятная ошибка exit 2, без паники).

## Задача
1. **`platform_vulkan.rs`**: минимальная безопасная обёртка Vulkan compute
   (dynamic `vulkan-1.dll`): instance/validation off, enumerate physical
   devices + pick discrete GPU (имя устройства/тип), device+compute queue,
   VkShaderModule из SPIR-V bytes, descriptor set layout (2–3 storage
   buffers: in/out/slots), device memory (device-local + host-visible
   staging or host-visible coherent buffers), compute pipeline, command
   pool/buffer, dispatch (`(n+255)/256,1,1`), barrier/submit/wait (fence),
   readback, cleanup RAII, typed `VulkanError` (RU Display+Error:
   NotAvailable/Init/NoDevice/Shader/Pipeline/Memory/Submit/Limit/...).
   Лимиты/валидация размеров/переполнений (u32/usize), без паник/утечек.
   Если включить `#[cfg(test)]`-тесты — только самодостаточные (в примере
   через `#[cfg(test)]`/запуск `cargo test --example vulkan_vs_ga_bench`).
2. **`vulkan_vs_ga_bench.rs`**:
   - строит через публичный API `threetone::ga_backend::*` представительный
     CGA `Cl(4,1,0)` модуль умеренного размера (например один/два
     `GeomMul`/`Sandwich`/новые ops — подобрать так, чтобы lowered IR был
     реалистичным, но GLSL/SPIR-V компилировались за разумное время;
     зафиксировать точное число lowered-инструкций и f32-оп/элемент),
     `lower_ga_ops(&module)`;
   - путь A (наш): `execute_module_gpu_batch` (реальный CUDA/PTX) с
     батчингом по `MAX_BATCH_ITEMS`; путь B (Vulkan): транслировать ТОТ ЖЕ
     lowered IR в GLSL compute shader (эмиттер Const/FAdd/FMul/FDiv/FSqrt/
     FSin/FCos/Load/Store + параметры/слоты/выход по ABI `p_in/p_out/
     p_slots/p_n`, 1 поток на элемент, guard `idx < n`), скомпилировать
     `glslc --target-env=vulkan1.2 -O` (или std) во временный `.spv`,
     исполнить через `platform_vulkan`; одинаковые входные данные;
   - parity: CPU эталон (или CUDA GPU) vs Vulkan vs CUDA (max|diff|,
     битово/допуск задокументирован; для add/mul — точно/0);
     детерминизм повторов;
   - метрики (одинаковый N, repeats, min/avg/median, wall-time вокруг
     синхронного вызова; для честности одинаковый способ замера):
     ms, элементы/с, млн f32-оп/с (эквивалент по lowered IR), отношение
     Vulkan/GA (например GA быстрее/медленнее в X раз), device/driver
     имена обоих API (NVIDIA CUDA vs Vulkan device), размеры буферов;
     опционально `--count <n>` (дефолт разумный, напр. 16384/65536),
     `--repeat`, `--help`; НЕ запускать слишком долгие прогоны
     (наш dense путь на 65536 ~3 с/повтор; подобрать N так, чтобы полный
     прогон обеих сторон занял секунды, напр. 8192/16384 и 2-3 повтора);
   - вывод — компактная русская таблица; ошибки/нет Vulkan/CUDA → русское
     сообщение exit 2; без паник/`unwrap` в рантайме.
3. Проверки: реальный запуск `cargo run --example vulkan_vs_ga_bench`
   (RTX 3060: и CUDA, и Vulkan compute реально исполняют, parity OK,
   метрики), `cargo check --example vulkan_vs_ga_bench`, `cargo clippy
   --all-targets -- -D warnings` (0 ошибок в ваших файлах; внешние
   активные T-302b/T-313/T-303c игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --example vulkan_vs_ga_bench`,
   rustfmt. Отчёт по Agents.md с фактическими метриками обеих сторон,
   parity, устройством Vulkan/CUDA, числом инструкций, рисками; без
   мусора/отчётов в repo (временные .glsl/.spv только в `%TEMP%` с
   очисткой).
