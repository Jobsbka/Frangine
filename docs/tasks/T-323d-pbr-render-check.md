# T-323d — REND-PBR-001d: реальная GL-проверка PBR + skinned PBR (CLI)

Контекст: T-323b/c подключили PBR non-skinned и skinned (LBS+DQ) в
`platform_gl`/`render`/`headless`; unit-тесты не открывают реальный GL,
поэтому ошибки GLSL (например отсутствующий `uniform mat4 u_view;`) можно
поймать только живой проверкой. Нужна постоянная CLI-проверка (по образцу
`native-render-check`), которая на реальном GL создаёт PBR-материал
(и skinned PBR), загружает простой меш, рисует и проверяет, что шейдеры
компилируются/линкуются и пиксели не равны фону; на платформах без GL —
понятная ошибка/пропуск.

## Файлы (только эти)
- `3tone/rust/src/main.rs`
- `3tone/rust/src/native.rs` (только если нужны helper’ы для offscreen/рендера)
- `3tone/rust/src/platform_gl.rs` (только если нужен публичный getter
  `pbr_error`/`pbr_skinned_error` или тестовый доступ; без ломки API)
Без правок других rust/src (editor — T-338b3; gltf.rs — T-326e), docs, git.

## Задача
1. Посмотреть, как реализован `run_render_check`/`SceneApp`/`with_context_renderer`,
   и добавить CLI-команду `pbr-render-check` (или `native-pbr-check`;
   обновить help и тесты help/CLI dispatch):
   - создать render target (например 128×128), поднять контекст-рендерер;
   - загрузить mesh (треугольник/квад с нормалями/UV) и PBR-материал
     (`Material::pbr(PbrMaterialParams { base_color..., metallic, roughness,
     emissive... })`), выставить камеру (identity/ortho или существующий
     `Camera`/`SceneApp` helper) и `DrawCommand::DrawIndexed`, прочитать
     пиксели (`read_pixels`), проверить, что центр/пиксели материала
     отрисованы (не фон) и нет ошибок `with_context_renderer`/submit
     (включая ошибку компиляции PBR-программы, если она есть — вернуть Err
     с текстом ошибки GLSL).
   - то же для skinned PBR: `upload_skinned_mesh` (3 вершины, нормали,
     `SkinWeights::rigid(0)`), `upload_skinned_palette` ([Motor::identity()]),
     `DrawSkinned` с PBR-материалом; проверить рендер/ошибки (включая
     LBS/DQ программы; если GL падает на компиляции — показать точный текст
     и исправить shader/платформу в разрешённых файлах, либо вернуть
     понятную диагностику).
   - на платформах/контекстах без GL — честная типизированная ошибка
     (как native-render-check); вывод на русском (RU основной).
2. Тесты: CLI help содержит команду; pure-тесты валидации/построения
   команд (если вынести построение сцены в helper) и/или тест, что команда
   на тестовой платформе возвращает ожидаемый код/сообщение (без
   обязательного реального GL в CI; graceful skip если окно недоступно).
   Существующие `native-render-check`/CLI тесты зелёные.
3. Проверки: `cargo test --lib`, `cargo test --bins`, `cargo check`,
   `cargo run --quiet -- pbr-render-check` (в текущей Windows-среде с GL —
   должно быть exit 0 и напечатать ok пиксели; если реально упадёт на GLSL
   — исправь причину и повтори), `rustfmt --edition 2021` по своим файлам,
   clippy по своим файлам; полные гейты не запускать. Без unwrap/expect/
   TODO/новых allow в production-коде; zero-deps; MSRV 1.70; safe Rust
   (`unsafe` только существующие FFI-блоки platform_gl).

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (точный вывод pbr-render-check), риски. Без коммитов/push.
