# 3Tone — дорожная карта

Обновлено: 31.12.2026. DEMO-004 снято с разработки; фокус — движок/редактор/системы, см. `docs/ENGINE_PRODUCTION_ROADMAP.md`; Детальная очередь — `docs/TASKS.md`.

## Фазы

### Фаза 0. Фундамент графа и рантайма — выполнено (0.5.0)
- Граф, типы, JSON, executor (seq/parallel/targeted), конверсии, factory.
- Математика, DSP (biquad), ассеты (texture/mesh v2), handles, baking/AssetNode.
- WAV import/export, аудио-процессоры, spatial, `audio_graph` + offline render.
- Render-контракты, GL/headless, render target, camera, command buffer.
- Game/UI/input, DoodleJump headless, профилировщик.
- Платформы: Win32/WASAPI, X11/ALSA, headless, stub.
- CI-гейты, MSRV, документация.

**Выход фазы:** `cargo fmt/clippy/test`, MSRV 1.70, headless smoke — зелёные.

### Фаза 1. Аудио-пайплайн до полноты — почти завершена
- [x] `AudioGraph` + `SpatialProcessor` (принято 29.12.2026).
- [x] IO-процессоры: `AudioClipSource` (WAV/asset, каналы/ресемплинг, loop/seek),
      `MixerProcessor` (источники+гейны, preallocated scratch), оффлайн-рендер в
      `AudioAsset`/WAV.
- [x] Сериализация пресетов (`AudioPreset`/`AudioStage`, strict JSON schema 1,
      `build()`, CLI `render-audio`/`validate-audio-preset`).
- [x] Мостик core Graph → AudioGraph: линейные цепочки
      `AudioSine/WhiteNoise/Clip/Gain/Panner/Biquad/Spatial` (`audio_bridge.rs`).
- [x] Микшер `AudioMixer` в мостике (T-028, 29.12.2026).
- [x] Spatial на GA-моторах (T-045) + Doppler-фактор/скорость звука (T-042,
      30.12.2026; без авторесемплинга).
- [ ] События/параметры (изменение gain/позиции без аллокаций), авторесемплинг
      Doppler, device loss на реальных устройствах.
- [ ] AudioOutputNode/плагин устройства как узел core Graph (идея легаси).

**Выход:** звуковой граф собирается из узлов, запекается/рендерится оффлайн и
играет в реальном времени без аллокаций в колбэке.

### Фаза 2. Ассеты и импорт — базовая часть сделана
- [x] Собственный импорт PNG (1/2/4/8-bit indexed/gray, 8-bit RGB/RGBA/palette,
      dynamic/fixed хuffs, CRC/Adler, фильтры), BMP 24/32, TGA uncompressed/RLE,
      экспорт PNG; `AssetManager::load_texture_image`.
- [x] Импорт OBJ → `MeshAsset` v2 (v/vt/vn, отрицательные индексы, fan),
      версионированные natives `3TEX`/`3MSH`, кэш.
- [x] Собственный TrueType: парсер sfnt/cmap4/12/loca/glyf (simple+composite),
      4x4 rasterizer, `render_text`, `FontAtlas`, UI `layout_text`/рендер.
- [x] Упаковка `3PAK` v1 (CRC-32, blob/texture/mesh), CLI `pack`/`inspect-pack`/
      `unpack`, `import-texture/mesh`, `export-texture`.
- [x] AssetManager search paths / автозагрузка / кэш (T-034, 29.12.2026);
      загрузка `3PAK` в AssetManager/манифест пакетов — остаётся.
- [x] Mesh v3: нормали + OBJ `vn` + lit-шейдеры/GL lit path (T-032, 30.12.2026);
      тангенты/касательные — остаётся.
- [x] Шрифты: TTF-парсер/растеризация/атлас/`kern`-кернинг/UI-квады.
- [ ] Сжатие/упаковка ассетов (T-039), поиск/манифест, пересборка зависимостей.

### Фаза 3. Рендер следующего поколения — начата
- [x] Шейдерный слой `shader.rs` (валидация GLSL 110/120, рефлексия, библиотека,
      standard material shader, 11 тестов).
- [x] GL-рендерер: шейдерный путь GL2 + fallback на fixed-function
      (`platform_gl.rs`, T-024; живая проверка — полный гейт в конце смены).
- [x] `RenderScene::record` (транзакционная валидация+запись команд),
      валидация `CommandBuffer`.
- [x] Освещение/нормали: lit-шейдеры + GL lit path с fallback (T-032; нативная
      проверка — полный гейт в конце смены).
- [ ] Несколько проходов/`matpass`, скайбокс, тени, UI-рендер draw list (UI-054).
- [ ] Современные контексты/бэкенды (WGL/GLX core, Vulkan/DX12 — по ADR),
      macOS-адаптер.
- [ ] Нагрузочные/визуальные проверки, скриншот-тесты.

### UI-направление (ADR-012, исследование `docs/UI_RESEARCH.md`)
- [x] UI-050 `ui_core` (UiInput/UiId/UiMemory/DrawList+UiBatch/SideEffects,
      input routing, темы, clip-стек, headless-тесты) — ветка Arena 346d369 +
      ревью-фиксы UI-050b, 28 тестов.
- [x] UI-051 текст UI (FontAtlas/layout_text → квады, TextShaper facade, DPI,
      push_shaped_text + атласы в UiDrawList) — `ui_text.rs`, T-051a кернинг.
- [x] UI-052 `ui_immediate` (`Ui`, button/checkbox/slider, фокус/клики/drag,
      честные `ResponseFlags`).
- [x] UI-053 `dock` модель (split-дерево, панели, tabs, floating, JSON);
      UI-053b отрисовка/drag мышью — остаётся.
- [x] UI-054 `ui_render` (UI-054a headless software blend/scissor/атласы;
      UI-054b GL `Renderer::submit_ui`, живой GL-чек).
- [x] UI-055/056 `ui_hud` retained (generational tree, anchor/flex layout,
      hit-test, JSON; tween/sequence/spring, pause/resume, HudData/HudBinder).
- [x] UI-057 `node_editor` (pan/zoom на GA-камере, ноды/порты/связи с
      проверкой циклов, hit-test, drag, marquee, link-drag, minimap).
- [x] T-053 `ui_ga` (GA-адаптер UI: точки/transform/clip/hit-test; интеграция
      в `ui_core` — T-053b).
- [x] DEMO-002: играбельное 3D-демо `examples/arena_demo.rs` с главным меню
      (Play/Controls/Quit), HUD, паузой и результатом; ручной прогон/скриншоты.

### Фаза 4. Игра, UI, тулинг — частично
- [x] Scene JSON (schema 1, транзакционная загрузка, ID/transform инварианты),
      Headless DoodleJump, UI Button/Slider/layout, TextLayout/FontAtlas.
- [x] Контентные узлы: CheckerTexture, NoiseTexture, TextTexture, AssetNode
      (native/image/obj).
- [ ] UI draw list / UI-узлы графа (T-030), render graph nodes (T-031).
- [ ] Редактор графов и инспектор (ADR-010).
- [ ] Консольный тулинг: bake-команды, валидаторы, воспроизведение графов и
      аудио, упаковка ассетов (частично: import/export/pack/unpack/audio).
- [ ] DSL/скриптовый слой графов (T-036), плагины (T-038), execution backends
      fixed-step/frame-barrier (T-035).

### Фаза 5. Платформы и релиз
- [ ] Консоли/мобильные/macOS адаптеры (stub → реальные), CI-матрица.
- [ ] **T-067 (30.12.2026): кроссплатформенная компиляция игры/движка
      (ПК / Mobile / Console)** — ядро и игра компилируются под Windows/Linux
      (WSL позже), мобильные (Android/iOS) и консольные цели через
      `platform_*.rs`/`#[cfg]`-адаптеры; игровой/инструментальный код не
      зависит от Win32 напрямую; каждая цель имеет чек-лист сборки/запуска и
      известные заглушки (macOS/консоли/мобильные требуют SDK/лицензий).
      Приоритет сейчас — Windows UI/тулинг; WSL/Linux-тесты — позже.
- [ ] Опорная машина/окружение зафиксированы: `docs/ENVIRONMENT.md`
      (Windows 11 Home Build 26100, i5-12490F, 16 GiB, RTX 3060 12 GiB,
      Rust 1.95.0 + 1.70.0, VS 2022 17.14.5, WSL 3.0.5.0 Ubuntu 2).
- [ ] Проприетарная лицензия (решение ADR-008), чистая инвентаризация
      зависимостей/происхождения.
- [ ] Воспроизводимая релизная сборка/упаковка, версия 1.0, миграция
      пользовательских данных, вывод легаси C++ из активного дерева после
      паритета.

## Планирование по фактическим длительностям (29.12.2026)

По таблице смены `docs/shifts/2026-12-29.md` (фактические метки/коммиты):
- Владелец: приёмочные проверки/ревью и мелкие правки — обычно <1–2 мин на
  задачу; документация/разбор легаси — 1–3 мин.
- Субагент: небольшая задача с новым файлом/модулем (shader, GL shader path,
  audio IO, OBJ) — 1–7 мин; планировать следующие задачи от этих фактов, а не
  от «ощущения сложности».

## GA (Geometric Algebra) — ЦЕНТРАЛЬНЫЙ математический аппарат движка

Решение владельца продукта (ADR-011): GA — не допфича и не альтернатива
кватернионам, а основной матаппарат, под который адаптируются свет, звук,
меши, анимация, сцена, камера, редактор и узлы. `Vector3`/`Quaternion`/
`Matrix4` — только граница (GPU/форматы/platform) и compatibility на миграцию.

- [x] T-040: ядро `ga.rs` — PGA3D, корректное геометрическое произведение/
      клин/контракция/reverse/norm, моторы (поворот/перенос/композиция/
      обратный/matrix/quaternion/slerp), PGA-конверсии; тесты.
- [x] T-041: GA-узлы графа (ConstantMultivector/GeometricProduct/Wedge/
      VersorTransform/ConstructMotor/Slerp/TransformPoint) + `Value`/JSON.
- [x] T-042: моторы в `spatial.rs`, Doppler-фактор и скорость звука (30.12).
- [x] T-043: границы `math.rs ↔ GA` (конверсии/тесты).
- [x] T-044a/b/c: камера, Renderable/Scene (`Mat4` — граница GPU), GA-меши
      (`transformed(&Motor)`, нормали) — 29–30.12.2026; T-044d (render-узлы)
      и анимация/сцена — остаются.
- [x] T-045: звук/пространственные формулы на GA (spatial).
- [ ] T-046: GA в DSL/редакторе/нодах (расширение).
- [x] T-048/T-049: CPU PoC кросс-доменных GA-операторов: `ga_acoustics.rs`
      («звук × меш пространства») и `ga_lighting.rs` («свет × геометрия/
      материал») — 30.12.2026; формальная спецификация — `docs/GA_OBJECT_ALGEBRA.md`,
      ADR-013.
- [ ] T-047/T-051/T-052: GA-объектная алгебра (GaValue/GaField/GaOperator,
      доменные роли, сериализация), GA-поля в Value/узлах/редакторе, тайлы/
      производительность/GPU-граница.
- Приоритет: P0, выше большинства задач; легаси-код только как справка по
  идеям, баги легаси (таблица знаков, wedge, slerp моторов) не копировать.
- [ ] Анимация/риг на PGA3D (30.12.2026): исследование `docs/ANIMATION_RESEARCH.md`,
      ADR-014 (`docs/ADR/ADR-014-animation-rig-pga.md`); задачи T-062b..g (FBX
      материалы/скелет/анимации/профилирование), T-070..T-082 (математика
      Motor blend/DQS, SkeletonAsset/Pose, CPU LBS+DQS, GPU LBS/DQS palette,
      клипы/state machine/события/root motion, IK, morph, retargeting/сжатие,
      hardening). Цель DEMO-003a: герой/NPC с idle/walk/attack, look-at.

## Gate-критерии релиза (из RUST_MIGRATION + дополнения владельца)
- Все гейты зелёные на Windows/Linux/macOS и MSRV.
- Нет crate-зависимостей; `unsafe` только в платформенных модулях.
- Звук real-time безопасен; рендер проходит пиксельные проверки на целевых
  бэкендах.
- Документация, CHANGELOG, THIRD_PARTY, лицензия актуальны.
- Чистая сборка с чистого checkout и воспроизводимый артефакт.
