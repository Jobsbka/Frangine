# T-306 — DOC-003: релизная документация (README/RUST_MIGRATION/CHANGELOG/ARCHITECTURE) (free `opencode/deepseek-v4.1-flash-free`)

Причина: `docs/RELEASE_READINESS.md` (T6): релизные документы отстали от
фактического состояния (OGON-first, редактор workbench/viewport/Project
Manager/Location OGON, LAN-co-op сессия, лимиты, GA-backend статус,
production-hardening). Нужно привести корневые доки в соответствие с
фактами без завышенных обещаний.

## Ограничения
- Файлы (только они): `README.md`, `RUST_MIGRATION.md`, `CHANGELOG.md`,
  `docs/ARCHITECTURE.md`. Без кода/прочих docs/git/тестов/конфигов.
- Никаких заявлений о неготовых функциях как о готовых: явно разделять
  «сделано/принято» и «в работе/план»; не выдумывать точные числа тестов,
  если не подтверждены в документах; писать по фактам `docs/TASKS.md`,
  `docs/shifts/2026-01-01.md`, `docs/RELEASE_READINESS.md`,
  `docs/CJM_PRODUCT_GAPS.md`, `docs/LIMITS_AUDIT.md`,
  `docs/LOCATION_COOP_DESIGN.md`, `docs/GA_BACKEND_STATUS.md`.
- Russian docs (как существующие), UTF-8 без mojibake, без мусорных
  маркеров/отчётов; не ломать ссылки/структуру, не удалять полезную
  историю; обновить устаревшие фрагменты, а не переписать всё с нуля без
  необходимости.
- Zero code changes; не запускать тяжёлые гейты; можно проверить
  `git diff --stat`/текст.

## Задача
1. `README.md`: актуальная картина: what is 3Tone (engine + editor +
   tools, zero-deps Rust), OGON как основной формат графов/сцен/ассетов/
   проекта/IR (JSON — только внешний импорт/экспорт, если оставлен),
   редактор (workspaces Мир/Узлы/Локация/Риггинг/Ассеты/Диагностика,
   Project Manager с папкой проекта, viewport direct manipulation, RU/EN),
   GA-native backend (IR/lowering/Clifford/OGON/aliases/CPU fallback;
   реальный CUDA/GPU-путь — in progress T-304, без фейковых заявлений),
   LAN-co-op локации — in progress (T-288/T-289; концепция есть, не
   объявлять готовым!), CLI-команды (кратко актуальные), гейты/MSRV,
   ссылки на docs.
2. `RUST_MIGRATION.md`: обновить статус миграции/архитектуры: Rust-крейт
   как целевая база, OGON/GA-backend/редактор/Project Manager, удалённые
   legacy/demo-планы (DEMO-004 снят, фокус движок/редактор/системы),
   актуальные ограничения (GPU-драйверы в работе, Story/Developer IDE,
   animation/audio слои — план).
3. `CHANGELOG.md`: добавить секцию по сменам 31.12.2026–01.01.2027
   (T-193..T-268 hardening, T-221/T-222 редактор, T-269..T-276 OGON/GA,
   T-277..T-284 CLI/OGON-сцена/GA CLI, Project Manager T-282/T-283/T-286,
   лимиты T-296..T-300, T-285..T-295 co-op движок, T-294 Story core,
   T-304 GPU in progress); формат — как в существующем CHANGELOG (не
   ломать старые записи); без ложных «принято», если задача ещё
   in-progress.
4. `docs/ARCHITECTURE.md`: обновить разделы о форматах (OGON-first,
   JSON внешний обмен), GA-native backend (модули/слои/бекенды/граница
   GPU), редакторе/Project Manager/сессиях, ограничениях и плане; ссылки
   на актуальные docs.
5. Проверка: просмотреть diff, убедиться в отсутствии противоречий
   (например, не писать, что GPU уже работает или co-op готов, пока это
   in-progress), UTF-8, без случайных изменений кода/чужих файлов; отчёт
   по Agents.md (файлы/что изменено/риски). Без md-отчётов в repo.
