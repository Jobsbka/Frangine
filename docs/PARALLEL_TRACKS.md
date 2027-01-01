# 3Tone — параллельные треки разработки (01.01.2027 21:15 GMT+3)

Правило: **1 paid-слот** (интеграции/критический путь) + **пул free-агентов**
(параллельные треки на непересекающихся файлах). Каждый трек имеет
владельца (ответственного агента), ТЗ в `docs/tasks/`, список разрешённых
файлов и критерии приёмки; владелец ревьюит/принимает и обновляет доску.

| Трек | Цель | Сейчас в работе | Следующее |
| --- | --- | --- | --- |
| **T1. LAN-кооп локации** (P0) | Два левелдизайнера в LAN одновременно правят локацию, видят друг друга и сохраняются | paid: **T-288** (старт после T-298) — сессия в редакторе; готово: T-285/287/291/292/293/295 (`collab.rs` v3, lease/preview, chunked snapshots 4 МБ, host local edit/replace, UDP smoke) | T-289 UI/presence, живой прогон на 2 машинах с дизайнером; T-290 LAN/relay/комментарии |
| **T2. Лимиты и продакшн-качество** (P0/P1) | Убрать искусственные dev/art-лимиты, сохранить safety | free: **T-298** (editor limits, beam), **T-299c** (mesh/morph/FBX/native_asset, iceman-contributor), **T-300b** (point lights 16, iceman-free) — done; **T-303a** (GA registry, deepseek-free); **T-294a** (scenario core, iceman-free) | T-300c boxing SetLighting (clippy), T-296b influences 4/8, T-302 JSON cleanup, T-298b UI поиск/скан |
| **T3. GA-мультибекенд** (P1) | Свой GA IR/lowering/CPU/GPU/OGON/алиасы | free: **T-303a** (реестр/выбор бекендов, CPU facade, deepseek-v4.1-free); готово: T-270..284, T-295 (смежное) | T-303b настоящий CPU SIMD/параллелизм + IR multi-blade/ops; T-304 GPU драйвер `platform_*.rs`; T-305 SPIR-V/Metal/DXIL |
| **T4. Story/Scenario IDE** (P1) | Сценарист работает в полноценном документе сценария/IDE, а не в Word | free: **T-294a** (движковое ядро `scenario.rs`, iceman-free) | T-294b OGON-сериализация/CLI; T-294c Story workspace UI (главы/сцены/цели/диалоги/предпросмотр); харнесс `dialogue.rs` |
| **T5. Редактор/CJM** (P0/P1) | Project Manager, OGON-first, слои анимации/аудио/материалов/ассетов, IDE | готово: T-221/222/282/283/286/298 (лимиты); ждёт T-298 → T-288 | T-289 UI сессии/presence; T-294c Story; T-046/T-098/T-099 GA в граф/DSL; Animation/Audio/Materials/Audio workspaces |
| **T6. Релиз/доки/качество** (P0) | Гейты, документация, лицензия T-009, release build/smoke | после стабилизации волны — полные гейты владельца; T-009 решение владельца | T-285 release docs (README/ARCHITECTURE/RUST_MIGRATION/CHANGELOG), feature freeze 02.01 13:00, финальные гейты 18:00–20:00 |

## Правила ведения треков
- Не более 1 paid-агента одновременно; free-агенты — сколько нужно, но
  файлы задач **не пересекаются** (список в ТЗ; при пересечении — очередь).
- Каждая задача: ТЗ + строка в `docs/TASKS.md` + отчёт по Agents.md;
  владелец проверяет фактические команды/тесты, а не отчёт на слово.
- Приоритет при конфликте слотов: T1 (LAN-кооп) → T2 (лимиты/стабильность)
  → T3/T4 (широкие треки) → T5 → T6. Paid-слот всегда отдаётся
  интеграционной задаче критического пути (сейчас T-288), free-слоты —
  независимым модулям/трекам.
- Каждый возврат агента: быстрый review → приёмка/возврат → сразу
  следующий батч на освободившийся слот; не оставлять слоты простаивать.

## Снимок 01.01.2027 21:30 GMT+3

- **T1 LAN-кооп:** движок готов (`collab` 35 / `location_ops` 31 /
  `platform_net` 7), paid **T-288** (редактор) в работе; дальше T-289
  (UI/presence + прогон на 2 машинах).
- **T2 Лимиты:** готовы T-296a/T-297a/T-298/T-299a/T-299b/T-299c/T-299d/
  T-300a/T-300b; в работе **T-299e** (beam); очередь T-300c (boxing),
  T-296b (influences 4/8), T-302 (JSON cleanup — владелец).
- **T3 GA/GPU:** T-303a/b (registry, CPU fallback/batch, `ga_backend` 82)
  готовы; **T-304a** (`platform_cuda.rs`, iceman-free) и **T-304b1**
  (PTX kernel ABI, deepseek-free) в работе; далее T-304b2 (реальный
  GPU runtime/parity/`run-ga --gpu`), T-305 (AMDGPU/HSA, autotune).
  Решение владельца: SPIR-V/Vulkan не используются; CPU — только
  эталон/fallback.
- **T4 Story:** T-294a (`scenario.rs` 14) готов; **T-294b** (OGON
  сериализация) в работе; далее T-294c Story IDE.
- **T5 Редактор/CJM:** Project Manager/OGON/лимиты готовы; T-288/T-289
  далее; Story/Developer IDE, Animation/Audio/Materials слои — план.
- **T6 Релиз/доки:** T-306 выполнена **владельцем** (README/RUST_MIGRATION/
  CHANGELOG/ARCHITECTURE); журнал/RELEASE_READINESS обновлены; полные
  гейты — после стабилизации волны; T-009 лицензия — решение владельца;
  feature freeze 02.01.2027 13:00, финал 18:00–20:00, дедлайн 21:00.
- Роль-правило: субагенты — только код/тесты/инженерные проверки;
  документация, ревизии, CJM, roadmap, приёмка — владелец. Т-306-агенту
  запрещено (отменён до правок).
