# 3Tone — ревизия готовности к релизу и приоритеты

Дата ревизии: **01.01.2027 18:45 GMT+3**.
Горизонт: окончание смены **03.01.2027 01:00 GMT+3** (продлена на +4 часа решением владельца 02.01 ~08:40 из-за простоя 04:00–08:00; фриз 03.01 00:00) — остаётся **~16 ч 15 мин**.
Ревизия построена на фактах: `docs/TASKS.md`, журналы смен, git-история,
полные гейты 17:30–17:47 01.01.2027 и метриках дочерних сессий
OpenCode API (создание/завершение, модель, длительность) за 30.12–01.01.
CJM-ревизия ролей/слоёв редактора и план расширения:
`docs/CJM_PRODUCT_GAPS.md` (01.01.2027 19:15).

Дополнение 19:15: в критический путь добавлены **Project Manager/Save As**
(редактор не должен жить в `%TEMP%`) и **локальный движок онлайн-сессии**
(T-285, `collab.rs`); полный «GA-блендер», Story/Developer IDE, Animation/
Audio/Materials-слои вынесены в P1/P2 следующего цикла — в оставшиеся ~25 ч
делаем фундамент без халтуры.

## 1. Что уже сделано с 30.12.2026

- **30.12.2026** — широкий фундамент: GA-ядро (PGA/CGA, `GaValue`/`GaField`,
  камера/сцена/меши на моторах, spatial), UI-стек (`ui_core`, `ui_text`,
  `ui_immediate`, `ui_dock`, `ui_node_editor`, `ui_render`, `ui_hud`,
  `ui_hud_anim`), редактор EDITOR-001, физика/коллизии/character controller,
  камеры, NET-001..004 (транспорт/репликация/лобби/loopback), рендер
  (шейдерный lit-путь, planar reflection, частицы, свет), FBX-импорт
  (материалы/иерархия/скины/анимации), skeleton/skinning/morph/animation/IK/
  retarget/compression, аудио-пайплайн, ENV-001/native scene, локализация,
  GUI-редактор с rigging/CommandHistory. Принято 54 строки TASKS с датой
  30.12 (плюс задачи, закрытые без даты в примечании).
- **31.12.2026** — срез качества: fmt/clippy/MSRV/rustdoc-долг закрыт до 0,
  кэш GL-программ/hot-reload, детерминированный физический солвер,
  CommandHistory, IK, CLI-валидаторы, X11/fullscreen WIP, документация.
  К концу 31.12: `cargo test --lib` — **1790 passed, 0 failed, 5 ignored**;
  examples 11/70/43/48; гейты зелёные.
- **01.01.2027**:
  - T-144 `collision3d` принят (GJK sweep + penetration solver, 30 тестов);
  - ударная партия **T-193..T-268** (70+ модулей production-hardening:
    валидация/лимиты/NaN/Inf/переполнения/детерминизм/typed-ошибки/тесты);
  - редактор **T-221/T-222**: workbench (World/Nodes/Location/Rigging/Assets/
    Diagnostics, Outliner/Viewport/Inspector/bottom dock, RU/EN, 1024×640 и
    1280×800), viewport direct manipulation (picking/selection/гизмо
    Move/Rotate/Scale, snap, Inspector, Undo/Redo, Save/Load, F/Home);
    **принято живым прогоном владельца 17:34–17:45**; minimap удалён;
  - **OGON v1**: `ogon.rs` (29 тестов), `Graph`/`Value` ↔ OGON + CLI
    `inspect-ogon`/`convert-graph` + `.ogon` в `validate-graph`/`run-graph`
    (T-277: `ogon_graph.rs`, 18 тестов, bins 15);
  - **GA-native backend**: `ga_backend/` IR/lowering/nvptx/cpu_simd/runtime
    (46 тестов), `ga_clifford.rs` (12), RU/EN alias-слой (17),
    OGON-мост IR (`ogon_bridge.rs`), локализация ошибок RU default/EN;
    T-279 закрыл lowering GA→scalar/`ret`, guards runtime, `Exp`; ждёт
    приёмочных тестов T-281;
  - `font.rs` hardening (15 тестов), восстановление кодировки `mesh_edit.rs`,
    clippy-чистка examples/editor и `main.rs`.
- **Гейты 01.01.2027 17:30–17:47** (полный прогон владельца):
  - `cargo fmt --check` — exit 0;
  - `cargo clippy --all-targets -- -D warnings` — 0 ошибок;
  - `cargo test --lib` — **2167 passed, 0 failed, 4 ignored** (+377 к 31.12);
  - `cargo test --bins` — 13 passed; `cargo test --examples` — 11/113/43/48;
  - `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets` — exit 0;
  - `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps` — exit 0;
  - `native-render-check`, `headless-smoke-no-audio 5`,
    `native-smoke-no-audio 5` — exit 0.
- Коммит `3259a84` (89 файлов, +51271/−4251, включая документы) +
  merge `fa7f832` + docs `b723a0c`; `main == origin/main`.

Итог: **ядро движка, редакторский workbench, тулинг, локализация и
формальная дисциплина качества — на релизном уровне**. Не готовы к релизу
стыки форматов (OGON-first), инструментальная экспозиция GA-backend,
финальная релизная упаковка/документация и решение по лицензии.

## 2. Что в работе на 18:45 01.01.2027

| Задача | Статус | Слот | Что осталось |
| --- | --- | --- | --- |
| T-277 OGON Graph/Value + CLI | done (needs-review) | paid DeepSeek | принят после полного clippy (блокировался T-278) |
| T-279 GA-backend lowering/runtime | done (нужны тесты) | beam | T-281: приёмочные тесты projection/ret/runtime/Exp/Clifford |
| T-278 NativeScene ↔ OGON | в работе (38 мин) | iceman-contrib | финиш/ревью, устранить clippy-замечания `native_scene.rs` |
| T-280 NativeAsset ↔ OGON | в работе (18 мин) | beam | финиш/ревью |
| T-281 тесты T-279 | в работе (16 мин) | lightning | финиш/ревью |
| T-282 проект редактора в OGON | в работе (14 мин) | paid DeepSeek | финиш/ревью, живой тест Save/Load `.ogon` |

## 3. Скорость и надёжность исполнителей (факты 30.12–01.01)

Данные API дочерних сессий (длительность = updated − created; включает
неудачные/пустые попытки):

- **30.12**: 108 дочерних сессий, 1502 агент-мин (~25 агент-ч), средняя 14 мин.
- **01.01** (до 18:40): 153 сессии, 1653 агент-мин (~27,6 агент-ч), средняя 11 мин.
  Полезная работа ~1530 агент-мин; потери ~120 мин (7%): 13 OpenRouter-пингов
  и toolcall-сессия (~96 мин, 0 результата), провал T-274 на lightning (25 мин).
- **Пиковая пропускная способность 01.01**: 84 принятых строки TASKS за
  ~4 ч (13:52–17:47) при 5–7 параллельных агентах; ~6,5 агент-эквивалентов
  одновременно; среднее ~18 агент-мин на принятую строку (модульные
  hardening-задачи; интеграционные дороже).

| Модель/провайдер | Сессий 01.01 | Медиана | Среднее | Вывод |
| --- | ---: | ---: | ---: | --- |
| DeepSeek paid | 13 | 15 мин | 19 мин | основной слот: интеграции, API/CLI, редактор, сложные задачи; ~100% результат |
| cheapseek beam | 19 | 11 мин | 11 мин | надёжный рабочий конь: модули, мосты, тесты; требуется явный критерий «новые тесты» |
| cheapseek iceman-contrib | 27 | 8 мин | 9 мин | самый быстрый стабильный: модули/мосты; длинные задачи до 38 мин |
| opencode iceman-free | 16 | 7 мин | 9 мин | быстрые точечные задачи/фиксы |
| lightning free | 13 | 15 мин | 16 мин | алгоритмы/тесты/rustdoc; крупные правки рискованны (провал T-274) |
| Gemini flash-lite | 17 | 5 мин | 7 мин | быстрые мелкие фиксы; дневная квота 500 исчерпана |
| zai glm-4.7-flash | 5 | 18 мин | 16 мин | резерв для средних задач |
| crux-alpha-free | 4 | 67 мин | 39 мин | медленный; не ставить на критический путь |
| OpenRouter free | 13 | 2–50 мин | — | 0 пользы: лимит free-models-per-day/цикл toolcall; исключить |
| groq/opencode-go | 3 | 0 | 0 | TPM 8000/подписка не работает; не планировать |

**Скорость владельца (факт 01.01)**: живая приёмка редактора ~11–12 мин,
полные гейты ~4–5 мин, коммит/merge/push ~5 мин → ~20–25 мин на приёмку
батча из 4–6 параллельных задач. Узкое место — не агенты, а ревью,
интеграция и живые проверки; поэтому батчи должны быть по 4–6 задач с
непересекающимися файлами и одним ответственным за финальный clippy.

## 4. Релизный объём и что критично (P0)

Рекомендуемый релизный срез (Windows x64 + headless; Linux CI остаётся
проверкой сборки): ядро движка + CLI + редактор (World/Location/Nodes/
Rigging/Assets/Diagnostics) + OGON-first форматы + GA-backend CPU-путь с
типизированным GPU-контрактом. Демо, сети как продуктовая фича, macOS,
консоли, мобильные и продвинутый DCC-функционал в релизный блокер не входят.

### P0 — критический путь до релиза

1. **Закрыть текущую волну OGON/GA** (T-277/278/279/280/281/282):
   ревью, исправление clippy в `native_scene.rs`, полный прогон, коммит.
   Ожидание: 2–3 батча по 20–30 мин + приёмка ~20 мин.
2. **OGON-интеграция сцены/редактора/CLI (T-283, paid, ~15–20 мин)**:
   `convert-scene`/`inspect-scene` для `.ogon`, Location Save/Load в
   редакторе на `.location.native.ogon` через T-278, JSON — импорт/обмен;
   живой тест редактора.
3. **GA-backend как инструмент (T-284, paid/beam, ~15–20 мин)**:
   CLI-команда inspect/validate/run для OGON IR через lowering → CPU
   backend → runtime; явный typed отказ GPU (`DriverUnavailable`);
   end-to-end тест на модуле из OGON-файла.
4. **Релизная документация и формат (T-285, free, ~10–15 мин)**:
   `OGON` спецификация/схемы в `docs/`, обновления `README.md`,
   `ARCHITECTURE.md`, `RUST_MIGRATION.md`, `CHANGELOG.md`; политика
   JSON-импорта; команды CLI/редактора.
5. **Лицензия/проприетарный статус (T-009)** — решение владельца
   обязательно до внешнего релиза; нельзя делать частично/молча.
6. **Релизная гигиена**: `cargo build --release`, smoke релизного бинаря,
   полные гейты (fmt/clippy/lib/bins/examples/MSRV/rustdoc/native smoke/
   headless), живая приёмка редактора 1280×800/1024×640 RU/EN, чистый
   `git status` (кроме пользовательских ассетов), push, automation.

### P1 — сразу после P0 / если остаётся время до feature freeze

- **T-286**: ревизия T-120/T-128 (NET-003/004): независимый аудит +
  исправления или явная пометка «экспериментально» в документации релиза.
- **T-287**: закрытие хвостов ассетов: T-039b (интеграция LZ в 3PAK),
  T-062g (профилирование/память `cat.fbx`), статус T-062 (a..e done, f/g later).
- **T-288**: редактор — быстрый UX-проход после OGON: все workspace,
  подсказки/обрезка, отсутствие регрессий, скриншоты 1280×800/1024×640 RU/EN.
- **T-289**: точечные дыры рендера/графа, реально влияющие на релиз
  (проверить T-031/`T-007`: что из этого уже закрыто T-024/T-032/T-058/T-064,
  а что действительно осталось).
- **T-290**: решение по EDITOR-005 (animation timeline/dope sheet): либо
  явно вынести за рамки релиза и зафиксировать в README/roadmap, либо
  сделать минимальный production-срез, если владелец считает это блокером.

### P2 / полировка / после релиза (не блокировать релиз)

- Исследования и R&D: T-088 (CGA ткани), T-089/T-094/T-095 (STA/GA-ML),
  T-093 (гибридный рендер), T-052 (GA-поля/параллелизм), T-084/T-085
  (обобщённое GA-ядро/производительность), T-076/T-086 (GPU Motor-путь).
- Расширения: T-038 плагины, T-036/T-037 DSL/shader DSL, T-035b sandbox,
  T-046/T-098/T-099/T-100 (GA в DSL/узлах/доменных операторах/UI).
- Анимация/ассеты после релиза: T-062f (FBX morph), T-077 (morph targets),
  T-079/T-080/T-081/T-082 (FABRIK/retarget/compression/animation harden).
- Кроссплатформенность/сети как продукт: T-008 macOS, T-067 консоли/мобильные,
  NET-006/NET-007 Zenix.
- Редактор-полировка: EDITOR-007..011 (interop/UV/advanced modeling/
  automation), DEMO-003/DEMO-003a/UI-061 — архив/отмена, если не нужны.

## 5. Очередность и расписание до 02.01.2027 21:00

- **18:45–22:00 01.01**: завершить T-278/280/281/282; принять T-277/279
  (после T-281); полные гейты; запустить T-283 (OGON сцена/CLI/редактор),
  T-284 (GA CLI), T-285 (документация); ревью/коммит.
- **22:00–02:00**: вторая волна — T-286 (аудит сети), T-287 (ассеты),
  T-288 (редактор UX/живой прогон), решение по T-290; полные гейты/коммит.
- **02:00–09:00**: добор P1, релизная документация/лицензия, `cargo build
  --release` + smoke; закрыть хвосты; **feature freeze в 13:00 02.01**.
- **13:00–18:00 02.01**: только стабилизация/регрессии/живая приёмка
  редактора и CLI; никаких новых фич.
- **18:00–20:00 02.01**: финальные гейты, коммит, push, журнал смены,
  проверка automation следующей смены (03.01.2027 13:00 Europe/Moscow).
- **20:00–21:00**: буфер на аварию.

## 6. Требует сверки в `docs/TASKS.md` (устаревшие/дублирующие строки)

- T-007, T-010, T-030/030b, T-031 — покрыты/перекрыты более новыми задачами;
  нужно закрыть или переформулировать остаток.
- T-044 (все подзадачи T-044a..d done), EDITOR-004 (реализовано T-193/
  T-221), EDITOR-006 (реализовано T-222), NET-002/003/004 (дублируют
  T-120/T-128 и коммиты 30.12–31.12) — привести статусы к факту.
- T-039 — оставить только T-039b; T-062 — оставить T-062f/g; T-083/T-087/
  T-097 — проверить фактический остаток или закрыть.
- DEMO-003/DEMO-003a/UI-061 — решить: архив/отмена (фокус — движок/редактор/
  системные инструменты).

## 7. Аддендум 01.01.2027 21:30 GMT+3 (фактическое состояние волны)

- **Завершено и проверено по модульным тестам:**
  - OGON/GA/редактор: T-277 (`ogon_graph` 18), T-278 (native_scene 25),
    T-279/T-281b (`ga_backend` 59→82, `ga_clifford` 17), T-280 (24 в
    изоляции), T-282 (editor 120 в изоляции), T-283 (bins 21, editor 122),
    T-284 (CLI inspect/run-ga), T-286 (Project Manager, editor 132).
  - Co-op движок: T-285/287/291/292/293/295 — `collab::` 35,
    `location_ops::` 31, `platform_net::` 7; v3 chunked snapshots до 4 MiB,
    lease/preview, host local edit/replace, UDP smoke.
  - Лимиты: T-296a (rig joints 256 + GPU boundary docs), T-297a (env +
    `DEFAULT_SKY_TEXTURE_SIZE=256`; 19 + 25), T-298 (editor 132), T-299a
    (dialogue 88/DSL 44), T-299b (audio 9/32/27/15), T-299c (mesh 62,
    morph 12, FBX 108), T-299d (animation 56/34/33), T-300a/b (render
    point lights 16; shader 29/render 56/platform_gl 31; остался T-300c
    boxing SetLighting).
  - Story core: T-294a `scenario.rs` 14 тестов.
  - GA backend инфраструктура: T-303a registry (`ga_backend` 70), T-303b
    CPU batch/parallel fallback (`ga_backend` 82) — последний CPU-батч.
  - Документы: T-306 выполнена владельцем (README/RUST_MIGRATION/CHANGELOG/
    ARCHITECTURE), обновлены RELEASE_READINESS/CJM/LOCATION_COOP/LIMITS/
    PARALLEL_TRACKS/журнал смены.
- **В работе прямо сейчас:** T-288 (paid — LAN-сессия локации в редакторе),
  T-304a (iceman-free — `platform_cuda.rs`, реальный PTX на RTX 3060),
  T-304b1 (deepseek-free — валидный PTX kernel ABI), T-294b (iceman-contrib
  — Scenario OGON), T-299e (beam — core limits).
- **Следующие шаги после возврата агентов:**
  1) принять T-304a/b1 и запустить T-304b2 (реальный `GpuRuntime`/
     `execute_module_gpu_batch`, GPU↔CPU parity, `run-ga --gpu`);
  2) принять T-288, запустить T-289 (UI сессии/presence + LAN-приёмка на
     двух машинах с дизайнером);
  3) закрыть clippy/test debt волны (T-300c boxing, render large_enum_variant,
     fbx/morph/platform_net/shader замечания), выполнить T-302 (JSON-cleanup
     по решению владельца), T-296b (influences 4/8 — отдельно);
  4) полные гейты владельца (fmt/clippy/lib/bins/examples/MSRV/rustdoc/
     native smoke), коммит/пуш, обновление журнала/automation;
  5) после стабилизации — T-294c Story workspace, T-304b2/T-304c GPU
     AMDGPU/HSA, T-305, слои редактора (CJM).
- **Дисциплина ролей:** документация, ревизии, CJM, roadmap и приёмка —
  только владелец; субагенты получают исключительно инженерные задачи с
  кодом/тестами и запретом на массовые PowerShell-перезаписи файлов
  (инцидент T-292 с восстановлением из snapshot-объектов OpenCode).
- **Гейты:** после 17:47 полный прогон не делался; числа выше — из
  модульных отчётов; финальный полный прогон обязателен после завершения
  активных задач и до коммита волны. До дедлайна 02.01.2027 21:00 ещё
  ~23,5 часа; feature freeze 02.01 13:00 сохраняется.


## 8. Срез 02.01.2027 01:05 GMT+3 (волна 02.01)

- **LAN-кооп (живой тест владельца):** две машины — запуск сессии, join
  гостя, редактирование локации, перемещение объектов и получение удалённых
  изменений работают; сохранение/автосейв/lease/host-only/reconnect ещё не
  проверены вживую.
- **Сделано и принято:** T-294c Story workspace (editor 166), шрифты/DPI-читаемость
  редактора, T-296b influences 4→8, T-088 CGA tissue R&D, T-078 IK
  (ik_chain 49), T-290a co-op token/rate-limit/net_sim (collab 48,
  location_ops 31, net_sim 22, platform_net 7), T-303d CPU batch/CLI backend
  (bins 24), T-303e lowering optimizer (18 415→5 008 инстр., -72.8%),
  T-305a AMDGPU/HSA honest skeleton, T-312..T-316 CGA-CUDA витрины/бенчи/пиво.
- **Гейты (02.01 01:03–01:06):** fmt ok; clippy --all-targets -D warnings ok;
  test --all-targets: lib **2495 passed, 0 failed, 4 ignored**, bins 24,
  editor 166, iso_rpg 43, lan_demo 48, arena_demo 11; MSRV 1.70 ok;
  cargo doc ok; headless-smoke 8/profile 4, native-smoke 3/native-profile 3,
  native-render-check ok.
- **Документация:** новый `docs/ROLES_CJM_GAPS.md` (~40 ролей, CJM
  мейнстрима, карта прорех T-317..T-337) + **поправка владельца: T-338
  встроенный GA-Blender (свой GA-DCC внутри движка) — утверждённая P0-фича**,
  внешние DCC/форматы — только мост для легаси.
- **Решение владельца 02.01 ~01:10:** feature freeze — **02.01.2027 20:00
  GMT+3** = дедлайн 21:00 минус 1 час (не 13:00). После фриза —
  только стабилизация/релиз/гейты/доки; новые фичи (T-338 GA-DCC, T-317+)
  идут после релиза/по плану.
- **Волна 0958491 запушена 02.01 ~01:07** (gates fmt/clippy/test 2495/24/
  editor 166/43/48/11/MSRV/doc/smokes зелёные); release-editor в
  `D:\\Frangine-lan` пересобирается из 0958491.
- **В работе (до feature freeze 20:00):** T-290c (free iceman-contributor: проброс
  `--session-token`/invite в editor CLI), T-303f (free iceman-free: реальные
  SIMD-ядра AVX2/SSE/NEON в platform_simd + ga_backend); затем приёмка,
  локальные проверки, финальные гейты, release-сборка/повтор smoke,
  обновление журнала/automation, push. T-302c/T-076/T-290b — после
  приёмки T-290c/T-303f или после релиза.


## 9. Срез 02.01.2027 02:57 GMT+3 (волна 02.01b, gates green)

- **Гейты (02.01 02:56–02:57):** fmt ok; clippy --all-targets -D warnings ok;
  test --all-targets: lib **2683 passed, 0 failed, 4 ignored**, bins 27,
  editor 176, iso_rpg 43, lan_demo 48, arena_demo 11; MSRV 1.70 ok;
  cargo doc ok; headless-smoke 8/profile 4, native-smoke 3/native-profile 3,
  native-render-check ok.
- **Принятые задачи волны:** T-290c, T-302c, T-303f/g/h, T-305a, T-338a1/a2,
  T-324a/b, T-317a/b, T-328a, T-326a/b, T-323a, T-320a; T-076/T-086 закрыты.
- **Осталось до feature freeze 20:00 (кандидаты):** T-323b (интеграция PBR
  в Renderer/platform_gl/headless), T-318 Materials workspace UI, T-319
  Animation workspace UI, T-290b co-op review/lobby UI, T-332 Story
  follow-up, T-338b/c (UV/текстуры/скульпт/риг/анимация GA-DCC), T-325
  physics ragdoll/транспорт, T-327 localization/accessibility, T-330 QA
  replay, T-320b MIDI→audio integration, T-331 scripting/plugin runtime.
- **Финальный релиз 20:00–21:00:** финальные гейты, release build/smoke,
  обновление журнала/automation, push.


## 10. Срез 02.01.2027 04:08 GMT+3 (волна 02.01c, gates green)

- **Гейты:** fmt ok; clippy --all-targets -D warnings ok; test --all-targets:
  lib **2802 passed, 0 failed, 4 ignored**, bins 27, editor **186**, iso_rpg 43,
  lan_demo 48, arena_demo 11; MSRV 1.70 ok; cargo doc ok; headless-smoke 8/
  profile 4, native-smoke 3/native-profile 3, native-render-check ok.
- **Волна:** T-319a Animation workspace + OGON AST; T-323b/c PBR non-skinned/
  skinned LBS+DQ (GL проверен, исправлен u_view); T-325a/b AngularLimit/Motor
  + ragdoll; T-318a MaterialDesc OGON; T-326c glTF textures/PBR; T-338b1 UV;
  T-327a locale; T-320a/b MIDI synth; T-330a replay; T-317a/b/T-328a.
- **Осталось до 20:00 (кандидаты):** T-318b Materials workspace UI, T-290b
  co-op review/lobby UI, T-332 Story follow-up, T-338b2 текстуры/покраска/
  bake, T-338c риг/анимация DCC, T-327b локализация UI-инструментов, T-330b
  replay UI, T-331 scripting/plugin runtime, T-323d GL PBR skinned smoke,
  T-319b расширение таймлайна (drag ключей, 3D preview), T-325c ragdoll
  конфиг по суставам, T-326d glTF animations/skins import.
- 20:00–21:00 — финальные гейты/релиз/automation.


## 11. Срез 02.01.2027 04:38 GMT+3 (волна 02.01d, gates green)

- **Гейты:** fmt ok; clippy --all-targets -D warnings ok; test --all-targets:
  lib **2830 passed, 0 failed, 4 ignored**, bins 27, editor **192**, iso_rpg 43,
  lan_demo 48, arena_demo 11; MSRV 1.70 ok; cargo doc ok; headless-smoke 8/
  profile 4, native-smoke 3/native-profile 3, native-render-check ok.
- **Волна:** T-318b Materials UI; T-338b2 UV bake; T-325c ragdoll per-joint;
  T-326d glTF skins/animations; T-323b/c PBR + GL fix; T-319a Animation
  workspace (OGON AST); T-318a/T-326c/T-330a/T-327a/T-320b/T-338b1.
- **Кандидаты до 20:00:** T-290b co-op review/lobby UI, T-332 Story follow-up,
  T-338b3 texture paint UI/материал-граф DCC, T-338c риг/анимация DCC,
  T-326e glTF animations export/CUBICSPLINE, T-323d реальный GL smoke
  skinned PBR, T-319b drag ключей/3D preview, T-327b i18n UI-инструменты,
  T-330b replay UI, T-331 scripting/plugin runtime, T-325d ragdoll-конфиг
  по скелету/суставам из UI, T-318c Material-превью на меше.
- 20:00–21:00 — финальные гейты/релиз/automation.


## 12. Срез 02.01.2027 08:43 GMT+3 (волна 02.01e, gates green; смена +1ч)

- **Решение владельца:** смена продлена на **+4 часа** (простой 04:00–08:00): дедлайн **03.01.2027 01:00 GMT+3**, feature freeze **03.01.2027 00:00 GMT+3** (дедлайн минус 1 час).
- **Гейты:** fmt ok; clippy --all-targets -D warnings ok; test --all-targets:
  lib **2857 passed, 0 failed, 4 ignored**, bins 27, editor **196**, iso_rpg 43,
  lan_demo 48, arena_demo 11; MSRV 1.70 ok; cargo doc ok; headless-smoke 8/
  profile 4, native-smoke 3/native-profile 3, native-render-check ok.
- **Принято:** T-290b co-op review/lobby UI (editor 196), T-324c AI FollowPath
  (ai 29), T-332a scenario runtime (19).
- **Дальше до 21:00:** T-338 встроенный GA-Blender (T-338b3 texture paint/
  материал-граф, T-338c риг/анимация), T-323d GL smoke skinned PBR, T-319b
  расширение Animation workspace, T-318c Material-превью, T-326e glTF
  animations export/CUBICSPLINE, T-327b i18n UI, T-330b replay UI, T-331
  scripting/plugin runtime, T-325d ragdoll UI, T-331c Play/Test mode,
  T-317c asset pipeline auto-reimport UI.
- 00:00–01:00 03.01 — финальные гейты/релиз/automation.


## 13. Срез 02.01.2027 09:01 GMT+3 (волна 02.01f, gates green)

- **Гейты:** fmt ok; clippy --all-targets -D warnings ok; test --all-targets:
  lib **2870 passed, 0 failed, 4 ignored**, bins 30, editor **199**, iso_rpg 43,
  lan_demo 48, arena_demo 11; MSRV 1.70 ok; cargo doc ok; headless-smoke 8/
  profile 4, native-smoke 3/native-profile 3, native-render-check ok,
  pbr-render-check ok (PBR+skinned PBR реальный GL).
- **Волна:** T-338b3 DCC bake UI; T-326e glTF export/cubic; T-323d PBR GL check.
- **До фриза 03.01 00:00 (дедлайн 03.01 01:00):** T-338c риг/анимация DCC,
  T-338b4 материал-граф/превью, T-319b расширение Animation workspace,
  T-327b i18n UI, T-330b replay UI, T-331 scripting/plugin runtime, T-325d
  ragdoll UI, T-317c asset auto-reimport UI, T-321 Play/Test mode, T-318c
  Material preview, T-326f glTF morph targets/weights; затем финальные
  гейты/релиз/automation.


## 14. Срез 02.01.2027 09:34 GMT+3 (волна 02.01g, gates green)

- **Гейты:** fmt ok; clippy --all-targets -D warnings ok; test --all-targets:
  lib **2902 passed, 0 failed, 4 ignored**, bins 30, editor **201**, iso_rpg 43,
  lan_demo 48, arena_demo 11; MSRV 1.70 ok; cargo doc ok; headless-smoke 8,
  native-render-check ok, pbr-render-check ok.
- **Волна:** T-332b Story runtime UI; T-331a script/plugin runtime; T-324d AI
  perception/utility; T-338c1 DCC rig core.
- **До фриза 03.01 00:00 (дедлайн 03.01 01:00):** T-338c2 rig UI в DCC,
  T-319b Animation workspace (drag ключей/3D preview), T-327b i18n UI,
  T-330b replay UI, T-325d ragdoll UI, T-317c asset auto-reimport UI,
  T-318c Material preview, T-321 Play/Test mode, T-326f glTF morph/sparse,
  T-338b4 материал-граф/превью; затем финальные гейты/релиз/automation.


## 15. Срез 02.01.2027 10:02 GMT+3 (волна 02.01h, gates green)

- **Гейты:** fmt ok; clippy --all-targets -D warnings ok; test --all-targets:
  lib **2913 passed, 0 failed, 4 ignored**, bins 34, editor **205**, iso_rpg 43,
  lan_demo 48, arena_demo 11; MSRV 1.70 ok; cargo doc ok; headless-smoke 8,
  native-smoke 3, native-render-check ok, pbr-render-check ok.
- **Волна:** T-338c2 DCC rig UI; T-326f glTF sparse/morph; T-330b replay CLI.
- **До фриза 03.01 00:00 (дедлайн 03.01 01:00):** T-319b Animation workspace
  (drag ключей/3D preview), T-327b i18n UI, T-325d ragdoll UI, T-330c replay
  UI/интеграция в редактор, T-317c asset auto-reimport UI, T-318c Material
  preview, T-321 Play/Test mode, T-338c3 rig save/OGON + IK, T-338b4
  материал-граф/превью; затем финальные гейты/релиз/automation.


## 16. Срез 02.01.2027 10:25 GMT+3 (волна 02.01i, gates green)

- **Гейты:** fmt ok; clippy --all-targets -D warnings ok; test --all-targets:
  lib **2934 passed, 0 failed, 4 ignored**, bins 34, editor **212**, iso_rpg 43,
  lan_demo 48, arena_demo 11; MSRV 1.70 ok; cargo doc ok; headless-smoke 8,
  native-render-check ok, pbr-render-check ok.
- **Волна:** T-319b animation timeline; T-338c3 DCC rig OGON/IK; T-325e
  ragdoll OGON state.
- **До фриза 03.01 00:00 (дедлайн 03.01 01:00):** T-338c4 rig save/IK UI
  в редакторе, T-327b i18n UI, T-325d ragdoll UI, T-330c replay UI/
  интеграция, T-318c Material preview, T-321 Play/Test mode, T-338b4
  материал-граф, T-319c 3D/pose preview; затем финальные гейты/релиз.
