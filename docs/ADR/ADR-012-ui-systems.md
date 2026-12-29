# ADR-012 — UI-системы 3Tone: общий `ui_core` и три фронтенда

Статус: принято как архитектурное направление (29.12.2026). Реализация — по
инкрементам UI-050..UI-057 (`docs/TASKS.md`), исследование и детали —
`docs/UI_RESEARCH.md`.

## Уточнения после критики ChatGPT (30.12.2026)
- Общий у трёх систем — только примитивы/контракт `ui_core`; **контексты и
  состояние у фронтендов раздельные** (не один универсальный UiContext).
- `UiMemory` — типизированные хранилища, frame epoch/очистка, не глобальный
  `HashMap<UiId, Box<dyn Any>>`; документ/взаимодействие/виджет-состояние
  разделены.
- Docking: binary split tree + tabs + отдельный список floating; generational
  handle arena без внешних crate; формальные инварианты, SizeConstraints,
  атомарные drag-транзакции, preview без мутации, сериализация по логическим
  panel-именам, property-тесты случайных операций.
- HUD: собственное retained UI tree (`UiArena`, generational `UiNodeId`,
  типизированный `enum UiComponent`), связь с ECS через проверяемые handles
  (`UiBinding`), а не ECS-иерархию; layout — отдельная фаза с dirty flags
  measure/arrange/paint/hit_test; anchors/flex/grid; animations независимая
  детерминированная подсистема (fixed timestep); bindings OneWay/TwoWay/
  Computed с явной инвалидацией; focus/directional navigation отдельно.
- UI render: `UiMaterial {Textured, GlyphBitmap, GlyphSdf, GlyphMsdf, Solid}`;
  батч с material/texture/clip/blend/vertex_range/index_range; clip с
  пересечением дочерних и DPI floor/ceil; premultiplied alpha; depth off
  через UiPassConfig; батчинг только соседних совместимых команд (draw order
  важнее сортировки по текстурам); generation handles для атласов; простой CPU
  raster backend для headless.
- **GA — и для UI тоже (уточнено по вопросу владельца продукта).** Внутренняя
  геометрия UI, трансформации, hit-testing, clipping-плоскости/границы, pan/zoom
  канваса, позы/анимации UI-объектов выражаются через GA-объекты и операции
  (2D-проективная подалгебра / ограничение PGA3D на плоскость z=0: точки,
  прямые/плоскости, моторы; масштаб/растяжение — скалярный dilation или
  линейный GA-оператор, т.к. мотор rigid). Наружу в `UiDrawList`/Renderer
  отдаётся **граница**: логические->физические пиксели, вершины/UV/clip для
  backend — это сериализация/проекция GA-геометрии (как `Mat4` на GPU-границе),
  а не отдельный матаппарат и не отказ UI от GA. GPU/рендер-контракт не должен
  зависеть от внутреннего GA-представления; внутренности `ui_core` — на GA.
- MVP — вертикальные инкременты (не три системы параллельно): ui_core+
  ui_render → ui_text → editor immediate → docking → HUD retained → HUD
  advanced → node editor → hardening; критерии готовности и performance
  budgets зафиксированы в `docs/UI_RESEARCH.md` §4.7.

## Решение
1. **Не одна GUI-система, а три фронтенда над общим `ui_core`**:
   - `ui_immediate` + `dock` — редактор/инструменты (инспекторы, панели,
     консоль, контент-браузер, док-плитки);
   - `ui_hud` (retained/hybrid) — игровой HUD/меню/диалоги с состояниями,
     анимациями/транзишенами, привязками к игре/графу, локализацией;
   - `node_editor` — отдельный viewport операторного графа (pan/zoom,
     ноды/связи, hit-test, drag/drop, миникарта).
2. **`ui_core` — не библиотека виджетов**, а слой между UI-фронтендами и
   `Renderer`: нормализованный `UiInput`, `UiId`/`UiMemory`, геометрия/layout
   примитивы, темы/токены, текст/атласы через фасад, `UiDrawList`/`UiBatch`/
   `SideEffects`; headless-тестируемость (синтетический ввод → draw list).
3. **Контракт рендера UI**: UI-геометрия — обычные текстурированные квады;
   батчи (атлас+scissor+шейдер-вариант Rect/Text/SDF) потребляются
   `ui_render`-адаптером через расширение нашего `Renderer` (UI-батч/quad
   путь, без создания материала на каждый виджет); scissor/blend/depth-off;
   DPI-масштаб на границе; атлас шрифтов/картинок в общем кэше; native-проверка
   на полном гейте.
4. **Единый retained-слой `UiMemory`** для эфемерного состояния UI (hover,
   press, focus, drag, scroll, animation state) с явными/иерархическими ID;
   редактируемая модель (документ/граф/сцена) живёт отдельно от UI-состояния.
5. **Текст**: используем собственные `Font`/`GlyphBitmap`/`FontAtlas`/
   `layout_text`; сложный шейпинг/kerning/bidi/IME — за изолированным
   `TextShaper`-фасадом (ядро не тянет чужие crate; объём собственного
   шейпера/внешнего boundary — отдельным решением). IME/accessibility хуки
   закладываются в `UiInput`/`SideEffects` сразу, полная реализация — позже.
6. **Dock**: retained-дерево `DockNode { Split { axis, ratio, first, second },
   Tabs { active, tabs } }` + `DockLayout` в состоянии редактора (не в
   `UiMemory`), устойчивые `PanelId`, вкладки, resize/min-size, drag-to-dock/
   float через команды (split/merge/move) для undo/redo; сериализация JSON
   (версионированный schema), двухпроходный layout measure→place с кэшем в
   `UiMemory`, property-тесты инвариантов дерева.
7. **HUD**: сущности/компоненты (`UiNode`, `UiStyle`, `UiStateMachine`,
   `UiBinding { source: EntityId|GraphNodeId, target: PropertyId }`) в мире
   игры (или отдельный UI-мир с привязкой к игровым сущностям/узлам графа —
   уточнить в T-055); стабильные игровые ID для привязок (не позиционные
   UiId), ограниченный layout (anchors/box/flex/grid), состояния/переходы
   по событиям (Open/ValueChanged/Input), tween/keyframes/easing/spring,
   реактивные bindings с dirty-флагами, разделение UI-анимации представления
   и данных Graph/Value, фокус/навигация (клавиатура/геймпад/тач),
   сериализация, виртуальное время для headless-тестов.
8. **Node editor**: retained-canvas документ (позиции/выделение/камера) в
   состоянии редактора; модель — core `Graph`/`NodeId`; hit-testing через
   retained-индексы (spatial hash/BVH) по bbox нод и кривым связей; pan/zoom
   как часть состояния (мировые координаты нод), миникарта — второй viewport;
   drag/drop, рамка, синхронизация с инспектором; до реализации решить:
   произвольный граф или стек операторов Werkkzeug-style.
   Дополнительно: DPI — логические пиксели в `ui_core`, физические в
   `DrawList`; IME preedit/commit хуки; accessibility role/label в MVP не
   внедрять, но заложить; `UiContext::new_headless()` — первоклассный.
9. **Легаси-уроки**: никаких строковых `Context::state` ключей (`ui.mode`,
   `ui.text.*`), никаких GL-вызовов/глобальных статических кэшей в узлах;
   типизированные компоненты/привязки/ID; zOrder/visibleMode/состояния
   виджетов — как идеи, реализация — в новой модели.

## Последствия
- UI — самостоятельная подсистема движка; не зависимость от egui/Slint/iced/
  druid/bevy_ui (они только каталог идей/архитектурных решений).
- Первый практический шаг — `ui_core` (UI-050): RawInput/UiId/UiMemory/
  DrawList/UiInput/batching/headless; затем текст (UI-051), immediate (UI-052),
  dock (UI-053), ui_render (UI-054), HUD (UI-055/056), node editor (UI-057).
- Долгосрочно: frontend-код UI может писать Owner Agent по решению владельца
  продукта (как frontend-инженер), но с сохранением строгого ревью/тестов/
  приёмки и правил zero-deps/MSRV.
