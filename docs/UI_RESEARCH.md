# 3Tone — исследование UI-систем (редактор, HUD, node editor)

Дата: 29.12.2026. Владелец продукта.
Источники: чат DeepSeek «Исследование GUI Rust» (браузер), веб-обзор
(egui Context/Ui/Memory/FullOutput, egui_dock/egui_tiles, bevy_ui/ECS GUI),
разбор легаси `3tone/src/nodes/uin/*` (см. `docs/LEGACY_ANALYSIS.md`).
Позиция владельца продукта: UI — часть движка, самописная, zero-dependency
ядро; мы не форкаем egui и не тащим его как зависимость, но используем его
архитектурные идеи как «учебник» и спецификацию.

## 1. Главный вывод: это НЕ одна GUI-система, а несколько

Сводить всё к одному механизму — главная ошибка. У 3Tone разные требования:

1. **Редактор/инструменты** (инспекторы, граф узлов, панели параметров,
   консоль, контент-браузер, док-плитки). Здесь естественен **immediate-mode**:
   состояние живёт в модели редактора, UI — функция от этой модели, минимум
   собственного состояния виджетов.
2. **Игровой UI/HUD/меню** (полоски здоровья, счёт, диалоги, пауза, переходы
   между экранами). Здесь нужен **retained/hybrid**: сущности/дерево живут
   в мире игры (ECS/сцена/узлы графа), имеют состояния, анимации/транзишены,
   фокус, сохранение между кадрами, привязку к игровым данным и локализацию.
   Immediate-mode для этого плох (анимации требуют памяти и интерполяции,
   стабильные ID/доступность, события между кадрами).
3. **Node-graph UI** (Werkkzeug-style операторный граф) — отдельный зверь:
   pan/zoom-канвас, hit-testing по кривым/связям, drag-and-drop нод,
   выделение рамкой, миникарта, вложенные группы, контекстные меню, синхронизация
   с инспектором. Это не «обычный виджет», а собственный редакторский viewport.

При этом у всех трёх систем есть **общий фундамент** (см. ниже), который
нельзя дублировать.

## 2. Что забрать у egui как концепции (не код)

- **Разделение `Context` / `Ui` / `Memory`.**
  - `Context` — глобальное состояние прохода: шрифты, текстуры, стиль/тема,
    масштаб, ввод, память, id-стек.
  - `Ui` — текущий контейнер/слой с layout-курсором, clip-rect, id-стеком,
    виджетами.
  - `Memory` — то, что переживает кадр: фокус, hover/active/capture, состояние
    виджетов, id-состояние. Чёткая граница, которую легко тестировать и
    сериализовать/сбрасывать.
- **`FullOutput` как контракт с рендерером.** UI-слой не знает про GPU. Он
  выдаёт draw list (текстурированные треугольники, clip/scissor-ректы) и
  побочные эффекты (курсор, буфер обмена, запрос IME, размер окна). Рендерер
  потребляет это — та же граница, что у нас между `render.rs` и backend'ами.
- **Модель `Id`.** Виджет имеет стабильный ID (из позиции в коде/ключа или
  явного id), что позволяет immediate-mode хранить состояние между кадрами.
  У нас проектировать чище: явные `Id` с иерархией/scope, а не только
  автогенерация по позиции (коллизии в динамических списках).
- **Layout caching** и **Input consumption** (кто забрал клик/колесо/клавишу).
- **Анимации/переходы как state machines**, а не как побочный эффект
  immediate-mode; в редакторе допустима интерполяция значений в `Memory`, но
  это не основа игрового HUD.
- **Побочные эффекты/команды** (clipboard, открыть URL, сменить курсор,
  запросить фокус) вместо прямых вызовов ОС из виджетов.

## 3. Что забрать из retained/ECS-подходов (Slint/iced/bevy_ui/druid)

- **Дерево сущностей/компоненты**: UI-узлы — сущности мира с компонентами
  (layout/style/text/image/visible/binding/animation); обновление — системами
  по расписанию кадра (layout → animations → animations → render extract).
- **Стабильные ID и accessibility**: retained-дерево даёт стабильные узлы для
  скрин-ридеров, фокуса и клавиатурной навигации.
- **Layout-модель**: для HUD достаточно anchors + box/flex/grid/stack; полный
  CSS не нужен. Для редактора — док-дерево (split/tabs/floating) + панели.
- **Связывание данных (binding)**: UI-свойство может брать значение из
  компонента/узла графа/локализации и обновляться при изменении; не тащить всё
  через строковые ключи `Context::state`, как в легаси (`ui.mode`,
  `ui.text.heightWidget`).
- **Анимации/транзишены первого класса**: keyframes/tween/spring, состояния
  (`Normal/Hover/Pressed/Disabled`), переходы между экранами/меню,
  детерминированный `dt`, возможность паузы/ускорения/отладки.

## 4. Предлагаемая архитектура 3Tone UI

```
            [Platform input events / input.rs]
                          │
                          ▼
   ┌──────────────── ui_core (zero-deps) ────────────────┐
   │ RawInput: pointer(s), buttons, wheel, keys, text,   │
   │ modifiers, focus, DPI, IME/preedit, time/dt          │
   │ Id + IdStack, Rect/Transform, ClipRect, Themes,     │
   │ TextShaper/TextLayout facade, font atlas cache,     │
   │ UiDrawList (batches: vertices/indices/texture/clip) │
   │ Input routing: hover/active/capture/focus/gestures  │
   │ Headless backend для тестов (raw input scripting)   │
   └───────────────┬──────────────────┬──────────────────┘
                   │                  │
     ┌─────────────▼────────────┐  ┌──▼─────────────────────────┐
     │ ui_immediate + dock      │  │ ui_hud (retained)          │
     │ editor widgets/tools     │  │ HUD/меню/диалоги           │
     │ Context/Ui/Memory        │  │ дерево/ECS-сущности        │
     │ immediate draw -> list   │  │ layout/anchors/flex/grid   │
     │ dock split tree + tabs   │  │ animation/state machines   │
     │ property inspector       │  │ bindings/localization/focus│
     └─────────────┬────────────┘  └──┬─────────────────────────┘
                   │                  │
     ┌─────────────▼──────────────────▼─────────────────────────┐
     │ node_editor (отдельный viewport)                         │
     │ pan/zoom, node drag/select/marquee, link hit-test,       │
     │ minimap, context menus; модель — Graph/NodeId            │
     └─────────────┬────────────────────────────────────────────┘
                   ▼
        UiDrawList + SideEffects (cursor, clipboard, IME, focus)
                   │
                   ▼
   ┌─────────── ui_render adapter (surface) ───────────────┐
   │ batches -> Renderer: UI shader, atlas textures,       │
   │ scissor/clip, z-order, DPI scale, native/headless      │
   └────────────────────────────────────────────────────────┘
```

### 4.0 Уточнение из второй исследовательской итерации (DeepSeek)

- **`ui_core` — слой между UI-подсистемами и рендерером, а не библиотека
  виджетов.** Он не знает, immediate-mode сверху или retained, и не знает про
  Geometric Algebra. Его задачи: собрать `UiDrawList`, разрешить ввод
  (`UiInput`), сохранить состояние, переживающее кадр.
- **Контракт с рендерером**:
  ```text
  UiDrawList { batches: Vec<UiBatch>, textures: TextureRequests,
               side_effects: SideEffects }
  UiBatch { atlas_id: AtlasId, scissor: Rect (physical px),
            shader: UiShaderId (Rect | Text | Sdf),
            vertices: Vec<UiVertex { pos, uv, color, flags }>,
            indices: Vec<u32> }
  ```
  Ключевое решение: UI-геометрия — это обычные текстурированные квады, а не
  отдельный «UI-пайплайн»; Rect/Text/SDF — специализации существующего
  рендер-контракта. Это снижает риск «второго рендерера».
- **Модель состояния**: `UiId(u64)` иерархический (`parent_id.hash(child_seed)`,
  детерминированный, без коллизий в динамических списках при явных ключах);
  `UiMemory` — единственная retained-поверхность `ui_core`:
  `states: Map<UiId, WidgetState>`, `hovered`, `pressed`, `focused`, `scroll`,
  `drag: Option<DragState>`, `animations: Map<UiId, AnimationState>`, фокус.
  Immediate-редактор пишет туда эфемерное состояние (hover/drag/scroll);
  retained-HUD хранит анимации/переходы; node-graph — pan/zoom/выделение.
- **Ввод**: `ui_core` принимает нормализованный `UiInput` от input-системы
  движка (pointer move/down/up, key, IME commit/preedit, scroll), не
  спрашивает платформу напрямую -> headless-тесты: синтетический `UiInput`
  даёт `UiDrawList`.
- **Layout**: для редактора/док-панелей и HUD достаточно собственного
  ограниченного layout-солвера (split/tabs, anchors/box/flex/grid); кэш layout
  по dirty-флагам, а не пересчёт всего мира каждый кадр.

### 4.1 `ui_core` (общий фундамент, первый инкремент)
- **RawInput**: события от `input.rs`/platform-адаптеров и синтетический ввод
  для headless-тестов: `PointerId`, position/delta, mouse buttons, wheel,
  keys/modifiers, text input, focus lost/gained, viewport size, `pixels_per_point`.
- **ID/иерархия**: `UiId` (u64, стабильный hash/scope), стек ID; `Memory`:
  hover/active/focus/capture, drag state, scroll offsets, widget state map.
- **Геометрия/layout примитивы**: `Rect`, `Vec2`, constraints/min/max,
  выравнивание; общий код для immediate/HUD/node-editor.
- **Draw list**: плоские батчи (текстура + clip + вершины `[pos,uv,color]` +
  индексы) с лимитами и детерминированным порядком; команды `PushClip/PopClip`,
  `Quad`, `TextQuad`, `Line/Curve`; без аллокаций в горячем цикле — арены,
  переиспользуемые буферы. `SideEffects` (cursor, clipboard, IME, focus request).
- **Input routing**: приоритет слоёв (модальные/попапы/HUD/editor), capture на
  drag, hover topmost, focus/Tab-порядок, потребление событий (consumed).
- **Темы/токены**: цвета, отступы, радиусы, размеры шрифтов, состояния
  (normal/hover/active/disabled), масштаб DPI; сериализуемо (JSON).
- **Headless**: `UiTestHost` с синтетическими событиями и снимком draw list /
  hit-test дерева; golden-тесты геометрии и батчей.

### 4.2 Текст (граница сложности)
У нас уже есть собственный TTF-парсер, `GlyphBitmap`, `FontAtlas`,
`layout_text`/`render_text_layout` — это база. Рамки:
- **Сейчас/в ядре**: базовая раскладка по глифам/строкам, перенос по словам,
  атлас, цвет/альфа, DPI-масштаб; для латиницы/кириллицы достаточно.
- **Сложный шейпинг** (арабский/индийские/лигатуры/сложный kerning/GPOS,
  bidi, CJK) — изолированный `TextShaper` facade: ядро по умолчанию использует
  собственный простой шейпер; сложный шейпер — подключаемый boundary-модуль
  (наш самописный позже или осознанное внешнее расширение вне zero-deps ядра —
  решение отдельным ADR, не тащить в ядро).
- **IME/доступность**: сразу закладываем хуки (preedit/caret rect, semantic
  tree hooks) в `RawInput`/`SideEffects`, но реализацию можно отложить; не
  обещать «полный a11y» с первого дня.

### 4.2.1 Дополнительные выводы из текста DeepSeek (вторая итерация)

- **Docking — retained-документ в состоянии редактора, не в `UiMemory`.**
  Модель: `enum DockNode { Split { axis, ratio, first, second }, Tabs { active,
  tabs } }` + `DockLayout { surfaces }`; immediate-mode каждый кадр только
  рисует дерево; перетаскивание таба меняет дерево **командами**
  (split/merge/move), что даёт undo/redo и сериализуемость. Ловушка egui:
  первый кадр с неправильными размерами из-за измерения в том же проходе;
  решение — двухпроходный layout **measure → place** с кэшем измерений в
  `UiMemory`.
- **HUD — entities + компоненты**, а не UI-позиционные ID:
  `UiNode (anchor/size/pivot)`, `UiStyle (colors/font/atlas)`,
  `UiStateMachine { current, transitions }`, `UiBinding { source:
  GraphNodeId|EntityId, target: PropertyId }`. Переходы запускаются событиями
  (`Open`, `ValueChanged`, `Input`), анимация — интерполяция свойства внутри
  перехода; время/состояние переживают кадр, детерминированность через
  виртуальное время. Привязки — реактивные dirty-флаги (в духе Slint property
  bindings), без DSL/компилятора; UI-анимация представления (fade/slide) не
  должна мутировать данные Graph/Value.
- **Node-editor — retained-canvas**: граф/позиции/выделение — retained-документ
  в состоянии редактора; hit-testing через retained-индексы (spatial hash/BVH)
  по bbox нод и кривым связей, не перебором каждый кадр; pan/zoom — часть
  состояния/UiMemory, координаты нод — мировые; миникарта — второй viewport с
  другой трансформацией. Вопрос до реализации: операторный граф 3Tone — это
  произвольный граф или стек операторов Werkkzeug-style?
- **DPI**: все координаты `ui_core` — логические пиксели; `DrawList` для
  рендерера — уже физические пиксели (scale factor на surface, не смешивать с
  zoom node-graph).
- **IME**: `UiInput::ImePreedit`/`ImeCommit`, preedit-регион в текстовых полях;
  **accessibility**: не тащить AccessKit в MVP, но заложить `role`/`label` в
  UI-узлы.
- **Headless**: `UiContext::new_headless()` — первоклассный конструктор;
  синтетический ввод, JSON-снимки дерева/состояний, опционально софтверный
  растеризатор PNG; для HUD — прокрутка виртуального времени.
- **Текстовый шейпинг**: собственная логика — `TextLayout` (переносы,
  выравнивание, rich-runs, fallback-цепочка шрифтов, кэш измерений);
  шейпинг/kerning/ligatures/bidi/emoji — за трейтом `TextShaper` (собственный
  простой шейпер по умолчанию; сложный — либо позже свой, либо осознанное
  решение владельца о boundary-модуле; в ядро чужие crate не тащим).
- **MVP-инкременты DeepSeek** хорошо совпадают с нашими UI-050..057:
  skeleton+headless → примитивы/DrawList+software snapshot → текст →
  immediate-редактор/инспектор → dock → node-graph → HUD ECS/state machines →
  интеграция/DPI/IME/сериализация.

### 4.3 `ui_immediate` (редактор) + `dock`
- `Context::run(raw_input, |ui| ...)` → `FullOutput { draw_list, side_effects }`.
- Виджеты: label, button, checkbox, slider, drag-value, text edit, combo,
  tree/table (виртуализация), tabs, menu/context menu, tooltip, splitter,
  scroll area; стили/темы; keyboard shortcut routing.
- **Dock**: раскладка — дерево (бинарные split-узлы + leaf-панели/tabs;
  возможно n-ary позже), панели с устойчивыми `PanelId`, перемещение вкладок
  drag-and-drop (вкладка → регион/другая панель/новая плавающая поверхность),
  resize-сплиттеры с min-size, закрытие/открытие, сохранение/загрузка layout в
  JSON (версия схемы), плавающие окна (egui-подобные) как отдельная поверхность.
  Инварианты: дерево всегда валидно (нет пустых листьев после закрытия/фильтра),
  нет паник при drag/удалении.
- Property inspector: дерево свойств узлов/объектов, редактирование
  `Value`/параметров, undo/redo hooks (позже), привязка к выбранному узлу.
- Editor model: документ/граф/выделение/инструменты; UI не мутирует мир напрямую
  из глубоких виджетов — команды/события.

### 4.4 `ui_hud` (retained)
- **Дерево/ECS**: `UiNode` + компоненты (`UiTransform`, `UiLayout`, `UiStyle`,
  `UiText`, `UiImage`, `UiVisible`, `UiBinding`, `UiAnimation`, `UiState`) в
  мире игры (или отдельном UI-мире с привязкой к игровым сущностям/узлам
  графа — решение по интеграции с нашим `game.rs`/`Graph`).
- **Layout**: anchors (top-left/top-center/.../stretch), box-модель
  (margin/padding), flex-row/column, grid, stack; независимость от разрешения и
  DPI; детерминированный solver; кэш по dirty-флагам.
- **States/animations**: состояния виджета/экрана, переходы (tween/easing/
  spring/timeline), анимация свойств (opacity, scale, position, color, text
  count), пауза/время, детерминизм в headless; никаких «магических» глобальных
  переменных.
- **Bindings**: значение из игры/графа/локализации → свойство UI; подписка/
  dirty/обновление; пример: health → width healthbar; score → text; state →
  screen/visible.
- **Input/focus/navigation**: кнопки/слайдеры/списки; фокус для клавиатуры и
  геймпада; touch/pointer; модальные слои; пауза; звуковые события UI.
- **Сериализация**: UI-документ/префаб/тема в JSON (schema versioned),
  привязка к игровым данным по стабильным ID/путям.
- **Рендер**: `UiDrawList` → `ui_render`; батчинг по атласу/текстуре/clip;
  масштабирование и выравнивание пикселей.
- **Тесты**: headless-сцена с VirtualHost/InputSnapshot: симуляция кликов,
  анимаций по dt, проверка layout-метрик и draw list без окна/GPU.

### 4.5 `node_editor` (операторный граф)
- Модель — наш `Graph` (`NodeId`, порты, соединения); view хранит позиции
  нод/камеру/выделение/свёрнутость групп.
- Канвас: pan (MMB/space+drag), zoom (wheel around cursor), сетка/фон,
  миникарта, фокус на выделении; hit-test нод/портов/связей (Bezier или
  polyline с tolerance), drag порта → создание/отмена связи (с типами и
  авто-конвертерами), drag ноды, мультивыделение/рамка, копирование/вставка
  (позже), контекстные меню, подсветка ошибок/типов.
- Синхронизация: инспектор свойств выбранной ноды; команды изменения графа
  (undo/redo — отдельный слой).
- Производительность: виртуализация/куллинг нод/связей по viewport, LOD для
  текста/сетки, кэш путей связей; большой граф не должен перестраивать draw
  list целиком без нужды.

### 4.6 `ui_render` (адаптер к нашему `Renderer`)
- `UiDrawList` — плоские батчи (текстура+clip), вершины `(pos2, uv, rgba)`,
  индексы; UI-проекция в пикселях (top-left origin) → clip-space; scissor/clip
  через backend; z-order по слоям (editor panels, popups, HUD, tooltips).
- Расширить `Renderer`/`DrawCommand` так, чтобы UI-батчи рисовались одним
  вызовом (не создавать материал на каждый элемент!): например
  `DrawCommand::DrawUiBatch { texture, clip, vertices, indices }` или отдельный
  `Renderer::submit_ui`/`upload_ui_atlas`; headless-реализация записывает/
  валидирует батчи, GL-реализация рисует quad-батчи через существующий
  shader-путь (textured/untextured, vertex color + alpha blend, depth off).
- Шрифтовой атлас (`FontAtlas`) и image-текстуры — в общем кэше; обновление
  атласа при новых глифах без утечек; `release_all`/drop.
- Проверка на живом GL — в полном гейте (~02:40) на Windows/Linux.

## 4.7 Критика и уточнения от ChatGPT (третий источник, ответ 51k символов)

Ответ ChatGPT (сохранён текстом из браузера) дал важные поправки к первой
версии архитектуры:

1. **Не один универсальный `UiContext` на все три системы.** Общий —
   только `ui_core`-примитивы (ID, ввод, геометрия, clip, draw list, input
   routing). У редактора, HUD и node-editor — **свои контексты/состояния**;
   иначе модели состояния смешиваются. (В DeepSeek-варианте был общий
   `UiContext` — принимаем уточнение ChatGPT: общие примитивы/контракт, но
   раздельные контексты.)
2. **Разделение трёх категорий состояния**:
   - `DocumentState` (долгоживущее: dock layout, открытые документы, выделение,
     настройки, layout presets) — отдельная сериализуемая модель редактора;
   - `InteractionState` (`UiMemory`: hot/active/pointer capture/drag/focus/
     popup/scroll/text-edit/animation/navigation);
   - `WidgetState` (локальное состояние виджета: незавершённый ввод,
     раскрытие дерева, scroll, выделение в списке).
   `UiMemory` лучше делать **типизированными хранилищами**
   (`TextFieldStore`, `TreeViewStore`, `ScrollStore`, `PopupStore`,
   `AnimationMemory`, ...), а не `HashMap<UiId, Box<dyn Any>>`; frame epoch и
   очистка исчезнувших записей; независимый сброс подсистем.
3. **`UiId`**: `hash(namespace, parent_id, local_key)`; не использовать индекс
   списка как единственный ключ и не использовать адреса памяти; для
   динамических коллекций — стабильные ключи.
4. **Docking**:
   - бинарное дерево `Split { axis, ratio, first, second }` + листья `Tabs` +
     **отдельный список floating windows** (не n-ary дерево; floating не
     принадлежит основному дереву);
   - собственный generational handle-arena (без внешнего SlotMap);
   - формальные инварианты: один родитель/root без родителя, Split ровно с 2
     детьми, уникальность PanelId, active в диапазоне, нет пустых Tabs/Split,
     нет циклов, ratio в (0,1), после удаления ребёнка Split схлопывается;
   - `SizeConstraints` min/max рекурсивно; resize клампит по constraints, но
     **не перезаписывает сохранённый ratio** из-за временно маленького окна;
   - drag-to-dock: фазы Idle → DragStarted → Dragging → TargetDetection →
     DropPreview → Commit/Cancel; зоны Left/Right/Top/Bottom/Center/Floating;
     дерево меняется только атомарной транзакцией с проверкой инвариантов и
     откатом; preview без мутации дерева;
   - сериализация логических panel-имён (`editor.inspector`, `editor.console`,
     ...), не внутренних ID; version/migration, неизвестные панели, layout по
     умолчанию, нормализация дерева после загрузки;
   - property-тесты случайных последовательностей операций (insert/split/move/
     resize/float/dock/remove/serialize/deserialize) с проверкой инвариантов.
5. **Текст — пять слоёв**: Text Input (Unicode/selection/cursor/IME/clipboard)
   → Text Processing (UTF-8, grapheme/script runs, bidi) → Shaping (glyph
   selection/positioning/kerning/substitutions) → Text Layout (line breaking,
   alignment, baselines, metrics) → Glyph Rendering (rasterization, atlas, UV,
   cache). Не смешивать shaping с растеризацией; для латиницы/кириллицы
   минимум: UTF-8, glyph lookup, метрики, **kerning**, baseline, переносы,
   измерение; сложный Unicode/shaping — отдельная долгосрочная задача за
   `TextShaper` facade, не блокировать UI MVP. (У нас уже есть TTF/атлас/
   layout; не хватает kerning/grapheme/bidi/IME-редактирования.)
6. **HUD — собственное retained UI tree, НЕ ECS-дерево**: `UiArena` с
   generational `UiNodeId`, иерархия/дети, layout/visual/interaction,
   типизированный `enum UiComponent` (Panel/Label/Button/Image/ProgressBar/
   TextInput/ScrollView/Container; без universal trait objects на MVP);
   связь с игрой через `UiBinding { source: UiLocal|Entity(handle)|
   GraphNode(handle)|Global, property }` и проверяемые handles (сущность
   может умереть). Layout — отдельная фаза: Mutation → Measure → Arrange →
   Transform → Hit-test → Render extraction; dirty flags measure/arrange/paint/
   hit_test; изменение цвета не запускает полный layout.
7. **Layout HUD**: anchors (min/max/offset относительно parent, не абсолютные
   экранные координаты), flex (row/column, grow/shrink/basis/gap/justify/
   align/min-max — не полный CSS), grid (fixed/fractional/auto tracks, gaps,
   span) — три механизма, не один.
8. **Анимации и состояния**: независимая animation subsystem (не свойство
   кнопки): Animation { target, from, to, elapsed, duration, easing } + spring
   позже; tween для fade/slide/меню/переходов, spring — точечно; детерминизм:
   фиксированный timestep, не wall-clock, мгновенное завершение, воспроизведение;
   `update_with_delta(1/60)` в headless. State machines — отдельные,
   переходы по событиям. Bindings на первом этапе: OneWay/TwoWay/Computed с
   явными правилами инвалидации, без скрытых циклов (UI → Game → Computed → UI).
   Focus — отдельная подсистема: focusable, scopes, traversal, tab order,
   directional navigation (геометрическое соседство в grid), pointer focus,
   keyboard activation, focus restoration, disabled, modal focus trap; focus и
   hover — разные состояния.
9. **UI render contract — уточнение**:
   - `UiMaterial { Textured, GlyphBitmap, GlyphSdf, GlyphMsdf, Solid }` вместо
     одного enum `Rect/Text/Sdf`;
   - `UiBatch { material, texture_handle, clip, blend, vertex_range,
     index_range }`, `UiVertex { pos, uv, color }` (общие vertex/index буферы
     батча/датасета);
   - clip: пересекать дочерний с родительским, переводить в framebuffer
     coordinates с DPI, floor(left/top)+ceil(right/bottom), обрабатывать
     пустые/отрицательные, не выходить за framebuffer;
   - **premultiplied alpha** как внутренний стандарт UI (RGB*=A), единые
     правила blend (Opaque/Alpha/Additive);
   - depth test/write off по умолчанию через `UiPassConfig`, не жёстко в
     Renderer (world-space UI может включать depth);
   - **батчинг только соседних совместимых команд**, сохраняя draw order;
     сортировка по текстурам внутри явно непрозрачных слоёв;
   - glyph atlas: отдельные bitmap/SDF/MSDF атласы, generation handles,
     eviction, dirty-region uploads; хранить handle с generation, не только UV;
   - headless backend: проверка индексов/clip/handles/порядка команд/состояний
     + простой CPU raster backend для визуальной корректности/детерминизма.
10. **Node-editor**: строго отдельно от HUD/docking; разделить graph model и
    graph view (камера/позиции/выделение), генерационные handles, spatial
    index для hit-test, pan/zoom с якорем под курсором, hit-test портов/
    связей с tolerance, транзакционные изменения/undo-redo, миникарта как
    второй viewport, LOD/виртуализация.
11. **GA и UI (решение владельца продукта)**: GA — центральный матаппарат
    всего движка, включая UI. Внутри `ui_core`/UI-фронтендов геометрия,
    трансформации, hit-testing, clip-границы, позы/анимации и canvas pan/zoom
    выражаются через GA (2D-проективная подалгебра или ограничение PGA3D на
    z=0: точки, прямые/плоскости, моторы; масштаб — скалярный dilation/линейный
    GA-оператор, а не rigid-мотор). **Граница** `UiDrawList`/Renderer остаётся
    простой (физические пиксели, вершины/UV/clip, `UiMaterial`), потому что это
    сериализация/проекция GA-геометрии наружу (аналог `Mat4` на GPU-границе),
    а не отдельный матаппарат. Т.е. ChatGPT-рекомендация «не тащить GA в
    контракт рендера» принята только для boundary-формата, но не как
    исключение UI из GA-модели движка.
12. **Топ-ловушек (ChatGPT)**: универсальный UiContext; один UiMemory на всё;
    ECS как UI tree; text rendering = glyph rendering; сортировка батчей по
    текстурам; float ratio без constraints; линейный hit-test графа; анимации
    на wall-clock; сырые ссылки вместо handles; попытка сделать всё сразу;
    неопределённая аллокационная модель (нужны арены/переиспользование
    буферов); отсутствие единого input routing; слишком ранний универсальный
    widget API (инспектор/кнопка/порт слишком разные).
13. **MVP ChatGPT (вертикальные инкременты, не три системы параллельно)**:
    1) ui_core+ui_render (фундамент, headless); 2) ui_text (свой UTF-8/
    metrics/kerning/переносы/атлас/измерение; латиница+кириллица); 3) ui_editor
    immediate (panel/label/button/checkbox/slider/text input/scroll/popup/
    focus/keyboard); 4) docking (binary split/tabs/floating/drag/resize/
    serialize/validate/восстановление + random ops); 5) ui_hud retained
    (UiArena/tree/lifecycle/anchors/flex/grid/invalidation/input); 6) HUD
    advanced (bindings/focus scopes/directional nav/tween/spring/localization/
    entity bindings/deterministic/headless); 7) node editor (model/camera/pan/
    zoom/nodes/ports/connections/hit-test/drag/selection/undo-redo);
    8) optimization/hardening (batching/spatial index/minimap/LOD/atlas
    eviction/input replay/profiling/fuzz/serialization migration).
14. **Критерии готовности UI**: zero-deps ядро; MSRV 1.70; детерминизм input
    replay; отсутствие недопустимых handles/индексов; инварианты docking;
    корректный UTF-8/grapheme editing; layout HUD не зависит от Renderer;
    hit-test node-editor без полного обхода графа; нет неконтролируемого роста
    временного состояния; layout/граф восстанавливаются после загрузки.
    Ориентиры производительности (цели, не гарантии): UI extraction <1 мс на
    типичной сцене редактора; HUD layout <0.5 мс; hit-test без полного обхода
    tree; docking без перестройки неизменившихся поддеревьев; node graph —
    viewport culling + spatial index.
15. **Структура модулей** (предложение ChatGPT): `ui/ui_core/{id,input,
    memory,geometry,transform,focus,interaction,events}`, `ui/ui_render/
    {draw_list,batch,clip,material,atlas,renderer_bridge}`,
    `ui/ui_text/{font,ttf,glyph,shaping,layout,unicode,editing}`,
    `ui/ui_editor/{context,widgets,inspector,console,content_browser,docking/*}`,
    `ui/ui_hud/{arena,node,component,layout,binding,animation,focus,
    localization,input}`, `ui/ui_node/*`. У нас пока плоские модули — это
    целевая структура на будущее; не ломать текущие пути без необходимости.

## 5. Типичные ловушки (и как избегаем)

1. **Один immediate-mode на всё** — анимации HUD/меню/доступность страдают;
   разделяем editor immediate и HUD retained.
2. **Строковый `Context::state` как в легаси** (`ui.mode`, `ui.text.*`) —
   типизированные компоненты/привязки и явные ID.
3. **Создание GPU-материала на каждый виджет** — батчи + атлас + один UI-шейдер.
4. **Нестабильные ID** (позиция в списке) ломают фокус/анимации — явные ключи
   + scope, тесты на перестановки.
5. **Текст с нуля на всё** — собственная база уже есть, но сложный шейпинг
   изолируем за фасадом; IME/a11y — хуки сразу, реализация поэтапно.
6. **Dock-дерево с паниками** (пустые листья, закрытие активной вкладки) —
   инварианты + property-тесты (open/close/move/фильтр).
7. **DPI/масштаб**: вся вёрстка в логических единицах, перевод в пиксели на
   границе рендера; тесты при 1.0/1.25/1.5/2.0.
8. **Утечки/двойное освобождение GPU-ресурсов UI** — как в render-слое:
   владение на стороне адаптера, `release_all`, тесты.
9. **Смешивание модели редактора и UI-состояния** — редактор живёт в модели,
   UI-состояние (hover/open/scroll) в Memory/UiState; иначе undo/сериализация
   ломаются.
10. **Забыть про input consumption/модальность** — клики сквозь попапы,
    колесо над панелью прокручивает сцену; явный приоритет и capture.
11. **Сделать «универсальный» layout как CSS** — для HUD/редактора нужен
    ограниченный набор (anchors/split/stack/flex/grid), иначе годы работы.

## 6. Сравнение референсов (что взять, что не тащить)

| Система | Модель | Что взять | Что не тащить |
| --- | --- | --- | --- |
| egui | immediate, Context/Ui/Memory/FullOutput | разделение состояний, draw list контракт, id/memory, input consumption, платформенные side effects | зависимость/форк, «одно на всё», тяжёлый шейпинг/текст из коробки |
| egui_dock / egui_tiles | dock tree | бинарное дерево split/tabs, drag-to-dock, resize, persistence, floating | привязка к egui-типам |
| Slint / iced / druid | retained/elm-like | дерево/компоненты, состояния, binding, a11y/фокус | тяжёлые фреймворки/декларативные языки как зависимость ядра |
| bevy_ui | ECS retained | узлы-сущности, layout-системы, binding, анимации системами, тестируемость | зависимость от Bevy/ECS-архитектуры (у нас свой граф/сцена) |
| легаси 3Tone UI | строки state + GL в узлах | zOrder, visibleMode, button/slider, layout-контейнеры, DoodleJump сценарии | глобальные синглтоны/кэши, GL в execute, строковые ключи, заглушки |

## 7. MVP-декомпозиция (инкременты, каждый тестируем headless)

1. **UI-050 `ui_core` foundation**: RawInput/UiId/Rect/Clip/DrawList/SideEffects,
   input router (hover/active/capture/focus), темы-токены; headless-тесты
   событий/батчей/валидации.
2. **UI-051 текст для UI**: использование `Font`/`FontAtlas`/`layout_text` в
   draw list (глифовые квады, цвет/альфа, перенос, DPI), `TextShaper` facade,
   тесты метрик/атласа; сложный шейпинг — позже.
3. **UI-052 `ui_immediate`**: Context/Ui/Memory, базовые виджеты (label/button/
   checkbox/slider/drag/text-edit/scroll/tabs/menu), фокус/Tab/шорткаты,
   тесты через синтетический ввод.
4. **UI-053 `dock`**: split-дерево, PanelId, tabs, drag/move/close/resize,
   JSON persistence + property-тесты инвариантов дерева.
5. **UI-054 `ui_render`**: контракт `Renderer`/`DrawCommand` для UI-батчей,
   headless-запись и GL-реализация (scissor, blend, depth off), атласы,
   клиппинг; нативная проверка в полном гейте.
6. **UI-055 `ui_hud` retained**: дерево/ECS-узлы, anchors/box/flex/grid,
   стили, текст/картинки, видимость, сериализация, привязка к игровым данным,
   фокус/press/click, headless-сцена.
7. **UI-056 HUD states/animations**: состояния/переходы, tween/easing/spring/
   timeline, пауза/детерминизм, пример HUD (health/score/меню паузы) с
   headless-тестами по dt.
8. **UI-057 `node_editor`**: канвас pan/zoom, ноды/порты/связи, hit-test,
   drag/selection/marquee/minimap, интеграция с `Graph` и инспектором.

## 8. Открытые решения (ADR-012)
- Где живёт retained-HUD: отдельный UI-мир vs компоненты в `Scene`/ECS.
- Точный контракт рендера UI: расширение `DrawCommand` vs отдельный
  `Renderer::submit_ui`; формат батча и шейдера.
- Текстовый шейпинг: объём собственного ядра vs подключаемый boundary-модуль.
- Плавающие окна редактора: нужны ли отдельные OS-окна или внутриоконные
  поверхности (как egui).
- Локализация/a11y/IME: минимальные хуки в `ui_core` сейчас, реализация — по
  мере продуктовой необходимости.
- Undo/redo и команды редактора: отдельный слой (не в виджетах).
