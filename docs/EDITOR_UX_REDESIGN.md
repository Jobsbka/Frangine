# 3Tone Editor — редизайн рабочего пространства (01.01.2027)

Причина: живой прогон `examples/editor` показал игрушечное состояние:
вьюпорт — фиксированный превью-рендер с текстовой плашкой и только
orbit/pan/zoom; нельзя выбрать/подвинуть объект; интерфейс — нагромождение
текстовых кнопок в несколько строк; панели расположены случайно; статус-бар
перекрывает текст. Принято решение перестроить редактор по образцу
продовых DCC/игровых редакторов, а не латать текущий дашборд.

## 1. Как устроены мейнстрим-редакторы (исследование 01.01.2027)

Источники (официальные руководства):
- Godot — «First look at Godot's interface»:
  https://docs.godotengine.org/en/latest/getting_started/introduction/first_look_at_the_editor.html
  и «Introduction to 3D»:
  https://docs.godotengine.org/en/stable/learning/features/3d/introduction_to_3d.html
- Unity — «Unity Editor windows and views reference»:
  https://docs.unity.com/en-us/engine/6000.5/manual/unity-editor/editor-windows-views-reference
  и «Scene view / Positioning GameObjects»:
  https://docs.unity.com/en-us/engine/6000.6/manual/working-with-scenes/scenes-manage-gameobjects/positioning-game-objects
- Unreal — «Unreal Editor Interface»:
  https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-editor-interface,
  «Viewport Controls»:
  https://docs.unrealengine.com/en-US/BuildingWorlds/LevelEditor/Viewports/ViewportControls
  и «Viewport Toolbar»:
  https://dev.epicgames.com/documentation/unreal-engine/viewport-toolbar?lang=en-US
- Blender — «3D Viewport»:
  https://docs.blender.org/manual/en/latest/editors/3dview/index.html,
  «Viewport Gizmos»:
  https://docs.blender.org/manual/en/latest/editors/3dview/display/gizmo.html,
  «Outliner» и «Properties Editor»:
  https://docs.blender.org/manual/en/latest/editors/outliner/interface.html,
  https://docs.blender.org/manual/en/latest/editors/properties_editor.html

Общие закономерности:
1. **Вьюпорт — главная рабочая область** (обычно 55–70% окна). Он не завален
   текстом: максимум компактная панель инструментов/режимов и мелкие
   подсказки; выделение и манипуляция объектами — прямо во вьюпорте.
2. **Трёхколоночный workbench**: слева — иерархия сцены (Outliner / Scene /
   Hierarchy), в центре — вьюпорт, справа — контекстный Inspector/Details/
   Properties. Снизу — сворачиваемая панель (Content/Console/Profiler/
   Timeline), а не постоянный набор больших плиток.
3. **Прямое манипулирование**: клик по объекту во вьюпорте = выбор (синхронно
   с Outliner и Inspector); Move/Rotate/Scale gizmo (оси X/Y/Z + центр/кольца/
   плоскости), drag мышью, snapping (сетка/углы/масштаб), локальные/мировые
   оси, F — фокус на выбранном, Home — сброс камеры; Undo/Redo на изменения.
4. **Компактный верх**: меню/вкладки рабочих пространств (Layout/Modeling/
   Animation/Nodes и т.п.), быстрые команды (Save/Undo/Redo), переключатель
   инструментов; без простыни текстовых кнопок на все панели.
5. **Контекстный инспектор**: свойства выбранного объекта (Transform:
   position/rotation/scale, слой, модуль, материал), при пустом выборе —
   свойства сцены/проекта. Никакого смешения с параметрами графа без
   переключения контекста/рабочего пространства.
6. **Визуальная дисциплина**: нейтральная тёмная тема, аккуратные отступы
   4/8 px, единые размеры шрифта (11–13 px), заголовки секций, разделители,
   иконки/компактные кнопки 22–24 px, hover/active/focus, обрезка с `…`,
   без наложений и обрезанных подписей; RU по умолчанию, EN опционально.
7. **Раскладка запоминается** (панели/сайзы/раскрытые области), есть
   безопасные минимумы размеров и поведение на 1024×640 и 1280×800.

## 2. Целевое рабочее пространство 3Tone

```
+--------------------------------------------------------------------+
| 3Tone · <проект>   [Модель][Узлы][Анимация][Локация][Риггинг]      |
|   File/команды: Сохранить, Undo, Redo, ...        [RU/EN] [Тема]   |
+----------------+----------------------------------+----------------+
| Сцена (Outliner)|  Viewport                        | Инспектор       |
| поиск/фильтр    |  [Select|Move|Rotate|Scale]      | Transform       |
| дерево объектов |  сетка, оси, gizmo, подсветка    | Pos/Rot/Scale   |
| видимость/слои  |  выбор/перетаскивание объектов   | Слой/Модуль/    |
|                 |  компактная подсказка камеры     | Материал        |
+----------------+----------------------------------+----------------+
| Контент | Консоль | Профайлер | Таймлайн/Лог (сворачиваемая, ~160px)|
+--------------------------------------------------------------------+
| статус-бар: FPS/режим | выделение | короткий статус | файл/ошибка  |
+--------------------------------------------------------------------+
```

- Рабочие пространства: `Модель` (Outliner+Viewport+Inspector+Content),
  `Узлы` (Node Graph + Inspector/Console), `Локация` (Scene/Outliner+
  Viewport+Location params+Inspector), `Риггинг` (Outliner/скелет+Viewport
  превью+Rigging). Панели внутри workspace можно доковать/скрывать, но
  дефолт должен быть чистым и предсказуемым.
- `Node Graph`, `Location`, `Rigging` перестают быть постоянными большими
  плитками на главном экране; это рабочие пространства/вкладки нижней или
  правой панели. Top bar больше не содержит 18 текстовых кнопок.
- Вьюпорт: собственный toolbar (компактные кнопки/иконки Select/Move/
  Rotate/Scale, Local/Global, Snap, View/Focus/Home), 3D-сетка/оси,
  выделение и манипуляция объектами сцены (T-222), камера RMB orbit,
  MMB/Shift+RMB pan, wheel zoom, F — фокус.
- Inspector: для выбранного объекта — Transform (Position/Rotation/Scale)
  с числовыми полями и drag-редактированием, слой/видимость, модуль/материал;
  для пустого выбора — сводка сцены/проекта. Все изменения идут через
  `CommandHistory` (Undo/Redo).
- Визуал: единая тёмная тема, компактные контролы, тултипы, никаких
  перекрытий текста; статус-бар с детерминированной раскладкой; ленивые
  панели не мешают вьюпорту.

## 3. Фазы реализации

1. **T-221 (P0)** — Workbench shell: рабочие пространства, трёхколоночный
   layout с Outliner/Viewport/Inspector, сворачиваемая нижняя панель,
   компактный top bar, перенос Location/Rigging/Node Graph в workspace,
   визуальная система/типографика/обрезка, исправленный статус-бар,
   RU/EN, сохранение layout. Existing tests + новые тесты раскладки.
2. **T-222 (P0)** — Viewport direct manipulation: отображение сцены/сетки/
   осей/выделения, picking кликом, hover/selection подсветка, Move/Rotate/
   Scale gizmo и drag с snapping, Local/Global, F/Home, синхронизация
   Outliner ↔ Viewport ↔ Inspector, изменения через CommandHistory,
   сохранение/загрузка сцены.
3. **T-223 (P1)** — Полировка/масштабирование: иконки/тултипы, контекстные
   меню, горячие клавиши W/E/R/Q, поиск по сцене, множественное выделение,
   адаптивность 1024×640…1920×1080, визуальные регресс-тесты/скриншоты.

Критерий приёмки: владелец запускает `examples/editor` вживую на 1280×800 и
1024×640, снимает скриншоты и проверяет сценарий «выбрать объект во вьюпорте
→ подвинуть/повернуть/масштабировать → увидеть изменения в Outliner/
Inspector → Undo/Redo → сохранить/загрузить», отсутствие наложений/клиппинга,
русскую локализацию, правила Agents.md и все гейты.
# 3Tone Editor — редизайн рабочего пространства (01.01.2027)

Причина: живой прогон `examples/editor` показал игрушечное состояние:
вьюпорт — фиксированный превью-рендер с текстовой плашкой и только
orbit/pan/zoom; нельзя выбрать/подвинуть объект; интерфейс — нагромождение
текстовых кнопок в несколько строк; панели расположены случайно; статус-бар
перекрывает текст. Принято решение перестроить редактор по образцу
продовых DCC/игровых редакторов, а не латать текущий дашборд.

## 1. Как устроены мейнстрим-редакторы (исследование 01.01.2027)

Источники (официальные руководства):
- Godot — «First look at Godot's interface»:
  https://docs.godotengine.org/en/latest/getting_started/introduction/first_look_at_the_editor.html
  и «Introduction to 3D»:
  https://docs.godotengine.org/en/stable/learning/features/3d/introduction_to_3d.html
- Unity — «Unity Editor windows and views reference»:
  https://docs.unity.com/en-us/engine/6000.5/manual/unity-editor/editor-windows-views-reference
  и «Scene view / Positioning GameObjects»:
  https://docs.unity.com/en-us/engine/6000.6/manual/working-with-scenes/scenes-manage-gameobjects/positioning-game-objects
- Unreal — «Unreal Editor Interface»:
  https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-editor-interface,
  «Viewport Controls»:
  https://docs.unrealengine.com/en-US/BuildingWorlds/LevelEditor/Viewports/ViewportControls
  и «Viewport Toolbar»:
  https://dev.epicgames.com/documentation/unreal-engine/viewport-toolbar?lang=en-US
- Blender — «3D Viewport»:
  https://docs.blender.org/manual/en/latest/editors/3dview/index.html,
  «Viewport Gizmos»:
  https://docs.blender.org/manual/en/latest/editors/3dview/display/gizmo.html,
  «Outliner» и «Properties Editor»:
  https://docs.blender.org/manual/en/latest/editors/outliner/interface.html,
  https://docs.blender.org/manual/en/latest/editors/properties_editor.html

Общие закономерности:
1. **Вьюпорт — главная рабочая область** (обычно 55–70% окна). Он не завален
   текстом: максимум компактная панель инструментов/режимов и мелкие
   подсказки; выделение и манипуляция объектами — прямо во вьюпорте.
2. **Трёхколоночный workbench**: слева — иерархия сцены (Outliner / Scene /
   Hierarchy), в центре — вьюпорт, справа — контекстный Inspector/Details/
   Properties. Снизу — сворачиваемая панель (Content/Console/Profiler/
   Timeline), а не постоянный набор больших плиток.
3. **Прямое манипулирование**: клик по объекту во вьюпорте = выбор (синхронно
   с Outliner и Inspector); Move/Rotate/Scale gizmo (оси X/Y/Z + центр/кольца/
   плоскости), drag мышью, snapping (сетка/углы/масштаб), локальные/мировые
   оси, F — фокус на выбранном, Home — сброс камеры; Undo/Redo на изменения.
4. **Компактный верх**: меню/вкладки рабочих пространств (Layout/Modeling/
   Animation/Nodes и т.п.), быстрые команды (Save/Undo/Redo), переключатель
   инструментов; без простыни текстовых кнопок на все панели.
5. **Контекстный инспектор**: свойства выбранного объекта (Transform:
   position/rotation/scale, слой, модуль, материал), при пустом выборе —
   свойства сцены/проекта. Никакого смешения с параметрами графа без
   переключения контекста/рабочего пространства.
6. **Визуальная дисциплина**: нейтральная тёмная тема, аккуратные отступы
   4/8 px, единые размеры шрифта (11–13 px), заголовки секций, разделители,
   иконки/компактные кнопки 22–24 px, hover/active/focus, обрезка с `…`,
   без наложений и обрезанных подписей; RU по умолчанию, EN опционально.
7. **Раскладка запоминается** (панели/сайзы/раскрытые области), есть
   безопасные минимумы размеров и поведение на 1024×640 и 1280×800.

## 2. Целевое рабочее пространство 3Tone

```
+--------------------------------------------------------------------+
| 3Tone · <проект>   [Модель][Узлы][Анимация][Локация][Риггинг]      |
|   File/команды: Сохранить, Undo, Redo, ...        [RU/EN] [Тема]   |
+----------------+----------------------------------+----------------+
| Сцена (Outliner)|  Viewport                        | Инспектор       |
| поиск/фильтр    |  [Select|Move|Rotate|Scale]      | Transform       |
| дерево объектов |  сетка, оси, gizmo, подсветка    | Pos/Rot/Scale   |
| видимость/слои  |  выбор/перетаскивание объектов   | Слой/Модуль/    |
|                 |  компактная подсказка камеры     | Материал        |
+----------------+----------------------------------+----------------+
| Контент | Консоль | Профайлер | Таймлайн/Лог (сворачиваемая, ~160px)|
+--------------------------------------------------------------------+
| статус-бар: FPS/режим | выделение | короткий статус | файл/ошибка  |
+--------------------------------------------------------------------+
```

- Рабочие пространства: `Модель` (Outliner+Viewport+Inspector+Content),
  `Узлы` (Node Graph + Inspector/Console), `Локация` (Scene/Outliner+
  Viewport+Location params+Inspector), `Риггинг` (Outliner/скелет+Viewport
  превью+Rigging). Панели внутри workspace можно доковать/скрывать, но
  дефолт должен быть чистым и предсказуемым.
- `Node Graph`, `Location`, `Rigging` перестают быть постоянными большими
  плитками на главном экране; это рабочие пространства/вкладки нижней или
  правой панели. Top bar больше не содержит 18 текстовых кнопок.
- Вьюпорт: собственный toolbar (компактные кнопки/иконки Select/Move/
  Rotate/Scale, Local/Global, Snap, View/Focus/Home), 3D-сетка/оси,
  выделение и манипуляция объектами сцены (T-222), камера RMB orbit,
  MMB/Shift+RMB pan, wheel zoom, F — фокус.
- Inspector: для выбранного объекта — Transform (Position/Rotation/Scale)
  с числовыми полями и drag-редактированием, слой/видимость, модуль/материал;
  для пустого выбора — сводка сцены/проекта. Все изменения идут через
  `CommandHistory` (Undo/Redo).
- Визуал: единая тёмная тема, компактные контролы, тултипы, никаких
  перекрытий текста; статус-бар с детерминированной раскладкой; ленивые
  панели не мешают вьюпорту.

## 3. Фазы реализации

1. **T-221 (P0)** — Workbench shell: рабочие пространства, трёхколоночный
   layout с Outliner/Viewport/Inspector, сворачиваемая нижняя панель,
   компактный top bar, перенос Location/Rigging/Node Graph в workspace,
   визуальная система/типографика/обрезка, исправленный статус-бар,
   RU/EN, сохранение layout. Existing tests + новые тесты раскладки.
2. **T-222 (P0)** — Viewport direct manipulation: отображение сцены/сетки/
   осей/выделения, picking кликом, hover/selection подсветка, Move/Rotate/
   Scale gizmo и drag с snapping, Local/Global, F/Home, синхронизация
   Outliner ↔ Viewport ↔ Inspector, изменения через CommandHistory,
   сохранение/загрузка сцены.
3. **T-223 (P1)** — Полировка/масштабирование: иконки/тултипы, контекстные
   меню, горячие клавиши W/E/R/Q, поиск по сцене, множественное выделение,
   адаптивность 1024×640…1920×1080, визуальные регресс-тесты/скриншоты.

Критерий приёмки: владелец запускает `examples/editor` вживую на 1280×800 и
1024×640, снимает скриншоты и проверяет сценарий «выбрать объект во вьюпорте
→ подвинуть/повернуть/масштабировать → увидеть изменения в Outliner/
Inspector → Undo/Redo → сохранить/загрузить», отсутствие наложений/клиппинга,
русскую локализацию, правила Agents.md и все гейты.


## 4. Дополнение: deep-research отчёт владельца (01.01.2027)

Владелец добавил docs/deep-research-report UI EDITIOR.md — сравнительное
исследование Godot/Unity/Unreal (архитектура, визуальная организация, CJM,
источники). Ключевые выводы, обязательные к учёту в 3Tone:

- **Четыре уровня архитектуры**: Workspace Manager (контекст деятельности и
  раскладка), Document Manager (открытые сцены/материалы/меши/анимации),
  Dock Manager (перемещаемые вспомогательные панели), Viewport/Canvas Host
  (специализированные области: World Viewport, Runtime Viewport, Asset
  Viewport, Graph Canvas, Timeline, Diagnostic View, UI Canvas).
- **Workspace — это контекст деятельности, а не просто набор панелей**:
  переключение workspace меняет доступные инструменты/представления, но
  сохраняет выбранный объект/ресурс и контекст (Unity/Godot/Unreal CJM).
- **Global Toolbar**: Project · Save · Undo · Redo · Run · Search · Commands —
  компактно, без простыни кнопок.
- **Inspector контекстный, но непрерывный**: свойства выбранной сущности;
  переход объект → ресурс/материал/узел сохраняет контекст.
- **Bottom Tool Dock** (Console/Debugger/Profiler/Resource Monitor/Build
  Output) — сворачиваемый, не конкурирует с центральным viewport.
- **Не каждый инструмент — отдельное окно**: постоянные доки, временные
  панели, специализированные редакторы и полноразмерные аналитические окна
  различаются; специализированные представления (Graph, Rigging, Location,
  Content, Profiler) живут внутри оболочки, а не как случайные плитки.
- **Гибрид для 3Tone**: организация по рабочим пространствам Godot +
  оконная свобода Unity + специализированные контексты Unreal; инструменты
  доступны из нескольких точек входа (меню/панель/горячая клавиша/контекст).
- **Практические workspace-контексты** (внедрять только реально работающие,
  без пустых заглушек): Мир/World (Outliner+Viewport+Inspector+Transform),
  Локация (NativeScene/Outliner+Viewport+Location+Inspector), Узлы/Graph
  (NodeGraph+Inspector+Console), Риггинг/Анимация (скелет/веса/превью+
  CommandHistory), Ассеты (Content/Resource Inspector), Диагностика
  (Console/Profiler). Архитектура должна позволять добавлять Geometry/
  Materials/UI/Runtime workspace без переписывания оболочки.
- **Визуальный фокус**: центральная рабочая область выражена, боковые доки
  системные, нижняя область — инструментальный контейнер, интерфейс не
  показывает одновременно все подсистемы; визуальный шум минимизируется.
