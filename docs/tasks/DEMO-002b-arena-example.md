# DEMO-002b — Нативное 3D-демо `examples/arena_demo.rs`: играбельная арена + главное меню

Статус: done (принято 30.12.2026 после ревью и ручного прогона; полные гейты
— в конце смены). Получено: 2026-12-30 01:22 GMT+3. Возвращено: 2026-12-30
01:30 GMT+3. Длительность (факт): 8 мин.

## Результат приёмки
- `3tone/examples/arena_demo.rs` (~2120 строк): нативное окно 1100×720
  «3Tone Arena — DEMO-002» через `NativeHost`/`GameApplication`.
- Состояния Menu / Playing / Paused / Result(Won|Lost) с переходами
  PLAY/CONTROLS/QUIT, RESUME/RESTART/MAIN MENU, PLAY AGAIN/MAIN MENU,
  QUIT → задокументированный `quit_process()` (`std::process::exit(0)`).
- 3D: процедурные меши/текстуры (звёздное небо на NDC-кваде z=0.98,
  сетчатый диск 16×16, кольцо, 8 пилонов, корабль с нормалями, сферы-орбы,
  октаэдры-мины); GA-позы `Motor::translation/rotation/compose`; lit-путь;
  камера от третьего лица с плавным следованием; в меню облёт живой арены;
  ресурсы грузятся один раз; `near=1.0` для корректного depth фона/арены.
- Игрок: наклон по скорости, boost-материал, мигание при cooldown (локальный
  таймер по факту уменьшения lives). UI: `ui_immediate::Ui` с полупрозрачной
  темой, `ui_text::shape_text`/`push_shaped_text`, кэш 22 текстовых слотов
  с фиксированными atlas_id и заменой `BTreeMap<u32,TextureAsset>` при смене
  строки; меню «3TONE ARENA» + PLAY/CONTROLS/QUIT, HUD (SCORE/TIME/LIVES/
  BOOST+полоса/подсказка), пауза, VICTORY/DEFEAT; текст центрируется и
  рисуется после виджетов; fallback UI через `ui_render::render_to_texture`
  + текстурированный квад при Err от GL `submit_ui`.
- Ввод: `InputSnapshot` → `UiInput` (курсор/левая кнопка/Enter/Tab/Space/
  Escape/стрелки, FocusGained/Lost), геймплей WASD/стрелки → move_x/move_z,
  Space/Shift boost, Esc пауза; фиксированный шаг 1/60 с аккумулятором,
  максимум 8 подшагов; `ArenaRun`.
- Проверки: `rustfmt`, `cargo clippy --example arena_demo -- -D warnings`
  — 0 ошибок (pedantic атрибутом примера), `cargo check --example arena_demo`
  — ok, `cargo test --lib` — 492 passed; ручной прогон в окне: меню →
  CONTROLS → PLAY → WASD+Space (BOOST ACTIVE) → Esc (PAUSED) → RESUME →
  поражение по таймеру/жизням (DEFEAT) → MAIN MENU → QUIT (exit 0).
  Скриншоты: `arena_menu5.png`, `arena_controls.png`, `arena_play4.png`,
  `arena_boost_move.png`, `arena_paused.png`, `arena_result.png`,
  `arena_menu_before_quit.png` в `%TEMP%\opencode\gui\shots\`.
- Открытые замечания: (1) `platform_win32::Win32Window::create` задаёт
  внешний размер окна 1100×720, клиент получается ~1084×681, а `size()`/
  viewport сообщают 1100×720 → хит-тест UI и картинка расходятся ~5% по
  вертикали (центры кнопок кликабельны, но у нижних зон смещение); нужно
  исправить платформенный расчёт клиентского размера (ADR/задача);
  (2) `ArenaRun` не имеет публичного геттера `cooldown()` — визуальный
  cooldown в примере локальный; (3) fallback UI непрозрачен и перекрывает
  3D — осознанное упрощение, на текущей машине GL UI-путь работает штатно.
- Управление: меню/пауза/результат — мышь, Tab/Shift+Tab, Enter/Space,
  Esc снимает паузу; Playing — WASD/стрелки, Space/Shift boost, Esc пауза.
Основание: `docs/DEMOS.md` (DEMO-002), DEMO-002a (`arena_demo.rs` — логика
готова), UI-052 (`ui_immediate`), UI-051b (`ui_text` → `UiDrawList`),
UI-054b (`Renderer::submit_ui` — GL UI с blend/scissor/атласами), UI-054a
(headless fallback), showcase-опыт (lit-меши/процедурные текстуры/фон).
Зависит от DEMO-002a и UI-050..054b (все в main).

## Цель
Новый **пример** `3tone/examples/arena_demo.rs` (Cargo example, запуск
`cargo run --example arena_demo`): полноценное нативное 3D-демо с
**играбельной механикой** (DEMO-002a: сбор орбов/уклонение от мин на арене)
и **настоящим главным меню** на UI-стеке движка (не запечённая картинка):
3D-сцена (lit-меши/нормали/процедурные текстуры/звёздный фон/камера от
третьего лица) + UI поверх через `Renderer::submit_ui` (alpha blend/scissor/
атласы). Всё в одном example-файле; библиотечные модули не менять (если
обнаружится мелкая нехватка публичного API — сообщить в отчёте, не обходить
хаки).

## Объём (`3tone/examples/arena_demo.rs`, новые файлы только этот; каталог
`3tone/examples/` создать при необходимости; `Cargo.toml` не трогать —
examples подхватываются автоматически)
1. **Окно/цикл**: `platform().create_render_target("3Tone Arena — DEMO-002",
   1100, 720)` → `NativeHost::new` → `host.run(&mut app)`;
   `GameApplication::on_update(dt, snapshot)` обновляет состояние/UI;
   `on_render(renderer)` рисует 3D (`renderer.submit(&commands)`), затем
   `renderer.submit_ui(ui.draw_list(), &atlases, [W,H])` (если GL `submit_ui`
   вернёт Err — fallback: отрендерить `ui_render::render_to_texture` и
   вывести как текстурированный квад, либо вернуть понятную ошибку; лучше
   реализовать fallback, чтобы демо работало даже без UI-шейдера).
2. **Состояния приложения**: `Menu`, `Controls` (или панель в меню),
   `Playing`, `Paused`, `Result(Won/Lost)`.
   - **Главное меню** (поверх живой 3D-сцены/вращающейся арены, UI
     полупрозрачный): заголовок «3TONE ARENA», подзаголовок, кнопки
     **PLAY**, **CONTROLS** (показывает/скрывает панель с управлением),
     **QUIT** (корректно завершает процесс/игру — например
     `std::process::exit(0)` после очистки или флаг+ранний возврат; окно
     `NativeHost` не имеет close API — допустимо `std::process::exit(0)` в
     обработчике QUIT, задокументируй); навигация мышью (hover/press/click)
     и клавиатурой (Tab/Shift+Tab/Enter/Space через `ui_immediate`), фокус
     виден.
   - **Playing**: HUD на `UiDrawList` поверх 3D (полупрозрачные панели/текст):
     `SCORE n/10`, `LIVES ♥/3` (или `LIVES 3`), `TIME 00:45` (целые секунды
     или десятые — кэшируй текст по слотам), подсказка управления кратко,
     индикатор BOOST; `Escape` — пауза; `WASD`/стрелки — движение
     (`move_x/move_z`), `Space`/Shift — boost; фиксированный шаг симуляции
     (аккумулятор `dt`, шаг `1/60`, не более 4–8 подшагов за кадр; вход
     копируется в `ArenaInput`; детерминизм логики — из DEMO-002a).
   - **Paused**: затемняющая панель + кнопки RESUME / RESTART / MAIN MENU
     (и подсказка Esc); мир за панелью продолжает рендериться статично (или
     с паузой анимации).
   - **Result(Won/Lost)**: панель «VICTORY»/«DEFEAT», итоговый счёт/время,
     кнопки PLAY AGAIN (новый `ArenaRun::new(seed)` с новым seed) и MAIN
     MENU.
   - Переходы: Menu PLAY → Playing (новый раунд); Won/Lost → Result;
     MAIN MENU → Menu; Quit — выход.
3. **3D-сцена (собственные процедурные меши/текстуры, без внешних ассетов)**:
   - **Миры/арена**: пол — большой диск/квад с сетчатой/неоновой текстурой
     (например 16×16 grid, процедурная RGBA8), граница арены — кольцо из
     столбиков/дуг или torus (визуально радиус ~8), фон — звёздное
     небо/туманность (процедурная текстура 1100×720 на полноэкранном кваде
     с identity-камерой, как в showcase), возможно светящиеся пилоны.
   - **Игрок**: корабль/челнок (собственный меш с нормалями: вытянутая
     пирамида/октаэдр/крылья; яркая cyan/white текстура), поза через
     `Motor::translation(px,py,pz).compose(&Motor::rotation(...))` с
     наклоном по скорости/поворотом; при boost — визуальный акцент (цвет
     или доп. кольцо/полоса).
   - **Орбы**: сферы/октаэдры с яркой текстурой (жёлто-золотые/бирюзовые),
     вращение/парение по времени (визуальное, не влияет на логику),
     позиции из `ArenaRun::orbs()` (y из логики).
   - **Мины**: красные/тёмные сферы/шипы с текстурой, вращение; позиции из
     `ArenaRun::hazards()`. При cooldown игрока — визуальный мигающий
     оттенок/прозрачность альбедо.
   - **Камера**: перспектива (`set_perspective`), следование за игроком от
     третьего лица (`look_at`): камера выше/позади, плавно/детерминированно
     следует за позицией игрока; арена и цели хорошо видны; кадр не должен
     обрезать сцену.
   - **Освещение**: существующий GL lit-путь (нормали+текстуры; направленный
     свет [1,1,1]); используйте `MeshAsset::new(...).with_normals(...)`,
     `TextureAsset`/`Material::with_texture`, `ResourceArena`/handles,
     `upload_*` один раз в `on_init` (не пересоздавать каждый кадр);
     `DrawCommand::SetCamera/Clear/DrawIndexed`; фон — `SetCamera` identity +
     NDC-квад с z≈0.98, затем 3D-камера; UI — `submit_ui` после 3D.
   - Никаких внешних ассетов/шрифтов из `gres/`; шрифт UI — системный
     TTF (`C:/Windows/Fonts/arial.ttf`, fallback `DejaVuSans.ttf`/
     `/System/Library/Fonts/Helvetica.ttc` и т.п.), при отсутствии —
     понятная ошибка.
4. **UI/текст**:
   - Использовать `ui_immediate::Ui` (`button`, `checkbox`? не обязателен,
     `slider`? опционально), `ui_core` (`UiInput` из `InputSnapshot`:
     курсор/левая кнопка как `PointerMoved/Down/Up`, клавиши
     Enter/Space/Tab/Escape и стрелки; `pixels_per_point=1.0`,
     viewport 1100×720), `ui_text::shape_text`/`push_shaped_text` с
     **кэшем текстовых слотов** (фиксированный `atlas_id` на слот; при
     изменении строки перешейпить и заменить запись в `BTreeMap<u32,
     TextureAsset>`; не плодить атласы каждый кадр бесконечно) — кириллица
     в UI допустима/приветствуется (arial поддерживает; synthesize
     Cyrillic labels e.g. «ИГРАТЬ» or use English; главное читаемость).
     Текст центрировать по rect кнопок/панелей, рисовать после виджетов
     (поверх).
   - Меню/HUD/пауза/результат — через `UiDrawList` (полупрозрачные панели
     `Color` с alpha <255, акценты), НЕ через запечённую картинку; фон
     3D-сцены должен просвечивать через полупрозрачные элементы (проверка
     alpha blend GL).
5. **Ввод**:
   - Маппинг кодов `InputSnapshot` (Win32/GLFW-подобные): W/A/S/D = 87/65/83/68,
     стрелки = 265/263/264/262, Space=32, Enter=257, Tab=258, Escape=256,
     левая кнопка мыши код 0; курсор `snapshot.cursor` — клиентские
     координаты окна (физические ≈ логические при ppp=1).
   - `UiInput` собирать каждый кадр из снапшота (PointerMoved всегда/при
     изменении, PointerDown/Up по `mouse_buttons_pressed/released`,
     KeyDown по `keys_pressed` для UI-клавиш, FocusGained/Lost по
     `snapshot.focused`, dt).
   - Для геймплея: `keys_down` W/A/S/D/стрелки → `move_x/move_z`
     (нормализовать/доверить `ArenaRun::step`), Space boost;
     `Escape` переключает Pause только в Playing/Paused; на Menu/Result
     Escape не должен ломать UI.
6. **Качество/проверки**:
   - `cargo check --example arena_demo`, `cargo clippy --example arena_demo --
     -D warnings` (0 ошибок; без `#[allow]` и без `unwrap()` в горячем коде;
     пример должен быть чистым под pedantic), `rustfmt examples/arena_demo.rs`,
     `cargo test --lib` (492+ зелёные; логика DEMO-002a уже покрыта).
   - Если возможно — локально запустить `cargo run --example arena_demo`
     (окно/среда могут не дать — не блокируйся; сообщи). Владелец проверит
     нативное окно, меню/геймплей скриншотами и запишет в журнал.
   - Нет внешних зависимостей; `unsafe` не добавлять; MSRV 1.70; никаких
     изменений `3tone/rust/src/*`/docs/CHANGELOG/README.
   - Отчёт по Agents.md с временем, управлением, скриншотами (если удалось
     запустить), рисками; **не делать commit**.

## Признаки игрушечной реализации (не принимать)
- Меню как запечённая картинка/текстура или кнопки без кликов/фокуса; нет
  реальных переходов Menu→Playing→Paused/Result→Menu; HUD не обновляется.
- Сцена без 3D (2D спрайты/только квады), нет lit-мешей/нормалей/камеры
  от третьего лица/фона; объекты не соответствуют логике (`orbs/hazards/
  player`); нет управления WASD/стрелки/boost; нет победы/поражения/
  рестарта; недетерминированная логика в обход `ArenaRun`.
- Утечки ресурсов/пересоздание мешей-текстур каждый кадр (кроме
  UI-атласов по слотам), падения/panic на старте/вводе, `#[allow]`,
  `unwrap()` в горячем коде, изменения библиотечных файлов.
- Тесты/проверки только «компилируется»; нет ручного запуска/скриншотов
  (если среда позволяет).

## Не-цели
- Сетевая игра, сохранения, настройки графики/звука (звук — опционально,
  не обязателен для DEMO-002b); новые библиотечные модули (использовать
  существующие); идеальный баланс/большой контент; Linux-специфичные
  проверки (CI позже).
