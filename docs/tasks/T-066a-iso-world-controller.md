# T-066a — Изометрический мир и персонажи (CPU-ядро): TileMap, iso-конверсия, A*, контроллер, взаимодействия

Статус: done (принято 30.12.2026 после доработки; полные гейты — в конце
смены). Исполнитель: Arena Agent (ветка `arena/8d4e1189-frangine`, коммит
`5ddb045`, `iso_world.rs` 3041 строка + `pub mod iso_world;`), получено
16:49, затем платный субагент исправил 7 падающих тестов/баги за 2 мин
(16:50–16:52); интеграция в main — 30.12.2026. P1. Основание:
`docs/DEMOS.md` DEMO-003 (изометрическая RPG
с персонажами/диалогами), T-065 (`dialogue.rs`), `docs/ARCHITECTURE.md`
(не-MVP, production-grade). Зависит от существующих `json.rs`/`ga.rs`
(в main); рендер/камера/визуал персонажей — T-066b/DEMO-003.

## Цель
Новый модуль `3tone/rust/src/iso_world.rs` (+ строка `pub mod iso_world;` в
`lib.rs`; другие файлы не трогать): детерминированное CPU-ядро изометрической
RPG для DEMO-003: тайловая карта с проходимостью/дверями, конверсия
grid↔world (Y-up XZ-плоскость) и изометрическая проекция на экран (2D),
поиск пути A* с лимитами, контроллер персонажа (движение с коллизиями,
скольжение вдоль стен, круговые препятствия, поворот через GA `Motor`),
сущности/NPC/двери/предметы и детерминированное взаимодействие по близости
(диалог/дверь/предмет), типизированные ошибки/лимиты, headless-тесты.
Без GPU/окна/UI (UI-диалог/камера/рендер — T-066b/DEMO-003). Никаких
`Quaternion`/`Matrix4` math path; позиции — `[f32;3]` на границе, поворот
лица — `Motor` (вращение вокруг Y). Не-MVP: лимиты расширяемы.

## Объём (только `3tone/rust/src/iso_world.rs` новый + `pub mod iso_world;`
в `lib.rs`; другие файлы/docs не трогать)
1. **Лимиты/ошибки:** `MAX_TILE_MAP_DIM` (напр. 256), `MAX_ENTITIES`
   (напр. 1024), `MAX_PATH_NODES`/`MAX_PATH_ITERATIONS` (напр. 4096/16384),
   `MAX_TILE_SIZE`/разумные границы; `IsoError` (Debug/Clone/PartialEq/
   Display+Error; `InvalidDimensions`, `TileOutOfBounds`, `InvalidTileSize`,
   `NonFiniteValue`, `InvalidPosition`, `InvalidRadius`, `TooManyEntities`,
   `DuplicateEntity`, `UnknownEntity`, `EntityOutOfBounds`, `NoPath`,
   `PathTooLong`/`PathLimitExceeded`, `InvalidMapRow`, `InvalidDialogueId` и
   т.п. — без паник).
2. **`Tile`/`TileMap`** (Clone/Debug/PartialEq):
   - `Tile { Floor, Wall, Water, Door { open: bool }, Exit }` (Copy/Eq;
     `floor`/`wall`/`water`/`door`/`exit`; `is_walkable(open_doors)`:
     Floor/Exit/Door{open:true} true, Wall/Water/Door{open:false} false;
     документировать);
   - `TileMap { width: usize, height: usize, tiles: Vec<Tile>, tile_size:
     f32 (метры, default 1.0; >0 finite) }` (или конструктор с tile_size);
     `new(width, height, fill: Tile, tile_size)`, `from_rows(&[&str],
     tile_size) -> Result<Self, IsoError>` (символы: `.` Floor, `#` Wall,
     `~` Water, `D` закрытая Door, `d` открытая Door, `E` Exit; строки
     одинаковой длины, 1..=MAX_TILE_MAP_DIM; ошибка на неизвестный символ/
     пустую карту/разную длину), `get(x: i32, y: i32) ->
     Option<Tile>`/`tile_at`, `set_tile(x, y, tile) -> Result`,
     `in_bounds`, `is_walkable(x, y)`, `open_door/close_door`/`toggle_door`
     (только если Tile::Door; ошибка `InvalidTile`/`NotADoor`), `width()`,
     `height()`, `tile_size()`, `cells()` iterator/rows.
   - **Конверсия grid↔world (Y-up, XZ):** `grid_to_world(x: i32, y: i32)
     -> Result<[f32; 3], IsoError>` — центр тайла `((x+0.5)*ts, 0,
     (y+0.5)*ts)`; `world_to_grid([f32;3]) -> Result<(i32,i32), IsoError>`
     (по XZ, finite, floor; y игнорируется; вне карты — ошибка/координата с
     проверкой in_bounds? — документировать); round-trip тесты.
   - **Изометрия (2D):** `iso_project(world: [f32;3], origin: [f32;2],
     scale: f32) -> Result<[f32;2], IsoError>` и `iso_unproject(screen:
     [f32;2], origin, scale, ground_y: f32) -> Result<[f32;3], IsoError>`
     (классическая 2:1/2.5D проекция: screen_x = origin.x + (wx - wz) *
     scale; screen_y = origin.y + (wx + wz) * scale * 0.5 - wy * scale
     (или задокументированная формула); обратная для ground_y: решение
     системы; finite/scale>0; round-trip на плоскости земли и с высотой
     (для ground_y); тесты углов/центра/точности 1e-4, неfinite/scale<=0 ->
     ошибка).
3. **A* pathfinding:** `find_path(map: &TileMap, start: (i32,i32), goal:
   (i32,i32), max_nodes: usize?) -> Result<Vec<(i32,i32)>, IsoError>`:
   - 4-направленное (или 8 с запретом среза углов? — выбрать 4-way для
     детерминизма/простоты, документировать), start/goal в границах
     (ошибка), непроходимый goal -> `NoPath`, start==goal -> `vec![start]`,
     start непроходим? — по правилам (разрешить/ошибка, документировать),
     двери учитываются по `is_walkable`; детерминированный порядок соседей,
     tie-break в приоритете (f, затем h, затем x, затем y — детерминизм),
     бинарная куча/свой (без внешних крейтов), лимит итераций/узлов ->
     `PathLimitExceeded`; результат — путь включая start и goal, без
     повторов, каждый шаг проходим; `BTreeMap`/Vec; тесты: прямой путь,
     стены/лабиринт, обход, непроходимый -> NoPath, start==goal, дверь
     открыта/закрыта, лимит, детерминизм.
4. **Сущности/взаимодействия:**
   - `EntityId(pub u32)` (Copy/Eq/Ord/Hash? — Ord для детерминизма) или u32;
   - `EntityKind { Player, Npc { dialogue: Option<String> }, Door,
     Item { item: String } }` (Clone/Debug/PartialEq); `Entity { id:
     EntityId, kind: EntityKind, name: String (≤128), position: [f32;3],
     radius: f32 (>=0, player/NPC), interaction_range: f32 (>=0),
     facing: Motor (или yaw: f32, facing_motor()), active: bool }` (Clone/
     Debug/PartialEq; конструктор/валидация: finite position/radius/range,
     в границах карты/или позиция world coordinates finite);
   - `IsoWorld { map: TileMap, entities: Vec<Entity>, next_id/... }` (или
     `EntityStore` внутри): `new(map)`, `spawning` methods `add_entity
     (kind, name, position, radius, interaction_range) -> Result<EntityId,
     IsoError>` (лимит MAX_ENTITIES, id автоинкремент или явный;
     валидация), `remove_entity`, `entity(&self, id) -> Option<&Entity>`,
     `entities(&self)`/`entity_mut`? (осторожно с инвариантами),
     `player_id()/set_player(id)` (или Player kind; найти игрока),
     `set_entity_position(id, pos)` (валидация/коллизии — по политике),
     `open_door/toggle_door(tile)` (через map);
   - **Контроллер движения:** `CharacterController`/`move_character(world:
     &mut IsoWorld, id: EntityId, desired_velocity: [f32;3], dt: f32) ->
     Result<MoveResult, IsoError>` или метод `IsoWorld::move_entity(id,
     velocity, dt)`:
     * dt finite >=0/velocity finite; radius >0 для коллизий;
     * движение в XZ-плоскости (Y сохраняется/0): раздельные оси (сначала
       X, затем Z) для скольжения вдоль стен: проверка новых позиций
       против проходимости тайлов (центр/радиус — либо проверка
       перекрытия круга с непроходимыми тайлами/стенами; разумно:
       проверить, что позиция с радиусом не заходит в непроходимые
       тайлы/границы + круговые коллизии с другими сущностями (NPC/
       игрок) через distance >= r1+r2; при столкновении по оси —
       остановиться по этой оси, продолжить по другой (скольжение);
       без туннелирования при больших dt? — разбить на подшаги
       (max_step ~ radius/2 или tile_size/4, ограниченный лимит) —
       документировать; детерминированный порядок проверки сущностей по id;
     * обновить facing `Motor` по направлению движения (если скорость >
       epsilon; yaw = atan2(dx, dz) или соглашение; `Motor::rotation([0,1,0],
       yaw)`), вернуть `MoveResult { moved: bool, position, facing,
       blocked_x/blocked_z }`;
     * тесты: свободное движение/скорость*время; стена по X/Z; скольжение
       вдоль стены (диагональ в стену -> движение по касательной);
       границы карты; коллизия с NPC (не проходит сквозь); dt=0/NaN/Inf/
       negative -> ошибка; большой dt без туннелирования через стену;
       детерминизм (два прогона бит-в-бит).
   - **Взаимодействие:** `nearest_interactable(world, from_id/position,
     range_override: Option<f32>) -> Option<Interactable>` или
     `find_interaction(world, actor_id) -> Result<Option<Interaction>,
     IsoError>`: ищет активные сущности кроме самого актора (NPC с
     dialogue/door/item) в радиусе `interaction_range` (actor + target?
     использовать target.interaction_range или distance <=
     actor.interaction_range + target.radius; документировать), выбирает
     ближайшую по XZ-расстоянию; tie-break — по EntityId; возвращает
     `Interaction { entity: EntityId, kind: InteractKind }` где
     `InteractKind::Dialogue { dialogue: Option<String> }` / `Door { tile:
     (i32,i32) }` / `Item { item: String }` (для двери — тайл, вычисленный
     из позиции/сохранённый; можно Door entity с tile/pos; `use_door`
     переключает map door по тайлу; item — пометить active=false/
     collected? или interact возвращает событие, мутация коллекции —
     `interact` method returns `InteractionOutcome { event: ... }`); простая
     `interact(world, actor_id) -> Result<Option<InteractionOutcome>,
     IsoError>`: NPC -> event Dialogue{dialogue}; Door -> toggle map door at
     target tile (если дверь) + event; Item -> active=false + event; без
     диалоговой системы T-065 (возвращает id/имя, интеграция в DEMO-003);
     тесты: ближайший выбор/tie-break, вне радиуса -> None, дверь
     открывается/закрывается и меняет проходимость/A*, предмет исчезает,
     NPC с диалогом, неактивные/сам актор игнорируются; детерминизм.
5. **Оформление/проверки:** doc-комментарии на английском (формулы
   конверсии/изометрии, коллизии/подшаги/скольжение, A* порядок/tie-break,
   радиан/градусы, семантика взаимодействий, лимиты, не-MVP). MSRV 1.70,
   zero-deps, без `unsafe`/`#[allow]`/`unwrap()`/`expect()`/`panic!`/`TODO`
   в библиотечной части (в тестах `unwrap` можно). Тесты `#[cfg(test)]`:
   всё перечисленное выше + `Display/Error/source`, лимиты/ошибки, большие
   карты/пути (в пределах лимитов), 100+ повторяемых прогонов детерминизма,
   round-trip grid↔world / iso, A* golden. Проверки: `cargo test --lib
   iso_world::`, `cargo test --lib` (828+), `cargo check`, `cargo clippy
   --lib --tests -- -D warnings` (0 ошибок), rustfmt `rust/src/iso_world.rs
   rust/src/lib.rs`. Полные гейты не запускай; commit не делай; отчёт по
   Agents.md с временем, API/формулами/тестами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/`#[allow]`/
  новые зависимости/правки вне `iso_world.rs`/`lib.rs`.
- Движение «по сетке» без коллизий/радиуса/скольжения; телепорт сквозь
  стены/большие dt; A* без детерминированного tie-break или без лимитов
  (зависание/память); отсутствие валидации (NaN/Inf/размеры/лимиты/индексы);
  `HashMap` в горячих путях/недетерминированный порядок; `Quaternion`/
  `Matrix4` math path; взаимодействие по перебору с нестабильным выбором
  при равенстве расстояний; тесты только на happy path/без скольжения/
  A*/дверей/ошибок.

## Не-цели
- Рендер/камера/GL/UI-диалог/портреты/звук/частицы в демо (T-066b/
  DEMO-003), интеграция с `dialogue.rs` (возвращаем id/имя, связывание —
  в DEMO-003), физика/прыжки/3D-лестницы/навигационная сетка, сохранение
  карты в JSON (при необходимости отдельно), тайлы с текстурными
  метаданными.
