# T-062b — FBX материалы/текстуры: `Material`/`Texture`/`Video`/`Content` → `FbxMaterial`/`FbxBlobRef`

Статус: todo (готово к передаче субагенту 30.12.2026 14:31, бесплатная модель).
P1. Основание: `docs/ANIMATION_RESEARCH.md` §7.4; обратная связь владельца
по DEMO-002 (сложная геометрия/FBX/OBJ, PBR-текстуры `cat.fbx`);
`docs/tasks/T-062a-fbx-importer.md` (принят, `fbx.rs`). Зависит от T-062a.

## Цель
Расширить `3tone/rust/src/fbx.rs` извлечением материалов, связей
Texture/Video и встроенных изображений (`Video/Content` R-блоб) для
реального `cat.fbx` **без копирования** многомегабайтных блобов: вернуть
диапазоны (`offset`/`len`) в исходном буфере + строгий helper для среза.
`parse_fbx_meshes` и существующие 29 тестов `fbx::` не ломать. Это шаг к
PBR-рендеру кота (T-058a `MaterialDesc`, T-058b GL-биндинг, DEMO-003);
JSON/материал-конвертация в `MaterialDesc`/`TextureAsset` — вне объёма
(следующая задача/интеграция).

## Факты по реальному `cat.fbx` (проверено 30.12.2026)
- `Objects`: 1 `Material` (id 237758313, `"Material\x00\x01Material"`,
  `DiffuseColor=(0.8,0.8,0.8)`), 4 `Texture` (`base_color_texture`,
  `normalmap_texture`, `roughness_texture`, `metallic_texture`),
  4 `Video` (`texture_pbr_20260108.png`, `_normal.png`, `_roughness.png`,
  `_metallic.png`, subtype `Clip`); у `Video` дочерний узел
  `Content` — `R`-блоб длиной 85 804 845 / 37 638 759 / 19 385 271 /
  16 368 221 байт (встроенные PNG 8192²).
- `Connections`:
  * `OP`: Texture → Material с property `DiffuseColor` (base_color),
    `NormalMap` (normalmap), `ShininessExponent` (roughness),
    `ReflectionFactor` (metallic);
  * `OO`: Video → Texture (4 связи; у roughness в дампе встречается дубль
    связи на тот же id — обрабатывать идемпотентно/дедуплицировать).
- У `Texture` может не быть `FileName`/`RelativeFilename` (как в cat.fbx,
  имя берётся из `Video`/`Texture`), но в других файлах они бывают в
  `Properties70` — читать при наличии.

## Объём (править ТОЛЬКО `3tone/rust/src/fbx.rs`; другие файлы/libs/docs
не трогать, новых модулей/зависимостей нет)
1. **Парсер:** расширить существующие приватные структуры так, чтобы
   `R`-свойства (и, при необходимости, `Content`-узел) сохраняли
   `offset`/`len` в исходном `data` без копирования (сейчас `Raw`
   пропускается/не хранит диапазон; проверь фактическую реализацию
   `parse_fbx_meshes` и не сломай strict-проверки/лимиты; для
   `parse_fbx_meshes` можно не собирать материалы/блобы, но парсер не
   должен копировать R-блобы). Учти: `Video/Content` в cat.fbx — дочерний
   узел `Content` со свойством `R`; поддержать также `Properties70`
   `FileName`/`RelativeFilename` у `Texture`/`Video` (S-строки) при наличии.
2. **Публичное API (имена можно уточнить, но задокументировать в doc):**
   - `pub struct FbxBlobRef { pub offset: usize, pub length: usize }`
     (Clone/Copy/Debug/PartialEq/Eq) + метод/функция
     `pub fn blob_bytes<'a>(data: &'a [u8], blob: FbxBlobRef) -> Result<&'a [u8], FbxError>`
     (проверка границ/overflow, без копирования; ошибка `Truncated`/
     `InvalidFormat`) или `FbxBlobRef::slice(data)`.
   - `pub struct FbxMaterialTexture { pub texture_name: String,
     pub connection_property: Option<String>, pub file_name: Option<String>,
     pub video_name: Option<String>, pub blob: Option<FbxBlobRef> }`
     (Clone/Debug/PartialEq; `connection_property` — имя property в
     `OP`-связи Texture→Material, напр. `"DiffuseColor"`; `texture_name`
     — имя Texture-объекта; `video_name` — имя Video-объекта/файла;
     `file_name` — `FileName`/`RelativeFilename` Texture, если есть;
     `blob` — первый/основной `Content` R-блоб Video).
   - `pub struct FbxMaterial { pub name: String, pub diffuse_color:
     Option<[f32; 3]>, pub textures: Vec<FbxMaterialTexture> }`
     (Clone/Debug/PartialEq; `name` — очищенное имя Material до
     `\x00`/класса; `diffuse_color` — `Properties70` `DiffuseColor`
     (3 double/float) если задан, иначе None; textures — связи
     Texture→Material, стабильно отсортированные/в порядке связей —
     задокументировать детерминизм).
   - `pub fn parse_fbx_materials(data: &[u8], options: MeshImportOptions?)
     -> ...` — сигнатура на усмотрение: материалы не зависят от
     MeshImportOptions, поэтому `pub fn parse_fbx_materials(data: &[u8])
     -> Result<Vec<FbxMaterial>, FbxError>` (предпочтительно; если нужен
     доступ к `data` для blob — он уже есть у вызывающего).
     Лимиты: материалы/текстуры/видео ограничены (например ≤256/1024,
     иначе `TooManyMaterials`/`LimitExceeded`); имена санитизировать
     (NUL-обрезка, control-символы, ≤128, fallback `"material_<i>"`/
     `"texture_<i>"`), не паниковать на битых строках/ссылках; связи на
     несуществующие id — пропускать/ошибка? — выбрать и документировать
     (рекомендуется: не ронять весь файл, если нет связи; битые
     длины/границы — FbxError).
   - `FbxError`: можно добавить `TooManyMaterials` или использовать
     `LimitExceeded` (документировать); существующие варианты/Display/
     Error/source не ломать; `blob_bytes` ошибки типизированы.
3. **Тесты (`#[cfg(test)]` в `fbx.rs`; использовать существующий
   синтетический бинарный FBX builder — добавить helper-узлы/свойства при
   необходимости, без внешних файлов):**
   - синтетический FBX 7400/7500: Material (DiffuseColor), Texture с/без
     FileName, Video с Content R (небольшие bytes, напр. PNG-сигнатура +
     данные), Connections OP Texture→Material (`DiffuseColor`/`NormalMap`),
     OO Video→Texture; проверить `parse_fbx_materials`: имя/цвет/текстуры/
     связь property/имена/blob offset+len; `blob_bytes` возвращает точный
     срез исходных байт (сравнить байты), offset указывает внутрь `data`;
     повторный вызов/несколько материалов; дубль OO-связи не дублирует
     текстуру (или документированное поведение); Texture без Video/без
     Content -> blob=None; Video без Texture — не терять/не паниковать;
   - ошибки: битый magic/version/усечения, R-заявленная длина больше
     файла, blob_bytes вне границ/overflow, слишком много материалов/
     текстур -> типизированная ошибка; битые/отсутствующие связи;
     control-символы/NUL в именах; `parse_fbx_meshes` на том же
     синтетическом файле продолжает работать (если есть Geometry) и не
     копирует большие R; `parse_fbx_materials` на файле без материалов
     возвращает пустой Vec; существующие 29 тестов `fbx::` зелёные;
   - **реальный `cat.fbx`** (untracked, 202 МБ; тест должен gracefully
     пропускаться, если файл отсутствует по пути
     `examples/3d/cat.fbx`/`../../examples/3d/cat.fbx`, НЕ быть
     обязательным для CI): при наличии — `parse_fbx_materials` возвращает
     1 материал (`Material`/diffuse ≈0.8), 4 текстуры с property
     DiffuseColor/NormalMap/ShininessExponent/ReflectionFactor и blob
     length 85 804 845/37 638 759/19 385 271/16 368 221; срезы
     `blob_bytes` начинаются с PNG-сигнатуры (`\x89PNG\r\n\x1a\n`);
     время/память разумны (без копирования блобов). В отчёте указать
     фактический вывод (кол-во материалов/текстур/длины/время). Можно
     проверить также временным примером/проектом в `%TEMP%\opencode`
     (не оставлять файлы в репозитории).
   - `cargo test --lib fbx::`, `cargo test --lib` (733+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0 ошибок), rustfmt
     `rust/src/fbx.rs`. Полные гейты не запускай; commit не делай; отчёт
     по Agents.md.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/`#[allow]`/
  новые зависимости/правки вне `fbx.rs`.
- Копирование `Content` R-блобов в `Vec<u8>` (85 МБ+) в `parse_fbx_materials`
  или `blob_bytes`; отсутствие проверки границ/overflow/лимитов; парсинг
  только по именам без `Connections` (`OO`/`OP`); игнорирование blob/связей
  без тестов; падение на `cat.fbx`/отсутствии материалов/битых связях;
  поломка `parse_fbx_meshes`/существующих тестов; тесты только на happy
  path/без реального `cat.fbx` (если файл доступен).

## Не-цели
- Декодирование PNG в `TextureAsset`/`MaterialDesc`/PBR-маппинг в
  `MaterialDesc`, GL-биндинг (`T-058b`), FBX-скелет/анимации (`T-062c..e`),
  ASCII FBX, embedded media кроме `Video/Content`, JSON-сериализация.
