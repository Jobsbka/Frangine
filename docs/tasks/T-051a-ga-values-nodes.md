# T-051a — GA-значения/поля в Value и узлах графа (GaValue/GaField, JSON, kernels)

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 00:49 GMT+3. Возвращено: 2026-12-30 00:51
GMT+3. Длительность (факт): 2 мин.

## Результат приёмки
- `runtime.rs`: `Value::GaValue(GaValue)` (`type_name = "ga_value"`, JSON
  `{"type":"ga_value","value":{schema:1,role,coeffs[16]}}` со строгим
  round-trip/отказами через `GaValue::to_json_value/from_json_value`,
  маппинг ошибок в `JsonError::NonFinite/Type`) и
  `Value::GaField(Arc<GaField>)` (`type_name = "ga_field"`, inline JSON
  запрещён в обе стороны как Texture/Mesh). Clone/Debug/PartialEq сохранены;
  исчерпывающие match вне runtime.rs не потребовались.
- `nodes.rs`: kernels `GaFieldSample` (канонические порты field+position ->
  pga3d через `sample_trilinear`, плюс режим с параметром узла `field` и
  одним входом position), `GaValueFromPga3d` (pga3d + обязательный параметр
  role -> ga_value, строгий `DomainRole::parse`), `GaValueToPga3d`
  (ga_value -> pga3d), `GaFieldRole` (ga_field -> text); все
  зарегистрированы в `register_core_kernels_with_types`; проверяют типы/
  роли/NaN/overflow без паник.
- Тесты: JSON round-trip/точная форма/отказы (schema/role/coeffs/NaN/типы/
  лишний ключ/отсутствие value), type_name/PartialEq/Clone, запрет inline
  ga_field; граф+Executor: ConstantMultivectorPGA -> GaValueFromPga3d ->
  GaValueToPga3d (роль/значение), неверные роли/типы/mismatch портов;
  GaFieldSample (узлы/середина/четверть/clamp, оба режима, NaN/типы);
  GaFieldRole; детерминизм run/run_parallel; `cargo test --lib` — 363
  passed; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
- Замечание ревью: двойной контракт `GaFieldSample` (порт+параметр)
  задокументирован в kernel doc; приемлемо для графов без source-узла поля.
Основание: ADR-013/`docs/GA_OBJECT_ALGEBRA.md`, T-047a (`ga_field.rs` готов),
T-041 (GA-узлы/`Value::Pga3d`/`Motor`). Зависит от T-040/T-041/T-047a (done).

## Цель
Протянуть типы GA-объектной алгебры в граф значений и узлы: `Value::GaValue`
(роль + мультивектор, со строгим JSON schema 1 через `GaValue::to_json_value`)
и `Value::GaField` (разделяемая `Arc<GaField>`, inline-JSON запрещён как для
Texture/Mesh), плюс базовые kernels для полей/ролей. Это делает GA-поля и
ролевые значения доступными узлам/будущему редактору (T-046/T-051b), не
добавляя доменной физики.

## Объём (файлы: `3tone/rust/src/runtime.rs`, `3tone/rust/src/nodes.rs`;
другие файлы не трогать)
1. **`runtime.rs`**:
   - `Value::GaValue(GaValue)` (Copy-тип из `ga_field`), `Value::GaField(Arc<GaField>)`;
     `type_name`: `"ga_value"`, `"ga_field"`.
   - `to_json_value`: `GaValue` — использовать `GaValue::to_json_value()`
     (объект `{schema:1,role,coeffs}` вложенным? Реши и задокументируй:
     предпочтительно как есть — `Value::to_json_value` для GaValue возвращает
     объект `{"type":"ga_value", ...}`? Проверь, как устроены Pga3d/Motor:
     они возвращают `{"type":"pga3d","value":[...]}`; для GaValue добавь
     `{"type":"ga_value","value":{schema,role,coeffs}}` — строго и
     round-trip; `from_json_value` должен принимать ровно эту форму и
     отклонять битую/чужую схему/роль/длину через `JsonError`/ошибку
     `runtime.rs`, без паник. Можно переиспользовать
     `GaValue::to_json_value`/`from_json_value` и оборачивать в поле `value`.
     `GaField` — inline-сериализация запрещена (как Texture/Mesh: вернуть
     ошибку `to_json_value`; проверь существующий вариант ошибки и
     задокументируй). `from_json_value` не должен принимать `ga_field`.
   - Обновить все исчерпывающие `match`/`type_name`/тесты в `runtime.rs` и
     других местах, где компилятор потребует (если `Value` матчится вне
     runtime.rs — минимально поправить; основные места: nodes.rs, audio_bridge.rs,
     game? — компилятор покажет; не ломать поведение существующих типов).
   - `Value::GaValue` должен быть `PartialEq` (GaValue: PartialEq) и
     `Value::GaField` — `PartialEq` (GaField: PartialEq), Clone/Debug —
     как у остальных `Arc`-вариантов.
2. **`nodes.rs`** — новые kernels (зарегистрировать в `register_core_kernels`
   рядом с GA-kernels; имена kind и портов явно задокументировать в коде):
   - `GaFieldSample`: входы `field` (`ga_field`), `position` (`vec3`);
     выход `pga3d`; вызывает `field.sample_trilinear(position)`; ошибки
     (неверный тип входа/роли/overflow) -> строковая ошибка kernel'а;
     проверять объявленные типы портов как соседние kernels.
   - `GaValueFromPga3d`: вход `value` (`pga3d`), параметр `role` (строка,
     `DomainRole::parse`; отсутствие/неизвестная роль -> ошибка); выход
     `ga_value` (`Value::GaValue(GaValue::new(value, role))`).
   - `GaValueToPga3d`: вход `value` (`ga_value`); выход `pga3d`.
   - `GaFieldRole`: вход `field` (`ga_field`); выход `text` (`role.as_str()`).
   - Опционально `GaFieldSampleNearest`? — не обязательно; только если
     просто и с тестами. Не менять существующие kernels/порядок регистрации
     так, чтобы ломать тесты.
3. **Тесты** (`runtime.rs`, `nodes.rs`):
   - `Value::GaValue` JSON round-trip (to_json_value -> json::to_string ->
     json::parse_json -> from_json_value), проверка точного представления
     `{"type":"ga_value","value":{"schema":1,...}}`; отказы: неверная
     schema/роль/длина coeffs/NaN/не-объект -> ошибка, не паника;
   - `Value::GaValue` type_name/PartialEq/Clone; `Value::GaField` type_name,
     PartialEq/Clone, `to_json_value` -> ошибка (inline запрещён),
     `from_json_value` с `"type":"ga_field"` -> ошибка;
   - Graph/Executor: граф с `ConstantMultivectorPGA` -> `GaValueFromPga3d`
     (role `"sound"`) -> `GaValueToPga3d` -> результат совпадает с исходным
     Pga3d; неверная роль -> ошибка выполнения; неверный тип входа -> ошибка;
     `GaFieldSample`: граф с узлом, у которого параметр `field` =
     `Value::GaField(Arc::new(field))` (создать поле 2x1x1 или 2x2x1 с
     известными значениями), `position` = vec3 константа/узел; проверить
     трилинейную выборку (середина/узел/вне поля clamp) через Executor;
     `GaFieldRole` возвращает `"generic"`/`"space"` и т.п.; детерминизм;
   - существующие тесты `runtime::`, `nodes::`, `cargo test --lib` зелёные;
     `cargo clippy --lib --tests -- -D warnings` — 0 ошибок; без `unwrap()`/
     `panic!`/`unsafe`/`#[allow]` в библиотечном коде (тесты — можно).
4. **Оформление**: doc-комментарии на английском; контракт JSON/ошибок/
   портов — в doc-комментариях; MSRV 1.70, zero-deps. Локально: rustfmt
   изменённых файлов, `cargo test --lib runtime::`, `cargo test --lib nodes::`,
   `cargo test --lib`, `cargo check`, `cargo clippy --lib --tests -- -D
   warnings`. Полные гейты не запускай. Отчёт по Agents.md с временем,
   форматом JSON/портами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне разрешённого
  объёма.
- GaValue JSON без строгой проверки/round-trip; GaField, сериализуемый inline
  вопреки контракту; kernels без проверки типов входов/ролей/ошибок;
  паника/молчаливый дефолт на неверных типах.
- Тесты только на happy path; нет проверок отказов/ролей/выборки/границ.

## Не-цели
- Доменная физика/операторы (T-048/T-049 уже есть); редактор/инспектор GA
  (T-046); JSON-сериализация самого `GaField` (позже); изменение
  `ga_field.rs` без необходимости (если нужен маленький pub-геттер — только
  по явной причине и с тестом).
