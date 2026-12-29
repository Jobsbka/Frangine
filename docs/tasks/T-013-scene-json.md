# T-013 — Сериализация сцены (Scene JSON)

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:27 GMT+3. Возвращено: 2026-12-29 23:29 GMT+3.
Длительность (факт): ~2 мин.

## Результат
- `game.rs`: `Scene::to_json` / `Scene::from_json` через собственный строгий
  `json.rs`, схема `schema_version: 1` (`next_id`, `objects`: id/name/transform/
  active), транзакционная загрузка, проверка уникальности ненулевых ID,
  `next_id > max(id)`, конечности и диапазона компонентов transform, отклонение
  неизвестных/недостающих полей, `SceneError::UnsupportedSchema/Serialization`.
- Тесты: round-trip с сохранением ID/transform/active/next_id; отказ битых
  документов (версия, next_id, дубли ID, отсутствующие/лишние поля).
- Локально: `cargo test --lib game::` — 6 passed.
