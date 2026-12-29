# T-005 — Импорт Wavefront OBJ в MeshAsset

Статус: done (принято 29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: субагент, приёмка — владелец.

## Результат
- `assets.rs`: `MeshAsset::from_obj(text)` (v/vt/vn/f, 1-based и отрицательные
  индексы, формы `v`, `v/vt`, `v//vn`, `v/vt/vn`, fan-триангуляция, UV по
  умолчанию [0,0], игнор комментариев/неизвестных директив, лимиты размера и
  индексов, ошибки `InvalidMesh`/`SizeLimit`), `AssetManager::load_mesh_obj(path)`
  с кэшем и UTF-8 проверкой.
- 8+ unit-тестов в `assets.rs` (квад, пятиугольник, индексы/формы, ошибки,
  пустой OBJ, лимит, кэш/файл).
- Локальные проверки субагента: `cargo test --lib assets::` — 12 passed,
  `cargo check` — pass, `rustfmt` — ok.
- Владелец: просмотрен diff, локальные тесты `assets::` + `font::` — pass.
- Полные гейты (fmt/clippy/test/MSRV/smoke) — в конце смены ~02:40 GMT+3.
