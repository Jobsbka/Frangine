# T-000 — AudioGraph + SpatialProcessor (принято)

Статус: done, 29.12.2026.

## Цель
Портировать легаси `AudioGraph` в Rust: упорядоченная линейная цепочка
`AudioProcessor`, явный prepare/unprepared-контракт, обработка блока без
аллокаций, оффлайн-рендер в `AudioAsset`/WAV; адаптировать `Spatializer` к
`AudioProcessor` (`SpatialProcessor`) для стерео/моно.

## Результат
- `3tone/rust/src/audio_graph.rs`: `AudioGraph`, `AudioGraphError`,
  `process_block`, `reset`, `render_to_asset`, `render_to_wav`, 5 тестов.
- `3tone/rust/src/spatial.rs`: `SpatialProcessor` (downmix → spatialize →
  stereo/mono), тесты в `audio_graph.rs`.
- `lib.rs`: экспорт модуля. Документация: `CHANGELOG.md`, `README.md`,
  `RUST_MIGRATION.md` обновлены.
- При приёмке убрано неиспользуемое импортирование в тестах `spatial.rs`,
  из-за которого падал `clippy -D warnings`.

## Проверки
- `cargo fmt --check` — pass
- `cargo clippy --all-targets -- -D warnings` — pass
- `cargo test --all-targets` — 93 lib + 3 CLI passed

## Примечание
`cargo +1.70.0 check --all-targets` и нативные smoke-проверки выполнить на
следующей смене при наличии тулчейна/устройства; изменения не затрагивают
платформенные адаптеры.
