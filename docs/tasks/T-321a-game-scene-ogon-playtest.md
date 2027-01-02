# T-321a — PLAY-001: Game Scene OGON save/load + deterministic playtest state

Контекст: CJM-скоркарта: пробел Play/Test и сохранений игры. `game.rs`
содержит 2D `Scene`/`GameObject`/`Transform2D`/`GameLoop` (JSON-only
сериализация — нарушение OGON-first), `scenario_runtime.rs` — StoryRuntime.
Нужно OGON-first сохранение игровой сцены/состояния и детерминированный
playtest-шаг/снимок в `game.rs` (zero-deps, лимиты, typed-ошибки, тесты).

## Файлы (только этот)
- `3tone/rust/src/game.rs`
Без правок lib.rs/других rust/src (editor — T-327b; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; navgrid.rs готов;
material.rs — T-318d; gltf.rs — T-326h; image.rs — T-326i; audio_graph.rs
— T-320g), docs, git.

## Задача
1. Изучить `game.rs` (`Scene`, `GameObject`, `EntityId`, `Transform2D`,
   `integrate_positions`, `SceneError`, JSON codec).
2. OGON-кодек `Scene`:
   - `Scene::to_ogon_string/from_ogon_string` (строгий `OgonDocument`,
     format `"3tone.game.scene"`, schema 1, canonical/детерминизм, JSON
     reject, round-trip всех объектов: id/name/transform (position/rotation/
     scale?)/active, порядок/id-стабильность; лимиты/ошибки: unknown/
     missing/дубликаты id/NaN/Inf/битые типы/невалидные имена/лимиты
     объектов; from_ogon не оставляет частичных мутантов — новый Scene);
     JSON API оставить для legacy/внешних конвертеров, но внутренний
     save/load — OGON. `to_ogon_string`/`from_ogon_string` + helper
     `save_to_file/load_from_file` (атомарная запись temp+rename, лимит
     размера; ошибки typed SceneError/GameSaveError).
3. Deterministic playtest state:
   - `PlaytestState`/`GameSave`: версия, `Scene` (OGON), `elapsed_seconds`
     (finite>=0), `step_count` (u64), опционально seed/rng state (u64),
     bounded history?; `Scene::snapshot_playtest(elapsed, steps, seed?) ->
     PlaytestState` и `Scene::restore_playtest(&PlaytestState) ->
     Result<Scene,...>` (транзакционно); `PlaytestState::to_ogon_string/
     from_ogon_string` (формат `"3tone.game.save"`, schema 1, canonical,
     round-trip, лимиты/отказ битого/JSON/NaN/неизвестной версии).
   - `PlaytestRunner`/`PlaytestSession` (или методы Scene):
     `new(scene, seed?)`, `step_fixed(dt_seconds)` (проверка dt finite,
     fixed limits: шаг интегрирует активные объекты/elapsed/step_count
     детерминированно; можно использовать `Scene::integrate_positions` или
     простую детерминированную интеграцию position += velocity*dt? если
     у GameObject нет velocity — добавьте additive поле? не ломать
     JSON/OGON существующих сцен: additive `velocity: [f32;2]` default 0
     в GameObject/Transform? Проверить структуру; если GameObject хранит
     Transform2D — добавить velocity опционально в PlaytestState/Scene
     аддитивно и сериализовать, существующие сцены default 0; либо
     PlaytestRunner просто двигает активные объекты по сохранённой
     velocity map; выбери минимальный чистый контракт и задокументируй).
     `snapshot() -> PlaytestState`, `restore(state)`; детерминизм:
     одинаковый старт+seed+dt-последовательность → одинаковые состояния/
     OGON байты; лимиты max steps/elapsed/objects.
4. Тесты: Scene OGON round-trip (объекты/ids/transform/active/кириллица
   имён?), canonical/детерминизм, JSON reject/ошибки/лимиты; save/load
   file atomic (temp cleanup); PlaytestRunner step_fixed (движение/elapsed/
   steps/детерминизм/лимиты/NaN dt), snapshot→OGON→load→restore продолжает
   симуляцию идентично контрольному прогону; restore ошибки не мутируют;
   существующие тесты game зелёные. Без unwrap/expect/panic/TODO/новых
   allow; zero-deps; MSRV 1.70; safe Rust.
5. Проверки: `cargo test --lib game::`, `cargo check`, `rustfmt --edition
   2021 src\game.rs`, clippy по game.rs; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (полный Play-режим редактора/3D —
следующая задача). Без коммитов/push.
