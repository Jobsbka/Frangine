# T-338b4 — GA-DCC-002d: процедурный материал-граф (core + bake + OGON)

Контекст: T-338b3 — DCC UV/bake UI (`dcc_bake.rs`), T-318a — MaterialDesc
OGON, T-323a — PbrMaterialParams/BRDF. Нет своего материал-графа (nodes →
PBR-параметры/текстура) для GA-DCC. Нужен production-модуль `material_graph.rs`
(zero-deps, детерминизм, лимиты, typed-ошибки, OGON) + `pub mod` в lib.rs.

## Файлы (только эти)
- `3tone/rust/src/material_graph.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod material_graph;`)
Без правок других rust/src (editor — T-338c4; gltf.rs — T-326g; ai.rs —
T-324e; physics.rs — T-325f; main/plugin/script_runtime — T-331b; PBR —
T-323e), docs, git.

## Задача
1. `material_graph.rs`:
   - Типы графа материала: `MaterialGraph` (name/id, nodes: Vec<GraphNode>
     или BTreeMap, output node index/role), `GraphNode { op: MaterialOp,
     inputs: Vec<usize> }`; `MaterialOp` (минимум): `ConstantColor([f32;4])`,
     `ConstantScalar(f32)`, `Checker { cell_scale: f32, color_a, color_b }`
     (вход UV), `GradientU/GradientV`, `Noise { scale, seed? }`
     (детерминированный value/gradient noise без rand, finite),
     `Mix { factor }` (2 входа), `Multiply`, `Add`, `Clamp01`,
     `ScalarToColor` (для металлик/шероховатость/emissive),
     `TextureSample { name?/source: MaterialTexture? }` (опционально:
     встроенная процедурная текстура/данные? если просто — только
     процедурные op), `PbrOutput { base_color, metallic, roughness,
     emissive }` (4 входа; scalar inputs для metallic/roughness/emissive
     через ScalarTo... или PbrOutput принимает color/scalar соответственно).
   - Валидация графа: лимиты узлов/входов/глубины, индексы входов в
     диапазоне и < node index (DAG/без циклов), ровно один PbrOutput,
     типы входов (color/scalar), finite/диапазоны (цвета 0..1 или HDR
     clamp; metallic 0..1, roughness 0.04..1), typed `MaterialGraphError`
     (`Display`/`Error`: InvalidGraph/Cycle/UnknownInput/TypeMismatch/
     NonFinite/OutOfRange/LimitExceeded/...); без unwrap/expect/panic/TODO/
     новых allow; zero-deps; MSRV 1.70; safe Rust.
   - Вычисление: `evaluate_color(&self, uv:[f32;2]) -> Result<[f32;4],...>`
     и/или `evaluate_pbr(&self, uv:[f32;2]) -> Result<PbrMaterialParams,
     MaterialGraphError>` (PbrMaterialParams из material.rs: base_color/
     metallic/roughness/emissive/normal_scale None/occlusion None) с
     проверкой finite/clamp/лимитов; `evaluate_uniform(&self) -> ...` для
     константных графов; детерминизм; `to_material_desc(&self, name)` →
     `MaterialDesc` через PbrMaterialParams::apply_to (OGON-совместимый,
     ошибки typed).
   - Запекание: `bake_material_preview(&self, size: u32) -> Result<
     TextureAsset/Preview, ...>` — квадратный preview (64/128/256) по UV
     (0..1) через evaluate_pbr → цвет (например простая PBR-подобная
     заливка/base_color+emissive, либо evaluate_color для color; можно
     без света или с фиксированным светом); лимиты size (<=1024),
     pixels; PNG helper опционально через image::encode_png.
   - OGON: `to_ogon_string`/`from_ogon_string` (format
     `"3tone.material.graph"`, schema 1, canonical/детерминизм, JSON
     reject, round-trip узлов/связей/output; strict ошибки/лимиты/дубликаты/
     битые ссылки/NaN); кэш/детерминизм.
   - Тесты: каждый op/комбинации (checker/gradient/noise/mix/clamp/PBR
     output), evaluate_color/evaluate_pbr/численные значения, to_material_desc
     валиден/OGON round-trip, bake preview размеры/детерминизм/PNG, ошибки
     графа (цикл/неверный вход/тип/NaN/лимиты/2 output), OGON round-trip/
     reject/limits, существующие material::/dcc_bake:: тесты зелёные.
2. Проверки: `cargo test --lib material_graph::`, `cargo test --lib
   material::`, `cargo test --lib dcc_bake::`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам, clippy по своим файлам; полные гейты
   не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (UI — следующая задача). Без
коммитов/push.
