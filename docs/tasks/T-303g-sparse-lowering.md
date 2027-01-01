# T-303g — GA-BACKEND-017: разреженность/lazy lowering GA IR (следующий шаг T-303e)

Контекст: T-303e добавил const-fold/CSE/DCE; T-314 fixture (`2× Sandwich +
2× GeomMul + Store/Load`, Cl(4,1,0), 32 blade) снижен с 18 415 до 5 008
инстр. (f32-оп 15 208→5 003), parity ok. Остаток — полная генерация всех
32 blade/products до DCE, хотя нужен только blade 0 (return/store).
Цель T-303g — безопасно сократить генерацию мёртвых/нулевых компонент
**ещё на этапе lowering** (mask-aware/lazy), не меняя наблюдаемую семантику.

## Файлы (только этот)
- `3tone/rust/src/ga_backend/lower.rs`
Без правок остальных rust/src, editor, docs, git. (T-303f работает в
runtime/cpu_simd/platform_simd/registry — не пересекается.)

## Задача
1. Проанализировать текущий lowering (`lower_ga_ops_impl`/`optimize_insts`):
   какие blades/products реально нужны для ret/Store/Load/наблюдаемых
   значений; ввести mask-aware/lazy generation mult-velторов/продуктов
   (например, для `Sandwich`/`GeomMul` считать только те выходные blades,
   которые достижимы до ret/Store/Load, либо отбрасывать заведомо нулевые
   пары/компоненты на этапе построения IR), с доказанной безопасностью:
   - сохранить IEEE-семантику runtime-ошибок для **наблюдаемых** значений
     (div0/sqrt(-1)/NonFinite guards, порядок вычислений/детерминизм);
   - не менять ABI/signature функций, `Store`/`Load`/`ret` и порядок
     наблюдаемых store; неизвестные/новые ops обрабатывать консервативно;
   - не вводить алгебраические упрощения, ломающие `-0.0`/NaN/Inf;
   - без unwrap/expect/TODO/новых allow, без зависимостей, MSRV 1.70.
2. Замерить фактический before/after на T-314 fixture (и/или тестовом
   fixture) в тесте/выводе `--nocapture`: total instr, f32_ops, число
   blades/products; показать снижение (цель — существенно меньше 5 008,
   но честно: если безопасный выигрыш небольшой — зафиксировать факт и
   объяснить, что осталось).
3. Тесты в `lower.rs`:
   - существующие 18+ тестов должны проходить без ослабления;
   - новые: laziness не теряет используемые blades (sandwich/geom_mul с
     разными mask/return/Store), parity с неоптимизированным lowering на
     репрезентативных входах (включая 0/1/отрицательные/большие значения),
     ошибки div0/sqrt(-1)/overflow на наблюдаемых путях, CSE/DCE
     взаимодействие, детерминизм, лимиты/пустые/неизвестные ops;
   - T-314 fixture count/parity тест обновить с новыми честными числами.

## Проверки
- `cargo test --lib ga_backend::lower::tests:: -- --nocapture`
- `cargo test --lib ga_backend::` (все)
- `rustfmt --edition 2021 src\ga_backend\lower.rs`
- `cargo check` (ошибки только внешние — сообщить)
- полные гейты не запускать. Без коммитов/push.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
фактические before/after числа, команды/результаты, риски.
