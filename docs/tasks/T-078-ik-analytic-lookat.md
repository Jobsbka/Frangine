# T-078 — ANIM-006: two-bone analytic IK + pole + look-at/aim clamp/spring/blend (free `zai/glm-4.7-flash`)

Контекст: `ik_chain.rs` уже имеет FABRIK/CCD (`IkSolverKind::Fabrik/Ccd`),
joint limits/итерации/JSON. `ANIMATION_RESEARCH.md` §5/T-078 требует
PGA3D-путь: two-bone analytic + pole/soft IK, joint limits (swing-twist),
look-at/aim clamp, spring, override/blend с keyframe — для ног/головы
персонажа. Нужен additive прогресс поверх существующего API.

## Ограничения
- Файл (только он): `3tone/rust/src/ik_chain.rs` (и только additive к
  существующему API/JSON; существующие тесты не ломать; при изменении
  JSON-схемы — обратная совместимость). Без других rust/src/*/examples/
  docs/git (T-294c editor, T-296b skinning/shader/render, T-088
  cga_tissue активны на своих файлах).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe` (тесты — как в файле).

## Задача
1. Добавить в `ik_chain.rs` (additive, документированные контракты):
   - **`TwoBoneAnalytic`** solver (опционально новый `IkSolverKind` с
     обратной совместимостью parse/JSON; для цепочки из 3 суставов —
     аналитическое решение по теореме косинусов, pole vector / направление
     изгиба, учёт длин костей, достижимость/клампинг, детерминизм,
     вырожденные случаи target=root/zero length/коллинеарность → typed
     ошибки или устойчивый fallback, задокументировать);
   - **look-at/aim clamp**: отдельный метод/структура `aim_chain`/`look_at`
     для головы/камеры (поворот сустава к цели с ограничением угла/
     конуса, без кренов, детерминизм);
   - **spring/soft IK**: параметр мягкости/инерции (например
     `IkSolverConfig.softness`? additive поле ломает struct literals —
     лучше отдельная `IkSoftParams`/метод `solve_soft`/`IkChain::solve_with`
     или additive-конструктор; существующие поля/тесты сохранить);
   - **override/blend с keyframe**: helper для смешивания анимационного
     результата (список `Motor`/поз) с IK-решением по весу/маске
     (additive функция, не ломая `apply_to_pose`).
2. Тесты: аналитика на известных 2D/3D треугольниках (точное достижение
   target, длина костей сохранена, pole выбирает нужную сторону,
   недостижимая цель → прямая цепь, вырожденные случаи → typed/устойчиво),
   joint limits/swing-twist применяются, look-at clamp (цель вне конуса →
   клампится, внутри → точно), spring/blend веса 0/1/промежуточные,
   JSON round-trip новых параметров/видов (обратная совместимость старых
   JSON), детерминизм, benchmark-smoke без Instant; существующие тесты
   `ik_chain::` проходят.
3. Проверки: `cargo test --lib ik_chain::`, `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (0 ошибок в вашем файле; внешние
   T-294c/T-296b/T-088 игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc --no-deps`,
   rustfmt. Отчёт по Agents.md с фактическими результатами/числом
   тестов/рисками; без мусора/отчётов в repo.
