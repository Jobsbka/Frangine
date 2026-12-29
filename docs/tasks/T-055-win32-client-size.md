# T-055 — Win32: точный клиентский размер окна (`AdjustWindowRectEx`)

Статус: done (принято 30.12.2026; полные гейты — в конце смены).
Получено: 2026-12-30 01:27 GMT+3. Возвращено: 2026-12-30 01:31 GMT+3.
Длительность (факт): ~4 мин.

## Результат приёмки
- `platform_win32.rs`: FFI `AdjustWindowRectEx`/`GetClientRect` + `#[repr(C)]
  Rect`; `outer_window_size` с checked-арифметикой/`c_int`-границами и учётом
  отрицательного `top` (`right-left`, `bottom-top`, max с клиентским);
  `CreateWindowExW` получает внешний размер; после создания `GetClientRect`
  сохраняет фактический клиентский `size = [max(1,w), max(1,h)]`, при ошибке
  FFI — `DestroyWindow` + `PlatformError::Backend` (без утечки HWND);
  `Window::size()`/`WM_SIZE` контракт не изменён; DPI-оговорка (system-DPI
  aware; при per-monitor DPI — AdjustWindowRectExForDpi) задокументирована.
- 7 unit-тестов `platform_win32::` (helper'ы outer/rect/overflow/границы,
  вызов реального AdjustWindowRectEx 1100×720); `cargo test --lib` — 499
  passed (после добавления тестов), `cargo clippy --lib --tests -- -D
  warnings` — 0 ошибок; `native-smoke-no-audio 2` и `native-render-check` —
  ok; на реальном окне `arena_demo` клиент ровно 1100×720 (внешний 1116×759),
  viewport и координаты курсора теперь совпадают.
- Не проверено вживую: клик мышью по нижней кнопке QUIT (следует из
  совпадения client size); владелец может проверить при следующем запуске.
Основание: замечание из DEMO-002b (`docs/tasks/DEMO-002b-arena-example.md`):
`Win32Window::create` передаёт `CreateWindowExW` желаемый клиентский размер
как внешний (`width/height`), из-за чего фактический клиент меньше
(например 1084×681 вместо 1100×720), а `Win32Window::size()`/viewport
сообщают 1100×720. GL-картинка растягивается в клиент, а курсор приходит в
клиентских координатах → хит-тест UI и отрисовка расходятся (~5% по
вертикали), нижние кнопки/элементы кликаются со смещением. Нужно исправить
платформенный слой (Win32), не меняя контракт `Window::size()` (должен
возвращать фактический клиентский размер в пикселях).

## Объём (файл `3tone/rust/src/platform_win32.rs`; другие файлы не трогать)
1. В `Win32Window::create(title, width, height)`:
   - вычислить внешний размер окна так, чтобы **клиентская область** была
     ровно `width × height`: использовать `AdjustWindowRectEx` (добавить
     FFI-декларацию с корректной `#[link(name = "user32")]`/существующим
     блоком; структура `RECT { left, top, right, bottom: c_int }`, если её
     нет; стиль `WS_OVERLAPPEDWINDOW`, `bMenu = 0`; проверять возврат 0 →
     `PlatformError::Backend("AdjustWindowRectEx failed")`); передать
     `outer_width = (right-left).max(width)`/`outer_height = (top-bottom
     или bottom-top).max(height)` в `CreateWindowExW` (учитывать знаки
     `top/bottom` — AdjustWindowRectEx возвращает отрицательный top; outer
     height = bottom - top, outer width = right - left; checked-арифметика,
     проверить границы `c_int`/разумный лимит, иначе `InvalidConfig`/`Backend`).
   - после создания брать фактический клиентский размер через
     `GetClientRect(hwnd, &mut rect)` (FFI) и сохранять `size = [max(1,
     rect.right-rect.left), max(1, rect.bottom-rect.top)]` (или width/height
     после успешного AdjustWindowRectEx; `GetClientRect` надёжнее и
     синхронизирован с `WM_SIZE`); при ошибке `GetClientRect` вернуть
     `PlatformError::Backend`, не оставляя висящее окно (уничтожить
     `DestroyWindow`/вернуть ошибку).
   - `Window::size()` по-прежнему возвращает `self.size` (клиентский размер),
     `WM_SIZE` обновляет `self.size` клиентскими размерами (как сейчас).
   - Учесть DPI: если `AdjustWindowRectEx`/клиент в physical pixels при
     DPI-aware процессе (проверь, не сломает ли это существующие native
     smoke/render-check; при необходимости использовать
     `AdjustWindowRectExForDpi`? — по умолчанию достаточно
     `AdjustWindowRectEx`, процесс не обязательно DPI-aware; задокументируй).
2. **Проверки**:
   - `cargo check`, `cargo test --lib`, `cargo clippy --lib --tests -- -D
     warnings` — 0 ошибок; rustfmt `platform_win32.rs`;
   - локально `cargo run -- native-smoke-no-audio 2` и `cargo run --
     native-render-check` — должны остаться ok (рендер-чек проверяет
     center/corner пиксели; после фикса размеров клиент/GL/viewport совпадают);
   - если возможно — запустить `cargo run --example arena_demo` и убедиться,
     что окно 1100×720 и хит-тест кнопок (нижняя QUIT) совпадает с
     отрисовкой (можно без скриншота, главное проверить в отчёте; не
     блокируйся, если окно недоступно — владелец проверит).
   - Не трогать `platform_x11.rs`, `platform_gl.rs`, `render.rs`, docs/
     CHANGELOG/README; `unsafe` только в `platform_win32.rs` с `# Safety`;
     без `#[allow]`/зависимостей; MSRV 1.70; commit не делать.

## Признаки игрушечной реализации (не принимать)
- Простое уменьшение/подгонка `size` без AdjustWindowRectEx/GetClientRect;
  поломка `Window::size()` контракта; паника/утечка окна при ошибке FFI;
  `unsafe` без Safety-комментариев; регрессия native smoke/render-check;
  `#[allow]`/новые зависимости; изменения вне `platform_win32.rs`.
