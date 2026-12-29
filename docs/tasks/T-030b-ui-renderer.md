# T-030b — UI Renderer adapter (headless + GL)

Статус: todo (зависит от T-030). P1.

## Цель
Отрисовывать `UiDrawList` (T-030) через существующий контракт `Renderer`:
квад-меш, материалы (albedo/текстура), z-порядок, UI-проекция (top-left
координаты → clip), кэш ресурсов и корректное освобождение.

## Требования (черновик)
- Новый адаптер (например `UiRenderer`): владеет `ResourceArena<()>`-подобными
  handle'ами quad-меша, текстур (по `Arc<TextureAsset>`/ключу), материалов
  (по цвету+текстуре) и умеет загрузить их через `Renderer` (upload_*).
- `record(draw_list, viewport)` формирует `DrawCommand`:
  `SetCamera` (view identity, ортопроекция с y вниз), затем для каждого
  элемента `DrawIndexed` с model-матрицей rect/rotation и `index_count=6`;
  НЕ вызывать `Clear` (UI поверх 3D) — контракт с хостом задокументировать.
- Поддержка headless-рендерера: команды/ресурсы валидируются; тест:
  запись 2-3 элементов → ожидаемые команды/порядок z, ресурсы освобождаются
  `release_all`/drop без утечек и повторных удалений.
- Для GL-пути: проверить в полных гейтах (~02:40) на Windows/Linux, что
  UI-квад рисуется (можно отдельной CLI/проверкой или в headless достаточно
  контракта; GL — без регрессий `native-render-check`).
- Текстуры UI: upload один раз на уникальный `Arc`/asset, materials
  переиспользуются; ошибки upload/нехватки лимитов возвращаются типизированно.

## Не-цели
- Переписывать `Renderer` trait; GL-шейдер под UI (использовать существующий
  standard material shader: textured/untextured, albedo).
- Сложный clipping/scissor (можно отложить, явно отметить).
