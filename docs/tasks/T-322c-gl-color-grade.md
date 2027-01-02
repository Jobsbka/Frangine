# T-322c — LIGHT-001c: Tone mapping/color grading в реальных GL-шейдерах PBR (GL 120/330, non-skinned + LBS/DQ)

Контекст: T-322a добавил CPU-ядро `ColorGradeSettings` (`render.rs`), но
требование владельца — production-путь на реальном железе (OpenGL/GPU), а не
CPU-игрушка. Нужно встроить тонмаппинг/цветокоррекцию в **реальные
фрагментные шейдеры PBR** (GLSL 120 и 330, textured/untextured, non-skinned и
skinned LBS/DQ), прогнать на реальном GL-контексте и сохранить эталон
`pbr-render-check` по умолчанию (grade выключен → пиксели байт-в-байт как
раньше). Zero-deps, safe Rust (GL-вызовы только в platform_gl.rs), typed
ошибки, без новых allow/unwrap/expect/TODO.

## Файлы (только эти)
- `3tone/rust/src/render.rs`
- `3tone/rust/src/shader.rs`
- `3tone/rust/src/platform_gl.rs`
- `3tone/rust/src/headless.rs`
**НЕ трогать `main.rs`** (там сейчас работает T-330e над replay-diff CLI).
Если нужна постоянная CLI-проверка — опиши в отчёте, владелец добавит после
T-330e; для реального GL-smoke используй временный бинарник/копию вне
репозитория (или существующий `pbr-render-check`, если он уже умеет
принимать настройку через API без правки main.rs — не правя main.rs).
Без правок других rust/src, docs, git.

## Задача
1. Изучить:
   - `render.rs`: `ColorGradeSettings`/`ToneMapOperator`/`apply_linear_rgb`
     (T-322a) — точная математика (exposure 2^EV, temperature/tint gains,
     contrast вокруг 0.18, saturation Rec.709 luma, vignette, tonemap
     None/Reinhard/AcesFitted/Neutral/Filmic, gamma encode), `RenderLighting`/
     `GlRenderer` сцену/ошибки;
   - `shader.rs`: PBR fragment shaders GLSL 120/330 textured/untextured,
     skinned LBS/DQ (переиспользуют PBR) — uniforms/reflection/тесты;
   - `platform_gl.rs`: загрузка/линковка/reflection/upload uniforms
     (в т.ч. T-323e PBR texture slots), draw non-skinned/skinned, `GlRenderer`
     state, тесты; `pbr-render-check` путь в `main.rs` (только чтение!);
   - `headless.rs`: upload_material/draw/валидация, если нужно прокинуть
     настройки цвета.
2. Реализация на реальном GL:
   - Добавить в PBR fragment-шейдеры (все варианты, включая skinned LBS/DQ,
     и 120, и 330) uniform-управляемый блок color grade:
     `u_grade_enabled` (0/1; при 0 шейдер возвращает **точно прежний**
     результат, без изменений яркости/гаммы), `u_exposure_ev`, оператор
     tone map (int), `u_gamma`, `u_contrast`, `u_saturation`,
     `u_temperature`, `u_tint`, `u_vignette`, `u_viewport` (для
     screen-uv виньетки по `gl_FragCoord` или эквивалент) — имена/упаковку
     выбери, но обеспечь reflection-проверку в platform_gl (все новые
     uniforms обязаны иметь валидную location, иначе ошибка, как для
     существующих PBR uniforms).
   - GLSL-математика должна соответствовать CPU `ColorGradeSettings::
     apply_linear_rgb` (документируй допуск: например, ≤1–2 LSB на 8-битном
     readback из-за float/rounding; одинаковые операторы tonemap, тот же
     порядок: exposure/white balance/contrast/saturation/vignette→tonemap→
     gamma→clamp). Alpha/`gl_FragColor.a` сохранять как раньше (1.0).
   - `GlRenderer` API: методы установки/сброса `ColorGradeSettings`
     (например `set_color_grade(&mut self, &ColorGradeSettings) ->
     Result<(), String>` / `clear_color_grade`, с валидацией через
     `validate()`), хранение настроек, установка uniforms при draw для
     non-skinned и skinned PBR путей (и не ломать обычные non-PBR/skinned
     шейдеры: grade применяется к PBR путям, которые рендерит
     pbr-render-check; если просто — поддержать все lit шейдеры, но
     задокументируй). `u_viewport` брать из viewport draw (width/height).
   - `headless.rs`: если HeadlessRenderer валидирует/эмулирует PBR uniform
     или draw-команды — прокинуть настройки цвета/валидацию так, чтобы
     тесты headless отражали контракт (без поломки существующих тестов);
     либо задокументируй, что настройки хранятся в GlRenderer.
   - `render.rs`: при необходимости additive поле/настройки в `RenderLighting`
     (например `color_grade: Option<ColorGradeSettings>` c default None) —
     не ломая существующие литералы/API; если проще — только методы
     GlRenderer, тогда render.rs не трогай.
3. Проверки на реальном GL (обязательно, это суть задачи):
   - Изолированная/временная реальная GL-проверка (существующий подход
     `pbr-render-check` из main.rs — прочитай его код и повтори сцену в
     временном бинарнике/копии вне репозитория с реальным контекстом):
     a) default (grade disabled): эталонные пиксели **точно**
        `rgba(38,229,89,255)` (non-skinned PBR) и `rgba(213,73,38,255)`
        (skinned PBR) — как в `pbr-render-check`;
     b) grade enabled: например exposure +1.0 → яркость пикселя выросла;
        saturation=0 → R≈G≈B; ACES vs None дают разные пиксели; vignette
        на краю темнее центра (если проверяешь); все варианты шейдеров
        компилируются/линкуются без ошибок; пиксели конечны/не чёрные;
        результат стабилен между запусками.
     Приведи в отчёте фактические значения пикселей и exit code, команды.
   - Если реальный GL-контекст в среде недоступен/падает — честно сообщи
     (не выдумывай), но попробуй как минимум `cargo run -- pbr-render-check`
     и/или прямой GL-smoke по образцу существующих тестов.
4. Тесты (cargo):
   - обновить/добавить контрактные тесты `shader::` (наличие новых uniforms
     во всех PBR вариантах, сырые строки GLSL, reflection), `platform_gl::`
     (pure helpers упаковки uniforms/флагов, reflection validation, ошибки
     отсутствующих uniforms на тестовом макете, выставление/сброс настроек,
     невалидные настройки → typed ошибка без мутации), `render::`/
     `headless::` при изменении;
   - существующие тесты `render::`, `shader::`, `platform_gl::`,
     `headless::` зелёные (в изолированном крейте, если общий lib ещё
     ломается чужими WIP — честно укажи фактические команды/вывод).
   - rustfmt по своим файлам, clippy по своим файлам (изолированно при
     необходимости), MSRV 1.70 check. Полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (включая реальный GL smoke/пиксели), риски/что не покрыто
(например отдельный FBO HDR-пайплайн/ленты тонмаппинга/UI слайдеры — позже).
Без коммитов/push.
