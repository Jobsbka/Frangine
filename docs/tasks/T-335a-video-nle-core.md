# T-335a — MM-001a: Video/NLE core (`video.rs`): таймлайн, композитинг кадров, цвет, OGON, PNG-экспорт

Контекст: CJM-скоркарта (`docs/ROLES_CJM_GAPS.md`): стадия Multimedia/NLE/
Show Control — прореха; zero-soft-vendor — только собственная встроенная
система (никаких внешних ffmpeg/NLE/композиторов). Есть `image.rs`
(TextureAsset, PNG/BMP/TGA/HDR, encode_png/save_png), `render.rs`
(`ColorGradeSettings`/`apply_to_rgba8`, T-322a), но нет видеоредактора/
композитора: таймлайн клипов, слои, переходы, экспорт кадров. Нужно
production-ядро нового модуля `video.rs` (zero-deps, лимиты, typed-ошибки,
OGON-first, тесты).

## Файлы (только эти)
- `3tone/rust/src/video.rs` (новый)
- `3tone/rust/src/lib.rs` (только добавить `pub mod video;` в алфавитном
  месте; не трогать чужие строки; там уже есть `pub mod material_graph;`)
Без правок других rust/src (particles.rs — T-333a; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs — T-338b4; midi.rs готов T-320h;
navgrid.rs готов T-324g; main.rs — T-330e; examples/editor/* — T-321b),
docs, git.

## Задача
1. Изучить `image.rs` (`TextureAsset`: поля/width/height/pixels/формат;
   `encode_png`/`save_png`), `render.rs` (`ColorGradeSettings::
   apply_to_rgba8`/`apply_to_image_asset`, `ColorGradeError`), `ogon.rs`,
   `lib.rs` (module docs/lints).
2. В `video.rs` реализовать (typed `VideoError` с `Display`/`Error` +
   `source`, без unwrap/expect/panic/TODO/новых allow; zero-deps; safe):
   - Модель NLE-проекта:
     - `VideoProject { name, fps (напр. 1..=240), width/height (лимиты,
       напр. 1..=4096, пиксели <= лимита), duration_frames (>0, лимит),
       background: [u8;4], grade: Option<ColorGradeSettings> (или
       default), tracks: Vec<VideoTrack> }`; лимиты треков/клипов/строк/
       размера OGON.
     - `VideoTrack { name, muted: bool, opacity? (0..=1, общий множитель),
       clips: Vec<VideoClip> }`.
     - `VideoClip { name?, media: String (относительный ключ/путь без
       traversal/абсолютных/`..`, валидация/лимит длины), start_frame,
       duration_frames (>0), source_start_frame (>=0), opacity (0..=1),
       fade_in_frames/fade_out_frames (0..=duration_frames, плавный alpha
       fade), transform: VideoTransform { offset_x/offset_y: i32? или
       center offset, scale? } (минимум offset_x/offset_y в пикселях и
       scale (0.05..=8.0? finite); задокументируй семантику nearest/центр
       или top-left — выбери детерминированную), transition_in:
       `VideoTransition` (минимум Cut и CrossFade { frames } —
       кроссфейд с предыдущим клипом той же дорожки/фоном; если сложно,
       чётко задокументируй: CrossFade смешивает с предыдущим клипом
       дорожки, если он перекрывает/примыкает, иначе с прозрачностью/фоном;
       либо поддержка только fade_in/out — но ТЗ хочет переход).
     - Валидация проекта: имена/ключи, диапазоны/NaN/Inf, переполнения
       (checked start+duration, source+duration, duration*dim), лимиты,
       пересечения/наложение клипов на дорожке (разрешить или запретить?
       задокументируй: разрешить наложение с приоритетом/порядком, либо
       запретить пересечение — выбери и валидируй), `validate()`.
   - Медиа и рендер кадра:
     - `VideoMedia { frames: Vec<TextureAsset> }` или `VideoMediaStore`
       (`BTreeMap<String, VideoMedia>`/кадр-последовательность или
       одиночное изображение: клип берёт `source_start_frame + local`
       с clamp/loop? задокументируй; ошибка если медиа нет/кадр вне
       диапазона).
     - `render_frame(&self, frame_index, media: &VideoMediaStore) ->
       Result<TextureAsset, VideoError>`: canvas width×height RGBA;
       порядок: фон → дорожки снизу вверх (пропуск muted) → клипы в
       порядке/слое с учётом opacity/fade/transition/transform → общий
       track opacity → `ColorGradeSettings::apply_to_image_asset` если
       grade задан; alpha-blending (source-over, целочисленно/детерминированно),
       ошибки несовпадения размеров/отсутствующего медиа/кадра/лимитов,
       без паник/overflow.
     - `render_to_media`/`render_sequence`? минимум `render_frame` +
       `export_frame_png(project, frame, media, path)` (атомарная/через
       `save_png`? лучше temp+rename с cleanup и лимитами, либо
       задокументировать `image::save_png`; ошибки typed) и
       `encode_frame_png` (через `image::encode_png`).
   - OGON-кодек `VideoProject`: `to_ogon_string/from_ogon_string` (+
     document версии), формат `"3tone.video.project"`, schema 1,
     canonical/детерминизм, round-trip всех полей/треков/клипов/переходов/
     transform/fade/grade (grade — вложенный узел или поля, строго),
     JSON reject, строгий разбор (один узел, обязательные/неизвестные/
     дубликаты/битые типы/NaN/Inf/переполнения/лимиты размера/чисел),
     валидация после импорта; лимит размера OGON (напр. 1 MiB).
   - Тесты: валидация модели (границы/NaN/лимиты/пересечения/имена/пути
     traversal/overflow); композитинг: фон, один клип в позиции/масштабе,
     слои/порядок, muted, opacity/fade_in/out, crossfade, transform,
     границы кадра (клип за пределами), RGB/alpha значения, детерминизм;
     отсутствующее медиа/неверный размер/кадр вне диапазона/лимиты ошибок;
     grade применяется (например saturation=0 → серый) и без grade
     байты без изменений; encode/export PNG (сигнатура PNG/декод обратно
     через image::decode_png и cleanup temp); OGON round-trip/canonical/
     JSON reject/битые/unknown/missing/лимиты; пустой проект/0 кадров/
     границы fps/duration; существующие тесты lib не ломать.
3. Проверки: `cargo test --lib video::`, `cargo test --lib image::`,
   `cargo test --lib render::`, `cargo check`, `rustfmt --edition 2021
   rust/src/video.rs rust/src/lib.rs`, clippy по своим файлам; полные
   гейты не запускать. Если общий crate временно ломается чужими WIP —
   проверь модуль изолированно (временный crate с image.rs/render.rs/
   ogon.rs при необходимости) и честно сообщи фактический вывод.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (UI NLE/видеокодек/звук — позже).
Без коммитов/push.
