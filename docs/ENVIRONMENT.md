# 3Tone — окружение и опорная машина разработки

Зафиксировано владельцем продукта 30.12.2026 14:20 GMT+3 (по запросу владельца:
«работаем из реальной системы с нормальным железом — запросить и зафиксировать
сборку»). Данные получены через `Win32_OperatingSystem`, `Win32_ComputerSystem`,
`Win32_Processor`, `Win32_BaseBoard`, `Win32_BIOS`, `Win32_VideoController`,
`nvidia-smi`, `rustc -Vv`, `rustup`, `wsl --status`/`wsl -l -v`.

## Аппаратная конфигурация

| Компонент | Значение |
| --- | --- |
| Материнская плата | MSI PRO H610M-E DDR4 (MS-7D48) |
| BIOS | American Megatrends A.F0 (25.03.2024) |
| CPU | Intel Core i5-12490F (12th Gen), 6 ядер / 12 потоков, 3.0 GHz base |
| RAM | 15.9 GiB (16 GiB DDR4) |
| GPU | NVIDIA GeForce RTX 3060, 12 288 MiB VRAM (драйвер 610.88; WMI 32.0.16.1088, 22.07.2026) |
| Дисплей | 1920×1080, единственный primary (`\\.\DISPLAY1`) |
| Диски | C: ~281 GB занято / ~184 GB свободно; D: ~268 GB занято / ~209 GB свободно |
| Клавиатура/мышь/ввод | Windows desktop; GUI-автоматизация — через `screen-control` (pyautogui) |

## ОС и сборка Windows

- **Windows 11 Домашняя (Home)**, x64, версия `10.0.26100` (**Build 26100**,
  24H2), установлена 14.06.2025; полная сборка Windows по `wsl --version`:
  `10.0.26100.9711`.
- Реальная Windows-сессия с полноценным GPU (не headless VM): нативные
  WGL/OpenGL-проверки и окна запускаются на RTX 3060.

## Инструменты сборки

| Инструмент | Версия/путь |
| --- | --- |
| Rust (default) | `rustc 1.95.0 (59807616e 2026-04-14)`, `cargo 1.95.0 (f2d3ce0bd 2026-03-21)`, LLVM 22.1.2 |
| Host target | `x86_64-pc-windows-msvc` |
| Установленные toolchains | `1.95.0-x86_64-pc-windows-msvc` (active), `1.70.0-x86_64-pc-windows-msvc` (MSRV-гейт) |
| Установленные targets | только `x86_64-pc-windows-msvc` (мобильные/чужие цели пока не установлены) |
| MSVC | Visual Studio 2022 Community 17.14.5 (`C:\Program Files\Microsoft Visual Studio\2022\Community`) |

## WSL / Linux

- WSL доступен: **WSL 3.0.5.0**, kernel `6.18.58.1-1`, WSLg `1.0.79`,
  MSRDC `1.2.7391`, Direct3D `1.611.1-81528511`, DXCore `10.0.26100.1`.
- Дистрибутив: **Ubuntu**, WSL version 2, состояние **Stopped**.
- Политика: Linux/X11/GLX/ALSA-тесты через WSL — **сильно позже**; сейчас
  основательно осваиваем Windows-пользователей (интерфейсы/инструментарий),
  но ядро и игровой код держим кроссплатформенными: игра/движок должны
  компилироваться под ПК / Mobile / Console (см. `docs/ARCHITECTURE.md`,
  T-067). WSL не запускался в этой смене.

## Стенд 3 — временная рабочая машина (зафиксировано 31.12.2026)

Временно работаем на новой машине `DESKTOP-LLVS6C9` (стенд 3, помимо основной
машины/системы дизайнера из раздела выше). Её тоже поддерживаем и учитываем
при сборке/проверках; основной опорной машиной остаётся предыдущая
(Windows 11 Home 26100, RTX 3060 12 GiB, i5-12490F).

| Компонент | Значение |
| --- | --- |
| ОС | Майкрософт Windows 11 Pro, x64, версия `10.0.22631` (23H2, UBR `7376`), установлена 06.08.2026 |
| Материнская плата | MSI PRO B760M-P DDR4 (MS-7E02) |
| BIOS | American Megatrends International `1.F0` (04.08.2025) |
| CPU | 13th Gen Intel Core i3-13100F, 4 ядра / 8 потоков, 3.4 GHz |
| RAM | 15.8 GiB (16 GiB DDR4) |
| GPU | Intel Arc B580 Graphics (12 GiB; WMI `AdapterRAM` показывает 2 GiB из-за 32-битного поля; драйвер 32.0.101.8132, 19.09.2025) |
| Дисплей | 2560×1440, единственный primary (`\\.\DISPLAY1`) |
| Диски | C: ~476 GB free ~59.4 GB; D: ~223.6 GB free ~222 GB |
| Ввод/автоматизация | Windows desktop; Edge управляется через `screen.ps1` (PowerShell + user32, скриншоты с маркером курсора/координатами, проверка окна под точкой клика); `pyautogui`/`screen-control` не установлены |
| Rust | default `stable-x86_64-pc-windows-gnu` = rustc 1.98.0 (2026-08-18, LLVM 22.1.8); также установлены `stable-x86_64-pc-windows-msvc` 1.98.0, `1.70.0-x86_64-pc-windows-gnu` и `1.70.0-x86_64-pc-windows-msvc` (31.12.2026); рабочий линкер — GNU (x86_64-pc-windows-gnu), target по умолчанию только он |
| MSVC | каталог VS 2022 Community присутствует, но `link.exe` (C++ build tools/Windows SDK) не установлен — MSVC-сборки на стенде 3 сейчас не линкуются (`linker link.exe not found`); для гейтов использовать GNU toolchain |
| WSL | не установлен (`wsl --version`/дистрибутивы отсутствуют); Linux-тесты через WSL на этой машине пока недоступны |
| Пользователь/пути | `DESKTOP-LLVS6C9\Алексей`; ключи/конфиг OpenCode в `C:\Users\Алексей\.config\opencode\` (вне репозитория) |

Замечание для гейтов: установлены `1.70.0-x86_64-pc-windows-gnu` (MSRV,
рабочий линкер) и `1.70.0-x86_64-pc-windows-msvc` (без линкера); для MSRV-гейта
использовать `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`.
Лёгкие локальные проверки и примеры запускаются на default GNU 1.98.0;
MSVC-сборка появится после установки C++ build tools/Windows SDK.
Из-за кириллического пути профиля (`C:\Users\Алексей`) `ld` иногда не находит
`rustlib`/`self-contained` при `cargo test`; рабочий обход — ASCII-short path:
`RUSTFLAGS='--sysroot C:\Users\CD86~1\.rustup\toolchains\stable-x86_64-pc-windows-gnu'`
и `CARGO_TARGET_DIR` на ASCII-пути (например `D:\Frangine\3tone\target`).
Проверено 31.12.2026: `cargo test --lib pack::`/`ga_field::` и др. с этим
обходом линкуются и запускаются.

## Модели/интеграторы для субагентов и исследований

- **Платные OpenCode-субагенты:** одновременно не более 1 (обычно
  `deepseek/deepseek-flash` — копия владельца).
- **Бесплатные OpenCode-субагенты:** лимит **на модель**, не общий на
  аккаунт. После обновления OpenCode API-ключа 31.12.2026 14:52 проверено:
  - работают: `opencode/deepseek-v4.1-flash-free`,
    `opencode/flint-v1.1-free`, `opencode/iceman-free`,
    `opencode/hy4-flash-free`, `opencode/mimo-v2.6-flash-free`,
    `opencode/nemotron-3.5-lightning-free`, `opencode/crux-alpha-free`
    (иногда с ретраями из-за перегрузки/ECONNRESET);
  - `opencode/muse-ember-1.1-free` — `This model is not available in your
    country` (региональная блокировка);
  - `opencode/nemotron-3.5-super-vl-free` — таймауты/ECONNRESET при пинге,
    перепроверять при необходимости; `opencode/big-pickle` — проверять при
    необходимости;
  - при исчерпании дневного лимита модели переключаться на следующую или на
    Cheapseek; распределять задачи по непересекающимся файлам/задачам.
  - **OpenRouter free (VPN NL):** `openrouter/recursive/flint-v1.1:free`
    пинг `OK`; `openrouter/google/gemma-4-31b-it:free` — используется для
    T-064; `openrouter/z-ai/glm-5.3:free` — `Provider returned error`.
  - **Groq:** провайдер подключён и прямой API работает (`gpt-oss-120b`
    ping `OK`), но как OpenCode-субагент бесплатный тариф Groq (TPM 8000,
    ITPM 7000) не проходит: системный промпт+инструменты+AGENTS уже дают
    ~8850–9500 токенов на запрос даже с коротким промптом → `Request too
    large`. Для прямых API-вызовов/скриптов Groq годится, для subagent —
    OpenRouter free и `opencode/iceman-free`.
  При лимите/блокировке одной модели — переключаться на следующую;
  распределять задачи по непересекающимся файлам/задачам.
- **OpenRouter:** подключён у владельца (есть `:free` модели), но требует
  поднятого VPN, который иногда конфликтует с доступом к основному API;
  попытка запуска `openrouter/z-ai/glm-5.3:free` 30.12.2026 15:40 вернула
  `Access denied by security policy` (политика харнесса/провайдера) —
  использовать только если политика/доступ разрешат; не блокироваться.
- **VPN (NashVPN, туннель, Нидерланды, 30.12.2026 16:00):** IP
  `89.41.181.143` (Amsterdam). Проверено:
  - OpenRouter free заработал: пинг `openrouter/recursive/flint-v1.1:free`
    вернул `OK` (ранее `z-ai/glm-5.3:free` дал `Provider returned error`);
  - Google AI Studio в NL недоступен (редирект на available-regions;
    Netherlands отсутствует в списке — нужен другой регион/аккаунт);
  - **Groq** зарегистрирован через Google `zorguskimp@gmail.com`, ключ
    создан (display name `3tone`), сохранён ВНЕ репозитория в
    `~/.config/opencode/groq-key.txt`, провайдер `groq` добавлен в
    `~/.config/opencode/opencode.json` (OpenAI-compatible, baseURL
    `https://api.groq.com/openai/v1`); пинг `groq/openai/gpt-oss-120b` —
    `OK`; доступны `groq/openai/gpt-oss-120b`, `gpt-oss-20b`,
    `qwen/qwen3.8-27b` (free tier Groq);
  - **Z.AI** — существующий аккаунт `zorguskimp@gmail.com`; создан новый
    API key `3tone`, сохранён ВНЕ репозитория в
    `~/.config/opencode/zai-key.txt`, провайдер `zai` добавлен в
    `opencode.json` (baseURL `https://api.z.ai/api/paas/v4`); прямой тест
    `glm-4.7-flash` пока `429 code 1305` («service temporarily overloaded»),
    каталог также показывает бесплатную `zai/glm-4.6v-flash` — проверить
    позже/через harness; повторная проверка 30.12.2026 17:10–17:12:
    `GET /models` работает (13 моделей), `glm-4.5-flash` один раз ответил
    `200`, но весь лимит ушёл в `reasoning_content` (content пуст при
    max_tokens 64), остальные запросы к `glm-4.5-flash`/`glm-4.6v-flash`/
    `glm-4.7-flash` — `429 code 1305` на `api.z.ai`, `open.bigmodel.cn` и
    coding-эндпоинте; платные `glm-4.7`/`glm-5.3-flash*` — `429 code 1113`
    (нет баланса). Прямой API нестабилен; проверка через OpenCode-субагентов
    17:14–17:16: `zai/glm-4.5-flash` и `zai/glm-4.7-flash` оба ответили
    `OK` (сессии `ses_d38b530a3ffery7Yc4l08dTyDp` и
    `ses_d38b530a2ffemENOMC5TQezXLA`) — через OpenCode-харнесс Z.AI снова
    работает (минимум для лёгких запросов); использовать как бесплатных
    субагентов, но следить за 429/перегрузкой (эпизодические отказы
    возможны, повторять/дублировать на другие free-модели); при массовом
    параллельном запуске (4+ субагентов) Z.AI стабильно уходит в
    `429 code 1305`/overloaded и роняет задачи — держать не более 1–2
    одновременных задач на Z.AI, остальное распределять на
    `gemini/gemini-3.5-flash-lite` и `opencode/iceman-free`; 30.12.2026
    17:24 Z.AI-сессии остановлены, DEMO-003 и ревью анимаций переведены на
    Gemini (серверы разгрузились, сдаёт быстрее);
  - ключи/секреты никогда не пишутся в репозиторий (только
    `~/.config/opencode/*-key.txt`).
- **ChatGPT/OpenAI API (проверено 30.12.2026 16:15):** аккаунт ChatGPT
  Free (`chatgpt.com` план «ChatGPT Free», лимиты Codex/агентов не включают
  API-ключи). API-ключи OpenAI — отдельно на `platform.openai.com/api-keys`,
  требуют pay-as-you-go биллинг/кредит; бесплатного API-тарифа для моделей
  ChatGPT нет. В OpenCode вход «Sign in with ChatGPT» (Codex) рассчитан на
  ChatGPT Plus/Pro, не Free. Бесплатные альтернативы с GPT-моделями:
  GitHub Models или Groq `openai/gpt-oss-120b`/`gpt-oss-20b` (уже
  подключены); web-чат ChatGPT (Free) можно использовать вручную для анализа
  публичного репозитория.
- **GitHub Models (проверено 30.12.2026 16:16):** сервис **закрыт
  30.07.2026**; `models.github.ai` на любой путь/токен отвечает
  `HTTP 200 text/plain OK` (проверено с PAT аккаунта `Jobsbka` и по
  документации/новостям) — подключить нельзя. GitHub-токен из
  git-credential имеет scopes `notifications, repo, user, workflow`;
  использовать GitHub-аккаунт для GitHub Models бессмысленно; для
  бесплатных моделей — OpenCode free (per-model), OpenRouter free (VPN),
  Groq (подключён), Z.AI (подключён).
- **Google AI Studio / Gemini (проверено 30.12.2026 16:53–16:56):** владелец
  переключил VPN (Эстония/Польша; `ipinfo.io` показал IP `164.138.8.2`,
  Warsaw, PL) и премиум; `https://aistudio.google.com/apikey` открылся.
  Через Google-аккаунт `zorguskimp@gmail.com` создан API-ключ `3tone`
  (`AQ.Ab8RN6...`, 53 символа), сохранён ВНЕ репозитория в
  `~/.config/opencode/gemini-key.txt`; провайдер `gemini` добавлен в
  `~/.config/opencode/opencode.json` (OpenAI-compatible, baseURL
  `https://generativelanguage.googleapis.com/v1beta/openai/`). Прямой
  `generateContent` и OpenAI-compatible `chat/completions` работают:
  `gemini-3.5-flash-lite` и `gemini-flash-lite-latest` — `OK`
  (`gemini-2.5-flash`/`gemini-2.0-flash` — 404 «no longer available»,
  `gemini-3.8-flash` — таймаут/503, `gemini-flash-latest` — 503 overloaded).
  В каталоге OpenCode: `gemini/gemini-3.5-flash-lite`,
  `gemini/gemini-flash-lite-latest`, `gemini/gemini-3.8-flash` (free tier AI
  Studio). Бесплатный лимит/регион может меняться; ключ не коммитить.
- **Кандидаты бесплатных API (веб-поиск 30.12.2026 17:25–17:30, требуют
  регистрации/проверки ping; лимиты меняются):**
  - **Mistral AI La Plateforme (Experiment free)** — OpenAI-compatible
    `https://api.mistral.ai/v1`, бесплатный эксперимент-план с rate limit
    (~1 req/s, заявлено до 500K TPM), нужна верификация телефона (без карты);
    подходит для лёгких free-субагентов/скриптов.
  - **Cloudflare Workers AI** — 10 000 Neurons/день бесплатно (Workers Free),
    OpenAI-compatible
    `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1`,
    нужен Cloudflare account + account_id + API token, без карты; хороший
    кандидат для 1–2 фоновых задач.
  - **NVIDIA NIM / build.nvidia.com** — бесплатный NVIDIA Developer Program:
    hosted NIM endpoints, OpenAI-compatible
    `https://integrate.api.nvidia.com/v1`, ~40 RPM на большинство моделей,
    прототипирование/оценка, без карты.
  - **SambaNova Cloud** — free tier (пока не привязана карта): ~20 RPM,
    20 запросов/день, 200K токенов/день на модель; OpenAI-compatible
    `https://api.sambanova.ai/v1` (часть обзоров отмечает нестабильность
    условий/no-card, проверить при регистрации).
  - **Cohere Trial** — бесплатный trial key: 20 запросов/мин, 1000 вызовов/мес,
    не для production; OpenAI-compatible `https://api.cohere.ai/compatibility/v1`.
  - **Alibaba Cloud Model Studio (Qwen, Singapore/International)** — новым
    пользователям 1M токенов на модель (90 дней), OpenAI-compatible DashScope
    endpoint; нужен аккаунт Alibaba Cloud; хороший запасной вариант.
  - **OpenRouter free** — уже подключён владельцем (VPN), `:free` модели:
    20 RPM, 50 запросов/день (1000/день после $10 credits); держать 1–2
    задачи, не пачку.
  - **Groq** — уже подключён; 8000 TPM слишком мало для harness-субагента, но
    годится для прямых API-скриптов/ping.
  - **Google AI Studio Gemini** — уже подключён; серверы периодически
    перегружены (30.12.2026 16:53–17:24), держать **не более 2** одновременных
    Gemini-субагентов; при перегрузке переключать на Mistral/NVIDIA/Cloudflare.
  - **Z.AI** — подключён, нестабилен; держать **не более 1–2** одновременных
    задач (при 4+ — массовые 429/1305).
  - **Не подходят/осторожно:** Cerebras (с 08.2026 $5 trial только после
    привязки карты, 30 дней), Together AI (минимум $15 покупки), Vercel AI
    Gateway ($5/мес credit, требуется valid payment method), Nebius AI Studio
    (кредиты после привязки карты), Hugging Face Inference Providers (free
    users credits урезаны/платно), GitHub Models (закрыт 30.07.2026).
  - Вывод: следующие реальные кандидаты на подключение без карты — Mistral
    Experiment (телефон), NVIDIA NIM, Cloudflare Workers AI, Cohere Trial;
    после получения ключей проверить ping через OpenCode/прямой API и
    зафиксировать фактические лимиты.
- **Публичный репозиторий:** `https://github.com/Jobsbka/Frangine` уже
  **public** (`visibility=public`), `origin/main` синхронизируется с
  локальным main (на 30.12.2026 15:40 — `9b502e7`); поэтому бесплатный
  `chat.deepseek.com` может читать актуальный код по GitHub-ссылке и
  выдавать ответы/предложения в чат (без запусков/тестов/коммитов/правок;
  его ответы копируются и обрабатываются вручную).
- **Внешние бесплатные:** Arena Agent (браузер; умеет не только исследовать,
  но и кодить прямо в репозиторий — ветки/коммиты/PR в `Jobsbka/Frangine`;
  результат забирается/ревьюится/интегрируется владельцем вручную, ветка
  может отставать от локального main), DeepSeek web, ChatGPT web — не
  считаются за OpenCode-субагентов и могут работать параллельно.
- **Cheapseek (подключён 31.12.2026, новая машина):** аккаунт
  `zorguskimp@gmail.com` зарегистрирован 31.12.2026 14:14; OpenAI-compatible
  API `https://cheapseek.ru/v1`; бесплатные contributor-модели
  `cheapseek/iceman-contributor-free` и `cheapseek/beam-contributor`
  (обе проверены прямым API и через OpenCode-субагентов, пинг `OK`; ключ
  сохранён вне репозитория `~/.config/opencode/cheapseek-key.txt`, провайдер
  `cheapseek` добавлен в `~/.config/opencode/opencode.jsonc`). На бесплатном
  тарифе доступ ограничен по User-Agent/IP; при необходимости использовать
  `X-Cheapseek-Device-Id`. В каталоге также платные модели (`deepseek-v4.1-flash`,
  `muse-ember-1.1`, `hy4-flash`, `mimo-v2.6-flash`, `longcat-2.5`,
  `glm-5.3-flash`, `qwen3.8-flash`) — они не бесплатные, без явного решения
  владельца не подключать. Ключи/секреты — только в
  `~/.config/opencode/`, не в репозитории.
- **OpenCode API key (обновлён 31.12.2026 на стенде 3):** старый ключ из
  `auth.json` (29.08.2026) истёк (`This API key has expired`). Через Edge
  (`opencode.ai/console`, Google-аккаунт `zorguskimp@gmail.com`) выпущен новый
  ключ `3tone-stand3` (срок 90 дней, право вызывать модели), сохранён в
  `~/.config/opencode/opencode-key.txt` и импортирован в хранилище
  credentials (`opencode auth import`, `opencode auth export` показывает
  активный ключ `oc_sk_6c8f...`); старый ключ удалён. После обновления
  `opencode/iceman-free` снова отвечает `OK` (проверено 31.12.2026 14:52).
  Перепроверка дневных лимитов после обновления ключа (31.12.2026 14:52):
  - работают: `opencode/deepseek-v4.1-flash-free`, `opencode/flint-v1.1-free`,
    `opencode/iceman-free`, `opencode/hy4-flash-free`,
    `opencode/mimo-v2.6-flash-free`, `opencode/nemotron-3.5-lightning-free`,
    `opencode/crux-alpha-free` (с ретраями из-за перегрузки/ECONNRESET);
  - `opencode/muse-ember-1.1-free` — `This model is not available in your
    country` (региональная блокировка, не использовать);
  - `opencode/nemotron-3.5-super-vl-free` — в пинге не завершился (retry/
    ECONNRESET), перепроверить позже при необходимости.
  Дополнительно через харнесс 31.12 запущены бесплатные субагенты на реальные
  задачи: `opencode/deepseek-v4.1-flash-free` (T-103 3PAK+LZ),
  `opencode/flint-v1.1-free` (T-104 MaterialDesc GL),
  `opencode/hy4-flash-free` (T-105 FBX perf),
  `opencode/mimo-v2.6-flash-free` (T-106 Motor nlerp/sclerp),
  `opencode/nemotron-3.5-lightning-free` (T-107 GA field tiles),
  `opencode/iceman-free` (T-108 IK), `opencode/crux-alpha-free` (T-109
  execution timeouts), плюс `cheapseek/beam-contributor` (T-102B) и
  `cheapseek/iceman-contributor-free` (T-102C).
- **DeepSeek API (обновлён 31.12.2026 на стенде 3):** в Edge на
  `platform.deepseek.com/api_keys` создан новый ключ, сохранён вне
  репозитория в `~/.config/opencode/deepseek-key.txt`; провайдер `deepseek`
  добавлен в `~/.config/opencode/opencode.jsonc` (`settings.apiKey` из файла).
  `deepseek/deepseek-flash` проверен через OpenCode: `OK`. Платный слот — не
  более 1 одновременного субагента.
- **Mistral AI (ключ получен 31.12.2026 от владельца, API пока не активен):**
  ключ `mstrl_...` сохранён вне репозитория в
  `~/.config/opencode/mistral-key.txt`, провайдер `mistral` добавлен в
  `opencode.jsonc` (OpenAI-compatible, baseURL `https://api.mistral.ai/v1`,
  модели `mistral-small-latest`, `mistral-medium-latest`,
  `ministral-3b-latest`, `codestral-latest`). `GET /v1/models` с ключом
  отвечает `200` (большой каталог), но `POST /v1/chat/completions` для
  `mistral-small-latest` возвращает `402 billing_no_api_budget_configured`
  («You need a subscription to access this API»). Нужно активировать
  бесплатный план/Experiment в консоли Mistral (или дождаться выделения
  бесплатного бюджета); после активации проверить пинг через харнесс. До этого
  Mistral не считать рабочим бесплатным исполнителем. Консоль
  `console.mistral.ai` с RU IP без VPN грузится крайне медленно/пустой
  (редирект на `v2.auth.mistral.ai/login`).
- **opencode.ai/browse:** установка `irm https://opencode.ai/browse/install.ps1 | iex`
  31.12.2026 упала по таймауту скачивания `browse-0.5.4.tgz` с `anoma.ly`
  (23 КБ из 5.36 МБ за 90 с); расширение/onboarding-вкладка в Edge появились,
  бинарник `~/.local/bin/browse.exe` не установлен — повторить позже/через VPN.
- **Другие бесплатные интеграторы (OpenRouter/Groq/Z.AI/Gemini):** на старой
  машине были подключены, но на стенде 3 их ключи/конфиги ещё не перенесены
  (файлов ключей в `~/.config/opencode/` нет); при необходимости
  переподключить/проверить лимиты отдельно. Приоритет на стенде 3:
  `cheapseek/*` + `deepseek/deepseek-flash` + обновлённые `opencode/*-free`.
- Если найдутся другие интеграторы с бесплатным API/моделями — можно
  подключать, фиксируя здесь.

## Принцип разработки (не MVP)

По указанию владельца и легаси-документу `gres/3tone/docs/Constant.txt`
(кроссплатформенный движок/инструментарий, абстрактный графический слой
Vulkan/DirectX/Metal, редактор/инструменты, запечка, не «игрушечный» прототип):

- Мы **не делаем MVP** движка/инструментария. Каждый инкремент —
  production-grade по контрактам, ошибкам, лимитам, детерминизму и тестам;
  слово «MVP» в старых ТЗ/исследованиях означает лишь «первый этап поставки»,
  а не одноразовое/урезанное решение.
- Архитектурные лимиты (64 сустава uniform-палитры, 4 влияния на вершину,
  GL 120/330 и т.п.) — это **начальные границы с типизированными ошибками и
  планом расширения** (UBO/texture-палитра, JOINTS_1/WEIGHTS_1, >128 костей,
  другие бэкенды), а не потолок продукта.
- Целевые платформы: Windows, Linux, macOS, консоли, мобильные; текущий
  приоритет — Windows UI/тулинг, но игра/ядро обязаны компилироваться
  кроссплатформенно (PC/Mobile/Console); платформенные API — только в
  `platform_*.rs`/`#[cfg]`-адаптерах.
