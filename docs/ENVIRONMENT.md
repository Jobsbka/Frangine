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

## Модели/интеграторы для субагентов и исследований

- **Платные OpenCode-субагенты:** одновременно не более 1 (обычно
  `deepseek/deepseek-flash` — копия владельца).
- **Бесплатные OpenCode-субагенты:** лимит **на модель**, не общий на
  аккаунт (проверено 30.12.2026 15:40–15:44):
  - `opencode/deepseek-v4.1-flash-free` — `Free usage limit reached`
    (исчерпан);
  - `opencode/flint-v1.1-free` — **работает** (пинг `OK`; на нём запущены
    T-064 и T-062d-finish параллельно);
  - `opencode/muse-ember-1.1-free` — `This model is not available in your
    country` (региональная блокировка);
  - `opencode/hy4-flash-free` — `Free usage limit reached`;
  - `opencode/iceman-free` — **работает** (пинг `OK`, проверено 16:22);
  - `opencode/flint-v1.1-free` — после двух долгих задач также упёрся в
    лимит; переключаться между `iceman-free`/`flint-v1.1-free` и OpenRouter;
  - ещё бесплатные: `nemotron-3.5-super-vl-free`, `mimo-v2.6-flash-free`,
    `nemotron-3.5-lightning-free`, `big-pickle` (проверять при необходимости).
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
