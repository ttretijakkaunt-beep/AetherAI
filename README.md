# AetherAI «Эфир»

Голосовой ассистент-«подсказка в ухо»: слушает через микрофон наушников,
**реагирует только на кодовое слово**, думает нейросетью и шепчет ответ
в одно-три предложения прямо в наушники. Никаких экранов и интерфейсов —
только звук туда и обратно.

Полная концепция: [CONCEPT.md](CONCEPT.md) · кодовое слово: [docs/wake-word.md](docs/wake-word.md) ·
телефон и офлайн: [docs/mobile.md](docs/mobile.md)

```
кодовое слово → окно вопроса → STT (whisper) → LLM (1–3 предложения) → TTS (piper) → наушники
```

**Гарантия приватности внимания:** пока кодовое слово не сказано, микрофон
«кормит» только детектор слова — любая другая речь полностью игнорируется.

## Установка

Нужен Python 3.10+ и PortAudio (для живого микрофона):

```bash
# Linux
sudo apt install libportaudio2

# macOS
brew install portaudio

# Windows — ничего доставлять не нужно
```

Далее:

```bash
git clone <репозиторий> && cd AetherAI
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

Первый запуск скачает модели (одно время): whisper tiny/base (~40/75 МБ)
и голос Piper (~60 МБ).

## Быстрая проверка

```bash
aether doctor          # диагностика: звук, STT, озвучка, LLM, Termux
aether selftest        # конвейер на фейках: без микрофона, моделей и сети
aether devices         # список микрофонов и наушников
```

`selftest` прогоняет 5 сценариев (вопрос в одном дыхании, окно вопроса,
таймаут, «повтори», игнор чужой речи) — все должны быть ✓.
`doctor` покажет ✗/!/· по каждому компоненту и что делать.

## Телефон (Android через Termux)

Сценарий «света нет / PCs нет»: ассистент живёт на телефоне, офлайн-режим
обязателен — подробнее [docs/mobile.md](docs/mobile.md). Мост уже в коде:
озвучка системным TTS Android (`termux-tts-speak`), wakelock, диагностика.

```bash
# Termux + Termux:API (с F-Droid), затем в Termux — ОДНОЙ командой:
git clone <репозиторий> && cd AetherAI
bash scripts/termux-setup.sh         # пакеты → python → whisper.cpp (STT) → doctor

# Запуск (пресет для бюджетного телефона: tiny-модели, язык ru, системный TTS):
aether listen --phone --wake-word эфир
```

`termux-setup.sh` идемпотентен и сам ставит всё нужное. Три подводных камня
ARM, уже решённые в коде: **faster-whisper на Termux не ставится** (нет
колёс ctranslate2/av) — вместо него `whisper.cpp`-фолбэк STT; **openai SDK
может не собраться** — есть `HttpBrain` на чистом stdlib; **Android не даёт
Termux разрешение на микрофон** (его нет в манифесте Termux, оно есть у
Termux:API) — есть `TermuxMic`: звук чанками через Termux:API + ffmpeg,
включается автоматически. `aether doctor` проверяет, какой бэкенд реально
доступен. Пресет `--phone` перекрывается любыми флагами: `--stt-model base`,
`--language en`, `--tts piper`. Подробно про устройства и настройки Realme UI —
[docs/mobile.md](docs/mobile.md).

**Нет сети (свет вырубили + мобильные данные легли)?** Ассистент сам
переключится на локальный мозг: `scripts/run-local-brain.sh` (llama.cpp,
Qwen3-0.6B ~400 МБ, только 127.0.0.1). По умолчанию `--brain auto`:
нашёл локальный сервер → гибрид «облако → локальный».

- В настройках Android отключите оптимизацию батареи для Termux
  (иначе систему убьёт фоновый микрофон; wakelock код уже держит сам).
- В системных настройках TTS Android скачайте русский голос — будет
  озвучка офлайн.
- Режимы и батарея: постоянный VAD-гейтинг (whisper включается только
  на речь) — терпимо; «бережный режим» и детектор класса Porcupine —
  в плане нативного приложения.

## Запуск

```bash
# полностью локально: Ollama (http://localhost:11434) + whisper + piper
ollama serve &         # если ещё не запущен
aether listen          # кодовое слово по умолчанию — «эфир»

# через OpenAI
OPENAI_API_KEY=sk-... aether listen --llm-model gpt-4o-mini

# демо без LLM и звука (проверить слух/микрофон)
aether listen --mock-brain --tts console --once
```

Сценарий использования: говорите **«Эфир, сколько кипеть домашнему яйцу?»** —
после восходящего сигнала-«слушаю» можно спросить отдельно, а если спросили
в одном дыхании с кодовым словом — ответ придёт сразу. На «готово» (нисходящий
сигнал) ответ озвучен; музыка не прерывается (ducking — в планах стадии 1).

Голосовые команды поверх ответа: **«повтори»**, **«короче»**, **«стоп»**.
Можно перебить ответ своим голосом (barge-in; выключить — `--no-barge-in`).

## Кодовое слово

По умолчанию — **«эфир»**. меняется на любое (бэкенд распознаёт транскрибацией,
любой язык):

```bash
aether listen --wake-word "джарвис"
aether listen --wake-word "эй аифа"
```

Быстрый бэкенд (~0.1 с, <1% CPU) — openwakeword: предобученные слова
(`hey_jarvis`, `alexa`, ...) или обученная под своё слово .onnx-модель:

```bash
aether listen --wake-backend oww --oww-model hey_jarvis
```

Подробное сравнение бэкендов и обучение своего слова: [docs/wake-word.md](docs/wake-word.md).

## Настройки (флаги `aether listen`)

| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--wake-word` | `эфир` | кодовое слово (stt-бэкенд: любое) |
| `--wake-backend` | `auto` | `stt` (любое слово) / `oww` (быстрый) / auto |
| `--fuzzy` | `0.78` | допуск нестрогого совпадения слова (0–1) |
| `--window` | `8` | секунд на вопрос после кодового слова |
| `--silence-ms` | `700` | тишина, закрывающая фразу |
| `--stt-model` / `--wake-stt-model` | `base` / `tiny` | модели whisper (вопрос / ключ) |
| `--language` | авто | подсказка языка STT (напр. `ru`) |
| `--llm-base-url` / `--llm-model` / `--llm-api-key` | Ollama/OpenAI* | мозг (OpenAI-совместимо) |
| `--mock-brain` | — | заготовленные ответы вместо LLM |
| `--tts` | `piper` | `piper` / `console` / `none` |
| `--piper-voice` | `ru_RU-dmitri-medium` | голос (путь к .onnx или имя) |
| `--mic` / `--speaker` | устройство ОС | индекс или подстрока имени (`aether devices`) |
| `--once` | — | ответить на один вопрос и выйти |
| `-v` | — | подробный лог (задержки, score срабатываний) |

\* если задан `OPENAI_API_KEY` — по умолчанию OpenAI (`gpt-4o-mini`), иначе —
локальный Ollama (`llama3.2:3b`). Переменные окружения `AETHER_*` дублируют
флаги (например `AETHER_WAKE_WORD`, `AETHER_LLM_MODEL`).

## Как это устроено

- **Состояния:** `IDLE` (слушает только кодовое слово) → `LISTENING`
  (окно вопроса, VAD режет фразу) → `THINKING` (whisper + LLM) →
  `SPEAKING` (озвучка по предложениям по мере генерации) → `IDLE`.
- **Лаконичность:** system prompt «отвечай как вслух, 1–3 предложения,
  без списков и markdown» + жёсткий лимит `max_tokens=90`.
- **Контекст:** последние 5 реплик — работают уточнения («а короче?»).
- **Earcon'ы:** восходящий — «слушаю», нисходящий — «готово»,
  двойной — «не расслышала». Слов нет — только звук.
- **Всё в RAM:** аудио никуда не пишется; в локальном режиме не уходит и в сеть.

## Структура

```
aether/
  cli.py        команды listen/devices/wake-words/doctor/selftest + супервайзер
  pipeline.py   конечный автомат и связующий конвейер
  wakeword.py   кодовое слово: stt-споттер + openwakeword
  vad.py        энергетический VAD (hangover, адаптивный пол)
  stt.py        faster-whisper И whisper.cpp-фолбэк (для Termux/Android)
  brain.py      LLM: SDK openai ИЛИ stdlib HTTP + гибрид «облако→локальный»
  tts.py        Piper (+ автозагрузка голоса), TermuxTTS и фолбэки
  audio.py      микрофон/динамик поверх sounddevice, TermuxOutput
  termux.py     мост Termux:API (TTS, wakelock, батарея)
  doctor.py     диагностика «всё ли готово слушать»
  earcons.py    звуковые сигналы
  textutil.py   нормализация, поиск ключа, предложения, команды
  testing.py    фейки для тестов и selftest
scripts/
  termux-setup.sh       установка на телефон одной командой
  build-whisper-cpp.sh  сборка whisper.cpp + модель (фолбэк-STT для ARM)
  run-local-brain.sh    локальный офлайн-мозг (llama.cpp, Qwen3-0.6B)
tests/          pytest: 100 тестов (логика, VAD, споттер, конвейер, CLI,
                Termux, супервайзер, whisper.cpp, HTTP-мозг)
```

## Тесты

```bash
pip install -e ".[dev]"
pytest tests/ -q
```

Тесты не требуют микрофона, моделей и сети — вся «аудио-логика» проверяется
на синтетике и фейках. Живой звук проверяется на своей машине:
`aether devices` → `aether listen --mock-brain --tts console`.

## Статус и план

Стадия 0–1 из [CONCEPT.md](CONCEPT.md): кодовое слово, окно вопроса,
стриминг STT→LLM→TTS, команды, barge-in, earcon'ы.
Дальше: ducking музыки, offline-стек целиком, триггер шёпотом,
мобильная версия, обучение быстрой oww-модели под «Эфир».
