#!/usr/bin/env bash
# Однокомандная установка «Эфира» в Termux (realme C71 и прочие Android).
#
#   pkg install git && git clone <репозиторий> && cd AetherAI && bash scripts/termux-setup.sh
#
# Что делает: системные пакеты → python-проект → whisper.cpp (STT) →
# проверка Termux:API → диагностика. Повторный запуск безопасен (идемпотентен).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

if [ -z "${PREFIX:-}" ]; then
    echo "Внимание: \$PREFIX не задан — запуск не в Termux? Скрипт рассчитан на Android."
fi

echo "==> [1/5] системные пакеты"
pkg update -y
# на старых установках Termux curl и библиотеки могут быть рассинхронизированы —
# тогда pkg падает сам (использует curl внутри). Лечим полным апгрейдом:
# сначала через pkg, а если и он мёртв — через apt напрямую (curl не трогает).
if ! curl --version >/dev/null 2>&1; then
    echo "  curl сломан — чиню библиотеки полным апгрейдом (пара минут)"
    if ! pkg full-upgrade -y; then
        apt update && apt full-upgrade -y
    fi
fi
pkg install -y python python-numpy portaudio termux-api clang cmake make git curl libffi ffmpeg

echo "==> [2/5] python-проект"
python -m pip install --upgrade pip setuptools wheel
# ядро без зависимостей (numpy уже от pkg; sounddevice — ctypes-обёртка):
python -m pip install -e . --no-deps
python -m pip install sounddevice || {
    echo "  sounddevice не встал — ставлю cffi и повторяю"
    python -m pip install cffi
    python -m pip install sounddevice
}
# openai SDK опционален: без него работает встроенный HTTP-клиент (stdlib):
python -m pip install openai 2>/dev/null \
    && echo "  openai SDK: ок" \
    || echo "  openai SDK не поставился — будет встроенный HTTP-клиент (всё работает)"

echo "==> [3/5] STT: whisper.cpp (сборка + модель, первый раз ~10–20 минут)"
bash scripts/build-whisper-cpp.sh

echo "==> [4/5] Termux:API (системный TTS и wakelock)"
if command -v termux-tts-speak >/dev/null 2>&1; then
    echo "  termux-tts-speak: ок"
else
    echo "  ! termux-tts-speak не найден."
    echo "    1) установите приложение Termux:API из F-Droid,"
    echo "    2) затем: pkg install termux-api"
    echo "    До этого озвучка пойдёт через Piper (тоже офлайн) или консоль."
fi

echo "==> [5/5] диагностика"
aether doctor || true

cat <<EOF

──────────────────────────────────────────────────────────
Готово. Запуск ассистента:

    aether listen --phone --wake-word эфир

Realme UI (важно, иначе система убьёт фоновый микрофон):
    Termux → «Автозапуск» → разрешить;
    Termux → Батарея → «Не оптимизировать».

Офлайн-мозг (когда нет ни Wi-Fi, ни мобильной сети):
    bash scripts/run-local-brain.sh        (в отдельном окне Termux)
    затем aether listen сам переключится на гибрид.

Автозапуск при включении телефона: приложение Termux:Boot +
    mkdir -p ~/.termux/boot && printf '#!/data/data/com.termux/files/usr/bin/sh\\ntermux-wake-lock\\naether listen --phone --wake-word эфир\\n' > ~/.termux/boot/aether.sh && chmod +x ~/.termux/boot/aether.sh
──────────────────────────────────────────────────────────
EOF
