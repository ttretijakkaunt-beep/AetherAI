#!/usr/bin/env bash
# whisper.cpp — фолбэк-STT для Termux/Android (там, где нет колёс ctranslate2/av/tokenizers).
# Собирает whisper-cli и качает ggml-модель в models/whisper-cpp/ этого репозитория.
#
# Переменные:
#   AETHER_WHISPER_MODEL  tiny|base|small|tiny-q5_1 (по умолчанию tiny; q5_1 — 32 МБ, для слабого CPU)
#   AETHER_WHISPER_DIR    куда клонировать исходники (по умолчанию ~/whisper.cpp)
set -euo pipefail

MODEL="${AETHER_WHISPER_MODEL:-tiny}"
DIR="${AETHER_WHISPER_DIR:-$HOME/whisper.cpp}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO/models/whisper-cpp"

if command -v pkg >/dev/null 2>&1; then
    echo "==> системные пакеты (Termux)"
    pkg install -y clang cmake make git curl
fi

if [ ! -d "$DIR/.git" ]; then
    echo "==> клонирую whisper.cpp"
    git clone --depth 1 https://github.com/ggml-org/whisper.cpp "$DIR"
fi

if [ ! -x "$DIR/build/bin/whisper-cli" ]; then
    echo "==> собираю (на C71 первый раз ~5–15 минут)"
    cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$DIR/build" --config Release -j"$(nproc)"
fi

mkdir -p "$DEST"
cp -f "$DIR/build/bin/whisper-cli" "$DEST/whisper-cli"

GGML="ggml-${MODEL}.bin"
if [ ! -f "$DEST/$GGML" ]; then
    URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$GGML"
    echo "==> качаю $GGML (~75 МБ для tiny)"
    if ! curl -L --fail -o "$DEST/$GGML.part" "$URL" 2>/dev/null; then
        echo "  curl не сработал — качаю через python"
        python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
            "$URL" "$DEST/$GGML.part"
    fi
    mv "$DEST/$GGML.part" "$DEST/$GGML"
fi

# чтобы whisper-cli нашёлся и вне каталога репозитория (Termux: $PREFIX/bin в PATH)
if [ -n "${PREFIX:-}" ] && [ -d "$PREFIX/bin" ]; then
    ln -sf "$DEST/whisper-cli" "$PREFIX/bin/whisper-cli"
fi

echo
echo "Готово: $DEST/whisper-cli + $DEST/$GGML"
echo "Проверка: aether doctor"
echo "Запуск:   aether listen --phone --wake-word эфир"
