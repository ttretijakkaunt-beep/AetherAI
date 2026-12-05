#!/usr/bin/env bash
# Локальный «мозг» для «Эфира»: llama.cpp server (OpenAI-совместимый API на 127.0.0.1:8080).
#
# Termux (Android):  pkg install -y git cmake clang make && bash scripts/run-local-brain.sh
# Linux/WSL:         те же pkg-пакеты через ваш менеджер, затем скрипт.
#
# Переменные окружения:
#   AETHER_LOCAL_MODEL    HF-репозиторий GGUF с квантом, напр. "Qwen/Qwen3-0.6B-GGUF:Q4_K_M"
#   AETHER_LOCAL_PORT     порт (по умолчанию 8080; «Эфир» стучится на http://127.0.0.1:8080/v1)
#   AETHER_LOCAL_THREADS  потоки CPU (по умолчанию 4: 2×A75 + 2×A55 на realme C71)
#   AETHER_LOCAL_CTX      размер контекста (по умолчанию 2048 — ответы «Эфира» короткие)
set -euo pipefail

PORT="${AETHER_LOCAL_PORT:-8080}"
MODEL="${AETHER_LOCAL_MODEL:-Qwen/Qwen3-0.6B-GGUF:Q4_K_M}"
THREADS="${AETHER_LOCAL_THREADS:-4}"
CTX="${AETHER_LOCAL_CTX:-2048}"
DIR="${HOME}/llama.cpp"

# --- зависимости (только если есть Termux pkg) ---
if command -v pkg >/dev/null 2>&1; then
    for tool in git cmake clang make libcurl; do
        pkg list-installed 2>/dev/null | grep -q "^${tool}/" || pkg install -y "${tool}"
    done
fi

# --- исходники ---
if [ ! -d "${DIR}/.git" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "${DIR}"
fi
cd "${DIR}"

# --- сборка (на телефоне первый раз ~10–20 минут) ---
if [ ! -x build/bin/llama-server ]; then
    echo "Собираю llama-server (первый раз — долго, на C71 ~10–20 мин)..."
    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release -j"$(nproc)" --target llama-server
fi

# --- модель: скачиваем GGUF-файл с Hugging Face сами (один раз) ---
# Встроенный загрузчик llama.cpp (--hf/--hf-repo) капризен при сборках без curl,
# поэтому качаем файл явно и запускаем сервер с --model <путь>.
MODEL_DIR="${DIR}/models"
mkdir -p "${MODEL_DIR}"
case "${MODEL}" in
    /*|./*)
        FILE="${MODEL}"  # уже локальный путь
        ;;
    *)
        REPO="${MODEL%%:*}"
        QUANT="${MODEL##*:}"
        [ "${QUANT}" = "${MODEL}" ] && QUANT="Q4_K_M"
        BASE="$(basename "${REPO}")"
        FILE="${MODEL_DIR}/${BASE}-${QUANT}.gguf"
        if [ ! -s "${FILE}" ]; then
            echo "Скачиваю модель ${REPO}:${QUANT} (~400 МБ, один раз)..."
            # точное имя файла спрашиваем у API Hugging Face (репозитории именуют по-разному)
            NAME="$(python3 - "${REPO}" "${QUANT}" <<'PY' 2>/dev/null || true
import json, sys, urllib.request
repo, quant = sys.argv[1], sys.argv[2].lower()
url = "https://huggingface.co/api/models/" + repo + "?blobs=true"
try:
    data = json.load(urllib.request.urlopen(url, timeout=30))
except Exception:
    sys.exit(0)
cands = [s["rfilename"] for s in data.get("siblings", []) if s["rfilename"].endswith(".gguf")]
exact = [c for c in cands if quant in c.lower()]
print((exact or cands)[0] if (exact or cands) else "")
PY
)"
            [ -n "${NAME}" ] || NAME="${BASE}-${QUANT}.gguf"
            curl -L -f -o "${FILE}.part" "https://huggingface.co/${REPO}/resolve/main/${NAME}" \
                && mv "${FILE}.part" "${FILE}" \
                || { echo "Не скачалось: huggingface.co/${REPO}/tree/main — проверь интернет и фото мне"; rm -f "${FILE}.part"; exit 1; }
        fi
        ;;
esac

# --- запуск: только localhost (приватность) ---
# --reasoning off: «размышляющим» моделям (Qwen3) запрещён внутренний монолог —
# на телефоне он сжигает десятки секунд на каждый ответ. Флаг есть не во всех
# сборках — определяем по --help.
ARGS=(--model "${FILE}" --host 127.0.0.1 --port "${PORT}"
      --ctx-size "${CTX}" --threads "${THREADS}" --parallel 1)
if build/bin/llama-server --help 2>&1 | grep -q -- "--reasoning"; then
    ARGS+=(--reasoning off)
fi
echo "Локальный мозг: ${FILE} → http://127.0.0.1:${PORT}/v1 (Ctrl+C — стоп)"
exec build/bin/llama-server "${ARGS[@]}"
