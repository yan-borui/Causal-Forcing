#!/usr/bin/env bash
set -euo pipefail
export CF_ROOT="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
base=$(cd "$(dirname "$0")/.." && pwd -P)
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache"
echo $$ > "$base/logs/cpu.pid"
trap 'echo "$?" > "$base/logs/cpu.exit"' EXIT
for n in 1 12; do
    date -Is
    df -h / /data
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
    timeout -k 3s 292s .venv-eval/bin/python "$base/src/diagnose.py" "$n"
    echo "CPU completed $n"
done
date -Is
