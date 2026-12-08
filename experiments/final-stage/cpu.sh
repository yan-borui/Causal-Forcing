#!/usr/bin/env bash
# Run from the course root. Each invocation owns distinct artifacts.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
base=$(dirname "$src")
export CF_ROOT=$PWD TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$CF_ROOT/.venv-eval/bin/python"
case "$1" in
    offline) script=offline.py;;
    decide|report) script=analyze.py;;
    panels) script=panels_final.py;;
    *) exit 64;;
esac
tag=$(IFS=-; echo "$*")
name="$base/logs/cpu-$tag-$(date +%Y%m%dT%H%M%S)"
exec 7>>"$base/$tag.lock"
flock -n 7 || exit 75
echo $$ > "$name.pid"
trap 'echo "$?" > "$name.exit"' EXIT
exec >> "$name.log" 2>&1
date -Is
df -h / /data
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
if [[ $1 == offline ]]; then shift; fi
"$py" "$src/$script" "$@"
date -Is
