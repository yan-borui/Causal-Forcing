#!/usr/bin/env bash
# Run from the course project in the course environment. Each invocation is
# bounded by both its phase deadline and the shared GPU handoff deadline.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
base=$(dirname "$src")
export CF_ROOT=$PWD
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/cache/torch" HF_HOME="$base/cache/hf"
export TMPDIR="$base/tmp" TORCHINDUCTOR_CACHE_DIR="$base/cache/inductor" TRITON_CACHE_DIR="$base/cache/triton"
export CUDA_CACHE_PATH="$base/cache/cuda" MPLCONFIGDIR="$base/cache/matplotlib" VBENCH_CACHE_DIR="$CF_ROOT/vbench-cache"
export PYTHONPATH="$base/runtime:$base/runtime/quality-deps:$CF_ROOT/vendor/VBench:$base/deps:$base/deps/heldout-eval/text-match"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
export EXTRA_PACKAGES=$(<"$CF_ROOT/.venv-gen/lib/python3.10/site-packages/torch_base.pth")
gen="$CF_ROOT/.venv-gen/bin/python"
evalpy="$CF_ROOT/.venv-eval/bin/python"
phase=$1
split=$2
arm=$3
limit=$4
id="$phase-$split-$arm-$limit"
stamp() {
    printf '%s\t%s\t%s\n' "$(date -Is)" "$id" "$1" | tee -a "$base/logs/phases.tsv"
}
if [[ $phase == first || $phase == check ]]; then
    until_epoch=$(date -d '2026-12-07 03:15:00' +%s)
else
    until_epoch=$(date -d '2026-12-07 05:14:45' +%s)
fi
if [[ $phase == check ]]; then
    until_epoch=$(($(date +%s)+295 < until_epoch ? $(date +%s)+295 : until_epoch))
fi
remaining=$((until_epoch-$(date +%s)))
(( remaining > 0 )) || exit 124
df -h / /data
if (( $# != 5 )); then
    exec 7>>"$base/run.lock"
    flock -n 7 || exit 75
    [[ ! -e /data/course-queue-20261207-0045/1.done ]] || exit 76
    echo "$$" > "$base/${id}.pid"
    stamp queued
    rc=0
    timeout -k 5s "$remaining" flock -x /tmp/pku-coursework-4090.lock ~/.local/bin/with-gpu \
        bash "$src/launch.sh" "$phase" "$split" "$arm" "$limit" admitted || rc=$?
    stamp "released $rc"
    printf '%s\n' "$rc" > "$base/logs/$id.exit"
    exit "$rc"
fi
[[ $5 == admitted ]]
stamp admitted
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu --format=csv,nounits -l 10 >> "$base/logs/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
cd "$base/runtime"
if [[ $arm != attention ]]; then
    stamp generating
    df -h / /data
    "$gen" "$src/run_arm.py" "$split" "$arm" "$limit"
fi
stamp scoring
df -h / /data
"$evalpy" "$src/score.py" "$split" "$arm" "$limit"
stamp scored
