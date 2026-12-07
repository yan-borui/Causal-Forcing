#!/usr/bin/env bash
# Run from the root of the course environment. The last permitted second is
# supplied by the caller so a queued launch cannot extend the reservation.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
base=$(dirname "$src")
export CF_ROOT=$PWD TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache" HF_HOME="$base/cache/hf" TORCH_HOME="$base/cache/torch"
export TRITON_CACHE_DIR="$base/cache/triton" CUDA_CACHE_PATH="$base/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$base/cache/inductor"
export MPLCONFIGDIR="$base/cache/matplotlib" TOKENIZERS_PARALLELISM=false VBENCH_CACHE_DIR="$CF_ROOT/vbench-cache"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$base/runtime:$base/runtime/quality-deps:$CF_ROOT/vendor/VBench:$base/deps:$CF_ROOT/runs/cache-stage-20261207/src"
export EXTRA_PACKAGES=$(<"$CF_ROOT/.venv-gen/lib/python3.10/site-packages/torch_base.pth")
gen="$CF_ROOT/.venv-gen/bin/python"
evalpy="$CF_ROOT/.venv-eval/bin/python"
end=$1
stamp() { printf '%s\t%s\n' "$(date -Is)" "$*" | tee -a "$base/logs/phases.tsv"; }
health() {
    df -h / /data
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
}
if (( $# == 1 )); then
    exec 7>>"$base/driver.lock"
    flock -n 7 || exit 75
    echo $$ > "$base/logs/driver.pid"
    trap 'echo "$?" > "$base/logs/driver.exit"' EXIT
    health
    [[ $(cat "$base/logs/cpu.exit") == 0 ]]
    remaining=$((end-$(date +%s)))
    (( remaining > 0 )) || exit 124
    stamp queued
    rc=0
    timeout -k 4s "$remaining" flock -x /tmp/pku-coursework-4090.lock ~/.local/bin/with-gpu \
        bash "$src/run.sh" "$end" admitted || rc=$?
    stamp "released $rc"
    if (( rc != 0 )); then
        if (( rc == 124 || rc == 137 )); then
            printf '## Deadline\n\nStopped this run at %s with exit %s. Completed outputs retained.\n' "$(date -Is)" "$rc" >> "$base/FAILED.md"
        fi
        exit "$rc"
    fi
    exit 0
fi
[[ $2 == admitted ]]
if (( $# == 2 )); then
    stamp admitted
    health
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu --format=csv,nounits -l 10 >> "$base/logs/gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
fi
cd "$base/runtime"
worker() {
    local arm=$1 count=$2
    stamp "generate $arm $count"
    health
    "$gen" "$src/sweep.py" generate "$arm" "$count" || return $?
    stamp "score $arm $count"
    health
    "$evalpy" "$src/sweep.py" score "$arm" "$count" || return $?
    stamp "scored $arm $count"
}
if (( $# == 4 )); then
    worker "$3" "$4"
    exit 0
fi
for arm in D2_C1_108 D2_C1_112 D2_C1_step0_115; do
    if [[ $arm == D2_C1_108 ]]; then sizes="1 12"; else sizes=12; fi
    for count in $sizes; do
        label="$arm-$count"
        log="$base/logs/$label.log"
        [[ ! -f "$base/logs/$label.exit" || $(cat "$base/logs/$label.exit") != 0 ]] || continue
        health
        rc=0
        if [[ $count == 1 ]]; then
            (cd "$CF_ROOT" && timeout -k 3s 295s bash "$src/run.sh" "$end" admitted "$arm" "$count") >> "$log" 2>&1 || rc=$?
        else
            worker "$arm" "$count" >> "$log" 2>&1 || rc=$?
        fi
        echo "$rc" > "$base/logs/$label.exit"
        stamp "exit $label $rc"
        if (( rc != 0 )); then
            printf '\n## %s\n\nExit %s\n\n' "$label" "$rc" >> "$base/FAILED.md"
            sed -e "s|$CF_ROOT|CF_ROOT|g" -e "s|$base|RUN|g" -e 's|/home/[^/]*/projects/[^/]*/|BASE_ENV/|g' "$log" >> "$base/FAILED.md"
            if (( rc == 124 || rc == 137 )); then break; fi
            exit "$rc"
        fi
    done
done
stamp finished
