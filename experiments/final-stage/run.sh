#!/usr/bin/env bash
# Start in the course project root. All CUDA subprocesses are foreground children.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd -P)
base=$(dirname "$src")
export CF_ROOT=$PWD TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache" HF_HOME="$base/cache/hf" TORCH_HOME="$base/cache/torch"
export TRITON_CACHE_DIR="$base/cache/triton" CUDA_CACHE_PATH="$base/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$base/cache/inductor"
export MPLCONFIGDIR="$base/cache/matplotlib" TOKENIZERS_PARALLELISM=false VBENCH_CACHE_DIR="$CF_ROOT/vbench-cache"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
export EXTRA_PACKAGES=$(<"$CF_ROOT/.venv-gen/lib/python3.10/site-packages/torch_base.pth")
gen="$CF_ROOT/.venv-gen/bin/python"
evalpy="$CF_ROOT/.venv-eval/bin/python"
held="$CF_ROOT/runs/heldout-eval"
phase=$1
case "$phase" in main|replicate|position) ;; *) exit 64;; esac
stamp() { printf '%s\t%s\n' "$(date -Is)" "$*" | tee -a "$base/logs/phases.tsv"; }
health() {
    df -h / /data
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
}
if (( $# == 1 )); then
    exec 7>>"$base/driver.lock"
    flock -n 7 || exit 75
    id="$phase-$(date +%Y%m%dT%H%M%S)"
    echo $$ > "$base/logs/$id.pid"
    trap 'echo "$?" > "$base/logs/$id.exit"' EXIT
    health
    stamp "queued $id"
    rc=0
    flock -x /tmp/pku-coursework-4090.lock ~/.local/bin/with-gpu bash "$src/run.sh" "$phase" admitted "$id" || rc=$?
    stamp "released $id $rc"
    exit "$rc"
fi
[[ "$2" == admitted ]]
id=$3
stamp "admitted $id"
health
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu --format=csv,nounits -l 10 >> "$base/logs/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
work() {
    local rep=$1 arm=$2 limit=$3 action log rc
    for action in generate score; do
        log="$base/logs/$id-$rep-$arm-$limit-$action"
        stamp "$action $rep $arm $limit"
        health >> "$log.log"
        rc=0
        if [[ "$action" == generate ]]; then
            (cd "$base/runtime" && PYTHONPATH="$base/runtime" "$gen" "$src/generate_final.py" "$rep" "$arm" "$limit") >> "$log.log" 2>&1 || rc=$?
        else
            (cd "$held" && PYTHONPATH="$held/quality-deps:$CF_ROOT/vendor/VBench:$base/deps" "$evalpy" "$src/score_final.py" "$rep" "$arm" "$limit") >> "$log.log" 2>&1 || rc=$?
        fi
        echo "$rc" > "$log.exit"
        stamp "exit $rep $arm $limit $action $rc"
        if (( rc )); then tail -25 "$log.log"; exit "$rc"; fi
    done
}
case "$phase" in
    main)
        if [[ ! -e "$base/seed1/metrics/1001-D2+C1_120.json" ]]; then work 1 D2+C1_120 1; fi
        for arm in D2+C1_120 D2 C1_120 D2+C1_112; do work 1 "$arm" 20; done
        ;;
    replicate)
        primary=$("$evalpy" -c 'import json, sys; print(json.load(open(sys.argv[1]))["primary"])' "$base/summary/decision.json")
        [[ "$primary" == D2+C1_120 || "$primary" == D2+C1_112 ]]
        work 2 attention 20
        work 2 "$primary" 20
        ;;
    position)
        work 1 D1 20
        ;;
esac
stamp "finished $id"
