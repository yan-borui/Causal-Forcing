#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
root=$(cd ../.. && pwd)
[[ -f output/input-files.json ]] || { echo 'Stage a new run with stage_gpu.py first.' >&2; exit 2; }
if [[ ${1:-} != admitted ]]; then
    exec 7>>"$base/run.lock"
    flock -n 7 || { echo 'This run is already queued or active.' >&2; exit 1; }
    if [[ -f run.status && $(<run.status) == 0 ]]; then
        echo 'Generation and scoring already finished. Run summarize.py to rebuild the tables.'
        exit 0
    fi
    if [[ -x $HOME/.local/bin/with-gpu ]]; then
        echo queued > run.status
        exec "$HOME/.local/bin/with-gpu" bash "$base/run_gpu.sh" admitted
    elif [[ ${1:-} == --dedicated ]]; then
        exec bash "$base/run_gpu.sh" admitted
    else
        echo 'Shared server: install with-gpu. On a dedicated RTX 4090 use --dedicated.' >&2
        exit 2
    fi
fi
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false VBENCH_CACHE_DIR="$root/vbench-cache"
monitor=""
finish() {
    rc=$?
    if [[ -n $monitor ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
    fi
    echo "$rc" > "$base/run.status"
}
trap finish EXIT
exec > >(tee -a "$base/run.log") 2>&1
stamp() {
    echo "$1" > "$base/run.status"
    echo "$(date -Iseconds) $1" | tee -a "$base/phases.tsv"
}
stamp preparing
py=$(python -c 'import sys; print(sys.executable)')
"$py" -c 'import torch, torchvision, flash_attn, av; device=torch.cuda.get_device_name(); print(device, torch.__version__, torchvision.__version__, flash_attn.__version__, av.__version__); assert torch.cuda.device_count()==1 and "4090" in device'
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,nounits -l 5 >> "$base/output/gpu.csv" &
monitor=$!
for branch in deep sliding official; do
    cd "$base/$branch"
    stamp "generate $branch"
    PYTHONPATH="$PWD" "$py" "$base/generate_heldout.py" "$branch"
done
cd "$base"
for metric in subject quality motion; do
    stamp "score $metric"
    PYTHONPATH="$base/quality-deps:$root/vendor/VBench" "$py" "$base/score_heldout.py" "$metric"
done
stamp scored
echo 0 > "$base/run.status"
"$py" "$base/summarize.py"
