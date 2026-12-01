#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
if [[ ${1:-} != admitted ]]; then
    exec 7>>"$base/run.lock"
    if ! flock -n 7; then echo 'An instance of this study is already running or queued.'; exit 0; fi
    echo "$$" > run.pid
    echo queued > run.status
    exec "$HOME/.local/bin/with-gpu" bash "$base/run.sh" admitted
fi
root=$(cd ../.. && pwd)
py="$root/.venv-gen/bin/python"
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VBENCH_CACHE_DIR="$root/vbench-cache"
monitor=""
finish() {
    rc=$?
    if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; fi
    echo "$rc" > "$base/run.status"
    date -Iseconds
}
trap finish EXIT
stamp() {
    echo "$1" > "$base/run.status"
    echo "$(date -Iseconds) $1" | tee -a "$base/phases.tsv"
}
stamp preparing
"$py" "$base/prepare.py"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,nounits -l 5 >> "$base/output/gpu.csv" &
monitor=$!
"$py" -c 'import torch,torchvision,flash_attn,av;print(torch.cuda.get_device_name(),torch.cuda.device_count(),torch.__version__,torch.version.cuda,torchvision.__version__,flash_attn.__version__,av.__version__);assert torch.cuda.device_count()==1 and "4090" in torch.cuda.get_device_name()'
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
