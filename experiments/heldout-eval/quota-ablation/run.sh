#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
reference=$(cd "${1:-$base/../heldout-eval}" && pwd)
root=$(cd "$reference/../.." && pwd)
if [[ ${2:-} != admitted ]]; then
    exec 7>>"$base/run.lock"
    flock -n 7 || { echo 'The ablation is already queued or running.'; exit 0; }
    [[ ! -f "$base/run.status" || $(<"$base/run.status") != 0 ]] || { echo 'The ablation already finished.'; exit 0; }
    printf '%s\n' "$$" > "$base/run.pid"
    echo queued > "$base/run.status"
    printf '%s queued\n' "$(date -Iseconds)" >> "$base/phases.tsv"
    exec "$HOME/.local/bin/with-gpu" bash "$base/run.sh" "$reference" admitted
fi
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VBENCH_CACHE_DIR="$root/vbench-cache"
py=${ABLATION_PYTHON:-$root/.venv-gen/bin/python}
monitor=""
finish() {
    rc=$?
    if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi
    echo "$rc" > "$base/run.status"
    printf '%s exit %s\n' "$(date -Iseconds)" "$rc" >> "$base/phases.tsv"
}
trap finish EXIT
stamp() {
    echo "$1" > "$base/run.status"
    printf '%s %s\n' "$(date -Iseconds)" "$1" | tee -a "$base/phases.tsv"
}
stamp admitted
mkdir -p "$base/output"
"$py" -c 'import torch,torchvision,flash_attn,av; d=torch.cuda.get_device_name(); print(d,torch.__version__,torchvision.__version__,torch.version.cuda,flash_attn.__version__,av.__version__); assert torch.cuda.device_count()==1 and "4090" in d'
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,nounits -l 5 >> "$base/output/gpu.csv" &
monitor=$!
cd "$reference/deep"
stamp generate
PYTHONPATH="$PWD" "$py" "$base/run_arm.py" generate "$reference" "$base"
cd "$reference"
for metric in subject quality motion; do
    stamp "score $metric"
    PYTHONPATH="$reference/quality-deps:$root/vendor/VBench" "$py" "$base/run_arm.py" "$metric" "$reference" "$base"
done
stamp scored
