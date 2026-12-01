#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} != locked ]]; then exec "$HOME/.local/bin/with-gpu" bash run.sh locked; fi
base=$PWD
root=$(cd ../.. && pwd)
q="$root/runs/quota-study-20261124"
py="$root/.venv-gen/bin/python"
export PYTHONUNBUFFERED=1 PATH="/usr/lib/wsl/lib:$PATH" VBENCH_CACHE_DIR="$root/vbench-cache"
monitor=""
trap 'rc=$?; if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; fi; echo "$rc" > "$base/status"' EXIT
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,nounits -l 5 >> gpu.csv &
monitor=$!
for seed in 1 2; do
    if [[ $seed == 2 && $(cat "$base/winners.json") == '[]' ]]; then break; fi
    folder="$root/runs/hybrid-study-seed$seed"
    mkdir -p "$folder"
    cd "$folder"
    if [[ ! -e hybrid.py ]]; then
        cp -r "$q/wan" .
        cp "$q"/{cache_probe.py,generate.py,quota_selection.py,evaluate_segments.py} .
        sed -i '/rank_scores, frame_info = probe.rank/i\                            probe.layer = self.probe_layer' wan/modules/causal_model.py
        sed -i 's/from quota_selection import QuotaProbe as CacheProbe/from hybrid import HybridProbe as CacheProbe/' generate.py
        for name in configs demo_utils model pipeline trainer utils wan_models assets quality-deps; do ln -s "$q/$name" .; done
        ln -s "$base/hybrid.py" .
    fi
    export PYTHONPATH="$PWD:$PWD/quality-deps:$root/vendor/VBench"
    echo "seed$seed generating" > "$base/status"
    "$py" "$base/generate_batch.py" "$seed"
    for metric in motion subject quality; do
        echo "seed$seed $metric" > "$base/status"
        "$py" evaluate_segments.py "$metric"
    done
    "$py" "$base/summary.py" "$seed"
done
