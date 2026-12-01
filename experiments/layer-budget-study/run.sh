#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} != --locked ]]; then
    exec "$HOME/.local/bin/with-gpu" bash run.sh --locked
fi
root=$(cd ../.. && pwd)
pilot="$root/runs/segment-pilot-20261124"
py="$root/.venv-gen/bin/python"
export PATH="/usr/lib/wsl/lib:$PATH"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
mkdir -p output wan_models
monitor=""
finish() {
    rc=$?
    if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; fi
    echo "$rc" > run.status
}
trap finish EXIT
if [[ ! -f pipeline/causal_inference.py ]]; then tar xzf "$root/runs/deep30-dspc/source.tar.gz"; fi
for file in evaluate_segments.py generate.py; do
    if [[ ! -f $file ]]; then cp "$pilot/$file" .; fi
done
for name in assets quality-deps; do
    if [[ ! -e $name ]]; then ln -s "$pilot/$name" "$name"; fi
done
if [[ ! -e wan_models/Wan2.1-T2V-1.3B ]]; then ln -s "$root/weights/Wan2.1-T2V-1.3B" wan_models/; fi
"$py" prepare.py
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,nounits -l 5 >> output/gpu.csv &
monitor=$!
export VBENCH_CACHE_DIR="$root/vbench-cache"
export PYTHONPATH="$PWD/quality-deps:$root/vendor/VBench${PYTHONPATH:+:$PYTHONPATH}"
"$py" -c 'import torch,torchvision,flash_attn;print(torch.cuda.get_device_name(),torch.cuda.device_count(),torch.__version__,torchvision.__version__,flash_attn.__version__)'
for stage in A B C; do
    if [[ $stage == C && ! -s winner.txt ]]; then break; fi
    export STUDY_OUT=output
    if [[ $stage == C ]]; then export STUDY_OUT=output/seed2; fi
    echo "$stage generating" > run.status
    "$py" run_stage.py "$stage"
    for metric in motion subject quality; do
        echo "$stage $metric" > run.status
        "$py" evaluate_segments.py "$metric"
    done
    "$py" effects.py "$stage"
done
