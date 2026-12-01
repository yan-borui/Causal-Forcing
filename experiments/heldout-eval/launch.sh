#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash -n run.sh
nohup bash run.sh >> run.log 2>&1 </dev/null &
printf 'Submitted PID %d in %s\n' "$!" "$PWD"
