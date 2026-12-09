#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-smoke}
case "$mode" in
  smoke) steps=2; batch=2; ntrain=16; ntest=4 ;;
  pilot) steps=3000; batch=16; ntrain=50000; ntest=256 ;;
  full) steps=15000; batch=16; ntrain=50000; ntest=10000 ;;
  *) echo 'Usage: bash run.sh {smoke|pilot|full}' >&2; exit 2 ;;
esac
root="${HGN_OUTPUT:-$PWD/artifacts}/$mode"
mkdir -p "$root/runs"
export MPLCONFIGDIR="$root/mpl-cache"
device=${DEVICE:-cuda}
if [[ "$device" == cuda ]]; then
  python3 -c 'import torch; assert torch.cuda.device_count() >= 4, "Expected four visible CUDA GPUs"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
fi
IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
python3 spring.py "$root/data" --train "$ntrain" --test "$ntest"
pids=()
launch() {
  local gpu="$1" model="$2" solver="$3" seed="$4"
  CUDA_VISIBLE_DEVICES="${gpus[$gpu]}" python3 -u experiment.py --model "$model" --solver "$solver" \
    --seed "$seed" --steps "$steps" --device "$device" --batch "$batch" --eval-batch "$batch" \
    --data "$root/data" --out "$root/runs" >"$root/runs/$model-$solver-s$seed.log" 2>&1 &
  pids+=("$!")
}
finish_wave() {
  local failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  pids=()
  if (( failed )); then echo "Check logs in $root/runs" >&2; exit 1; fi
}
launch 0 own leapfrog 0
launch 1 own euler 0
launch 2 campus leapfrog 0
if [[ "$mode" == full ]]; then
  launch 3 own leapfrog 1
  finish_wave
  launch 0 own euler 1
  launch 1 own leapfrog 2
  launch 2 own euler 2
fi
finish_wave
python3 report.py "$root/runs"
