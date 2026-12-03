#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $3 != -- ]]; then
  echo "usage: $0 OUTPUT_PREFIX KERNEL_REGEX -- COMMAND [ARGS...]" >&2
  exit 2
fi
output=$1
kernel_regex=$2
shift 3
mkdir -p "$(dirname -- "$output")"

# The executable brackets one measured invocation with cudaProfilerStart/Stop.
RAFT_PROFILE=1 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$output" "$@"
nsys stats --report cuda_gpu_kern_sum:base,cuda_api_sum --format csv \
  "$output.nsys-rep" > "$output-nsys.csv"

RAFT_PROFILE=1 ncu --profile-from-start off --kernel-name-base function \
  --kernel-name "regex:$kernel_regex" --launch-count 1 --clock-control none \
  --section SpeedOfLight --section LaunchStats --section MemoryWorkloadAnalysis \
  --section Occupancy --section SchedulerStats --export "$output" "$@"
report="$output.ncu-rep"
if [[ -f "$output.ncu-repz" ]]; then
  report="$output.ncu-repz"
fi
ncu --import "$report" --page raw --csv > "$output-ncu.csv"
