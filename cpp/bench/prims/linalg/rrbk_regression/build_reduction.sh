#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "usage: $0 RAFT_CHECKOUT CONDA_PREFIX OUTPUT_BINARY" >&2
  exit 2
fi
raft=$(realpath "$1")
prefix=$(realpath "$2")
output=$(realpath -m "$3")
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cuda=${CUDA_HOME:-/usr/local/cuda}
architecture=${CUDA_ARCH:-sm_90}
options=()
if [[ -n ${BENCHMARK_CUDA_HOST_COMPILER:-} ]]; then
  options+=(-ccbin "$BENCHMARK_CUDA_HOST_COMPILER")
fi
for target in "$cuda"/targets/*; do
  if [[ -d "$target/include" ]]; then
    options+=(-I"$target/include" -I"$target/include/cccl" -L"$target/lib")
  fi
done
mkdir -p "$(dirname -- "$output")"
"$cuda/bin/nvcc" -O3 -DNDEBUG -std=c++20 -arch="$architecture" \
  --expt-extended-lambda --expt-relaxed-constexpr \
  -DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DCUDA_API_PER_THREAD_DEFAULT_STREAM \
  -I"$raft/cpp/include" -I"$prefix/include" "${options[@]}" \
  "$source_dir/reduction.cu" -L"$prefix/lib" -Xlinker="-rpath-link=$prefix/lib" \
  -lrmm -lrapids_logger -o "$output"
