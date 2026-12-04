#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 ]]; then
  echo "usage: $0 RAFT_CHECKOUT CUVS_CHECKOUT CUTLASS_CHECKOUT CONDA_PREFIX OUTPUT_BINARY" >&2
  exit 2
fi
raft=$(realpath "$1")
cuvs=$(realpath "$2")
cutlass=$(realpath "$3")
prefix=$(realpath "$4")
output=$(realpath -m "$5")
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cuda=${CUDA_HOME:-/usr/local/cuda}
arch=${CUDA_ARCH:-sm_90}
options=()
libraries=(-L"$prefix/lib" -L"$cuda/lib64" -L"$cuda/lib")
if [[ -n ${BENCHMARK_CUDA_HOST_COMPILER:-} ]]; then
  options+=(-ccbin "$BENCHMARK_CUDA_HOST_COMPILER")
fi
if [[ "$(realpath "$cuda")" != "$prefix" ]]; then
  # RMM objects cross the prebuilt cuVS boundary. Use the environment's CCCL
  # definitions when nvcc comes from a separate toolkit.
  for target in "$prefix"/targets/*; do
    if [[ -d "$target/include/cccl" ]]; then
      options+=(-I"$target/include/cccl")
    fi
  done
fi
for target in "$cuda"/targets/*; do
  if [[ -d "$target/include" ]]; then
    options+=(-I"$target/include" -I"$target/include/cccl")
    libraries+=(-L"$target/lib")
  fi
done
mkdir -p "$(dirname -- "$output")"

"$cuda/bin/nvcc" -O3 -DNDEBUG -std=c++20 -arch="$arch" \
  --expt-extended-lambda --expt-relaxed-constexpr "${options[@]}" \
  -DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DCUDA_API_PER_THREAD_DEFAULT_STREAM \
  -DCUTLASS_NAMESPACE=cuvs_cutlass -DCUVS_CUTILE_ENABLED=0 \
  -I"$raft/cpp/include" -I"$cuvs/cpp/include" -I"$cuvs/cpp/src" \
  -I"$cutlass/include" -I"$prefix/include" \
  "$source_dir/training.cu" "$source_dir/training_distance.cu" \
  "$cuvs/cpp/src/cluster/kmeans_balanced_fit_float.cu" \
  "$cuvs/cpp/src/cluster/detail/minClusterDistanceCompute.cu" \
  -Xcompiler=-ffunction-sections -Xlinker=--gc-sections -Xlinker="-rpath-link=$prefix/lib" \
  "${libraries[@]}" -lcuvs -lrmm -lrapids_logger -lcublas -lcublasLt -lcurand -lcusolver -lcusparse \
  -o "$output"
