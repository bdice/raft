<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RAFT #3208 performance and numerical checks

The GB300 report includes heatmaps for all three grids, the independently measured FP32 and FP64 changes, and the numerical checks behind the current branch. [GB300 results and heatmaps](RESULTS.md#current-raft-branch-on-gb300) · [Independent measurements of proposals 2 and 3](RESULTS.md#independent-gb300-measurements-of-proposals-2-and-3)

The two reduction grids reproduce the shapes in the [kernel benchmark comment](https://github.com/NVIDIA/raft/pull/3208#issuecomment-6833069943). They call the RAFT detail API directly. The separate training grid calls the cuVS FP32 balanced k-means fit described in the [review](https://github.com/NVIDIA/raft/pull/3208#pullrequestreview-6097244639).

| Grid | Keys or clusters | Columns or features | Cases |
|---|---|---|---:|
| cuML reduction | 1, 2, 4, 8, 16, 32, 64, 128 | 1, 2, 4, 8, 16, 32, 64, 100 | 512 |
| cuVS reduction | 10, 100, 1,000, 10,000 | 1, 4, 16, 64, 128, 256, 1,024, 3,072 | 240 |
| Balanced training | 10, 100, 1,000, 10,000, 100,000 | 32, 128, 768, 1,536, 3,072 | 25 |

Both reduction grids use one million rows with float and double sums, uniform and Zipf-distributed keys, and weighted and unweighted inputs. The cuVS figure omits double at 3,072 columns. The harness uses seed 3208, independently drawn Zipf(1) keys, signed uniform inputs on [−1, 1), and weights on [0.5, 1.5). It warms up once and records 20 CUDA-event samples per case. A CUDA kernel writes an eviction buffer four times the device's L2 capacity before each start event. The CSV's `warmup_digest` and `last_timed_digest` describe the two endpoint outputs and are repeated across samples from one invocation. `compare --gate` checks those endpoints, requires both reduction arms to report hashes, and applies the timing threshold. Use the separate bytewise verification runs to establish reproducibility. The reduction binary's trailing `--verify` compares each timed output byte for byte with the warm-up outside the timing interval. Its `verify` mode performs five bytewise comparisons per selected case and compares against a long-double accumulation on inputs with skew, empty keys, and signed cancellation. It also checks an exact FP32 rounding boundary.

The review does not publish the training input generator, row count, or timing procedure. This harness uses one million uniform FP32 rows, seed 3208 and 20 iterations. After one warm-up, it measures five complete fit calls through CUDA stream synchronization. Runs interleave variants by case, rotate their order, and save each sample to CSV.

Running the training binary with a trailing `--verify` compares every centroid bit after each fit with the warm-up output. It also prints a 64-bit FNV-1a fingerprint of the final centroid array for independent builds. These checks run outside the timed fit.

Use `--verify --write-centroids FILE` to save the verified centroid matrix for component-wise comparison. The file contains the contiguous row-major FP32 data in native byte order.

## Build and measure

The upstream baseline used for the same-device performance gate is `b74966fbea46a48021b2fdcc36889f9a123aeaeb`. The reviewed PR head is `315cede844dbf2a152c265cb3857936ee5b912ef`. The older kernel benchmark compared `8b610d95b8792a540357455adf68b57a3ef9d193` against `510ff40d7df4350faf1f8b45ec62bbaa4c9b6e21`. The training driver builds cuVS's float fit from `99f8f00e66c7e1ee7bb4c92359a1c07bd9ecf562` and CUTLASS `v4.1.0` against each RAFT checkout. Both builds link a common adapter to the prebuilt cuVS L2 distance dispatcher. The adapter bounds-checks its 32-bit indexing. Use CUDA 13 and `libcuvs=27.02.00a38=cuda13_261130054949_99f8f00e` from `rapidsai-nightly`, with the matching CUDA development libraries.

```bash
# Run from this directory. Set these paths to your local checkouts and environment.
export CUDA_HOME="$CONDA_PREFIX" CUDA_ARCH=sm_103
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for variant in base pr candidate; do
    checkout="$checkout_parent/raft-$variant"
    bash build_reduction.sh "$checkout" "$CONDA_PREFIX" "./build/reduction-$variant"
    bash build_training.sh "$checkout" "$cuvs" "$cutlass" "$CONDA_PREFIX" "./build/bench-$variant"
done
python run.py run ./build timings.csv --variants base pr candidate
./build/reduction-candidate verify
python run.py compare timings.csv --candidate candidate --gate > gate.json
python plot_training.py training.png --timings timings.csv --gpu 'Colossus GB300' \
    --candidate candidate --include-reviewed --reference-gpu B100 --all-review-gpus --time-ratio \
    --agreement training-agreement.png
python plot_reduction.py timings.csv cuml.png --grid cuml --candidate candidate --gpu GB300
python plot_reduction.py timings.csv cuvs.png --grid cuvs --candidate candidate --gpu GB300
```

Set `CUDA_ARCH` to the device's actual compute capability, formatted for `nvcc`, and set `BENCHMARK_CUDA_HOST_COMPILER` if `nvcc` requires a specific host compiler. Compare time ratios per case against the same-device upstream baseline. A ratio over 1.10 fails the performance gate. Recheck borderline cases with fresh paired samples before accepting a change. Review ratios are historic speedups from different GPUs and appear alongside the new training results as context.

Keep `timings.csv.manifest.json` beside `timings.csv` to resume a run. The runner uses `nvidia-smi` to record the visible GPU inventory and driver, then records executable SHA-256 digests, selected runtime environment settings, and measurement settings. Use a new output path when any of these changes. Keep the linked dependencies pinned across runs. Historical CSVs without a manifest remain readable by `compare`. New CSVs keep `measured_digest` as a compatibility alias for `last_timed_digest`.

## FP64 input distributions

The published reduction grids generate FP64 matrix entries in `[-1, 1)` on a `2^-52` lattice. To measure how exact accumulators handle fully populated mantissas or a wider exponent range, invoke the reduction driver with `--fp64-input`. The seed, key distribution, weights and timing protocol are the same as in the grid runs.

```bash
./build/reduction-candidate double uniform unweighted 1000000 10000 4 20 3208 \
    --fp64-input full_mantissa --verify
```

`full_mantissa` samples all 52 fraction bits with sub-unit magnitudes. `mixed_power` and `wide_power` use the same fraction bits and sample exponents from −40 to 16 and −1000 to 1000, respectively. Compare these stress cases separately from the published grids. Use the default `lattice` input to reproduce the historical heatmaps.

## Profiling

Profile selected cases in a separate invocation with one measured repetition. The two profilers use CUDA profiler API markers to exclude initialization and warm-up. Choose the kernel regex after reading the Nsight Systems summary. Preserve raw reports separately from the unprofiled timing CSV.

```bash
bash profile.sh profiles/pr-double-10000x1 'rrbk_csr_reduce_kernel' -- \
    ./build/reduction-pr double uniform unweighted 1000000 10000 1 1 3208
bash profile.sh profiles/pr-training-10000x128 'rrbk_csr_reduce_kernel' -- \
    ./build/bench-pr 1000000 128 10000 20 3208 1
```
