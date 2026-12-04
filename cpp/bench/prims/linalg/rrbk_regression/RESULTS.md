<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GB300 results for RAFT #3208

## Current RAFT branch on GB300

**757 of 777 cases met the 10% limit.** The branch uses the original RAFT reduction entry point and a pinned upstream control (`b74966fb`). The benchmark compares complete calls, including temporary allocations. Values above 1.10× exceed the limit. [Measured RAFT source](https://github.com/bdice/raft/commit/cb8b5813b56c8fddc8a3d20039f942790f350a20) · [Independent full-grid measurements of proposals 2 and 3](#independent-gb300-measurements-of-proposals-2-and-3)

| Parameter grid | Within 10% | Worst time / upstream | Heatmaps versus the published review |
|---|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round16-occ512-recheck-cuml.png) | 512/512 | 1.052× | [Ada, GB10 and GB300](results/gb300-2026-12-03/round16-occ512-recheck-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round16-occ512-recheck-cuvs.png) | 220/240 | 3.952× | [Ada, GB10 and GB300](results/gb300-2026-12-03/round16-occ512-recheck-cuvs-history.png) |
| [Balanced k-means fits](results/gb300-2026-12-03/round16-occ512-recheck-training.png) | 25/25 | 1.062× | [H100, B100 and GB300](results/gb300-2026-12-03/round16-occ512-recheck-training.png) |

The reviewed PR met the limit in 333/777 cases on GB300. The fork brought 424 previously failing cases within the limit. All 333 cases that passed on the reviewed PR also passed on the fork. The historical reduction grids used earlier revision pins on RTX 6000 Ada and GB10. [Published and measured gate counts](results/gb300-2026-12-03/round16-occ512-gate-overview.png)

The largest remaining slowdown was the weighted uniform FP32 cuVS case with 10,000 keys and 16 columns. The branch took 108.58 µs versus 27.47 µs upstream. All remaining misses used uniform cuVS labels. [All medians and sample counts](results/gb300-2026-12-03/round16-occ512-recheck-all-medians.csv) · [Reviewed PR and fork on the same GB300](results/gb300-2026-12-03/round16-occ512-recheck-cuvs-reviewed-focus.png)

At one million rows and 10,000 uniform keys, weighted FP32 reductions had the following medians. Times are in µs per complete call.

| Columns | Reviewed PR / upstream on GB300 | Current branch / upstream on GB300 |
|---:|---:|---:|
| 1 | 27.04 / 19.07 (1.418×) | 26.32 / 19.07 (1.380×) |
| 4 | 124.48 / 19.07 (6.527×) | 38.54 / 19.07 (2.021×) |
| 16 | 218.62 / 27.23 (8.028×) | 108.58 / 27.47 (3.952×) |
| 64 | 1016.29 / 74.34 (13.672×) | 269.22 / 75.06 (3.587×) |

For 10,000 clusters and 128 features, the review's H100 and B100 measurements implied 1.82× and 1.89× the baseline time. The reviewed PR reproduced at 1.71× on the GB300 (409.6 versus 239.5 ms). The branch measured 255.9 versus 240.9 ms. The review did not specify its row count or complete input generator. The GB300 training reproduction used one million rows, 20 iterations and seed 3208. [Published training review](https://github.com/NVIDIA/raft/pull/3208#pullrequestreview-6097244639) · [Published reduction grids](https://github.com/NVIDIA/raft/pull/3208#issuecomment-6833069943)

At one column, Nsight Compute measured the fork’s main kernel at 10.43 µs and upstream’s at 24.67 µs. The complete fork call also allocated scratch, initialized it and finalized the sums. At four columns, Systems recorded 20.55 µs in the main kernel and 26.05 µs with any kernel or memset active. At sixteen columns, the main kernel took 37.47 µs in Compute. The same sweep’s 10% budget for the entire call was 31.12 µs. [Full-sweep binaries, Systems timeline and Compute counters at 1, 4 and 16 columns](results/gb300-2026-12-03/nsight-round16-bounded-occupancy512-narrow.zip) · [Complete-call and per-stage heatmap](results/gb300-2026-12-03/round16-occ512-profile-stages.png) · [64-column profiles of this build](results/gb300-2026-12-03/nsight-round16-bounded-occupancy512.zip)

All 752 direct reductions matched on Ada and GB300. Five additional native calls per case returned byte-identical outputs. Each of the 25 GB300 fits repeated its centroid array across three calls. On the selected high-key-count 64-column FP32 shapes, unweighted sums are correctly rounded. For weighted inputs in the same dispatch region, certified values have absolute error below 0.901 times machine epsilon times the sum of absolute rounded products. Uncertified cells use exact exponent-bin replay. [83 native unit tests and per-case fingerprints](results/gb300-2026-12-03/round16-occ512-numerical-checks.zip) · [Numerical-error heatmap](results/gb300-2026-12-03/round16-c64-numerical-error.png) · [Per-word reference scores](results/gb300-2026-12-03/round16-bounded-numerical-error.zip) · [Extreme-input error](results/gb300-2026-12-03/round16-c64-extreme-norm.zip)

The 64-column FP32 path selects a replay schedule using the mean number of input rows per key. At 512 or more it reuses the sorted-key storage and assigns 512-row tiles to keys with at least 1,024 rows. Below that mean it uses the preceding chunked replay. Smaller light-key blocks and a device worklist were evaluated on the same data. [Five-way short-block comparison](results/gb300-2026-12-03/round16-c64-short-cta.csv) · [Seven-way GB300 replay comparison](results/gb300-2026-12-03/round16-c64-matched-replay.png)

At one million rows and 1,000 keys, the selected schedule requested 16,163,583 temporary bytes versus 44,167,679 for chunked replay. At 10,000 keys both requested 20,525,055 bytes. On the 1,000-key weighted Zipf stress inputs, the branch took 33.8% less time for sparse exponents and 25.6% less for wide exponents than chunked replay. Wide-exponent uniform input took 1.9% more time. Across the 16 focused shapes, all eight Zipf cases met the upstream limit. Uniform cases ranged from 3.08× to 7.16× upstream.

In a separate six-order comparison at 10,000 keys and 64 columns, the branch took 611.65 µs versus 598.66 µs upstream on wide-exponent Zipf, and 582.86 µs versus 599.12 µs on sparse-exponent Zipf. The branch stayed within 10% in every order on both. The preceding all-compact implementation had exceeded the limit in all six wide-exponent runs. [Focused performance heatmap](results/gb300-2026-12-03/round16-occ512-paired.png) · [Matched medians and per-order ranges](results/gb300-2026-12-03/round16-occ512-focused-medians.csv) · [CUDA sources, raw timings, bytewise comparisons and scratch requests](results/gb300-2026-12-03/round16-occ512-focused.zip)

The expanded 84-test RAFT reduction suite passed on GB300 and RTX 1000 Ada. It tests minimum-subnormal cancellation, rounding at a halfway point, canonical NaN and invalid labels at six key population sizes. Across all 240 seeded cuVS shapes, independent CPU comparisons checked 8,735,760 cells. They included every key and all columns in 96 shapes, and four predetermined columns in the other 144. The largest observed absolute error was 2.775 times machine epsilon times the sum of absolute rounded products. [Public-API boundary tests on both GPUs](results/gb300-2026-12-03/round16-occ512-unit84.zip) · [Numerical accuracy and coverage heatmap](results/gb300-2026-12-03/round16-bounded-cuvs-all240-accuracy.png) · [Seeded reference results](results/gb300-2026-12-03/round16-bounded-cuvs-all240-accuracy.csv)

CUDA graph inspection verified the actual dispatch on both sides of the cutoff. With 521,580 identical input rows, 1,018 declared keys selected compact replay and one additional empty key selected chunked replay. All 16 launches per GPU matched an independent CPU reference on Ada and GB300 using two CUDA translation units. Native single-translation-unit memcheck and synccheck reported zero errors on the weighted graph sequences for both schedules. [Per-phase graph results, native sanitizer logs and frozen headers](results/gb300-2026-12-03/round16-occ512-graph.zip)

The end-to-end fits repeated on each GPU. All ten comparable fits produced different centroid fingerprints between Ada and GB300. On the modular build, comparing whole arrays also ruled out centroid permutation as an explanation. At 2,048 shared training rows per fit, Ada's mean squared distance to the nearest centroid ranged from 0.1025% lower to 0.1774% higher than GB300's. A traced fit first diverged in cuVS distance-based assignment, before the subsequent RAFT reduction. [Current fit comparisons](results/gb300-2026-12-03/round16-occ512-cross-device-fits.zip) · [Centroid quality heatmap](results/gb300-2026-12-03/round16-bounded-centroid-quality.png) · [First differing assignments](#first-differing-cluster-assignments)

At 16 unweighted FP32 columns, a separate allocation-free control accumulated exact integer sums for the seeded inputs in shared memory. The best of eight layouts took 245.38 µs versus 35.46 µs upstream at 1,000 uniform keys. At 10,000 uniform keys it took 426.62 µs versus 27.26 µs upstream. A separate bulk integer scatter for weighted inputs at 10,000 keys took 42.00 µs against a 30.01 µs budget for the complete call. [Eight allocation-free layouts](results/gb300-2026-12-03/round16-c16-cluster-owner.zip) · [Bulk integer scatter, instruction counts and numerical controls](results/gb300-2026-12-03/round16-c16-bulk-integer-scatter.zip)

Four fresh, order-balanced rounds reran all 24 shapes initially above 1.06× upstream. 20 exceeded 1.10× in all four rounds and 0 crossed the threshold between rounds. Other cells retain their full-sweep samples. [Raw full-sweep timings](results/gb300-2026-12-03/round16-occ512-timings.csv.gz) · [Raw rerun timings](results/gb300-2026-12-03/round16-occ512-recheck-samples.csv.gz)

## Replay selection by rows per key

**755/777 cases met the 10% upstream limit.** Eligible 64-column FP32 reductions use compact replay at a mean of at least 512 rows per key and chunked replay below 512. The upstream control and the fork both use the original reduction entry point. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round16-occ512-medians.csv) · [All timings](results/gb300-2026-12-03/round16-occ512-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round16-occ512-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round16-occ512-cuml.png) | 512/512 | 0.720× | 1.052× | [Ada and GB10](results/gb300-2026-12-03/round16-occ512-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round16-occ512-cuvs.png) | 218/240 | 0.684× | 3.572× | [Ada and GB10](results/gb300-2026-12-03/round16-occ512-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-occ512-training.png) | 25/25 | 0.892× | 1.064× | [B100 and H100](results/gb300-2026-12-03/round16-occ512-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 64 columns. It took 266.8 µs versus 74.7 µs upstream.

### GB300 profiles for occupancy-selected replay

The Systems and Compute captures used the upstream and fork binaries from the occupancy-selected replay sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 64 | Upstream | 74.704 | 71.840 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 65.888 |
| 10,000 × 64 | Fork | 266.848 | 185.472 | `rrbk_csr_reduce_kernel` | 83.168 |
| 1,000 × 64 | Fork | 224.384 | 145.633 | `rrbk_csr_reduce_kernel` | 81.888 |
| 1,000 × 64 | Upstream | 77.424 | 73.216 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 70.720 |

For the 1,000-key, 64-column fork capture, the kernel and memset durations sum to 154.177 µs. Concurrent activity accounts for 8.544 µs of that sum. The table counts each occupied interval once.

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-occupancy512.zip)

### Matched GB300 profiles for one, four and sixteen columns

The two profilers captured the same binaries used in the full sweep. The independent CUDA-event medians include twenty cold-cache calls at one million weighted FP32 rows and 10,000 uniform keys.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 1 | Upstream | 20.080 | 23.104 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 24.672 |
| 10,000 × 1 | Fork | 25.920 | 13.984 | `rrbk_compact_add_paired` | 10.432 |
| 10,000 × 4 | Fork | 37.888 | 26.049 | `scatter` | 21.536 |
| 10,000 × 4 | Upstream | 19.072 | 15.104 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 14.944 |
| 10,000 × 16 | Upstream | 28.288 | 23.552 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 20.768 |
| 10,000 × 16 | Fork | 94.880 | 47.584 | `scatter` | 37.472 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-occupancy512-narrow.zip)

At one million rows and 1,000 keys, the selected schedule requested 16,163,583 temporary bytes versus 44,167,679 for chunked replay. At 10,000 keys both requested 20,525,055 bytes. On the 1,000-key weighted Zipf stress inputs, the branch took 33.8% less time for sparse exponents and 25.6% less for wide exponents than chunked replay. Wide-exponent uniform input took 1.9% more time. Across the 16 focused shapes, all eight Zipf cases met the upstream limit. Uniform cases ranged from 3.08× to 7.16× upstream.

In a separate six-order comparison at 10,000 keys and 64 columns, the branch took 611.65 µs versus 598.66 µs upstream on wide-exponent Zipf, and 582.86 µs versus 599.12 µs on sparse-exponent Zipf. The branch stayed within 10% in every order on both. The preceding all-compact implementation had exceeded the limit in all six wide-exponent runs. [Focused performance heatmap](results/gb300-2026-12-03/round16-occ512-paired.png) · [Matched medians and per-order ranges](results/gb300-2026-12-03/round16-occ512-focused-medians.csv) · [CUDA sources, raw timings, bytewise comparisons and scratch requests](results/gb300-2026-12-03/round16-occ512-focused.zip)

### Matched GB300 profiles for unweighted reductions at 16 and 64 columns

The two profilers captured the same binaries used in the full sweep. The independent CUDA-event medians include twenty cold-cache calls at one million unweighted FP32 rows and 10,000 uniform keys.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 16 | Upstream | 26.208 | 22.144 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 20.064 |
| 10,000 × 16 | Fork | 80.992 | 37.024 | `scatter` | 30.752 |
| 10,000 × 64 | Fork | 254.720 | 166.783 | `rrbk_csr_reduce_kernel` | 75.296 |
| 10,000 × 64 | Upstream | 73.632 | 71.264 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 64.992 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-occupancy512-unit.zip)

CUDA graph inspection verified the actual dispatch on both sides of the cutoff. With 521,580 identical input rows, 1,018 declared keys selected compact replay and one additional empty key selected chunked replay. All 16 launches per GPU matched an independent CPU reference on Ada and GB300 using two CUDA translation units. Native single-translation-unit memcheck and synccheck reported zero errors on the weighted graph sequences for both schedules. [Per-phase graph results, native sanitizer logs and frozen headers](results/gb300-2026-12-03/round16-occ512-graph.zip)

### Paired reruns and numerical checks

**757/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (24 cases). The other 753 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round16-occ512-recheck-cuml.png) | 512/512 | 1.052× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-occ512-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round16-occ512-recheck-cuvs.png) | 220/240 | 3.952× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-occ512-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-occ512-recheck-training.png) | 25/25 | 1.062× | [B100 and H100 and GB300](results/gb300-2026-12-03/round16-occ512-recheck-training.png) |

The largest remaining regression was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 108.58 µs on the fork and 27.47 µs upstream (3.952×). [All 777 medians](results/gb300-2026-12-03/round16-occ512-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round16-occ512-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round16-occ512-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 43.82 µs on the fork and 40.58 µs upstream (1.080×). At 1,000 keys and sixteen weighted columns it took 112.80 µs on the fork and 66.83 µs upstream (1.688×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round16-occ512-numerical-checks.zip)

## Compact FP32 replay with 512-row tiles

**753/777 cases met the 10% upstream limit.** One CTA handles each light key. Keys with at least 1,024 rows use 512-row replay tiles and share storage with the expired radix-key buffers. The primary reduction and its arithmetic certificate use the same implementation as the modular chunked fork. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round16-h1024-medians.csv) · [All timings](results/gb300-2026-12-03/round16-h1024-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round16-h1024-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round16-h1024-cuml.png) | 511/512 | 0.713× | 1.165× | [Ada and GB10](results/gb300-2026-12-03/round16-h1024-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round16-h1024-cuvs.png) | 218/240 | 0.688× | 4.949× | [Ada and GB10](results/gb300-2026-12-03/round16-h1024-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-h1024-training.png) | 24/25 | 0.900× | 1.131× | [B100 and H100](results/gb300-2026-12-03/round16-h1024-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 134.8 µs versus 27.2 µs upstream.

### GB300 profiles for 512-row heavy-key tiles

The Systems and Compute captures used the upstream and fork binaries from the 512-row heavy-key tiles sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 64 | Upstream | 74.544 | 72.896 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 65.920 |
| 10,000 × 64 | Fork | 264.944 | 171.905 | `rrbk_csr_reduce_kernel` | 81.792 |
| 1,000 × 64 | Fork | 235.520 | 147.553 | `rrbk_csr_reduce_kernel` | 81.824 |
| 1,000 × 64 | Upstream | 77.952 | 72.768 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 70.816 |

For the 10,000-key, 64-column fork capture, the kernel and memset durations sum to 181.281 µs. Concurrent activity accounts for 9.376 µs of that sum. The table counts each occupied interval once.

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-compact1-h1024t512.zip)

### Matched replay timing and numerical checks

At one million rows, the new replay used 16,163,583 bytes of temporary storage at 1,000 keys and 13,487,103 bytes at 10,000 keys. The preceding compact replay requested 17,042,432 and 14,365,952 bytes, respectively. The seven-way timing comparison showed lower medians for the new replay than for the modular chunked implementation in all eight seeded cases. [Workspace measurements and patch](results/gb300-2026-12-03/round16-c64-smaller-tiles.zip) · [Seven-way timing heatmap](results/gb300-2026-12-03/round16-c64-matched-replay.png)

Six fresh process-order permutations tested weighted Zipf inputs with 10,000 keys and 64 columns. On wide-exponent inputs, the 512-row tile build took 678.77 µs, the modular chunked fork took 651.06 µs and upstream took 598.66 µs. The tile build exceeded 1.10× upstream in all six rounds. On the sparse-exponent control, the corresponding medians were 577.65, 598.45 and 599.49 µs. All 24 deterministic arrays matched the independent CPU model. These two stress shapes are additional to the 777-shape review grid. [360 fresh timings and six paired ratios per input family](results/gb300-2026-12-03/round16-c64-wide-zipf-recheck.zip)

All 752 reduction fingerprints and all centroid fingerprints (25 on GB300, ten on Ada) matched the modular chunked fork on the same GPU. Both builds passed the 84-test RAFT reduction suite on both GPUs with six cancellation boundaries spanning 1,023–1,025 and 4,095–4,097 contributions per key. [83-test frozen sweep and reduction checks](results/gb300-2026-12-03/round16-h1024-numerical-checks.zip) · [Expanded 84-test suites on both GPUs](results/gb300-2026-12-03/round16-c64-tile-boundary-tests.zip) · [Centroid comparisons](results/gb300-2026-12-03/round16-h1024-cross-device-fits.zip) · [Sampled CPU reference across all cuVS shapes](results/gb300-2026-12-03/round16-bounded-cuvs-all240-accuracy.png)

### Thread count for infrequently occurring keys

A subsequent GB300 experiment kept the 256-thread heavy-key kernel and assigned either 64 or 128 threads to light keys when the mean input was at most 128 rows per key. Each variant used the same temporary storage and returned all reference output words in 192 independent model comparisons across the four deterministic arms. On wide-exponent weighted Zipf at 10,000 keys, the 64- and 128-thread variants took 1,290.34 and 1,001.70 µs, against 710.14 µs for the single 256-thread replay kernel and 598.69 µs for upstream. On sparse-exponent Zipf they took 1,242.50 and 919.78 µs, against 604.54 µs for the 256-thread kernel. Both smaller launch configurations were rejected. [Five timings for each of the 16 shapes](results/gb300-2026-12-03/round16-c64-short-cta.csv) · [Raw measurements, patches and output checks](results/gb300-2026-12-03/round16-c64-short-cta.zip)

### CUDA graph replay with changing inputs

One captured call per weighting mode reused the same pointers while the number of keys requiring exact replay changed from zero to one to all 1,000 and back to zero. The 512-row tile and worklist builds returned all 64,000 expected words at each phase on Ada and GB300. Native single-translation-unit memcheck and synccheck both reported zero errors for each build.

In separate native memcheck runs with two CUDA translation units, Compute Sanitizer reported 12 duplicate kernel-registration names in the modular chunked baseline, 12 in the 512-row tile build and 13 in the worklist build. Eleven names were common to all three. The two-translation-unit runs reported only registration diagnostics, and the ordinary device-linked graph executables returned the expected results. The archive includes the raw diagnostics and the per-symbol comparison. [Graph fixture, four clean instrumented runs and device-link controls](results/gb300-2026-12-03/round16-c64-changing-graph-marks.zip)

### Matched GB300 profiles for one, four and sixteen columns

The two profilers captured the same binaries used in the full sweep. The independent CUDA-event medians include twenty cold-cache calls at one million weighted FP32 rows and 10,000 uniform keys.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 1 | Upstream | 19.040 | 23.104 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 23.776 |
| 10,000 × 1 | Fork | 24.448 | 14.624 | `rrbk_compact_add_paired` | 10.016 |
| 10,000 × 4 | Fork | 37.840 | 25.792 | `scatter` | 22.176 |
| 10,000 × 4 | Upstream | 19.072 | 14.944 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 15.200 |
| 10,000 × 16 | Upstream | 27.232 | 22.912 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 20.608 |
| 10,000 × 16 | Fork | 134.784 | 47.296 | `scatter` | 36.992 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-compact1-h1024t512-narrow.zip) · [Complete-call and per-stage heatmap](results/gb300-2026-12-03/round16-h1024-profile-stages.png)

### Paired reruns and numerical checks

**757/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (27 cases). The other 750 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round16-h1024-recheck-cuml.png) | 512/512 | 1.059× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-h1024-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round16-h1024-recheck-cuvs.png) | 220/240 | 4.290× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-h1024-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-h1024-recheck-training.png) | 25/25 | 1.059× | [B100 and H100 and GB300](results/gb300-2026-12-03/round16-h1024-recheck-training.png) |

The largest remaining regression was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 112.43 µs on the fork and 26.21 µs upstream (4.290×). [All 777 medians](results/gb300-2026-12-03/round16-h1024-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round16-h1024-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round16-h1024-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 43.41 µs on the fork and 39.55 µs upstream (1.097×). At 1,000 keys and sixteen weighted columns it took 112.93 µs on the fork and 66.18 µs upstream (1.706×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round16-h1024-numerical-checks.zip)

## Compact FP32 replay with one light key per block

**754/777 cases met the 10% upstream limit.** This RAFT alternative uses one block per light key and 1,024-row tiles for keys with at least 4,096 rows. The eight changed 64-column FP32 reductions use the same numerical acceptance and exact replay as the branch. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round16-compact1-medians.csv) · [All timings](results/gb300-2026-12-03/round16-compact1-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round16-compact1-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round16-compact1-cuml.png) | 511/512 | 0.714× | 4.149× | [Ada and GB10](results/gb300-2026-12-03/round16-compact1-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round16-compact1-cuvs.png) | 218/240 | 0.689× | 5.086× | [Ada and GB10](results/gb300-2026-12-03/round16-compact1-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-compact1-training.png) | 25/25 | 0.904× | 1.061× | [B100 and H100](results/gb300-2026-12-03/round16-compact1-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 138.7 µs versus 27.3 µs upstream.

### Numerical equivalence of the replay schedules

All 752 direct reductions in the full GB300 sweep had the same output fingerprints as the modular chunked build. All 25 full fits repeated on GB300, and all ten comparable centroid fingerprints on each GPU matched the chunked build on that device. The public CUDA test and both Compute Sanitizer diagnostics passed with the one-key replay build. [Cross-device reduction checks](results/gb300-2026-12-03/round16-compact1-numerical-checks.zip) · [Centroid comparisons](results/gb300-2026-12-03/round16-compact1-cross-device-fits.zip) · [Instrumented cancellation test](results/gb300-2026-12-03/round16-c64-sanitizer.zip)

### GB300 profiles for compact 64-column FP32 reductions

The Systems and Compute captures used the upstream and fork binaries from the compact FP32 sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 64 | Upstream | 74.336 | 72.065 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 66.240 |
| 10,000 × 64 | Fork | 241.216 | 174.912 | `rrbk_csr_reduce_kernel` | 83.520 |
| 1,000 × 64 | Fork | 187.232 | 145.473 | `rrbk_csr_reduce_kernel` | 81.440 |
| 1,000 × 64 | Upstream | 77.968 | 72.961 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 70.976 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-compact1.zip)

### Paired reruns and numerical checks

**757/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (26 cases). The other 751 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round16-compact1-recheck-cuml.png) | 512/512 | 1.058× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-compact1-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round16-compact1-recheck-cuvs.png) | 220/240 | 4.359× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-compact1-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-compact1-recheck-training.png) | 25/25 | 1.064× | [B100 and H100 and GB300](results/gb300-2026-12-03/round16-compact1-recheck-training.png) |

The largest remaining regression was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 118.78 µs on the fork and 27.25 µs upstream (4.359×). [All 777 medians](results/gb300-2026-12-03/round16-compact1-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round16-compact1-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round16-compact1-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 41.57 µs on the fork and 39.55 µs upstream (1.051×). At 1,000 keys and sixteen weighted columns it took 111.62 µs on the fork and 66.18 µs upstream (1.687×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round16-compact1-numerical-checks.zip)

## Bounded weighted and exact unweighted FP32 reductions

At 64 columns and 1,000 or 10,000 keys, all eight GB300 output arrays matched the independent CPU model. The four unweighted arrays were correctly rounded. The four weighted arrays had a maximum absolute error of 0.4992 times FP32 epsilon times the sum of absolute rounded products. In a separate overflow and cancellation audit, the implementation corrected all 153 nonfinite-class errors seen with the earlier floating-point fold. It reproduced the minimum subnormal and rounded a value just above a midpoint correctly. [Numerical contracts, source and adverse tests](results/gb300-2026-12-03/round16-bounded-reviewed-adversarial.zip) · [Reproducible RAFT source patch](results/gb300-2026-12-03/round16-bounded-reviewed.patch.gz)

An independent FP64 study targeted the 10,000-key, 16-column reduction with the largest seeded scaled error. Four-shard streaming matched the exact CPU sum of rounded products on all eight million-row test inputs. It scanned the full label array for each of 5,000 repair groups on the mixed- and wide-exponent inputs. On Ada, that made it 59–65% slower than the historical modular control on those four off-lattice cases. The archive identifies the single linkage declaration that differs between the historical module and the branch. [1,280 GB300 timings, 48 Ada timings and integer oracle](results/gb300-2026-12-03/fp64-c16-high-key-evidence.zip)

Eight additional GB300 inputs tested rare large values and a wide exponent range. The chunked bounded FP32 repair took 584.29 µs for 1,000 uniform keys with wide exponents versus 77.41 µs upstream. With Zipf keys at the same size it took 658.08 µs versus 768.22 µs upstream. Assigning eight keys to one block reduced scratch but raised the latter time to 74.42 ms. All four bounded or correctly rounded implementations matched their respective CPU models on all eight shapes. The largest scaled error was 0.4992. [Broad-input timing heatmap](results/gb300-2026-12-03/round16-c64-broad-inputs.png) · [Raw timings, oracle and sources](results/gb300-2026-12-03/round16-c64-broad-inputs.zip)

**757/777 cases met the 10% upstream limit.** This build preserves correctly rounded unweighted results and bounds the weighted FP32 error on the selected 64-column shapes. Cells outside the bounds are recomputed from their original rounded products. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round16-bounded-medians.csv) · [All timings](results/gb300-2026-12-03/round16-bounded-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round16-bounded-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round16-bounded-cuml.png) | 512/512 | 0.727× | 1.085× | [Ada and GB10](results/gb300-2026-12-03/round16-bounded-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round16-bounded-cuvs.png) | 220/240 | 0.690× | 4.836× | [Ada and GB10](results/gb300-2026-12-03/round16-bounded-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-bounded-training.png) | 25/25 | 0.901× | 1.063× | [B100 and H100](results/gb300-2026-12-03/round16-bounded-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 129.3 µs versus 26.7 µs upstream.

### GB300 profiles for bounded-error 64-column FP32 reductions

The Systems and Compute captures used the upstream and fork binaries from the bounded-error FP32 sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 64 | Upstream | 75.360 | 72.865 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 65.568 |
| 10,000 × 64 | Fork | 284.208 | 183.490 | `rrbk_csr_reduce_kernel` | 83.168 |
| 1,000 × 64 | Fork | 251.008 | 148.384 | `rrbk_csr_reduce_kernel` | 82.176 |
| 1,000 × 64 | Upstream | 78.464 | 73.792 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 70.464 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-reviewed.zip)

### Smaller replay tiles and an unordered row index

Reducing the heavy-key threshold from 4,096 to 1,024 rows and its tile length from 1,024 to 512 rows reduced serial work on skewed inputs. At 1,000 keys, wide-exponent weighted Zipf took 595.6 µs, versus 1,146.0 µs for the previous one-light-key implementation. At 10,000 keys the same comparison was 701.5 versus 1,189.2 µs. The smaller tiles increased two seeded weighted Zipf medians by approximately 11% relative to the previous one-light-key build. Each allocation was 878,849 bytes smaller. The numerical checks covered every cell of 48 candidate and deterministic-control arrays. [Paired heatmap](results/gb300-2026-12-03/round16-c64-smaller-tiles.png) · [Raw timings, actual workspace requests, boundary tests and patch](results/gb300-2026-12-03/round16-c64-smaller-tiles.zip)

The bounded sums and exact replay combine integers, so the row index can change order without changing the output. An alternative assigned per-key ranks with warp-aggregated atomic counters. At 10,000 uniform keys the two seeded medians improved by 7–8% relative to the modular chunked build. At 10,000 Zipf keys those medians increased by 13–17%. Across eight seeded and eight stress shapes, seven exceeded their deterministic control by more than 10%. The stress comparison used the original flat chunked implementation. All eight seeded fingerprints and every cell of the eight broad-input outputs matched the CPU model. [Row-index implementation, matched timing and numerical evidence](results/gb300-2026-12-03/round16-c64-ticket-comparison.zip)

### Matched comparison of seven 64-column implementations

A seven-arm GB300 run included the modular fork at `90f28e4a`, its earlier flat prototype, pinned upstream and four experimental builds. Three process-order rotations collected 1,008 cold timings across eight seeded shapes and eight wide- or sparse-exponent stress shapes. All 288 output arrays from the six deterministic arms matched the independent numerical model. [Seven-arm heatmap](results/gb300-2026-12-03/round16-c64-matched-replay.png) · [All medians, timings, model checks and source archives](results/gb300-2026-12-03/round16-c64-matched-replay.zip)

The version using 512-row heavy-key tiles took 79.0–95.9% of the modular fork’s time on all eight seeded shapes. On wide-exponent Zipf at 10,000 keys it took 720.1 µs, or 1.081× the modular fork and 1.203× upstream. The three round ratios against the modular fork ranged from 1.035× to 1.130×. At 1,000 keys it took 674.0 µs on the same distribution, or 0.755× the modular fork.

Another build put only the marked chunks in a device worklist and reused the expired radix-key buffer for the list. It preserved the exact chunk boundaries and matched the CPU reference on every checked output. The list improved both seeded uniform 10,000-key medians in its own four-round trial. In the seven-arm comparison, broad Zipf took 1.27–1.46× the modular fork’s time. [Worklist patch, numerical checks and separate seeded and broad timings](results/gb300-2026-12-03/round16-replay-worklist.zip)

### Numerical accuracy across the entire cuVS grid

The modular chunked build was checked against exact CPU sums of individually rounded products at every key in all 240 cuVS shapes. The checks cover every output cell in 96 shapes. In the other 144 shapes, they cover four columns per key, including the first and last. Together they score 8,735,760 output cells. The largest observed absolute error divided by machine epsilon times the sum of absolute rounded products was 2.775, on weighted Zipf FP64 with 10,000 keys and 16 columns.

For the 176 shapes added in the second check, the public API returned byte-identical arrays over three calls. The CPU comparison covered 1,255,760 cells. The maximum scaled error was 2.0723 for FP64 and 1.8285 for FP32. The numerical archive includes the sampled output words and two independent controls. [Error heatmap for the additional shapes](results/gb300-2026-12-03/round16-bounded-cuvs-sampled-error.png) · [Per-shape errors and selected columns](results/gb300-2026-12-03/round16-bounded-cuvs-sampled-error.csv) · [Public-API harness, CPU oracles and reproducible results](results/gb300-2026-12-03/round16-bounded-cuvs-sampled-accuracy.zip)

[All 240 cuVS shapes with coverage markers](results/gb300-2026-12-03/round16-bounded-cuvs-all240-accuracy.png) · [Full coverage table](results/gb300-2026-12-03/round16-bounded-cuvs-all240-accuracy.csv) · [Rebuild the combined heatmap](results/gb300-2026-12-03/round16-bounded-cuvs-all240-accuracy.zip)

### Allocation-free 16-column FP32 reduction

A cluster of four or eight CTAs owned each output key band. Each CTA scanned a disjoint portion of the labels, accumulated selected rows in local shared memory, and folded integer partial sums across the cluster. Eight layouts varied the keys per band and CTA count. The control accepts the seeded unweighted FP32 lattice. A general-purpose dispatch would also need to detect and handle inputs outside that lattice. All deterministic results matched the correctly rounded CPU fingerprint. Three rotated process orders supplied 21 cold samples per layout and shape. Times are in µs.

| Keys | Labels | Upstream | Modular chunked fork | Fastest keys per band × CTAs | Allocation-free | Time / upstream |
|---:|---|---:|---:|---|---:|---:|
| 1,000 | uniform | 35.46 | 48.10 | 16x8 | 245.38 | 6.92× |
| 1,000 | zipf | 371.33 | 100.19 | 16x8 | 1757.86 | 4.73× |
| 10,000 | uniform | 27.26 | 117.06 | 128x8 | 426.62 | 15.65× |

[All 630 cold timings, launch code, numerical references and binary hashes](results/gb300-2026-12-03/round16-c16-cluster-owner.zip)

### Matched GB300 profiles for one, four and sixteen columns

The two profilers captured the same binaries used in the full sweep. The independent CUDA-event medians include twenty cold-cache calls at one million weighted FP32 rows and 10,000 uniform keys.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 1 | Upstream | 18.976 | 23.648 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 23.680 |
| 10,000 × 1 | Fork | 26.224 | 14.496 | `rrbk_compact_add_paired` | 10.304 |
| 10,000 × 4 | Fork | 37.952 | 26.208 | `scatter` | 21.472 |
| 10,000 × 4 | Upstream | 19.360 | 14.976 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 15.104 |
| 10,000 × 16 | Upstream | 27.264 | 22.752 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 20.768 |
| 10,000 × 16 | Fork | 112.384 | 47.937 | `scatter` | 38.176 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round16-bounded-reviewed-narrow.zip)

### Paired reruns and numerical checks

**757/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (23 cases). The other 754 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round16-bounded-recheck-cuml.png) | 512/512 | 1.054× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-bounded-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round16-bounded-recheck-cuvs.png) | 220/240 | 3.925× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round16-bounded-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round16-bounded-recheck-training.png) | 25/25 | 1.069× | [B100 and H100 and GB300](results/gb300-2026-12-03/round16-bounded-recheck-training.png) |

The largest remaining regression was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 107.02 µs on the fork and 27.26 µs upstream (3.925×). [All 777 medians](results/gb300-2026-12-03/round16-bounded-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round16-bounded-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round16-bounded-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 41.73 µs on the fork and 39.55 µs upstream (1.055×). At 1,000 keys and sixteen weighted columns it took 111.81 µs on the fork and 66.18 µs upstream (1.690×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round16-bounded-numerical-checks.zip)

## Results against the 10% limit

The combined FP32 and FP64 work met the limit on **756/777** GB300 cases through the original RAFT entry point. A second build with correctly rounded FP32 accumulation on the selected 64-column shapes met it on **756/777**. Each case uses a pinned upstream control at NVIDIA/raft `b74966fb`. Times above 1.10× exceed the limit. The reviewed PR is `315cede8`. [Independent full-grid measurements of proposals 2 and 3](#independent-gb300-measurements-of-proposals-2-and-3)

| Grid | Combined branch, within 10% | Worst ratio | With certified FP32 C64, within 10% | Worst ratio |
|---|---:|---:|---:|---:|
| cuML reductions | [512/512](results/gb300-2026-12-03/round15-combined-recheck-cuml.png) | 1.057× | [512/512](results/gb300-2026-12-03/round15-certified-recheck-cuml.png) | 1.055× |
| cuVS reductions | [219/240](results/gb300-2026-12-03/round15-combined-recheck-cuvs.png) | 3.621× | [219/240](results/gb300-2026-12-03/round15-certified-recheck-cuvs.png) | 6.897× |
| Balanced k-means fits | [25/25](results/gb300-2026-12-03/round15-combined-recheck-training.png) | 1.051× | [25/25](results/gb300-2026-12-03/round15-certified-recheck-training.png) | 1.056× |

At 10,000 uniform keys and one million weighted FP32 rows, the same-GB300 comparison isolates the effect of the fork changes. Each entry gives the implementation and paired upstream medians, followed by their ratio.

| Columns | Reviewed PR / upstream | Combined branch / upstream | Certified build / upstream |
|---:|---:|---:|---:|
| 1 | 27.04 / 19.07 µs (1.42×) | 25.89 / 19.07 µs (1.36×) | 24.74 / 19.07 µs (1.30×) |
| 4 | 124.48 / 19.07 µs (6.53×) | 38.14 / 19.07 µs (2.00×) | 36.72 / 19.07 µs (1.93×) |
| 16 | 218.62 / 27.23 µs (8.03×) | 88.78 / 27.26 µs (3.26×) | 106.13 / 27.26 µs (3.89×) |
| 64 | 1016.29 / 74.34 µs (13.67×) | 223.46 / 74.37 µs (3.00×) | 472.66 / 74.34 µs (6.36×) |

The largest published training slowdown was at 10,000 clusters and 128 features. The review reported baseline/PR speedups of 0.55 on H100 and 0.53 on B100, equivalent to 1.82× and 1.89× the baseline time. On GB300 the reviewed PR took 409.6 ms versus 239.5 ms upstream (1.71×). The combined build took 255.8 ms versus 243.4 ms (1.05×). [Training review](https://github.com/NVIDIA/raft/pull/3208#pullrequestreview-6097244639) · [Training heatmap](results/gb300-2026-12-03/round15-combined-recheck-training.png)

The unweighted FP64 reduction at 1,000 keys and four columns measured 43.66 / 39.60 µs (1.10×) on the combined build. At 1,000 keys and sixteen weighted columns, the same build measured 112.96 / 66.18 µs (1.71×). All four changed sixteen-column FP64 fingerprints matched the independent rounded-product oracle. [Matched Nsight Systems and Compute profiles](results/gb300-2026-12-03/nsight-round15-fp64.zip) · [38-family FP64 study](results/gb300-2026-12-03/fp64-c16-cutoff-g2-evidence.zip)

The one-column FP32 kernel ran faster than the upstream kernel. Allocation and additional GPU work left the complete call above the threshold. At four columns the deterministic scatter took 20.48 µs in Systems. Scratch initialization and finalization added 2.59 and 2.94 µs. At sixteen columns the deterministic scatter alone exceeded the 29.99 µs budget for the complete call. [Four-column captures](#matched-round-13-narrow-profiles) · [One- and sixteen-column captures](results/gb300-2026-12-03/nsight-round14-rdc-misses.zip) · [Reviewed and optimized GB300 heatmaps](results/gb300-2026-12-03/round15-combined-recheck-cuvs-reviewed-focus.png)

Both builds reproduced all 752 reduction fingerprints on GB300 and Ada and all 25 centroid arrays over repeated GB300 fits. On four deliberately difficult FP32 C64 inputs the faster fold had 153 nonfinite-class disagreements and lost a subnormal after cancellation. The certified build matched every one of the 1,408,000 reference words on both GPUs. Its full-grid build, patch and timings are available for review. [Standalone RAFT patch](results/gb300-2026-12-03/round15-certified-c64.patch.gz) · [Matched adverse-input fixtures](results/gb300-2026-12-03/round15-certified-c64-adversarial.zip) · [64-column Nsight captures](results/gb300-2026-12-03/nsight-round15-certified-c64.zip) · [FP32 accumulation experiments](results/gb300-2026-12-03/round15-c64-numerical-checks.zip) · [Experiments routing keys by population](results/gb300-2026-12-03/round15-c64-key-count-routing.zip) · [Raw pilot timings and sources](results/gb300-2026-12-03/round15-certified-reduction-pilots.zip)

Four counterbalanced rounds compared five correctly rounded C64 alternatives on eight shapes. At 10,000 uniform keys and 64 weighted columns, compensated warp reduction took 380.83 µs, fixed-point warp reduction took 406.18 µs, and the certified gather took 498.34 µs. Upstream took 74.34 µs. [Counterbalanced heatmap](results/gb300-2026-12-03/round15-c64-counterbalanced.png) · [2,240 timings and executable identities](results/gb300-2026-12-03/round15-c64-counterbalanced.zip)

A further weighted C64 experiment bounded the error by 0.901 times FP32 machine epsilon times the sum of absolute rounded products. Adding an exact unweighted path preserved all eight independent model fingerprints. A version with one block screening eight keys cut temporary memory at 1,000 keys from 44.17 MB to 16.16 MB. For weighted uniform labels there, the complete call took 244.02 µs versus 272.51 µs for the chunked repair and 76.42 µs upstream. [Weighted error bound and timing](results/gb300-2026-12-03/round15-c64-bounded-weighted.zip) · [Unweighted extension](results/gb300-2026-12-03/round16-c64-bounded-pilot.zip) · [Measured peak allocation and per-key replay timings](results/gb300-2026-12-03/round16-c64-key-replay.zip)

Across all 512 seeded cuML shapes, the largest absolute error divided by machine epsilon times the sum of absolute rounded products was 0.317. Across the 64 high-key-count cuVS reference shapes it was 2.775 for the combined implementation and 2.775 for the certified C64 variant. The highest value in both builds was a weighted FP64 reduction with Zipf labels at 10,000 keys and 16 columns. [64-column numerical-error heatmap](results/gb300-2026-12-03/round15-c64-numerical-error.png) · [Per-shape error and full-output fingerprints](results/gb300-2026-12-03/round15-seeded-numerical-accuracy.zip)

The historical reduction heatmaps include the reported Ada and GB10 measurements. The training heatmaps include the B100 and H100 review. The balanced-training review did not publish its complete input generator or row count. The GB300 reproduction uses one million rows, seed 3208 and twenty fit iterations. [cuML historical comparison](results/gb300-2026-12-03/round15-combined-recheck-cuml-history.png) · [cuVS historical comparison](results/gb300-2026-12-03/round15-combined-recheck-cuvs-history.png) · [Training historical comparison](results/gb300-2026-12-03/round15-combined-recheck-training.png)

## Certified 64-column FP32 alternative

**755/777 cases met the 10% upstream limit.** This build adds a correctly rounded 64-column FP32 reduction to the combined source. It sums products on an exact integer lattice and replays exceptional cells with exponent bins. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round15-certified-medians.csv) · [All timings](results/gb300-2026-12-03/round15-certified-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round15-certified-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round15-certified-cuml.png) | 512/512 | 0.714× | 1.055× | [Ada and GB10](results/gb300-2026-12-03/round15-certified-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round15-certified-cuvs.png) | 218/240 | 0.704× | 6.700× | [Ada and GB10](results/gb300-2026-12-03/round15-certified-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-certified-training.png) | 25/25 | 0.914× | 1.071× | [B100 and H100](results/gb300-2026-12-03/round15-certified-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 1,000 keys and 64 columns. It took 525.7 µs versus 78.5 µs upstream.

### GB300 profiles for correctly rounded 64-column FP32 reductions

At 64 columns the alternative matched the exact sum of rounded FP32 products on all 1,408,000 extreme-input output words on both Ada and GB300. The tests cover cancellation leaving a subnormal, a rounding midpoint and finite terms that overflow an intermediate FP32 sum. The same source passed all 83 native unit tests. All 752 reduction fingerprints agreed between devices, and all 25 training centroid arrays repeated across three GB300 fits. [Applicable RAFT patch](results/gb300-2026-12-03/round15-certified-c64.patch.gz) · [Adversarial inputs and outputs](results/gb300-2026-12-03/round15-certified-c64-adversarial.zip) · [Full-grid numerical verification](results/gb300-2026-12-03/round15-certified-numerical-checks.zip)

The Systems and Compute captures used the upstream and fork binaries from the certified FP32 sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 64 | Upstream | 74.864 | 72.192 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 65.888 |
| 10,000 × 64 | Fork | 497.024 | 380.001 | `fold` | 281.024 |
| 1,000 × 64 | Fork | 525.696 | 390.082 | `fold` | 270.880 |
| 1,000 × 64 | Upstream | 78.464 | 73.089 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 70.208 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round15-certified-c64.zip)

### Paired reruns and numerical checks

**756/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (24 cases). The other 753 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round15-certified-recheck-cuml.png) | 512/512 | 1.055× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-certified-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round15-certified-recheck-cuvs.png) | 219/240 | 6.897× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-certified-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-certified-recheck-training.png) | 25/25 | 1.056× | [B100 and H100 and GB300](results/gb300-2026-12-03/round15-certified-recheck-training.png) |

The largest remaining regression was the weighted uniform FP32 reduction at 1,000 keys and 64 columns. It took 527.52 µs on the fork and 76.48 µs upstream (6.897×). [All 777 medians](results/gb300-2026-12-03/round15-certified-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round15-certified-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round15-certified-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 42.18 µs on the fork and 39.55 µs upstream (1.066×). At 1,000 keys and sixteen weighted columns it took 111.44 µs on the fork and 66.18 µs upstream (1.684×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round15-certified-numerical-checks.zip)

## Combined narrow and sixteen-column FP64 changes

**756/777 cases met the 10% upstream limit.** This build combines the unweighted narrow launch change and the indexed sixteen-column FP64 reduction. It uses the original allocator-backed API for each timing. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round15-combined-medians.csv) · [All timings](results/gb300-2026-12-03/round15-combined-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round15-combined-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round15-combined-cuml.png) | 512/512 | 0.721× | 1.057× | [Ada and GB10](results/gb300-2026-12-03/round15-combined-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round15-combined-cuvs.png) | 219/240 | 0.698× | 9.267× | [Ada and GB10](results/gb300-2026-12-03/round15-combined-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-combined-training.png) | 25/25 | 0.909× | 1.051× | [B100 and H100](results/gb300-2026-12-03/round15-combined-training.png) |

The largest slowdown was the weighted uniform FP64 reduction at 1,000 keys and 4 columns. It took 233.7 µs versus 25.2 µs upstream.

On the 1,000-key, four-column weighted FP64 case the two isolated builds measured 44.43 and 46.32 µs. In this combined sweep the first 18 samples ranged from 205.63 to 757.31 µs and the last two measured 46.30 and 44.45 µs. The four paired reruns below independently remeasure this shape.

### GB300 profiles for the revised FP64 reductions

The Systems and Compute captures used the upstream and fork binaries from the combined narrow-launch and indexed-accumulator sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels. Four-column calls are unweighted and sixteen-column calls are weighted.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 1,000 × 16 | Upstream | 67.168 | 63.041 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 59.424 |
| 1,000 × 16 | Fork | 112.688 | 103.553 | `scatter_selected` | 86.240 |
| 1,000 × 4 | Fork | 43.936 | 29.472 | `scatter` | 26.944 |
| 1,000 × 4 | Upstream | 40.560 | 36.800 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 36.832 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round15-fp64.zip)

The combined compiled source passed all 83 GB300 tests. All 752 reduction fingerprints matched on the GB300 and Ada, and all 25 GB300 training configurations repeated bit for bit. [Combined build verification](results/gb300-2026-12-03/round15-combined-numerical-checks.zip)

Three experimental FP32 accumulators retained the 64-column CSR kernel's existing warp layout and added exact replay. All three passed cancellation, near-midpoint, overflow and nonfinite fixtures on both GPUs. For one million weighted uniform rows and 10,000 keys, the integer and compensated variants measured 358.94 and 370.29 µs in their matched trial. The preceding fork took 224.00 µs and upstream took 74.34 µs. [GPU measurements, source and CPU-reference comparisons](results/gb300-2026-12-03/round15-c64-numerical-checks.zip)

### Paired reruns and numerical checks

**756/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (24 cases). The other 753 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round15-combined-recheck-cuml.png) | 512/512 | 1.057× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-combined-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round15-combined-recheck-cuvs.png) | 219/240 | 3.621× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-combined-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-combined-recheck-training.png) | 25/25 | 1.051× | [B100 and H100 and GB300](results/gb300-2026-12-03/round15-combined-recheck-training.png) |

The largest remaining regression was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 97.09 µs on the fork and 26.82 µs upstream (3.621×). [All 777 medians](results/gb300-2026-12-03/round15-combined-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round15-combined-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round15-combined-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 43.66 µs on the fork and 39.60 µs upstream (1.103×). At 1,000 keys and sixteen weighted columns it took 112.96 µs on the fork and 66.18 µs upstream (1.707×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round15-combined-numerical-checks.zip)

## Indexed FP64 reduction at sixteen columns

**755/777 cases met the 10% upstream limit.** This isolated implementation uses a sampled exponent interval for large reductions. It checks the exponent of every term and replays exceptions with exact arithmetic. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round15-indexed-medians.csv) · [All timings](results/gb300-2026-12-03/round15-indexed-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round15-indexed-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round15-indexed-cuml.png) | 512/512 | 0.722× | 1.085× | [Ada and GB10](results/gb300-2026-12-03/round15-indexed-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round15-indexed-cuvs.png) | 219/240 | 0.680× | 4.363× | [Ada and GB10](results/gb300-2026-12-03/round15-indexed-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-indexed-training.png) | 24/25 | 0.931× | 1.169× | [B100 and H100](results/gb300-2026-12-03/round15-indexed-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 118.9 µs versus 27.2 µs upstream.

The targeted run also checked 38 uniform and Zipf cases spanning both sides of the 768-rows-per-key threshold. For one million weighted uniform rows, the indexed result was 114.66 µs, the preceding fork was 204.93 µs, and upstream was 67.17 µs. All 330 active observations matched the independent rounded-product reference. All 240 observations below the threshold matched the preceding fork. [Source patch, 2,850 native timings and cross-device checks](results/gb300-2026-12-03/fp64-c16-cutoff-g2-evidence.zip)

One unweighted broad-exponent case below the dispatch threshold initially took 1.129× the preceding fork across paired rounds. An eight-round retest used the same binaries and alternated process order. At 262,144 rows its pooled medians were 173.97 and 177.10 µs (0.982×). At one million weighted rows the active indexed path took 213.47 versus 208.21 µs (1.025×). Individual round ratios ranged from 0.731× to 1.311× for the first case and 0.944× to 1.152× for the second. Both comparisons here use the preceding fork as their denominator. [160 samples and per-round ratios](results/gb300-2026-12-03/fp64-c16-cutoff-g2-drift-evidence.zip)

### Paired reruns and numerical checks

**757/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (26 cases). The other 751 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round15-indexed-recheck-cuml.png) | 512/512 | 1.057× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-indexed-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round15-indexed-recheck-cuvs.png) | 220/240 | 4.486× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-indexed-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-indexed-recheck-training.png) | 25/25 | 1.049× | [B100 and H100 and GB300](results/gb300-2026-12-03/round15-indexed-recheck-training.png) |

The largest remaining regression was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 117.57 µs on the fork and 26.21 µs upstream (4.486×). [All 777 medians](results/gb300-2026-12-03/round15-indexed-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round15-indexed-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round15-indexed-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 42.96 µs on the fork and 39.55 µs upstream (1.086×). At 1,000 keys and sixteen weighted columns it took 111.20 µs on the fork and 66.18 µs upstream (1.680×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round15-indexed-numerical-checks.zip)

## Narrow unweighted FP64 launch change

**754/777 cases met the 10% upstream limit.** This isolated change clears the output and carry storage in one launch and uses a 128-block cooperative finalizer on the selected unweighted shapes. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round15-launch-medians.csv) · [All timings](results/gb300-2026-12-03/round15-launch-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round15-launch-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round15-launch-cuml.png) | 512/512 | 0.714× | 1.050× | [Ada and GB10](results/gb300-2026-12-03/round15-launch-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round15-launch-cuvs.png) | 218/240 | 0.690× | 3.768× | [Ada and GB10](results/gb300-2026-12-03/round15-launch-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-launch-training.png) | 24/25 | 0.907× | 1.133× | [B100 and H100](results/gb300-2026-12-03/round15-launch-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 95.0 µs versus 25.2 µs upstream.

### Paired reruns and numerical checks

**757/777 cases met the 10% limit after four paired reruns.** The reruns covered every case initially above 1.06× upstream (26 cases). The other 751 cells keep their original full-sweep measurements. Each ratio divides the fork median by the upstream median on the same GB300.

| Grid | Within 10% | Worst time / upstream | Comparison with the review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round15-launch-recheck-cuml.png) | 512/512 | 1.050× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-launch-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round15-launch-recheck-cuvs.png) | 220/240 | 3.944× | [Ada and GB10 and GB300](results/gb300-2026-12-03/round15-launch-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round15-launch-recheck-training.png) | 25/25 | 1.052× | [B100 and H100 and GB300](results/gb300-2026-12-03/round15-launch-recheck-training.png) |

The largest remaining regression was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 107.52 µs on the fork and 27.26 µs upstream (3.944×). [All 777 medians](results/gb300-2026-12-03/round15-launch-recheck-all-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round15-launch-recheck-samples.csv.gz) · [Reviewed PR and fork on GB300](results/gb300-2026-12-03/round15-launch-recheck-cuvs-reviewed-focus.png)

For one million uniform FP64 rows, the unweighted 1,000-key, four-column reduction took 43.42 µs on the fork and 40.56 µs upstream (1.071×). At 1,000 keys and sixteen weighted columns it took 184.82 µs on the fork and 66.59 µs upstream (2.775×).

All 752 reductions repeated bit for bit over five additional GB300 calls. Their fingerprints matched on Ada, including the 32 full-size inputs generated on demand. All 25 complete centroid arrays repeated over three GB300 fits per shape. The native build passed 83 unit tests. [Numerical verification archive](results/gb300-2026-12-03/round15-launch-numerical-checks.zip)

## CUDA device-link fix

**756/777 cases met the 10% upstream limit.** This sweep measures the corrected public CUDA headers alongside upstream using the original RAFT API. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round14-rdc-medians.csv) · [All timings](results/gb300-2026-12-03/round14-rdc-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round14-rdc-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round14-rdc-cuml.png) | 511/512 | 0.720× | 4.402× | [Ada and GB10](results/gb300-2026-12-03/round14-rdc-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round14-rdc-cuvs.png) | 220/240 | 0.689× | 4.191× | [Ada and GB10](results/gb300-2026-12-03/round14-rdc-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round14-rdc-training.png) | 25/25 | 0.905× | 1.079× | [B100 and H100](results/gb300-2026-12-03/round14-rdc-training.png) |

The largest slowdown in this sweep was the unweighted Zipf FP64 reduction at 32 keys and 4 columns. It took 161.7 µs versus 36.7 µs upstream. The preceding build took 35.9 µs versus 38.0 µs on this shape. The arithmetic is identical in both builds. [Preceding case medians](results/gb300-2026-12-03/round14-medians.csv)

The source changes internal linkage on five implementation kernels in four headers. Two CUDA translation units including the public API previously failed to device-link with five duplicate definitions. The corrected executable linked on GB300 and Ada and reproduced every output twice for three public calls. All 752 reduction fingerprints in this sweep matched the preceding combined sweep. [CUDA device-link diagnostics, source and output checks](results/gb300-2026-12-03/round14-rdc-two-translation-units.zip)

### Heatmaps after four paired reruns

The side-by-side heatmap shows what changed at 1,000 and 10,000 keys. Both panels use GB300 measurements and divide each implementation's median by its paired upstream median. The historical comparison column below also includes the reviewers' GPU models. [Reviewed PR and fork on the same GB300](results/gb300-2026-12-03/round14-rdc-recheck-cuvs-reviewed-focus.png)

We repeated all 24 shapes initially above 1.06× upstream, rotating the upstream and fork processes across four rounds. The fresh pooled time ratio for the cuML outlier above was 0.960×. The figures use those fresh medians for all 24 selected shapes. The other 753 cells keep their original measurements.

| Grid | Within 10% | Worst time / upstream | GB300 and historical review |
|---|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round14-rdc-recheck-cuml.png) | 512/512 | 1.058× | [Ada, GB10 and GB300](results/gb300-2026-12-03/round14-rdc-recheck-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round14-rdc-recheck-cuvs.png) | 219/240 | 4.736× | [Ada, GB10 and GB300](results/gb300-2026-12-03/round14-rdc-recheck-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round14-rdc-recheck-training.png) | 25/25 | 1.059× | [B100, H100 and GB300](results/gb300-2026-12-03/round14-rdc-recheck-training.png) |

The largest reproducible regression is the weighted uniform FP32 case at 10,000 keys and 16 columns. Its paired medians were 129.12 µs on the fork and 27.26 µs upstream. The corresponding four-column medians were 37.57 and 19.07 µs. [All 777 medians and sample counts](results/gb300-2026-12-03/round14-rdc-recheck-all-medians.csv) · [Per-round comparisons](results/gb300-2026-12-03/round14-rdc-recheck-medians.csv) · [Raw recheck timings](results/gb300-2026-12-03/round14-rdc-recheck-samples.csv.gz)

### GB300 profiles for the 10,000-key weighted FP32 regressions

The Systems and Compute captures used the upstream and fork binaries from the CUDA device-link sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 10,000 × 16 | Upstream | 27.264 | 22.944 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 20.672 |
| 10,000 × 16 | Fork | 114.256 | 47.872 | `scatter` | 37.408 |
| 10,000 × 1 | Fork | 24.656 | 14.336 | `rrbk_compact_add_paired` | 10.176 |
| 10,000 × 1 | Upstream | 19.104 | 23.489 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 23.776 |

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round14-rdc-misses.zip)

### Numerical error on the 21 remaining regressions

The GB300 reproduced all 2,310,000 output words over three checked calls per shape. All outputs were finite. The independent CPU reference sums the individually rounded products exactly, then rounds once to the output type. Scaled error measures the absolute error against the exact sum before final rounding, divided by machine epsilon times the sum of the absolute products.

| Cases | Output words | Correctly rounded | Largest scaled error | Words above one scaled unit |
|---|---:|---:|---:|---:|
| 7 FP32 cases at 1, 4 or 16 columns | 442,000 | 442,000 | 0.219 | 0 |
| 4 FP32 cases at 64 columns | 1,408,000 | 296,651 | 1.254 | 11 |
| 10 FP64 cases at 1, 4 or 16 columns | 460,000 | 332,537 | 0.306 | 0 |

The 64-column calculation shows the largest error on the seeded benchmark. The separate extreme-input tests below also exercise cancellation, rounding midpoints and nonfinite values. [CPU checker, source snapshot and full per-case measurements](results/gb300-2026-12-03/round14-rdc-slow-accuracy.zip)

## Isolated FP32 dispatch at 1,000 keys and 16 columns

**757/777 cases met the 10% upstream limit.** This build isolates the 768–1,536-key FP32 dispatch on the preceding fixed-order source. Upstream, the preceding fork and the isolated change were timed in the same sweep. The GB300 sweep collected 45,495 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round14-smallc16-medians.csv) · [All timings](results/gb300-2026-12-03/round14-smallc16-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round14-smallc16-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round14-smallc16-cuml.png) | 512/512 | 0.720× | 1.091× | [Ada and GB10](results/gb300-2026-12-03/round14-smallc16-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round14-smallc16-cuvs.png) | 220/240 | 0.687× | 3.941× | [Ada and GB10](results/gb300-2026-12-03/round14-smallc16-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round14-smallc16-training.png) | 25/25 | 0.881× | 1.051× | [B100 and H100](results/gb300-2026-12-03/round14-smallc16-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 108.6 µs versus 27.6 µs upstream.

The dispatch changed four direct-reduction cases. The other 748 reductions matched the previous fork bit for bit. Times below are medians in µs per complete call. The independent rerun rotated all three builds four times and collected 80 measurements per build and shape. [Rerun samples and executable identities](results/gb300-2026-12-03/round14-smallc16-target-evidence.zip)

| Distribution | Weighting | Sweep upstream | Sweep prior fork | Sweep change | Rerun upstream | Rerun prior fork | Rerun change |
|---|---|---:|---:|---:|---:|---:|---:|
| Uniform | Unweighted | 35.82 | 67.90 | 48.62 | 35.46 | 68.08 | 48.78 |
| Uniform | Weighted | 35.46 | 73.71 | 65.17 | 35.46 | 75.23 | 64.85 |
| Zipf | Unweighted | 371.33 | 109.06 | 98.34 | 371.33 | 111.26 | 100.13 |
| Zipf | Weighted | 371.33 | 118.40 | 107.06 | 371.36 | 119.42 | 107.02 |

## Combined 16-column FP32 and sorted-label changes

**754/777 cases met the 10% upstream limit.** This build combines the sampled FP32 dispatch at 768 to 1,536 keys and 16 columns with the sorted-label correction. All timings use the original RAFT API. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round14-medians.csv) · [All timings](results/gb300-2026-12-03/round14-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round14-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round14-cuml.png) | 512/512 | 0.715× | 1.059× | [Ada and GB10](results/gb300-2026-12-03/round14-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round14-cuvs.png) | 218/240 | 0.691× | 3.671× | [Ada and GB10](results/gb300-2026-12-03/round14-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round14-training.png) | 24/25 | 0.903× | 1.103× | [B100 and H100](results/gb300-2026-12-03/round14-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 100.1 µs versus 27.3 µs upstream.

At 1,000 keys and 16 FP32 columns, the sampled dispatch reduced the uniform medians from 69.0 to 48.0 µs unweighted and from 76.2 to 64.1 µs weighted across the two full sweeps. Paired upstream measured 36.1 and 35.5 µs in the combined run. The Zipf medians fell from 109.2 to 100.4 µs unweighted and from 117.3 to 105.5 µs weighted. The single fit above the limit had 100 clusters and 128 features, at 176.4 ms versus 160.0 ms upstream. [High-key-count cuVS heatmap compared with the reviewed PR](results/gb300-2026-12-03/round14-cuvs-reviewed-focus.png)

### Matched GB300 profiles for weighted FP32 reductions

The Systems and Compute captures used the two binaries from the combined sweep. Each unprofiled median uses twenty cold-cache repetitions with one million uniform labels.

| Keys × columns | Build | Unprofiled µs | Time with a kernel or memset active in Systems, µs | Profiled kernel | Its duration in Compute, µs |
|---|---|---:|---:|---|---:|
| 1,000 × 16 | Upstream | 35.456 | 31.360 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 32.000 |
| 1,000 × 16 | Fork | 64.128 | 51.743 | `tagged_scatter` | 44.256 |
| 10,000 × 64 | Fork | 232.576 | 133.281 | `rrbk_csr_reduce_kernel` | 73.760 |
| 10,000 × 64 | Upstream | 74.368 | 72.768 | `sum_rows_by_key_kernel_rowmajor_elementwise` | 65.952 |

For the 10,000-key, 64-column fork capture, the kernel and memset durations sum to 142.881 µs. Concurrent activity accounts for 9.600 µs of that sum. The table counts each occupied interval once.

[Kernel counters, event boundaries and build fingerprints](results/gb300-2026-12-03/nsight-round14-coalesced.zip)

<!-- round14-recheck -->
Four fresh, order-balanced rounds repeated all 23 cases initially above 1.06× upstream. Of the 22 cuVS reductions, 21 remained above 1.10×. The balanced fit with 100 clusters and 128 features moved from 1.103× to 0.833× upstream. All cuML reductions had been below the recheck threshold. [Per-round medians](results/gb300-2026-12-03/round14-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round14-recheck-samples.csv.gz)

<!-- round14-direct-checks -->
The combined fourteenth build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 83 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The combined build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round14-direct-checks.zip)

### Allocation, graph replay and 16-column arithmetic

A CUDA Graph experiment measured eight weighted shapes. On uniform FP32 at 10,000 keys, one column took 19.1 µs upstream, 19.1 µs with explicit scratch and 19.6 µs with graph replay. Four columns took 19.1, 31.4 and 31.8 µs, respectively. Graph setup and upload were measured separately. The complete outputs of all three fork modes matched on each timed launch, and the graph also produced the correct output after its input values changed. The full-grid gate uses the original API in fresh processes. [672 timings, setup costs, source and hashes](results/gb300-2026-12-03/round14-narrow-graph.zip)

Four paired rounds measured the isolated FP32 change at 1,000 keys and 16 columns. With uniform keys it reduced the unweighted median from 68.1 to 48.8 µs and the weighted median from 75.2 to 64.8 µs. The upstream median was 35.5 µs for both. With Zipf keys the new medians were 100.1 and 107.0 µs, against 371.3 µs upstream. Every candidate timing fingerprint matched the independent reference. [Rotated timings and cross-device fixtures](results/gb300-2026-12-03/round14-smallc16-target-evidence.zip)

On the one-million-row weighted FP64 mixed-power input at 1,000 keys and 16 columns, loading column pairs during exact repair increased its Systems kernel duration from 129.6 to 181.8 µs. The scatter stayed within 0.3 µs of 97.3 µs. The entire reduction took 286.9 µs with paired loads, 247.0 µs with the previous fused repair, and 66.2 µs upstream. Both exact implementations stayed within 0.3 µs of each other on the benchmark lattice. These builds remain experimental. [432 rotated timings, exact checks and matched Systems measurements](results/gb300-2026-12-03/fp64-c16-r14d-recheck-evidence.zip)

## Sorted-label fix

**756/777 cases met the 10% upstream limit.** This build maps invalid labels to a sentinel before the segmented and CSR sorts. It retains the R13 arithmetic for valid labels. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round14-sorted-medians.csv) · [All timings](results/gb300-2026-12-03/round14-sorted-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round14-sorted-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round14-sorted-cuml.png) | 511/512 | 0.721× | 1.140× | [Ada and GB10](results/gb300-2026-12-03/round14-sorted-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round14-sorted-cuvs.png) | 220/240 | 0.691× | 4.486× | [Ada and GB10](results/gb300-2026-12-03/round14-sorted-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round14-sorted-training.png) | 25/25 | 0.915× | 1.045× | [B100 and H100](results/gb300-2026-12-03/round14-sorted-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 125.2 µs versus 27.9 µs upstream.

### Out-of-range row labels and extreme FP32 inputs

The segmented and CSR paths now map every invalid label to the sentinel `nkeys` before narrowing it to 32 bits. The radix sort includes that sentinel when the key count is a power of two. The new test covers negative labels, 64-bit labels whose low bits name a valid key, empty groups, and all-invalid inputs for both sorted paths. All 83 unit tests passed on GB300 and Ada.

On four adversarial 64-column inputs, GB300 and Ada produced identical bytes on three runs each. Against the exact sum of rounded products, the fixed-order floating-point fold still had 7–69 disagreements per case involving infinity or NaN, after ignoring NaN payload differences. It also lost a surviving subnormal after cancellation and rounded a value just above a midpoint down. [Directed tests, source, matched GPU results and numerical oracle](results/gb300-2026-12-03/round14-sorted-correctness.zip)

Two experimental 64-column folds correctly rounded every adversarial output on both GPUs, including the cancellation, midpoint and nonfinite cases above. They also passed the 65,538-row split-key and graph-replay checks. Their arithmetic and replay cost exceeded the performance budget. At 10,000 uniform keys the weighted medians were 570.8 µs using directed FP64 intervals and 707.7 µs using a maximum-magnitude error bound. The paired controls were 217.2 µs for the preceding fork and 74.4 µs upstream. Narrowing just the radix keys to 16 bits preserved the earlier arithmetic and took 204.9 µs in a separate run. [Native timings, both GPU fixtures and exact source](results/gb300-2026-12-03/csr64-rounding-certificates.zip)

### Targeted FP32 and FP64 experiments

One RAFT-only storage experiment split the 64-bit accumulator into ordinary allocation-backed column slabs. It reused the resetting output for per-cell exception-list heads. At 10,000 uniform keys and 16 weighted FP32 columns, the whole call took 249.34 µs with scalar deposits into separate slabs, 322.18 µs with four-column loads into separate slabs and 193.18 µs with four-column loads and a single allocation. The paired fork and upstream took 90.70 and 27.23 µs. [4,000 native timings, implementation and binary fingerprints](results/gb300-2026-12-03/round14-column-slab-trials.zip)

Six GB300 pilots compared 15 compiled implementations and controls over 6,720 timings. Six 64-column FP32 folds corrected all four adversarial cases on both GPUs, including the lost subnormal, midpoint and nonfinite classifications. The least expensive of these six for weighted uniform data at 10,000 keys used a fixed-point fast path and parallel exact replay. Its whole-call median was 425.26 µs versus 204.27 µs for the fork and 74.34 µs upstream in that run. An exponent-range certificate took 476.66 µs, and a magnitude-only error bound took 581.92 µs in their separate runs. [All trial medians, sources and timing samples](results/gb300-2026-12-03/round14-final-pilots.zip) · [Native and Ada fixtures](results/gb300-2026-12-03/round14-certified-fp32-fp64-fixtures.zip)

For unweighted FP64 with 1,000 keys and four uniform columns, combining output and scratch initialization with a 128-block cooperative finalizer brought the pooled ratio to 1.073× upstream. Four order-balanced rounds ranged from 1.067× to 1.090×. The pooled medians were 43.41 µs with the change, 44.27 µs for the fork control and 40.46 µs upstream. At 10,000 keys and one unweighted uniform column, the same three medians were 33.89, 34.91 and 23.36 µs. Each of the eight shapes used 80 observations per arm. [Per-round and pooled medians, 2,560 samples and kernel identities](results/gb300-2026-12-03/round14-fp64-launch-recheck.zip)

Three FP32 variants at 16 and 64 columns also reproduced the integer reference for all 28.8 million output-word comparisons per GPU on GB300 and Ada. The per-key count versions include tests immediately below, at and above their 256-row certification limit. [Wide FP32 tests, compiled-source fingerprints and output checks](results/gb300-2026-12-03/round14-wide-mass-oracles.zip)

The three narrow FP32 sign-plane variants reproduced the independent integer oracle for 1.8 million output words on each of GB300 and Ada, including cancellation, subnormals, nonfinite values and invalid row labels. [Numerical fixtures, exact source and per-device results](results/gb300-2026-12-03/round14-narrow-mass-oracles.zip)

Sixteen additional GB300 pilots tested 26 compiled arms in 18,720 measurements. For uniform weighted FP32 at 10,000 keys and four columns, an exact two-plane implementation accumulated positive and negative magnitudes separately. Its fastest layout took 34.19 µs versus 36.61 µs for the prior fork and 19.07 µs upstream. On a separate run, a RAFT-owned scratch slot tied to one stream brought the previous four-column implementation to 29.31 µs. The one-column version reached 19.07 µs. For weighted FP64 at the same key count the slot took 30.32 µs at one column and 40.58 µs at four columns, against 23.20 and 23.17 µs upstream. The archive includes the previous fork, upstream controls and the full header for each experimental arm. [Timing samples, medians, kernels and executable hashes](results/gb300-2026-12-03/round14-followup-pilots.zip)

Twenty-seven GB300 pilot runs collected 29,120 timings from 47 compiled arms, including the controls. They compare different accumulator widths, per-key grouping and scratch layouts on subsets of the cuVS grid. Each row in the medians table identifies the upstream median from the same run and whether an independent rounded-product reference was available. [Per-case medians, raw timings, complete source headers and build hashes](results/gb300-2026-12-03/round14-reduction-pilots.zip)

An FP64 one-column experiment used a vector atomic update with bounded counters and exact replay. All 320,000 output words matched between the GB300, Ada and the independent CPU oracle. With 10,000 uniform keys and weights, both two- and four-shard versions took 37.41 µs against 35.33 µs for the previous fork and 23.38 µs upstream. Both also slowed down on Zipf keys. [Independent oracle, source, output arrays and raw timings](results/gb300-2026-12-03/dp52-charged4-evidence.zip)

For FP64 at 1,000 keys and 16 columns, merging the exponent survey with scatter removed a 43.168 µs kernel on mixed-exponent inputs and a 46.944 µs kernel on wide-exponent inputs in Systems. All ten timed input families and shapes matched the rounded-product reference for every experimental arm. The fused version with stream-ordered allocation brought the six broad cases within 10% of R13, but the ordinary weighted uniform median rose from 106.080 µs in the original indexed experiment to 159.968 µs. [Matched controls and six native Systems traces, summarized by kernel and host API](results/gb300-2026-12-03/fp64-c16-r14-r14b-evidence.zip)

Five order-rotated rounds rechecked two unchanged paths that crossed 1.10× in the isolated FP64 sweep. Their pooled ratios fell to 0.65× for the 32-key, 32-column cuML case and 0.98× for the 100-key, 128-column cuVS case. The changed 1,000-key, 16-column FP64 path still took 103.5 µs unweighted and 109.3 µs weighted. Upstream took 65.2 and 67.2 µs. [All 240 fresh samples](results/gb300-2026-12-03/fp64-c16-r14-r14b-evidence.zip)

The crossed FP64 experiment varied the row count, exponents, allocator and weighting. The three experimental builds matched the exact reference on all 20 cases. At one million rows, 1,000 keys and 16 weighted uniform columns, fusing the exponent survey with scatter while retaining the original allocator took 105.5 µs. The previous fork took 191.3 µs and upstream took 66.2 µs. On the mixed-power input at the same shape the fused build took 243.6 µs, the previous fork 219.1 µs and upstream 66.1 µs. [900 samples, per-case medians, numerical checks and Systems traces](results/gb300-2026-12-03/fp64-c16-r14c-crossed-evidence.zip)

The FP64 16-column experiments also tested a sampled exponent interval followed by an exact per-term check. Routing broader samples to the fused exponent survey brought the one-million-row mixed-power weighted case to 121.76 µs versus 220.10 µs for the previous fork and 66.18 µs upstream. For one million wide-power weighted rows those three medians were 215.01, 246.75 and 66.18 µs. At 262,144 rows the routed build still took 1.68× the previous fork on mixed-power weighted inputs. [Crossed input families, rotated comparisons, source and per-device contracts](results/gb300-2026-12-03/fp64-c16-sampled-window-experiments.zip)

### Register-prefetched row gathers

A second locality test regrouped each 256-row tile by the low three bits of its row labels before running the same reduction. On weighted uniform FP32 with 10,000 keys and 16 columns the pipeline took 124.94 µs. A straight copy into the same temporary followed by the same reduction took 108.98 µs. Bucketing added 2.3–14.7% across all four 16-column cases and changed the four 64-column cases by at most 2.3%. [Initial experiment and matched straight-copy control](results/gb300-2026-12-03/tilebucket14-controls.zip)

A Tensor Core experiment at 10,000 uniform keys measured the cost of summing three exact FP16 integer digits of each weighted FP32 product into FP32 partials. At 16 columns, with pregrouped contiguous inputs and no charge for constructing the index, the Tensor Core partial sums alone took 50.82 µs. The 10% budget for the entire call was 29.99 µs. At 64 columns they took 166.53 µs against an 81.80 µs budget. All 24 samples at each width exceeded the budget, and all output words matched independent CPU partial sums. A separate indexed vector-read control took 32.67 and 68.24 µs, respectively. [All 144 component timings, source, disassembly and checks](results/gb300-2026-12-03/tensor-controls14-evidence.zip)

Each kernel consumed a precomputed key-to-row index and accumulated rounded q41 units. Seven versions varied the block size, vector width, lookahead or L2 prefetch. The control used direct loads. The benchmark rotated all eight arms through twenty cold-cache samples on twelve input shapes and compared the entire output after every invocation.

| Keys | Columns | Weighted direct control, µs | Fastest weighted register version, µs |
|---:|---:|---:|---:|
| 1,000 | 4 | 26.048 | 16.176 |
| 1,000 | 16 | 49.344 | 36.608 |
| 1,000 | 64 | 141.952 | 124.240 |
| 10,000 | 4 | 32.784 | 24.480 |
| 10,000 | 16 | 52.864 | 44.672 |
| 10,000 | 64 | 120.592 | 118.336 |

These isolated times exclude building the index, allocation and replay of inputs outside the fixed-point range. At 10,000 keys and 16 columns the fastest weighted gather alone took 44.672 µs, compared with about 27 µs for the complete upstream call. [All 1,920 timings, source and binary hash](results/gb300-2026-12-03/register-gather-gb300.zip)

## Isolated FP64 16-column sweep

**755/777 cases met the 10% upstream limit.** This build keeps the original RAFT calling convention and adds indexed exact replay for the 1,000-key, 16-column FP64 reductions. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round14-dpc16-medians.csv) · [All timings](results/gb300-2026-12-03/round14-dpc16-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round14-dpc16-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round14-dpc16-cuml.png) | 511/512 | 0.724× | 1.141× | [Ada and GB10](results/gb300-2026-12-03/round14-dpc16-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round14-dpc16-cuvs.png) | 219/240 | 0.692× | 3.553× | [Ada and GB10](results/gb300-2026-12-03/round14-dpc16-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round14-dpc16-training.png) | 25/25 | 0.892× | 1.066× | [B100 and H100](results/gb300-2026-12-03/round14-dpc16-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 89.5 µs versus 25.2 µs upstream.

At 1,000 keys and 16 FP64 columns, the weighted uniform median fell from 239.22 µs in the previous full sweep to 107.25 µs. Paired upstream took 67.10 µs, leaving a 59.8% regression. The unweighted uniform median was 102.90 µs against 65.42 µs upstream. Both Zipf cases were faster than upstream, at 178.69 versus 1,002.70 µs unweighted and 175.74 versus 1,006.21 µs weighted.

A separate matched run tested broad exponents and full significands at 262,144 rows. All ten candidate shape and input combinations matched the independent rounded-product reference. The six broad-input variants were 18.9% to 86.6% slower than the preceding fixed-order implementation. The source archive preserves the trial for review. [Paired controls, source, oracle and numerical checks](results/gb300-2026-12-03/round14-dpc16-target.zip)

## Thirteenth full sweep

**756/777 cases met the 10% upstream limit.** The combined build uses the measured FP32 four- and sixteen-column changes and the fixed-order narrow FP64 change. The paired timings include temporary allocation through the original RAFT API. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round13-medians.csv) · [All timings](results/gb300-2026-12-03/round13-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round13-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round13-cuml.png) | 512/512 | 0.719× | 1.081× | [Ada and GB10](results/gb300-2026-12-03/round13-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round13-cuvs.png) | 219/240 | 0.692× | 3.560× | [Ada and GB10](results/gb300-2026-12-03/round13-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round13-training.png) | 25/25 | 0.923× | 1.062× | [B100 and H100](results/gb300-2026-12-03/round13-training.png) |

The largest slowdown was the weighted uniform FP64 reduction at 1,000 keys and 16 columns. It took 239.2 µs versus 67.2 µs upstream.

All 21 misses used uniform keys. Nine had one or four columns, eight had 16 columns, and four had 64 columns. The comparison heatmap shows the reviewed PR and the combined fork on the same GB300, each against its paired upstream control. [High-key-count cuVS heatmap](results/gb300-2026-12-03/round13-cuvs-reviewed-focus.png)

<!-- round13-recheck -->
Four fresh, order-balanced rounds repeated all 25 cases initially above 1.06× upstream. The pooled medians exceeded the 10% limit for 0 of 2 rechecked cuML reductions, 20 of 22 cuVS reductions and 0 of 1 balanced fits. [Per-round medians](results/gb300-2026-12-03/round13-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round13-recheck-samples.csv.gz)

<!-- round13-direct-checks -->
The thirteenth build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 82 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The thirteenth build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round13-direct-checks.zip)

At 10,000 uniform keys and 16 FP32 columns, four process-order-balanced rounds measured 26.46, 87.33, 101.66, 100.70 µs unweighted and 27.50, 116.40, 112.80, 97.90 µs weighted. The four values in each sequence are upstream, the isolated 16-column change, both FP32 changes, and the combined FP32 and FP64 build. Each median uses 80 fresh samples. The three fork executables returned identical fingerprints on all eight shapes. [All four rounds and build hashes](results/gb300-2026-12-03/round13-c16-build-order.zip)

### Matched Round 13 narrow profiles

Both GB300 builds used one million rows, seed 3208, uniform labels and weights. Each unprofiled median uses 20 repetitions of the frozen build. GPU spans start at the first recorded kernel or memset and end at the last one.

| Shape | Unprofiled µs upstream / R13 | Systems GPU activity µs upstream / R13 | Systems GPU span µs upstream / R13 | Compute primary kernel µs upstream / R13 |
| --- | ---: | ---: | ---: | ---: |
| FP32 10,000 × 4 | 19.072 / 37.840 | 15.008 / 26.016 | 263.137 / 448.995 | 14.112 / 22.432 |
| FP64 10,000 × 1 | 23.168 / 34.672 | 18.944 / 21.344 | 236.994 / 974.015 | 19.296 / 18.208 |
| FP64 1,000 × 4 | 25.504 / 45.456 | 37.408 / 34.432 | 239.584 / 1046.150 | 38.048 / 28.992 |

The FP32 path spent 20.480 µs in scatter, 2.592 µs initializing scratch and sampling labels, and 2.944 µs finalizing outputs in Systems. The FP64 C4 and C1 paths spent 4.928 and 2.848 µs in their cooperative finish. For FP64 C4, the recorded Systems scatter and total GPU activity both fell. Its unprofiled end-to-end median rose from 25.504 to 45.456 µs.

The candidate captures match the unprofiled fingerprints for all three shapes. All three also match the independent rounded-product CPU fingerprints. The Systems runs show instrumented submission gaps and waits. Use the unprofiled medians for end-to-end speed comparisons. The attachment records the individual CUDA API and GPU ranges, benchmark event boundaries, and the exact build and capture checksums. [Matched Round 13 narrow profiles](results/gb300-2026-12-03/nsight-round13-narrow.zip)

### Preindexed row loads on GB300

One million rows were grouped by uniform key on the host. Each timed kernel read the same index, multiplied in FP32 if weighted, accumulated rounded q41 units, and wrote all output cells. A separate kernel evicted cache before each timing. Each result array matched the direct-load control after every sample. The experiment excludes index construction, allocations and exact replay for off-grid products. The six kernel variants rotated through 20 repetitions on each input.

For the weighted 64-row tiles, direct global loads were faster than both asynchronous copy variants in all six shapes.

| Keys | Columns | Direct µs | Bulk copy µs | TMA gather4 µs |
|---:|---:|---:|---:|---:|
| 1,000 | 4 | 26.1 | 43.2 | 35.1 |
| 1,000 | 16 | 49.4 | 61.7 | 55.6 |
| 1,000 | 64 | 142.0 | 154.2 | 152.7 |
| 10,000 | 4 | 33.1 | 74.0 | 42.8 |
| 10,000 | 16 | 52.9 | 77.4 | 61.1 |
| 10,000 | 64 | 121.1 | 129.3 | 123.1 |

[All 1,440 timings, sources and compiled binary fingerprint](results/gb300-2026-12-03/preindexed-gather-gb300.zip)

## Isolated narrow FP64 sweep

**756/777 cases met the 10% upstream limit.** The FP64 trial uses fixed-point accumulation, a 100-bit rounding interval, and exact replay for unresolved outputs. The GB300 timings include the original RAFT call and its temporary allocations. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round13-fp64-isolate-medians.csv) · [All timings](results/gb300-2026-12-03/round13-fp64-isolate-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round13-fp64-isolate-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round13-fp64-isolate-cuml.png) | 512/512 | 0.719× | 1.069× | [Ada and GB10](results/gb300-2026-12-03/round13-fp64-isolate-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round13-fp64-isolate-cuvs.png) | 219/240 | 0.695× | 4.701× | [Ada and GB10](results/gb300-2026-12-03/round13-fp64-isolate-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round13-fp64-isolate-training.png) | 25/25 | 0.906× | 1.060× | [B100 and H100](results/gb300-2026-12-03/round13-fp64-isolate-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 128.2 µs versus 27.3 µs upstream.

<!-- fp64-13-isolated-comparison -->
In the two full sweeps, uniform weighted FP64 timings changed as follows. The upstream column uses the control paired with the FP64 trial.

| Keys | Columns | Round twelve (µs) | FP64 trial (µs) | Upstream (µs) |
|---:|---:|---:|---:|---:|
| 1,000 | 4 | 67.06 | 45.71 | 26.06 |
| 10,000 | 1 | 40.08 | 36.85 | 23.17 |
| 10,000 | 4 | 65.25 | 47.78 | 23.17 |

The GB300 and Ada produced identical bytes for all 544,000 output words across 40 shape and input-family combinations. The arrays also matched the independent integer oracle for the specified FP64 product semantics. [Per-case word counts and array hashes](results/gb300-2026-12-03/round13-fp64-native-ada-words.csv)

A fresh order-balanced comparison confirmed the two mixed-power slowdowns at 1,000 keys and four unweighted FP64 columns. The combined repair algorithm took 68.26 versus 57.20 µs with uniform keys (19.3% slower than round twelve) and 274.90 versus 241.74 µs with Zipf keys (13.7% slower). The uniform lattice control improved from 49.58 to 42.88 µs. All four paired blocks agreed on the direction for each case. [40 samples per arm, full output arrays and CPU oracle](results/gb300-2026-12-03/round13-fp64-cooperative100-evidence.zip)

## Four- and sixteen-column FP32 sweep

**755/777 cases met the 10% upstream limit.** This RAFT build adds sampled replication to four-column FP32 reductions with 8,192 to 10,000 keys. It includes the preceding 16-column change and uses the original allocator-backed calling convention. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round13-fp32-pair-medians.csv) · [All timings](results/gb300-2026-12-03/round13-fp32-pair-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round13-fp32-pair-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round13-fp32-pair-cuml.png) | 512/512 | 0.716× | 1.053× | [Ada and GB10](results/gb300-2026-12-03/round13-fp32-pair-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round13-fp32-pair-cuvs.png) | 218/240 | 0.712× | 6.051× | [Ada and GB10](results/gb300-2026-12-03/round13-fp32-pair-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round13-fp32-pair-training.png) | 25/25 | 0.882× | 1.063× | [B100 and H100](results/gb300-2026-12-03/round13-fp32-pair-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 152.4 µs versus 25.2 µs upstream.

## Isolated FP32 16-column change

**754/777 cases met the 10% upstream limit.** This RAFT-only change combines sampling and initialization for 16-column FP32 reductions with 8,192 to 12,288 keys. All timings use the original allocator-backed API. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round13-c16-isolate-medians.csv) · [All timings](results/gb300-2026-12-03/round13-c16-isolate-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round13-c16-isolate-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round13-c16-isolate-cuml.png) | 511/512 | 0.720× | 1.110× | [Ada and GB10](results/gb300-2026-12-03/round13-c16-isolate-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round13-c16-isolate-cuvs.png) | 219/240 | 0.714× | 4.121× | [Ada and GB10](results/gb300-2026-12-03/round13-c16-isolate-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round13-c16-isolate-training.png) | 24/25 | 0.904× | 1.105× | [B100 and H100](results/gb300-2026-12-03/round13-c16-isolate-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 108.9 µs versus 26.4 µs upstream.

<!-- c16-isolate-profile -->
For 10,000 uniform keys and 16 weighted FP32 columns, Nsight Systems measured 4.000 µs for initialization, 37.889 µs for scatter and 5.824 µs for finalization. The upstream kernel took 21.568 µs. Nsight Compute measured 28.56 million executed warp instructions and 74.58 MB of DRAM reads in the fork scatter, versus 10.25 million instructions and 72.65 MB upstream. [Matched Systems and Compute profiles](results/gb300-2026-12-03/nsight-round13-c16.zip)
<!-- end-c16-isolate-profile -->

<!-- c16-isolate-paired -->
Four order-balanced rounds compared the FP32 trial with the preceding build and upstream. At 10,000 uniform keys, the unweighted medians were 99.09, 134.11 and 25.20 µs, respectively. Weighted medians were 91.89, 147.01 and 27.26 µs. All 26 modular allocation, dry-run and output-overwrite checks produced identical results on GB300 and Ada. On Ada, all 20 output arrays also matched the preceding build byte for byte. [Pilot timings, source and numerical checks](results/gb300-2026-12-03/round13-c16-isolate-checks.zip)

<!-- r13-component-measurements -->
## Four-column FP32 and narrow FP64 trials

Four order-balanced GB300 rounds compared seven FP32 four-column variants at 10,000 keys. For uniform labels, the sampled-replica trial, round twelve and upstream took 35.65, 43.01 and 19.07 µs unweighted. Their weighted medians were 38.00, 44.94 and 19.07 µs. Each arm provided 80 timings per shape. [Pilot timings, source and exact public-call tests](results/gb300-2026-12-03/round13-c4-sampled-checks.zip)

The cooperative FP64 repair was faster than round twelve for 38 of 40 shape and input-family combinations. For mixed-power input at 1,000 uniform keys and four weighted columns, it took 69.02 µs versus 51.48 ms for round twelve and 26.24 µs upstream. With wide powers at 10,000 uniform keys and one unweighted column, it took 122.53 µs versus 344.18 and 23.25 µs. Both slowdowns relative to round twelve occurred on unweighted four-column mixed-power data, including 67.10 versus 55.66 µs at uniform keys. [Input-family heatmap](results/gb300-2026-12-03/stream-families7-comparison.png) · [Samples and verified builds](results/gb300-2026-12-03/stream-families7-comparison.zip)

A separate FP64 trial at 1,000 keys and 16 columns reduced exact wide-exponent replay time from 1.81 to 0.36 ms unweighted and from 3.25 to 0.38 ms weighted on the 262,144-row stress case. On the million-row benchmark its uniform weighted time reached 298.98 µs. The simpler four-shard control took 102.35 µs, versus 66.34 µs upstream in the corresponding control run. [Fixtures, sources and 1,016 native timings](results/gb300-2026-12-03/fp64-c16-broad-bundle.zip)
<!-- end-r13-component-measurements -->

## Twelfth full sweep

**755/777 cases met the 10% upstream limit.** This build combines FP32 reset and finalization for eligible one- and four-column reductions, prefetches 16-column updates and uses an integer accuracy certificate for FP64 at one column. All timings use the original allocator-backed API. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round12-medians.csv) · [All timings](results/gb300-2026-12-03/round12-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round12-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round12-cuml.png) | 512/512 | 0.720× | 1.053× | [Ada and GB10](results/gb300-2026-12-03/round12-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round12-cuvs.png) | 219/240 | 0.713× | 5.264× | [Ada and GB10](results/gb300-2026-12-03/round12-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round12-training.png) | 24/25 | 0.925× | 1.149× | [B100 and H100](results/gb300-2026-12-03/round12-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 136.9 µs versus 26.0 µs upstream.

<!-- round12-components -->

A separate four-round experiment rotated upstream, the eleventh build and the twelfth build over all 20 changed cuVS shapes. Each arm ran 80 repetitions per shape. At 1,000 uniform keys and 4 columns, weighted FP32 took 32.70 µs, versus 39.17 µs in the eleventh build and 34.34 µs upstream. At 1,000 uniform keys and 1 column, weighted FP64 took 43.60 µs, versus 67.86 µs in the eleventh build and 53.89 µs upstream. At 10,000 uniform keys and 16 columns, weighted FP32 took 129.36 µs, versus 154.48 µs in the eleventh build and 27.26 µs upstream. [Integrated and isolated medians](results/gb300-2026-12-03/round12-changed-cases.csv) · [All counterbalanced samples](results/gb300-2026-12-03/round12-changed-cases.zip) · [Reviewed PR and fork heatmap](results/gb300-2026-12-03/round12-cuvs-reviewed-focus.png)

The independent CPU oracle matched all 760,000 changed FP32 outputs after rounding each product to FP32 and rounding the exact sum once. Against the exact mathematical products, the largest absolute error was 0.4979 times FP32 epsilon times the sum of absolute products. The forced-allocation-failure fixture also checked every output at 10,000 keys and 16 columns for both weighting modes. [Native arrays, per-shape errors, fixtures and checker](results/gb300-2026-12-03/round12-fp32-accuracy.zip)

A GB300 control tested one native FP32 vector atomic per four features by routing each sign pattern to one of 16 nonnegative fixed-point planes per shard. At 10,000 uniform keys and 16 weighted columns, the dense control took 33.30 µs. One and two shards took 63.79 and 65.73 µs, including the clears, scatter and certificate, with exact replay and allocation outside the timed interval. Upstream took 27.26 µs in the separate unprofiled sweep. A second shard reduced saturation from 8,726 to 89 cells in the uniform case. With weighted Zipf labels the two-shard control still flagged 708,453 rows at keys needing exact replay and took 316.75 µs before that replay. All 160 pattern observations matched the CPU model and Ada fingerprints. [Raw timings, source, CPU model and build manifest](results/gb300-2026-12-03/fp32-sign-pattern-red4.zip)

<!-- end-round12-components -->

<!-- post12-fixtures -->
Separate native tests exercised signed wrap corrections, partial sums, interval certification and failed allocations in seven experimental kernels. Each fixture is paired with its compiled header and binary hash. [GB300 edge tests](results/gb300-2026-12-03/round13-exploratory-edge-fixtures.zip)

<!-- post12-broad-stress -->
Subsequent FP64 trials measured the same 40 shape and input-family combinations per arm. At 1,000 uniform keys and four weighted columns, extending the fixed-point range reduced mixed-power runtime from 51.5 ms to 67.0 µs. Matched upstream took 25.2 µs. For unweighted wide-power inputs at the same shape, a separate 81-bit interval with per-sign tail counts took 100.1 µs versus 1,195.5 µs for round twelve and 40.9 µs upstream. At 10,000 keys and one unweighted column the interval still took 1,903.6 µs versus 344.5 µs for round twelve. [FP64 input-family heatmap](results/gb300-2026-12-03/stream-families4-comparison.png) · [Matched timings, code and manifests](results/gb300-2026-12-03/stream-families4-comparison.zip)

Two high-key FP32 C16 trials used an in-output q23 integer plus q41 residuals and a bounded list of corrections. Both passed 28 directed cases on each GPU. GB300 times ranged from 229 to 268 µs for uniform keys and 16.3 to 16.6 ms for Zipf keys. In the independent Ada profile one hot key exhausted its correction list and triggered a 21.7–22.2 ms exact replay. [Source, native samples, model and edge fixtures](results/gb300-2026-12-03/fp32-c16-modular-corrections.zip)

A separate binary64 correction experiment for FP32 initially failed poisoned-output replay. Both corrected versions passed the native adversarial tests and were slower than the current build. [Failing and corrected variants, native evidence and timings](results/gb300-2026-12-03/fp32-directed-add-corrections.zip)

<!-- round12-recheck -->
Four fresh, order-balanced rounds repeated all 25 cases initially above 1.06× upstream. The pooled medians exceeded the 10% limit for 0 of 0 rechecked cuML reductions, 21 of 22 cuVS reductions and 0 of 3 balanced fits. [Per-round medians](results/gb300-2026-12-03/round12-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round12-recheck-samples.csv.gz)

<!-- round12-direct-checks -->
The twelfth build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 80 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The twelfth build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round12-direct-checks.zip)

### FP64 C1 q52 accuracy and broad inputs

R12 uses a two-word integer certificate for the narrow FP64 C1 reset route. The integer sum is invariant to atomic order. For each accepted cell, the final rounded result has absolute error at most `eps * sum(abs(p_i))` against the exact sum of individually rounded input products `p_i`, where `eps = 2^-52`. For accepted cells with ordinary weighted products, the bound against the mathematical product sum is `(1.5 + eps/2) * eps * sum(abs(a_i*w_i))`. Rejected cells replay with exact integer exponent bins. The unweighted broad-input guard deterministically selects a three-limb accumulator for encodable mixed exponents. All unsampled exceptions still trigger complete replay for their keys. [Arithmetic proof, per-element data, exact oracle, and source](results/gb300-2026-12-03/round12-q52-accuracy.zip)

The final modular snapshot produced the same 16,000 binary64 words on GB300 and RTX 1000 Ada Generation Laptop GPU across all 16 million-row cases. The harness also checked three timed repetitions per case against that device's warm-up byte for byte. Across all output cells, 10,511 matched the correctly rounded mathematical sum and 12,064 matched the correctly rounded sum of individually rounded products. The 99th-percentile and maximum normalized errors against the mathematical sum were 0.440435 and 0.890179 in units of `eps * sum(abs(a_i*w_i))`. Neither product interpretation exceeded its bound. The two unweighted mixed-power cases selected three-limb accumulation. [Per-case results](results/gb300-2026-12-03/round12-q52-accuracy-cases.csv)

On the official GB300 lattice sweep, final R12 measured 47.10 and 42.37 µs for unweighted and weighted uniform, against 53.73 and 53.89 µs upstream. Zipf measured 73.02 and 102.37 µs, against 322.70 and 323.81 µs upstream. [Official R12 medians](results/gb300-2026-12-03/round12-medians.csv)

The rows below are GB300 ablations at 1M rows, 1,000 keys and one column. Each comparison uses its own matched baseline and 10 timed repetitions per arm. The final R12 snapshot combines the measured broad guard and weighted dense replay.

| Input | Labels | Upstream | R11 | q52 before this change | q52 isolate after change |
| --- | --- | ---: | ---: | ---: | ---: |
| Unweighted mixed power | Uniform | 53.17 µs | 69.28 µs | 109.68 µs | 78.69 µs |
| Unweighted mixed power | Zipf | 324.22 µs | 266.18 µs | 344.96 µs | 288.40 µs |
| Weighted mixed power | Uniform | 53.89 µs | 10,095.06 µs | 2,482.40 µs | 151.87 µs |
| Weighted mixed power | Zipf | 322.21 µs | 15,344.58 µs | 6,088.18 µs | 343.22 µs |
| Weighted wide power | Uniform | 53.89 µs | 10,077.26 µs | 2,470.67 µs | 142.30 µs |
| Weighted wide power | Zipf | 324.11 µs | 13,209.76 µs | 4,003.46 µs | 297.92 µs |

Uniform mixed and wide weighted data still cost 2.6–2.8× the corresponding upstream time in the matched isolates. The final modular verifier measured 155.78 and 143.84 µs for those cases over three samples in its separate run. Dense weighted replay requires 972,015 bytes of caller workspace at 1,000 keys, including alignment. The implementation caps dense replay workspace at 1 MiB and uses the same exact arithmetic with sparse replay if the workspace cap or the resource prevents a dense allocation. Public native fixtures checked dense replay, compact-RMM fallback, caller spans, and captured graph replay in both weighting modes. [Matched timing medians](results/gb300-2026-12-03/round12-q52-family-timings.csv)

## Eleventh full sweep

**753/777 cases met the 10% upstream limit.** This build samples frequent FP32 keys for 16-column reductions, gathers weighted 256-column rows in a fixed order and shortens FP64 integer rounding. Every timing uses the original allocator-backed API. RAFT also exposes the optional caller-owned workspace through a separately named function that preserves legacy function-pointer deduction. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round11-medians.csv) · [All timings](results/gb300-2026-12-03/round11-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round11-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round11-cuml.png) | 512/512 | 0.719× | 1.081× | [Ada and GB10](results/gb300-2026-12-03/round11-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round11-cuvs.png) | 216/240 | 0.728× | 6.661× | [Ada and GB10](results/gb300-2026-12-03/round11-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round11-training.png) | 25/25 | 0.904× | 1.080× | [B100 and H100](results/gb300-2026-12-03/round11-training.png) |

The largest slowdown was the weighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 181.6 µs versus 27.3 µs upstream.

<!-- round11-focused-results -->
The focused heatmap compares the reviewed PR and the fork at 1,000 and 10,000 keys, using each run’s paired upstream median. Four additional interleaved rounds independently confirmed the FP64 change. At 10,000 uniform keys and 16 columns, weighted time fell from 146.37 to 139.60 µs, against 66.14 µs upstream. The corresponding unweighted times were 122.67, 116.86 and 64.13 µs. Both builds failed the 10% limit on these uniform inputs. On the GB300 and Ada, all six public-workspace fixtures passed. Each of nine forced allocation failures per GPU reproduced the complete ordinary 256-column output. [Reviewed PR and fork heatmap](results/gb300-2026-12-03/round11-cuvs-reviewed-focus.png) · [Rotated medians](results/gb300-2026-12-03/narrow-rounding-medians.csv) · [Raw rechecks](results/gb300-2026-12-03/narrow-rounding-rechecks.zip) · [Workspace and fallback fixtures](results/gb300-2026-12-03/round11-workspace-fallback.zip)

<!-- round11-complement -->
A second counterbalanced experiment covered all 14 cuVS cases targeted by the three changed kernels. Each arm ran 20 repetitions in each of four rounds. For the two weighted FP32 10-key, 256-column cases, the GB300 and Ada agreed on all 5,120 output words. Compared with the independent CPU exact-product sum, the largest absolute error divided by FP32 epsilon times the sum of absolute products was 0.0149 for uniform keys and 0.0163 for Zipf keys. The normalized error measures forward accuracy even when signed products cancel. [Paired medians](results/gb300-2026-12-03/round11-changed-cases.csv) · [All four rounds](results/gb300-2026-12-03/round11-changed-cases.zip) · [Per-cell numerical results and inputs generator](results/gb300-2026-12-03/round11-tile-accuracy.zip)

The FP32 16-column heatmap compares the measured scatter, sort and gather alternatives at both key counts. The numerical fixture archive includes 20 successful native adversarial runs and an independent exact oracle for all 32 FP64 input-family and parameter combinations tested with the dense four-replica kernel. [Kernel heatmap](results/gb300-2026-12-03/fp32-c16-followups.png) · [Medians](results/gb300-2026-12-03/fp32-c16-followups.csv) · [Numerical fixtures and outputs](results/gb300-2026-12-03/followup-numerical-checks.zip)

<!-- round11-recheck -->
Four fresh, order-balanced rounds repeated all 27 cases initially above 1.06× upstream. The pooled medians exceeded the 10% limit for 0 of 1 rechecked cuML reductions, 25 of 25 cuVS reductions and 0 of 1 balanced fits. [Per-round medians](results/gb300-2026-12-03/round11-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round11-recheck-samples.csv.gz)

<!-- round11-direct-checks -->
The eleventh build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 77 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The eleventh build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round11-direct-checks.zip)

## Tenth full sweep

**752/777 cases met the 10% upstream limit.** This build adds a RAFT workspace-size query and an overload for reusable device storage. All three grids used the existing allocator-backed call. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round10-medians.csv) · [All timings](results/gb300-2026-12-03/round10-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round10-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round10-cuml.png) | 512/512 | 0.715× | 1.051× | [Ada and GB10](results/gb300-2026-12-03/round10-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round10-cuvs.png) | 215/240 | 0.745× | 5.731× | [Ada and GB10](results/gb300-2026-12-03/round10-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round10-training.png) | 25/25 | 0.902× | 1.045× | [B100 and H100](results/gb300-2026-12-03/round10-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 150.3 µs versus 26.2 µs upstream.

<!-- round10-recheck -->
Four fresh, order-balanced rounds repeated all 27 cases initially above 1.06× upstream. The pooled medians exceeded the 10% limit for 0 of 0 rechecked cuML reductions, 26 of 27 cuVS reductions and 0 of 0 balanced fits. [Per-round medians](results/gb300-2026-12-03/round10-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round10-recheck-samples.csv.gz)

<!-- round10-direct-checks -->
The tenth build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 72 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The tenth build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round10-direct-checks.zip)

<!-- round10-workspace -->
A separate public-API experiment measured 18 narrow shapes with 20 repetitions per arm and an explicit caller-owned RAFT workspace. For weighted FP32 with 10,000 uniform keys and one column, the isolated default, workspace and upstream medians were 29.30, 23.20 and 19.07 µs. With four columns they were 45.74, 37.50 and 19.66 µs. Setup time is recorded separately. All candidate arms produced identical bytes in every case. The retained arena materially affected the paired default timing, so the isolated process medians are used here. The 777-case gate above uses the default API. [Workspace heatmap](results/gb300-2026-12-03/round10-workspace.png) · [Workspace timings](results/gb300-2026-12-03/round10-workspace-medians.csv) · [Raw samples, source and API checks](results/gb300-2026-12-03/round10-workspace-evidence.zip)

## Ninth full sweep

**749/777 cases met the 10% upstream limit.** This build uses checked key panels for FP32, shards frequent FP64 keys at 16 columns, and validates the complete key before compact FP32 accumulation and replay. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round9-medians.csv) · [All timings](results/gb300-2026-12-03/round9-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round9-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round9-cuml.png) | 512/512 | 0.715× | 1.097× | [Ada and GB10](results/gb300-2026-12-03/round9-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round9-cuvs.png) | 212/240 | 0.736× | 5.818× | [Ada and GB10](results/gb300-2026-12-03/round9-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round9-training.png) | 25/25 | 0.897× | 1.061× | [B100 and H100](results/gb300-2026-12-03/round9-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 152.6 µs versus 26.2 µs upstream.

<!-- round9-components -->
At 100 uniform keys and 128 columns, unweighted FP32 fell from 666.7 to 480.0 µs with the checked key-panel accessor. At 10,000 uniform keys and 16 columns, weighted FP64 fell from 180.6 to 147.0 µs with sharded accumulators for frequent keys. Upstream took 66.2 µs. The 24 targeted outputs matched their isolated native implementations. The compact FP32 update also checks the full label width in both accumulation and replay. [Targeted cases](results/gb300-2026-12-03/round9-component-medians.csv) · [Independent checks and individual timings](results/gb300-2026-12-03/round9-component-checks.zip)

<!-- round9-recheck -->
Four fresh, order-balanced rounds repeated all 32 cases initially above 1.06× upstream. The pooled medians exceeded the 10% limit for 0 of 1 rechecked cuML reductions, 27 of 30 cuVS reductions and 0 of 1 balanced fits. [Per-round medians](results/gb300-2026-12-03/round9-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round9-recheck-samples.csv.gz)

<!-- round9-direct-checks -->
The ninth build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 71 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The ninth build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round9-direct-checks.zip)

## Eighth full sweep

**751/777 cases met the 10% upstream limit.** The new unweighted one- and four-column FP64 kernel sums three integer limbs and replays values outside its exponent range. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round8-medians.csv) · [All timings](results/gb300-2026-12-03/round8-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round8-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round8-cuml.png) | 512/512 | 0.720× | 1.066× | [Ada and GB10](results/gb300-2026-12-03/round8-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round8-cuvs.png) | 214/240 | 0.746× | 6.031× | [Ada and GB10](results/gb300-2026-12-03/round8-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round8-training.png) | 25/25 | 0.907× | 1.074× | [B100 and H100](results/gb300-2026-12-03/round8-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 158.0 µs versus 26.2 µs upstream.

<!-- round8-three-limb -->
The three-limb build reduced time on all eight unweighted FP64 cases it dispatches. At 10,000 uniform keys and four columns, its median fell from 131.1 to 43.2 µs against 22.9 µs upstream. On the four Zipf cases it finished faster than upstream. In a separate frozen-executable run, all 32 combinations of input family, distribution, key count and width matched independently rounded integer-oracle results over ten repetitions. At the same four-column uniform shape, full-mantissa inputs took 46.2 µs and wide-exponent inputs took 889.9 µs. [Input families and numerical checks](results/gb300-2026-12-03/fp64-input-families.csv)

<!-- round8-recheck -->
Four fresh, order-balanced rounds repeated all 29 cases initially above 1.06× upstream. The pooled medians exceeded the 10% limit for 0 of 1 rechecked cuML reductions, 25 of 27 cuVS reductions and 0 of 1 balanced fits. [Per-round medians](results/gb300-2026-12-03/round8-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round8-recheck-samples.csv.gz)

<!-- round8-direct-checks -->
The eighth build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 68 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The eighth build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round8-direct-checks.zip)

<!-- round8-workspace -->
A separate public-API experiment measured 18 narrow shapes with 20 repetitions per arm and an explicit caller-owned RAFT workspace. For weighted FP32 with 10,000 uniform keys and one column, the isolated default, workspace and upstream medians were 27.33, 20.13 and 19.07 µs. With four columns they were 45.39, 37.50 and 19.06 µs. Setup time is recorded separately. All candidate arms produced identical bytes in every case. The retained arena materially affected the paired default timing, so the isolated process medians are used here. The 777-case gate above uses the default API. [Workspace heatmap](results/gb300-2026-12-03/round8-workspace.png) · [Workspace timings](results/gb300-2026-12-03/round8-workspace-medians.csv) · [Raw samples, source and API checks](results/gb300-2026-12-03/round8-workspace-evidence.zip)

## Seventh full sweep

**750/777 cases met the 10% upstream limit.** This build selects between two exact four-column FP32 kernels using a sample of the labels. It also uses a fixed row order for the 100- and 128-column key panels. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round7-medians.csv) · [All timings](results/gb300-2026-12-03/round7-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round7-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round7-cuml.png) | 511/512 | 0.716× | 1.100× | [Ada and GB10](results/gb300-2026-12-03/round7-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round7-cuvs.png) | 214/240 | 0.767× | 6.435× | [Ada and GB10](results/gb300-2026-12-03/round7-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round7-training.png) | 25/25 | 0.900× | 1.080× | [B100 and H100](results/gb300-2026-12-03/round7-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 162.2 µs versus 25.2 µs upstream.

<!-- round7-recheck -->
Four fresh, order-balanced rounds repeated all 36 cases initially above 1.06× upstream. The pooled medians exceeded the 10% limit for 0 of 2 rechecked cuML reductions, 23 of 31 cuVS reductions and 0 of 3 balanced fits. [Per-round medians](results/gb300-2026-12-03/round7-recheck-medians.csv) · [Fresh samples](results/gb300-2026-12-03/round7-recheck-samples.csv.gz)

<!-- round7-direct-checks -->
The seventh build produced the same fingerprints on the GB300 and Ada for all 752 reductions. The Ada materialized 720 inputs and generated the remaining 32 full-size inputs on demand. The native unit build passed 66 tests. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The seventh build also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round7-direct-checks.zip)

<!-- round7-reviewed-source -->
The source on the fork includes a subsequent correction to the FP64 residual kernel. It now checks a 64-bit label before narrowing it. The regression test uses a label of 2³² + 3, which previously contributed to valid key 3. The corrected source passed all 67 native tests, including both output-reset modes for this case. On 16 narrow FP64 grid cases, the corrected and frozen seventh builds produced identical fingerprints across 20 timed samples each. The 777-case table above uses the frozen seventh build. [Corrected source, regression fixture and paired timings](results/gb300-2026-12-03/round7-reviewed-source-checks.zip)

## Sixth full sweep

**749/777 cases met the 10% upstream limit.** This revision combines exact four-column FP32 accumulation, a certified weighted FP64 reduction and the wide-feature fit kernel. It uses stream-ordered scratch for eligible large allocations on the stock allocator. The GB300 sweep collected 30,330 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round6-medians.csv) · [All timings](results/gb300-2026-12-03/round6-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round6-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round6-cuml.png) | 511/512 | 0.721× | 1.281× | [Ada and GB10](results/gb300-2026-12-03/round6-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round6-cuvs.png) | 213/240 | 0.769× | 5.806× | [Ada and GB10](results/gb300-2026-12-03/round6-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round6-training.png) | 25/25 | 0.913× | 1.076× | [B100 and H100](results/gb300-2026-12-03/round6-training.png) |

The largest slowdown was the unweighted uniform FP64 reduction at 10,000 keys and 4 columns. It took 132.4 µs versus 22.8 µs upstream.

<!-- round6-direct-checks -->
The round6-planes reduction matched the Ada result on 48 targeted full-size shapes. The native unit build passed 65 tests with the same CUDA headers. All 752 native reductions matched their sweep fingerprint in five additional byte-for-byte comparisons. The promoted wide-feature build in `49ae71f8` also reproduced the complete centroid arrays over three fits at all 25 shapes on the GB300. [Numerical checks and exact test source](results/gb300-2026-12-03/round6-direct-checks.zip)

## Fifth full sweep

**748/777 cases met the 10% upstream limit.** This candidate adds unweighted FP64 values on a fixed lattice and replays exceptional cells. The paired controls are upstream b74966fb and the fourth-sweep kernels. The GB300 sweep collected 45,495 unprofiled timings. All 752 candidate reductions matched their warm-up and final-sample fingerprints. [Case medians](results/gb300-2026-12-03/round5-medians.csv) · [All timings](results/gb300-2026-12-03/round5-timings.csv.gz) · [Compiled source and GPU telemetry](results/gb300-2026-12-03/round5-build.zip)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round5-cuml.png) | 511/512 | 0.720× | 1.193× | [Ada and GB10](results/gb300-2026-12-03/round5-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round5-cuvs.png) | 214/240 | 0.801× | 10.672× | [Ada and GB10](results/gb300-2026-12-03/round5-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round5-training.png) | 23/25 | 0.913× | 1.150× | [B100 and H100](results/gb300-2026-12-03/round5-training.png) |

The largest slowdown was the unweighted uniform FP32 reduction at 10,000 keys and 16 columns. It took 290.6 µs versus 27.2 µs upstream.

On the eight unweighted narrow FP64 cases, the candidate met the gate in 6 cases and the paired fourth-sweep control in 4. At 10,000 keys and four uniform columns, the medians were 32.7 µs for the candidate, 131.2 µs for the control, and 22.7 µs upstream. This input generator produces multiples of 2⁻⁵². The additive fast path has a separate exact replay for off-lattice inputs. The source archive preserves this experimental revision.

## Fourth full sweep

**745/777 cases met the 10% upstream limit.** This GB300 run paired the core production kernels with NVIDIA/raft `b74966fb` in rotated order. It recorded 30,330 unprofiled samples and used the same per-case median gate as the third sweep. [All case medians](results/gb300-2026-12-03/round4-medians.csv) · [Timing samples](results/gb300-2026-12-03/round4-timings.csv.gz) · [Measured source patch](results/gb300-2026-12-03/round4-kernel.patch.gz)

| Grid | Within 10% | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML reductions](results/gb300-2026-12-03/round4-cuml.png) | 509/512 | 0.731× | 1.249× | [Ada and GB10](results/gb300-2026-12-03/round4-cuml-history.png) |
| [cuVS reductions](results/gb300-2026-12-03/round4-cuvs.png) | 211/240 | 0.817× | 9.473× | [Ada and GB10](results/gb300-2026-12-03/round4-cuvs-history.png) |
| [Balanced fits](results/gb300-2026-12-03/round4-training.png) | 25/25 | 0.915× | 1.094× | [B100 and H100](results/gb300-2026-12-03/round4-training.png) |

The largest relative slowdown was weighted uniform FP32 at 10,000 keys and 4 columns. It took 180.7 µs against 19.1 µs upstream. All 752 reductions produced matching warm-up and final-sample hashes. The Ada comparison matched all 720 materialized inputs and all 32 procedural inputs. The 32 used the extreme-product revision; its changes apply to weighted narrow FP64 and leave the tested wide reductions on the verified arithmetic path. [Per-shape numerical evidence](results/gb300-2026-12-03/round4-reproducibility.csv)

A separate GB300 verification ran five byte-for-byte comparisons at each of the 752 reduction shapes. All matched each other and the full-sweep fingerprints. Three complete fits also produced identical centroid arrays at all 25 training shapes on the GB300. [Direct reduction checks](results/gb300-2026-12-03/round4-bytewise-reductions.csv) · [Training fingerprints](results/gb300-2026-12-03/round4-training-repeatability.csv)

## Native GB300 full-array accuracy

The checker covered 736 variant and shape pairs with 1,000,000 rows per pair and seed 3208. Every output cell was compared with the exact CPU sum of individually rounded products. The CUDA harness byte-compared all three timed calls with the warm-up before saving one output array for each check. The round-four core covers 512 cuML and 64 cuVS shapes. Each pilot was checked on 16 cuVS shapes for its dtype, with 1,000 or 10,000 keys, 1 or 4 columns, both key distributions and both weighting modes.

Scaled error is absolute error divided by machine epsilon times the sum of absolute rounded products. Each case percentile uses nearest rank over finite outputs with positive norm. The p95 and p99 columns show the largest respective case percentiles in each row. Max scaled error and threshold counts cover individual output cells across the listed cases. Pooled percentiles would require per-element records.

| Variant | Grid | Type | Cases | Cells | Exact rounded matches | Max case p95 | Max case p99 | Max scaled error | >1 / >8 / >32 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round4-core-corrected` | cuml | FP32 | 256 | 231,540 | 42,743 | 0.053904 | 0.080981 | 0.19476 | 0 / 0 / 0 |
| `round4-core-corrected` | cuml | FP64 | 256 | 231,540 | 32,489 | 0.11499 | 0.16676 | 0.31695 | 0 / 0 / 0 |
| `round4-core-corrected` | cuvs | FP32 | 32 | 3,740,000 | 1,835,479 | 0.32224 | 0.46961 | 1.2538 | 29 / 0 / 0 |
| `round4-core-corrected` | cuvs | FP64 | 32 | 3,740,000 | 1,250,646 | 0.40419 | 0.62949 | 2.4391 | 1,844 / 0 / 0 |
| `dp-certified54-extended` | cuvs | FP64 | 16 | 220,000 | 196,370 | 0.14577 | 0.23658 | 2.1902 | 1 / 0 / 0 |
| `fp-signed-vector-q18-parallel-replay` | cuvs | FP32 | 16 | 220,000 | 143,326 | 9.1032 | 13.682 | 31.197 | 52,994 / 2,964 / 0 |
| `fp-signed-vector-q18-window-replay` | cuvs | FP32 | 16 | 220,000 | 143,326 | 9.1032 | 13.682 | 31.197 | 52,994 / 2,964 / 0 |
| `round6-planes` | cuvs | FP32 | 16 | 220,000 | 220,000 | 0.1459 | 0.23899 | 0.49722 | 0 / 0 / 0 |
| `fp-q23-carry-scalar` | cuvs | FP32 | 16 | 220,000 | 169,641 | 0.31524 | 0.47667 | 3.607 | 5 / 0 / 0 |
| `fp-q23-carry-exact` | cuvs | FP32 | 16 | 220,000 | 220,000 | 0.1459 | 0.23899 | 0.49722 | 0 / 0 / 0 |
| `dp-c1-vector-limbs` | cuvs | FP64 | 16 | 220,000 | 166,780 | 1.1996 | 1.8505 | 4.1748 | 1,646 / 0 / 0 |
| `dp-coop-wrap` | cuvs | FP64 | 16 | 220,000 | 217,765 | 0.14577 | 0.23658 | 0.49787 | 0 / 0 / 0 |
| `fp-cooperative-half` | cuvs | FP32 | 16 | 220,000 | 220,000 | 0.1459 | 0.23899 | 0.49722 | 0 / 0 / 0 |
| `dp-coop-wide-keys` | cuvs | FP64 | 16 | 220,000 | 220,000 | 0.14577 | 0.23658 | 0.49787 | 0 / 0 / 0 |

All runs in the table had finite outputs and preserved canonical positive zero for empty cells. The separate FP64 input CLI check matched all 32 GB300 fingerprints to Ada and the independent CPU oracle across lattice, full-mantissa, mixed-power and wide-power inputs. It also passed eight legacy invocations and four invalid-option checks.
The two q18 replay variants share all 16 output fingerprints.
The public FP64 zero-background fixture passed 32 scenarios and 880,000 output-word comparisons per build across dense and reversed padded layouts. The q54 candidate differed from the exact control at four intended witness cells in each of the eight weighted-reset scenarios.
The public FP64 active-background fixture passed 32 scenarios and 880,000 output-word comparisons per build across dense and reversed padded layouts. The q54 candidate differed from the exact control at four intended witness cells in each of the eight weighted-reset scenarios.

[Per-case metrics](results/gb300-2026-12-03/observed-native-accuracy-cases.csv) · [Grouped metrics](results/gb300-2026-12-03/observed-native-accuracy-summary.csv) · [Raw checker JSONL, reference fingerprints and reproducibility bundle](results/gb300-2026-12-03/observed-native-accuracy.zip)

## FP64 performance outside the review input lattice

A separate GB300 experiment changed the distribution of input values while retaining one million rows, the same labels, and the same key and column counts. At 10,000 keys and four columns with uniform labels, the fifth-sweep additive kernel took 31.4 µs on the fixed lattice and 10.67 ms on full-mantissa binary64 inputs. The fourth-sweep kernel with the overflow repair took 131.9 µs on full-mantissa inputs. Indexed replay reduced the full-mantissa time to 300.3 µs. Its unconditional index storage also costs time on the original lattice. A clustered three-limb accumulator reduced the full-mantissa time to 47.3 µs on uniform labels and 198.8 µs on Zipf labels. With exponents spread from −1000 to 1000, its uniform time increased to 888.6 µs. The ordinary additive path remains an experiment. [Heatmaps across four input families](results/gb300-2026-12-03/fp64-input-families.png)

Every measured fork variant matched the independently rounded full-array oracle on every one of its 32 shapes. The oracle checks all output bits. The timings distinguish performance changes between arithmetic paths that produce the same values. [Medians and numerical checks](results/gb300-2026-12-03/fp64-input-families.csv) · [Raw native timings, source and independent oracle](results/gb300-2026-12-03/fp64-input-families.zip)

## Exact CPU reference for 576 reduction shapes

A CPU implementation accumulates the seeded products in signed 128-bit integers and rounds once to the output type. It covers every output in all 512 cuML shapes and in 64 cuVS shapes at 1,000 and 10,000 keys with 1, 4, 16 and 64 columns. It computes separate references for rounding each product before summing and for summing the exact products. These choices differ in at least one output cell for all 32 weighted cuVS shapes and 248 of 256 weighted cuML shapes. [Rebuildable CPU oracle and test fixtures](results/gb300-2026-12-03/cpu-exact-reference.zip)

On the GB300, both the fixed-point and two-plane FP32 ablations matched the rounded-product reference in every output of all 32 targeted FP32 cuVS shapes. A different fingerprint for a fixed-order floating-point tree records a numerical difference from that reference. The fingerprint alone does not quantify the error. [Fourth-sweep full-array fingerprints](results/gb300-2026-12-03/round4-exact-oracle-comparison.csv)

## Finite FP64 sums across intermediate overflow

Two RAFT fixes preserve finite results through overflow in the narrow FP64 kernels. One retains the full significand and exponent for exceptional finite products. The other accumulates a pre-existing output in the exact replay before the final rounding and detects nonfinite intermediate sums in the bucket reduction. A four-column shuffle example returned `DBL_MAX` at reviewed `315cede8`, infinity at fork `77285ce1`, and `DBL_MAX` again at `80880708`.

The fixed modular code matched all 80 public-API oracle cases on both the GB300 and RTX 1000 Ada. Both devices returned identical values at the tested cells and preserved the empty and neighboring keys. On Ada, the previous fork matched 44 cases and the reviewed PR matched 38. Eight reviewed differences involved NaN bit patterns. All 62 CUDA reduction tests passed on each GPU at the fixed checkpoint. [Source, per-device audit results, build instructions and test logs](results/gb300-2026-12-03/fp64-overflow-audit.zip)

## Nsight kernel measurements

At 1,000 uniform keys and 4 weighted FP32 columns, the independent end-to-end median was 32.83 µs against 33.97 µs upstream. Systems measured 19.55 versus 28.90 µs of GPU kernel activity.

At 1,000 uniform keys and 1 weighted FP64 column, the independent end-to-end median was 42.37 µs against 53.89 µs upstream. Systems measured 34.98 versus 48.32 µs of GPU kernel activity.

At 10,000 uniform keys and 16 weighted FP32 columns, the independent end-to-end median was 132.69 µs against 27.20 µs upstream. Systems measured 59.42 versus 21.79 µs of GPU kernel activity. Compute measured 41.41 versus 20.77 µs in the main kernels, and 1.84 versus 3.56 TB/s of DRAM traffic. It counted 32.37 million executed warp instructions for the round-twelve kernel and 10.25 million upstream. DRAM reads were 74.58 MB versus 72.65 MB. Systems recorded 11.52 MB of device clears for the round-twelve path and 0.64 MB upstream. The capture retains paired instruction, scheduler, stall, memory and launch counters. [Round 12 profiles, GPU stages, counters and exact build manifest](results/gb300-2026-12-03/nsight-round12-matched.zip)

<!-- round12-instrumented-timeline -->
In the matched weighted 16-column Systems traces, the four fork kernels and two clears totaled 64.256 µs of GPU activity versus 23.072 µs upstream. The allocator call fell between the two clears. Instrumentation increased the measured end-to-end event interval to 3,941.216 µs on the fork and 749.056 µs upstream, so those trace gaps cannot quantify allocation overhead in the unprofiled 132.688 and 27.200 µs timings. [Event timeline, query and allocator controls](results/gb300-2026-12-03/round12-weighted-c16-timeline.zip)

The archive includes 45 GB300 scenarios with original Nsight Systems and Compute reports and their CSV exports. Times in this section come from instrumented captures. The heatmap gates use independent, unprofiled CUDA-event timings. [Native reports with SHA-256 manifest](results/gb300-2026-12-03/nsight-reports.tar.gz) · [Systems breakdown](results/gb300-2026-12-03/nsight-systems-summary.csv) · [Compute counters](results/gb300-2026-12-03/nsight-compute-summary.csv)

At 10,000 keys and four weighted FP64 columns, upstream launched one scatter kernel. Systems measured 18.08 µs and Compute measured 2.37 TB/s of DRAM traffic on uniform keys. At 64 weighted FP32 columns the third-sweep CSR gather alone took 75.4 µs, with another 65.0 µs across the sort, offset, scan and input-preparation kernels. Compute measured 3.83 TB/s in the gather. The paired unprofiled upstream time at this width is about 74 µs. Improving only the host allocation would leave the gather and sorting work on the GPU.

At 10,000 keys and four weighted FP32 columns, the original four-column bin scatter took 674.3 µs on Zipf labels. Its busiest L2 partition reached 82.0% of peak throughput while the partition average was 2.43% and DRAM traffic was 36.1 GB/s. These counters are consistent with many updates targeting a few hot cells. Compact bins reduced the scatter to 131.5 µs on Zipf. On uniform keys, the compensated four-column prototype took 36.2 µs in its accumulation kernel. The upstream scatter took 13.7 µs in Systems and the paired upstream reduction took about 19 µs end to end.

On 10,000 keys and four weighted FP32 columns, the round-seven hybrid’s uniform capture spent 20.22 µs in scatter and 5.09 µs in initialization. On Zipf labels, the resident cluster kernel took 133.98 µs.

At 10,000 uniform keys, the 16-column weighted FP32 row-certificate scatter took 87.17 µs. The separate 64-column indexed prototype spent 312.77 µs in its main gather and 1.31 µs in its hot-part gather. Compute captured the hot-part gather.

On weighted inputs with 10,000 uniform keys, the four-column FP64 cooperative kernel took 56.96 µs, the 16-column FP32 grouped scatter took 62.72 µs, and the 16-column FP64 cooperative kernel took 149.92 µs.

With 100 uniform keys and 128 weighted FP32 columns, the original `rrbk_c128_panel_partials` and integrated `rrbk_key_panel_partials` took 360.55 µs and 641.76 µs in matched Systems captures. Both used a 128 × 5 × 1 grid, 96-thread blocks, 8 × 1 × 1 CTA clusters and 30,720 bytes of dynamic shared memory per block. Compute and the Systems SQLite launch records agree on that geometry and on 64 versus 69 registers per thread. Compute measured 1.46 versus 0.82 TB/s of DRAM traffic, with active warps at about 20% of peak in both captures. The integrated replay kernel took 1.54 µs. Both reductions produced fingerprint `4823fb481e7e4260`. [SQLite captures, `query.sql`, full mangled symbols and SHA-256 manifest](results/gb300-2026-12-03/nsight-panel-launch-evidence.zip)

At 10,000 uniform keys and 16 weighted FP64 columns, the round-nine scatter took 99.26 µs and the integer-rounding isolate took 92.06 µs in Systems. Compute measured 101.25 and 94.94 µs, with about 93% active warps in both captures. The paired unprofiled medians were 149.44 and 140.56 µs against 67.17 µs upstream. Both builds produced fingerprint `177baf1b778d79d0`.

With the same key count and width, the round-nine unweighted FP32 bins used 66.34 µs for scatter, 8.13 µs for finalization and 4.58 µs across device clears. Its paired end-to-end median was 152.56 µs against 26.22 µs upstream. The separate weighted FP32 distributed-shared-memory trial spent 380.93 µs in its clustered kernel and 7.97 µs in the two remaining kernels. Compute confirmed 512-thread CTAs in eight-CTA clusters, 160,000 bytes of dynamic shared memory per CTA and 25.0% of peak active warps. Its paired unprofiled median was 466.42 µs against 27.23 µs upstream. [C16 kernel breakdown, launch geometry and build hashes](results/gb300-2026-12-03/nsight-c16-comparison.csv)

The promoted round-eleven FP32 kernels were profiled with one million weighted rows and separate upstream captures at the same shapes. At 10 uniform keys and 256 columns, `rrbk_c256_tile_masks` took 208.23 µs and total GPU kernel activity was 253.06 µs versus 211.65 µs upstream. The independent end-to-end median fell from 792.88 to 334.77 µs. At 1,000 Zipf keys and 16 columns, `rrbk_compact_hotdir::scatter` took 84.38 µs and total kernel activity fell from 365.89 to 99.81 µs. The corresponding end-to-end median fell from 371.33 to 120.11 µs. Compute targeted one main kernel per capture. Device clears and CUDA host calls have separate stage records. [Driver, profile scopes, GPU stages and native build manifest](results/gb300-2026-12-03/nsight-round11-promoted.zip)

A separate scatter control used the same million rows, weights, keys and four columns with output storage allocated before timing. On uniform keys, native FP32 vector atomics took 17.06 µs. Integer64 atomics took 35.49 µs with one thread per row and 19.07 µs with one thread per element. On Zipf those three times were 223.90, 797.36 and 174.59 µs. The control includes clearing the output and issuing the scatter. The end-to-end RAFT timings also include any workspace, conversion and deterministic finalization. [All 560 scatter samples, seven operations and exact source](results/gb300-2026-12-03/four-column-atomic-control.zip)

<!-- device-heap-control -->
On the GB300, a cooperative kernel that allocated and freed its own scratch on the stock device heap spent 6.72 µs in allocation and 5.34 µs in free at 80,000 bytes. Against the same preallocated kernel, the median device-body cost increased by 13.06 µs at 80,000 bytes and 15.17 µs at 320,000 bytes. [GB300 and Ada allocation controls](results/gb300-2026-12-03/stock-device-heap.zip)

<!-- atomic-width -->
A broader control timed output clearing and scatter across 64 combinations of width, key count, input type, label distribution and weighting. At 10,000 uniform keys and 16 weighted FP32 columns, native four-wide FP32 atomics took 25.25 µs. Unreturned scalar 32-bit and 64-bit integer atomics took 43.65 and 45.71 µs. The full upstream reduction took 27.26 µs. At four columns, the 64-bit integer control took 19.06 µs, leaving a much smaller gap to the native vector control at 19.04 µs. The raw operations exclude workspace allocation, deterministic conversion and replay. [All 5,600 GB300 timings, carry counts, sources and native build](results/gb300-2026-12-03/atomic-width-evidence.zip)

<!-- fp32-vector-certificate -->
A second FP32 control checked how much work a reproducible four-wide scatter could afford. For 10,000 uniform keys and 16 weighted columns, a flat native float4 scatter and clear took 33.2 µs. Assigning each four-column group of a row to a lane took 42.6 µs. Adding 16 shards and a packed integer range and accuracy check took 51.8 µs before final reduction or replay. [Eight shapes, 480 GB300 samples, Ada controls and exact sources](results/gb300-2026-12-03/fp32-vector-certificate.zip)

## Effect of the allocator on the seventh build

The GB300 ran five builds at 15 shapes, with 20 interleaved measurements per allocator. Each build used the same RAFT call in all three arms. All four deterministic builds produced identical fingerprints across the three allocators at every shape. The private pool was prewarmed to 64 MiB and the same-stream arena reserved 64 MiB. The table excludes setup time, which is recorded in the archive. These supplemental measurements leave the default-allocator gate unchanged.

Median time in µs at one million rows and 10,000 uniform keys, with weights.

| Input | Columns | Upstream default | Seventh default | Private pool | Arena |
|---|---:|---:|---:|---:|---:|
| FP32 | 1 | 19.07 | 26.77 | 21.15 | 20.13 |
| FP32 | 4 | 19.07 | 44.48 | 38.59 | 37.52 |
| FP32 | 16 | 27.26 | 261.38 | 87.30 | 84.11 |
| FP64 | 1 | 23.17 | 38.74 | 33.36 | 32.24 |
| FP64 | 4 | 23.17 | 64.88 | 58.02 | 56.90 |
| FP64 | 16 | 67.17 | 278.59 | 119.63 | 115.86 |

[4,500 native samples, setup costs, memory high-water marks and build sources](results/gb300-2026-12-03/allocator-sensitivity.zip)

## Third full sweep, December 3

**746 of 777 cases met the 10% upstream limit. All 25 balanced training fits passed.** The GB300 ran upstream `b74966fb`, reviewed PR head `315cede8`, and the revised RAFT kernels in rotated order. The closest training fit was 10,000 clusters by 128 features, at 262.7 ms versus 239.5 ms upstream (1.0965×). The reviewed PR exceeded the limit in 14 of the 25 fits in this sweep. [45,495 timing samples](results/gb300-2026-12-03/round3-timings.csv.gz) · [Case medians](results/gb300-2026-12-03/round3-medians.csv)

Four counterbalanced rechecks covered every third-sweep case above 1.06× upstream. Of those 42 cases, 28 exceeded 1.10× in the pooled fresh samples, including 25 that exceeded 1.10× in all four rounds. The FP32 weighted 10,000-key, four-column uniform case exceeded the limit every time (pooled 9.71×). The 10,000-cluster, 128-feature fit measured 1.088× pooled and exceeded 1.10× once. [Per-round medians](results/gb300-2026-12-03/round3-recheck-medians.csv) · [All recheck samples](results/gb300-2026-12-03/round3-recheck-samples.csv.gz)

| Grid | Within 10% of upstream | Geometric mean time / upstream | Worst time / upstream | Comparison with the published review |
|---|---:|---:|---:|---|
| [cuML reduction](results/gb300-2026-12-03/round3-cuml.png) | 509 / 512 | 0.737× | 1.528× | [RTX 6000 Ada, GB10, GB300](results/gb300-2026-12-03/round3-cuml-history.png) |
| [cuVS reduction](results/gb300-2026-12-03/round3-cuvs.png) | 212 / 240 | 0.820× | 9.302× | [RTX 6000 Ada, GB10, GB300](results/gb300-2026-12-03/round3-cuvs-history.png) |
| Balanced k-means | 25 / 25 | 0.913× | 1.097× | [B100, H100, GB300](results/gb300-2026-12-03/round3-training.png) |

The costliest relative regression was weighted uniform FP32 at 10,000 keys and four columns. It took **177.4 µs** versus **19.1 µs** upstream. At the same shape, the revised weighted FP64 path took 134.0 µs versus 23.1 µs upstream. Weighted uniform FP32 at 16 columns also missed, taking 232.9 µs versus 27.2 µs. The three cuML misses were unweighted Zipf FP64 at 128 × 64, weighted Zipf FP64 at 64 × 32, and unweighted uniform FP32 at 64 × 64. Ratios use 20 cold-cache repetitions per reduction and five complete fits per training configuration.

The revised kernels use fixed-order clustered partials for small key counts, compact integer bins and exact FP64 residual replay for narrow reductions, and shared row lists for short training reductions. All 752 reduction cases matched their warm-up fingerprints on the GB300. An independent Ada build matched all 720 full-size reductions within its memory budget. All 55 native CUDA tests passed. The measured header's SHA-256 is `e75f922c5c34848c1f654f7f56576e4cdf0201335871afc34829b9a6c101353c`. [Cross-device reduction comparisons](results/gb300-2026-12-03/round3-reproducibility.csv) · [Exact patch against 248fd2da](results/gb300-2026-12-03/round3-kernel.patch.gz)

An allocation control isolated the default RMM allocation, one small GPU touch, and release. Five independent processes each rotated nine sizes through 20 repetitions per size. The process medians ranged from 4.4–5.2 µs for zero bytes, 11.9–12.7 µs for 1 MiB, and 116.2–122.6 µs for 2 MiB. These timings include the touch kernel. They help explain why reducing temporary storage matters when the upstream reduction completes in 19–23 µs. [Control source and all 900 samples](results/gb300-2026-12-03/allocation-control.zip)

## Wide-feature training refinement

In a paired run of all 25 fits, the core kernels met the 10% limit in 25/25 cases. The wide-feature specialization met it in 24/25. At 100,000 clusters and 3,072 features, median time ratios were 1.091× for the core and 0.987× for the specialization. At 100,000 clusters and 1,536 features they were 1.042× and 0.987×. The wide build missed at ten clusters and 32 features (1.211×); this shape cannot enter the specialization, which requires at least 512 features. The recorded per-case gate includes that timing. [Core heatmap](results/gb300-2026-12-03/training-core.png) · [Wide-feature heatmap](results/gb300-2026-12-03/training-keywide.png) · [Medians](results/gb300-2026-12-03/training-kernels-medians.csv) · [375 timing samples](results/gb300-2026-12-03/training-kernels-timings.csv.gz) · [Core source patch](results/gb300-2026-12-03/training-core.patch.gz) · [Wide source patch](results/gb300-2026-12-03/training-keywide.patch.gz)

### Counterbalanced training recheck

Six additional rounds tested all six run orders of upstream, the core kernels, and the wide-feature specialization on six training configurations. Each entry shows the pooled ratio of 30 complete fits per build and the number of five-fit rounds over the 1.10 limit. The 10-cluster, 32-feature case cannot enter the wide specialization and serves as a control for between-run variation. [Per-round medians](results/gb300-2026-12-03/training-order-recheck-medians.csv) · [540 individual timings](results/gb300-2026-12-03/training-order-recheck-samples.csv.gz)

| Clusters | Features | Core time / upstream | Core rounds over limit | Wide time / upstream | Wide rounds over limit |
|---:|---:|---:|---:|---:|---:|
| 10 | 32 | 1.011× | 0/6 | 1.012× | 0/6 |
| 10,000 | 128 | 1.075× | 0/6 | 1.064× | 0/6 |
| 10,000 | 1,536 | 1.042× | 0/6 | 1.036× | 0/6 |
| 100,000 | 768 | 1.059× | 0/6 | 0.994× | 0/6 |
| 100,000 | 1,536 | 1.089× | 2/6 | 0.936× | 0/6 |
| 100,000 | 3,072 | 1.092× | 0/6 | 0.988× | 0/6 |

### Promoted wide-feature kernel on all 25 fits

The production wide-feature kernel in `49ae71f8` met the 10% limit in **25/25 complete balanced fits** on the GB300. The closest case was 10,000 clusters and 128 features at 255.9 ms versus 241.1 ms upstream (1.061×). The run rotated upstream, the initial wide prototype and the production revision, measuring five fits per build at each shape. All 63 reduction tests also passed on the GB300, including the finite-overflow and wide-label tests. [Heatmap against both review GPUs](results/gb300-2026-12-03/verified-wide-training.png) · [Medians](results/gb300-2026-12-03/verified-wide-training-medians.csv) · [375 fit timings](results/gb300-2026-12-03/verified-wide-training-timings.csv.gz) · [Unit test log](results/gb300-2026-12-03/verified-wide-native-tests.log)

## First differing cluster assignments

In the one-million-row, 32-feature fit with ten final clusters, both GPUs started with the same three coarse centers. The input, initial labels, first RAFT sums, counts, normalized centers, and supplied distance norms matched. On the next assignment, **236 of 1,000,000 labels differed between Ada and GB300**. The next RAFT reduction received those different labels. Both automatic cuVS distance plans selected cuTile TF32. Forcing cuTile reproduced the automatic labels on each GPU and matched all eight fingerprints from its real training trace. With common inputs, forcing CUTLASS gave 267 cross-device label differences and forcing the unfused backend gave 247. [Trace, source, and label arrays](results/gb300-2026-12-03/first-assignment.zip) · [All backend pairs](results/gb300-2026-12-03/first-assignment-backend-pairs.csv) · [FP64 distance reference](results/gb300-2026-12-03/first-assignment-backend-errors.csv)

For the second sweep, all ten end-to-end centroid arrays tested on both GPUs differed even after allowing a permutation of the centers. For 2,048 shared training rows per shape, the relative change in mean squared distance to the nearest final centroid (Ada versus GB300) ranged from **−0.102% to +0.177%**. This is a sampled nearest-center metric. The third sweep also produced repeatable fits on each device and different final centroids on all ten comparable shapes. [Centroid quality heatmap](results/gb300-2026-12-03/round2-centroid-quality.png) · [Measured errors and full-array hashes](results/gb300-2026-12-03/round2-centroid-errors.csv) · [Reproduction scripts](results/gb300-2026-12-03/centroid-comparison-source.zip) · [Third-sweep fingerprints](results/gb300-2026-12-03/round3-centroids.csv)

Two upstream controls tested the original and reviewed builds on the same GPUs. At ten clusters and 32 features both builds repeated on each GPU, and their centroids differed across GPUs. At 1,000 clusters and 128 features the reviewed build also differed across GPUs. Upstream produced different centroids even between repeated fits on the GB300 at this shape. [Upstream and reviewed control fingerprints](results/gb300-2026-12-03/training-upstream-controls.csv)

The 32 direct reduction shapes too large for the Ada's memory also have a separate arithmetic check. A GPU iterator generated every seeded element on demand. The smaller materialized controls matched byte-for-byte in all 32 cases; the full-size procedural runs repeated byte-for-byte, and all 32 output hashes matched the materialized third-sweep GB300 results. These supplement the 720 full-size materialized comparisons. The archive documents the scalar tiled path and the CSR per-column reduction order, and includes the exact tested header and all 640 corresponding GB300 samples. [Procedural verification](results/gb300-2026-12-03/procedural-ada-verification.zip)

## Cross-device balanced training

The second sweep's RAFT reductions produced identical bits on the GB300 and RTX 1000 Ada for all 720 full-size reduction inputs tested on both devices. The end-to-end cuVS training outputs behaved differently. All 25 fits repeated bit for bit on the GB300, and all ten fits tested on Ada repeated there. **Each of those ten centroid arrays differed between devices.** The ten use one million rows, 32 or 128 features, and all five cluster counts. The other 15 training inputs exceeded the Ada verification budget. [Per-fit centroid fingerprints](results/gb300-2026-12-03/round2-centroids.csv)

## Clustered partial sums and short training reductions

The GB300 small-key experiment met the 10% limit for **501 of 512 cuML cases**. Its geometric mean time was 0.740× upstream. All 512 full-size reductions repeated and matched an independent RTX 1000 Ada build bit for bit. This sweep used the eight-block cluster fold whenever its uncompressed temporary exceeded 1 MiB. All 11 misses used a 16 KiB table per block: FP32 at 64 keys × 64 columns and FP64 at 32 × 64 or 64 × 32. The worst was weighted uniform FP64 at 64 × 32, at 480.4 µs versus 238.4 µs upstream. [GB300 heatmap](results/gb300-2026-12-03/small-key-cuml.png) · [Published RTX 6000 Ada and GB10 comparison](results/gb300-2026-12-03/small-key-cuml-history.png) · [Cross-device fingerprints](results/gb300-2026-12-03/small-key-fingerprints.csv)

The shared row-list implementation in commit `cb296de5` met the limit in 18 of 25 full training fits. The reviewed PR met it in 12 of 25 in the same run. Extending the shared lists to wider inputs reduced the 1,000-cluster, 1,536-feature fit to 260.6 ms versus 288.5 ms upstream, and the 1,000-cluster, 3,072-feature fit to 414.0 ms versus 425.1 ms. At 100,000 clusters and 1,536 features, the wider dispatch still took 5.49 s versus 4.25 s. Each timing is the median of five complete fits. [All 25 fits and both review GPUs](results/gb300-2026-12-03/row-list-training.png) · [Full-grid training samples](results/gb300-2026-12-03/row-list-training.csv.gz) · [Targeted width comparisons](results/gb300-2026-12-03/row-list-ablations.csv)

Nsight Systems counted 672 short row-list reductions in the 1,000-cluster, 768-feature fit. Their combined GPU time was 43.64 ms, or 25.2% of kernel time. The fused nearest-neighbor kernel accounted for 48.1%. Nsight Compute measured one row-list launch at 69.86 µs, 56 registers per thread, 15.8% achieved warp occupancy and 1.42 TB/s of DRAM traffic. The unprofiled fit and reduction timings determine performance-gate status. [Nsight Systems kernel and API summaries](results/gb300-2026-12-03/nsys.csv) · [Nsight Compute counters and units](results/gb300-2026-12-03/ncu.csv)

The ablation archive contains unprofiled samples and exact source patches for 329 measured kernel variants. Each patch was reapplied to the recorded base commit and its SHA-256 checked against the compiled header. It includes the full 512-case small-key sweep. Across 724 variant, run and shape combinations tested on both devices, independent RTX 1000 Ada fingerprints matched the GB300 warm-up and final output. [Ablation data and source patches](results/gb300-2026-12-03/ablations.zip) · [Paired cross-device fingerprints](results/gb300-2026-12-03/ablation-cross-device.csv)

## Second full sweep, December 3

**711 of 777 cases met the 10% upstream limit.** This paired GB300 sweep took 20 cold-cache samples per reduction and five complete fits per training shape. The revised kernels use fixed dense-row partitions for small key counts, compact exact FP32 bins, packed FP64 coarse-key sorting, and scratch-free reductions for short, wide training inputs. All changes are in RAFT. [Case medians](results/gb300-2026-12-03/round2-medians.csv) · [30,330 raw samples](results/gb300-2026-12-03/round2-timings.csv.gz)

| Grid | Above 1.10× upstream | Geometric mean time / upstream | Worst time / upstream | Historical comparison |
|---|---:|---:|---:|---|
| [cuML](results/gb300-2026-12-03/round2-cuml.png) | 23 / 512 | 0.799× | 2.011× | [RTX 6000 Ada, GB10, GB300](results/gb300-2026-12-03/round2-cuml-history.png) |
| [cuVS](results/gb300-2026-12-03/round2-cuvs.png) | 36 / 240 | 0.899× | 11.573× | [RTX 6000 Ada, GB10, GB300](results/gb300-2026-12-03/round2-cuvs-history.png) |
| Balanced k-means | 7 / 25 | 1.019× | 1.389× | [B100, H100, GB300](results/gb300-2026-12-03/round2-training.png) |

The worst cuVS case was weighted FP64 with uniform keys at 10,000 keys and four columns. It took 268.5 µs on the candidate and 23.2 µs upstream. The worst cuML case was weighted FP64 with Zipf keys at 32 keys and 16 columns, at 232.8 µs versus 115.8 µs. In training, the 1,000-cluster, 768-feature fit took 279.4 ms versus 201.2 ms. A subsequent shared row-list kernel brought that fit to 205.8 ms versus 197.3 ms in a targeted paired run. The table reports the earlier full-grid checkpoint.

All 752 reductions reproduced their GB300 output hashes. An independent RTX 1000 Ada build reproduced the same bits for all 720 full-size inputs within its 4.5 GiB matrix budget. The remaining 32 inputs exceeded that budget. All 25 GB300 training configurations produced bit-identical centroid arrays across three fits, and all 54 native CUDA tests at this checkpoint passed. [Per-input numerical results](results/gb300-2026-12-03/round2-reproducibility.csv)

The historical reduction figures published ratios rounded to two decimals. Their PR and base revisions were `8b610d95` and `510ff40d`. The GB300 gate uses the directly measured upstream `b74966fb`. Training heatmaps through the eighth sweep show the published speedup convention (baseline time divided by compared time). From the ninth sweep onward, all three grids show compared time divided by baseline time. The B100 and H100 training panels in these figures use the reciprocals of the rounded review speedups. [Published reduction comparison](https://github.com/NVIDIA/raft/pull/3208#issuecomment-6833069943) · [Transcribed historical cells](results/gb300-2026-12-03/historical-reduction-cells.csv) · [Training review](https://github.com/NVIDIA/raft/pull/3208#pullrequestreview-6097244639)

To reconstruct the exact measured header, apply the decompressed patch to `248fd2da0935c459b17649c67a985bc2e6776df5`. The resulting file's SHA-256 is `0e7546f227272a1b3aa757c56ef6127fcc277d88c554f551b0f836e347bacbb1`. [Measured kernel patch](results/gb300-2026-12-03/round2-kernel.patch.gz)

## Independent GB300 measurements of proposals 2 and 3

All four builds ran on the same GB300 in rotated order across 777 input configurations. The common baseline is NVIDIA/raft `b74966fb`. The experiment includes 20 cold-cache reductions per case and five complete training fits per case, for 60,660 timed samples. [Raw timings](results/gb300-2026-12-03/proposals-timings.csv.gz) · [Isolated kernel patches](results/gb300-2026-12-03/ablations.zip) · [Combined kernel patch](results/gb300-2026-12-03/proposals-combined.patch.gz)

| RAFT variant | cuML within 10% | cuVS within 10% | Training within 10% | Case medians |
|---|---:|---:|---:|---|
| FP32 four-column bin layout and aligned loads | [271/512](results/gb300-2026-12-03/proposal2-cuml.png) | [157/240](results/gb300-2026-12-03/proposal2-cuvs.png) | [14/25](results/gb300-2026-12-03/proposal2-training.png) | [CSV](results/gb300-2026-12-03/proposal2-medians.csv) |
| FP64 packed coarse buckets | [265/512](results/gb300-2026-12-03/proposal3-packed-cuml.png) | [165/240](results/gb300-2026-12-03/proposal3-packed-cuvs.png) | [14/25](results/gb300-2026-12-03/proposal3-packed-training.png) | [CSV](results/gb300-2026-12-03/proposal3-packed-medians.csv) |
| FP32 layout and FP64 packed buckets | [263/512](results/gb300-2026-12-03/proposals-combined-cuml.png) | [159/240](results/gb300-2026-12-03/proposals-combined-cuvs.png) | [13/25](results/gb300-2026-12-03/proposals-combined-training.png) | [CSV](results/gb300-2026-12-03/proposals-combined-medians.csv) |

- FP32 four-column bin layout and aligned loads, FP32, 10,000 keys × 4 weighted columns, uniform 261.2 µs vs 19.8 µs upstream, Zipf 846.9 µs vs 223.9 µs upstream.
- FP64 packed coarse buckets, FP64, 10,000 keys × 4 weighted columns, uniform 319.8 µs vs 23.2 µs upstream, Zipf 324.6 µs vs 363.2 µs upstream.
- FP32 layout and FP64 packed buckets, FP32, 10,000 keys × 4 weighted columns, uniform 200.5 µs vs 19.8 µs upstream, Zipf 813.9 µs vs 223.9 µs upstream.

The independent and combined FP64 builds both use the packed row-index version of the coarse-bucket proposal. The three training heatmaps include the B100 and H100 review references. For reductions, compare the isolated FP32 build with the published Ada and GB10 runs on [cuML](results/gb300-2026-12-03/proposal2-cuml-history.png) and [cuVS](results/gb300-2026-12-03/proposal2-cuvs-history.png), or use the FP64 comparisons for [cuML](results/gb300-2026-12-03/proposal3-packed-cuml-history.png) and [cuVS](results/gb300-2026-12-03/proposal3-packed-cuvs-history.png).

### Original separate-buffer coarse buckets

A separate three-way GB300 sweep measured the original FP64 coarse-bucket implementation, the unmodified fork at `248fd2da`, and upstream. The original implementation met the 10% limit in [266/512](results/gb300-2026-12-03/proposal3-original-cuml.png) cuML reductions, [159/240](results/gb300-2026-12-03/proposal3-original-cuvs.png) cuVS reductions, and [12/25](results/gb300-2026-12-03/proposal3-original-training.png) complete fits. At 10,000 keys and four weighted FP64 columns it measured uniform 772.3 µs versus 24.0 µs upstream and zipf 780.9 µs versus 363.2 µs upstream. [45,495 timing samples](results/gb300-2026-12-03/original-coarse-timings.csv.gz) · [Per-case medians](results/gb300-2026-12-03/proposal3-original-medians.csv)

The reductions also have historical heatmaps against Ada and GB10 for [cuML](results/gb300-2026-12-03/proposal3-original-cuml-history.png) and [cuVS](results/gb300-2026-12-03/proposal3-original-cuvs-history.png). The training heatmap includes the B100 and H100 review. The verified source patch is `dp-coarse` in the [ablation archive](results/gb300-2026-12-03/ablations.zip).

## Four-column FP32 bins and FP64 coarse buckets, December 3

The first combined implementation exceeded the 10% time budget in **343 of 777 cases**. The previous fork exceeded the budget in 332 cases in a separate sweep. Both comparisons use the same GB300 and upstream commit `b74966fb`. The combined run paired the baseline with the new kernels, alternating build order across 777 shuffled shapes and collecting 30,330 unprofiled samples. All 752 reductions matched their warm-up output hashes on the last timed repetition, and all 52 CUDA tests at this checkpoint passed. [FP32 implementation](https://github.com/bdice/raft/commit/d660e611) · [FP64 implementation](https://github.com/bdice/raft/commit/156346fb) · [All case medians](results/gb300-2026-12-03/initial-medians.csv)

| Grid | Cases | Above 1.10× upstream | Geometric mean time / upstream | Worst time / upstream |
|---|---:|---:|---:|---:|
| [cuML reduction](results/gb300-2026-12-03/initial-cuml.png) | 512 | 249 | 0.898× | 1.789× |
| [cuVS reduction](results/gb300-2026-12-03/initial-cuvs.png) | 240 | 82 | 1.013× | 13.308× |
| [Balanced training and B100/H100 review](results/gb300-2026-12-03/initial-training.png) | 25 | 12 | 1.142× | 1.934× |

Independent GB300 comparisons used 20 cold-cache samples per variant and case. At 10,000 keys and four columns, the weighted FP32 uniform case took 224 µs on the previous fork, 181 µs with just the bin layout, 166 µs with just aligned vector loads, and 201 µs with both. Weighted Zipf at the same shape took 197, 286, 450 and 807 µs respectively. Upstream took 19 µs uniform and 224 µs Zipf. Both FP32 changes together made the skewed case substantially slower.

For weighted FP64 at 10,000 keys and four columns, uniform keys took 791 µs with separate bucket buffers, 318 µs with the packed allocation, 273 µs on the previous fork and 23 µs upstream. In a second paired run, encoding the coarse key and row index together reduced the packed implementation from 275 to 252 µs, against 24 µs upstream. [Ablation medians and output-hash checks](results/gb300-2026-12-03/narrow-ablation-medians.csv)

On the weighted FP32 Zipf case at 10,000 keys and four columns, Nsight Systems measured 674 µs in the vectorized bin updates and 5.7 µs in finalization. Nsight Compute measured 83% achieved warp occupancy, 36.1 GB/s of DRAM traffic and L2 throughput of 2.43% of peak averaged across instances, with the busiest instance at 82.0%. The distribution across L2 instances is consistent with many resident warps contending on very few counter addresses.

On the GB300, the first combined implementation produced bit-identical centroids for three complete fits at every training shape. Reduction outputs matched a separate native build on an RTX 1000 Ada (`sm_89`) for all 56 sampled combinations of shape, precision, distribution, and weighting. [Training repeatability](results/gb300-2026-12-03/initial-training-repeatability.csv) · [Cross-device reduction fingerprints](results/gb300-2026-12-03/initial-cross-device-digests.csv)

### Follow-up RAFT kernels

On the full 512-case cuML grid, keeping a fixed number of row slices and storing each output's partial sums contiguously reduced the number above 1.10× upstream from 249 in the initial sweep to 64 in a new paired run. The geometric mean was 0.833× upstream time. Every one-, two- and four-column case passed. The worst remaining case took 1.56× upstream time. This run used the generic whole-row kernel (`few-share`).

Specializing the dense indexing in that kernel (`few-shared-const`) left 11 of 128 cases above the limit in a separate shape sweep, with a geometric mean of 0.897× upstream time. Accumulating the final FP32 partials in FP64 (`few-shared-stable`) left 17 above the limit. All three variants reproduced their output hashes. [Small-key implementation](https://github.com/bdice/raft/commit/9ad4fbbc) · [Full generic sweep and dense specializations](results/gb300-2026-12-03/dense-key-ablation-medians.csv) · [Packed FP64 bucket implementation](https://github.com/bdice/raft/commit/20105e6c)

Selecting the existing sorted-row path for wide FP32 matrices at 10 keys and 3,072 columns reduced the weighted uniform median from 4.70 ms on the previous fork to 2.19 ms, versus 2.46 ms upstream. The weighted Zipf case fell from 4.73 to 2.23 ms, versus 2.52 ms upstream. These are direct one-million-row reductions. [Wide dispatch](https://github.com/bdice/raft/commit/fc8a6f5d)

The short-row reduction constructs per-key row masks in shared memory and gathers the matching rows in a fixed order. It brought the 10,000-cluster, 3,072-feature fit from 1.53 s on the previous fork to 710 ms, versus 697 ms upstream. The 1,000-cluster, 768-feature fit improved from 474 to 279 ms, versus 201 ms upstream. At 10,000 clusters and 128 features it improved from 408 to 301 ms, versus 232 ms upstream. Seven of the 12 targeted training cases still exceeded the per-case budget. Each timing is the median of five full fits. [Short-row implementation](https://github.com/bdice/raft/commit/8b69f955) · [Paired fit and wide-reduction ablations](results/gb300-2026-12-03/fit-and-wide-ablation-medians.csv)

## Previous three-way comparison

The three-way run paired the upstream baseline, the reviewed PR head, and the candidate on one GB300 (`sm_103`, Ubuntu 26.04 ARM64, CUDA 13.5.37, driver 615.71.09). It collected 45,495 unprofiled samples across 777 cases. The harness documents the inputs and timing method, and the case medians provide elapsed milliseconds for all three builds and the candidate's two runtime ratios. [Benchmark method](README.md) · [Case medians](gb300-case-medians.csv)

The original two-way reproduction measured a 0.84× geometric mean training speedup for the reviewed head. The historical B100 figure reports a 0.83× geometric mean across the same grid. At 10,000 clusters and 128 features the review reported 0.53× and the reproduction measured 0.58×. At 1,000 clusters and 128 features those speedups were 1.83× and 2.23×. The device and input protocol differ, so the performance gate uses the same-device upstream timings. [Historical B100 results](https://github.com/NVIDIA/raft/pull/3208#pullrequestreview-6097244639)

### Performance gate

The candidate failed the per-case 10% upstream gate in 332 of 777 cases. The reviewed head exceeded it in 429 cases in the same run. Ratios use each build's median elapsed time. Lower values are faster.

| Grid | Cases | Reviewed ÷ upstream, geomean | Candidate ÷ upstream, geomean | Candidate ÷ reviewed, geomean | Reviewed above 1.10× upstream | Candidate above 1.10× upstream |
|---|---:|---:|---:|---:|---:|---:|
| cuML reduction | 512 | 0.968× | 0.904× | 0.934× | 262 | 240 |
| cuVS reduction | 240 | 1.438× | 0.986× | 0.686× | 154 | 81 |
| Balanced training | 25 | 1.196× | 1.121× | 0.938× | 13 | 11 |

At 10,000 clusters and 3,072 features, the fit took 695 ms upstream, 1,488 ms on the reviewed head, and 1,274 ms on the candidate. The greatest reduction slowdown versus upstream was the weighted uniform FP64 case at 10,000 keys and four columns. It took 0.0235 ms upstream, 0.634 ms on the reviewed head, and 0.283 ms on the candidate.

The final full run had nine cases above 1.10× the reviewed head. Controlled rechecks covered those nine plus 13 flagged by the preceding full run. Each used two rounds of 20 timed reductions with the build order reversed. Three cases exceeded 1.10× in these rechecks. They were all unweighted Zipf reductions.

| Grid | Type | Keys | Columns | Candidate ÷ reviewed |
|---|---|---:|---:|---:|
| cuML | FP64 | 16 | 100 | 1.139× |
| cuML | FP32 | 128 | 32 | 1.130× |
| cuVS | FP32 | 10,000 | 4 | 1.229× |

### Numerical checks

All 50 CUDA tests in `reduce_rows_by_key.cu` passed, including the added midpoint, subnormal, and canonical NaN checks. The stand-alone validation also passed its long-double reference checks for signed cancellation, skew and empty keys. The FP32 bin path rounds the exact sum of rounded products directly to binary32 and encodes NaN and infinity flags with order-independent integer operations. All 752 reduction cases had matching warm-up and last-sample hashes on the GB300. Later sweeps checked direct reductions across devices and repeated complete fits on each GPU. [Current numerical results](#current-raft-branch-on-gb300)

### Profiling findings

- The 10,000-cluster, 3,072-feature fit spent 162.1 ms in CSR offsets in the reviewed head and 12.3 ms after the CSR layout change. These are summed GPU kernel times from Nsight Systems. The candidate allocates counters for the actual tile count, clears them with coalesced stores, and shares adjacent offsets within each warp.
- The longest fit was 100,000 clusters by 1,536 features. The candidate took 4.20 s against 5.11 s on the reviewed head and 3.31 s upstream. Its CSR offsets fell from 568.3 ms to 25.0 ms in the profile. The fused nearest-neighbor kernel then accounted for 78% of candidate GPU kernel time.
- The weighted FP32 reductions at 10 keys and 3,072 columns took about 4.7 ms. The privatized accumulation kernel accounted for 99.8% of candidate GPU kernel time in the uniform case, with almost the same kernel time as the reviewed head.
- The FP64 reduction at 10,000 keys and one column dropped from 10 allocation and free pairs to one after packing CSR scratch. Radix sort used 36% of the reviewed GPU kernel time at this shape. A separate FP64 exact-bin prototype improved some uniform cases and slowed skewed cases. The candidate uses CSR for these FP64 cases.
- An intermediate FP32 bin implementation crossed 1 MiB of scratch for 1,000 keys and 16 columns. The `cudaMalloc` call took 0.285 ms on the reviewed head and 2.225 ms on that intermediate build. It took 0.169 ms after packing the three nonfinite flags into the top accumulator limb. The four affected cases came within 1.3% of the reviewed head on the first targeted recheck.
