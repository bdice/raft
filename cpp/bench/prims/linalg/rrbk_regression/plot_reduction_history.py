# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import itertools
from collections import defaultdict
from math import ceil, log2
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from run import GRIDS


def main():
    parser = argparse.ArgumentParser(
        description="Compare the GB300 timings with the published reduction heatmaps."
    )
    parser.add_argument("timings", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", choices=("cuml", "cuvs"), required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--recheck-rounds", type=int, default=1,
                        help="number of complete timing rounds for rechecked cells")
    args = parser.parse_args()
    if args.recheck_rounds < 1:
        parser.error("--recheck-rounds must be positive")

    def cell(row):
        return (
            row["dtype"],
            row["distribution"],
            row["weighting"],
            int(row["keys"]),
            int(row["columns"]),
        )

    timings = defaultdict(lambda: defaultdict(list))
    with args.timings.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["grid"] == args.grid and row["variant"] in (
                "base",
                args.candidate,
            ):
                timings[cell(row)][row["variant"]].append(
                    float(row["milliseconds"])
                )
    ratios = defaultdict(dict)
    for shape, variants in timings.items():
        counts = {len(samples) for samples in variants.values()}
        if set(variants) != {"base", args.candidate} or counts not in (
            {20}, {20 * args.recheck_rounds}
        ):
            raise ValueError(f"Incomplete timing samples at {shape}")
        ratios["GB300"][shape] = median(variants[args.candidate]) / median(
            variants["base"]
        )
    with args.history.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if (
                row["grid"].lower() == args.grid
                and row["candidate_over_baseline_printed"]
            ):
                ratios[row["gpu"]][cell(row)] = float(
                    row["candidate_over_baseline_printed"]
                )
    devices = ["RTX 6000 Ada", "GB10", "GB300"]
    expected = 512 if args.grid == "cuml" else 240
    if len(timings) != expected or any(
        set(ratios[d]) != set(timings) for d in devices
    ):
        raise ValueError(
            "Published and measured cells must match the complete requested grid"
        )

    keys, columns = GRIDS[args.grid]
    limit = max(
        1,
        ceil(
            max(
                abs(log2(v)) for data in ratios.values() for v in data.values()
            )
        ),
    )
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e6e6e6")
    fig, axes = plt.subplots(
        6, 4, figsize=(18, 19), layout="constrained", sharex=True, sharey=True
    )
    for row, (dtype, device) in enumerate(
        itertools.product(("float", "double"), devices)
    ):
        precision = "FP32" if dtype == "float" else "FP64"
        for col, (distribution, weighting) in enumerate(
            itertools.product(("uniform", "zipf"), ("unweighted", "weighted"))
        ):
            ax = axes[row, col]
            values = np.array(
                [
                    [
                        ratios[device].get(
                            (dtype, distribution, weighting, k, n), np.nan
                        )
                        for k in keys
                    ]
                    for n in columns
                ]
            )
            image = ax.imshow(
                np.log2(values),
                origin="lower",
                aspect="auto",
                cmap=cmap,
                vmin=-limit,
                vmax=limit,
            )
            if row == 0:
                ax.set_title(
                    f"{'Zipf' if distribution == 'zipf' else 'Uniform'} · {weighting}",
                    fontsize=13,
                )
            if col == 0:
                ax.set_ylabel(f"{precision} · {device}\nColumns", fontsize=10)
            if row == len(axes) - 1:
                ax.set_xlabel("Keys")
            ax.set_xticks(
                range(len(keys)),
                [f"{k:,}" for k in keys],
                rotation=38,
                ha="right",
            )
            ax.set_yticks(range(len(columns)), [f"{n:,}" for n in columns])
            for i, j in np.ndindex(values.shape):
                v = values[i, j]
                if np.isfinite(v):
                    color = (
                        "white" if abs(log2(v)) > 0.57 * limit else "#171b20"
                    )
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.6,
                        color=color,
                    )
    name = "cuML" if args.grid == "cuml" else "cuVS"
    failed = sum(v > 1.1 for v in ratios["GB300"].values())
    fig.suptitle(
        f"{name} reductions · candidate time ÷ upstream time\n"
        f"GB300 fork vs b74966fb · {failed}/{expected} above 1.10×\n"
        "RTX 6000 Ada and GB10 · published 8b610d95 vs 510ff40d, rounded to two decimals",
        fontsize=15,
    )
    ticks = list(range(-limit, limit + 1))
    bar = fig.colorbar(
        image, ax=list(axes.flat), ticks=ticks, shrink=0.65, fraction=0.021
    )
    bar.set_ticklabels([f"{2**t:g}×" for t in ticks])
    bar.set_label("Time ratio · lower is faster")
    fig.savefig(args.output, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
