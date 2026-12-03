# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from run import GRIDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("timings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", choices=("cuml", "cuvs"), required=True)
    parser.add_argument("--base", default="base")
    parser.add_argument("--candidate", default="pr")
    parser.add_argument("--base-label", help="baseline name shown in the figure")
    parser.add_argument("--candidate-label", help="candidate name shown in the figure")
    parser.add_argument("--gpu", default="Colossus")
    args = parser.parse_args()

    timings = defaultdict(lambda: defaultdict(list))
    with args.timings.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["grid"] == args.grid:
                key = (
                    row["dtype"],
                    row["distribution"],
                    row["weighting"],
                    int(row["keys"]),
                    int(row["columns"]),
                )
                timings[key][row["variant"]].append(float(row["milliseconds"]))
    ratios = {
        key: median(values[args.candidate]) / median(values[args.base])
        for key, values in timings.items()
        if values[args.base] and values[args.candidate]
    }
    if not ratios:
        parser.error(
            "the dataset contains no paired results for the chosen grid"
        )

    keys, columns = GRIDS[args.grid]
    limit = max(
        0.5,
        math.ceil(2 * max(abs(math.log2(value)) for value in ratios.values()))
        / 2,
    )
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    colormap = plt.get_cmap("RdBu_r").copy()
    colormap.set_bad("#e5e7eb")
    figure, axes = plt.subplots(
        2, 4, figsize=(15, 8), layout="constrained", sharex=True, sharey=True
    )
    settings = itertools.product(
        ("float", "double"), ("uniform", "zipf"), ("unweighted", "weighted")
    )
    for axis, setting in zip(axes.flat, settings):
        values = np.asarray(
            [
                [ratios.get((*setting, key, width), math.nan) for key in keys]
                for width in columns
            ]
        )
        logged = np.log2(values)
        image = axis.imshow(
            logged, origin="lower", aspect="auto", cmap=colormap, norm=norm
        )
        axis.set_title(
            f"{'FP32' if setting[0] == 'float' else 'FP64'} · {setting[1]} · {setting[2]}",
            fontsize=10,
        )
        axis.set_xticks(
            range(len(keys)),
            [f"{key:,}" for key in keys],
            rotation=45,
            ha="right",
        )
        axis.set_yticks(
            range(len(columns)), [f"{width:,}" for width in columns]
        )
        for row, column in np.ndindex(values.shape):
            if math.isfinite(values[row, column]):
                color = (
                    "white"
                    if abs(logged[row, column]) > 0.7 * limit
                    else "#111827"
                )
                axis.text(
                    column,
                    row,
                    f"{values[row, column]:.2f}",
                    color=color,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    fontweight="bold"
                    if values[row, column] > 1.10
                    else "normal",
                )
    for axis in axes[-1]:
        axis.set_xlabel("Keys")
    for axis in axes[:, 0]:
        axis.set_ylabel("Columns")
    levels = np.linspace(-limit, limit, 5)
    colorbar = figure.colorbar(image, ax=axes, ticks=levels, shrink=0.86)
    colorbar.ax.set_yticklabels([f"{2**value:.2f}×" for value in levels])
    failures = sum(value > 1.10 for value in ratios.values())
    grid_label = {"cuml": "cuML", "cuvs": "cuVS"}[args.grid]
    figure.suptitle(
        f"{grid_label} reduction grid · {args.gpu}\n"
        f"{args.candidate_label or args.candidate} ÷ {args.base_label or args.base} median time"
        f" · {failures}/{len(ratios)} cases exceed 1.10×"
    )
    figure.savefig(args.output, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
