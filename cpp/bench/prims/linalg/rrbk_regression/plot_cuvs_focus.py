# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the reviewed and optimized GB300 kernels at the two largest cuVS key counts."""

import argparse
import csv
import gzip
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle


COLUMNS = list(product(("1000", "10000"), ("1", "4", "16", "64")))
ROWS = list(product(("float", "double"), ("uniform", "zipf"), ("unweighted", "weighted")))


def case(row):
    return (row["dtype"], row["distribution"], row["weighting"]), (row["keys"], row["columns"])


def selected(row):
    return (
        row["grid"] == "cuvs" and case(row)[1] in COLUMNS
        and row["rows"] == "1000000" and row["seed"] == "3208"
    )


def reviewed_ratios(path):
    times = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt", newline="") as source:
        for row in csv.DictReader(source):
            if selected(row) and row["variant"] in ("base", "pr"):
                samples = times[case(row)][row["variant"]]
                rep = int(row["repetition"])
                if rep in samples:
                    raise ValueError(f"Duplicate sample at {case(row)}, repetition {rep}")
                samples[rep] = float(row["milliseconds"])
    result = {}
    for key, arms in times.items():
        if not (arms["base"].keys() == arms["pr"].keys() == set(range(20))):
            raise ValueError(f"Incomplete timing data for {key}")
        result[key] = median(arms["pr"].values()) / median(arms["base"].values())
    return result


def candidate_ratios(path):
    result = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if selected(row):
                key = case(row)
                if key in result:
                    raise ValueError(f"Duplicate candidate median for {key}")
                result[key] = float(row["candidate_time_over_upstream"])
    return result


def draw_panel(ax, values, title, norm):
    ratios = np.array([[values[row, col] for col in COLUMNS] for row in ROWS])
    image = ax.imshow(np.log2(ratios), norm=norm, cmap="RdBu_r", aspect="auto")
    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xticks(range(8), [width for _, width in COLUMNS], fontsize=10)
    for x, caption in ((1.5, "1,000 keys"), (5.5, "10,000 keys")):
        ax.text(x, -.13, caption, transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.axvline(3.5, color="#182935", lw=1.4)
    ax.axhline(3.5, color="#182935", lw=1.4)
    labels = [
        f"{'FP32' if dtype == 'float' else 'FP64'}  {dist.capitalize()}  {weight}"
        for dtype, dist, weight in ROWS
    ]
    ax.set_yticks(range(8), labels, fontsize=9)
    for i, j in np.ndindex(ratios.shape):
        value = ratios[i, j]
        color = "white" if abs(np.log2(value)) > .6 * norm.vmax else "#102430"
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.7, color=color)
        if value > 1.10:
            ax.add_patch(Rectangle((j-.482, i-.482), .964, .964, fill=False, ec="#23343c", lw=.75))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_timings", type=Path, help="Gzipped matched base and pr timings")
    parser.add_argument("candidate_medians", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate-label", default="Fork")
    args = parser.parse_args()
    old = reviewed_ratios(args.reviewed_timings)
    new = candidate_ratios(args.candidate_medians)
    if set(old) != set(new) or set(new) != set(product(ROWS, COLUMNS)):
        raise ValueError("Both files must cover all 64 selected cuVS cases")
    limit = max(2, int(np.ceil(np.log2(max(*old.values(), *new.values())))))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, panels = plt.subplots(1, 2, sharey=True, figsize=(15.4, 5.15))
    fig.subplots_adjust(left=.16, right=.92, bottom=.22, top=.79, wspace=.07)
    draw_panel(panels[0], old, "Reviewed PR  ·  315cede8", norm)
    image = draw_panel(panels[1], new, args.candidate_label, norm)
    fig.suptitle("GB300 cuVS reductions at 1,000 and 10,000 keys", fontsize=16, y=.97)
    fig.text(.51, .875, "Median time / paired upstream median    ·    Outlines mark ratios above 1.10",
             ha="center", fontsize=10.5)
    fig.text(.54, .04, "Columns per row", ha="center", fontsize=10.5)
    ticks = list(range(-limit, limit + 1, 2))
    bar = fig.colorbar(image, cax=fig.add_axes([.939, .24, .013, .49]), ticks=ticks)
    bar.ax.set_yticklabels([f"{2.0**i:g}×" for i in ticks], fontsize=8)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
