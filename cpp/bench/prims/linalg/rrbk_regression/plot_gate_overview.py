# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the published grids, the reviewed GB300 build and a paired fork recheck."""

import argparse
import csv
import gzip
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from plot_training import REFERENCE


GRIDS = (
    ("cuml", "cuML reductions", 512),
    ("cuvs", "cuVS reductions", 240),
    ("training", "Balanced k-means", 25),
)
FIELDS = (
    "grid",
    "dtype",
    "distribution",
    "weighting",
    "rows",
    "keys",
    "columns",
    "iterations",
    "seed",
)


def observation(row):
    return tuple(row[field] for field in FIELDS)


def positive(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError(f"Invalid timing value {value!r}")
    return number


def measure(review, fork):
    samples = defaultdict(lambda: defaultdict(list))
    with gzip.open(review, "rt", newline="") as source:
        for row in csv.DictReader(source):
            if row["variant"] in ("pr", "base"):
                repetitions = samples[observation(row)][row["variant"]]
                repetitions.append(
                    (int(row["repetition"]), positive(row["milliseconds"]))
                )
    current = {}
    with fork.open(newline="") as source:
        for row in csv.DictReader(source):
            key = observation(row)
            if key in current:
                raise ValueError(f"Duplicate fork median at {key}")
            current[key] = positive(row["time_over_upstream"])
    if samples.keys() != current.keys():
        raise ValueError("The reviewed build and fork have different grids")
    timed = {}
    for case, arms in samples.items():
        expected = 5 if case[0] == "training" else 20
        ordered = {arm: sorted(values) for arm, values in arms.items()}
        if set(arms) != {"pr", "base"} or any(
            [rep for rep, _ in values] != list(range(expected))
            for values in ordered.values()
        ):
            raise ValueError(f"Incomplete reviewed timing samples at {case}")
        timed[case] = median(v for _, v in arms["pr"]) / median(
            v for _, v in arms["base"]
        )
    return timed, current


def published(path):
    historical = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            value = row["candidate_over_baseline_printed"]
            if value:
                key = tuple(
                    row[k]
                    for k in (
                        "dtype",
                        "distribution",
                        "weighting",
                        "keys",
                        "columns",
                    )
                )
                cell = historical[row["grid"].lower(), row["gpu"]]
                if key in cell:
                    raise ValueError(f"Duplicate published reduction at {key}")
                cell[key] = positive(value)
    for gpu, ratios in REFERENCE.items():
        historical["training", gpu] = {
            (i, j): 1 / speedup
            for i, row in enumerate(ratios)
            for j, speedup in enumerate(row)
        }
    return historical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_samples", type=Path)
    parser.add_argument("fork_medians", type=Path)
    parser.add_argument("historical_reductions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review, fork = measure(args.review_samples, args.fork_medians)
    historical = published(args.historical_reductions)
    counts = []
    labels = []
    for grid, _, size in GRIDS:
        first, second = (
            ("H100", "B100")
            if grid == "training"
            else ("RTX 6000 Ada", "GB10")
        )
        matched = [case for case in review if case[0] == grid]
        columns = (
            historical[grid, first].values(),
            historical[grid, second].values(),
            [review[case] for case in matched],
            [fork[case] for case in matched],
        )
        if any(len(col) != size for col in columns):
            raise ValueError(f"Incomplete data for {grid}")
        counts.append([sum(value <= 1.10 for value in col) for col in columns])
        labels.append((first, second, "PR #3208", "Fork"))
        recovered = sum(
            review[case] > 1.10 and fork[case] <= 1.10 for case in matched
        )
        new = sum(
            review[case] <= 1.10 and fork[case] > 1.10 for case in matched
        )
        print(
            f"{grid} within limit {counts[-1]}, recovered {recovered}, newly over limit {new}"
        )

    fractions = (
        np.array(counts) / np.array([size for _, _, size in GRIDS])[:, None]
    )
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    fig.subplots_adjust(left=0.19, right=0.99, top=0.73, bottom=0.22)
    ax.imshow(fractions, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(
        (0.5, 2.5), ("Published measurements", "Paired GB300 measurements")
    )
    ax.set_yticks(range(3), [label for _, label, _ in GRIDS])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(1.5, color="white", lw=4)
    for i, (_, _, size) in enumerate(GRIDS):
        for j in range(4):
            text_color = "white" if fractions[i, j] >= 0.55 else "#152738"
            ax.text(
                j,
                i - 0.12,
                f"{counts[i][j]}/{size}",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color=text_color,
            )
            ax.text(
                j,
                i + 0.21,
                labels[i][j],
                ha="center",
                va="center",
                fontsize=9,
                color=text_color,
            )
    fig.suptitle(
        "Cases within 10% of upstream", fontsize=17, fontweight="bold", y=0.97
    )
    fig.text(
        0.5,
        0.85,
        "Each cell counts shapes with median elapsed time at or below 1.10× its baseline.",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.19,
        0.11,
        "Published cells use the reports’ displayed ratios. Each GB300 column uses its own matched upstream runs.",
        fontsize=8.5,
    )
    fig.text(
        0.19,
        0.05,
        "The historical reduction comment used earlier revision pins. The training review used H100 and B100.",
        fontsize=8.5,
    )
    fig.savefig(args.output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
