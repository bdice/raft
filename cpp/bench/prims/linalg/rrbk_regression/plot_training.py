# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


FEATURES = (32, 128, 768, 1536, 3072)
CLUSTERS = (10, 100, 1000, 10000, 100000)
REFERENCE = {
    "H100": [
        [1.00, 0.99, 0.99, 1.32, 0.66],
        [0.99, 0.77, 1.86, 0.55, 0.63],
        [1.11, 1.01, 0.71, 0.69, 0.79],
        [1.05, 1.00, 0.83, 0.78, 0.78],
        [1.01, 0.94, 0.85, 0.73, 0.89],
    ],
    "B100": [
        [0.98, 0.98, 0.96, 1.16, 0.66],
        [0.95, 0.98, 1.83, 0.53, 0.63],
        [1.05, 0.93, 0.57, 0.65, 0.76],
        [0.92, 0.88, 0.71, 0.72, 0.70],
        [0.85, 0.81, 0.75, 0.72, 0.86],
    ],
}


def from_timings(path, candidate="pr"):
    timings = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row.get("grid", "training") != "training":
                continue
            key = (
                row["variant"],
                int(row.get("features", row.get("columns"))),
                int(row.get("clusters", row.get("keys"))),
            )
            elapsed = float(row["milliseconds"])
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(
                    f"Invalid elapsed time in {path}: {elapsed!r}"
                )
            timings[key].append(elapsed)
    return [
        [
            median(timings["base", features, clusters])
            / median(timings[candidate, features, clusters])
            if timings["base", features, clusters]
            and timings[candidate, features, clusters]
            else math.nan
            for clusters in CLUSTERS
        ]
        for features in FEATURES
    ]


def render(panels, title, footer, output, time_ratio=False):
    if time_ratio:
        panels = {name: 1 / np.asarray(values, dtype=float) for name, values in panels.items()}
    fig, axes = plt.subplots(
        1, len(panels), figsize=(5.3 * len(panels) + 1.2, 5.5), squeeze=False
    )
    fig.subplots_adjust(
        left=0.09, right=0.88, bottom=0.22, top=0.77, wspace=0.32
    )
    fig.suptitle(title, fontsize=19, fontweight="bold", y=0.95)
    fig.text(
        0.5,
        0.87,
        "Compared fit time ÷ baseline fit time   ·   bold cells exceed 1.10×"
        if time_ratio else "Baseline fit time ÷ compared fit time",
        ha="center",
        fontsize=11,
    )
    colormap = plt.get_cmap("RdBu_r" if time_ratio else "RdBu").copy()
    colormap.set_bad("#e5e7eb")
    limit = max(
        1,
        math.ceil(
            max(
                abs(math.log2(value))
                for values in panels.values()
                for row in values
                for value in row
                if math.isfinite(value)
            )
        ),
    )
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    for axis, (name, values) in zip(axes[0], panels.items()):
        values = np.asarray(values, dtype=float)
        log_values = np.log2(values)
        image = axis.imshow(
            log_values, origin="lower", cmap=colormap, norm=norm, aspect="auto"
        )
        observed = log_values[np.isfinite(log_values)]
        coverage = (
            f" ({observed.size}/{values.size} cases)"
            if observed.size < values.size
            else ""
        )
        axis.set_title(
            f"{name}  ·  {2 ** observed.mean():.2f}× geometric mean{coverage}",
            pad=11,
        )
        axis.set_xticks(
            range(len(CLUSTERS)), [f"{value:,}" for value in CLUSTERS]
        )
        axis.set_yticks(
            range(len(FEATURES)), [f"{value:,}" for value in FEATURES]
        )
        axis.set_xlabel("Clusters", labelpad=8)
        axis.set_ylabel("Features", labelpad=8)
        axis.set_xticks(np.arange(-0.5, len(CLUSTERS)), minor=True)
        axis.set_yticks(np.arange(-0.5, len(FEATURES)), minor=True)
        axis.grid(which="minor", color="white", linewidth=1)
        axis.tick_params(which="minor", length=0)
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            label = f"{value:.2f}×" if math.isfinite(value) else "—"
            color = (
                "white"
                if abs(log_values[row, column]) > 0.68 * limit
                else "#111827"
            )
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="bold" if time_ratio and value > 1.10 else "normal",
            )
    color_axis = fig.add_axes([0.905, 0.22, 0.013, 0.55])
    ticks = [-1, -0.5, 0, 0.5, 1] if limit == 1 else [-limit, -1, 0, 1, limit]
    bar = fig.colorbar(image, cax=color_axis, ticks=ticks)
    bar.ax.set_yticklabels([f"{2**tick:.2f}×" for tick in ticks])
    fig.text(0.09, 0.078, footer, fontsize=9, color="#374151")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def render_agreement(measured, gpu, reference_gpu, output):
    """Compare the speedups shape by shape on the same log scale."""
    fig, axis = plt.subplots(figsize=(9.5, 6.5))
    fig.subplots_adjust(left=0.15, right=0.73, bottom=0.12, top=0.91)
    measured = np.asarray(measured, dtype=float)
    reference = np.asarray(REFERENCE[reference_gpu], dtype=float)
    measured_log = np.log2(measured)
    reference_log = np.log2(reference)
    valid = np.isfinite(measured_log)
    limit = max(
        1.0,
        1.12
        * max(
            np.abs(reference_log[valid]).max(),
            np.abs(measured_log[valid]).max(),
        ),
    )
    axis.plot(
        [-limit, limit],
        [-limit, limit],
        color="#334155",
        linestyle="--",
        linewidth=1,
        label="Equal speedup",
    )
    axis.axhline(0, color="#a1a1aa", linewidth=1)
    axis.axvline(0, color="#a1a1aa", linewidth=1)
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666")
    for row, (features, color) in enumerate(zip(FEATURES, colors)):
        axis.scatter(
            reference_log[row, valid[row]],
            measured_log[row, valid[row]],
            color=color,
            s=52,
            edgecolor="white",
            linewidth=0.7,
            label=f"{features:,} features",
        )
    for features, clusters in ((128, 10000), (128, 1000)):
        row, column = FEATURES.index(features), CLUSTERS.index(clusters)
        if valid[row, column]:
            axis.annotate(
                f"{features} features, {clusters:,} clusters",
                (reference_log[row, column], measured_log[row, column]),
                xytext=(8 if reference_log[row, column] < 0 else -8, 7),
                ha="left" if reference_log[row, column] < 0 else "right",
                textcoords="offset points",
                fontsize=8,
            )
    ticks = np.arange(-math.floor(2 * limit), math.floor(2 * limit) + 1) / 2
    tick_labels = [f"{2**tick:.2f}×" for tick in ticks]
    axis.set_xticks(ticks, tick_labels)
    axis.set_yticks(ticks, tick_labels)
    axis.set(
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        xlabel=f"Review {reference_gpu} speedup",
        ylabel=f"{gpu} speedup",
        title=f"Measured and review speedups · {valid.sum()}/25 paired cases",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--timings", type=Path)
    parser.add_argument("--gpu", default="Colossus H100")
    parser.add_argument(
        "--reference-gpu", choices=tuple(REFERENCE), default="H100"
    )
    parser.add_argument("--candidate", default="pr")
    parser.add_argument("--include-reviewed", action="store_true")
    parser.add_argument(
        "--all-review-gpus", action="store_true",
        help="show both historical GPUs from the review beside the measured results",
    )
    parser.add_argument("--agreement", type=Path)
    parser.add_argument(
        "--time-ratio", action="store_true",
        help="plot time divided by baseline, using the 1.10× reduction heatmap threshold",
    )
    args = parser.parse_args()
    if args.timings is None:
        render(
            REFERENCE,
            "Balanced k-means training · PR review reference",
            "Review 6097244639 on NVIDIA/raft #3208. Values use the reciprocals of the published speedups."
            if args.time_ratio else "Review 6097244639 on NVIDIA/raft #3208. Values use the published speedups.",
            args.output,
            args.time_ratio,
        )
    else:
        measured = from_timings(args.timings, args.candidate)
        if not np.isfinite(measured).any():
            parser.error(
                "the CSV contains no paired baseline and PR timings on the review grid"
            )
        panels = {args.gpu: measured}
        if args.include_reviewed and args.candidate != "pr":
            reviewed = from_timings(args.timings, "pr")
            if np.isfinite(reviewed).any():
                panels["Reviewed PR on the same GPU"] = reviewed
        panels[f"{args.reference_gpu} review reference"] = REFERENCE[
            args.reference_gpu
        ]
        if args.all_review_gpus:
            panels.update({f"{gpu} review reference": values for gpu, values in REFERENCE.items()})
        render(
            panels,
            "Balanced k-means training · Colossus and review",
            "GB300 values use median fit times. Review values are reciprocals of published rounded speedups."
            if args.time_ratio else "Colossus values use median fit times. Review values use the published rounded speedups.",
            args.output,
            args.time_ratio,
        )
        if args.agreement:
            render_agreement(
                measured, args.gpu, args.reference_gpu, args.agreement
            )


if __name__ == "__main__":
    main()
