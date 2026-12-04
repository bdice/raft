# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot complete-call, kernel-stage and primary-kernel timings for the narrow cuVS regressions."""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


WIDTHS = (1, 4, 16, 64)
STAGES = ("Initialize", "Order rows", "Accumulate", "Finalize or replay")


def table(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode())))


def stage_name(row, primary):
    name = row["kernel"]
    if name == primary:
        return "Accumulate"
    if row["stage"] == "prepare row order":
        return "Order rows"
    if name == "memset" or name.startswith("initialize"):
        return "Initialize"
    if any(s in name for s in ("finish", "overflow", "repair", "replay")):
        return "Finalize or replay"
    raise ValueError(f"Unclassified kernel {name!r}")


def read_archives(paths):
    result = {}
    variants = set()
    for path in paths:
        with ZipFile(path) as archive:
            primary = table(archive, "profiles-and-unprofiled-medians.csv")
            stages = table(archive, "device-stages.csv")
        for r in primary:
            if r["keys"] != "10000" or r["report_scope"] != "primary":
                continue
            if [
                r[k]
                for k in ("dtype", "weighting", "distribution", "rows", "seed")
            ] != ["float", "weighted", "uniform", "1000000", "3208"]:
                raise ValueError("Unexpected profiler input")
            width = int(r["columns"])
            arm = "upstream" if r["variant"] == "base" else "fork"
            if arm == "fork":
                variants.add(r["variant"])
            row = result.setdefault(width, {})
            if f"{arm}_complete" in row:
                raise ValueError(f"Duplicate {arm} profile at {width} columns")
            row[f"{arm}_complete"] = float(r["unprofiled_us"])
            row[f"{arm}_primary"] = float(r["ncu_kernel_us"])
            if arm == "fork":
                for item in stages:
                    if item["scenario"] == r["scenario"]:
                        key = stage_name(item, r["kernel"])
                        row[key] = row.get(key, 0) + float(item["duration_us"])
    if set(result) != set(WIDTHS) or len(variants) != 1:
        raise ValueError(
            "Expected four widths from one candidate and upstream"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("narrow_archive", type=Path)
    parser.add_argument("wide_archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    data = read_archives((args.narrow_archive, args.wide_archive))
    panels = [
        (
            "Complete call",
            ("upstream_complete", "fork_complete"),
            ("Upstream", "Fork"),
        ),
        (
            "Fork stages · Nsight Systems",
            STAGES,
            ("Initialize", "Order rows", "Accumulate", "Finalize\nor replay"),
        ),
        (
            "Main kernel · Nsight Compute",
            ("upstream_primary", "fork_primary"),
            ("Upstream", "Fork"),
        ),
    ]
    if args.table:
        with args.table.open("w", newline="") as f:
            out = csv.DictWriter(
                f, ["columns", *(k for _, keys, _ in panels for k in keys)]
            )
            out.writeheader()
            for width in WIDTHS:
                out.writerow({"columns": width, **data[width]})
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#f1f1f1")
    norm = LogNorm(vmin=1, vmax=max(max(r.values()) for r in data.values()))
    fig, axes = plt.subplots(
        1, 3, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [2, 4, 2]}
    )
    fig.subplots_adjust(
        left=0.085, right=0.995, top=0.72, bottom=0.25, wspace=0.19
    )
    for i, (ax, (title, keys, labels)) in enumerate(zip(axes, panels)):
        values = np.array(
            [
                [data[width].get(key, np.nan) for key in keys]
                for width in WIDTHS
            ]
        )
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xticks(range(len(keys)), labels=labels, fontsize=10)
        ax.set_yticks(
            range(len(WIDTHS)), labels=WIDTHS if i == 0 else [""] * len(WIDTHS)
        )
        if i == 0:
            ax.set_ylabel("Columns")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (r, c), val in np.ndenumerate(values):
            rgb = cmap(norm(val))[:3] if np.isfinite(val) else (1, 1, 1)
            ink = (
                "white"
                if np.dot(rgb, (0.2126, 0.7152, 0.0722)) < 0.53
                else "#18222b"
            )
            ax.text(
                c,
                r,
                f"{val:.1f}" if np.isfinite(val) else "—",
                ha="center",
                va="center",
                fontsize=12,
                color=ink,
            )
    fig.suptitle(
        "Where the cuVS reduction spends time on GB300",
        fontsize=17,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.835,
        "Weighted FP32 · 1 million rows · 10,000 uniform keys · all times in µs",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.085,
        0.11,
        "Complete calls are medians of 20 cold-cache samples per arm. The two profilers ran separately on the same binaries.",
        fontsize=9,
    )
    fig.text(
        0.085,
        0.055,
        "Stage times sum traced device activities within each category. Activities may overlap. A dash means the stage had no recorded activity.",
        fontsize=9,
    )
    fig.savefig(args.output, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
