# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot isolated caller-workspace timings for the supplementary narrow grid."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("medians", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.medians.open(newline="") as src:
        rows = list(csv.DictReader(src))
    shapes = list(dict.fromkeys((r["dtype"], int(r["keys"]), int(r["columns"])) for r in rows))
    modes = [(d, w) for d in ("uniform", "zipf") for w in ("unweighted", "weighted")]
    matrix = np.full((2, len(shapes), len(modes)), np.nan)
    for r in rows:
        i = shapes.index((r["dtype"], int(r["keys"]), int(r["columns"])))
        j = modes.index((r["distribution"], r["weighting"]))
        t = float(r["isolated_workspace_us"])
        if np.isfinite(matrix[0, i, j]):
            raise ValueError("Repeated workspace configuration")
        matrix[:, i, j] = (t / float(r["upstream_us"]), t / float(r["isolated_default_us"]))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True, layout="constrained")
    fig.suptitle("Caller-owned RAFT workspace on GB300", fontsize=16, fontweight="bold")
    finite = np.log2(matrix[np.isfinite(matrix)])
    limit = max(1, np.ceil(np.abs(finite).max()))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    for axis, values, title in zip(axes, matrix, ("Workspace time ÷ upstream", "Workspace time ÷ RAFT default")):
        log_time = np.log2(values)
        im = axis.imshow(log_time, cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        axis.set_title(title)
        axis.set_yticks(range(len(shapes)), [
            f"{'FP32' if dtype == 'float' else 'FP64'} · {keys:,} keys · {cols} col"
            for dtype, keys, cols in shapes
        ])
        axis.set_xticks(range(len(modes)), [f"{d.title()}\n{w}" for d, w in modes])
        for (i, j), value in np.ndenumerate(values):
            axis.text(j, i, f"{value:.2f}×" if np.isfinite(value) else "—",
                      ha="center", va="center",
                      fontweight="bold" if value > 1.10 else "normal",
                      color="white" if abs(log_time[i, j]) >= 0.62 * limit else "#19232c")
    bar = fig.colorbar(im, ax=axes, shrink=0.88, ticks=[-limit, 0, limit])
    bar.ax.set_yticklabels([f"{2 ** -limit:.2f}×", "1.00×", f"{2 ** limit:.2f}×"])
    fig.savefig(args.output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
