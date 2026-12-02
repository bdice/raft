# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import itertools
import json
import math
import random
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Case:
    grid: str
    dtype: str
    distribution: str
    weighting: str
    rows: int
    keys: int
    columns: int
    iterations: int
    seed: int


GRIDS = {
    "cuml": ((1, 2, 4, 8, 16, 32, 64, 128), (1, 2, 4, 8, 16, 32, 64, 100)),
    "cuvs": ((10, 100, 1000, 10000), (1, 4, 16, 64, 128, 256, 1024, 3072)),
    "training": ((10, 100, 1000, 10000, 100000), (32, 128, 768, 1536, 3072)),
}
CASE_FIELDS = tuple(Case.__dataclass_fields__)
RESULT_FIELDS = (
    "variant",
    "repetition",
    "milliseconds",
    "warmup_digest",
    "measured_digest",
)


def cases(
    grids,
    reduction_rows=1_000_000,
    training_rows=1_000_000,
    iterations=20,
    seed=3208,
):
    for grid in grids:
        counts, widths = GRIDS[grid]
        for keys, columns in itertools.product(counts, widths):
            if grid == "training":
                yield Case(
                    grid,
                    "float",
                    "uniform",
                    "unweighted",
                    training_rows,
                    keys,
                    columns,
                    iterations,
                    seed,
                )
                continue
            for dtype, distribution, weighting in itertools.product(
                ("float", "double"),
                ("uniform", "zipf"),
                ("unweighted", "weighted"),
            ):
                if grid == "cuvs" and dtype == "double" and columns == 3072:
                    continue
                yield Case(
                    grid,
                    dtype,
                    distribution,
                    weighting,
                    reduction_rows,
                    keys,
                    columns,
                    0,
                    seed,
                )


def measure(case, binaries, variant, repetitions):
    if case.grid == "training":
        command = [
            binaries / f"bench-{variant}",
            case.rows,
            case.columns,
            case.keys,
            case.iterations,
            case.seed,
            repetitions,
        ]
    else:
        command = [
            binaries / f"reduction-{variant}",
            case.dtype,
            case.distribution,
            case.weighting,
            case.rows,
            case.keys,
            case.columns,
            repetitions,
            case.seed,
        ]
    process = subprocess.run(
        list(map(str, command)), check=True, capture_output=True, text=True
    )
    samples = []
    for line in process.stdout.splitlines():
        fields = line.split(",")
        if not fields[0].isdigit():
            continue
        if case.grid == "training" and len(fields) == 7:
            row, columns, keys, iterations, seed, repetition, elapsed = fields
            if tuple(map(int, (row, columns, keys, iterations, seed))) != (
                case.rows,
                case.columns,
                case.keys,
                case.iterations,
                case.seed,
            ):
                continue
            first = last = ""
        elif case.grid != "training" and len(fields) == 4:
            repetition, elapsed, first, last = fields
            if not (len(first) == len(last) == 16):
                continue
        else:
            continue
        elapsed = float(elapsed)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid elapsed time {elapsed!r}")
        samples.append((int(repetition), elapsed, first, last))
    if sorted(sample[0] for sample in samples) != list(range(repetitions)):
        raise ValueError(
            f"Expected {repetitions} indexed samples, got {len(samples)}"
        )
    return samples


def run(args):
    order = list(
        cases(
            args.grids,
            args.reduction_rows,
            args.training_rows,
            args.iterations,
            args.seed,
        )
    )
    random.Random(args.seed).shuffle(order)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = defaultdict(set)
    if args.output.exists():
        with args.output.open(newline="") as source:
            for record in csv.DictReader(source):
                key = tuple(
                    record[field] for field in (*CASE_FIELDS, "variant")
                )
                existing[key].add(int(record["repetition"]))
    failures = 0
    with args.output.open("a", newline="") as output:
        writer = csv.writer(output)
        if not output.tell():
            writer.writerow((*CASE_FIELDS, *RESULT_FIELDS))
        for index, case in enumerate(order):
            repetitions = (
                args.training_repeats
                if case.grid == "training"
                else args.reduction_repeats
            )
            values = tuple(asdict(case).values())
            for variant in (
                args.variants[index % len(args.variants) :]
                + args.variants[: index % len(args.variants)]
            ):
                key = tuple(map(str, (*values, variant)))
                if set(range(repetitions)) <= existing[key]:
                    continue
                try:
                    samples = measure(
                        case, args.binaries.resolve(), variant, repetitions
                    )
                except (
                    ValueError,
                    OSError,
                    subprocess.CalledProcessError,
                ) as error:
                    print(
                        f"{case} {variant}: {getattr(error, 'stderr', '') or error}",
                        flush=True,
                    )
                    failures += 1
                    continue
                writer.writerows(
                    (*values, variant, *sample)
                    for sample in samples
                    if sample[0] not in existing[key]
                )
                output.flush()
    return int(failures != 0)


def compare(args):
    timings = defaultdict(lambda: defaultdict(dict))
    digests = defaultdict(lambda: defaultdict(set))
    with args.output.open(newline="") as source:
        for row in csv.DictReader(source):
            key = tuple(row[field] for field in CASE_FIELDS)
            variant = row["variant"]
            elapsed = float(row["milliseconds"])
            repetition = int(row["repetition"])
            if not math.isfinite(elapsed) or elapsed <= 0 or repetition < 0:
                raise ValueError(f"Invalid timing sample in {args.output}")
            if repetition in timings[key][variant]:
                raise ValueError(
                    f"Duplicate timing sample for {key}, {variant}, {repetition}"
                )
            timings[key][variant][repetition] = elapsed
            if row["measured_digest"]:
                digests[key][variant].update(
                    (row["warmup_digest"], row["measured_digest"])
                )
    summary = {}
    for grid in GRIDS:
        minimum = (
            args.training_repeats
            if grid == "training"
            else args.reduction_repeats
        )
        comparisons = []
        missing = []
        for key, variants in timings.items():
            if key[0] != grid:
                continue
            fields = dict(zip(CASE_FIELDS, key))
            if not all(
                set(range(minimum)) <= variants[name].keys()
                for name in (args.base, args.candidate)
            ):
                missing.append(fields)
                continue
            baseline_ms = median(variants[args.base].values())
            candidate_ms = median(variants[args.candidate].values())
            comparisons.append(
                {
                    **fields,
                    "time_ratio": candidate_ms / baseline_ms,
                    "baseline_ms": baseline_ms,
                    "candidate_ms": candidate_ms,
                    "repeatable": len(digests[key][args.candidate]) <= 1,
                    "same_as_pr": (
                        digests[key][args.candidate] == digests[key]["pr"]
                        if digests[key]["pr"]
                        else None
                    ),
                }
            )
        comparisons.sort(key=lambda entry: entry["time_ratio"], reverse=True)
        expected = sum(1 for _ in cases((grid,)))
        summary[grid] = {
            "compared": len(comparisons),
            "expected": expected,
            "unpaired": missing,
            "geomean_time_ratio": math.exp(
                sum(math.log(x["time_ratio"]) for x in comparisons)
                / len(comparisons)
            )
            if comparisons
            else None,
            "over_1.10": [x for x in comparisons if x["time_ratio"] > 1.10],
            "not_repeatable": [x for x in comparisons if not x["repeatable"]],
            "different_from_pr": [
                x for x in comparisons if x["same_as_pr"] is False
            ],
            "worst": comparisons[:10],
            "slowest": sorted(
                comparisons,
                key=lambda entry: entry["candidate_ms"],
                reverse=True,
            )[:10],
        }
    print(json.dumps(summary, indent=2))
    return int(
        args.gate
        and any(
            value["compared"] != value["expected"]
            or value["unpaired"]
            or value["over_1.10"]
            or value["not_repeatable"]
            for value in summary.values()
        )
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    execute = commands.add_parser("run")
    execute.set_defaults(handler=run)
    execute.add_argument("binaries", type=Path)
    execute.add_argument("output", type=Path)
    execute.add_argument("--variants", nargs="+", default=["base", "pr"])
    execute.add_argument(
        "--grids", nargs="+", choices=GRIDS, default=list(GRIDS)
    )
    execute.add_argument("--reduction-rows", type=int, default=1_000_000)
    execute.add_argument("--training-rows", type=int, default=1_000_000)
    execute.add_argument("--reduction-repeats", type=int, default=20)
    execute.add_argument("--training-repeats", type=int, default=5)
    execute.add_argument("--iterations", type=int, default=20)
    execute.add_argument("--seed", type=int, default=3208)
    check = commands.add_parser("compare")
    check.set_defaults(handler=compare)
    check.add_argument("output", type=Path)
    check.add_argument("--base", default="base")
    check.add_argument("--candidate", default="pr")
    check.add_argument("--reduction-repeats", type=int, default=20)
    check.add_argument("--training-repeats", type=int, default=5)
    check.add_argument(
        "--gate",
        action="store_true",
        help="Fail on incomplete coverage, unstable output or >10%% slowdown",
    )
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
