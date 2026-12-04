# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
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
TIMING_RESULT_FIELDS = (*RESULT_FIELDS, "last_timed_digest")
RUN_ENVIRONMENT = (
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "CUDA_MODULE_LOADING",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "RAFT_PROFILE",
)


def valid_digest(value):
    return value is not None and re.fullmatch(r"[0-9a-fA-F]{16}", value) is not None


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
            if not (valid_digest(first) and valid_digest(last)):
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


def binary_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_provenance(args):
    gpu_inventory = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,pci.bus_id,name,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if not gpu_inventory or any(len(line.split(",")) < 5 for line in gpu_inventory):
        raise ValueError("nvidia-smi did not report a GPU inventory")
    prefixes = set()
    if any(grid != "training" for grid in args.grids):
        prefixes.add("reduction")
    if "training" in args.grids:
        prefixes.add("bench")
    binaries = [
        f"{prefix}-{variant}" for prefix in sorted(prefixes) for variant in args.variants
    ]
    return {
        "format": 1,
        "gpu_inventory": gpu_inventory,
        "environment": {name: os.environ.get(name) for name in RUN_ENVIRONMENT},
        "binary_sha256": {
            name: binary_digest(args.binaries / name) for name in binaries
        },
        "settings": {
            name: getattr(args, name)
            for name in (
                "variants",
                "grids",
                "reduction_rows",
                "training_rows",
                "reduction_repeats",
                "training_repeats",
                "iterations",
                "seed",
            )
        },
    }


def check_resume(output, provenance):
    manifest = output.with_name(output.name + ".manifest.json")
    if manifest.exists():
        with manifest.open(encoding="utf-8") as source:
            previous = json.load(source)
        if previous != provenance:
            raise ValueError(
                f"Benchmark provenance differs from {manifest}. Use a new output file."
            )
        return
    if output.exists() and output.stat().st_size != 0:
        raise ValueError(
            f"Cannot resume {output} without {manifest}. Use a new output file."
        )
    with manifest.open("x", encoding="utf-8") as destination:
        json.dump(provenance, destination, indent=2, sort_keys=True)
        destination.write("\n")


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
    check_resume(args.output, run_provenance(args))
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
            writer.writerow((*CASE_FIELDS, *TIMING_RESULT_FIELDS))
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
                    (*values, variant, *sample, sample[-1])
                    for sample in samples
                    if sample[0] not in existing[key]
                )
                output.flush()
    return int(failures != 0)


def compare(args):
    timings = defaultdict(lambda: defaultdict(dict))
    digests = defaultdict(lambda: defaultdict(dict))
    # Legacy timing files have no sidecar. Accept their run settings when
    # they are consistent across a grid, including custom row counts and seeds.
    grid_settings = defaultdict(set)
    fixed_fields = ("grid", "dtype", "distribution", "weighting", "keys", "columns")
    observed_shapes = defaultdict(set)
    with args.output.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["grid"] not in GRIDS:
                raise ValueError(f"Unknown timing grid {row['grid']}")
            key = tuple(row[field] for field in CASE_FIELDS)
            variant = row["variant"]
            grid_settings[row["grid"]].add((row["rows"], row["iterations"], row["seed"]))
            observed_shapes[row["grid"]].add(tuple(row[field] for field in fixed_fields))
            elapsed = float(row["milliseconds"])
            repetition = int(row["repetition"])
            if not math.isfinite(elapsed) or elapsed <= 0 or repetition < 0:
                raise ValueError(f"Invalid timing sample in {args.output}")
            if repetition in timings[key][variant]:
                raise ValueError(
                    f"Duplicate timing sample for {key}, {variant}, {repetition}"
                )
            timings[key][variant][repetition] = elapsed
            warmup = row.get("warmup_digest")
            last = row.get("last_timed_digest", row.get("measured_digest"))
            if "last_timed_digest" in row and "measured_digest" in row:
                if last != row["measured_digest"]:
                    raise ValueError(
                        f"Conflicting last-timed hashes for {key}, {variant}, {repetition}"
                    )
            if valid_digest(warmup) and valid_digest(last):
                digests[key][variant][repetition] = (warmup.lower(), last.lower())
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
                set(range(minimum)) == variants[name].keys()
                for name in (args.base, args.candidate)
            ):
                missing.append(fields)
                continue
            baseline_ms = median(variants[args.base].values())
            candidate_ms = median(variants[args.candidate].values())
            endpoints_agree = None
            last_matches_pr = None
            missing_hashes = []
            if grid != "training":
                endpoints = digests[key]
                missing_hashes = [
                    name
                    for name in (args.base, args.candidate)
                    if endpoints[name].keys() != variants[name].keys()
                ]
                if args.candidate not in missing_hashes:
                    candidate_hashes = set(
                        itertools.chain.from_iterable(endpoints[args.candidate].values())
                    )
                    endpoints_agree = len(candidate_hashes) == 1
                    if (
                        endpoints["pr"]
                        and endpoints["pr"].keys() == variants["pr"].keys()
                    ):
                        last_matches_pr = (
                            {last for _, last in endpoints[args.candidate].values()}
                            == {last for _, last in endpoints["pr"].values()}
                        )
            comparisons.append(
                {
                    **fields,
                    "time_ratio": candidate_ms / baseline_ms,
                    "baseline_ms": baseline_ms,
                    "candidate_ms": candidate_ms,
                    "warmup_and_last_timed_agree": endpoints_agree,
                    "last_timed_matches_pr": last_matches_pr,
                    "missing_timing_hashes": missing_hashes,
                }
            )
        comparisons.sort(key=lambda entry: entry["time_ratio"], reverse=True)
        expected_shapes = {
            tuple(str(getattr(case, field)) for field in fixed_fields)
            for case in cases((grid,))
        }
        summary[grid] = {
            "compared": len(comparisons),
            "expected": len(expected_shapes),
            "unexpected_shapes": sorted(observed_shapes[grid] - expected_shapes),
            "missing_shapes": sorted(expected_shapes - observed_shapes[grid]),
            "mixed_settings": len(grid_settings[grid]) > 1,
            "unpaired": missing,
            "geomean_time_ratio": math.exp(
                sum(math.log(x["time_ratio"]) for x in comparisons)
                / len(comparisons)
            )
            if comparisons
            else None,
            "over_1.10": [x for x in comparisons if x["time_ratio"] > 1.10],
            "missing_timing_hashes": [
                x for x in comparisons if x["missing_timing_hashes"]
            ],
            "endpoint_hash_mismatches": [
                x for x in comparisons if x["warmup_and_last_timed_agree"] is False
            ],
            "last_timed_differs_from_pr": [
                x for x in comparisons if x["last_timed_matches_pr"] is False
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
            or value["unexpected_shapes"]
            or value["missing_shapes"]
            or value["mixed_settings"]
            or value["unpaired"]
            or value["over_1.10"]
            or value["missing_timing_hashes"]
            or value["endpoint_hash_mismatches"]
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
        help="Fail on incomplete coverage, invalid endpoint hashes or >10%% slowdown",
    )
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
