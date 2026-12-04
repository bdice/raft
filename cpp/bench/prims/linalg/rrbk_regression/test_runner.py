# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only runner regressions for provenance and endpoint hash reporting."""

from contextlib import redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


work = Path(__file__).resolve().parent
source = work / "run.py"
spec = importlib.util.spec_from_file_location("rrbk_runner", source)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)

HASH = "0123456789abcdef"
ALT = "fedcba9876543210"
REDUCTION = runner.Case("cuml", "float", "uniform", "unweighted", 1_000_000, 1, 1, 0, 3208)
TRAINING = runner.Case("training", "float", "uniform", "unweighted", 1_000_000, 10, 32, 20, 3208)


class TestHarness(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.output = self.folder / "timings.csv"
        self.args = SimpleNamespace(binaries=self.folder, output=self.output, variants=["base", "pr"],
                                    grids=["cuml"], reduction_rows=1_000_000, training_rows=1_000_000,
                                    reduction_repeats=2, training_repeats=2, iterations=20, seed=3208,
                                    base="base", candidate="pr", gate=True)

    def fake_subprocess(self, command, **kwargs):
        if command[0] == "nvidia-smi":
            return SimpleNamespace(stdout=f"0, {self.gpu}, 0000:00:01.0, Mock GPU, 999.1\n")
        self.assertNotIn("--verify", command)
        return SimpleNamespace(stdout=f"0,1.0,{HASH},{HASH}\n1,1.1,{HASH},{HASH}\n")

    def test_resume_rejects_different_binary_or_device(self):
        self.gpu = "GPU-mock-A"
        for variant in self.args.variants:
            (self.folder / f"reduction-{variant}").write_bytes(variant.encode())
        with patch.object(runner, "cases", return_value=iter([REDUCTION])), patch.object(
            runner.subprocess, "run", side_effect=self.fake_subprocess
        ) as process:
            self.assertEqual(runner.run(self.args), 0)
            self.assertEqual(process.call_count, 3)
        with self.output.open(newline="") as source:
            self.assertIn("last_timed_digest", csv.DictReader(source).fieldnames)
        manifest = self.output.with_name(self.output.name + ".manifest.json")
        provenance = json.loads(manifest.read_text())
        self.assertEqual(set(provenance["binary_sha256"]), {"reduction-base", "reduction-pr"})
        original_csv = self.output.read_bytes()

        with patch.object(runner, "cases", return_value=iter([REDUCTION])), patch.object(
            runner.subprocess, "run", side_effect=self.fake_subprocess
        ) as process:
            self.assertEqual(runner.run(self.args), 0)
            self.assertEqual(process.call_count, 1)

        with patch.object(runner.subprocess, "run", side_effect=self.fake_subprocess):
            self.gpu = "GPU-mock-B"
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                runner.run(self.args)
            self.gpu = "GPU-mock-A"
            (self.folder / "reduction-pr").write_bytes(b"new executable")
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                runner.run(self.args)
        self.assertEqual(self.output.read_bytes(), original_csv)

    def compare_fixture(self, *, last_column, missing=None, disagree=False, wrong_shape=False, extra_sample=False):
        with self.output.open("w", newline="") as handle:
            fields = (*runner.CASE_FIELDS, *runner.RESULT_FIELDS[:-1], last_column)
            writer = csv.writer(handle)
            writer.writerow(fields)
            for case in (REDUCTION, TRAINING):
                for variant in self.args.variants:
                    for i in range(3 if extra_sample else 2):
                        warmup = last = HASH if case.grid != "training" else ""
                        if case.grid != "training" and (variant, i) == missing:
                            last = ""
                        elif disagree and case.grid != "training" and variant == "pr":
                            last = ALT
                        fields = runner.asdict(case)
                        if wrong_shape and case.grid == "cuml":
                            fields["keys"] = 999
                        writer.writerow((*fields.values(), variant, i, 1.0, warmup, last))
        output = StringIO()
        fixtures = {"cuml": REDUCTION, "training": TRAINING}
        with patch.object(runner, "GRIDS", dict.fromkeys(fixtures)), patch.object(
            runner, "cases", side_effect=lambda names: [fixtures[name] for name in names]
        ), redirect_stdout(output):
            status = runner.compare(self.args)
        return status, json.loads(output.getvalue())

    def test_legacy_csv_is_read_only_and_training_has_no_hash_requirement(self):
        status, report = self.compare_fixture(last_column="measured_digest")
        self.assertEqual(status, 0)
        self.assertIsNone(report["training"]["worst"][0]["warmup_and_last_timed_agree"])
        with self.assertRaisesRegex(ValueError, "without .*manifest"):
            runner.check_resume(self.output, {})

    def test_missing_candidate_or_base_endpoint_fails_gate(self):
        for variant in self.args.variants:
            with self.subTest(variant=variant):
                status, report = self.compare_fixture(last_column="last_timed_digest",
                                                      missing=(variant, 1))
                self.assertEqual(status, 1)
                self.assertEqual(report["cuml"]["missing_timing_hashes"][0]
                                 ["missing_timing_hashes"], [variant])
                if variant == "pr":
                    self.assertIsNone(report["cuml"]["worst"][0]["warmup_and_last_timed_agree"])

    def test_warmup_final_mismatch_fails_gate(self):
        status, report = self.compare_fixture(last_column="last_timed_digest", disagree=True)
        self.assertEqual(status, 1)
        self.assertEqual(len(report["cuml"]["endpoint_hash_mismatches"]), 1)

    def test_replacing_shape_preserves_count_but_fails_gate(self):
        status, report = self.compare_fixture(last_column="measured_digest", wrong_shape=True)
        self.assertEqual(status, 1)
        self.assertEqual(report["cuml"]["compared"], report["cuml"]["expected"])
        self.assertEqual(len(report["cuml"]["missing_shapes"]), 1)
        self.assertEqual(len(report["cuml"]["unexpected_shapes"]), 1)

    def test_extra_repetitions_fail_gate(self):
        status, report = self.compare_fixture(last_column="measured_digest", extra_sample=True)
        self.assertEqual(status, 1)
        self.assertTrue(report["cuml"]["unpaired"])


if __name__ == "__main__":
    unittest.main()
