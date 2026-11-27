# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""ANT 2027 ground-truth comparison: the outputs do not depend on the order in which the workers finish.

``text_numbers/groundtruth.py`` appends one JSON line per run to its cache as the workers finish. The report is run on
synthetic run records in three orders (as written, reversed, shuffled); all outputs must be byte-identical.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "applications" / "ant2027"


def _runs() -> list[dict]:
    """Synthetic run records: three datasets, two corrections, three variants, one excluded case."""
    rng = random.Random(7)
    recs: list[dict] = []
    for dataset, cases in (("exid", ["exiD 00 neg", "exiD 00 pos"]), ("ngsim", ["NGSIM I-80 0400"]),
                           ("highd", ["(1, 1)", "(1, 2)"])):  # fmt: skip
        for case in cases:
            for correction in ("none", "per view"):
                for variant in ("point-wise", "V0", "V3"):
                    lanes = 7 if dataset == "ngsim" else 3
                    rec = {"case": case, "dataset": dataset, "correction": correction, "variant": variant,
                           "accuracy": rng.random(), "n_rows": float(rng.randint(1000, 9000)),
                           "lc_true": float(rng.randint(10, 90)), "lc_est": float(rng.randint(10, 90)),
                           "lc_precision": rng.random(), "lc_recall": rng.random(), "lc_f1": rng.random(),
                           "lc_median_abs_dt_s": rng.random(), "flicker_per_vehicle_km": rng.random(),
                           "transitions_per_vehicle_km": rng.random(),
                           "gt_transitions_per_vehicle_km": rng.random()}  # fmt: skip
                    rec.update({f"accuracy_lane_{i}": rng.random() for i in range(lanes)})
                    rec["runtime_s"] = 1.0
                    recs.append(rec)
    recs.insert(3, {"case": "exiD 73 pos", "error": "excluded"})
    return recs


def _report(tmp: Path, name: str, lines: list[str]) -> dict[str, bytes]:
    cache, out = tmp / name / "cache", tmp / name / "out"
    (cache / "p16").mkdir(parents=True)
    (cache / "p16" / "gt_runs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    path = os.pathsep.join([str(ROOT / "src"), str(APP / "steps"), str(APP / "text_numbers")])
    env = {**os.environ, "TRAJLAB_PAPER_CACHE": str(cache), "TRAJLAB_PAPER_OUT": str(out), "PYTHONPATH": path}
    subprocess.run([sys.executable, "groundtruth.py", "--report"], cwd=APP / "text_numbers", env=env, check=True,
                   capture_output=True)  # fmt: skip
    res = out / "results"
    return {f: (res / f).read_bytes() for f in ("groundtruth_runs.csv", "groundtruth.csv", "groundtruth.md")}


def test_groundtruth_outputs_do_not_depend_on_the_run_order(tmp_path: Path) -> None:
    lines = [json.dumps(r) for r in _runs()]
    shuffled = lines[:]
    random.Random(1).shuffle(shuffled)
    first = _report(tmp_path, "written", lines)
    assert first == _report(tmp_path, "reversed", lines[::-1])
    assert first == _report(tmp_path, "shuffled", shuffled)
