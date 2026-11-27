# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Reproduce all tables, figures and text numbers of the ANT 2027 paper from the raw drone recordings.

Usage (from the repository root)::

    python applications/ant2027/reproduce.py [--data-root DIR] [--site1 DIR --site2 DIR] [--out DIR] [--jobs 8]
                                              [--text-numbers] [--start STEP] [--compare-only]

Data: drone recordings at two German freeway sites (not public). ``--site1`` / ``--site2`` (or ``TRAJLAB_SITE1_RAW_DIR`` /
``TRAJLAB_SITE2_RAW_DIR``) are the folders that hold the campaign folders of site 1 and site 2; default
``<data-root>/raw/{site1,site2}`` with ``--data-root`` or ``TRAJLAB_DATA_ROOT`` (see ``data_layout.md``). The raw data
are read only and not distributed; the recordings, their reader and the private name mapping
(``inputs/private/site_names.json``) are provided on request. The text numbers (``--text-numbers``) also
need highD (``TRAJLAB_HIGHD_ZIP``), exiD (``TRAJLAB_EXID_DIR``) and NGSIM (``TRAJLAB_NGSIM_DIR``).

Steps (each one a script of ``steps/`` or ``text_numbers/``, run in a subprocess with single-threaded BLAS):

1. ``data_inventory.py``: files, durations, frame rates, class shares (Table 1);
2. ``assignment_runs.py`` (no / constant correction) and ``assignment_runs.py --view`` (offset per camera view): lane labels of the
   evaluation chain per recording and direction (Table 2, supplementary perspective table);
3. ``hmm_variant_runs.py``: HMM variants (Table 2);
4. ``direction_measures.py`` with the exclusions: per-direction measures (Tables 1-2, supplementary table);
5. ``chain_quality.py --refresh``: processing chain (preset ``ant2027``) for Figure 2;
6. ``table3_variants.py`` and ``reproduce_tables``: Tables 1-2 (``table1_data.tex``, ``table2_assignment.tex``)
   and the supplementary ``perspective_offsets.tex``;
7. ``figures.py --refresh``: Figures 1 and 2 (variants A and B; ``config.yaml`` names the default);
8. with ``--text-numbers``: the text numbers of the paper (stitching precision / recall, ground truth, highD
   control, limitations, facts of the figures).

Finally the outputs are compared with ``expected/`` (tables, figure numbers; with the private files also the
per-direction measures, PNG checksums and the text numbers) and the result is written to ``<out>/REPRODUCTION.md``.
A full run takes about 2 h on 12 cores (text numbers: about 1 h more).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TextIO

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = HERE / "steps"
SRC = ROOT / "src"  # the checkout's own package first, also when another checkout is installed in editable mode
if str(SRC) not in sys.path:  # this process reads its environment through the checkout's trajlab.env as well
    sys.path.insert(0, str(SRC))
from trajlab import env as tl_env  # noqa: E402

TEXT = HERE / "text_numbers"
EXPECTED = HERE / "expected"
PRIVATE = EXPECTED / "private"
#: BLAS threads are pinned per process: multithreaded BLAS makes HMM near-ties differ run to run.
PINNED = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}


def _run(cmd: list[str], cwd: Path, env: dict[str, str], log: TextIO) -> float:
    """Run one step script with the current interpreter, its output appended to the log.

    Args:
        cmd: Script and arguments (or ``-c`` and code).
        cwd: Working folder.
        env: Environment of the subprocess.
        log: Open log file.

    Returns:
        The run time [s].

    Raises:
        SystemExit: If the step fails.
    """
    t0 = time.time()
    switches = ", ".join(f"{k}={v}" for k, v in env.items() if k.startswith(("ANT_",)))
    log.write(f"\n$ {' '.join(cmd)}  ({switches})\n")
    log.flush()
    r = subprocess.run([sys.executable, *cmd], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"step {cmd[0]} failed (exit {r.returncode}); see the log")
    return time.time() - t0


def _strip(text: str) -> list[str]:
    """Return the non-empty lines of a text without trailing blanks and without LaTeX comment lines."""
    return [ln.rstrip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("%")]


def _sha(path: Path) -> str:
    """Return the sha256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compare_text(name: str, ref: Path, new: Path) -> tuple[bool, list[str]]:
    """Compare a reproduced text file with its expected version (``_strip``).

    Args:
        name: Item name in the report.
        ref: Expected file.
        new: Reproduced file.

    Returns:
        Whether the two are identical, and the report lines (a table row, with a diff when they differ).
    """
    if not new.exists():
        return False, [f"| `{name}` | **missing in the output** |"]
    a, b = _strip(ref.read_text(encoding="utf-8")), _strip(new.read_text(encoding="utf-8"))
    if a == b:
        return True, [f"| `{name}` | identical |"]
    diff = list(difflib.unified_diff(a, b, "expected", "reproduced", lineterm="", n=0))
    n = sum(1 for d in diff if d.startswith("+") and not d.startswith("+++"))
    return False, [f"| `{name}` | **differs ({n} lines)** |", "", "```diff", *diff[:60], "```", ""]


def compare(out: Path, text_numbers: bool) -> tuple[bool, list[str]]:
    """Compare the outputs with ``expected/``.

    Args:
        out: Output folder of the reproduction.
        text_numbers: Also report the text numbers (they do not enter the verdict).

    Returns:
        Whether tables, figures and measures are all identical, and the lines of the Markdown report.
    """
    lines = ["# Reproduction of the ANT 2027 tables, figures and text numbers", "",
             "Expected values: `applications/ant2027/expected/` (reference numbers); LaTeX comment lines ignored.", "",
             "| item | result |", "|---|---|"]  # fmt: skip
    ok = True
    pairs = [(f, EXPECTED / f, out / "tables" / f) for f in
             ("table1_data.tex", "table2_assignment.tex", "perspective_offsets.tex")]  # fmt: skip
    if (PRIVATE / "figure_numbers.md").exists():
        pairs.append(("figure_numbers.md (private)", PRIVATE / "figure_numbers.md",
                      out / "results" / "figure_numbers.md"))  # fmt: skip
    if (PRIVATE / "direction_metrics_excl_hmm.csv").exists():
        pairs.append(("per-direction measures (private)", PRIVATE / "direction_metrics_excl_hmm.csv",
                      out / "results" / "direction_metrics_excl_hmm.csv"))  # fmt: skip
    for name, ref, new in pairs:
        same, rows = _compare_text(name, ref, new)
        ok &= same
        lines += rows
    hashes = PRIVATE / "figures_png_full_highd.sha256"
    if hashes.exists() and tl_env.get("TRAJLAB_HIGHD_PUBLIC") != "1":
        for row in hashes.read_text(encoding="utf-8").splitlines():
            digest, rel = row.split(maxsplit=1)
            rel = rel.lstrip("*").removeprefix("./")
            f = out / "figures" / rel
            same = f.exists() and _sha(f) == digest
            ok &= same
            lines.append(f"| PNG `{rel}` | {'identical' if same else '**differs or missing**'} |")
    if text_numbers:
        lines += ["", "## Text numbers (private references)", "", "| file | result |", "|---|---|"]
        for ref in sorted((PRIVATE / "text_numbers").glob("*")):
            _, rows = _compare_text(ref.name, ref, out / "results" / ref.name)
            lines += rows  # reported; the pass / fail covers the tables, figures and measures
    lines += [
        "",
        f"Result (tables, figures, measures): {'all identical' if ok else 'differences found (see above)'}.",
        "",
    ]
    return ok, lines


def main() -> int:
    """Run the reproduction from the command line (see the module description).

    Returns:
        The exit code: 0 when the outputs equal ``expected/``, 1 otherwise.
    """
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default=tl_env.get("TRAJLAB_DATA_ROOT"))
    ap.add_argument(
        "--site1", default=tl_env.get("TRAJLAB_SITE1_RAW_DIR"), help="folder with the site-1 campaign folders"
    )
    ap.add_argument(
        "--site2", default=tl_env.get("TRAJLAB_SITE2_RAW_DIR"), help="folder with the site-2 campaign folder"
    )
    ap.add_argument("--out", default=tl_env.get("TRAJLAB_PAPER_OUT", str(ROOT / "outputs" / "ant2027")))
    ap.add_argument("--cache", default=tl_env.get("TRAJLAB_PAPER_CACHE"), help="default <data-root>/cache/ant2027")
    ap.add_argument("--jobs", type=int, default=cfg["jobs"])
    ap.add_argument("--text-numbers", action="store_true", help="also reproduce the text numbers")
    ap.add_argument("--compare-only", action="store_true", help="only compare an existing output with expected/")
    ap.add_argument("--start", default=None, help="resume at this step (script name, e.g. chain_quality.py)")
    a = ap.parse_args()
    root = Path(a.data_root) if a.data_root else None
    site1 = a.site1 or (str(root / "raw" / "site1") if root else None)
    site2 = a.site2 or (str(root / "raw" / "site2") if root else None)
    if not a.compare_only and not (site1 and site2):
        ap.error(
            "raw data: give --site1 / --site2, TRAJLAB_SITE1_RAW_DIR / TRAJLAB_SITE2_RAW_DIR or --data-root (see data_layout.md)"
        )
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else (root / "cache" / "ant2027" if root else out / "cache")
    env = {**os.environ, **PINNED, "TRAJLAB_SITE1_RAW_DIR": site1 or "", "TRAJLAB_SITE2_RAW_DIR": site2 or "", "TRAJLAB_PAPER_OUT": str(out),
           "TRAJLAB_PAPER_CACHE": str(cache.resolve()), "PYTHONPATH": os.pathsep.join([str(SRC), str(STEPS), str(TEXT)])}  # fmt: skip
    j = str(a.jobs)
    chain = {"ANT_CHAIN": "view", "ANT_CHAIN_EXCLUDE": "1"}
    steps = [
        (STEPS, ["data_inventory.py"], {}),
        (STEPS, ["assignment_runs.py", "--jobs", j], {}),
        (STEPS, ["assignment_runs.py", "--view", "--jobs", j], {}),
        (STEPS, ["hmm_variant_runs.py", "--jobs", j], {}),
        (STEPS, ["direction_measures.py", "--jobs", j], {"ANT_EXCLUDE": "1", "ANT_HMM_VARIANTS": "1"}),
        (STEPS, ["chain_quality.py", "--refresh", "--jobs", j], chain),
        (STEPS, ["table3_variants.py"], {}),
        (STEPS, ["-c", "import reproduce_tables; reproduce_tables.main()"], chain),
        (STEPS, ["figures.py", "--refresh"], chain),
    ]
    if a.text_numbers:
        steps += [(STEPS if s.get("dir") == "steps" else TEXT, s["cmd"] + (["--jobs", j] if s.get("jobs") else []),
                   {**s.get("env", {}), "_TEXT_STEP": "1"}) for s in cfg["text_numbers"]]  # fmt: skip
    if not a.compare_only:
        with open(out / "reproduce.log", "a", encoding="utf-8") as log:
            if a.start:
                first = next(i for i, (_, s, _) in enumerate(steps) if " ".join(s).startswith(a.start))
                steps = steps[first:]
            failed = []
            for cwd, cmd, extra in steps:
                try:
                    dt = _run(cmd, cwd, {**env, **extra}, log)
                except SystemExit as exc:
                    if "_TEXT_STEP" not in extra:
                        raise
                    failed.append(f"{' '.join(cmd)}: {exc}")  # a text-number step failing does not stop the rest
                    continue
                print(f"{' '.join(cmd)[:60]:60s} {dt / 60:6.1f} min", flush=True)
            if failed:
                lines = ["# Text-number steps that failed", "", *[f"- {f}" for f in failed], ""]
                (out / "TEXT_NUMBERS_FAILED.md").write_text("\n".join(lines), encoding="utf-8")
        variant = cfg["figures"]["variant"]
        for n in (1, 2):  # the default figure variant under its final name
            for ext in ("pdf", "png"):
                src = out / "figures" / "paper" / "variants" / f"fig{n}_{variant}.{ext}"
                if src.exists():
                    (out / "figures" / f"figure{n}.{ext}").write_bytes(src.read_bytes())
    ok, report = compare(out, a.text_numbers)
    (out / "REPRODUCTION.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
