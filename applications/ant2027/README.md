# ANT 2027: reproduction

M. V. Baumann, J. Grau, P. Vortisch: *Automated lane assignment for drone-based vehicle trajectories under
perspective distortion*, Procedia Computer Science (submitted to ANT 2027).

`reproduce.py` regenerates Tables 1–2, Figures 1–2 and the text numbers of the paper from the raw recordings and
compares them with the frozen numbers in `expected/`. Table 1 is `table1_data.tex`, Table 2 is `table2_assignment.tex`;
the supplementary table `perspective_offsets.tex` (perspective correction) is reproduced and compared as well but not
printed in the paper.

Data: drone recordings at two German freeway sites (not public): site 1 with campaigns 1a and 1b, site 2 with
campaign 2 (as Table 1 of the paper). The recordings, their reader and the name mapping that the reproduction reads
them through (`inputs/private/`) are available on request, subject to the data owners' consent; without them
`reproduce.py` stops with that message.

- `reproduce.py`: entry point; `config.yaml`: settings of the run.
- `steps/`: tables and figures; `text_numbers/`: the numbers quoted in the text.
- `inputs/`: fixed inputs; `expected/`: frozen reference numbers; `data_layout.md`: where the raw data go.
- Method: [pipeline overview](../../docs/pipeline/00_overview.md), [evaluation](../../docs/pipeline/11_evaluation.md).

## Requirements

- Python 3.11 or newer, the package with the `plots` extra: `pip install .[plots]` (from the repository root).
- Static export of the Plotly figures needs Chrome or Chromium (`TRAJLAB_CHROME` if it is not found).
- The raw data (not distributed; see `data_layout.md`).
- Hardware: a workstation with 8–16 cores and 16 GB of memory; about 2 h on 12 cores (text numbers: about 1 h
  more); a few GB of cache.

## Run

```bash
python applications/ant2027/reproduce.py --data-root /path/to/data            # tables and figures
python applications/ant2027/reproduce.py --data-root /path/to/data --text-numbers
python applications/ant2027/reproduce.py --site1 /path/to/site1 --site2 /path/to/site2   # without a data root
```

Outputs go to `outputs/ant2027/` (`--out`), the cache to `<data-root>/cache/ant2027` (`--cache`).
`REPRODUCTION.md` in the output folder lists the comparison: the LaTeX tables must be identical. The numbers behind
the figures and the per-direction measures hold values of single vehicles of the drone recordings; their
references stay with the data and are compared only where they are available. The entry point pins BLAS to one thread per process; multithreaded BLAS can change lane labels at
near-ties from run to run.

`--jobs` sets the number of worker processes of every parallel step. A step started on its own uses its own default
(`steps/direction_measures.py`: 12 workers); pass `--jobs` there too to stay within the memory of the machine.

If your `PYTHONPATH` contains a folder that holds a checkout named `trajlab`, clear it for the run;
Python would otherwise import that folder instead of the installed package.

## What is computed

- **Evaluation chain** (`table2_assignment.tex`, supplementary `perspective_offsets.tex`): label variants (fixed lane widths, point-wise GMM, HMM, heuristic) for three
  perspective settings (none, constant offset per direction, offset per camera view) with Savitzky–Golay kinematics
  (`steps/assignment_runs.py`, `steps/hmm_variant_runs.py`), evaluated with the exclusions of `inputs/paper_exclusions.json`
  (`steps/direction_measures.py`).
- **Processing chain** (Figure 2): the preset `ant2027` (offset per camera view with the robust reading, HMM
  with damped conflict resolution, five-stage stitching, Montanino & Punzo kinematics with the cut of track ends;
  `steps/chain_quality.py`).
- **Figures** (`steps/figures.py`): Figures 1 and 2 in two layouts (A: Figure 1 165 × 55 mm, Figure 2 468 × 190 pt with
  (a) the time-space diagrams and (b) the lane-change durations; B: Figure 1 76 mm high with Figure 2(a) as its second
  row, Figure 2 = (b) alone); the default (`config.yaml`, `figures.variant`) is also written as `figures/figure1.*`,
  `figures/figure2.*`. The paper compares no accelerations: the reproduction no longer produces acceleration densities
  or percentiles for the figures and text numbers (the kinematics reconstruction stays part of the chain).
- **Text numbers** (`text_numbers/`, `--text-numbers`): ground truth on exiD, highD and NGSIM, the highD reference run,
  limitations, the facts behind the figures; also the stitching precision and recall and the joins at the hand-overs,
  which the paper no longer quotes (outputs only). They need highD, exiD and NGSIM.

## Fixed inputs

`inputs/`: the stitching stages (`stitch_choice.json`), the reference-line tolerance (`refline_choice.json`), the exclusions
(`paper_exclusions.json`) and the highD reference curve of Figure 2b (aggregates only).

`inputs/zones_submitted.json`: the hand-over zones of the stitching evaluation behind the **submitted** numbers
(precision / recall 0.995 / 0.951 on the test seeds 11–15, 0.995 / 0.948 for the re-check with the offset per camera
view). They come from `seams.py` at commit 37f6c30 (decimation per track, before the global 10 Hz frame grid). The
current `seams.py` gives the same zones except site1b_r07 dir2 (888–962 m instead of 838–962 m), and the default
evaluation uses the current zones (camera-ready numbers 0.995 / 0.949 and 0.995 / 0.947). The text-number run
computes both: `stitch_eval_test.md` / `stitch_eval_view.md` (current zones) and `stitch_eval_test_submitted.md` /
`stitch_eval_view_submitted.md` (`--zones submitted`, the zones of the submitted numbers).

## Known deviations

- **highD reference curve (Figure 2b).** The public file `inputs/highd_summary.json` holds the quantiles
  0.005–0.995 of the highD lane-change durations, not the single minimum and maximum (license: aggregates only).
  The ECDF of highD in Figure 2b therefore ends at 0.005 and 0.995 instead of 0 and 1; all other numbers are
  unaffected. The maintainers' run with the full aggregates reproduces the figure bit for bit.
- **PDF files** differ from run to run in their creation date; the PNG files are compared.
- **Run times** in the text are hardware-dependent and reported, not compared.
- **Development check (not reproduced).** `text_numbers/limitation_checks.py` check 5 compares samples with |a| > 8 m/s² in
  the paper chain before and after the M&P grid fix (interpolation instead of binning when a recording has at
  most one sample per 10 Hz bin) and the track-end cut. It reads two archived caches
  of the paper chain built with the code before those fixes (`<cache>/p9_view_p12`, `<cache>/p9_view_d61`), which the
  reproduction cannot rebuild from the current code. The reproduction therefore runs checks 1–4 and 6–7 only; with
  the archived caches in the cache folder, run check 5 with
  `python limitation_checks.py --only 5` in `text_numbers/`, with the environment `reproduce.py` sets for a text step
  (`PYTHONPATH` = `src`, `steps`, `text_numbers`; `TRAJLAB_PAPER_OUT`, `TRAJLAB_PAPER_CACHE`). The paper quotes none of
  its numbers; the archived caches carry the former recording names and must be renamed to the keys of
  `inputs/private/` first.

## Version

Cite the tag `v2.0.0` of this repository (commit hash in the top-level README).
