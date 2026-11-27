# Contributing

Bug reports and pull requests are welcome.

## Reporting a problem

Open an issue with a minimal example, using synthetic data where possible (`trajlab.examples`).
Do not attach data you are not allowed to share; most trajectory datasets forbid redistribution.

## Development install

```bash
pip install -e ".[dev]"
pre-commit install          # optional: runs ruff on every commit
```

If your `PYTHONPATH` contains a folder that holds another checkout named `trajlab`, clear it first;
otherwise the tests import that copy.

## Checks

```bash
ruff check .
ruff format --check .
pytest                      # fast default suite; slow, plot and external-data tests are deselected or skipped
pytest -m slow              # slow tests
```

Pull requests must pass `ruff check`, `ruff format --check` and `pytest`.

## Code style

- Formatting and linting with ruff (configuration in `pyproject.toml`, line length 120).
- Public functions and classes have type hints (checked with mypy) and Google-style docstrings:

  ```python
  def gap_s(gap_m: float, speed_mps: float) -> float:
      """Net time gap to the leader.

      Args:
          gap_m: Net distance gap in m.
          speed_mps: Speed of the follower in m/s.

      Returns:
          The time gap in s (``inf`` at standstill).
      """
  ```

- Tests use synthetic data only (`trajlab.examples` and the generators in `tests/`).

## Behavior changes

- New behavior goes behind a configuration option with the old behavior as default, unless it fixes a bug.
- A change of the default output comes with an update of the golden master
  (`pytest tests/processing/test_golden_master.py --update-golden`) and an entry in `CHANGELOG.md`.
- The presets of published papers are pinned (`tests/fixtures/presets_resolved/`); a change to a library default
  must not change them.

## Regression rule for `processing/`

Any change in `processing/` that claims identical output (performance changes in particular) must pass the subset
regression of both papers before it is merged. The regression is a maintainer tool outside this repository: it
compares the published chains bit for bit and needs the licensed data. Contributors can run `pytest` (including
the golden-master tests) and the reproduction of the ANT 2027 results (`applications/ant2027`).

Why: a performance change that was checked on one dataset and declared output-identical once changed lane labels
of the published chains. It converted the interval bounds of the lane-change detector from microsecond to
nanosecond resolution; at 29.97 Hz timestamps the end sample of an interval then fell inside the interval and a few
HMM lane labels per recording direction changed. Only a bit-for-bit comparison against the published chains catches
such effects. Please state in the pull request when a change touches `processing/`, so that a maintainer runs the
regression.
