# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The statistics of the library: one generator per statistic and key-sorted inputs."""

import numpy as np
import pandas as pd

from trajlab.analysis.statistics import agreement, bootstrap, tests


def test_bootstrap_ignores_row_order_and_call_order():
    rng0 = np.random.default_rng(1)
    df = pd.DataFrame({"set": "M", "dataset": "d", "unit": rng0.integers(0, 12, 300).astype(str),
                       "id": np.arange(300).astype(str), "x": rng0.normal(size=300)})  # fmt: skip
    stat = lambda d: float(d["x"].mean())  # noqa: E731
    a = bootstrap.cluster_bootstrap(df, stat, rng=bootstrap.generator(7, "mean x"), n=200)
    bootstrap.generator(7, "other").random(1000)  # an unrelated statistic in between
    b = bootstrap.cluster_bootstrap(
        df.sample(frac=1.0, random_state=3), stat, rng=bootstrap.generator(7, "mean x"), n=200
    )
    assert a == b


def test_ccc_and_mcnemar_as_the_scripts():
    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.1, 1.9, 3.2, 3.9])
    mx, my = x.mean(), y.mean()
    assert agreement.ccc(x, y) == 2 * np.mean((x - mx) * (y - my)) / (np.var(x) + np.var(y) + (mx - my) ** 2)
    n10, n01, p = tests.mcnemar_exact([True, True, False, False], [True, False, True, True])
    assert (n10, n01) == (1, 2) and 0 < p <= 1
