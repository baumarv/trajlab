# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Writes Tables 1-2 and the supplementary perspective table of the ANT 2027 reproduction to ``<TRAJLAB_PAPER_OUT>/tables`` from the measures of ``direction_measures.py``.

Numbered as in the paper. Table 1 (data, ``table1_data.tex``): ``paper_tables.table1`` on ``data_inventory.csv`` and
the per-direction measures; Table 2 (lane assignment, ``table2_assignment.tex``): written by ``table3_variants.py``,
copied here. Supplementary, not printed in the paper (``perspective_offsets.tex``): ``perspective_tables.tables`` with
the HMM V3 labels (= V2 on these data: no auxiliary-lane zones). The paper has no quality table;
the former Table 4 is no longer written.
"""

import shutil

import pandas as pd

from common import OUT, RESULTS

TABLES = OUT / "tables"


def main() -> None:
    import perspective_tables
    import paper_tables

    TABLES.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(RESULTS / "direction_metrics_excl_hmm.csv")
    (TABLES / "table1_data.tex").write_text(paper_tables.table1_tex(paper_tables.table1(m)), encoding="utf-8")
    perspective_tables.OUT_DIR, perspective_tables.PREFIX = TABLES, "_tmp_"
    perspective_tables.tables(m, "V2")
    (TABLES / "_tmp_table2a.tex").replace(TABLES / "perspective_offsets.tex")
    for f in ("_tmp_table2b.tex", "_tmp_tables.md"):
        (TABLES / f).unlink(missing_ok=True)
    shutil.copy(RESULTS / "final_v3" / "table2_assignment.tex", TABLES / "table2_assignment.tex")
    print("tables written to", TABLES)


if __name__ == "__main__":
    main()
