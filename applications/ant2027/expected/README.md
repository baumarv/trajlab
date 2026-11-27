# ANT 2027 — reference numbers (tag `ant2027-numbers-v3`)

Paper chain: Step 5 = V3 (HMM, damped conflict resolution, min auxiliary-lane zone 50 m; = V2 on our data), robust reading of the per-view offset (no view changed on our data).

## Supplementary — perspective correction (`perspective_offsets.tex`)

| correction | Site 1, campaign 1a | Site 1, campaign 1b | Site 2, campaign 2 | HGV > 1 m off assigned centre (all) |
|---|---|---|---|---|
| no correction | 14.6 | 25.2 | 9.2 | 56.9 |
| constant offset per direction | 76.1 | 39.1 | 73.6 | 33.3 |
| offset per camera view | 76.1 | 69.1 | 73.6 | 9.5 |
| (reference) cars | 81.4 | 81.8 | 77.5 | 1.0 |

| assignment | unexpl. leader ch./vkm all | unexpl. leader ch./vkm campaign 1b | lane changes/vkm all | in-lane overtakings/100 vkm all | in-lane overtakings/100 vkm campaign 1b | in-lane overtakings/100 vkm congested |
|---|---|---|---|---|---|---|
| Fixed lane widths | 0.536 | 0.88 | 0.676 | 2.14 | 3.71 | 24.1 |
| Point-wise GMM | 0.0886 | 0.142 | 0.514 | 0.258 | 0.45 | 1.73 |
| Heuristic | 0.102 | 0.16 | 0.489 | 0.521 | 0.908 | 6.04 |
| HMM | 0.0877 | 0.139 | 0.485 | 0.182 | 0.317 | 1.04 |

| assignment | unexpl. leader ch./vkm all | unexpl. leader ch./vkm campaign 1b | lane changes/vkm all | in-lane overtakings/100 vkm all | in-lane overtakings/100 vkm campaign 1b | in-lane overtakings/100 vkm congested |
|---|---|---|---|---|---|---|
| Fixed lane widths | 0.74 | 1.24 | 0.714 | 8.22 | 14.4 | 67.5 |
| Point-wise GMM | 0.307 | 0.525 | 0.594 | 4.53 | 7.93 | 34.1 |
| Heuristic | 0.344 | 0.585 | 0.667 | 3.26 | 5.72 | 21.3 |
| HMM | 0.302 | 0.516 | 0.633 | 3.08 | 5.4 | 19.4 |


## Table 2 — lane assignment

`table2_assignment.tex`; full table with all variants: `../table3_variants.md`.

LaTeX: ok, overfull boxes 1
