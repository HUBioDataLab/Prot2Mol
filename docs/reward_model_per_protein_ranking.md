# Per-protein ranking quality on our own val / test splits

How well does each model rank ligands **within a single protein**? Spearman is computed inside each
assay (affinities are only comparable there), then aggregated to the protein:

- **macro ρ** — unweighted mean of that protein's assay ρ values
- **weighted ρ** — same, weighted by the number of ligands in each assay

An assay contributes a ρ only if it has **≥5 ligands** and more than one distinct pchembl value.
That keeps 91.9% of test rows; without it the top of every list is ρ=1.0 flukes from 3-ligand assays.

Each model was scored at its **peak validation-Spearman** checkpoint. val and test are identical
across all five arms — only the training data differed.

## Overall

| Arm | split | proteins | scored ligands | macro ρ | weighted ρ | % proteins ρ>0 | % ρ>0.5 |
|---|---|---|---|---|---|---|---|
| control (leaky) | val | 955 | 126,111 | 0.1656 | 0.2024 | 78.4% | 9.2% |
| control (leaky) | test | 911 | 125,816 | 0.1570 | 0.2147 | 76.2% | 8.9% |
| 1 no_same_ligands | val | 955 | 126,111 | 0.1617 | 0.2082 | 76.8% | 10.5% |
| 1 no_same_ligands | test | 911 | 125,816 | 0.1745 | 0.2180 | 77.9% | 13.0% |
| 2 no_similar_ligands | val | 955 | 126,111 | 0.1536 | 0.2062 | 75.8% | 10.3% |
| 2 no_similar_ligands | test | 911 | 125,816 | 0.1688 | 0.2220 | 77.8% | 11.1% |
| 3 no_similar_proteins | val | 955 | 126,111 | 0.1505 | 0.1934 | 73.6% | 10.9% |
| 3 no_similar_proteins | test | 911 | 125,816 | 0.1788 | 0.2106 | 78.4% | 11.0% |
| 4 both | val | 955 | 126,111 | 0.1507 | 0.1988 | 74.9% | 10.3% |
| 4 both | test | 911 | 125,816 | 0.1683 | 0.2103 | 77.9% | 10.0% |

**All five arms land within 0.03 of each other on both splits.** Decontamination targeted the FEP
benchmarks, not this split, so our own held-out performance is essentially unchanged — the expected
result, and evidence the filtering removed benchmark leakage rather than general signal.

**macro ρ (~0.16) sits well below weighted ρ (~0.21)**: the model ranks well-sampled proteins better
than sparsely-sampled ones.

| scored-ligand quartile (test) | proteins | median ligands | mean ρ |
|---|---|---|---|
| Q1 fewest | 229 | 8 | 0.135 |
| Q2 | 232 | 22 | 0.189 |
| Q3 | 223 | 62 | 0.164 |
| Q4 most | 227 | 272 | 0.216 |

The effect is real but weak — Spearman(log ligands, ρ) = +0.10 on test, +0.14 on val. Data volume
explains some of the spread between proteins, not most of it.

## test — top 25 proteins

Ranked by mean weighted ρ across the five arms. Restricted to proteins with ≥20 scored
ligands (599 of 911), so one lucky assay cannot reach the top.

| gene | accession | ligands | assays | median assay | ctrl | arm1 | arm2 | arm3 | arm4 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Gcgr | Q61606 | 48 | 1 | 48 | 0.811 | 0.762 | 0.743 | 0.812 | 0.803 | 0.786 |
| TK | P06479 | 32 | 1 | 32 | 0.534 | 0.836 | 0.814 | 0.797 | 0.805 | 0.757 |
| CSNK1D | P48730 | 28 | 1 | 28 | 0.739 | 0.739 | 0.745 | 0.738 | 0.726 | 0.737 |
| SMYD2 | Q9NRG4 | 73 | 4 | 14 | 0.722 | 0.644 | 0.752 | 0.754 | 0.691 | 0.713 |
| Ccr1 | A6I4C9 | 21 | 2 | 10 | 0.551 | 0.676 | 0.485 | 0.664 | 0.678 | 0.611 |
| KIF11 | P52732 | 34 | 2 | 17 | 0.667 | 0.502 | 0.630 | 0.452 | 0.534 | 0.557 |
| SIGMAR1 | Q60492 | 43 | 4 | 11 | 0.663 | 0.451 | 0.699 | 0.517 | 0.447 | 0.555 |
| PDE4C | Q08493 | 115 | 3 | 54 | 0.473 | 0.592 | 0.558 | 0.539 | 0.582 | 0.549 |
| BCL2L1 | Q07817 | 50 | 2 | 25 | 0.512 | 0.546 | 0.570 | 0.584 | 0.526 | 0.548 |
| PPM1D | O15297 | 21 | 1 | 21 | 0.433 | 0.660 | 0.544 | 0.472 | 0.624 | 0.547 |
| MAP3K8 | P41279 | 45 | 4 | 8 | 0.549 | 0.476 | 0.529 | 0.624 | 0.542 | 0.544 |
| MARK3 | P27448 | 35 | 2 | 18 | 0.580 | 0.557 | 0.548 | 0.574 | 0.456 | 0.543 |
| PDE4A | P27815 | 131 | 3 | 55 | 0.579 | 0.621 | 0.470 | 0.453 | 0.561 | 0.537 |
| DPP7 | Q9UHL4 | 49 | 2 | 24 | 0.485 | 0.547 | 0.573 | 0.533 | 0.542 | 0.536 |
| CLK2 | P49760 | 20 | 1 | 20 | 0.339 | 0.472 | 0.533 | 0.707 | 0.610 | 0.532 |
| PLK3 | Q9H4B4 | 26 | 2 | 13 | 0.366 | 0.606 | 0.585 | 0.504 | 0.568 | 0.526 |
| KRAS | P01116 | 637 | 6 | 28 | 0.624 | 0.541 | 0.355 | 0.574 | 0.524 | 0.524 |
| ADRA1D | P25100 | 21 | 2 | 10 | 0.534 | 0.493 | 0.378 | 0.608 | 0.604 | 0.523 |
| RAF1 | P04049 | 306 | 2 | 153 | 0.536 | 0.461 | 0.537 | 0.512 | 0.539 | 0.517 |
| UL23 | Q6L709 | 32 | 1 | 32 | -0.019 | 0.602 | 0.555 | 0.738 | 0.693 | 0.514 |
| KIF18A | Q8NI77 | 34 | 2 | 17 | 0.592 | 0.486 | 0.502 | 0.540 | 0.433 | 0.511 |
| TRPM8 | Q7Z2W7 | 31 | 1 | 31 | 0.621 | 0.596 | 0.615 | 0.350 | 0.349 | 0.506 |
| Gpbar1 | Q80SS6 | 20 | 1 | 20 | 0.547 | 0.478 | 0.211 | 0.642 | 0.650 | 0.506 |
| PRKCZ | Q05513 | 24 | 1 | 24 | 0.338 | 0.447 | 0.612 | 0.647 | 0.474 | 0.504 |
| PTGES | O14684 | 28 | 1 | 28 | 0.486 | 0.545 | 0.494 | 0.429 | 0.557 | 0.502 |

## test — bottom 12

| gene | accession | ligands | assays | median assay | ctrl | arm1 | arm2 | arm3 | arm4 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| F9 | P00740 | 90 | 2 | 45 | -0.627 | -0.585 | -0.327 | -0.392 | -0.660 | -0.518 |
| KCNJ5 | P48544 | 28 | 1 | 28 | -0.317 | -0.127 | -0.461 | -0.319 | -0.313 | -0.308 |
| Mapk11 | Q9WUI1 | 20 | 1 | 20 | -0.350 | -0.240 | -0.404 | -0.335 | -0.138 | -0.293 |
| LDHA | P00338 | 23 | 2 | 12 | -0.320 | -0.492 | -0.045 | -0.175 | -0.413 | -0.289 |
| MKNK1 | Q9BUB5 | 32 | 1 | 32 | 0.057 | -0.328 | -0.148 | -0.547 | -0.377 | -0.269 |
| MCL1 | Q07820 | 142 | 3 | 53 | -0.215 | -0.265 | -0.292 | -0.211 | -0.312 | -0.259 |
| FPR2 | P25090 | 107 | 4 | 30 | -0.282 | -0.344 | -0.137 | -0.171 | -0.340 | -0.255 |
|  | P03468 | 47 | 1 | 47 | -0.170 | -0.577 | -0.338 | 0.107 | -0.284 | -0.252 |
| DYRK2 | Q92630 | 59 | 2 | 30 | 0.163 | -0.571 | -0.302 | -0.170 | -0.366 | -0.249 |
| KEAP1 | Q14145 | 49 | 3 | 18 | -0.233 | -0.226 | -0.352 | -0.233 | -0.191 | -0.247 |
| Chrm4 | P08485 | 22 | 2 | 11 | -0.080 | -0.376 | -0.194 | -0.302 | -0.165 | -0.223 |
| PREP | P48147 | 28 | 1 | 28 | -0.187 | -0.389 | 0.049 | -0.291 | -0.286 | -0.221 |

## val — top 25 proteins

Ranked by mean weighted ρ across the five arms. Restricted to proteins with ≥20 scored
ligands (632 of 955), so one lucky assay cannot reach the top.

| gene | accession | ligands | assays | median assay | ctrl | arm1 | arm2 | arm3 | arm4 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| PTH1R | Q03431 | 25 | 1 | 25 | 0.660 | 0.871 | 0.603 | 0.821 | 0.836 | 0.758 |
| Trpv1 | O35433 | 25 | 1 | 25 | 0.690 | 0.756 | 0.682 | 0.776 | 0.584 | 0.698 |
| MMP10 | P09238 | 31 | 1 | 31 | 0.694 | 0.718 | 0.709 | 0.567 | 0.756 | 0.689 |
| Soat1 | O70536 | 26 | 1 | 26 | 0.678 | 0.786 | 0.684 | 0.706 | 0.566 | 0.684 |
| COMT | P21964 | 23 | 1 | 23 | 0.733 | 0.678 | 0.585 | 0.672 | 0.678 | 0.669 |
| PDE2A3 | B3VTJ2 | 33 | 2 | 16 | 0.726 | 0.817 | 0.617 | 0.658 | 0.509 | 0.666 |
| CACNA1B | Q00975 | 34 | 2 | 17 | 0.512 | 0.534 | 0.663 | 0.756 | 0.722 | 0.637 |
| Ephx2 | P34914 | 27 | 1 | 27 | 0.545 | 0.689 | 0.528 | 0.701 | 0.613 | 0.615 |
| CASP1 | P29466 | 50 | 3 | 15 | 0.598 | 0.595 | 0.507 | 0.664 | 0.679 | 0.609 |
| Mgll | O35678 | 21 | 2 | 10 | 0.631 | 0.593 | 0.574 | 0.505 | 0.546 | 0.570 |
| BCL2L1 | Q07817 | 56 | 3 | 15 | 0.692 | 0.541 | 0.579 | 0.544 | 0.471 | 0.566 |
| AVPR1B | P47901 | 26 | 1 | 26 | 0.496 | 0.459 | 0.678 | 0.710 | 0.482 | 0.565 |
| PTAFR | P25105 | 26 | 1 | 26 | 0.336 | 0.595 | 0.756 | 0.615 | 0.464 | 0.553 |
| DPP4 | P27487 | 97 | 5 | 20 | 0.540 | 0.608 | 0.565 | 0.553 | 0.488 | 0.551 |
| EGLN1 | Q9GZT9 | 173 | 6 | 17 | 0.556 | 0.561 | 0.547 | 0.503 | 0.587 | 0.551 |
| USP9X | Q93008 | 58 | 1 | 58 | 0.477 | 0.418 | 0.484 | 0.748 | 0.628 | 0.551 |
| Oprk1 | P33534 | 29 | 2 | 14 | 0.405 | 0.604 | 0.679 | 0.606 | 0.394 | 0.538 |
| RHOA | P61586 | 35 | 1 | 35 | 0.537 | 0.530 | 0.441 | 0.655 | 0.487 | 0.530 |
| tmk | P9WKE1 | 35 | 1 | 35 | 0.630 | 0.410 | 0.541 | 0.531 | 0.466 | 0.516 |
| Gcgr | P30082 | 24 | 2 | 12 | 0.637 | 0.521 | 0.509 | 0.457 | 0.425 | 0.510 |
| CDC7 | O00311 | 44 | 2 | 22 | 0.515 | 0.646 | 0.499 | 0.477 | 0.395 | 0.506 |
| WNT3A | P56704 | 86 | 4 | 25 | 0.436 | 0.587 | 0.536 | 0.438 | 0.455 | 0.490 |
|  | P27958 | 310 | 3 | 17 | 0.500 | 0.612 | 0.430 | 0.549 | 0.333 | 0.485 |
| Htr1a | P19327 | 173 | 11 | 16 | 0.543 | 0.446 | 0.521 | 0.420 | 0.482 | 0.483 |
| RET | P07949 | 781 | 13 | 73 | 0.433 | 0.413 | 0.538 | 0.533 | 0.495 | 0.482 |

## val — bottom 12

| gene | accession | ligands | assays | median assay | ctrl | arm1 | arm2 | arm3 | arm4 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| fimH | P08191 | 36 | 1 | 36 | -0.466 | -0.659 | -0.600 | -0.736 | -0.635 | -0.619 |
| TRPC3 | Q13507 | 32 | 1 | 32 | -0.541 | -0.426 | -0.503 | -0.656 | -0.552 | -0.536 |
| APC | P25054 | 25 | 1 | 25 | -0.680 | -0.499 | -0.421 | -0.608 | -0.352 | -0.512 |
| PDEB1 | Q8WQX9 | 28 | 1 | 28 | -0.477 | -0.544 | -0.411 | -0.573 | -0.445 | -0.490 |
| M2-1 | P04545 | 41 | 1 | 41 | -0.465 | -0.040 | -0.474 | -0.496 | -0.568 | -0.409 |
| UGT2B7 | P16662 | 48 | 1 | 48 | -0.560 | -0.520 | -0.448 | -0.280 | -0.211 | -0.404 |
| TRPC6 | Q9Y210 | 36 | 2 | 18 | -0.375 | -0.402 | -0.251 | -0.454 | -0.471 | -0.391 |
| ELOVL6 | Q9H5J4 | 29 | 1 | 29 | -0.589 | -0.107 | -0.479 | -0.180 | -0.559 | -0.383 |
| HRH1 | P35367 | 30 | 1 | 30 | -0.234 | -0.354 | -0.508 | -0.031 | -0.486 | -0.323 |
| EDNRA | P25101 | 29 | 3 | 7 | -0.237 | -0.245 | -0.256 | -0.261 | -0.282 | -0.256 |
| PGR | P06186 | 40 | 1 | 40 | 0.135 | -0.194 | -0.341 | -0.469 | -0.137 | -0.201 |
| ICAM1 | P05362 | 33 | 1 | 33 | -0.284 | -0.110 | -0.222 | -0.057 | -0.314 | -0.197 |

## The 16 FEP benchmark targets, measured on our own test split

14 of the 16 appear here with at least one scorable assay. These are ordinary ChEMBL assays for
those proteins, not the FEP congeneric series, so they are not comparable to the benchmark results —
but they show whether the model understands each target at all.

| gene | accession | ligands | assays | median assay | ctrl | arm1 | arm2 | arm3 | arm4 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| EG5 | P52732 | 34 | 2 | 17 | 0.667 | 0.502 | 0.630 | 0.452 | 0.534 | 0.557 |
| p38a | Q16539 | 358 | 15 | 27 | 0.346 | 0.426 | 0.439 | 0.463 | 0.333 | 0.401 |
| JNK1 | P45983 | 80 | 5 | 7 | 0.498 | 0.290 | 0.458 | 0.399 | 0.328 | 0.394 |
| BACE1 | P56817 | 1,706 | 52 | 18 | 0.472 | 0.479 | 0.478 | 0.255 | 0.275 | 0.392 |
| PTP1B | P18031 | 98 | 10 | 10 | 0.309 | 0.436 | 0.466 | 0.303 | 0.300 | 0.363 |
| CDK2 | P24941 | 74 | 4 | 19 | 0.306 | 0.461 | 0.381 | 0.377 | 0.162 | 0.337 |
| cMET | P08581 | 1,581 | 25 | 30 | 0.151 | 0.239 | 0.277 | 0.405 | 0.395 | 0.293 |
| thrombin | P00734 | 370 | 30 | 9 | 0.238 | 0.224 | 0.210 | 0.207 | 0.223 | 0.220 |
| PFKFB3 | Q16875 | 25 | 1 | 25 | 0.053 | 0.348 | 0.039 | 0.177 | 0.250 | 0.174 |
| SYK | P43405 | 726 | 12 | 35 | 0.161 | 0.200 | 0.131 | 0.167 | 0.121 | 0.156 |
| TYK2 | P29597 | 712 | 11 | 38 | 0.138 | 0.122 | 0.154 | 0.098 | 0.151 | 0.132 |
| TNKS2 | Q9H2K2 | 110 | 6 | 8 | 0.008 | 0.055 | 0.171 | 0.126 | -0.051 | 0.062 |
| CDK8 | P49336 | 60 | 2 | 30 | -0.136 | -0.037 | -0.132 | -0.173 | -0.263 | -0.148 |
| MCL1 | Q07820 | 142 | 3 | 53 | -0.215 | -0.265 | -0.292 | -0.211 | -0.312 | -0.259 |

MCL1 is the striking one: **−0.259 here, 0.609 on the JACS benchmark** (arm 1). Same protein,
opposite result. The JACS MCL1 set is one tight congeneric series; our test split's MCL1 assays are
heterogeneous ChEMBL data. The model handles the series and fails the mixture.

## Cross-arm consistency

Per-protein ρ correlates at median Spearman **0.65** between any two arms (range 0.61–0.71), with a
mean per-protein spread of **0.10** across the five. Which proteins the model is good and bad at is
a property of the target and its data, not of which decontamination arm was trained.

## Files

| File | Contents |
|---|---|
| `reward_model/data/per_protein/{arm}_{split}.csv` | every protein, full detail (10 files) |
| `reward_model/data/per_protein/{arm}_{split}.md` | top 30 / bottom 15 per arm (10 files) |
| `reward_model/data/per_protein/ALLARMS_{split}.csv` | all five arms side by side |
| `reward_model/data/per_protein/summary.csv` | the overall table above |
| `reward_model/data/split_scores/{arm}_{split}.parquet` | raw per-row model scores |
