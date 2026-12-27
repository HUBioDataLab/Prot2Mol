# RewardModel — FEP Benchmark, Decontaminated Training Sets

Five models, identical architecture and schedule, differing only in what was
removed from the scaffold-split training data. Checkpoint per arm = peak
validation weighted Spearman (selected on ChEMBL val only; the benchmark was
never used for selection).

## Arms

| Arm | Filter applied | Train rows | Assays | Benchmark ligands in train |
|---|---|---|---|---|
| control | min-5-ligands only | 1,539,883 | 60,446 | **385 / 463** |
| 1 no_same_ligands | + dup assays, + exact benchmark ligands (ik14) | 1,537,936 | 60,390 | 0 |
| 2 no_similar_ligands | 1 + ECFP4 Tanimoto > 0.50 | 1,536,600 | 60,338 | 0 |
| 3 no_similar_proteins | 1 + target identity > 30% (cd-hit style) | 1,396,452 | 55,478 | 0 |
| 4 both | 1 + both filters | 1,395,983 | 55,454 | 0 |
| random_init | — (untrained fusion + heads, pretrained encoders) | — | — | — |

Architecture: SaProt-35M (structure-aware) + SELFormer (SELFIES), fusion 512 · 8 heads ·
`mlp_contrastive` · ranking 0.50 | cls 0.25 | contr 0.25. 25 epochs, all runs completed.

Checkpoints: control ep7, arm1 ep5, arm2 ep7, arm3 ep4, arm4 ep7.

## Results — benchmarks reported separately

ρ computed per target, then aggregated. macro = unweighted mean over targets,
weighted = weighted by ligand count.

### Wang 2015 / JACS — 8 targets, 199 ligands

| Arm | macro ρ | weighted ρ |
|---|---|---|
| control (leaky) | *0.634* | *0.586* |
| 1 no_same_ligands | 0.532 | 0.479 |
| 2 no_similar_ligands | 0.541 | 0.475 |
| 3 no_similar_proteins | 0.509 | 0.481 |
| 4 both | **0.561** | 0.488 |
| random_init | 0.035 | −0.004 |

### Schindler 2020 / Merck — 8 targets, 264 ligands

| Arm | macro ρ | weighted ρ |
|---|---|---|
| control (leaky) | *0.554* | *0.554* |
| 1 no_same_ligands | 0.324 | 0.308 |
| 2 no_similar_ligands | 0.309 | 0.279 |
| 3 no_similar_proteins | **0.381** | 0.363 |
| 4 both | 0.374 | 0.327 |
| random_init | 0.134 | 0.130 |

Control is italicised because it is **not** a valid entry: 385 of its 463 test
ligands were in its training set.

## Memorization estimate

control − arm 1, same architecture, same schedule, only leakage differs:

| Benchmark | control | arm 1 | drop | % of control |
|---|---|---|---|---|
| JACS | 0.634 | 0.532 | **0.102** | 16% |
| Merck | 0.554 | 0.324 | **0.229** | 41% |

Merck is hit 2.2× harder. JACS series are tight congeneric analogues the model
can still rank from local SAR; Merck is chemically more diverse, so more of the
apparent skill there was recall.

## Comparison with published methods

Published figures are **zero-shot macro Spearman**. LigUnity's zero-shot protocol
removes benchmark ligands from pre-training, which is the same decontamination
as arms 1–4 — so those arms are the comparable rows. LigUnity also publishes
few-shot numbers (20/40/60/80% support); those are higher and NOT comparable.

| Method | JACS ρ | Merck ρ |
|---|---|---|
| FEP+ (OPLS4) — physics | 0.760 | **0.680** |
| HypSeek (ensemble) | **0.782** | 0.545 |
| HypSeek (mean) | 0.724 | 0.503 |
| LigUnity (ensemble) | 0.646 | 0.555 |
| EHIGN | 0.581 | 0.383 |
| LigUnity (mean) | 0.577 | 0.499 |
| **ours — arm 4 (both filters)** | **0.561** | 0.374 |
| **ours — arm 2 (no similar ligands)** | 0.541 | 0.309 |
| **ours — arm 1 (no same ligands)** | 0.532 | 0.324 |
| BindNet | 0.537 | 0.348 |
| Boltz-2 | 0.529 | 0.401 |
| **ours — arm 3 (no similar proteins)** | 0.509 | **0.381** |
| PBCNet | 0.380 | 0.408 |
| GET | 0.375 | 0.421 |
| MM-GB/SA | 0.201 | 0.130 |
| **ours — random_init floor** | 0.035 | 0.134 |

*Published values transcribed from HypSeek's comparison table. Only the
LigUnity→HypSeek JACS headline (0.5774 → 0.7239) was read verbatim from source;
HypSeek's Pearson values (JACS 0.7742, Merck 0.6120) were independently
confirmed. The remaining Spearman entries are unverified against the original
PDFs.*

**Reading.** On JACS the de-leaked model sits mid-pack, between BindNet (0.537)
and EHIGN (0.581), ahead of Boltz-2 (0.529). On Merck it is near EHIGN (0.383)
and below Boltz-2 (0.401), LigUnity (0.555) and FEP+ (0.680).

The control arm would have reported 0.634 / 0.554 — level with LigUnity's
ensemble on both. That number was leakage.

## Per-target ρ

`seen` = benchmark ligands present in the **control** training set.

| Bench | Target | n | seen | control | arm 1 | arm 2 | arm 3 | arm 4 | random |
|---|---|---|---|---|---|---|---|---|---|
| JACS | bace | 36 | 36 | 0.257 | 0.095 | 0.238 | 0.244 | 0.073 | −0.311 |
| JACS | cdk2 | 16 | 2 | 0.812 | 0.688 | 0.850 | 0.744 | 0.679 | 0.335 |
| JACS | jnk1 | 21 | 21 | 0.385 | −0.032 | 0.349 | 0.432 | 0.609 | 0.629 |
| JACS | mcl1 | 42 | 42 | 0.671 | 0.620 | 0.536 | 0.504 | 0.456 | −0.125 |
| JACS | p38 | 34 | 34 | 0.498 | 0.432 | 0.167 | 0.590 | 0.504 | 0.007 |
| JACS | ptp1b | 23 | 23 | 0.824 | 0.805 | 0.782 | 0.342 | 0.543 | 0.072 |
| JACS | thrombin | 11 | 3 | 0.773 | 0.800 | 0.736 | 0.536 | 0.791 | −0.073 |
| JACS | tyk2 | 16 | 15 | 0.856 | 0.850 | 0.665 | 0.679 | 0.829 | −0.253 |
| Merck | cdk8 | 33 | 28 | 0.350 | 0.170 | −0.340 | 0.199 | 0.070 | 0.189 |
| Merck | cmet | 24 | 23 | 0.368 | 0.545 | 0.666 | 0.501 | 0.763 | 0.330 |
| Merck | eg5 | 28 | 28 | 0.526 | 0.591 | 0.482 | 0.598 | 0.511 | −0.096 |
| Merck | hif2a | 42 | 42 | 0.636 | 0.369 | 0.157 | 0.278 | 0.256 | 0.168 |
| Merck | pfkfb3 | 40 | **0** | 0.501 | 0.462 | 0.373 | 0.708 | 0.294 | −0.075 |
| Merck | shp2 | 26 | 19 | 0.789 | 0.156 | 0.396 | 0.486 | 0.632 | 0.145 |
| Merck | syk | 44 | 42 | 0.587 | −0.001 | 0.210 | 0.021 | −0.007 | 0.227 |
| Merck | tnks2 | 27 | 27 | 0.673 | 0.303 | 0.526 | 0.253 | 0.477 | 0.181 |

### Internal consistency check

PFKFB3 is the one target with **zero** overlap even in control. Its ρ moves
0.501 → 0.462 (−0.038) when leakage is removed — essentially flat, as it must be,
since there was nothing to remove. Every target that did drop sharply (SHP-2
−0.633, SYK −0.589, TNKS2 −0.370) had 73–100% overlap.

High overlap does not always mean memorization: TYK2 (94% seen) and PTP1B (100%
seen) barely move, so the model was generalizing on those series.

## Held-out ChEMBL test (same test set for all five)

| Arm | weighted ρ | macro ρ | ROC-AUC | shuffled-protein ρ | retained |
|---|---|---|---|---|---|
| control | 0.2065 | 0.1797 | 0.756 | 0.1664 | 80.6% |
| 1 | 0.2167 | 0.1873 | 0.741 | 0.1721 | 79.4% |
| 2 | 0.2088 | 0.1823 | 0.756 | 0.1579 | 75.6% |
| 3 | 0.2106 | 0.1772 | 0.730 | 0.1528 | 72.6% |
| 4 | 0.2167 | 0.1861 | 0.751 | 0.1485 | 68.5% |

General ChEMBL ranking is unchanged across arms (0.206–0.217), so the benchmark
differences come from leakage, not from a weaker model.

Protein-shuffle retention falls monotonically with filter strictness
(80.6% → 68.5%): removing homologous proteins forces slightly more use of the
protein branch. 68.5% is still very high — the model remains largely
protein-blind, which is a loss-function problem, not a data problem.

## Caveats

- ρ is within-target, so the protein is constant inside each group; only the
  molecule branch is under test.
- Proteins truncated at 1,024 residues, which cuts the binding region for c-Met,
  TYK2, TNKS2 and Eg5.
- Arms 1 and 2 differ by 1,336 training rows (0.08%); their difference is noise.
- Published comparison values are transcribed, not reproduced — see note above.
- `pooled` ρ (across all targets at once) is near zero for arm 4; cross-target
  score calibration is lost when homologous proteins are removed. macro and
  weighted are the meaningful metrics here.

## Pearson correlation

Computed from the same score CSVs as the Spearman numbers (`reward_model/data/fep_results/*_scores.csv`).
Per-target Pearson r, then aggregated. `macro` = unweighted mean over the 8 targets — the aggregation LigUnity uses.
Full output: `reward_model/data/fep_results/pearson_summary.csv`, `pearson_per_target.csv`.

### JACS (8 targets, 199 ligands)

| Arm | macro r | weighted r | macro r² | pooled r |
|---|---|---|---|---|
| control (leaky) | 0.6466 | 0.6045 | 0.4584 | 0.6699 |
| 1 no_same_ligands | 0.5191 | 0.4836 | 0.3505 | 0.6043 |
| 2 no_similar_ligands | 0.5737 | 0.5095 | 0.3759 | 0.5551 |
| 3 no_similar_proteins | 0.5547 | 0.5236 | 0.3238 | 0.4049 |
| 4 both | 0.5735 | 0.5019 | 0.3794 | 0.0306 |
| random_init | 0.0454 | −0.0060 | 0.0833 | 0.2927 |

### Merck (8 targets, 264 ligands)

| Arm | macro r | weighted r | macro r² | pooled r |
|---|---|---|---|---|
| control (leaky) | 0.5730 | 0.5650 | 0.3376 | 0.6109 |
| 1 no_same_ligands | 0.3611 | 0.3426 | 0.1701 | 0.5138 |
| 2 no_similar_ligands | 0.3259 | 0.2919 | 0.2002 | 0.4809 |
| 3 no_similar_proteins | 0.4038 | 0.3837 | 0.2006 | 0.3699 |
| 4 both | 0.3765 | 0.3309 | 0.2023 | 0.1060 |
| random_init | 0.0871 | 0.0930 | 0.0159 | 0.2286 |

### Per-target Pearson r

| Bench | Target | ctrl | arm1 | arm2 | arm3 | arm4 | rand |
|---|---|---|---|---|---|---|---|
| JACS | bace | 0.366 | 0.221 | 0.339 | 0.310 | 0.079 | −0.320 |
| JACS | cdk2 | 0.826 | 0.686 | 0.814 | 0.699 | 0.708 | 0.259 |
| JACS | jnk1 | 0.348 | −0.072 | 0.408 | 0.586 | 0.518 | 0.641 |
| JACS | mcl1 | 0.649 | 0.609 | 0.522 | 0.522 | 0.488 | −0.202 |
| JACS | p38 | 0.510 | 0.445 | 0.223 | 0.562 | 0.483 | −0.018 |
| JACS | ptp1b | 0.886 | 0.777 | 0.780 | 0.454 | 0.708 | 0.146 |
| JACS | thrombin | 0.756 | 0.710 | 0.783 | 0.563 | 0.809 | −0.153 |
| JACS | tyk2 | 0.832 | 0.777 | 0.721 | 0.742 | 0.795 | 0.011 |
| Merck | cdk8 | 0.436 | 0.172 | −0.290 | 0.272 | 0.074 | 0.231 |
| Merck | cmet | 0.530 | 0.553 | 0.663 | 0.503 | 0.751 | 0.111 |
| Merck | eg5 | 0.554 | 0.698 | 0.571 | 0.723 | 0.478 | −0.062 |
| Merck | hif2a | 0.529 | 0.228 | −0.001 | 0.269 | 0.214 | 0.125 |
| Merck | pfkfb3 | 0.506 | 0.492 | 0.420 | 0.626 | 0.320 | −0.015 |
| Merck | shp2 | 0.686 | 0.142 | 0.357 | 0.378 | 0.487 | 0.045 |
| Merck | syk | 0.587 | 0.158 | 0.279 | 0.084 | 0.029 | 0.183 |
| Merck | tnks2 | 0.757 | 0.445 | 0.608 | 0.375 | 0.660 | 0.079 |

### Against LigUnity's published Pearson

Table S2, zero-shot column (LigUnity trained excluding assays identical to FEP assays — same protein and ligands; assay-level only, weaker than our arm 1):

| | JACS r | Merck r |
|---|---|---|
| LigUnity | 0.690 | 0.494 |
| PBCNet | 0.648 | 0.468 |
| ours — arm 1 | 0.519 | 0.361 |
| ours — arm 2 | 0.574 | 0.326 |
| ours — arm 3 | 0.555 | 0.404 |
| ours — arm 4 | 0.574 | 0.377 |
| ours — control (leaky) | 0.647 | 0.573 |

Table S3 "no mask" r²: JACS 0.389, Merck 0.333. Ours (macro r²): JACS 0.324–0.379, Merck 0.170–0.202.

Caveat: our score is an uncalibrated listwise-ranking output, not a predicted pK. Pearson is shift/scale invariant so this is valid, but any nonlinearity between score and pK depresses r relative to a regression-trained model. Spearman is the fairer metric for our architecture.
