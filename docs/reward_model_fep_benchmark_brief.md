# RewardModel — FEP Benchmark Summary

## Models

| | **A** | **B** |
|---|---|---|
| Split | random (assay) | scaffold (component) |
| Protein | ESM2-35M · sequence | SaProt-35M · structure-aware |
| Molecule | SELFormer · SELFIES | SELFormer · SELFIES |
| Checkpoint | `tri_rankdom_random_median/ckpt-182742` | `tri_rankdom_saprot_selformer_scaffold/ckpt-17530` |
| Epoch | 57 | 5 |

Same architecture: fusion 512 · 8 heads · `mlp_contrastive` · ranking 0.50 | cls 0.25 | contr 0.25

## Validation (ChEMBL-37)

| Model | Groups | Weighted ρ | Macro ρ | ROC-AUC |
|---|---|---|---|---|
| A | 7,997 | **0.487** | 0.459 | 0.882 |
| B | 3,969 | **0.208** | 0.186 | 0.768 |

## Benchmarks

| | Wang 2015 | Merck KGaA |
|---|---|---|
| DOI | 10.1021/ja512751q | 10.1021/acs.jcim.0c00900 |
| Targets | 8 | 8 |
| Ligands | 199 | 264 |
| Affinity | ΔG → pK | IC50 → pIC50 |

ρ computed per target, then aggregated (macro = unweighted, weighted = by ligand count).

## Results

| Benchmark | Model | Weighted ρ | Macro ρ |
|---|---|---|---|
| **Wang** | A | **0.784** | **0.776** |
| | B | 0.652 | 0.681 |
| | control | 0.213 | 0.185 |
| **Merck** | A | **0.603** | **0.645** |
| | B | 0.445 | 0.459 |
| | control | 0.298 | 0.288 |
| **Combined** | A | **0.681** | **0.710** |
| | B | 0.534 | 0.570 |
| | control | 0.262 | 0.237 |

control = untrained fusion + heads, pretrained encoders only

## Training overlap

**387 / 463 ligands (83%) already in training.** PFKFB3 is the only fully unseen target.

| Target | Ligands | Seen | A ρ | B ρ |
|---|---|---|---|---|
| BACE | 36 | 36 | 0.424 | 0.564 |
| CDK2 | 16 | 4 | 0.862 | 0.812 |
| JNK1 | 21 | 21 | 0.957 | 0.618 |
| MCL1 | 42 | 42 | 0.870 | 0.651 |
| p38 | 34 | 34 | 0.927 | 0.600 |
| PTP1B | 23 | 23 | 0.871 | 0.642 |
| Thrombin | 11 | 3 | 0.373 | 0.791 |
| TYK2 | 16 | 15 | 0.921 | 0.774 |
| CDK8 | 33 | 28 | 0.721 | 0.505 |
| c-Met | 24 | 23 | 0.951 | 0.641 |
| Eg5 | 28 | 28 | 0.588 | 0.368 |
| HIF-2α | 42 | 42 | 0.530 | 0.531 |
| **PFKFB3** | 40 | **0** | 0.374 | 0.506 |
| SHP-2 | 26 | 19 | 0.814 | 0.422 |
| SYK | 44 | 42 | 0.342 | 0.166 |
| TNKS2 | 27 | 27 | 0.837 | 0.531 |

## Seen vs unseen

| | PFKFB3 (unseen) | 11 seen targets | corr(overlap, ρ) |
|---|---|---|---|
| A | 0.374 | 0.747 | +0.34 |
| B | 0.506 | 0.553 | −0.08 |

A loses half its ρ on the unseen target. B is flat, and wins there.

## Caveats

- ρ is within-target → protein constant, only molecule branch tested
- B is epoch 5 of a run stopped at 40/100; A ran to 57
- Proteins truncated at 1,024 residues (cuts binding region: c-Met, TYK2, TNKS2, Eg5)
- One unseen target only
