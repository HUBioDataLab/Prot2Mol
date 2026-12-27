# RewardModel — Validation and FEP Benchmark Results

Two selected RewardModel checkpoints, evaluated first on their own ChEMBL-37 validation
splits and then on two published FEP benchmark sets.

---

## 1. The two models

Both use the same architecture (`tri_rankdom`) and differ only in the protein encoder.

| | **Model A — random split** | **Model B — scaffold split** |
|---|---|---|
| Protein encoder | ESM2-35M (`facebook/esm2_t12_35M_UR50D`) | SaProt-35M (`westlake-repl/SaProt_35M_AF2`) |
| Protein input | amino-acid sequence | structure-aware (AlphaFold 3Di, pLDDT<70 masked) |
| Molecule encoder | SELFormer (SELFIES) | SELFormer (SELFIES) |
| Checkpoint | `fusion512_tri_rankdom_random_median/checkpoint-182742` | `..._saprot_selformer_scaffold_median/checkpoint-17530` |
| Epoch | 57 | 5 |

**Shared recipe:** fusion 512 / 8 heads / non-linear projection / residual / dropout 0.0;
protein mean-pooling, molecule CLS, joint CLS; `pair_scoring_mode: mlp_contrastive`;
loss weights ranking 0.50 | classification 0.25 | contrastive 0.25.

---

## 2. Validation performance (ChEMBL-37)

Spearman ρ between predicted ranking score and experimental pChEMBL, computed per assay
group. **Macro** = unweighted mean over groups; **weighted** = weighted by group size.

| Model | Split | Groups | Weighted ρ | Macro ρ | ROC-AUC | Loss |
|---|---|---|---|---|---|---|
| A | random (assay) | 7,997 | **0.4865** | 0.4585 | 0.882 | 2.18 |
| B | scaffold (component) | 3,969 | **0.2084** | 0.1863 | 0.768 | 3.06 |

The two numbers are not directly comparable: the scaffold split holds out whole molecular
scaffolds and is by design the harder task.

---

## 3. The benchmarks

| | Wang 2015 (JACS set) | Merck KGaA set |
|---|---|---|
| Reference | [10.1021/ja512751q](https://doi.org/10.1021/ja512751q) | [10.1021/acs.jcim.0c00900](https://doi.org/10.1021/acs.jcim.0c00900) |
| Targets | 8 — BACE, CDK2, JNK1, MCL1, p38, PTP1B, Thrombin, TYK2 | 8 — CDK8, c-Met, Eg5, HIF-2α, PFKFB3, SHP-2, SYK, TNKS2 |
| Ligands | 199 | 264 |
| Source | `schrodinger/public_binding_free_energy_benchmark` (MIT) | `MCompChem/fep-benchmark` (MIT) |
| Affinity | ΔG kcal/mol → pK at 298.15 K | IC50 → pIC50 |

Ligand counts match the publications exactly. For the JACS set this required collapsing
tautomer/protomer duplicates by InChIKey (243 SDF records → 199 unique ligands); the
collapsed states had no conflicting affinities.

Each target forms one ranking group, matching how the validation metric is computed.

---

## 4. Benchmark results

| Benchmark | Ligands | Model | Weighted ρ | Macro ρ |
|---|---|---|---|---|
| **Wang 2015** | 199 | A — random / ESM2 | **0.784** | **0.776** |
| | | B — scaffold / SaProt | 0.652 | 0.681 |
| | | *untrained control* | *0.213* | *0.185* |
| **Merck** | 264 | A — random / ESM2 | **0.603** | **0.645** |
| | | B — scaffold / SaProt | 0.445 | 0.459 |
| | | *untrained control* | *0.298* | *0.288* |
| **Combined** | 463 | A — random / ESM2 | **0.681** | **0.710** |
| | | B — scaffold / SaProt | 0.534 | 0.570 |
| | | *untrained control* | *0.262* | *0.237* |

The **untrained control** is the same architecture with randomly initialised fusion layers
and heads, keeping only the pretrained encoders. It is included because molecular size
alone correlates with potency; both trained models score roughly 2–3× above it.

---

## 5. Training-set overlap

The benchmark targets are all well represented in ChEMBL-37, so most benchmark ligands
were seen during training.

- **387 of 463 ligands (83%)** appear in the training set.
- Ligand-only and ligand–target-pair overlap are **identical**: every benchmark ligand
  found in training appears there with its own target.
- Matching must ignore protonation state. The benchmarks ship ligands in binding-site
  forms (`C(=O)[O-]`, `[NH+]`) while ChEMBL stores neutral forms, so exact-InChIKey
  matching finds only 222 (48%) and misses 165 identical compounds. Matching on
  heavy-atom connectivity gives the correct 83%.
- **PFKFB3 (40 ligands) is the only fully unseen target.**

### Per target

"Seen" counts ligands whose connectivity appears in the training set.

| Benchmark | Target | Ligands | Seen in training | Model A ρ | Model B ρ |
|---|---|---|---|---|---|
| Wang | BACE | 36 | 36 | 0.424 | 0.564 |
| Wang | CDK2 | 16 | 4 | 0.862 | 0.812 |
| Wang | JNK1 | 21 | 21 | 0.957 | 0.618 |
| Wang | MCL1 | 42 | 42 | 0.870 | 0.651 |
| Wang | p38 | 34 | 34 | 0.927 | 0.600 |
| Wang | PTP1B | 23 | 23 | 0.871 | 0.642 |
| Wang | Thrombin | 11 | 3 | 0.373 | 0.791 |
| Wang | TYK2 | 16 | 15 | 0.921 | 0.774 |
| Merck | CDK8 | 33 | 28 | 0.721 | 0.505 |
| Merck | c-Met | 24 | 23 | 0.951 | 0.641 |
| Merck | Eg5 | 28 | 28 | 0.588 | 0.368 |
| Merck | HIF-2α | 42 | 42 | 0.530 | 0.531 |
| Merck | **PFKFB3** | 40 | **0** | 0.374 | 0.506 |
| Merck | SHP-2 | 26 | 19 | 0.814 | 0.422 |
| Merck | SYK | 44 | 42 | 0.342 | 0.166 |
| Merck | TNKS2 | 27 | 27 | 0.837 | 0.531 |

---

## 6. Interpretation

**Model A leads on the aggregate tables, but that lead depends on having seen the data.**

| | PFKFB3 (unseen) | 11 fully-seen targets | corr(overlap, ρ) |
|---|---|---|---|
| A — random / ESM2 | 0.374 | 0.747 | +0.34 |
| B — scaffold / SaProt | 0.506 | 0.553 | −0.08 |

Model A loses roughly half its correlation on the one target it has not seen. Model B is
essentially unaffected, and on that target it is the better ranker. So the aggregate
ordering (A ahead by 0.13–0.16) reflects recall of training labels at least as much as
ranking ability, and may reverse on genuinely novel chemistry.

This rests on a single unseen target and should be treated as indicative, not settled.

### Caveats

- All ρ values are **within-target**, so the protein is held constant and only the
  molecule branch is exercised. These benchmarks cannot test protein generalisation.
- Protein sequences are truncated at 1,024 residues. For c-Met, TYK2, TNKS2 and Eg5 this
  removes part of the binding region — consistent with training, but worth noting.
- Model B is an epoch-5 checkpoint from a run that stopped at epoch 40 of 100; Model A
  ran to epoch 57. Part of the gap between them is training time, not encoder choice.
- Affinity values are used as reported, including a few at or below the stated assay
  detection limits.
