# How well does the literature actually rank protein–ligand pairs?

A survey of published protein–ligand ranking work, organised by **what level of
ranking performance it reports** rather than by architecture.
Compiled 2026-11-21.

---

## 0. The headline answer

**There is no single number, and that is the finding.** Reported ranking
performance in this field spans ρ ≈ 0.2 to ρ ≈ 0.9, and the spread is driven
almost entirely by *what you rank over*, not by model quality. Four regimes,
easiest to hardest:

| Regime | What is being ranked | Typical reported performance | Why it reads high or low |
| --- | --- | --- | --- |
| **A. Cross-target pooled** | All pairs in a dataset, mixed targets | Concordance Index **0.87–0.91** (Davis/KIBA) | Mostly measures "is this a kinase inhibitor at all". Saturated |
| **B. Within-target, curated crystals** | 5 ligands per target, crystal poses | Spearman **0.39–0.73**, best ≈ 0.70–0.73 | CASF-2016 ranking power. Favourable and statistically fragile |
| **C. Congeneric series** | ~29 close analogues of one target | Spearman **0.50–0.78**; FEP+ at 0.68–0.76 | JACS / Merck FEP sets. Chemically narrow, well-measured |
| **D. Held-out targets, realistic splits** | Unseen proteins, unseen scaffolds | Spearman **0.24–0.50** | Where almost everything collapses |

**The practical reading: on realistic within-target ranking with unseen targets,
ρ ≈ 0.3–0.5 is a genuinely strong published result.** Anything near 0.7 comes
from regime B or C — five crystal ligands, or a congeneric series, or targets the
model has already seen.

This matters directly for us: our scaffold-split macro per-assay Spearman of
**0.19–0.33** sits in regime D, the hardest one, and should never be compared
against a regime B or C number without saying so.

---

## 1. Regime A — cross-target pooled ranking

The drug–target affinity (DTA) literature evaluates with **Concordance Index
(CI)**, which is a genuine ranking metric: the probability that two randomly
chosen pairs are ordered correctly. The catch is that the pairs are drawn from
the whole dataset, across targets.

| Model | Davis CI | KIBA CI | Note |
| --- | --- | --- | --- |
| DeepDTA (Öztürk 2018) | 0.897 | 0.867 | Original paper. Later re-evaluations give 0.878 / 0.863 |
| GraphDTA | 0.876 | 0.888 | As reported in later comparison tables |
| DeepDTAGen | 0.890 | 0.897 | *Nat. Commun.* 2025 |
| XAttn-DTA | 0.907 | — | |
| CM-DTA | 0.929 | — | As quoted in a survey |

**Why these numbers are misleading.** A 2026 preprint observed that the CI spread
across seven KIBA baselines is only about **0.018** — the metric no longer
discriminates between competitive models. More importantly, a CI of 0.89 pooled
across targets is compatible with near-zero within-target ordering: most of the
ranking work is done by "this compound is active against kinases generally".

**Works:** DeepDTA (*Bioinformatics* 2018), GraphDTA, DeepPurpose, MolTrans,
ELECTRA-DTA, GEFormerDTA, HGTDP-DTA, BiComp-DTA. All regression-trained with MSE;
CI is reported as a secondary metric, not optimised.

**The one that breaks the illusion:** a cold-split benchmark on Davis reports
performance falling from **Spearman 0.66 (random split) to 0.24–0.29 when both
drug and kinase are unseen**. Same data, same model family — the split does all
the work.

---

## 2. Regime B — within-target ranking on curated crystals (CASF ranking power)

**CASF-2016** (Su et al., *JCIM* 2019) is the field's long-standing within-target
ranking benchmark, and "ranking power" is precisely our metric: Spearman ρ
computed inside each of 57 target clusters and averaged. Each cluster holds
**5 ligands** with distinctly different affinities, 285 complexes in total, in
their crystal poses.

Published ranking-power values, gathered from several papers:

| Method | Ranking ρ | Scoring R | Class |
| --- | --- | --- | --- |
| **DeepRLI** (2025) | **0.730** | — | Multi-objective DL (τ = 0.660, PI = 0.757) |
| **ΔLin_F9ˣᴳᴮ** | **0.704** | — | Δ-machine-learning |
| GenScore (GatedGCN_ft_1.0) | 0.686 | 0.834 | Mixture-density + affinity loss |
| AK-score | 0.670 | 0.812 | Ensemble 3D-CNN |
| XLPFE | 0.66 | — | ML scoring function |
| GenScore (GT_ft_0.5) | 0.659 | 0.773 | |
| PIGNet2 | 0.651 | 0.747 | Physics-informed GNN |
| ΔVinaXGB | 0.647 | — | |
| AEScore | 0.64 | 0.830 | |
| RosettaLigand | 0.63 | — | |
| Δ-AEScore | 0.590 | 0.740 | |
| Lin_F9 | 0.588 | — | Best classical SF for scoring |
| AutoDock Vina | 0.528 | — | Docking baseline |
| DeepDock | 0.425 | 0.460 | Distance likelihood |
| OnionNet-SFCT (Vina) | 0.393 | 0.428 | |

*(The PIGNet2 column comes from its own CASF-2016 table, extracted from the paper
PDF; the rest come from the respective papers, so protocols — crystal vs. locally
optimised poses — are not controlled across rows.)*

**So the ceiling here is ρ ≈ 0.70–0.73, after fifteen years of effort, on five
crystal ligands per target.** Two caveats the literature itself raises:

- With only 5 ligands per cluster, a single swapped pair moves ρ a lot. An
  AGL-Score analysis argued earlier CASF versions with 3 ligands per cluster were
  not statistically robust, which is why Spearman and Kendall replaced simpler
  measures.
- Ranking power and scoring power are decoupled. OnionNet-2 reaches R = 0.864 on
  scoring while several models with far better scoring have mediocre ranking.
  **Regressing affinity well does not mean ordering ligands well** — the
  motivation for a dedicated ranking objective.

**The generalisation hole in this regime:** RTMScore's ranking falls from
**0.541 to 0.352** on targets not seen in training. The benchmark number is a
seen-target number.

---

## 3. Regime C — congeneric series (the FEP benchmarks)

JACS (8 congeneric series) and Merck FEP (8 targets), roughly 29 ligands each,
all close analogues of one chemotype. This is where "ML is approaching FEP" is
claimed.

| Method | JACS Pearson r | JACS Spearman ρ | Merck r | Merck ρ |
| --- | --- | --- | --- | --- |
| **FEP+ (OPLS4)** — physics gold standard | 0.781 | 0.760 | 0.696 | 0.680 |
| HypSeek (ensemble) | 0.774 | **0.782** | 0.612 | 0.545 |
| HypSeek (mean) | 0.719 | 0.724 | 0.561 | 0.503 |
| LigUnity (ensemble) | 0.645 | 0.646 | 0.600 | 0.555 |
| LigUnity (mean) | 0.571 | 0.577 | 0.532 | 0.499 |
| EHIGN | 0.579 | 0.581 | 0.425 | 0.383 |
| BindNet | 0.548 | 0.537 | 0.404 | 0.348 |
| Boltz-2 | 0.523 | 0.529 | 0.430 | 0.401 |
| GET | 0.403 | 0.375 | 0.420 | 0.421 |
| PBCNet | 0.394 | 0.380 | 0.406 | 0.408 |
| MM-GB/SA | 0.149 | 0.201 | 0.130 | 0.130 |

*(From HypSeek's comparison table. Only the LigUnity → HypSeek JACS headline
0.5774 → 0.7239 was read verbatim; re-check the rest against the PDF.)*

**Reading:** on JACS, the best ML has drawn level with FEP+ (0.78 vs 0.76
Spearman). On Merck — more diverse scaffolds — FEP+ still leads clearly
(0.68 vs 0.55). MM-GB/SA, the cheap physics method, is barely better than noise
at ρ ≈ 0.13–0.20.

Boltz-2's own claim is **Pearson 0.62 on the FEP+ (OpenFE) benchmark** with
held-out targets, at >1000× lower cost than FEP, plus best submitted method on
the CASP16 affinity challenge (140 complexes). An independent UCL evaluation
(arXiv 2603.05532) on ~16,780 compounds against 3CLPro and ~21,702 against TNKS2
found it serviceable as a binary binder/non-binder classifier but with **limited
precision for quantitative ranking**.

**Other work in this regime:**

- **PBCNet** (*Nat. Comput. Sci.* 2023) — Siamese network with physics-informed
  graph attention over *pairs* of complexes, predicting ΔΔG. Retrospective lead
  optimisation: reached the highest-affinity compound sooner than the original
  experimental order in **6 of 9 datasets**; for BCL6, sEH and AAK1 it found the
  top compound in the first iteration with no fine-tuning. **PBCNet 2.0**
  (*Nat. Chem. Biol.* 2026) trains on 8.6 M complex pairs and reports a 7.18×
  gain in optimisation efficiency.
- **AlphaRank** (Hong et al., ICML 2025) — RankNet pairwise head on Protenix
  (AlphaFold3-like) features, trained on ~8,000 quality-filtered ChEMBL35 and
  BindingDB assays. Evaluated **per target** on pairwise accuracy: JACS goes from
  0.5679 (Protenix's own ipTM confidence) to 0.7048 zero-shot to **0.7533**
  fine-tuned (AUC 0.7855). Merck: 0.6471. The clean demonstration that a ranking
  head beats a large model's internal confidence score.
- **Beyond Lipschitz** (Wu et al., bioRxiv 2026, Tsinghua AIR — confusingly also
  named "AlphaRank") — hyperbolic embedding with a geodesic ranking loss, trained
  on ChEMBL35 ordered triplets plus a decoy. Numbers are in image tables and
  could not be verified.

---

## 4. Regime D — held-out targets and realistic splits

This is where the field is honest, and the numbers drop by half or more.

### Virtual screening enrichment (ranking actives above inactives)

| Method | DUD-E AUROC | EF1 % | LIT-PCBA AUROC | LIT-PCBA EF1 % |
| --- | --- | --- | --- | --- |
| Glide-SP (docking) | 0.767 | 16.18 | 0.532 | 3.41 |
| Gnina | 0.782 | 17.73 | 0.609 | 4.63 |
| RTMScore | 0.753 | 27.10 | 0.525 | 2.94 |
| DrugCLIP | 0.809 | 31.89 | 0.572 | 5.51 |
| GenScore | 0.816 | 28.53 | 0.596 | 5.14 |
| DrugHash | 0.837 | 37.18 | 0.546 | 6.14 |
| LigUnity (pocket) | 0.892 | 42.63 | 0.599 | 6.47 |
| **HypSeek** | **0.944** | **51.44** | **0.621** | **6.81** |

**Note the LIT-PCBA column.** DUD-E EF1 % spans 16 → 51, a 3× range that looks
like real progress. On LIT-PCBA — the benchmark built to be realistic, with 7,844
confirmed actives against 407,381 **experimentally confirmed inactives**, property
matched and AVE-debiased — the same methods span only 2.9 → 6.8, and AUROC barely
moves from 0.53 to 0.62. **The gap between those two columns is the gap between
benchmark performance and real screening performance.**

And even LIT-PCBA is contested: a 2025 audit (Huang, Knight & Naprienko,
arXiv 2507.21404) reports data-integrity failures that distort EF1 % and AUROC,
concluding that SOTA claims on it "must be treated with substantial skepticism".

### Held-out protein families

**CORDIAL** (Brown, *PNAS* 2025;122(42):e2508998122) is the cleanest recent
experiment on this. It holds out entire **CATH homologous superfamilies** — the
ten largest, each in turn, with all their complexes and augmented variants
removed from training. Results on that out-of-distribution split:

- A GATv2 baseline that reaches ROC AUC ≈ 0.95–1.0 in-distribution sees its
  **median ROC AUC collapse by more than 0.3** at most affinity thresholds.
- Quadratic weighted kappa for GAT and a 3D-CNN both **drop to the 0.2–0.3 range**.
- CORDIAL, which deliberately encodes *only* distance-binned interface
  interaction features and nothing about chemical substructure, keeps a median
  QWK of ≈ **0.65** and takes "only a minor drop" in ROC AUC.
- Vina's score is flat across both splits — the physics baseline does not
  degrade because it never memorised anything.

The design argument matters for us: CORDIAL's representation "intentionally
prevents the model from directly learning parameters tied to specific chemical
substructures", on the hypothesis that structure-centric models learn spurious
motif correlations that crowd out transferable interaction principles.

### Massively multitask QSAR on real pharma data

**pQSAR / All-Assay-Max2** (Martin et al., Novartis) is the largest honest
per-assay evaluation available: 11,805 Novartis assays / 1.8 M compounds /
18.3 M pIC50s, plus 4,276 ChEMBL assays / 0.5 M compounds / 1.4 M pIC50s.
**Median external R² on ChEMBL = 0.43, with 63 % of assays meeting the success
criterion.** Phenotypic Novartis assays did better, at median R²ₑₓₜ = 0.60 / 76 %
success. That is with per-assay models, industrial data density and a two-stage
multitask stack — and it is the realistic ceiling for per-assay prediction.

### The assay-grouped ranking models

- **LigUnity** (Feng et al., Cell *Patterns* 2025) — the closest published system
  to ours. Two Uni-Mol encoders, cosine score, trained with exactly two losses:
  an in-batch bidirectional contrastive loss and a **listwise Plackett–Luce
  ranking loss with lists built within each ChEMBL assay**. PocketAffDB:
  26,748 assays / 428,767 ligands / 2,196 proteins / ~0.8 M affinity points.
  Its *split-by-time* test (train pre-March-2019, test on 161 later assays with
  **unseen proteins**) is the single most comparable evaluation to ours in the
  literature; it beats ActFound there by 8.5 % average r² across 4–16 shots.
  On Merck FEP in the hardest setting (no similar ligands *and* no similar
  proteins) it reaches r² = 0.501 against FEP+'s 0.528.
  **Its ablation: removing the listwise ranking loss costs more than 50 % of
  zero-shot and few-shot FEP performance.**
- **HypSeek** (AAAI 2026) — same dataset and same listwise loss, moved to
  hyperbolic Lorentz space to handle activity cliffs. The numbers above.
- **MBP / ChEMBL-Dock** (*Brief. Bioinform.* 2024) — the first paper to argue that
  ChEMBL labels are not cross-assay comparable, so one should train on **pairwise
  rankings within a bioassay**. Reports explicitly that plain regression
  pre-training on ChEMBL-Dock *hurts* generalisation and the ranking objective is
  what rescues it.
- **ActFound** (*Nat. Mach. Intell.* 2024) — MAML meta-learning on **pairwise
  bioactivity differences inside one assay**, 1.6 M bioactivities over 35,644
  ChEMBL assays, ligand-only. Beats nine competing methods at 16–128 shots. An
  independent Reusability Report (*Nat. Mach. Intell.* 2026) found the
  meta-learning variant did *not* beat three simpler models when 20 % of assays
  were used for fine-tuning.
- **MetaBind** (Chan, Verdonk & Poelking, arXiv 2308.09086) — neural processes
  modelling correlations *between* assays. ChEMBL 30: 6,968 assays / 150,159
  affinities / 830 targets, with a **paired-assay split of 100 assay pairs**
  sharing a target and ligand series.

### Blind prospective challenge

The **ASAP Discovery / Polaris / OpenADMET Antiviral Challenge 2025** is the best
available prospective data point: 65+ teams, in-vitro IC50s from a single
Weizmann assay, **time-split with leakage minimised**. Top potency entries reached
Spearman **0.823 / 0.816 / 0.792**. Two things to note: this is one target with
dense congeneric data, and the organisers' own analysis concluded that
**classical methods remained highly competitive with deep learning** for potency.

---

## 5. Why the numbers collapse — the critique literature

Four papers you should cite when explaining why regime-D numbers are so much
lower than regime-A/B numbers.

- **Volkov et al.**, "On the Frustration to Predict Binding Affinities from
  Protein–Ligand Structures with Deep Neural Networks", *J. Med. Chem.*
  65(11):7946–7958, 2022. The central result: **ligand-only and protein-only
  models are about as predictive as full protein–ligand models**, and simple
  nearest-neighbour baselines over the training set already perform well.
  Their conclusion is that "memorization largely dominates true learning".
- **Graber et al.**, "Resolving data bias improves generalization in binding
  affinity prediction", *Nat. Mach. Intell.* 7:1713–1725, 2025. Builds a
  leakage-filtered split (removing training complexes with similar affinity and
  Tanimoto > 0.9 ligands, then protein-similarity and conformation filters) and
  shows existing deep scoring functions "generalize much worse than previously
  assumed".
- **van Tilborg, Alenicheva & Grisoni** (MoleculeACE, *JCIM* 2022) — across 30
  targets, **descriptor-based classical ML beat deep learning on activity
  cliffs**, and high overall predictivity hid large per-molecule errors. This is
  the published counterpart of our own finding that molecular weight alone scores
  ρ = 0.115–0.127 on our scaffold test groups.
- **Huang, Knight & Naprienko** (arXiv 2507.21404, 2025) — data leakage and
  redundancy in LIT-PCBA itself.

Related: Sieg et al. 2019 ("in need of bias control"), Chen et al. on hidden bias
in DUD-E, Wallach & Heifets on AVE bias, and Chatterjee et al. (AI-Bind).

---

## 6. What all of this means for us

**Our number is in the hardest regime.** Macro per-assay Spearman on a
Bemis–Murcko-disjoint ChEMBL 37 split is regime D. The honest comparison set is:

| Reference point | Value | Regime |
| --- | --- | --- |
| Davis cold-split, unseen drug + kinase | ρ 0.24–0.29 | D |
| RTMScore CASF ranking, unseen targets | ρ 0.352 | D |
| pQSAR median external R² on ChEMBL | 0.43 | D |
| **Our scaffold-split macro Spearman** | **0.19–0.33** | **D** |
| Our measured noise ceiling on this data | ρ ≈ 0.89 | — |
| Our MW-only baseline | ρ 0.115–0.127 | — |
| CASF ranking power, best published | ρ 0.70–0.73 | B |
| FEP+ on congeneric series | ρ 0.68–0.76 | C |

So we are inside the published band for this regime, at its lower end, against a
measured ceiling of 0.89. The field has no result that says ρ ≈ 0.7 is reachable
on held-out ChEMBL assays with unseen scaffolds — nobody reports that number at
all, which is both the gap we can claim and the reason to be careful about what
we promise.

**Three things the literature tells us to do:**

1. **Always quote the trivial baselines.** MoleculeACE and Volkov both show that
   headline numbers hide the fact that ligand-only or descriptor-only models get
   most of the way. Our MW baseline at ρ = 0.115–0.127 and 3-NN Tanimoto at 0.087
   should be in every table we publish.
2. **Report the seen/unseen-target breakdown.** RTMScore's 0.541 → 0.352 and
   CORDIAL's CATH-LSO collapse are now the expected disclosure. Our scaffold split
   has 100 % of test targets seen in training, which we should state plainly.
3. **A ranking objective is justified independently of architecture.** The
   decoupling of scoring power and ranking power on CASF, MBP's finding that
   regression pre-training hurts, and LigUnity's >50 % ablation all point the same
   way. That argument does not depend on our fusion block at all.

---

## 7. Sources

**Assay-grouped ranking:** LigUnity [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.02.17.638554v2.full) · [Patterns](https://www.cell.com/patterns/fulltext/S2666-3899(25)00219-3) · [code](https://github.com/IDEA-XL/LigUnity) — HypSeek [arXiv 2508.15480](https://arxiv.org/html/2508.15480v2) · [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/37086) — AlphaRank [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.05.27.656341v1.full) — Beyond Lipschitz [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.02.01.703164v1.full) — MBP [Brief. Bioinform.](https://academic.oup.com/bib/article/25/1/bbad451/7469349) · [arXiv](https://arxiv.org/pdf/2306.04886) — ActFound [Nat. Mach. Intell.](https://www.nature.com/articles/s42256-024-00876-w) · [reusability report](https://www.nature.com/articles/s42256-026-01187-y) — MetaBind [arXiv 2308.09086](https://arxiv.org/pdf/2308.09086)

**Scoring functions / CASF:** PIGNet2 [arXiv 2307.01066](https://arxiv.org/pdf/2307.01066) — DeepRLI [Digital Discovery](https://pubs.rsc.org/en/content/articlehtml/2025/dd/d4dd00403e) · [arXiv](https://arxiv.org/pdf/2401.10806) — GenScore [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10395315/) — EquiScore [bioRxiv](https://www.biorxiv.org/content/10.1101/2023.06.18.545464v2.full) — Lin_F9 [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8478859/) — ΔLin_F9ˣᴳᴮ [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9197983/) — XLPFE [ACS Omega](https://pubs.acs.org/doi/10.1021/acsomega.2c01723) — BioScore [arXiv 2507.10877](https://arxiv.org/pdf/2507.10877)

**Generalization and critique:** Volkov et al. [PubMed](https://pubmed.ncbi.nlm.nih.gov/35608179/) — Graber et al. [Nat. Mach. Intell.](https://www.nature.com/articles/s42256-025-01124-5) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12552120/) — CORDIAL [PNAS](https://www.pnas.org/doi/10.1073/pnas.2508998122) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12557521/) — MoleculeACE [JCIM](https://pmc.ncbi.nlm.nih.gov/articles/PMC9749029) · [code](https://github.com/molML/MoleculeACE) — LIT-PCBA leakage audit [arXiv 2507.21404](https://arxiv.org/html/2507.21404v2) — Davis cold-split benchmark [repo](https://github.com/tehreemraouf-06/dta-coldsplit-benchmark)

**Retrieval / two-tower:** DrugCLIP [NeurIPS](https://papers.neurips.cc/paper_files/paper/2023/hash/8bd31288ad8e9a31d519fdeede7ee47d-Abstract-Conference.html) — ConPLex [PNAS](https://pubmed.ncbi.nlm.nih.gov/37289807/) — SPRINT [arXiv 2411.15418](https://arxiv.org/pdf/2411.15418) — BALM [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.01.621495.full.pdf) — PSICHIC [bioRxiv](https://www.biorxiv.org/content/10.1101/2023.09.17.558145.full.pdf) — FusionDTI [arXiv 2406.01651](https://arxiv.org/html/2406.01651v3)

**Pairwise / FEP:** PBCNet [Nat. Comput. Sci.](https://www.nature.com/articles/s43588-023-00529-9) — PBCNet 2.0 [Nat. Chem. Biol.](https://www.nature.com/articles/s41589-026-02241-x) — Boltz-2 [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12262699/) · [independent eval](https://arxiv.org/pdf/2603.05532.pdf)

**Benchmarks / QSAR:** LIT-PCBA [JCIM](https://www.pubmed.gov/32282202/) — pQSAR All-Assay-Max2 [bioRxiv](https://www.biorxiv.org/content/10.1101/620864v2.full) · [code](https://github.com/Novartis/pQSAR) — FS-Mol [NeurIPS D&B](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/8d3bba7425e7c98c50f52ca1b52d3735-Paper-round2.pdf) — Polaris ASAP challenge [leaderboard](https://polarishub.io/competitions/asap-discovery/antiviral-drug-discovery-2025) — DeepDTA [Bioinformatics](https://academic.oup.com/bioinformatics/article/34/17/i821/5093245)

**Classical LTR:** Agarwal et al. *JCIM* 50(5):716–731 (2010) — StructRank [JCIM 2011](https://hci.iwr.uni-heidelberg.de/sites/default/files/profiles/frathke/files/structrank.pdf) — Zhang et al. [J. Cheminform. 2015](https://link.springer.com/article/10.1186/s13321-015-0052-z) — LTR-GBDT [arXiv 2205.02169](https://arxiv.org/pdf/2205.02169)

### Verification status

- The CASF-2016 ranking-power column for DeepDock, GenScore, OnionNet-SFCT,
  Δ-AEScore, AEScore, AK-score, Sfcnn and PIGNet2 was extracted directly from the
  PIGNet2 PDF and is reliable. DeepRLI 0.730, ΔLin_F9ˣᴳᴮ 0.704, XLPFE 0.66,
  Lin_F9 0.588, Vina 0.528 and RosettaLigand 0.63 come from their own papers via
  search snippets — confirm before citing.
- The JACS/Merck table beyond the LigUnity → HypSeek headline (0.5774 → 0.7239)
  came from a page summary, not verbatim text.
- CORDIAL's exact in-distribution vs. OOD deltas live in figures; only the
  medians quoted above appear in its text.
- ActFound's dataset size differs between the preprint (2.3 M / 50,869 assays)
  and the *Nature Machine Intelligence* version (1.6 M / 35,644 assays).
