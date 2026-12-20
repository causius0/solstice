# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **Known issues (0.7.2):** **Pass raw integer counts in `adata.X` (normalized/binary inputs are not depth-corrected):** SOLSTICE corrects for sequencing depth only when given raw integer-valued counts (stored as integer or float32). Given normalized values (e.g., CP10k + log1p, as Scanpy leaves `adata.X`), depth differences alone are called as spatial structure: on real DLPFC 151508 with half the tissue thinned to 20% depth, 500 of 500 genes are called spatially variable at q < 0.05 and K = 2 domains are found (should be 1); on a depth-preserving Poisson redraw of the same slide, 493 of 500 genes and K = 3 domains. Counts clipped to 0/1 behave similarly (498 of 500, K = 2; 491 of 500, K = 3). With raw integer counts the same two inputs give 0 of 500 genes and K = 1 domain (note: the 30%-expressed minority-gene block null below still triggers 200 of 200 on raw counts in 0.7.2). A fix that detects or recovers raw counts is in the next patch. Results depend on gene order (shuffling gene order changes SVG p-values by up to 0.79, flips 10 to 25 of 500 calls at q < 0.05, and shifts domains; independent check on DLPFC 151508: up to 0.8001, 25 of 500 flips, domain ARI 0.8084, plus 20 to 27 of 500 flips across 5 seeds). Minority-expressed genes are falsely called where depth varies (148 to 200 of 200 on a 30%-expressed null under a 5x block or 10x gradient; 0 to 3 in 0.7.1; independent 10%, 30%, and 60%-on grid: 160 to 200 of 200 vs. 0 to 1 in 0.7.1). Pure-noise tissue beside structured tissue splits into several domains (depth-balanced S4: K = 8, dominant cluster 18.9% vs. K = 3, 95.1% kept in one cluster in 0.7.1; 0 of 180 null SVGs; pure noise alone returns K = 1, including at 55k cells). Cell-cell communication recovers 0 of 34 canonical ligand-receptor pairs at q < 0.05 on 3 in-tissue Kuppe heart-infarct slides (AUROC 0.449 to 0.653 vs. LIANA+ 0.760 to 0.873 and COMMOT 0.636 to 0.741; same 0 of 34 in 0.7.1). Fix in progress for 0.7.3.

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.7.2) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific tuning or statistical regime switches). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale spatial domains:** Column-chunked Empirical-Bayes gene weighting, 2D Delaunay up to 2M cells, serial-section 3D prism DEC, self-stopping spatial CV, AMG-PCG smoothing, Ambrosio–Tortorelli partitioning, full-cell tied GMM EM (auto-K up to 48), and zero-drift `transform()`.
- **Calibrated spatially variable genes (SVGs):** Kurtosis-exact Satterthwaite tests, split-probe focal excursion scoring (rank-inverse-normal residuals plus an outlier-resistant leave-self-out binary-indicator Bennett score on the pole-free resolvent), and streaming all-tile Welch Whittle periodograms.
- **Multi-sample & wide-FOV fidelity:** Per-sample SVG standardization, rank-transformation, trace-weighting, and absent-donor Whittle skipping (#8) plus full-tile two-pass Welch counting across all four overlapping quadrants (#9), contributed by [@birnayt](https://github.com/birnayt).
- **Causal cell–cell communication (CCC):** Full-nuisance Harville REML on unprojected targets, FWL orthogonalization on instruments, 95% profile-REML CI variance maximization, Nyquist-hybrid SPDE–DEC / 2× FFT quadrature, and a matrix-free all-gene ACAT score test (19.91 GB peak RSS at 1M × 5k, down from 58.18 GB).
- **Count model (Poisson/NB depth nulls) & row-order invariance (v0.7.2):** Raw integer counts use exact Poisson–Gamma Empirical-Bayes library sizes with matrix-free depth-scaled Poisson scores for domains and negative-binomial/Poisson Dunn–Smyth quantile residuals plus Newton-matched depth-conditioned LSO-Bennett for SVGs; canonical coordinate ordering, canonical Delaunay triangulation, and gene-indexed SVD sign canonicalization give row-order-invariant SVG and domain results across jittered, regular-grid, and distinct-cell inputs (reported by [@birnayt](https://github.com/birnayt)).

---

## Visual Overview

*(Comparison plates below show v0.5.1 reference renders; verified v0.7.0 numbers are reported in the tables below.)*

### 1. Multi-Scale Spatial Domains, Non-Convex 2D/3D Geometry & 167,780-Cell Single-Cell Cancer TME
![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs
![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling & Generalization Across All 7 Real Tissues
![SOLSTICE Multi-Million-Cell Scaling and Generalization](figures/fig3_scaling_and_invariance.png)

---

## Quickstart (`AnnData` & NumPy)

```bash
pip install solstice-spatial                     # pure CPU (no PyTorch required)
pip install "solstice-spatial[anndata,cuda]"     # with AnnData/Scanpy + CUDA GPU acceleration
```

```python
import scanpy as sc
from solstice import SOLSTICE

model = SOLSTICE(device="auto")      # auto-selects CUDA GPU or pure CPU; 2D, 3D, or multi-sample
model.fit_anndata(
    adata,
    sample_key="donor_id",           # optional: block-diagonal multi-sample complex + donor centering
    n_domains=None,                  # self-extending auto-K up to 48 (returns K=1 on spatial shuffles)
    run_svgs=True,                   # broad + focal (RIN + LSO-Bennett) + streaming Welch Whittle SVGs
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # matrix-free all-gene score test (ACAT) on up to 1,500 genes
)

# Zero-retrain, zero-drift projection onto an unseen slide (supports N_new >= 1)
model.transform_anndata(adata_new_slide, sample_key="donor_id")
```

Outputs written into `adata`:

- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains.
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score.
- `adata.obsm["X_solstice"]` and `adata.obsm["X_solstice_h1"]` — sharp BV and continuous H¹ embeddings.
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`).
- `adata.uns["solstice_ccc"]` — causal signaling table (`length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, separate `coloc_p_val` / `coloc_q_val`, and optional Born shadowing diagnostics).

---

## Benchmarks (v0.7.2)

Scanpy (normalize_total 10,000 → log1p → HVG 2,000 → PCA 50 → Leiden, unscaled and scaled), Squidpy Moran's I, and LIANA CellPhoneDB run from installed libraries. Banksy-style, SPARK-X-style, CellChat-style, and COMMOT-style baselines are in-house implementations of their published formulations. Single-run scores use `seed=0`.

### A. Multi-Physics Synthetic Ground-Truth Suite (T1–T9, including Native 3D)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE v0.7.2 |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (0.5 / 0.8): ARI 0.143 / 0.136 | **ARI 0.9515**, **Border ARI 0.8159** (1.82 s) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density | CellChat-style 18/24 (75%) · COMMOT-style OT 24/24 (100%) | **0/24 (0.0%)** at p < 0.05 · **0/24 (0.0%)** at FDR q < 0.05 |
| **T3: Curved Tumor–Stroma PDE** | Contact/short/long paracrine, variable & constitutive R, hypoxia null | Cluster methods fail hypoxia & range recovery | **Recall 6/6 (100%)**, **Hypoxia FPR 0/6**, **mean error 1.35-fold** (log2 err 0.431), Prior-Free AUROC 0.9767 |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across 2.6 h₀ empty lumen void | Straight-line kernel: 23.6% cross-lumen spillover | **0.017% spillover**, Geodesic r = 0.9968, True p = 4.59×10⁻¹³, Decoy p = 0.5174 |
| **T5: Zonation + Capillary + Junction** | Continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI 0.9993**, **Zonation R² 0.9917**, **Capillary AUROC 1.000** |
| **T6a: 0.1% Focal TLS** (50,000 cells) | 50-cell hotspot in 50,000 non-uniform cells (6 true, 54 null) | SPARK-X-style 0/6 · Squidpy Moran's I 6/6 | **6/6 (100%) recall**, **0/54 false calls** (p & q, 18.33 s) |
| **T6b: Nonlinear Hill (n=4) & Bistable** | Saturating Hill switch & symmetric bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill p = 2.31×10⁻¹⁵**, **Bistable p = 1.50×10⁻¹⁸**, **Null FPR 0/6** (p & q) |
| **T7: Invariance & `transform()`** | 1000× rescaling + 37° rotation + unseen 3×-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI 0.9995** (GT 0.9606), **Unseen 3×-density ARI 0.9271** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style 0/6 · Squidpy Moran's I 4/6 | **6/6 (100%) recall**, **0/54** at q < 0.05 (1/54 at p < 0.05) |
| **T9: Native 3D Hollow-Cleft Organoid** (4,968 cells) | 3D tetrahedral DEC, cavity no-flux, z-layers, 3D focal SVGs | 2D tools cannot separate z-layers or block cavities | **3D z-Layer ARI 1.000**, **Spillover 0.004%**, **Focal 3/3**, **Sparse Null 0/30** (1.09 s) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

All external held-out datasets were evaluated with the frozen zero-tuning default. SOLSTICE v0.7.2 leads the tested comparators on **all 7 of 7** annotated real-tissue datasets in the table below (mean DLPFC ARI rises from 0.4783 to 0.5177; SeqFISH Embryo 0.4216 vs. Scanpy 0.399 and Banksy 0.339). For the broader independent 15-dataset comparison (where it leads overall and on imaging platforms, and trails STAGATE_pyG on unseen DLPFC sections), see Section B2 below.

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE v0.7.2 | Runtime (GPU) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Human DLPFC 151673 (Dev, K=7) | 3,611 | 0.220 / 0.229 | 0.304 | **ARI 0.5383** (v0.7.1: 0.5039) | 8.65 s |
| Human DLPFC 151674 (Dev, K=7) | 3,635 | 0.245 / 0.205 | 0.282 | **ARI 0.5296** (v0.7.1: 0.5090) | 7.99 s |
| Human DLPFC 151675 (Dev, K=7) | 3,566 | 0.205 / 0.215 | 0.332 | **ARI 0.6267** (v0.7.1: 0.5113) | 6.48 s |
| DLPFC Cross-Slide `transform()` (151673 → 74 / 75) | 3,635 / 3,566 | — | — | **ARI 0.5767 / 0.5972** (v0.7.1: 0.6067 / 0.5322) | 0.52 / 0.40 s |
| MERFISH Hypothalamus (Dev, 12 serial slices) | 73,655 | — | — | `serial_section_dec_3d`; slice 5→6 **ARI 0.6908 / NMI 0.7643** | 6.97 s |
| Slide-seqV2 Hippocampus (Dev, anatomical ribbons) | 41,786 | 0.197 | 0.213 (λ=0.5) | **ARI 0.2278 / NMI 0.3281** | 13.04 s |
| Visium Mouse Brain (Dev, 32,285 genes; 1,500 HVGs) | 2,695 | — | — | **Decoys 0/20 targ, 0/20 PF (p & q)**; canonical 0/8 (Cxcl12→Cxcr4 p = 0.83) | 4.93 s |
| **Held-Out 1:** Human DLPFC 151507 (Donor 1, K=7) | 4,221 | 0.176 / 0.204 | 0.337 | **ARI 0.5750** (v0.7.1: 0.5503) | 7.73 s |
| **Held-Out 2:** Human DLPFC 151669 (Donor 2, K=5) | 3,636 | 0.204 / 0.205 | 0.281 | **ARI 0.3190** (v0.7.1: 0.3169) | 6.38 s |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, K=15) | 19,416 | 0.399 | 0.339 (λ=0.5) | **ARI 0.4216** (v0.7.1: 0.4336; 351/351 SVGs) | 3.47 s |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes) | 4,035 | — | — | **Decoys 0/20 targ, 0/20 PF (p & q)**; canonical 0/7 (CCL21→CCR7 p = 0.099, q = 0.70) | 10.50 s |
| **Held-Out 5:** 10x Xenium Breast Cancer Rep1 (313 genes, K=10) | 167,780 | — | — | Fit + SVGs 90.1 s GPU; **312/313 real SVGs** (123 tiles) vs 11/313 p / 3/313 q coordinate-shuffled; **0/20 shuffled CCC decoys** (med p = 0.765); 4/20 real decoys; canonical 0/3 at FDR 5% (CXCL12→CXCR4 p = 0.032, q = 0.097, 14.1 μm) | 90.1 s / 110.91 s |


### B2. Independent 15-Dataset Open Benchmark (v0.7.2 vs. v0.7.1 and Incumbents, Audited)

On 15 annotated unseen open datasets (7 unseen `spatialLIBD` DLPFC Visium slides + 8 unseen SDMBench imaging-platform datasets; tie tolerance 0.015), SOLSTICE 0.7.2 leads overall on median ARI (0.5413 fixed-K, 0.5450 auto-K) and on the 8 imaging platforms, while trailing STAGATE_pyG on the 7 unseen DLPFC sections (fixed-K: 1 win, 3 ties, 3 losses):

| Method | All-15 Median ARI (Mean) | Unseen DLPFC-7 Median ARI | SDMBench-8 Median ARI |
| :--- | ---: | ---: | ---: |
| SOLSTICE 0.7.2 (fixed-K) | 0.5413 (0.5744) | 0.4970 | 0.6480 |
| SOLSTICE 0.7.2 (auto-K) | 0.5450 (0.5644) | 0.5372 | 0.6421 |
| SOLSTICE 0.7.1 (fixed-K) | 0.5818 (0.5564) | 0.4893 | 0.6498 |
| STAGATE_pyG (1000 ep) | 0.4882 (0.4837) | 0.5170 | 0.3976 |
| Banksy_py 0.0.7 | 0.4774 (0.4680) | 0.4128 | 0.5816 |
| GraphST 1.1.1 | 0.4390 (0.4326) | 0.4675 | 0.3849 |
| BayesSpace 1.20.2 (Visium) | 0.4031 (0.4264) | 0.4031 | — |
| SpaGCN 1.2.7 (14/15) | 0.2684 (0.2424) | 0.2852 | 0.2516 |
| Scanpy + Leiden (unscaled) | 0.1767 (0.1728) | 0.1805 | 0.1707 |
| Scanpy + Leiden (scaled) | 0.1374 (0.1284) | 0.1221 | 0.1454 |

- **Wins:** Leads overall median ARI (0.5413 fixed-K) and SDMBench-8 (0.6480 vs. Banksy_py 0.5816 [6W/0T/2L] and STAGATE_pyG 0.3976 [7W/1T/0L]). Fixes 0.7.1 library-size confounding on Poisson compositional (993/1,000 to 0/1,000), 18 real-cell thinning regimes (64–1,000/1,000 to 0–2/1,000, K = 1), and Gamma-Poisson(0.3) (189–200/200 to 0–1/200, K = 1).
- **Losses:** Trails STAGATE_pyG on the 7 unseen DLPFC slides (fixed-K 0.4970 vs. 0.5170, 1W/3T/3L; drops sharply on 151672, 0.5379 vs. >0.73), splits with GraphST (0.4675, 3W/2T/2L), and trails Banksy_py on `osmFISH` (0.6211 vs. 0.6807) and `STARmap BZ9` (0.5043 vs. 0.5350). Note also that fixed-K all-15 median ARI is lower than 0.7.1 (0.5413 vs. 0.5818), while mean ARI is higher (0.5744 vs. 0.5564).
- **Cell-cell communication (3 Kuppe MI heart-infarct slides, in-tissue spots):** 0 of 34 canonical LR pairs called at q < 0.05 in both 0.7.1 and 0.7.2 (AUROC 0.449–0.653 vs. LIANA+ 0.760–0.873 and COMMOT 0.636–0.741; role-swap null symmetric at 0–1/20).

### C. Smooth-GRF CCC Null Calibration (v0.7.0)

Evaluated on Matérn-3/2 smooth Gaussian random fields (noise ε = 0.3, 20 pairs per replicate). On the 1,600–2,500-cell grids (740 pairs total), false-positive rates are **11/740 (1.5%)** at p < 0.05 and **2/740 (0.3%)** at q < 0.05 with discovery on, and **16/740 (2.2%)** / **2/740 (0.3%)** with discovery off (down from 12–50% p < 0.05 and 0–28% q < 0.05 in v0.6.0).

At larger scale (16,129 cells, 127×127, ℓ = 60, 5 replicates, 100 pairs), nominal p < 0.05 rises to **11/100** (med p = 0.543) on and **10/100** (med p = 0.565) off, with **2/100** (on) and **3/100** (off) pairs below q < 0.05 in **2/5** and **3/5** replicates (FDR is not controlled at 5% at this size).

| Null Regime | `discover_downstream_program=True` | `discover_downstream_program=False` |
| :--- | :---: | :---: |
| Matérn-3/2 GRF (ℓ = 30, 40×40, G=50, auto-K, 100 pairs) | **0/100 p · 0/100 q** (0/5 any q) | **2/100 p · 0/100 q** (0/5 any q) |
| Matérn-3/2 GRF (ℓ = 60, 40×40, G=50, auto-K, 100 pairs) | **0/100 p · 0/100 q** (0/5 any q) | **2/100 p · 0/100 q** (0/5 any q) |
| Matérn-3/2 GRF (ℓ = 120, 40×40, G=50, auto-K, 100 pairs) | **1/100 p · 0/100 q** (0/5 any q) | **2/100 p · 0/100 q** (0/5 any q) |
| Matérn-3/2 GRF (ℓ = 40, 50×50, G=120, auto-K, 100 pairs) | **6/100 p · 1/100 q** (1/5 any q) | **4/100 p · 1/100 q** (1/5 any q) |
| Matérn-3/2 GRF (ℓ = 100, 50×50, G=120, auto-K, 100 pairs) | **1/100 p · 0/100 q** (0/5 any q) | **3/100 p · 0/100 q** (0/5 any q) |
| Matérn-3/2 GRF (ℓ = 60, 40×40, G=50, K=2 / K=7, 60 pairs each) | **1/60 / 0/60 p · 0/60 q** | **1/60 / 0/60 p · 0/60 q** |
| Matérn-3/2 GRF (ℓ = 100, 50×50, G=120, K=2 / K=7, 60 pairs each) | **1/60 / 1/60 p · 1/60 / 0/60 q** | **1/60 / 1/60 p · 1/60 / 0/60 q** |
| Matérn-3/2 GRF (ℓ = 60, 127×127, G=50, auto-K, 100 pairs) | **11/100 p · 2/100 q** (2/5 any q, med 0.543) | **10/100 p · 3/100 q** (3/5 any q, med 0.565) |

### D. Scaling, Memory & Sparse SVG Verification (v0.7.2)

| Benchmark | SOLSTICE v0.7.2 |
| :--- | :--- |
| **1,000,000 × 5,000 sparse** (103.2M nnz) `fit()` + 5-pair prior-free CCC | `fit()`: 13.34 GB peak RSS, 350.1 s (ARI 0.9987, `delaunay_dec_2d`); CCC (`OOF=False`): 19.28 GB (1,078.6 s); **CCC (default `OOF=True`): 19.91 GB** (1,911.4 s; down from 58.18 GB in v0.6.0) |
| **CPU CCC speed** (60,025 × 300, K=8, 2 vs 6 pairs) | 133.4 s (2 pairs, 5.55 GB) · 375.2 s (6 pairs, 5.65 GB) · 60.5 s marginal/pair |
| **Sparse focal SVG (100×100, 266-cell 1% → 5% disc, 50 genes)** | Continuous / pre-normalized: **19/50** fused p < 0.05 (**11/50** q < 0.05), **12/50** with outlier=20; raw-count NB Dunn–Smyth + depth-LSO (v0.7.2): **20/50** focal p < 0.05, **7–10/50** fused p < 0.05, **0/150** nulls |
| **Constant-depth Sparse & Gaussian SVG nulls (100×100, 200 genes each)** | Raw Poisson(0.003 / 0.01 / 0.05) under v0.7.2 count model: **11–14/200 (5.5–7%)** p < 0.05, **0 / 0 / 0** q < 0.05; Gaussian: **9/200 (4.5%)** p < 0.05, **0/200** q < 0.05 (med p = 0.790) |
| **Poisson/NB depth-varying nulls & row-order invariance (v0.7.2)** | DLPFC 151673 depth-preserving null: **1/4,000** (0.025%) top-4k & **4/21,842** (0.018%) full transcriptome at q < 0.05, **K = 1** (v0.7.1: 3,988/4,000, K = 4); 12×12 grid rising 75 → 3,000 UMI: **0/400** across 3/3 reps, **K = 1** (v0.7.1: 168/179/168, K = 3); 100-spot row-order shuffle: **0/72** flips, max Δp < 6×10⁻¹⁴ (v0.7.1: up to 0.64) |
| **Streaming all-tile Welch Whittle (250,000 cells, 121 tiles)** | Null p < 0.05: 4/50 (med p = 0.423); weak periodic amplitudes 0.08 / 0.04 / 0.02: p = 2.54×10⁻¹⁶³, 7.92×10⁻¹⁹, 0.73 |

---

## Limitations & Tradeoffs

- **Real-tissue canonical CCC power:** No canonical pair passes FDR 5% on any real dataset (0/8 Visium Mouse Brain, 0/7 Human Lymph Node, 0/3 Xenium Breast Cancer). On Xenium, CXCL12→CXCR4 moved from q = 0.026 in v0.6.0 to q = 0.097 (p = 0.032, 14.1 μm).
- **Xenium real non-LR decoys:** Four of 20 strongly co-localized real non-LR decoys remain below q = 0.05, though median decoy p rises from 0.168 to 0.298 (discovery on) and 0.250 to 0.320 (off), and shuffled decoys drop to 0/20.
- **Large-N smooth-GRF calibration:** Nominal p < 0.05 is 0–6% at 1,600–2,500 cells (med p = 0.67–0.80) but rises to 11/100 (on) and 10/100 (off) at 16,129 cells (med p = 0.54–0.57), with 2/100 (on) and 3/100 (off) pairs below q < 0.05 in 2/5 and 3/5 replicates; FDR is not controlled at 5% at 16,129 cells on all-null smooth GRFs.
- **Count-model scope, zero-inflation & CPU SVG runtime:** Raw integer counts (with max ≥ 2 and `normalize != False`) use pure Poisson–Gamma EB library sizes with NB/Poisson Dunn–Smyth quantile residuals and 16-step Newton NB LSO-Bennett, eliminating depth confounding across Poisson and NB overdispersed (down to shape 0.05) gradients, minority blocks, ramps, and deep-cell outliers (0/300 false calls) at ~25–60% higher CPU SVG time. Structural zero-inflation beyond NB (e.g., synthetic genes hard-zero in 70% of cells regardless of depth) under smooth gradients, ramps, or blocks still yields residual false SVGs across pillars (91–229/300; real shuffled Xenium 30k thinned 10→100% yields 7–8/313 vs 0–1/313 unthinned), and ultra-sparse `< 1` UMI/cell raw count matrices with extreme single-cell count spikes shift pure-moment EB depth shrinkage.
- **CCC wall-clock overhead:** Exact full-nuisance REML plus local SPDE–DEC quadrature (with a 4 h₀ heteroskedastic envelope) is slower than v0.6.0's aliased FFT (60.5 vs 11.2 s/pair on 60k CPU; 110.9 vs 82.6 s for 3 pairs on Xenium GPU; 1,911 vs 858 s at 1M × 5k), trading speed for 2.9× lower RSS and improved smooth-null control.
- **Extreme low-UMI sub-cellular bins (0.5–3.0 UMI/bin):** Automatic domain-count selection (`n_domains=None`) still returns K = 1 when per-bin signal-to-noise is below R²_cv = 0; pass an explicit `n_domains` on ultra-low-UMI grids.
- **LSO-Bennett focal score & Born shadowing:** The LSO binary-indicator Bennett score is an empirically conservative heuristic (combining a smoothed diagonal estimate with a Gaussian excursion formula), not a strict finite-sample bound. Born receptor-depletion shadowing (`test_born_shadowing=True`) remains an optional experimental diagnostic.

<details>
<summary><strong>Transparent Constant &amp; Architecture Reference (v0.7.0)</strong></summary>

SOLSTICE exposes zero tuning knobs (no dataset-specific tuning or statistical regime switches), while documenting its fixed mathematical, numerical-scaling, and engineering constants openly below:

| Component | Rule in SOLSTICE v0.7.2 | Fixed Constants |
| :--- | :--- | :--- |
| Spatial complex | 2D Gabriel-pruned Delaunay (N ≤ 2M); 3D tetrahedral Delaunay (N ≤ 60k, Gram flat-3D guard 10⁻⁶); serial-section 3D prism DEC (discrete planes, ≥ 4 cells/plane, median dz > 2.2 h₀, dimensional conductance floor 0.05 h₀² / dz); multi-sample block-diagonal complex; large-N k-NN FV (k = 8 in 2D, 14 in 3D) | `void_cut = max(1.5 r_char, 2.2 h0)`, Gabriel 0.48, cotangent clip [0, 20], floor 0.05, duplicate-edge floor `max(1e-3 h0, 1e-8)` |
| Solver & dyadic ladder | Pure-SciPy heavy-edge pairwise aggregation AMG-PCG (max coarse 2000, ω = 2/3, maxiter 300, warning if residual > 5 tol); short-scale GPU Jacobi-PCG for λ ≤ 4 h₀ with AMG fallback; full-tree min(N, 100k) h₀, dyadic ladder 2ᵐ h₀ up to L_Ω / 4 | tol 10⁻⁴ (5×10⁻⁴ above 500k) |
| Domains & auto-K | Column-chunked 1-hop analytic + 48-probe 2-hop Empirical-Bayes gene weighting; self-stopping dyadic OOF CV ([0.75..4] h₀, doubling while R²_cv increases; R²_cv ≤ 0 → K = 1); 2-sweep Charbonnier AT; chunked tied GMM EM (25k sketch + 5 full-N sweeps); self-extending auto-K up to 48 | bio floor 0.04 q75, Wiener z²/(z²+4), r_use ∈ [6, 24], M_pairs ∈ [16, 48], kurtosis scale 36 |
| Causal CCC | Exact α = 0 OLS FWL projection (float32-accumulated Gram on CUDA at N ≥ 30k); exact full-nuisance Harville REML on unprojected targets (m ≤ 384 hybrid subsample, 11 log-spaced scales [0.5 h₀, L_Ω/2]); max variance over 95% profile-REML CI (−2 ΔlogL ≤ 3.841); numerical quadrature switch between Matérn-1 SPDE–DEC (N ≤ 15k or ℓ < 3 dx_fft, range-matched) and Matérn-3/2 2× FFT; 4 h₀ heteroskedastic envelope; matrix-free all-gene ACAT score test (≤ 1,500 genes, top-32 1-hop guard); shift-invariant `w_het`; direct `G0` for contact range; orthogonal `R_bar * udL` Channel 2 | k_pc = 6, k_ybuf = 32, lams[:5], 10th-percentile ligand background, 1e-6 relative variance floor, 0.10 envelope floor, n_hutch = 24 (16 above 200k), 0.30 diagonal median floor, max_dim = 256 (2D) / 64 (3D) |
| SVGs & AnnData I/O | N-adaptive gene batching (clip(1.6e8 // N, 16, 256)); kurtosis-exact Satterthwaite with per-connected-component ker(K) centering on the coarsest band; raw-count NB/Poisson Dunn–Smyth quantile residuals (with Blom RIN) and 16-step Newton NB depth-conditioned LSO-Bennett (or exact sparse O(nnz log nnz) Blom RIN on pre-normalized inputs); canonical coordinate-ordered probes; ACAT upper-tail guard 0.95; streaming all-tile 2D Welch Whittle (tile 256, ≥ 64 cells/tile) with Gamma–Satterthwaite probe-variance calibration | lams[:4], n_probes = 96, 0.30 median variance floors, 0.90 w_ii clip, 0.25 and 0.50 variance floors, 0.10 L_Ω smoothing cap, α upper clip 2 n_tiles, k_hi = min(0.45/h0, 0.90 k_nyq), 2D max_dim = 512, 3D max_dim = 96, Welch chunk 16 |

</details>

---

## Changelog & Citation

See [CHANGELOG.md](CHANGELOG.md) for the full release history. If you use SOLSTICE, please cite `CITATION.cff`:

```bibtex
@software{tarashansky2026solstice,
  author = {Tarashansky, Alexander},
  title = {SOLSTICE: Spatial Operator Learning for Signaling, Tissue Interfaces, and Cellular Ecosystems},
  year = {2026},
  publisher = {OpenEvidence},
  url = {https://github.com/openevidence/solstice}
}
```

## License

MIT License — see [LICENSE](LICENSE).
