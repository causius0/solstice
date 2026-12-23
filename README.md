# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **What's new in v0.10.0:**
>
> - **Exact N <= 5,000 dual Cholesky `coloc_m1`:** Solves exact `P = v (v I + A A^T)^(-1)` on Visium/STARmap (G > 512, N <= 5,000; contact parity 1.1×10⁻¹⁵ vs. <= 512; 32 paracrine probes). Speeds whole-transcriptome Visium/Kuppe solvers 1.3–2.2× and 200-pair 1k-gene panels 1.5–2.6× (60.9 → **23.1 s**), is 1.5× slower on 30-pair 1k-gene panels (12.3 → 18.4 s), and holds **0/400** unplanted nulls (DLPFC 0/40 vs. 1/40; STARmap 7/40 both).
> - **Depth-invariant `X_solstice` & single-CSR / cached Ward `domains.py`:** BV exposure-ratio cuts 3×-thinned `X_solstice` batch AUC **0.9839 → 0.5057** (`transform()` drift 1.40×10⁻¹⁵, thread-safe; count input exports `r_use <= 24` rate columns; zero-count cells map to 0). Single-CSR saves **-899 MB** (-15% wall) on 250k × 5k counts (-1.0 GB / +34% wall on log-norm) with float64 means.
> - **SVG/Whittle & geometry hygiene:** Deduplicates the Whittle `P_rad` Hermitian seam, prunes dead `kv_r`, removes the hard `L_top >= 16` GKF gate (0/2,500 DLPFC 5-seed Poisson redraw FPs), scopes cross-fit `ValueError` handling to `< 2` non-constant genes, masks multi-sample non-count Bennett singletons, emits a 3D `NyquistGrid` coarsening warning, and keeps exact-duplicate `np.unique` spacing (preserving 12-cell islets & distant organoids).

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.10.0) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific user tuning). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale spatial domains:** Exact unshrunken Multinomial Poisson scores (or exact 1D Newton cloglog on binary 0/1 counts), exact dual-Gram SVD below 5,000 cells and converged HMT-SVD above, linear count/binary cross-fit null gate, tied-covariance GMM with Gini-concavity self-doubling auto-K, and zero-drift `transform()`.
- **Calibrated SVGs:** Analytic NB-Pearson residuals with 2-start NB-IVW Cauchy-SNR compositional exposure, 192 probes with exact `+2 tr2 / n` variance correction, 64-bin depth-quantile hurdle-Poisson LSO-Bennett, linear-residual count Whittle, shift-/scale-invariant non-singleton filtering, and symmetric duplicate-coordinate 2D triangulation.
- **Automatic count resolution & validation:** Reads raw counts from `X`, `layers["counts"]`, `raw.X`, binary `{0, 1}` matrices, or dtype-verified recovery of `log1p`/linear normalized counts. `transform_anndata()` accepts raw, recovered, and binary inputs silently, rejects negative/non-finite inputs, and warns on unrecoverable continuous inputs.
- **Causal & specific CCC:** Full-N Parseval excess PSD variance guard, B = 3 disjoint composite Harville REML, dimensionless Laplace-smoothed receiver-off `U_lo`, `R_bar_pos * dom_diff` border control, canonical Gram SVD, and zero-rank-truncation Cholesky/Block-CG leave-two-out precision (`spec_coloc_score`, `spec_coloc_p_val`, `spec_coloc_q_val`).

## Visual Overview

*(Comparison plates below show v0.5.1 reference renders; tables below combine carried v0.9.0 references with freshly paired v0.10.0 measurements—see CHANGELOG and the release metrics file.)*

### 1. Multi-Scale Spatial Domains, Non-Convex 2D/3D Geometry & 167,780-Cell Single-Cell Cancer TME

![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs

![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling & Generalization Across All 7 Real Tissues

![SOLSTICE Multi-Million-Cell Scaling and Generalization](figures/fig3_scaling_and_invariance.png)

---

## Quickstart (`AnnData` & NumPy)

```bash
pip install solstice-spatial                    # pure CPU (no PyTorch required)
pip install "solstice-spatial[anndata,cuda]"    # with AnnData/Scanpy + CUDA GPU acceleration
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
    prior_free=True,                 # include downstream-program matrix (untargeted pairs always run all-gene ACAT + spec_coloc)
)

# Zero-retrain, zero-drift projection onto an unseen slide (supports N_new >= 1)
model.transform_anndata(adata_new_slide, sample_key="donor_id")
```

Outputs written into `adata`:

- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains.
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score.
- `adata.obsm["X_solstice"]`, `adata.obsm["X_solstice_h1"]` — sharp BV and continuous H¹ embeddings.
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`).
- `adata.uns["solstice_ccc"]` — causal signaling table (`length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, `coloc_p_val` / `coloc_q_val`, Born diagnostics, and appended `spec_coloc_score` / `spec_coloc_p_val` / `spec_coloc_q_val`).

---

## Benchmarks (v0.10.0)

Scanpy (CP10k → log1p → HVG 2,000 → PCA 50 → Leiden, unscaled/scaled), Squidpy Moran's I, and LIANA CellPhoneDB run from installed packages; Banksy, SPARK-X, CellChat, and COMMOT baselines implement their published methods. Section B reports paired same-image GPU accuracy (the Runtime column shows v0.8.0 GPU reference timings except Xenium SVGs); Section B2 reports the 15-dataset open benchmark.

### A. Multi-Physics Synthetic Ground-Truth Suite (T1–T9)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE v0.10.0 |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (0.5 / 0.8): ARI 0.143 / 0.136 | **ARI 0.9679** (K = 6, exact tied-GMM parity) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density | CellChat-style 18/24 (75%) · COMMOT-style OT 24/24 (100%) | **2/24 (8.3%)** at p < 0.05 · **0/24 (0.0%)** at FDR q < 0.05 |
| **T3: Curved Tumor-Stroma PDE** | Contact/short/long paracrine, variable & constitutive R, hypoxia null | Cluster methods fail hypoxia & range recovery | **varR 15/15, constR 14/15, Hypoxia 0/30 q** across 5 seeds (seed 103: 3/3 varR, 3/3 constR, 0/6 hypoxia) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across 2.6 h₀ empty lumen void | Straight-line kernel: 23.6% cross-lumen spillover | **0.017% spillover**, Geodesic r = 0.9968 *(v0.7.2 ref)* |
| **T5: Zonation + Capillary + Junction** | Continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI 1.0000** (K = 3) |
| **T6a: 0.1% Focal TLS** (50,000 cells) | 50-cell hotspot in 50,000 non-uniform cells (6 true, 54 null) | SPARK-X-style 0/6 · Squidpy Moran's I 6/6 | **6/6 (100%) recall, 0/54 false calls** |
| **T6b: Nonlinear Hill (n=4) & Bistable** | Saturating Hill switch & symmetric bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill p = 4.3×10⁻¹², Bistable p = 5.4×10⁻¹⁷, Null FPR 0/6 q** (0/6 p CPU; 2/6 p GPU s106) |
| **T7: Invariance & `transform()`** | 1000× rescaling + 37° rotation + unseen 3×-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI 0.9990** (GT 0.9616), **Unseen 3×-density ARI 0.9334** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style 0/6 · Squidpy Moran's I 4/6 | **6/6 (100%) recall, 0/54** at q < 0.05 |
| **T9: Native 3D Hollow-Cleft Organoid** (5,111 cells) | 3D tetrahedral DEC, cavity no-flux, z-layers, 3D focal SVGs | 2D tools cannot separate z-layers or block cavities | **3D z-Layer ARI 0.999, Spillover 0.0005%, Focal 3/3, Sparse Null 1/30** (N = 1,483: 0/30) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

SOLSTICE v0.10.0 leads tested comparators on **6 of 7** real-tissue domain datasets (matching v0.8.0 fixed-K ARI across all 5 DLPFC slides and SeqFISH while curing Visium lymph-node auto-K over-splitting; Visium brain labels remain identical at K = 9).

On Xenium Breast Cancer across 3 seeds, `CXCL12->CXCR4` hits **p = 0.0039–0.0084** (q = 0.0118–0.0252 within-canonical on 3/3 seeds), unrelated pairs drop **39/240 (16.2%) → 10/240 (4.2%)** at p < 0.05 (**9/240 → 1/240** at q < 0.05), and adjacent border controls drop **4/4 → 2–3/4**.

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE v0.10.0 | Runtime (GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Human DLPFC 151673 (Dev, K=7) | 3,611 | 0.220 / 0.229 | 0.304 | **ARI 0.5562** (v0.8.0: 0.5562) | 6.09 s |
| Human DLPFC 151674 (Dev, K=7) | 3,635 | 0.245 / 0.205 | 0.282 | **ARI 0.6387** (v0.8.0: 0.6387) | 6.38 s |
| Human DLPFC 151675 (Dev, K=7) | 3,566 | 0.205 / 0.215 | 0.332 | **ARI 0.6180** (v0.8.0: 0.6180) | 5.77 s |
| DLPFC Cross-Slide `transform()` (151673 → 74 / 75) | 3,635 / 3,566 | — | — | **ARI 0.5620 / 0.5821** (v0.8.0: 0.5620 / 0.5821) | 0.84 / 0.65 s (CPU) |
| MERFISH Hypothalamus (Dev, 12 serial slices) | 73,655 | — | — | `serial_section_dec_3d`; slice 5→6 ARI 0.6908 / NMI 0.7643 *(v0.7.2 ref)* | 6.97 s *(ref)* |
| Slide-seqV2 Hippocampus (Dev, `fit_anndata`) | 41,786 | 0.197 | 0.213 (λ=0.5) | **ARI 0.1407** (v0.7.3: 0.1232; 3-seed pair ARI 0.9928) | 15.36 s |
| Visium Mouse Brain (Dev, 32,285 genes; 1,500 HVGs) | 2,695 | — | — | **Decoys 0/20**; paired 8-pair CCC AUROC **0.5813** (v0.8.0: 0.5188; K = 9, PAS 0.0367) | 15.8 s |
| **Held-Out 1:** Human DLPFC 151507 (Donor 1, K=7) | 4,221 | 0.176 / 0.204 | 0.337 | **ARI 0.5770** (v0.8.0: 0.5770) | 7.34 s |
| **Held-Out 2:** Human DLPFC 151669 (Donor 2, K=5) | 3,636 | 0.204 / 0.205 | 0.281 | **ARI 0.3560** (v0.8.0: 0.3560) | 6.05 s |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, K=15) | 19,416 | 0.399 | 0.339 (λ=0.5) | **ARI 0.4332** (v0.7.3: 0.4330; 351/351 SVGs) | 1.88 s |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes) | 4,035 | — | — | **K = 9 (PAS 0.1926 vs. 0.3006)**; **Decoys 0/20** (5/5, 0/27 q-flips; no pair reaches q < 0.05 in 27-pair family); raw-fit `CCL21` p **0.0051–0.0286** (v0.8.0: 0.0255–0.1463); CPU shuf 1.82×10⁻¹¹ | 24.4 s |
| **Held-Out 5:** 10x Xenium Breast Cancer Rep1 (313 genes, K=10) | 167,780 | — | — | **313/313 SVGs** (128.2 s vs. 131.8 s in v0.8.0); **CCC (3 seeds): `CXCL12->CXCR4` p 0.0039–0.0084 (3/3); unrelated 10/240 (4.2%) p < 0.05, 1/240 q < 0.05; adj 2–3/4** | 128.17 s (SVGs) |

### B2. 15-Dataset Open Benchmark (v0.10.0 vs. v0.9.0 and Incumbents)

On 15 annotated open datasets (7 DLPFC Visium + 8 SDMBench imaging platforms), SOLSTICE v0.10.0 matches v0.9.0 ARI and PAS bit-for-bit (fixed-K **0.5765** / 0.5853, SDMBench-8 **0.6864**, auto-K **0.5751** / 0.5744, PAS **0.0164**) at level paired runtime and RAM (196.3 vs. 202.9 s; 1,741 vs. 1,756 MB) while retaining 7/7 clusters on Stereo-seq MOB:

| Method | All-15 Median ARI (Mean) | DLPFC-7 Median ARI | SDMBench-8 Median ARI |
| :--- | :---: | :---: | :---: |
| **SOLSTICE 0.10.0 (fixed-K)** | **0.5765** (0.5853) | 0.5084 | **0.6864** |
| **SOLSTICE 0.10.0 (auto-K)** | **0.5751** (0.5744) | 0.5390 | **0.6077** |
| SOLSTICE 0.8.0 (fixed-K) | 0.5765 (0.5846) | 0.5084 | 0.6812 |
| SOLSTICE 0.8.0 (auto-K) | 0.5598 (0.5663) | **0.5598** | 0.5994 |
| SOLSTICE 0.7.3 (fixed-K) | 0.5386 (0.5849) | 0.5138 | 0.6812 |
| SOLSTICE 0.7.3 (auto-K) | 0.5581 (0.5500) | 0.5581 | 0.6042 |
| SOLSTICE 0.7.2 (fixed-K) | 0.5413 (0.5744) | 0.4970 | 0.6480 |
| SOLSTICE 0.7.2 (auto-K) | 0.5450 (0.5643) | 0.5372 | 0.6421 |
| STAGATE_pyG (1000 ep) | 0.4882 (0.4837) | **0.5170** | 0.3976 |
| Banksy_py 0.0.7 | 0.4774 (0.4680) | 0.4128 | 0.5816 |
| GraphST 1.1.1 | 0.4390 (0.4326) | 0.4675 | 0.3849 |
| BayesSpace 1.20.2 (Visium) | 0.4031 (0.4264) | 0.4031 | — |
| SpaGCN 1.2.7 (14/15) | 0.2684 (0.2424) | 0.2852 | 0.2516 |
| Scanpy + Leiden (unscaled) | 0.1767 (0.1728) | 0.1805 | 0.1707 |
| Scanpy + Leiden (scaled) | 0.1374 (0.1284) | 0.1221 | 0.1454 |

- **SVG marker AUROC:** 6-tissue open SVG mean AUROC rises 0.8540 → 0.8610 (5/6 tissues higher); across a broader 13-slide marker set (12 marker slides + Cerebellum), mean rises 0.8192 → 0.8218 while 5 of 12 slides dip slightly (largest `dlpfc_151676` 0.8846 → 0.8712); Cerebellum rises 0.9463 → 0.9495.
- **Specific CCC precision (`spec_coloc_*`):** Over 5 planted seeds on marked tissues, zero-rank `spec_coloc` achieves **0.9930** AUROC on DLPFC and **0.8975** on STARmap (v0.9.0: 0.8950, within spread; Pearson: 0.7540) with **0/400** unplanted nulls. Planted 5-seed flips: 0/40 vs. 1/40 on 33.5k-gene DLPFC, and 7/40 in both versions on 1,060-gene STARmap (32 paracrine probes).
- **Honest domain & CCC trades:** DLPFC-7 auto-K median shifts 0.5598 → 0.5390 (while all-15 auto-K rises +1.53 pp and PAS drops 14%); cross-slide DLPFC `151673 → 74 / 75` holds 0.5620 / 0.5821 (vs. 0.5937 / 0.6549 in v0.7.3); Slide-seqV2 3-pair CCC AUROC shifts 0.500 → 0.400 (0/10 decoys); Visium LN log-normalized K = 5 fits remain identical to v0.8.0.
- **Runtime & memory trades (v0.10.0 vs. v0.9.0):** Single-CSR saves -899 MB (-15% wall) on 250k × 5k counts and -1.0 GB (+34% wall: 40.3 → 54.2 s) on log-norm. Dual `coloc_m1` speeds whole-transcriptome LN/Brain/Kuppe 1.3–2.2× and 200-pair 1k-gene panels 2.6× (60.9 → 23.1 s), slows 30-pair 1k-gene panels 1.5× (12.3 → 18.4 s), and adds +14 MB (Brain) / +647 MB (N = 4,992). Open-15, 55k, and 33.5k times are level.

### C. Smooth-GRF CCC Null Calibration (v0.10.0 / v0.9.0 vs. v0.8.0 & v0.7.3)

Across smooth Matérn-3/2 random fields (`G = 50`, auto-K), SOLSTICE's full-N excess PSD variance guard, B = 3 composite Harville REML, and Laplace-smoothed `U_lo` eliminate large-N false calls:

| Null Regime | SOLSTICE v0.7.3 (live paired) | SOLSTICE v0.8.0 (live paired) | SOLSTICE v0.10.0 (v0.9.0) |
| :--- | :---: | :---: | :---: |
| Matérn-3/2 GRF (ℓ = 30–120, 2,500 spots, 60 pairs) | 0–4/60 p · 0–1/60 q *(v0.7.2)* | 0/60 p · 0/60 q | **0/60 p · 0/60 q** |
| Matérn-3/2 GRF (ℓ = 60 grid, 16,129 spots, 5 seeds × 3 reps = 300 pairs) | 28/300 p · 12/300 q | 1/300 p · 0/300 q *(0/300 spec)* | **11/300 p · 0/300 q** *(0/300 spec)* |
| Matérn-3/2 GRF (ℓ = 60 grid, 65,536 spots, 5 direct seeds = 100 pairs) | 45/100 p · 39/100 q | 1/100 p · 0/100 q *(K = 16–23)* | **0/100 p · 0/100 q** *(0/100 spec; K = 11–18)* |

### D. Null Calibration, Invariance & Scaling Summary (v0.10.0)

| Verification Class | SOLSTICE v0.9.0 | SOLSTICE v0.10.0 |
| :--- | :--- | :--- |
| **Depth & zero-inflated nulls** (eval pack ZI 10/30/60%, 8k uniform 70% ZI, 40k & 102.4k grad/block, 55k grad, S1, sharp minority) | ZI 0/0/0; 8k ZI 0/200; 40k grad 0–3, blk 0; 102.4k grad 1, blk 0; 55k 0/250; S1 0; sharp 0 | **ZI 0/0/0; 8k ZI 0/200 (K = 1, 3/3); 40k grad 0–3, blk 0/300; 102.4k grad 1, blk 0; 55k 0/250 (K = 1); S1 0/1,000; sharp 0/400** |
| **Compositional & dense-marker SVGs** (S4 unbalanced at <= 5 counts/gene, S4 balanced, 60%-marker 4-quad) | S4 unbal 0–1/180 (20/20 true); S4 bal 0/180 (98.6%); 60% 5/400 (1.25%) | **S4 unbal 0–1/180 (20/20 true); S4 bal 0/180 (98.6%); 60% 5/400 (1.25%)** |
| **Binary 0/1 & recovered inputs** (DLPFC 151508 Poisson-redraw & thin-block as 0/1 or CP10k+log1p) | 0/1 cloglog: 0/500 (K = 1) redraw, 0–1/500 thin-block (12-draw med K = 5, max 7); CP10k+log1p: 0/500 | **0/1 cloglog: 0/500 (K = 1) redraw, 0–1/500 thin-block (12-draw med K = 5, max 7; see Limitations); CP10k+log1p: 0/500** |
| **Shuffle, duplicate-coord & role-swap** (eval pack col/row; dup-coord; CCC row-shuffle & role-swap) | exact dup 18/18 (1/162 FP); LN CPU shuf 1.82×10⁻¹¹; 3×-thin X_solstice AUC 0.9839 | **exact dup 18/18 (1/162 FP); 300×12 islets & organoids exact; LN CPU shuf 1.82×10⁻¹¹; 3×-thin X_solstice AUC 0.5057** |
| **5-seed & CCC stability** (DLPFC 151508, 151673, BZ14, Kuppe, Slide-seqV2; Visium LN 5-seed & Xenium 80p 3-seed CCC) | SVGs 1.0–3.2% (dom ARI 1.0); Slide-seq 0.9928; LN CCC 0/27 GPU flips; Xenium 80p 1/80 (1.25%) q-flips | **SVGs 1.0–3.2% (dom ARI 1.0); Slide-seq 0.9928; LN CCC 0/27 GPU flips (1/7 CPU, 0/20 dec); Xenium 80p 1/80 (1.25%) q-flips** |
| **Structureless, skewed-panel & fragments** (160k × 20g 10× grad; 1k–120k struct; 120k × 30g 10s; 5k Gauss; 25×40 & 100×10 frags) | 160k × 20g 5/5 K = 1; 120k max K = 10 (GPU ref; 10/10 K = 1 CPU); 25×40, 2×400, 100×10 K = 1; 20×35 2/20 (3/3 CPU) | **160k × 20g K = 1; 120k max K = 10 (GPU ref; 10/10 K = 1 CPU); 5k Gauss 5/250; 25×40, 2×400, 100×10 K = 1; 20×35 2/20 (3/3 CPU)** |
| **Weak focal power & full-transcriptome CPU** (r = 5 disk 120 UMI 12 reps; 24-seed 0.6-rate; 55k Gauss; DLPFC 33.5k 8t & 3-shuf) | Weak disk 47/120 (24-seed 26/240); 55k 3-seed 71.0 s (K = 1); 33.5k 8t 385.6 s (1,886 SVGs); 3-shuf [3, 0, 0] | **Weak disk 47/120 (24-seed 26/240); 55k 3-seed 72.9 s (level, K = 1); 33.5k 8t 382.7 s (level, 1,886 SVGs); 3-shuf [3, 0, 0] (K = 1)** |

---

## Limitations & Tradeoffs

- **Compositional SVG exposure limits:** 2-start NB-IVW holds unbalanced 20/200 4× shifts to 0–6/180 up to 5 counts/gene, while 10–30 counts/gene detects the 6–14% offset (15–168/180 vs. 180/180 in v0.7.3). One-sided 45% up 4× shifts give 55–67/110 calls; one gene holding 50% of counts tripling in half the tissue gives 68–74/199 (vs. 199/199; 0–2 at 20%).
- **Binary 0/1 input limits:** Without counts > 1, overdispersed or bimodal genes deviate from `1 - exp(-lambda p)`: gamma–Poisson 5× blocks give 27–36/200 SVGs (K = 16–18); 20%|100% thinned DLPFC 151508 gives 0–3/500 SVGs (K = 5–26 across draws on bimodal `SCGB2A2`; 12-draw 500-gene median K = 5 vs. 4 in v0.8.0); real 20/200 3× structure adds 7–18/180 constant-gene calls. Pass raw counts when available.
- **Disconnected stacks & fragments:** Stacked tissue beside Poisson noise keeps noise as 1 label on 15/15 runs (tissue ARI 0.95–0.99, equal to v0.7.3), and torn tissues/TMAs share labels (ARI 1.000). On 20 × 35-cell noise fragments, 2/20 seeds split (same in v0.7.3); pass `sample_key` for independent sections.
- **Shared-ligand collinear receptors & input scaling (CCC):** Causal `p_val` is a list-invariant marginal test; when two receptors co-express strongly in one subpopulation (r >= 0.7), L → R' can inherit signal from L → R. Scaling an entire expression matrix down to ~10⁻⁴ sends CCC p-values toward ~0.8 without warning (same as v0.7.3; avoid raw per-cell fractions summing to 1).
- **Multi-slide embeddings & coordinate scales:** At 3× thinning, BV `X_solstice` drops batch AUC 0.9839 → 0.5057 (`transform()` drift 1.40×10⁻¹⁵; at 10× thinning, 73–79% kNN remain same-slide). Count `X_solstice` exports `r_use <= 24` rate columns (14-tissue linear accuracy 0.9323 → 0.9293, per-slide -2.5 to +2.5 pp; kNN <= 0.9 pp). Multi-slide SVGs share one pooled spacing, so rescale slides to a common spot spacing before pooling.
- **Permutation, duplicate coordinates & `coloc_m1` probes:** CPU shuffles match within <= 5.2×10⁻¹⁴ (SVGs) and 1.82×10⁻¹¹ (LN CCC). Exact duplicates (`d1 = 0`) preserve spacing (18/18 SVGs; CCC p <= 0.10), while near-duplicates (offsets 1e-9–1e-3 of spacing) still collapse spacing and hide true genes (0/18 recall); merge them before fitting. Above 512 genes, N <= 5,000 matches <= 512 to 1.1×10⁻¹⁵ at contact scale (32 probes paracrine).
- **Xenium unrelated draws, borders & cost:** Over 80 unrelated pairs × 3 seeds, calls drop 16.2% → 4.2% at p < 0.05 (1/240 q < 0.05), though single draws can still yield q < 0.05 calls. Count-fit domains give 2–3/4 border controls (log-normalized fits give 0–2/4, with `CXCL12->CXCR4` passing on 1/3 seeds). NB-IVW adds 24–28% SVG wall; CCC adds +26% RAM and 1.2–3.9× CPU wall.
- **Open constant cliffs (3 tracked):** Three swept constant groups remain tracked: `w_het` (gate 0.01, exponents 2 and 4 in `ccc.py`), `w_lo` Laplace weight 1.0 in `ccc.py` (Xenium border controls), and auto-K self-doubling Kneedle (`k_init = 6`, `0.5 * k_win`, Gini area 1/12 in `domains.py`, where off-ladder `k_init` or halving 0.5 shifts K on 8–13/15 tissues).

<details>
<summary><b>Transparent Constant & Scaling Reference (v0.10.0)</b></summary>

- **Graph & solvers (`geometry.py`):** k-NN fallback 8 in 2D and 14 in 3D; no-flux boundary cut `max(1.5 r_char, 2.2 h0)`; PCG tolerance 1e-4 default (5e-4 above 500,000 cells in domains and above 100,000 cells in CCC SPDE); 3D Welch grid-spacing coarsening on large 3D volumes.
- **Domains (`domains.py`):** exact dual-Gram SVD below 5,000 cells (DLPFC 3.5k–4.2k) and converged HMT-SVD above; `rank_cap = 24`; self-doubling Kneedle (`k_init = 6`, `k* >= 0.5 * k_win`, Gini area `< 1/12`, tracked open cliff); cross-fit null gate alpha = 0.01; `reg_covar = max(1e-6, gamma_tail * tr_avg)`.
- **SVGs (`svg.py`):** `n_probes = 192` (`n_half = 96`), 64 depth-quantile bins (`Q0_depth`), focal intensity-pillar activation `L_top > 0`, `c_se = 2.0` Cauchy-SNR scale, `n_iter = 8` exact (6 streaming, 256-bin median) NB-IVW above 64M elements (256 MB float32).
- **CCC (`ccc.py`):** `k_pc = 8` state PCs, `w_het` gate 0.01 with exponents 2 and 4 (open cliff), dimensionless `w_lo = 1 + h / mean(h)` (weight 1.0 tracked on Xenium border controls), `B = 3` REML blocks (`m = 384`), 14 Parseval PSD shells (>= 32 modes), SPDE-DEC quadrature <= 15,000 cells vs. Euclidean FFT above, exact `alpha = 0` OLS on both dense and `N * G > 6.4e7` matrix-free sparse paths (`solve_triangular` Harville REML).
- **CCC gates & pool (`ccc.py`):** top-32 1-hop Conley check (`k_chk = min(32, Gp)`), pillar weights 2:1:1, ACAT caps 0.80 / 0.99, receiver gates p < 0.50 / 0.15 / 0.15, inflation gate 1.25, `cand_thr = min(0.02, 4/G)`, top-32 / top-16.
- **Specific precision (`coloc_m1.py`) & binary cloglog (`canonical.py`):** exact G×G Cholesky (<= 512 bg genes), exact N×N dual Cholesky (N <= 5,000, > 512 bg genes, exact contact diag + 32 paracrine probes), and matrix-free Block-CG (N > 5,000, `tol = 1e-7`, 80-step budget with warning) + 32 probes in `coloc_m1`; alternating 1D Newton peel budget 16, step clip ±2, Taylor switch 1e-4.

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
