# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **What's new in v0.7.3:**
> - Exact shuffle & duplicate-coordinate invariance: 0/500 SVG flips (max Δp <= 6.4×10⁻¹⁴, <= 2.5×10⁻¹⁴ on eval pack; domain ARI 1.0000).
> - Lower 5-seed SVG flips: DLPFC 151508 0.4% (`0..4`) / 2.2% (`0,1,2,7,42`), 151673 top-2k 2.75%, STARmap BZ14 2.44% GPU / 3.05% CPU.
> - Zero-inflated & depth nulls fixed: eval pack ZI 10/30/60% 0/200, 8k uniform 70% ZI 0/200, 40k grad 0–3/300 & block 0/300, 102.4k 0–1/300.
> - Domain calibration & recovery: balanced S4 K = 3 (96.1%), 50g 9× grad 0/15 splits, CP10k+log1p auto-recovered to 0/500 (K = 1).
> - Weak focal power restored: 47/120 TP (1.97% FDP) vs. 3/120 (20.6% FDP) in v0.7.2 on 120-UMI r = 5 disks.
>
> **Known issues (0.7.3):**
> - **Binary 0/1 & continuous inputs:** Keep `depth_model = "off"` and warn once (DLPFC 151508 clipped 0/1: 498/500 K = 2, 491/500 K = 3; 488/500 and 266/500 if forced into the linear count model).
> - **Count recovery scope:** Common-factor integer rows reduce to primitive integers (e.g., {2, 4} to {1, 2}; all-equal rows in `n_rows_scale_ambiguous`); also verifies uniform integer-mean k-NN / half-integer matrices and rows with <= 2 non-zeros; skips dense `float16`.
> - **Unbalanced composition & small skewed panels:** Raw-count SVGs test constant share of spot totals, so one-sided gene inflation flags constant genes (S4 unbalanced: 71/180 owner, 119/180 = 66.1% independent 1.15× shift vs. 13/180 in 0.7.2; deferred to v0.8.0).
> - **20-gene skewed 10× gradient at 100k–160k:** Domains still split (K = 5–24, vs. K = 3–8 in 0.7.2; cross-fit z improved 13–14 to 3.4–4.6); K = 1 holds at >= 50 genes or <= 90k spots.
> - **Disconnected sections:** Pass separate sections via `sample_key` to avoid pooled-dispersion SVG inflation; a large shuffled section stacked beside structured tissue is still partitioned by the shared domain model.
> - **Cell–cell communication:** 0/34 canonical pairs at q < 0.05 on 3 Kuppe heart slides; 65,536-spot Matérn-3/2 GRFs call 11/100 q across 5 seeds (0–5/20; independent paired harness 22/100 vs. 33/100 in 0.7.2; 16k: 2/100 vs. 7/100).
> - **SVD paths, AUROC shifts & auto-K:** Exact SVD runs at `G_sp <= 2,000` or `N < 5,000` (0.80–1.43 GB GPU); Slide-seqV2 `fit_anndata` recovers counts (ARI 0.1232, pair 0.9988) vs. `fit()` HMT (pair 0.8174). Marker AUROC dips on 9/13 slides (max 151676: 0.9169 to 0.8846), and STARmap auto-K splits K = 9–13 vs. 7–8.

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.7.3) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific tuning or statistical regime switches). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale spatial domains:** Exact Multinomial Poisson scores, exact Gram/dual-Gram SVD (`G_sp <= 2,000` or `N < 5,000`) with converged HMT SVD above, Sobol QMC Fourier lifts, soft unit-ball contraction, BFS depth-parity CV, and zero-drift `transform()`.
- **Calibrated SVGs:** Analytic NB-Pearson residuals (zero RNG) with exact probe-mean variance correction (192 probes), 64-bin depth-quantile hurdle-Poisson LSO-Bennett, linear-residual count Whittle, and symmetric duplicate-coordinate 2D triangulation.
- **Automatic count resolution:** Reads raw counts from `X`, `layers["counts"]`, `raw.X`, or dtype-verified recovery of `log1p`/linear normalized counts. Raw-count SVGs test constant share of each spot's total count (compositional exposure deferred to v0.8.0).
- **Multi-sample & wide-FOV fidelity:** Per-sample SVG standardization, rank-transformation, trace-weighting, and absent-donor Whittle skipping (#8) plus full-tile two-pass Welch counting across all four overlapping quadrants (#9), contributed by [@birnayt](https://github.com/birnayt).
- **Causal cell–cell communication (CCC):** Full-nuisance Harville REML on unprojected targets, FWL orthogonalization on instruments, 95% profile-REML CI variance maximization, Nyquist-hybrid SPDE–DEC / 2× FFT quadrature, and a matrix-free all-gene ACAT score test.


## Visual Overview

*(Comparison plates below show v0.5.1 reference renders; verified v0.7.3 numbers are reported in the tables below.)*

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


## Benchmarks (v0.7.3)

Scanpy (CP10k → log1p → HVG 2,000 → PCA 50 → Leiden, unscaled/scaled), Squidpy Moran's I, and LIANA CellPhoneDB run from installed packages; Banksy, SPARK-X, CellChat, and COMMOT baselines implement their published methods. Section B reports 3-seed GPU means (seeds 0–2) from quiet same-session runs; Section B2 reports the frozen 15-dataset open benchmark.

### A. Multi-Physics Synthetic Ground-Truth Suite (T1–T9, v0.7.2 Reference)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE v0.7.2 (Ref) |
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

SOLSTICE v0.7.3 leads tested comparators on **6 of 7** real-tissue datasets below (5-DLPFC mean ARI **0.5264** vs. 0.5201 in v0.7.2; cross-slide **0.5937 / 0.6549**; SeqFISH **0.4330**). On Slide-seqV2, `fit_anndata()` recovers counts and gives ARI **0.1232** (seed-pair ARI 0.9988 vs. Scanpy 0.197, Banksy 0.213). Rows marked *(v0.7.2 ref)* are unchanged.

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE v0.7.3 | Runtime (GPU) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Human DLPFC 151673 (Dev, K=7) | 3,611 | 0.220 / 0.229 | 0.304 | **ARI 0.5511** (v0.7.2: 0.5405; exact 3/3) | 4.11 s |
| Human DLPFC 151674 (Dev, K=7) | 3,635 | 0.245 / 0.205 | 0.282 | **ARI 0.5992** (v0.7.2: 0.5319; exact 3/3) | 4.66 s |
| Human DLPFC 151675 (Dev, K=7) | 3,566 | 0.205 / 0.215 | 0.332 | **ARI 0.6137** (v0.7.2: 0.6242; exact 3/3) | 3.86 s |
| DLPFC Cross-Slide `transform()` (151673 → 74 / 75) | 3,635 / 3,566 | — | — | **ARI 0.5937 / 0.6549** (v0.7.2: 0.5742 / 0.5945) | 0.80 / 0.61 s |
| MERFISH Hypothalamus (Dev, 12 serial slices) | 73,655 | — | — | `serial_section_dec_3d`; slice 5→6 ARI 0.6908 / NMI 0.7643 *(v0.7.2 ref)* | 6.97 s *(ref)* |
| Slide-seqV2 Hippocampus (Dev, `fit_anndata`) | 41,786 | 0.197 | 0.213 (λ=0.5) | ARI 0.1232 (v0.7.2: 0.1503; 3-seed pair ARI 0.9988) | 13.83 s |
| Visium Mouse Brain (Dev, 32,285 genes; 1,500 HVGs) | 2,695 | — | — | Decoys 0/20 targ, 0/20 PF; canonical 0/8 *(v0.7.2 ref)* | 4.93 s *(ref)* |
| **Held-Out 1:** Human DLPFC 151507 (Donor 1, K=7) | 4,221 | 0.176 / 0.204 | 0.337 | **ARI 0.5408** (v0.7.2: 0.5845; exact 3/3) | 4.83 s |
| **Held-Out 2:** Human DLPFC 151669 (Donor 2, K=5) | 3,636 | 0.204 / 0.205 | 0.281 | **ARI 0.3270** (v0.7.2: 0.3195; exact 3/3) | 4.46 s |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, K=15) | 19,416 | 0.399 | 0.339 (λ=0.5) | **ARI 0.4330** (v0.7.2: 0.4290; 351/351 SVGs) | 1.64 s |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes) | 4,035 | — | — | Decoys 0/20 targ, 0/20 PF; canonical 0/7 *(v0.7.2 ref)* | 10.50 s *(ref)* |
| **Held-Out 5:** 10x Xenium Breast Cancer Rep1 (313 genes, K=10) | 167,780 | — | — | **313/313 SVGs** in **89.7 s** GPU (v0.7.2: 312–313/313 in 93.1 s, level); CCC 0/20 shuf, 4/20 real *(v0.7.2 ref)* | 89.7 s (SVGs) |

### B2. Independent 15-Dataset Open Benchmark (v0.7.3 vs. v0.7.2 and Incumbents)

On 15 annotated unseen open datasets (7 unseen `spatialLIBD` DLPFC Visium slides + 8 unseen SDMBench imaging-platform datasets), SOLSTICE v0.7.3 leads overall on fixed-K mean ARI (0.5849), auto-K median ARI (0.5581), and SDMBench-8 fixed-K median ARI (0.6812), and closes the gap to STAGATE_pyG on unseen DLPFC-7 (0.5138 vs. 0.5170):

| Method | All-15 Median ARI (Mean) | Unseen DLPFC-7 Median ARI | SDMBench-8 Median ARI |
| :--- | ---: | ---: | ---: |
| SOLSTICE 0.7.3 (fixed-K) | 0.5386 (0.5849) | 0.5138 | 0.6812 |
| SOLSTICE 0.7.3 (auto-K) | 0.5581 (0.5500) | 0.5581 | 0.6042 |
| SOLSTICE 0.7.2 (fixed-K) | 0.5413 (0.5744) | 0.4970 | 0.6480 |
| SOLSTICE 0.7.2 (auto-K) | 0.5450 (0.5643) | 0.5372 | 0.6421 |
| SOLSTICE 0.7.1 (fixed-K) | 0.5818 (0.5564) | 0.4893 | 0.6498 |
| STAGATE_pyG (1000 ep) | 0.4882 (0.4837) | 0.5170 | 0.3976 |
| Banksy_py 0.0.7 | 0.4774 (0.4680) | 0.4128 | 0.5816 |
| GraphST 1.1.1 | 0.4390 (0.4326) | 0.4675 | 0.3849 |
| BayesSpace 1.20.2 (Visium) | 0.4031 (0.4264) | 0.4031 | — |
| SpaGCN 1.2.7 (14/15) | 0.2684 (0.2424) | 0.2852 | 0.2516 |
| Scanpy + Leiden (unscaled) | 0.1767 (0.1728) | 0.1805 | 0.1707 |
| Scanpy + Leiden (scaled) | 0.1374 (0.1284) | 0.1221 | 0.1454 |

- **Open-benchmark wins:** Unseen DLPFC-7 rises 0.4970 → 0.5138 (auto-K 0.5372 → 0.5581), SDMBench-8 rises 0.6480 → 0.6812, and all-15 fixed-K mean ARI rises 0.5744 → 0.5849.
- **Null-calibration wins:** Shuffle/duplicate-coord 0/500 flips (Δp <= 6.4×10⁻¹⁴, ARI 1.0000); ZI 10/30/60% 0/200; 8k uniform 70% ZI 0/200; 40k grad 0–3/300 & block 0/300; balanced S4 K = 3 (96.1%); 50g 9× grad 0/15; 60%-marker 8/400; 120k 0/10 seeds.
- **Domain & auto-K trades:** All-15 fixed-K median shifts 0.5413 → 0.5386 (151670: 0.4061 → 0.2505); STARmap auto-K over-splits (K = 9–13 vs. 7–8; auto-K mean 0.5643 → 0.5500, SDMBench-8 auto-K 0.6421 → 0.6042); Slide-seqV2 `fit_anndata` shifts 0.1503 → 0.1232 (pair ARI 0.9988).
- **SVG & runtime/memory trades:** Marker AUROC dips on 9/13 slides (largest 151676: 0.9169 → 0.8846; 6-SVG mean 0.8670 → 0.8540); unbalanced S4 is 71/180 owner / 119/180 independent (vs. 13/180 in 0.7.2).
- **Compute trades:** Exact dual-Gram SVD raises DLPFC GPU peak VRAM to 0.80–1.43 GB (151507 GPU wall is level at 6.35–6.67 s vs. 6.17–6.57 s); 192 probes raise 55k CPU SVG 48.4 → 98.9 s & eval pack 195.8 → 259.9 s (4.46 → 4.89 GB); full 33.5k DLPFC improves 277.2 → 253.6 s (+3.4% RAM).
- **Cell–cell communication (3 Kuppe MI slides):** 0 of 34 canonical pairs at q < 0.05 in v0.7.1–v0.7.3 (AUROC 0.449–0.653 vs. LIANA+ 0.760–0.873 and COMMOT 0.636–0.741; role-swap null symmetric 0/20 both ways).

### C. Smooth-GRF CCC Null Calibration (v0.7.3 vs. v0.7.2)

`ccc.py` is unchanged in v0.7.3. Across 5 seeds (0, 1, 2, 7, 42; 20 pairs/seed = 100 pairs total) on smooth Matérn-3/2 random fields (ℓ = 60, G = 50, auto-K), v0.7.3 reduces false calls relative to v0.7.2 due to cleaner upstream domains, though 65,536 spots still exceeds nominal FDR:

| Null Regime | SOLSTICE v0.7.2 | SOLSTICE v0.7.3 |
| :--- | :---: | :---: |
| Matérn-3/2 GRF (ℓ = 30–120, 1,600–2,500 spots, 100 pairs) *(v0.7.0 ref)* | 0–6/100 p · 0–1/100 q | unchanged (`ccc.py` untouched) |
| Matérn-3/2 GRF (ℓ = 60, 16,129 spots, 5 seeds, 100 pairs) | 12/100 p · 7/100 q (mean 1.4/seed; ind. 14/300) | **7/100 p · 2/100 q** (mean 0.4/seed; ind. 12/300) |
| Matérn-3/2 GRF (ℓ = 60, 65,536 spots, 5 seeds, 100 pairs) | 30/100 p · 22/100 q (mean 4.4/seed; ind. 33/100) | **22/100 p · 11/100 q** (mean 2.2/seed; ind. 22/100) |

### D. Null Calibration, Invariance & Scaling Summary (v0.7.3)

| Verification Class | SOLSTICE v0.7.2 | SOLSTICE v0.7.3 |
| :--- | :--- | :--- |
| **Depth & zero-inflated nulls** (eval pack ZI 10/30/60%, 8k uniform 70% ZI, 40k & 102.4k grad/block, 50g 9× grad, 55k grad, S1, sharp minority) | ZI 194/200/200; 8k ZI 200/200; 40k 133–153/300; 102.4k 160/300; 50g 9× 13/15; 55k 2/250 (K=10–18); S1 0; sharp 165/400 | **ZI 0/0/0 of 200**; **8k ZI 0/200 (3/3)**; **40k grad 0–3/300, block 0/300**; **102.4k grad 1/300, block 0/300**; **50g 9× 0/15 (K=1)**; **55k 0/250 (2.8% p05, K=1)**; **S1 0/1,000**; **sharp 0/400** |
| **Non-raw & recovered inputs** (DLPFC 151508 thin-block / Poisson-redraw as CP10k+log1p float32 vs. clipped 0/1) | CP10k+log1p: 500/500 (K=2), 493/500 (K=3); 0/1: 498/500 (K=2), 491/500 (K=3) | **CP10k+log1p auto-recovered: 0/500 (K=1), 0/500 (K=1)** (20/20 datasets verified, 17/20 bit-equal); **0/1 warns `depth_model="off"`** |
| **Shuffle & duplicate-coord invariance** (DLPFC 151508 500g col/row; duplicated-coord grid) | col 26/500 flips (ARI 0.7453); dup-coord Δp 0.0335 | **col/row 0/500 flips (Δp <= 6.4×10⁻¹⁴, ARI 1.0000)**; **dup-coord Δp 4.6×10⁻¹⁵ (0/50 flips)** |
| **5-seed stability** (DLPFC 151508 500g, 151673 top-2k, STARmap BZ14, Slide-seqV2 `fit_anndata`) | 151508 9.4–10.0% (dom ARI 0.533); 151673 16.4%; BZ14 18.9%; Slide-seq pair 0.822 | **151508 0.4% (`0..4`) / 2.2% (`0,1,2,7,42`)** (dom ARI 1.0000); **151673 2.75%**; **BZ14 2.44% GPU / 3.05% CPU**; **Slide-seq `fit_anndata` pair 0.9988** |
| **Mixed-region, dense-marker & structureless** (S4 balanced; 60%-marker 4-quad; 20g 10× grad 10k/40k/160k; 120k × 10 seeds; 100k pure depth >=50g) | S4 bal K=8 (18.9%); 60% 15/400; 20g grad 5/5/5; 100k depth K=8 | **S4 bal K=3 (96.1%, 0/180)**; **60% 8/400 (2.0%)**; **20g grad 0/5, 0/5, 0/5**; **120k 0/10 seeds**; **100k depth (>=50g) K=1** |
| **Weak focal power & full-transcriptome CPU** (r=5 disk 120 UMI, 12 reps; DLPFC 151673 33.5k genes 16t / 1t & 3-shuffle) | Weak disk 3/120 TP (20.6% FDP); 33.5k 277.2 s / 231.8 s (3.93 GB VmHWM); 3-shuf max 9 | **Weak disk 47/120 TP (1.97% FDP; ind. fc=2.0: 11/20, 0 FP)**; **33.5k 253.6 s / 220.8 s** (4.07 GB VmHWM); **3-shuf max 4** (`[4, 0, 0]`) |
| **1M × 5k sparse & 250k Welch Whittle** *(v0.7.2 ref)* | `fit()` 350.1 s (13.34 GB), CCC 19.91 GB; 250k Whittle 4/50 null | unchanged (`ccc.py` / Whittle core untouched) |

---

## Limitations & Tradeoffs

- **Real-tissue CCC power & 65k smooth-GRF calibration:** Canonical LR pairs stay 0/34 on Kuppe MI slides (0/8 Brain, 0/7 LN, 0/3 Xenium at FDR 5%), and 65,536-spot smooth Matérn-3/2 GRFs call 11/100 q across 5 seeds (independent paired harness 22/100 vs. 33/100 in 0.7.2). Both are targeted in v0.8.0.
- **Unbalanced compositional shifts & small skewed panels:** Raw-count SVGs condition on spot totals, so one-sided gene inflation shifts relative shares of constant genes (S4 unbalanced: 71/180 owner, 119/180 independent vs. 13/180 in 0.7.2; deferred to v0.8.0). On 20-gene skewed panels under a 10× gradient at 100k–160k, domains split K = 5–24 (vs. K = 3–8 in 0.7.2).
- **Binary 0/1 and unrecoverable continuous inputs:** Clipping raw counts to 0/1 turns cell sums into nonlinear gene-detection counts that break linear Multinomial depth conditioning; SOLSTICE keeps `depth_model = "off"` and warns once on binary 0/1 or unrecoverable continuous matrices.
- **Disconnected tissue sections:** Stacking multiple disconnected sections without `sample_key` pools gene dispersion across sections and can inflate SVGs; pass `sample_key` for multi-section cohorts.
- **Exact SVD VRAM & large-N CPU SVG runtime:** Exact dual-Gram SVD raises DLPFC GPU VRAM to 0.80–1.43 GB (151507 wall level at 6.35–6.67 s vs. 6.17–6.57 s). Fixed 192 probes raise 55k Gaussian CPU SVG 48.4 → 98.9 s while Xenium GPU is level at 89.7 vs. 93.1 s.
- **Open constant cliffs:** One empirical scalar remains on the open constant-cliff list (`w_het` in `src/solstice/ccc.py`, inherited from v0.7.1).

<details>
<summary><strong>Transparent Constant &amp; Architecture Reference (v0.7.3)</strong></summary>

SOLSTICE exposes zero tuning knobs (no dataset-specific tuning or statistical regime switches), while documenting its fixed mathematical, numerical-scaling, and engineering constants openly below:

| Component | Rule in SOLSTICE v0.7.3 | Fixed Constants |
| :--- | :--- | :--- |
| Spatial complex | 2D Gabriel-pruned Delaunay (N ≤ 2M) with exact symmetric duplicate-coordinate expansion; 3D tetrahedral Delaunay (N ≤ 60k, Gram flat-3D guard 10⁻⁶); serial-section 3D prism DEC; multi-sample block-diagonal complex; large-N k-NN FV (k = 8 in 2D, 14 in 3D) | `void_cut = max(1.5 r_char, 2.2 h0)`, Gabriel 0.48, cotangent clip [0, 20], floor 0.05, duplicate-edge floor `max(1e-3 h0, 1e-8)` |
| Solver & dyadic ladder | Pure-SciPy heavy-edge pairwise aggregation AMG-PCG with scale-invariant non-zero RHS column normalization (10⁻¹⁵ CPU / 10⁻¹² CUDA; max coarse 2,000, ω = 2/3, maxiter 300); short-scale GPU Jacobi-PCG for λ ≤ 4 h₀ with AMG fallback; dyadic ladder 2ᵐ h₀ up to L_Ω / 4 | tol 10⁻⁴ (5×10⁻⁴ above 500k) |
| Domains & auto-K | Exact Multinomial-conditioned Poisson scores `(X - L p) / sqrt(L_eb)`; exact 2-hop trace (N ≤ 100k, 96 probes above); exact Gram (`G_sp ≤ 2,000`) / float64 dual-Gram (`N < 5,000`) SVD, converged HMT SVD above (`tol = 1e-6`, `max_iter = 16`, warns on cap); deterministic Sobol QMC RFF; BFS depth-parity CV; soft unit-ball lift `U / sqrt(\|U\|² + RMS²)`; median PC kurtosis; deterministic Ward-initialized tied GMM EM (auto-K up to 48) | bio floor 0.04 q75, Wiener z²/(z²+4), r_use ∈ [6, 24], M_pairs ∈ [16, 48], kurtosis scale 36, Ward sub_n = 2,048 |
| Causal CCC | Exact α = 0 OLS FWL projection; exact full-nuisance Harville REML on unprojected targets (m ≤ 384, 11 log-spaced scales); max variance over 95% profile-REML CI (−2 ΔlogL ≤ 3.841); Matérn-1 SPDE–DEC vs. 2× FFT quadrature; 4 h₀ heteroskedastic envelope; matrix-free all-gene ACAT score test; shift-invariant `w_het` (1 open constant cliff) | k_pc = 6, k_ybuf = 32, lams[:5], 10th-percentile ligand background, 1e-6 relative variance floor, 0.10 envelope floor, n_hutch = 24 (16 above 200k), max_dim = 256 (2D) / 64 (3D) |
| SVGs & AnnData I/O | Automatic count resolution (`X`, `layers["counts"]`, `raw.X`, or exact dtype-verified `4 eps` recovery of log1p/linear per-cell normalized counts with dtype-derived `Fraction` multiplier ceiling; binary 0/1 & unverified continuous stay `depth_model="off"` + warning); exact unshrunken Multinomial-NB Pearson residuals + odd `arcsinh` focal scores; 64-bin equal-count depth-quantile hurdle-Poisson Bernoulli profile-MLE `Q0_depth`; linear-residual count Whittle; 192 probes with exact `+2 tr2 / n` probe-mean variance correction | lams[:4], n_probes = 192, 64 depth quantiles, ACAT clip 0.95, 2D max_dim = 512, 3D max_dim = 96 |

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
