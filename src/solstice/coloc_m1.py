"""M1: Exposure-annihilated, transcriptome-partialized specific colocalization.

Computes leave-two-out precision-whitened spatial colocalization scores and
exact B=3 composite REML calibrated p-values. For <= 512 background genes,
uses exact Cholesky P = I - U_ex U_ex^T with exact diag(P W P); above 512
genes, uses matrix-free Block-CG for P = v (v I + A A^T)^{-1} paired with
32 order-invariant canonical-order Rademacher probes for diag(P W P).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from .canonical import acat_combine, bh_fdr, is_raw_integer_counts, recover_exact_counts as _canonical_recover_counts
from .canonical import canonical_cell_order
from .geometry import SpatialComplex


def recover_exact_counts(X: np.ndarray | sp.spmatrix) -> tuple[sp.csr_matrix | None, str]:
    """Low-memory wrapper delegating verified count recovery to solstice.canonical.recover_exact_counts.

    Handles raw integer counts (max >= 2), linear row-scaled counts (CP10k/CPM/median),
    and log1p / log2 / log10 transforms using exact dtype-bounded continued-fraction
    recovery. Probes a 512-row prefix first on large matrices to avoid unnecessary
    copies on continuous, negative, or binary 0/1 inputs.
    """
    N, G = X.shape
    if N == 0 or G == 0:
        return None, "empty"
    if is_raw_integer_counts(X):
        Xc = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.rint(np.asarray(X)).astype(np.float32))
        if Xc.nnz == 0:
            return None, "empty"
        tag = "raw_int" if np.issubdtype(X.dtype, np.integer) else "raw_float_int"
        if Xc.dtype != np.float32:
            Xc = sp.csr_matrix((np.rint(Xc.data).astype(np.float32), Xc.indices.copy(), Xc.indptr.copy()), shape=Xc.shape)
        Xc.eliminate_zeros()
        return Xc, tag
    # Fast prefix guard (512 rows) against negative, non-finite, or binary 0/1 matrices
    n_pr = min(N, 512)
    Xp = X[:n_pr]
    vp = Xp.data if sp.issparse(Xp) else np.asarray(Xp).ravel()
    if vp.size > 0:
        if not np.all(np.isfinite(vp)) or float(np.min(vp)) < 0.0:
            return None, "neg_or_nonfinite"
        vmax_p = float(np.max(vp))
        if vmax_p < 1.0 + 1e-6 and np.all((vp <= 1e-6) | (np.abs(vp - 1.0) <= 1e-6)):
            return None, "binary_or_constant"
    for lb, tag in ((None, "rec_ln"), (2.0, "rec_log2"), (10.0, "rec_log10")):
        if N > n_pr and vp.size > 0:
            cp_r, _ = _canonical_recover_counts(Xp, log_base=lb)
            if cp_r is None:
                continue
        c_rec, info = _canonical_recover_counts(X, log_base=lb)
        if c_rec is not None:
            mode = "rec_lin" if info.get("mode") == "linear" else tag
            return c_rec, mode
    return None, "unrecoverable"


def exposure_annihilator(q: np.ndarray, b: np.ndarray, anchor: int | None = None) -> np.ndarray:
    """Solve (I - 2 diag(q^2) + q q^T) a = b in O(N), stably even for a half-depth outlier."""
    p = int(np.argmax(q)) if anchor is None else int(anchor)
    d = 1.0 - 2.0 * q * q
    # Handle near-uniform q stably (when 2 q_p^2 ~ 1, d_p ~ 0 -> exact 2x2 Schur pivot handles it)
    mask = np.ones(len(q), dtype=bool)
    mask[p] = False
    dm = d[mask]
    qm = q[mask]
    bm = b[mask]
    # Guard against 2-spot degenerate exposure where d_m == 0
    inv_dm = np.where(np.abs(dm) > 1e-14, 1.0 / np.where(np.abs(dm) > 1e-14, dm, 1.0), 0.0)
    M = np.array([[d[p], q[p]], [-q[p], 1.0 + float(np.sum((qm * qm) * inv_dm))]], dtype=np.float64)
    rhs = np.array([b[p], float(np.dot(qm, bm * inv_dm))], dtype=np.float64)
    ap, c = np.linalg.solve(M, rhs)
    a = np.empty_like(q, dtype=np.float64)
    a[p] = ap
    a[mask] = (bm - qm * c) * inv_dm
    return a


def compute_specific_coloc(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    pair_indices: np.ndarray,
    reml_engine,
    fold_ids: np.ndarray,
    W_pure_geo: np.ndarray,
    rank: int = 96,
    scale_mul: float = 1.0,
    max_paracrine_scales: int = 2,
    seed: int = 0,
    recover_counts: bool = True,
    bg_mask: np.ndarray | None = None,
    exposure_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compute matrix-free M1 leave-two-out whitened off-diagonal co-enrichment across scales.

    Returns (spec_score, spec_p_val, spec_q_val, meta) of length len(pair_indices).
    Uses exact G x G Cholesky (<= 512 bg genes), exact N x N dual Cholesky (N <= 5,000), or matrix-free Block-CG (N > 5,000).
    """
    N, G = X.shape
    p_arr = np.asarray(pair_indices, dtype=np.int64)
    n_p = len(p_arr)
    if n_p == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, {"mode": "empty"}

    if recover_counts:
        C_rec, rec_mode = recover_exact_counts(X)
    else:
        C_rec, rec_mode = None, "disabled"
    is_count = C_rec is not None
    Xw = C_rec if is_count else (X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=np.float64))
    is_sp = sp.issparse(Xw)

    if exposure_override is not None:
        e = np.asarray(exposure_override, dtype=np.float64).ravel()
        is_count = True
        rec_mode = f'{rec_mode}+e_override'
    elif is_count:
        e = np.asarray(Xw.sum(axis=1), dtype=np.float64).ravel()
        # Fallback if fewer than 3 spots have positive exposure
        if int(np.count_nonzero(e)) < 3:
            is_count = False
            rec_mode = "degenerate_e"
            Xw = X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=np.float64)
            is_sp = sp.issparse(Xw)
            e = np.ones(N, dtype=np.float64)
    else:
        e = np.ones(N, dtype=np.float64)

    pos_e = e > 0.0
    dof = max(int(np.sum(pos_e)) - 1, 1)
    e_sum = max(float(np.sum(e)), 1e-30)
    d_inv = np.where(pos_e, 1.0 / np.sqrt(np.maximum(e, 1e-30)), 0.0)
    q = np.sqrt(np.maximum(e, 0.0)) / np.sqrt(e_sum)
    # Deterministic row-shuffle-invariant anchor for exposure_annihilator
    q_anchor = int(np.argmax(q))
    if np.allclose(q, q[0], rtol=1e-12, atol=1e-14):
        # Uniform q: use canonical coordinate-order first spot
        q_anchor = int(np.lexsort(tuple(dec.coords[:, d] for d in range(dec.coords.shape[1] - 1, -1, -1)))[0])

    # Exact O(nnz) column norms ||P_q (d * x_j)||
    if is_sp:
        raw_n2 = np.asarray(Xw.power(2).T @ (d_inv * d_inv), dtype=np.float64).ravel()
        col_s = np.asarray(Xw.sum(axis=0), dtype=np.float64).ravel()
        val_n2 = raw_n2 - (col_s * col_s) / e_sum
        Xw_csc = Xw.tocsc()
    else:
        # Chunk over rows when N is large to keep RAM low
        raw_n2 = np.zeros(G, dtype=np.float64)
        qtY = np.zeros(G, dtype=np.float64)
        r_blk = max(1024, min(16384, int(2.5e7 // max(G, 1))))
        for r0 in range(0, N, r_blk):
            r1 = min(N, r0 + r_blk)
            Yb = np.asarray(Xw[r0:r1], dtype=np.float64) * d_inv[r0:r1, None]
            raw_n2 += np.sum(Yb * Yb, axis=0)
            qtY += q[r0:r1] @ Yb
        val_n2 = raw_n2 - qtY * qtY
        Xw_csc = None
    cnorm = np.sqrt(np.where(val_n2 > N * np.finfo(np.float64).eps * np.maximum(raw_n2, 1e-30), val_n2, 0.0))
    valid = cnorm > 0.0
    n_val = int(np.sum(valid))
    if n_val < 3 or N < 8:
        return np.zeros(n_p), np.ones(n_p), np.ones(n_p), {"mode": rec_mode, "skipped": "too_few_valid_genes"}
    inv_cn = np.where(valid, 1.0 / np.maximum(cnorm, 1e-30), 0.0)
    if bg_mask is not None:
        bgm = np.asarray(bg_mask, dtype=bool) & valid
        inv_cn_bg = np.where(bgm, inv_cn, 0.0)
        n_val_bg = int(np.sum(bgm))
        if n_val_bg < 1:
            return np.zeros(n_p), np.ones(n_p), np.ones(n_p), {'mode': rec_mode, 'skipped': 'empty_bg'}
        m_bg = n_val_bg
    else:
        inv_cn_bg = inv_cn
        n_val_bg = n_val
        m_bg = n_val - 2
    v = float(scale_mul) * (1.0 + (m_bg - 1.0) / float(dof))  # unit='field'

    # Unique endpoint unit residuals R_ep (N, n_u)
    u_genes, inv_map = np.unique(p_arr, return_inverse=True)
    pi, pj = inv_map.reshape(-1, 2).T
    if is_sp:
        M_ep = Xw_csc[:, u_genes].toarray().astype(np.float64)
        del Xw_csc
    else:
        M_ep = np.asarray(Xw[:, u_genes], dtype=np.float64)
    M_ep *= d_inv[:, None]
    M_ep -= np.outer(q, q @ M_ep)
    R_ep = M_ep * inv_cn[u_genes][None, :]
    del M_ep

    # Exact zero-rank-truncation P = v * (v I + A A^T)^{-1}:
    # - When n_val_bg <= 512 (STARmap, BaristaSeq, osmFISH, SeqFISH, Xenium): exact G_bg x G_bg Cholesky
    #   P = I - U_ex U_ex^T (1e-15 exact diag(P W P), zero CG iterations, zero probe variance).
    # - When n_val_bg > 512 (full-transcriptome Visium / 100k sparse): exact matrix-free Block-CG
    #   (1e-7 relative residual, zero rank truncation) + 32 canonical-order Rademacher probes for diag(P W P).
    inv_cn_bg2 = inv_cn_bg * inv_cn_bg
    use_exact_gram = (n_val_bg <= 512)
    use_exact_dual_n = (not use_exact_gram) and (N <= 5_000)
    U_ex = None
    P_ex = None
    Z_pr = None
    Q_pr = None
    if use_exact_gram:
        bg_cols = np.flatnonzero(inv_cn_bg > 0.0)
        if is_sp:
            A_bg = Xw[:, bg_cols].toarray().astype(np.float64)
        else:
            A_bg = np.asarray(Xw[:, bg_cols], dtype=np.float64).copy()
        A_bg *= d_inv[:, None]
        A_bg -= np.outer(q, q @ A_bg)
        A_bg *= inv_cn_bg[bg_cols][None, :]
        G_m = A_bg.T @ A_bg
        G_m = 0.5 * (G_m + G_m.T)
        G_m[np.diag_indices_from(G_m)] += v
        L_g = np.linalg.cholesky(G_m)
        from scipy.linalg import solve_triangular as _st_m1
        U_ex = _st_m1(L_g, A_bg.T, lower=True, check_finite=False).T  # (N, n_val_bg)
        del A_bg, G_m, L_g

        def apply_P(B_in: np.ndarray, tol_cg: float = 1e-7, max_it: int = 80) -> np.ndarray:
            B2 = B_in[:, None] if B_in.ndim == 1 else np.asarray(B_in, dtype=np.float64)
            out_P = B2 - U_ex @ (U_ex.T @ B2)
            return out_P[:, 0] if B_in.ndim == 1 else out_P
    elif use_exact_dual_n:
        # Exact N x N Cholesky P = v * (v I + A A^T)^{-1} for Visium / STARmap (N <= 5,000, G > 512):
        # Exact contact-scale apply_P and diag(P W P); pays off on larger pair lists (~200 pairs) vs Block-CG.
        if is_sp:
            X_sc = (sp.diags(d_inv) @ Xw) @ sp.diags(inv_cn_bg)
            G_raw = (X_sc @ X_sc.T).toarray().astype(np.float64, copy=False)
            del X_sc
            gq = G_raw @ q
            qgq = float(q @ gq)
            K_nn = G_raw - np.outer(gq, q) - np.outer(q, gq) + qgq * np.outer(q, q)
            del G_raw
        else:
            K_nn = np.zeros((N, N), dtype=np.float64)
            c_blk_n = max(256, min(2048, int(2.5e7 // max(N, 1))))
            for g0 in range(0, G, c_blk_n):
                g1 = min(G, g0 + c_blk_n)
                Ab = np.asarray(Xw[:, g0:g1], dtype=np.float64) * d_inv[:, None]
                Ab -= np.outer(q, q @ Ab)
                Ab *= inv_cn_bg[g0:g1][None, :]
                K_nn += Ab @ Ab.T
        K_nn = 0.5 * (K_nn + K_nn.T)
        K_nn[np.diag_indices_from(K_nn)] += v
        from scipy.linalg import cho_factor as _cf_m1, cho_solve as _cs_m1
        P_ex = v * _cs_m1(_cf_m1(K_nn, lower=True, check_finite=False), np.eye(N, dtype=np.float64), check_finite=False)
        del K_nn

        def apply_P(B_in: np.ndarray, tol_cg: float = 1e-7, max_it: int = 80) -> np.ndarray:
            B2 = B_in[:, None] if B_in.ndim == 1 else np.asarray(B_in, dtype=np.float64)
            out_P = P_ex @ B2
            return out_P[:, 0] if B_in.ndim == 1 else out_P

        # 32 canonical-order probes for paracrine scales si >= 1 (exact 1e-15 contact diag at si=0!)
        n_probes = 32
        ord_pr = canonical_cell_order(dec.coords, dec.sample_codes)
        rng_pr = np.random.default_rng(int(seed) + 271828)
        Z_ord = rng_pr.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(N, n_probes))
        Z_pr = np.empty_like(Z_ord)
        Z_pr[ord_pr] = Z_ord
        del Z_ord
        Q_pr = P_ex @ Z_pr
    else:
        if is_sp:
            def apply_AAt(Z: np.ndarray) -> np.ndarray:
                Uc = Z - np.outer(q, q @ Z)
                Zt = np.asarray(Xw.T @ (Uc * d_inv[:, None]), dtype=np.float64) * inv_cn_bg2[:, None]
                Y_out = np.asarray(Xw @ Zt, dtype=np.float64) * d_inv[:, None]
                return Y_out - np.outer(q, q @ Y_out)
        else:
            r_blk_cg = max(1024, min(16384, int(2.5e7 // max(G, 1))))
            def apply_AAt(Z: np.ndarray) -> np.ndarray:
                Uc = Z - np.outer(q, q @ Z)
                Zt = np.zeros((G, Z.shape[1]), dtype=np.float64)
                for r0 in range(0, N, r_blk_cg):
                    r1 = min(N, r0 + r_blk_cg)
                    Zt += np.asarray(Xw[r0:r1], dtype=np.float64).T @ (Uc[r0:r1] * d_inv[r0:r1, None])
                Zt *= inv_cn_bg2[:, None]
                Y_out = np.empty((N, Z.shape[1]), dtype=np.float64)
                for r0 in range(0, N, r_blk_cg):
                    r1 = min(N, r0 + r_blk_cg)
                    Y_out[r0:r1] = (np.asarray(Xw[r0:r1], dtype=np.float64) @ Zt) * d_inv[r0:r1, None]
                return Y_out - np.outer(q, q @ Y_out)

        def apply_P(B_in: np.ndarray, tol_cg: float = 1e-7, max_it: int = 80) -> np.ndarray:
            """Exact matrix-free P @ B = v * (v I + A A^T)^{-1} B via chunked vectorized Conjugate Gradient."""
            B2 = B_in[:, None] if B_in.ndim == 1 else np.asarray(B_in, dtype=np.float64)
            out_P = np.empty_like(B2, dtype=np.float64)
            c_blk = max(16, min(64, int(4.0e6 // max(N, 1))))
            for c0 in range(0, B2.shape[1], c_blk):
                c1 = min(B2.shape[1], c0 + c_blk)
                Bc = B2[:, c0:c1]
                qtB = q @ Bc
                B_perp = Bc - np.outer(q, qtB)
                bn = np.maximum(np.sqrt(np.sum(B_perp * B_perp, axis=0)), 1e-30)
                Xc = np.zeros_like(B_perp)
                Rc = B_perp.copy()
                Pc = Rc.copy()
                rs_old = np.sum(Rc * Rc, axis=0)
                converged = False
                for _ in range(max_it):
                    if float(np.max(np.sqrt(rs_old) / bn)) < tol_cg:
                        converged = True
                        break
                    AP = v * Pc + apply_AAt(Pc)
                    al = rs_old / np.maximum(np.sum(Pc * AP, axis=0), 1e-30)
                    Xc += Pc * al[None, :]
                    Rc -= AP * al[None, :]
                    rs_new = np.sum(Rc * Rc, axis=0)
                    Pc = Rc + Pc * (rs_new / np.maximum(rs_old, 1e-30))[None, :]
                    rs_old = rs_new
                if not converged and float(np.max(np.sqrt(rs_old) / bn)) >= tol_cg:
                    import warnings as _w_cg
                    _w_cg.warn(
                        f"coloc_m1 Block-CG did not reach tol={tol_cg} in {max_it} steps "
                        f"(max_rel_res={float(np.max(np.sqrt(rs_old) / bn)):.2e})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                out_P[:, c0:c1] = v * Xc + np.outer(q, qtB)
            return out_P[:, 0] if B_in.ndim == 1 else out_P

        n_probes = 32
        ord_pr = canonical_cell_order(dec.coords, dec.sample_codes)
        rng_pr = np.random.default_rng(int(seed) + 271828)
        Z_ord = rng_pr.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(N, n_probes))
        Z_pr = np.empty_like(Z_ord)
        Z_pr[ord_pr] = Z_ord
        del Z_ord
        Q_pr = apply_P(Z_pr, tol_cg=1e-4)

    Q_ep = apply_P(R_ep)  # exact P @ R_ep (N, n_u)

    # Multi-scale exact-symmetric zero-diagonal spatial operators
    K0 = (0.5 * (dec.G0 + dec.G0.T)).tocsr()
    sqM = np.sqrt(np.maximum(dec.M_diag, 1e-30))
    isqM = 1.0 / sqM
    tol_res = 1e-3 if N >= 20_000 else 1e-4

    def make_cf_res(lam: float):
        def op(X_in: np.ndarray) -> np.ndarray:
            X2 = X_in[:, None] if X_in.ndim == 1 else X_in
            out = np.zeros_like(X2, dtype=np.float64)
            for c0 in range(0, X2.shape[1], 24):
                Xc = X2[:, c0 : c0 + 24]
                for fk in range(3):
                    mk = fold_ids == fk
                    if np.any(mk):
                        U = dec.solve_resolvent(np.where(mk[:, None], 0.0, Xc * isqM[:, None]), lam, tol=tol_res)
                        out[mk, c0 : c0 + 24] = sqM[mk, None] * U[mk]
            return 1.5 * out
        return op

    op_list = [lambda X_in: np.asarray(K0 @ X_in, dtype=np.float64)]
    for si in range(1, min(1 + max_paracrine_scales, len(dec.lams))):
        op_list.append(make_cf_res(float(dec.lams[si])))

    d1 = 1.0 + np.asarray(dec.G0.sum(axis=0), dtype=np.float64).ravel()
    isq_d1 = 1.0 / np.sqrt(np.maximum(d1, 1e-12))
    if np.allclose(q, q[0], rtol=1e-12, atol=1e-14):
        W_coloc = W_pure_geo
    else:
        W_coloc = np.hstack([W_pure_geo, q[:, None]])
    reml_engine._w_fact_cache.clear()
    ep_sd = np.std(R_ep, axis=0)
    R_ep_n = np.where(ep_sd[None, :] > 1e-12, R_ep / np.maximum(ep_sd[None, :], 1e-12), 0.0)
    n_s = len(op_list)
    p_scales = np.ones((n_p, n_s), dtype=np.float64)
    pred_scales = np.zeros((n_p, n_s), dtype=np.float64)
    p_chunk = max(16, min(64, int(1.0e7 // max(N, 1))))

    for si, K_fn in enumerate(op_list):
        a_off = exposure_annihilator(q, K_fn(q[:, None]).ravel(), anchor=q_anchor)
        c_off = 2.0 * q * a_off

        def W_op(X_in: np.ndarray) -> np.ndarray:
            X2 = X_in[:, None] if X_in.ndim == 1 else X_in
            return K_fn(X2) + c_off[:, None] * X2 - np.outer(a_off, q @ X2) - np.outer(q, a_off @ X2)

        if use_exact_gram:
            # Exact diag((I - U_ex U_ex^T) W (I - U_ex U_ex^T)) with diag(W) = 0 -> 1e-15 zero-noise!
            r_ex = U_ex.shape[1]
            diag_base = np.zeros(N, dtype=np.float64)
            UtB = np.empty((r_ex, r_ex), dtype=np.float64)
            for c0 in range(0, r_ex, 24):
                c1 = min(r_ex, c0 + 24)
                WUc = W_op(U_ex[:, c0:c1])
                diag_base -= 2.0 * np.sum(U_ex[:, c0:c1] * WUc, axis=1)
                UtB[:, c0:c1] = U_ex.T @ WUc
            for c0 in range(0, r_ex, 24):
                c1 = min(r_ex, c0 + 24)
                diag_base += np.sum(U_ex[:, c0:c1] * (U_ex @ UtB[c0:c1, :].T), axis=1)
            del UtB
        elif use_exact_dual_n and si == 0:
            # Exact 1e-15 contact diag(P W P) via one sparse-dense K0 @ P_ex!
            diag_base = np.einsum("ij,ji->i", P_ex, W_op(P_ex))
        else:
            # Order-invariant Hutchinson diag(P W P) reusing cached Q_pr across paracrine scales (32 probes; exact diag at si=0 for N<=5k)
            PWQ_pr = apply_P(W_op(Q_pr), tol_cg=1e-4)
            diag_base = np.mean(Z_pr * PWQ_pr, axis=1)
            del PWQ_pr

        Zq_ep = apply_P(W_op(Q_ep))  # exact P W P R_ep (N, n_u)

        for k0 in range(0, n_p, p_chunk):
            k1 = min(n_p, k0 + p_chunk)
            nc = k1 - k0
            Lc = np.zeros((N, nc), dtype=np.float64)
            Rc = np.zeros((N, nc), dtype=np.float64)
            sc_c = np.zeros(nc, dtype=np.float64)
            for off, k in enumerate(range(k0, k1)):
                i, j = int(pi[k]), int(pj[k])
                if i == j or not (valid[u_genes[i]] and valid[u_genes[j]]):
                    continue
                Y = R_ep[:, [i, j]]
                Q = Q_ep[:, [i, j]]
                Zq = Zq_ep[:, [i, j]]
                # Only downdate endpoints actually present in background A_bg (honors bg_mask cleanly!)
                bg_loc = [c_idx for c_idx, g_idx in ((0, u_genes[i]), (1, u_genes[j])) if inv_cn_bg[g_idx] > 0.0]
                if len(bg_loc) == 0:
                    diag_del = diag_base
                    raw = Zq
                else:
                    Y_b = Y[:, bg_loc]
                    Q_b = Q[:, bg_loc]
                    Zq_b = Zq[:, bg_loc]
                    nb = len(bg_loc)
                    Sb = v * np.eye(nb) - Y_b.T @ Q_b
                    Sb = 0.5 * (Sb + Sb.T)
                    evb, evecb = np.linalg.eigh(Sb)
                    Mb = (evecb * (1.0 / np.maximum(evb, 1e-4 * v))[None, :]) @ evecb.T
                    Vb = Q_b @ Mb
                    Cb = 0.5 * (Y_b.T @ Zq_b + Zq_b.T @ Y_b)
                    diag_del = diag_base + np.sum(Vb * (2.0 * Zq_b + Vb @ Cb), axis=1)
                    gb = Mb @ (Q_b.T @ Y)
                    raw = Zq + Zq_b @ gb + Vb @ (Y_b.T @ Zq + Cb @ gb)
                ak = exposure_annihilator(q, -diag_del * q, anchor=q_anchor)
                bk = 2.0 * q * ak - diag_del
                Bk = raw + bk[:, None] * Y - np.outer(q, ak @ Y) - np.outer(ak, q @ Y)
                lk, rk = Bk[:, 0], Bk[:, 1]
                Lc[:, off] = lk
                Rc[:, off] = rk
                sc = 0.5 * (float(np.dot(lk, Y[:, 1])) + float(np.dot(rk, Y[:, 0])))
                sc_c[off] = sc
                rms = np.sqrt(max(float(np.dot(lk, lk) * np.dot(rk, rk)), 1e-30))
                pred_scales[k, si] = sc / rms

            # Fast EHW + 1-hop baseline (gives exact monotone p in [0.5, 1) for sc <= 0 and lower bound for sc > 0)
            p_i_sl = pi[k0:k1]
            p_j_sl = pj[k0:k1]
            S1 = Lc * R_ep[:, p_j_sl]
            S2m = Rc * R_ep[:, p_i_sl]
            v_hw = np.maximum(np.sum(S1 * S1, axis=0), np.sum(S2m * S2m, axis=0))
            S1w = S1 * isq_d1[:, None]
            AS1 = S1w + dec.G0 @ S1w
            S2w = S2m * isq_d1[:, None]
            AS2 = S2w + dec.G0 @ S2w
            v_1h = np.maximum(np.sum(AS1 * AS1, axis=0), np.sum(AS2 * AS2, axis=0))
            v_lb = np.maximum.reduce([v_hw, v_1h, np.full(nc, 1e-30)])
            p_lb = norm.sf(sc_c / np.sqrt(v_lb))
            p_scales[k0:k1, si] = p_lb

            # Refine ALL positive-score pairs with exact B=3 composite REML (no screening threshold inversion!)
            for off in range(nc):
                if sc_c[off] <= 0.0:
                    continue
                k = k0 + off
                i, j = int(pi[k]), int(pj[k])
                lk, rk = Lc[:, off], Rc[:, off]
                nl, nr = float(np.std(lk)), float(np.std(rk))
                if nl <= 1e-12 or nr <= 1e-12:
                    continue
                _, _, pp1, _ = reml_engine.test_batch(
                    lk / nl, R_ep_n[:, j : j + 1], W_reml=W_coloc, include_z_in_reml=True,
                )
                _, _, pp2, _ = reml_engine.test_batch(
                    rk / nr, R_ep_n[:, i : i + 1], W_reml=W_coloc, include_z_in_reml=True,
                )
                p_scales[k, si] = max(float(p_lb[off]), float(pp1[0]), float(pp2[0]))

        del Zq_ep

    reml_engine._w_fact_cache.clear()
    with np.errstate(divide="ignore", invalid="ignore"):
        p_comb = np.array([float(acat_combine(np.clip(p_scales[k], 1e-300, 0.99))) for k in range(n_p)], dtype=np.float64)
    q_comb = bh_fdr(p_comb)
    pred_best = np.max(pred_scales, axis=1)
    return pred_best, p_comb, q_comb, {"mode": rec_mode, "rank": n_val_bg, "v": v, "n_scales": n_s, "is_count": is_count}
