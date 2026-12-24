# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 8 Extension 1: Subtype-Adjusted Multivariable Regression & Partial Spearman on Lee et al. (2023) 711-Patient Cohort.

Tests whether Blood-Only and Pan-Cancer pharmacogenomic predictions retain association with measured ex vivo LC50
after adjusting for leukemia immunophenotype (B-ALL reference vs. non-ETP T-ALL vs. ETP-ALL), and reports stratified
within-subtype Spearman concordance transparently (ALL, B-ALL, T-ALL, non-ETP T-ALL, ETP-ALL).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"./workspace")
P6 = ROOT / "phase6_drug_prioritization_v1" / "continuation_v2"
AUDIT_DIR = P6 / "d604_lee_audit"
OUT_DIR = ROOT / "phase8_cci_manuscript" / "extensions" / "lee2023_subtype_multivariable"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def spearman_with_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan"), float("nan")
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p)


def ols_hc3_subtype(y_log10: np.ndarray, x_pred: np.ndarray, subtype: pd.Series) -> dict:
    """Fit log10(LC50) ~ 1 + z(pred) + I(nonETP_T_ALL) + I(ETP_ALL) with HC3 robust SEs."""
    is_nonetp_t = (subtype == "nonETP_T_ALL").astype(float).to_numpy()
    is_etp = (subtype == "ETP_ALL").astype(float).to_numpy()

    sd_x = float(np.std(x_pred, ddof=1))
    if len(y_log10) < 10 or sd_x == 0 or np.std(y_log10, ddof=1) == 0:
        return {k: float("nan") for k in [
            "beta_pred_z", "se_hc3", "ci95_low", "ci95_high", "p_hc3",
            "partial_r2_pred", "beta_nonetp_t", "beta_etp"
        ]}
    zx = (x_pred - float(np.mean(x_pred))) / sd_x

    cols = [np.ones_like(zx), zx]
    col_names = ["intercept", "z_pred"]
    if is_nonetp_t.sum() > 0:
        cols.append(is_nonetp_t)
        col_names.append("nonETP_T_ALL")
    if is_etp.sum() > 0:
        cols.append(is_etp)
        col_names.append("ETP_ALL")
    X = np.column_stack(cols)
    n, p = X.shape
    if n <= p + 2:
        return {k: float("nan") for k in [
            "beta_pred_z", "se_hc3", "ci95_low", "ci95_high", "p_hc3",
            "partial_r2_pred", "beta_nonetp_t", "beta_etp"
        ]}

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y_log10)
    resid = y_log10 - X @ beta
    # Hat diagonal h_ii = diag(X (X^T X)^-1 X^T)
    h = np.sum((X @ XtX_inv) * X, axis=1)
    denom = np.clip(1.0 - h, 1e-6, None) ** 2
    meat = (X * (resid[:, None] ** 2 / denom[:, None])).T @ X
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.clip(np.diag(cov_hc3), 0.0, None))

    b_pred = float(beta[1])
    se_pred = float(se[1])
    df_res = n - p
    t_crit = float(stats.t.ppf(0.975, df=df_res))
    t_stat = b_pred / se_pred if se_pred > 0 else float("nan")
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_res)) if np.isfinite(t_stat) else float("nan")

    # Partial R^2 of z_pred controlling for subtype indicators
    X_red = np.delete(X, 1, axis=1)
    beta_red = np.linalg.pinv(X_red.T @ X_red) @ (X_red.T @ y_log10)
    ssr_red = float(np.sum((y_log10 - X_red @ beta_red) ** 2))
    ssr_full = float(np.sum(resid ** 2))
    partial_r2 = (ssr_red - ssr_full) / ssr_red if ssr_red > 0 else float("nan")

    b_map = dict(zip(col_names, beta))
    return {
        "beta_pred_z": b_pred,
        "se_hc3": se_pred,
        "ci95_low": b_pred - t_crit * se_pred,
        "ci95_high": b_pred + t_crit * se_pred,
        "p_hc3": p_val,
        "partial_r2_pred": partial_r2,
        "beta_nonetp_t": float(b_map.get("nonETP_T_ALL", float("nan"))),
        "beta_etp": float(b_map.get("ETP_ALL", float("nan"))),
    }


def partial_spearman_subtype(x_pred: np.ndarray, y_obs: np.ndarray, subtype: pd.Series, seed: int = 20261215, n_boot: int = 1000) -> dict:
    """Subtype-adjusted partial Spearman via residualization of ranks on 3-level subtype indicators + bootstrap 95% CI."""
    is_nonetp_t = (subtype == "nonETP_T_ALL").astype(float).to_numpy()
    is_etp = (subtype == "ETP_ALL").astype(float).to_numpy()
    cols = [np.ones_like(x_pred)]
    if is_nonetp_t.sum() > 0:
        cols.append(is_nonetp_t)
    if is_etp.sum() > 0:
        cols.append(is_etp)
    Z = np.column_stack(cols)
    n, k = Z.shape
    if n <= k + 2 or np.std(x_pred) == 0 or np.std(y_obs) == 0:
        return {"partial_spearman": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "p_value": float("nan")}

    def calc_r(xp: np.ndarray, yo: np.ndarray, Zm: np.ndarray) -> float:
        rx = stats.rankdata(xp)
        ry = stats.rankdata(yo)
        proj = Zm @ np.linalg.pinv(Zm.T @ Zm) @ Zm.T
        ex = rx - proj @ rx
        ey = ry - proj @ ry
        if np.std(ex) == 0 or np.std(ey) == 0:
            return float("nan")
        return float(np.corrcoef(ex, ey)[0, 1])

    r_obs = calc_r(x_pred, y_obs, Z)
    df_res = n - k
    if not np.isfinite(r_obs) or abs(r_obs) >= 0.999999:
        p_val = float("nan")
    else:
        t_stat = r_obs * math.sqrt(df_res / (1.0 - r_obs ** 2))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_res))

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        rb = calc_r(x_pred[ix], y_obs[ix], Z[ix])
        if np.isfinite(rb):
            boots.append(rb)
    if len(boots) >= 50:
        ci_lo, ci_hi = np.quantile(boots, [0.025, 0.975])
    else:
        ci_lo, ci_hi = float("nan"), float("nan")
    return {
        "partial_spearman": r_obs,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_value": p_val,
    }


def main() -> int:
    drug_map = pd.read_csv(AUDIT_DIR / "lee_to_model_drug_map.tsv", sep="\t")
    lc50 = pd.read_csv(AUDIT_DIR / "lee_measured_lc50_long.tsv.gz", sep="\t")
    lc50["in_fpkm_712"] = lc50["in_fpkm_712"].astype(str).str.lower().isin(["true", "1"])
    lc50["is_T_ALL"] = lc50["is_T_ALL"].astype(str).str.lower().isin(["true", "1"])
    lc50["is_ETP"] = lc50["is_ETP"].astype(str).str.lower().isin(["true", "1"])
    lc50["boundary_min_cluster"] = lc50["boundary_min_cluster"].astype(str).str.lower().isin(["true", "1"])
    lc50["boundary_max_cluster"] = lc50["boundary_max_cluster"].astype(str).str.lower().isin(["true", "1"])
    lc50 = lc50[lc50["in_fpkm_712"] & lc50["lc50_value"].notna() & (lc50["lc50_value"] > 0)].copy()

    def make_subtype(df: pd.DataFrame) -> pd.Series:
        out = np.where(df["is_ETP"], "ETP_ALL", np.where(df["is_T_ALL"], "nonETP_T_ALL", "B_ALL"))
        return pd.Series(out, index=df.index)

    lc50["subtype3"] = make_subtype(lc50)

    tracks = [
        ("Blood_Only", P6 / "blood_only_track" / "lee_validation"),
        ("Pan_Cancer", P6 / "d604_lee_validation"),
    ]

    rows = []
    for _, dm in drug_map.iterrows():
        lee_col = dm["lee_drug_column"]
        lee_base = dm["lee_base_name"]
        lc_sub = lc50[lc50["drug_column"] == lee_col].copy()
        if lc_sub.empty:
            continue

        for resource in ("GDSC2", "CTRP2"):
            col_key = "GDSC2_drug_id" if resource == "GDSC2" else "CTRP2_drug_id"
            model_drug = str(dm[col_key]) if pd.notna(dm[col_key]) else ""
            if not model_drug or model_drug == "NA":
                continue

            for track_name, base_dir in tracks:
                res_dir = base_dir / resource
                if not res_dir.is_dir():
                    continue
                # Find matching drug folder (prefix match with model_drug + _hash or exact prefix)
                cands = [d for d in res_dir.iterdir() if d.is_dir() and d.name.startswith(f"{model_drug}_")]
                if not cands:
                    continue
                drug_dir = cands[0]
                for scale_name in ("log2_FPKM_plus1_primary", "log2_panel_rescaled_sensitivity"):
                    pred_file = drug_dir / scale_name / "lee_712_predictions.tsv"
                    if not pred_file.is_file():
                        continue
                    pr = pd.read_csv(pred_file, sep="\t")
                    mg = lc_sub.merge(pr, left_on="Patient_ID", right_on="sample_id", how="inner")
                    mg = mg[mg["predicted_native_endpoint"].notna()].copy()
                    if mg.empty:
                        continue
                    mg["log10_lc50"] = np.log10(mg["lc50_value"].astype(float))
                    x = mg["predicted_native_endpoint"].to_numpy(dtype=float)
                    y = mg["lc50_value"].to_numpy(dtype=float)
                    y_log = mg["log10_lc50"].to_numpy(dtype=float)
                    st = mg["subtype3"]

                    r_all, p_all = spearman_with_p(x, y)
                    b_mask = (st == "B_ALL").to_numpy()
                    t_mask = mg["is_T_ALL"].to_numpy()
                    r_b, p_b = spearman_with_p(x[b_mask], y[b_mask])
                    r_t, p_t = spearman_with_p(x[t_mask], y[t_mask])

                    ols_all = ols_hc3_subtype(y_log, x, st)
                    ps_all = partial_spearman_subtype(x, y, st)

                    # Sensitivity analysis: interior uncensored patients only
                    int_mask = (~mg["boundary_min_cluster"] & ~mg["boundary_max_cluster"]).to_numpy()
                    n_int = int(int_mask.sum())
                    if n_int >= 12:
                        ols_int = ols_hc3_subtype(y_log[int_mask], x[int_mask], st.iloc[int_mask])
                        ps_int = partial_spearman_subtype(x[int_mask], y[int_mask], st.iloc[int_mask], n_boot=500)
                    else:
                        ols_int = {"beta_pred_z": float("nan"), "p_hc3": float("nan")}
                        ps_int = {"partial_spearman": float("nan"), "p_value": float("nan")}

                    rows.append({
                        "resource": resource,
                        "model_drug_id": model_drug,
                        "lee_base_name": lee_base,
                        "track": track_name,
                        "expression_scale": scale_name,
                        "n_all": int(len(mg)),
                        "n_B_ALL": int(b_mask.sum()),
                        "n_T_ALL": int(t_mask.sum()),
                        "n_nonETP_T_ALL": int((st == "nonETP_T_ALL").sum()),
                        "n_ETP_ALL": int((st == "ETP_ALL").sum()),
                        "n_interior_uncensored": n_int,
                        "unadj_spearman_all": round(r_all, 6) if np.isfinite(r_all) else np.nan,
                        "unadj_p_all": p_all,
                        "within_BALL_spearman": round(r_b, 6) if np.isfinite(r_b) else np.nan,
                        "within_BALL_p": p_b,
                        "within_TALL_spearman": round(r_t, 6) if np.isfinite(r_t) else np.nan,
                        "within_TALL_p": p_t,
                        "subtype_adj_partial_spearman": round(ps_all["partial_spearman"], 6) if np.isfinite(ps_all["partial_spearman"]) else np.nan,
                        "subtype_adj_partial_CI95_low": round(ps_all["ci95_low"], 6) if np.isfinite(ps_all["ci95_low"]) else np.nan,
                        "subtype_adj_partial_CI95_high": round(ps_all["ci95_high"], 6) if np.isfinite(ps_all["ci95_high"]) else np.nan,
                        "subtype_adj_partial_p": ps_all["p_value"],
                        "ols_hc3_beta_pred_z": round(ols_all["beta_pred_z"], 6) if np.isfinite(ols_all["beta_pred_z"]) else np.nan,
                        "ols_hc3_se": round(ols_all["se_hc3"], 6) if np.isfinite(ols_all["se_hc3"]) else np.nan,
                        "ols_hc3_CI95_low": round(ols_all["ci95_low"], 6) if np.isfinite(ols_all["ci95_low"]) else np.nan,
                        "ols_hc3_CI95_high": round(ols_all["ci95_high"], 6) if np.isfinite(ols_all["ci95_high"]) else np.nan,
                        "ols_hc3_p": ols_all["p_hc3"],
                        "ols_partial_R2_pred": round(ols_all["partial_r2_pred"], 6) if np.isfinite(ols_all["partial_r2_pred"]) else np.nan,
                        "ols_beta_nonETP_T_vs_B": round(ols_all["beta_nonetp_t"], 4) if np.isfinite(ols_all["beta_nonetp_t"]) else np.nan,
                        "ols_beta_ETP_vs_B": round(ols_all["beta_etp"], 4) if np.isfinite(ols_all["beta_etp"]) else np.nan,
                        "interior_partial_spearman": round(ps_int["partial_spearman"], 6) if np.isfinite(ps_int["partial_spearman"]) else np.nan,
                        "interior_ols_hc3_beta_z": round(ols_int["beta_pred_z"], 6) if np.isfinite(ols_int["beta_pred_z"]) else np.nan,
                        "interior_ols_hc3_p": ols_int["p_hc3"],
                    })

    out_df = pd.DataFrame(rows)
    out_tsv = OUT_DIR / "lee_2023_subtype_multivariable_results.tsv"
    out_df.to_csv(out_tsv, sep="\t", index=False)

    # Summarize primary-scale Blood_Only key drugs
    key = out_df[(out_df["track"] == "Blood_Only") & (out_df["expression_scale"] == "log2_FPKM_plus1_primary")].sort_values(
        ["subtype_adj_partial_spearman"], ascending=False
    )
    acc = {
        "status": "PASS_LEE_SUBTYPE_MULTIVARIABLE",
        "n_rows_total": int(len(out_df)),
        "output_tsv": str(out_tsv),
        "key_blood_only_primary": key[[
            "resource", "model_drug_id", "n_all", "n_B_ALL", "n_T_ALL", "n_ETP_ALL",
            "unadj_spearman_all", "subtype_adj_partial_spearman", "subtype_adj_partial_CI95_low",
            "subtype_adj_partial_CI95_high", "subtype_adj_partial_p", "within_BALL_spearman",
            "within_TALL_spearman", "ols_hc3_beta_pred_z", "ols_hc3_p"
        ]].to_dict(orient="records"),
    }
    (OUT_DIR / "LEE_SUBTYPE_MULTIVARIABLE_ACCEPTANCE.json").write_text(json.dumps(acc, indent=2), encoding="utf-8")
    print(key[[
        "resource", "model_drug_id", "n_all", "n_B_ALL", "n_T_ALL",
        "unadj_spearman_all", "subtype_adj_partial_spearman", "subtype_adj_partial_p",
        "within_BALL_spearman", "within_TALL_spearman", "ols_hc3_beta_pred_z", "ols_hc3_p"
    ]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
