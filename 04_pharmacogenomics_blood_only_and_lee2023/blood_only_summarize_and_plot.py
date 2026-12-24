# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Blood-Only Track Summarizer, Dual-Track Intersection & Publication Figures (v2).

Reads strictly from:
  - continuation_v2/delivery/tables/candidate_evidence_v2.tsv (Pan-Cancer baseline, read-only)
  - continuation_v2/d604_lee_validation/{GDSC2,CTRP2}/lee_external_validation_*.tsv (Pan-Cancer Lee baseline)
  - continuation_v2/blood_only_track/{GDSC2,CTRP2_matrix_v1}/drugs/*/ (Blood-Only CV, Case, Stability)
  - continuation_v2/blood_only_track/{GDSC2,CTRP2_matrix_v1}/domain/ (Blood-Only applicability domain)
  - continuation_v2/blood_only_track/lee_validation/{GDSC2,CTRP2}/lee_blood_only_validation_*.tsv
  - continuation_v2/blood_only_track/BLOOD_MATRIX_EQUIV_RECEIPT.json

Outputs strictly under continuation_v2/blood_only_track/:
  - tables/blood_only_full_results_v2.tsv
  - tables/dual_track_intersection_v2.tsv
  - tables/lee_2023_pancancer_vs_bloodonly_comparison_v2.tsv
  - figures/fig_bo1_cv_confounding_and_blood_domain.{png,pdf}
  - figures/fig_bo2_lee2023_pancancer_vs_bloodonly.{png,pdf}
  - figures/fig_bo3_dual_track_intersection_matrix.{png,pdf}
  - BLOOD_ONLY_DUAL_TRACK_REPORT_CN.md
  - BLOOD_ONLY_ACCEPTANCE_v2.json
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(r"./workspace\phase6_drug_prioritization_v1")
CONT = ROOT / "continuation_v2"
TRACK = CONT / "blood_only_track"
TABLES = TRACK / "tables"
FIGDIR = TRACK / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGDIR.mkdir(parents=True, exist_ok=True)


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_float(x) -> float:
    if x is None or x == "" or (isinstance(x, float) and math.isnan(x)):
        return float("nan")
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def safe_bool(x) -> bool | None:
    if x is None or x == "":
        return None
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def unwrap_scalar(v):
    if isinstance(v, list):
        return v[0] if len(v) > 0 else None
    return v


def read_json_clean(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8-sig"))


def load_domain_summary() -> list[dict]:
    pan_ev = pd.read_csv(CONT / "delivery/tables/candidate_evidence_v2.tsv", sep="\t", dtype=str, keep_default_na=False)
    rows = []
    for res_name, sub in [("GDSC2", "GDSC2"), ("CTRP2", "CTRP2_matrix_v1")]:
        pan_sub = pan_ev[pan_ev["resource"] == res_name].iloc[0]
        pan_before = safe_float(pan_sub["domain_case_nn_pct_before_eb"])
        pan_after = safe_float(pan_sub["domain_case_nn_pct_after_eb"])
        pan_flag = str(pan_sub["domain_shift_flag"]).strip().lower() == "true"

        bo_dom = TRACK / sub / "domain"
        bo_bef = pd.read_csv(bo_dom / "before_correction_target_neighbours.tsv", sep="\t")
        bo_aft = pd.read_csv(bo_dom / "after_correction_target_neighbours.tsv", sep="\t")
        bo_stat = read_json_clean(bo_dom / "DOMAIN_STATUS.json")

        hb = bo_bef[bo_bef["sample_id"].str.startswith("SCH_ETP_01")].iloc[0]
        ha = bo_aft[bo_aft["sample_id"].str.startswith("SCH_ETP_01")].iloc[0]
        rows.append({
            "resource": res_name,
            "pan_before_eb_pct": pan_before,
            "pan_after_eb_pct": pan_after,
            "pan_out95": pan_flag,
            "blood_n_train": int(bo_stat["n_blood_training"]),
            "blood_n_groups": int(bo_stat["n_blood_groups"]),
            "blood_before_eb_pct": float(hb["training_leave_group_out_distance_percentile"]),
            "blood_before_out95": bool(hb["outside_training_leave_group_out_95"]),
            "blood_after_eb_pct": float(ha["training_leave_group_out_distance_percentile"]),
            "blood_after_out95": bool(ha["outside_training_leave_group_out_95"]),
            "blood_nearest_id": str(ha["nearest_training_id"]),
        })
    return rows


def load_full_comparison() -> tuple[pd.DataFrame, dict]:
    pan_ev = pd.read_csv(CONT / "delivery/tables/candidate_evidence_v2.tsv", sep="\t", dtype=str, keep_default_na=False)
    cov_map: dict[tuple[str, str], str] = {}
    for res_name, cov_p in [
        ("GDSC2", ROOT / "tables/model_full_coverage_GDSC2.tsv"),
        ("CTRP2", CONT / "colab_imported_oncopredict/CTRP2_matrix_v1/model_full_coverage_CTRP2_matrix_v1.tsv"),
    ]:
        with cov_p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if str(r.get("cv_eligible", "")).upper() == "TRUE":
                    cov_map[(res_name, r["drug_id"])] = Path(r["drug_directory"].replace("\\", "/")).name

    records = []
    failure_files = []
    for _, pr in pan_ev.iterrows():
        res_name = pr["resource"]
        drug_id = pr["drug_id"]
        sub = "GDSC2" if res_name == "GDSC2" else "CTRP2_matrix_v1"
        slug_name = cov_map.get((res_name, drug_id), "")
        dd = (TRACK / sub / "drugs" / slug_name) if slug_name else None

        pan_cv_gate = pr["CV_pan_cancer_gate"] == "PASS"
        pan_blood_oof = safe_float(pr["blood_spearman"])
        pan_blood_oof_ok = math.isfinite(pan_blood_oof) and pan_blood_oof >= 0.30
        pan_top2 = pr["case_rank_gate"] == "PASS_SENSITIVE_TOP2_OF_7"
        pan_ref_ok = pr["reference_stability_gate"] == "PASS"
        pan_boot_ok = pr["bootstrap_stability_gate"] == "PASS"
        pan_all_gates = pan_cv_gate and pan_top2 and pan_ref_ok and pan_boot_ok
        pan_strict_blood_oof_gates = pan_all_gates and pan_blood_oof_ok

        rec = {
            "resource": res_name,
            "drug_id": drug_id,
            "endpoint": pr["endpoint"],
            "assigned_PubChem_CID": pr["assigned_PubChem_CID"],
            "cv_eligible": pr["cv_eligible"],
            "pan_CV_gate": pr["CV_pan_cancer_gate"],
            "pan_CV_spearman": safe_float(pr["CV_spearman"]),
            "pan_CV_CI_low": safe_float(pr["CV_spearman_CI_low"]),
            "pan_blood_OOF_groups": safe_float(pr["blood_independent_groups"]),
            "pan_blood_OOF_spearman": pan_blood_oof,
            "pan_blood_OOF_CI_low": safe_float(pr["blood_spearman_CI_low"]),
            "pan_case_rank": safe_float(pr["case_case_rank"]),
            "pan_case_rank_TALL": safe_float(pr["case_case_rank_among_TALL"]),
            "pan_case_minus_ETP_median": safe_float(pr["case_case_minus_ETP_median"]),
            "pan_case_rank_gate": pr["case_rank_gate"],
            "pan_ref_stab_frac": safe_float(pr["reference_composition_direction_fraction"]),
            "pan_boot_stab_frac": safe_float(pr["training_bootstrap_direction_fraction"]),
            "pan_all_gates_v2": pan_all_gates,
            "pan_all_gates_plus_bloodOOF030": pan_strict_blood_oof_gates,
            "pan_candidate_tier": pr["candidate_tier"],
            "LINCS_A2_blood_cells": safe_float(pr["LINCS_A2_screen_blood_cells_any_pert"]),
            "LINCS_B1_B2_hit": safe_bool(pr["LINCS_B1_or_B2_screened_hit"]),
            "lee_formal_TALL_support": pr["lee_formal_TALL_support"],
            "bo_status": "NOT_ELIGIBLE" if not slug_name else "MISSING",
            "bo_n_blood_rows": float("nan"),
            "bo_n_blood_groups": float("nan"),
            "bo_CV_spearman": float("nan"),
            "bo_CV_CI_low": float("nan"),
            "bo_CV_CI_high": float("nan"),
            "bo_CV_RMSE": float("nan"),
            "bo_CV_baseline_RMSE": float("nan"),
            "bo_blood_CV_pass": False,
            "bo_case_value": float("nan"),
            "bo_case_rank": float("nan"),
            "bo_rank_denom": float("nan"),
            "bo_case_rank_TALL": float("nan"),
            "bo_TALL_denom": float("nan"),
            "bo_case_rank_all": float("nan"),
            "bo_all_denom": float("nan"),
            "bo_case_minus_ETP_median": float("nan"),
            "bo_case_minus_TALL_median": float("nan"),
            "bo_case_top2_gate": "NOT_EVALUATED",
            "bo_ref_stab_evaluable_n": float("nan"),
            "bo_ref_stab_frac": float("nan"),
            "bo_boot_stab_frac": float("nan"),
            "bo_batch_qn_dir": None,
            "bo_excl_NPM1_LAMC3_dir": None,
            "bo_ref_stab_gate": "NOT_EVALUATED",
            "bo_boot_stab_gate": "NOT_EVALUATED",
            "bo_all_gates": False,
        }

        if dd is not None and dd.is_dir():
            for fp in dd.glob("*_FAILURE.json"):
                failure_files.append(str(fp))
            cv_p = dd / "BLOOD_CV_ACCEPTANCE.json"
            cs_p = dd / "case_primary/CASE_SUMMARY.json"
            st_p = dd / "STABILITY_SUMMARY.json"
            if cv_p.is_file():
                cv = read_json_clean(cv_p)
                rec["bo_status"] = str(cv.get("status", ""))
                rec["bo_n_blood_rows"] = safe_float(unwrap_scalar(cv.get("n_blood_rows")))
                rec["bo_n_blood_groups"] = safe_float(unwrap_scalar(cv.get("n_blood_independent_groups")))
                rec["bo_blood_CV_pass"] = bool(unwrap_scalar(cv.get("blood_pass")))
                met = cv.get("metric") or {}
                rec["bo_CV_spearman"] = safe_float(unwrap_scalar(met.get("spearman")))
                rec["bo_CV_RMSE"] = safe_float(unwrap_scalar(met.get("RMSE")))
                rec["bo_CV_baseline_RMSE"] = safe_float(unwrap_scalar(met.get("baseline_RMSE")))
                ci = cv.get("spearman_ci95") or {}
                rec["bo_CV_CI_low"] = safe_float(unwrap_scalar(ci.get("low")))
                rec["bo_CV_CI_high"] = safe_float(unwrap_scalar(ci.get("high")))

            if cs_p.is_file():
                c = read_json_clean(cs_p).get("case") or {}
                rec["bo_case_value"] = safe_float(unwrap_scalar(c.get("case_value")))
                rec["bo_case_rank"] = safe_float(unwrap_scalar(c.get("case_rank")))
                rec["bo_rank_denom"] = safe_float(unwrap_scalar(c.get("rank_denominator")))
                rec["bo_case_rank_TALL"] = safe_float(unwrap_scalar(c.get("case_rank_among_TALL")))
                rec["bo_TALL_denom"] = safe_float(unwrap_scalar(c.get("TALL_rank_denominator")))
                rec["bo_case_rank_all"] = safe_float(unwrap_scalar(c.get("case_rank_among_all")))
                rec["bo_all_denom"] = safe_float(unwrap_scalar(c.get("all_rank_denominator")))
                rec["bo_case_minus_ETP_median"] = safe_float(unwrap_scalar(c.get("case_minus_ETP_median")))
                rec["bo_case_minus_TALL_median"] = safe_float(unwrap_scalar(c.get("case_minus_TALL_median")))
                is_top2 = (
                    rec["bo_rank_denom"] == 7
                    and math.isfinite(rec["bo_case_rank"])
                    and rec["bo_case_rank"] <= 2
                    and math.isfinite(rec["bo_case_minus_ETP_median"])
                    and rec["bo_case_minus_ETP_median"] < 0
                )
                rec["bo_case_top2_gate"] = "PASS_SENSITIVE_TOP2_OF_7" if is_top2 else "NOT_IN_TOP2_SENSITIVE_END"

            if st_p.is_file():
                st = read_json_clean(st_p)
                rec["bo_ref_stab_evaluable_n"] = safe_float(unwrap_scalar(st.get("reference_composition_evaluable_n")))
                rec["bo_ref_stab_frac"] = safe_float(unwrap_scalar(st.get("reference_composition_direction_fraction")))
                rec["bo_boot_stab_frac"] = safe_float(unwrap_scalar(st.get("training_bootstrap_direction_fraction")))
                rec["bo_batch_qn_dir"] = safe_bool(unwrap_scalar(st.get("batch_qn_direction")))
                rec["bo_excl_NPM1_LAMC3_dir"] = safe_bool(unwrap_scalar(st.get("feature_dependency_exclude_NPM1_LAMC3_direction")))
                rec["bo_ref_stab_gate"] = "PASS" if (math.isfinite(rec["bo_ref_stab_frac"]) and rec["bo_ref_stab_frac"] >= 0.80) else "FAIL"
                rec["bo_boot_stab_gate"] = "PASS" if (math.isfinite(rec["bo_boot_stab_frac"]) and rec["bo_boot_stab_frac"] >= 0.80) else "FAIL"

            rec["bo_all_gates"] = (
                rec["bo_blood_CV_pass"]
                and rec["bo_case_top2_gate"] == "PASS_SENSITIVE_TOP2_OF_7"
                and rec["bo_ref_stab_gate"] == "PASS"
                and rec["bo_boot_stab_gate"] == "PASS"
            )

        # Dual-track classification
        if rec["pan_all_gates_plus_bloodOOF030"] and rec["bo_all_gates"]:
            tier = "TIER_A_STRICT_DUAL_TRACK_INTERSECTION"
        elif rec["pan_all_gates_v2"] and rec["bo_all_gates"]:
            tier = "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030"
        elif rec["bo_all_gates"]:
            tier = "TIER_B_BLOOD_ONLY_STABLE_HIT"
        elif rec["pan_all_gates_v2"] and not rec["bo_blood_CV_pass"]:
            tier = "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT"
        elif rec["pan_all_gates_v2"] and rec["bo_blood_CV_pass"] and rec["bo_case_top2_gate"] != "PASS_SENSITIVE_TOP2_OF_7":
            tier = "LOST_SCH_ETP_01_TOP2_RANK_IN_BLOOD_ONLY"
        elif rec["pan_all_gates_v2"] and rec["bo_blood_CV_pass"] and rec["bo_case_top2_gate"] == "PASS_SENSITIVE_TOP2_OF_7":
            tier = "FAILED_BLOOD_STABILITY_GATE"
        elif rec["bo_blood_CV_pass"] and rec["bo_case_top2_gate"] == "PASS_SENSITIVE_TOP2_OF_7":
            tier = "BLOOD_CV_TOP2_FAILED_STABILITY"
        elif rec["bo_blood_CV_pass"]:
            tier = "BLOOD_CV_PASS_ONLY"
        elif rec["bo_status"] == "NOT_EVALUABLE_LT50_BLOOD_GROUPS":
            tier = "NOT_EVALUABLE_LT50_BLOOD_GROUPS"
        elif not slug_name:
            tier = "NOT_CV_ELIGIBLE"
        else:
            tier = "EXCLUDED_CV_BELOW_THRESHOLD"
        rec["dual_track_tier"] = tier
        records.append(rec)

    df = pd.DataFrame(records)
    return df, {"n_cov_eligible": len(cov_map), "failure_files": failure_files}


def load_lee_comparison() -> pd.DataFrame:
    frames = []
    for res_name in ("GDSC2", "CTRP2"):
        pan_p = CONT / "d604_lee_validation" / res_name / f"lee_external_validation_{res_name}.tsv"
        bo_p = TRACK / "lee_validation" / res_name / f"lee_blood_only_validation_{res_name}.tsv"
        pan = pd.read_csv(pan_p, sep="\t")
        bo = pd.read_csv(bo_p, sep="\t")
        keys = ["resource", "model_drug_id", "lee_drug_column", "lee_base_name", "expression_scale", "subgroup", "evaluation_scope"]
        m = pd.merge(pan, bo, on=keys, suffixes=("_pan", "_blood_only"), how="outer")
        m["delta_spearman_blood_minus_pan"] = m["spearman_all_measured_blood_only"] - m["spearman_all_measured_pan"]
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def save_fig(fig: plt.Figure, name: str) -> dict:
    out_meta = {}
    for ext in ("png", "pdf"):
        out = FIGDIR / f"{name}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else 180, bbox_inches="tight", facecolor="white")
        out_meta[ext] = {"path": str(out), "sha256": sha256_file(out), "bytes": out.stat().st_size}
    plt.close(fig)
    return out_meta


def plot_fig_bo1(df: pd.DataFrame, dom_rows: list[dict]) -> dict:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))

    sub = df[df["bo_CV_spearman"].notna() & df["pan_CV_spearman"].notna()].copy()
    g_sub = sub[sub["resource"] == "GDSC2"]
    c_sub = sub[sub["resource"] == "CTRP2"]

    ax1.scatter(c_sub["pan_CV_spearman"], c_sub["bo_CV_spearman"], s=20, alpha=0.50, color="#d95f02", label=f"CTRP2 (n={len(c_sub)})", zorder=2)
    ax1.scatter(g_sub["pan_CV_spearman"], g_sub["bo_CV_spearman"], s=24, alpha=0.65, color="#1f77b4", label=f"GDSC2 (n={len(g_sub)})", zorder=3)

    # Highlight dual-track strict winners & collapsed pan-cancer hits
    win = sub[sub["dual_track_tier"].isin(["TIER_A_STRICT_DUAL_TRACK_INTERSECTION", "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030"])]
    col = sub[sub["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT"]
    n_col_all = int((df["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT").sum())
    ax1.scatter(col["pan_CV_spearman"], col["bo_CV_spearman"], s=58, facecolors="none", edgecolors="#b2182b", linewidths=1.4, label=f"[deidentified_zh_text]CV[deidentified_zh_text] (n={len(col)}/{n_col_all})", zorder=4)
    ax1.scatter(win["pan_CV_spearman"], win["bo_CV_spearman"], s=78, facecolors="none", edgecolors="#1b7837", linewidths=1.9, label=f"[deidentified_zh_text] (n={len(win)})", zorder=5)

    # Label top collapsed + top dual-track winners with clean radial offsets
    col_offsets = [(8, -3), (8, 8), (8, -6), (-10, -16), (-10, -26)]
    col_top = col.sort_values("pan_CV_spearman", ascending=False).head(5)
    for i, (_, r) in enumerate(col_top.iterrows()):
        dx, dy = col_offsets[i % len(col_offsets)]
        ha = "left" if dx >= 0 else "right"
        ax1.annotate(r["drug_id"], (r["pan_CV_spearman"], r["bo_CV_spearman"]),
                     xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.8, color="#8c1515",
                     arrowprops=dict(arrowstyle="-", lw=0.6, color="#b2182b", alpha=0.7))

    win_offsets = [(-10, 12), (12, 14), (-14, 14), (14, 3), (-14, -4), (14, -12)]
    win_top = win.sort_values("bo_CV_spearman", ascending=False).head(6)
    for i, (_, r) in enumerate(win_top.iterrows()):
        dx, dy = win_offsets[i % len(win_offsets)]
        ha = "left" if dx >= 0 else "right"
        ax1.annotate(r["drug_id"], (r["pan_CV_spearman"], r["bo_CV_spearman"]),
                     xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.8, fontweight="bold", color="#115726",
                     arrowprops=dict(arrowstyle="-", lw=0.6, color="#1b7837", alpha=0.7))

    ax1.axhline(0.30, color="#444444", ls="--", lw=1.1)
    ax1.axvline(0.30, color="#444444", ls="--", lw=1.1)
    ax1.plot([-0.3, 0.88], [-0.3, 0.88], color="#999999", ls=":", lw=1.0)

    n_both = int(((sub["pan_CV_spearman"] >= 0.30) & (sub["bo_CV_spearman"] >= 0.30)).sum())
    n_pan_only = int(((sub["pan_CV_spearman"] >= 0.30) & (sub["bo_CV_spearman"] < 0.30)).sum())
    n_bo_only = int(((sub["pan_CV_spearman"] < 0.30) & (sub["bo_CV_spearman"] >= 0.30)).sum())
    ax1.text(0.03, 0.96, f"[deidentified_zh_text] >=0.30: {n_bo_only}\n[deidentified_zh_text] >=0.30: {n_both}", transform=ax1.transAxes, va="top", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#cccccc"))
    ax1.text(0.97, 0.04, f"[deidentified_zh_text] >=0.30\n([deidentified_zh_text]/[deidentified_zh_text]): {n_pan_only}", transform=ax1.transAxes, ha="right", va="bottom", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f0", edgecolor="#e0b4b4"))

    ax1.set_xlim(-0.32, 0.90)
    ax1.set_ylim(-0.35, 0.88)
    ax1.set_xlabel("[deidentified_zh_text] 5×3 [deidentified_zh_text] Spearman (Pan-Cancer CV)", fontsize=10.5)
    ax1.set_ylabel("[deidentified_zh_text] 5×3 [deidentified_zh_text] Spearman (Blood-Only CV)", fontsize=10.5)
    ax1.set_title("A. [deidentified_zh_text] vs [deidentified_zh_text] CV [deidentified_zh_text]", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.82), fontsize=8.5, frameon=True)
    ax1.grid(alpha=0.22)

    # Panel B: Applicability domain percentile comparison
    labels = ["GDSC2\n[deidentified_zh_text]", "GDSC2\neb[deidentified_zh_text]", "CTRP2\n[deidentified_zh_text]", "CTRP2\neb[deidentified_zh_text]"]
    x = np.arange(len(labels))
    w = 0.34
    pan_vals = [
        dom_rows[0]["pan_before_eb_pct"], dom_rows[0]["pan_after_eb_pct"],
        dom_rows[1]["pan_before_eb_pct"], dom_rows[1]["pan_after_eb_pct"],
    ]
    bo_vals = [
        dom_rows[0]["blood_before_eb_pct"], dom_rows[0]["blood_after_eb_pct"],
        dom_rows[1]["blood_before_eb_pct"], dom_rows[1]["blood_after_eb_pct"],
    ]
    b1 = ax2.bar(x - w / 2, pan_vals, width=w, color="#8c96c6", edgecolor="#333333", lw=0.7, label="[deidentified_zh_text] (Pan-Cancer)")
    b2 = ax2.bar(x + w / 2, bo_vals, width=w, color="#2b8cbe", edgecolor="#333333", lw=0.7, label="[deidentified_zh_text] (Blood-Only)")
    ax2.axhline(0.95, color="#cb181d", ls="--", lw=1.2, label="95% [deidentified_zh_text] (out95)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("SCH-ETP-01 [deidentified_zh_text] (PC20)", fontsize=10.5)
    ax2.set_title("B. SCH-ETP-01 [deidentified_zh_text] vs [deidentified_zh_text]", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.8, frameon=True)
    ax2.grid(axis="y", alpha=0.22)

    fig.tight_layout(w_pad=2.5)
    return save_fig(fig, "fig_bo1_cv_confounding_and_blood_domain")


def plot_fig_bo2(lee_df: pd.DataFrame) -> dict:
    prim = lee_df[lee_df["expression_scale"] == "log2_FPKM_plus1_primary"].copy()
    all_df = prim[prim["subgroup"] == "ALL"].copy().sort_values(["resource", "spearman_all_measured_blood_only"], ascending=[True, True])
    tall_df = prim[prim["subgroup"] == "T_ALL"].copy()
    tall_df["is_formal"] = tall_df["n_paired_measured_blood_only"] >= 20
    tall_df = tall_df.sort_values(["is_formal", "spearman_all_measured_blood_only"], ascending=[True, True])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8))

    def draw_panel(ax, sub_df: pd.DataFrame, title: str, add_formal_line: bool = False):
        y = np.arange(len(sub_df))
        ylabels = []
        n_formal_start = None
        for idx, (_, r) in enumerate(sub_df.iterrows()):
            n_m = int(r["n_paired_measured_blood_only"])
            lbl = f"{r['model_drug_id']} ({r['resource']}, n={n_m})"
            ylabels.append(lbl)
            if add_formal_line and bool(r.get("is_formal")) and n_formal_start is None:
                n_formal_start = idx

            sp_p = r["spearman_all_measured_pan"]
            lo_p, hi_p = r["spearman_CI95_low_pan"], r["spearman_CI95_high_pan"]
            sig_p = bool(r["positive_concordance_CI_gt_0_pan"])

            sp_b = r["spearman_all_measured_blood_only"]
            lo_b, hi_b = r["spearman_CI95_low_blood_only"], r["spearman_CI95_high_blood_only"]
            sig_b = bool(r["positive_concordance_CI_gt_0_blood_only"])

            ax.plot([sp_p, sp_b], [idx, idx], color="#aaaaaa", lw=1.2, zorder=1)
            ax.errorbar(
                sp_p, idx - 0.14, xerr=[[max(0.0, sp_p - lo_p)], [max(0.0, hi_p - sp_p)]],
                fmt="o" if sig_p else "o", mfc="#756bb1" if sig_p else "white", mec="#756bb1",
                ecolor="#9e9ac8", elinewidth=1.1, capsize=2.5, ms=6.0, zorder=3,
                label="[deidentified_zh_text] ([deidentified_zh_text]=95%CI>0)" if idx == 0 else None,
            )
            ax.errorbar(
                sp_b, idx + 0.14, xerr=[[max(0.0, sp_b - lo_b)], [max(0.0, hi_b - sp_b)]],
                fmt="s", mfc="#006d2c" if sig_b else "white", mec="#006d2c",
                ecolor="#74c476", elinewidth=1.2, capsize=2.5, ms=6.0, zorder=4,
                label="[deidentified_zh_text] ([deidentified_zh_text]=95%CI>0)" if idx == 0 else None,
            )

        if add_formal_line and n_formal_start is not None and n_formal_start > 0:
            ax.axhline(n_formal_start - 0.5, color="#444444", ls="--", lw=1.0)
            ax.text(0.02, n_formal_start - 0.35, "▲ [deidentified_zh_text] (n ≥ 20)", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8.5, fontweight="bold")
            ax.text(0.02, n_formal_start - 0.65, "▼ [deidentified_zh_text] (n < 20)", transform=ax.get_yaxis_transform(), ha="left", va="top", fontsize=8.5, color="#555555")

        ax.axvline(0.0, color="#cb181d", ls=":", lw=1.1)
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=8.6)
        ax.set_xlabel("[deidentified_zh_text] LC50 vs [deidentified_zh_text] Spearman [deidentified_zh_text] (95% CI)", fontsize=10)
        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.grid(axis="x", alpha=0.22)

    draw_panel(ax1, all_df, "A. Lee et al. (2023) ALL [deidentified_zh_text] (n=156–352)")
    draw_panel(ax2, tall_df, "B. T-ALL [deidentified_zh_text] (n=14–57)", add_formal_line=True)

    handles = [
        plt.Line2D([0], [0], marker="o", color="#756bb1", markerfacecolor="#756bb1", lw=1.2, label="[deidentified_zh_text] ([deidentified_zh_text]=CI>0, [deidentified_zh_text]=[deidentified_zh_text])"),
        plt.Line2D([0], [0], marker="s", color="#006d2c", markerfacecolor="#006d2c", lw=1.2, label="[deidentified_zh_text] ([deidentified_zh_text]=CI>0, [deidentified_zh_text]=[deidentified_zh_text])"),
    ]
    ax1.legend(handles=handles, loc="lower right", fontsize=8.3, frameon=True)
    ax2.legend(handles=handles, loc="lower left", fontsize=8.3, frameon=True)
    ax1.set_xlim(-0.45, 0.55)
    ax2.set_xlim(-0.85, 0.98)
    fig.tight_layout(w_pad=2.5)
    return save_fig(fig, "fig_bo2_lee2023_pancancer_vs_bloodonly")


def plot_fig_bo3(df: pd.DataFrame) -> dict:
    w_df = df[df["dual_track_tier"].isin([
        "TIER_A_STRICT_DUAL_TRACK_INTERSECTION",
        "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030",
        "TIER_B_BLOOD_ONLY_STABLE_HIT",
    ])].copy()
    c_df = df[df["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT"].sort_values("pan_CV_spearman", ascending=False).head(10).copy()
    tier_order = {
        "TIER_A_STRICT_DUAL_TRACK_INTERSECTION": 0,
        "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030": 1,
        "TIER_B_BLOOD_ONLY_STABLE_HIT": 2,
        "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT": 3,
    }
    show_df = pd.concat([w_df, c_df], ignore_index=True)
    show_df["_ord"] = show_df["dual_track_tier"].map(tier_order)
    show_df = show_df.sort_values(["_ord", "bo_CV_spearman", "pan_CV_spearman"], ascending=[True, False, False]).reset_index(drop=True)

    if len(show_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No candidate rows available", ha="center", va="center")
        return save_fig(fig, "fig_bo3_dual_track_intersection_matrix")

    n = len(show_df)
    fig, ax = plt.subplots(figsize=(15.5, max(6.8, 0.44 * n + 2.2)))

    cols = [
        ("pan_CV_spearman", "[deidentified_zh_text] CV ρ", "cv"),
        ("pan_blood_OOF_spearman", "[deidentified_zh_text]OOF", "cv"),
        ("bo_CV_spearman", "[deidentified_zh_text] CV ρ", "cv"),
        ("pan_case_rank", "[deidentified_zh_text] ETP[deidentified_zh_text]", "rank"),
        ("bo_case_rank", "[deidentified_zh_text] ETP[deidentified_zh_text]", "rank"),
        ("bo_case_minus_ETP_median", "[deidentified_zh_text] dETP", "detp"),
        ("bo_ref_stab_frac", "[deidentified_zh_text] Ref[deidentified_zh_text]", "stab"),
        ("bo_boot_stab_frac", "[deidentified_zh_text] Boot[deidentified_zh_text]", "stab"),
    ]
    mat_norm = np.full((n, len(cols)), np.nan)
    cell_txt = [["" for _ in range(len(cols))] for _ in range(n)]

    for i, r in show_df.iterrows():
        for j, (key, _, kind) in enumerate(cols):
            val = r[key]
            if not (isinstance(val, (int, float)) and math.isfinite(val)):
                cell_txt[i][j] = "NA"
                continue
            if kind == "cv":
                cell_txt[i][j] = f"{val:.3f}"
                mat_norm[i, j] = np.clip((val + 0.1) / 0.85, 0.0, 1.0)
            elif kind == "rank":
                rk = int(round(val))
                cell_txt[i][j] = f"#{rk}/7"
                mat_norm[i, j] = 1.0 if rk == 1 else (0.8 if rk == 2 else max(0.05, 1.0 - (rk - 1) / 6.0))
            elif kind == "detp":
                cell_txt[i][j] = f"{val:+.3f}"
                mat_norm[i, j] = 0.85 if val < -0.5 else (0.65 if val < 0 else 0.15)
            elif kind == "stab":
                cell_txt[i][j] = f"{val:.2f}"
                mat_norm[i, j] = np.clip(val, 0.0, 1.0)

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="#eeeeee")
    ax.imshow(mat_norm, aspect="auto", cmap=cmap, vmin=0.05, vmax=0.98)

    for i in range(n):
        for j in range(len(cols)):
            v = mat_norm[i, j]
            tc = "#111111" if (np.isnan(v) or (0.25 <= v <= 0.82)) else "#ffffff"
            ax.text(j, i, cell_txt[i][j], ha="center", va="center", fontsize=8.8, color=tc, fontweight="bold" if j in (2, 4) else "normal")

    tier_badge = {
        "TIER_A_STRICT_DUAL_TRACK_INTERSECTION": ("[deidentified_zh_text]", "#1b7837"),
        "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030": ("[deidentified_zh_text]Top2+[deidentified_zh_text] ([deidentified_zh_text]OOF<0.30)", "#31a354"),
        "TIER_B_BLOOD_ONLY_STABLE_HIT": ("[deidentified_zh_text]", "#2b8cbe"),
        "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT": ("[deidentified_zh_text] ([deidentified_zh_text]Top-2)", "#b2182b"),
    }
    ylabels = []
    for _, r in show_df.iterrows():
        t_txt, _ = tier_badge.get(r["dual_track_tier"], (r["dual_track_tier"], "#333333"))
        ylabels.append(f"{r['drug_id']}  [{r['resource']}]  |  {t_txt}")

    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(ylabels, fontsize=8.8)
    for tick, (_, r) in zip(ax.get_yticklabels(), show_df.iterrows()):
        tick.set_color(tier_badge[r["dual_track_tier"]][1])

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([c[1] for c in cols], fontsize=9.5, fontweight="bold")
    ax.xaxis.tick_top()

    # Horizontal separators between tiers
    prev_t = show_df.iloc[0]["dual_track_tier"]
    for i in range(1, n):
        cur_t = show_df.iloc[i]["dual_track_tier"]
        if cur_t != prev_t:
            ax.axhline(i - 0.5, color="#222222", lw=1.6)
            prev_t = cur_t

    ax.set_title("[deidentified_zh_text] vs [deidentified_zh_text] ([deidentified_zh_text]/[deidentified_zh_text] + Top-10 [deidentified_zh_text])",
                 fontsize=11.5, fontweight="bold", pad=26)
    fig.tight_layout()
    return save_fig(fig, "fig_bo3_dual_track_intersection_matrix")


def write_cn_report(df: pd.DataFrame, dom_rows: list[dict], lee_df: pd.DataFrame, eq_rcp: dict) -> None:
    sub_eval = df[df["bo_CV_spearman"].notna()].copy()
    pan_pass_all = df[df["pan_all_gates_v2"]]
    strict_win = df[df["dual_track_tier"] == "TIER_A_STRICT_DUAL_TRACK_INTERSECTION"].sort_values(["resource", "bo_CV_spearman"], ascending=[True, False])
    a2_win = df[df["dual_track_tier"] == "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030"].sort_values(["resource", "bo_CV_spearman"], ascending=[True, False])
    bo_only_win = df[df["dual_track_tier"] == "TIER_B_BLOOD_ONLY_STABLE_HIT"].sort_values(["resource", "bo_CV_spearman"], ascending=[True, False])
    collapsed = df[df["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT"].sort_values(["pan_CV_spearman"], ascending=False)

    prim_lee = lee_df[lee_df["expression_scale"] == "log2_FPKM_plus1_primary"].copy()

    lines = [
        "# SCH-ETP-01 [deidentified_zh_text] (`Blood-Only`) [deidentified_zh_text] (v2)",
        "",
        f"- **[deidentified_zh_text] (UTC)**: {utc()}",
        "- **[deidentified_zh_text]**: [deidentified_zh_text] 1（Plan-A [deidentified_zh_text] `continuation_v2/blood_only_track/`，[deidentified_zh_text] `delivery/` [deidentified_zh_text] `v1` [deidentified_zh_text]）",
        f"- **[deidentified_zh_text]**: `{eq_rcp.get('reference_drug_id')}` [deidentified_zh_text] `{eq_rcp.get('max_abs_oof_predicted_diff'):.3e}`（`Spearman` [deidentified_zh_text] `0.0`，[deidentified_zh_text] `{eq_rcp.get('fast_cv_elapsed_seconds'):.2f}s`）",
        "",
        "## [deidentified_zh_text]、[deidentified_zh_text] Blood-Only [deidentified_zh_text]？（[deidentified_zh_text]）",
        "",
        "[deidentified_zh_text] 83% [deidentified_zh_text]，[deidentified_zh_text]，[deidentified_zh_text] SCH-ETP-01（[deidentified_zh_text] ETP-ALL [deidentified_zh_text]）[deidentified_zh_text]：",
        "",
        "| [deidentified_zh_text] | [deidentified_zh_text] eb [deidentified_zh_text]/[deidentified_zh_text] (`out95`) | [deidentified_zh_text] (`[deidentified_zh_text]`) | [deidentified_zh_text] eb [deidentified_zh_text]/[deidentified_zh_text] (`out95`) | [deidentified_zh_text] |",
        "|---|---:|---:|---:|---|",
    ]
    for d in dom_rows:
        lines.append(
            f"| {d['resource']} | {d['pan_before_eb_pct']:.4f} → {d['pan_after_eb_pct']:.4f} (`{d['pan_out95']}`) "
            f"| {d['blood_n_train']} (`{d['blood_n_groups']}`) "
            f"| {d['blood_before_eb_pct']:.4f} → {d['blood_after_eb_pct']:.4f} (`{d['blood_after_out95']}`) "
            f"| `{d['blood_nearest_id']}` |"
        )

    lines += [
        "",
        "## [deidentified_zh_text]、[deidentified_zh_text]：Lee et al. (2023) 711 [deidentified_zh_text] LC50 [deidentified_zh_text]",
        "",
        "[deidentified_zh_text]，[deidentified_zh_text] ALL [deidentified_zh_text]（ALL）[deidentified_zh_text] T-ALL [deidentified_zh_text]**[deidentified_zh_text] LC50** [deidentified_zh_text] Spearman [deidentified_zh_text]（[deidentified_zh_text] `log2_FPKM_plus1_primary`）：",
        "",
        "| [deidentified_zh_text] ([deidentified_zh_text]) | [deidentified_zh_text] ([deidentified_zh_text] n) | [deidentified_zh_text] Spearman (95% CI) | [deidentified_zh_text] Spearman (95% CI) | ΔSpearman ([deidentified_zh_text]−[deidentified_zh_text]) | [deidentified_zh_text] |",
        "|---|---|---:|---:|---:|---|",
    ]
    for _, r in prim_lee[prim_lee["subgroup"].isin(["ALL", "T_ALL"])].sort_values(["subgroup", "resource", "model_drug_id"]).iterrows():
        sc = "[deidentified_zh_text]" if r["n_paired_measured_blood_only"] >= 20 else "[deidentified_zh_text](<20)"
        lines.append(
            f"| {r['model_drug_id']} ({r['resource']}) | {r['subgroup']} (n={int(r['n_paired_measured_blood_only'])}) "
            f"| {r['spearman_all_measured_pan']:.3f} [{r['spearman_CI95_low_pan']:.3f}, {r['spearman_CI95_high_pan']:.3f}] "
            f"| {r['spearman_all_measured_blood_only']:.3f} [{r['spearman_CI95_low_blood_only']:.3f}, {r['spearman_CI95_high_blood_only']:.3f}] "
            f"| {r['delta_spearman_blood_minus_pan']:+.3f} | {sc} |"
        )

    lines += [
        "",
        "## [deidentified_zh_text]、[deidentified_zh_text] CV [deidentified_zh_text]",
        "",
        f"- [deidentified_zh_text] Blood-Only CV [deidentified_zh_text]：**{len(sub_eval)}**（`GDSC2`: {(sub_eval['resource']=='GDSC2').sum()}，[deidentified_zh_text] ≥50 [deidentified_zh_text] {((sub_eval['resource']=='GDSC2') & (sub_eval['bo_status']!='NOT_EVALUABLE_LT50_BLOOD_GROUPS')).sum()}；`CTRP2`: {(sub_eval['resource']=='CTRP2').sum()}，[deidentified_zh_text] ≥50 [deidentified_zh_text] {((sub_eval['resource']=='CTRP2') & (sub_eval['bo_status']!='NOT_EVALUABLE_LT50_BLOOD_GROUPS')).sum()}）",
        f"- Blood-Only 5×3 [deidentified_zh_text] CV [deidentified_zh_text]（`ρ ≥ 0.30, CI_low > 0, RMSE < baseline`）：**{int(sub_eval['bo_blood_CV_pass'].sum())}**",
        f"- [deidentified_zh_text] 4 [deidentified_zh_text]：**{len(pan_pass_all)}**",
        f"  - [deidentified_zh_text] **[deidentified_zh_text]（[deidentified_zh_text] `blood_OOF≥0.30` ∩ [deidentified_zh_text]）**：**{len(strict_win)}** [deidentified_zh_text]",
        f"  - [deidentified_zh_text] **[deidentified_zh_text] `blood_OOF<0.30`**：**{len(a2_win)}** [deidentified_zh_text]",
        f"  - [deidentified_zh_text] **[deidentified_zh_text] Top-2/7 [deidentified_zh_text]**：**{len(bo_only_win)}** [deidentified_zh_text]",
        f"  - [deidentified_zh_text] **[deidentified_zh_text] CV [deidentified_zh_text]（`ρ<0.30` [deidentified_zh_text] CI [deidentified_zh_text]）[deidentified_zh_text]/[deidentified_zh_text]**：**{len(collapsed)}** [deidentified_zh_text]",
        "",
        "## [deidentified_zh_text]、[deidentified_zh_text] & [deidentified_zh_text]",
        "",
        "| [deidentified_zh_text] | [deidentified_zh_text] | [deidentified_zh_text] | [deidentified_zh_text] CV ρ | [deidentified_zh_text] blood OOF ρ | [deidentified_zh_text] CV ρ [95%CI] | [deidentified_zh_text] ETP [deidentified_zh_text] | [deidentified_zh_text] T-ALL [deidentified_zh_text] | [deidentified_zh_text] dETP | [deidentified_zh_text] Ref/Boot [deidentified_zh_text] |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_winners = pd.concat([strict_win, a2_win, bo_only_win], ignore_index=True)
    for _, r in all_winners.iterrows():
        t_short = "[deidentified_zh_text]" if r["dual_track_tier"] == "TIER_A_STRICT_DUAL_TRACK_INTERSECTION" else (
            "[deidentified_zh_text]([deidentified_zh_text]bloodOOF<0.3)" if r["dual_track_tier"] == "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030" else "[deidentified_zh_text]"
        )
        lines.append(
            f"| {t_short} | {r['resource']} | `{r['drug_id']}` | {r['pan_CV_spearman']:.3f} | {r['pan_blood_OOF_spearman']:.3f} "
            f"| {r['bo_CV_spearman']:.3f} [{r['bo_CV_CI_low']:.3f}, {r['bo_CV_CI_high']:.3f}] "
            f"| #{int(r['bo_case_rank'])}/7 | #{int(r['bo_case_rank_TALL'])}/{int(r['bo_TALL_denom'])} "
            f"| {r['bo_case_minus_ETP_median']:+.3f} | {r['bo_ref_stab_frac']:.2f} / {r['bo_boot_stab_frac']:.2f} |"
        )

    lines += [
        "",
        "## [deidentified_zh_text]、[deidentified_zh_text]：[deidentified_zh_text]",
        "",
        "| [deidentified_zh_text] | [deidentified_zh_text] | [deidentified_zh_text] CV ρ | [deidentified_zh_text] blood OOF ρ | [deidentified_zh_text] CV ρ [95%CI] | [deidentified_zh_text] | [deidentified_zh_text] |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for _, r in collapsed.head(25).iterrows():
        lines.append(
            f"| {r['resource']} | `{r['drug_id']}` | {r['pan_CV_spearman']:.3f} | {r['pan_blood_OOF_spearman']:.3f} "
            f"| {r['bo_CV_spearman']:.3f} [{r['bo_CV_CI_low']:.3f}, {r['bo_CV_CI_high']:.3f}] "
            f"| {int(r['bo_n_blood_groups']) if math.isfinite(r['bo_n_blood_groups']) else 'NA'} | [deidentified_zh_text]（[deidentified_zh_text]） |"
        )

    (TRACK / "BLOOD_ONLY_DUAL_TRACK_REPORT_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    eq_rcp = read_json_clean(TRACK / "BLOOD_MATRIX_EQUIV_RECEIPT.json")
    dom_rows = load_domain_summary()
    df, cov_meta = load_full_comparison()
    lee_df = load_lee_comparison()

    full_p = TABLES / "blood_only_full_results_v2.tsv"
    df.to_csv(full_p, sep="\t", index=False)

    inter_df = df[df["dual_track_tier"].isin([
        "TIER_A_STRICT_DUAL_TRACK_INTERSECTION",
        "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030",
        "TIER_B_BLOOD_ONLY_STABLE_HIT",
        "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT",
        "LOST_SCH_ETP_01_TOP2_RANK_IN_BLOOD_ONLY",
        "FAILED_BLOOD_STABILITY_GATE",
    ])].copy()
    inter_p = TABLES / "dual_track_intersection_v2.tsv"
    inter_df.to_csv(inter_p, sep="\t", index=False)

    lee_p = TABLES / "lee_2023_pancancer_vs_bloodonly_comparison_v2.tsv"
    lee_df.to_csv(lee_p, sep="\t", index=False)

    fig_meta = {
        "fig_bo1": plot_fig_bo1(df, dom_rows),
        "fig_bo2": plot_fig_bo2(lee_df),
        "fig_bo3": plot_fig_bo3(df),
    }
    write_cn_report(df, dom_rows, lee_df, eq_rcp)

    # Strict integrity checks
    missing_cv = df[(df["cv_eligible"] == "TRUE") & (df["bo_status"] == "MISSING")]
    checks = {
        "matrix_equiv_pass": eq_rcp.get("status") == "PASS_BLOOD_MATRIX_EQUIVALENCE_VERIFIED" and float(eq_rcp.get("max_abs_oof_predicted_diff", 1)) <= 1e-10,
        "all_670_eligible_evaluated": len(missing_cv) == 0,
        "zero_failure_jsons": len(cov_meta["failure_files"]) == 0,
        "domain_both_libraries_inside_95": all(not d["blood_after_out95"] for d in dom_rows),
        "all_3_figures_rendered": all(Path(fig_meta[k]["png"]["path"]).is_file() and Path(fig_meta[k]["pdf"]["path"]).is_file() for k in fig_meta),
    }
    acc = {
        "status": "PASS_BLOOD_ONLY_AND_DUAL_TRACK_COMPLETE" if all(checks.values()) else "INCOMPLETE_SEE_CHECKS",
        "utc": utc(),
        "checks": checks,
        "counts": {
            "total_rows": int(len(df)),
            "cov_eligible": int(cov_meta["n_cov_eligible"]),
            "missing_eligible": int(len(missing_cv)),
            "blood_only_cv_pass": int(df["bo_blood_CV_pass"].sum()),
            "tier_a_strict_intersection": int((df["dual_track_tier"] == "TIER_A_STRICT_DUAL_TRACK_INTERSECTION").sum()),
            "tier_a2_dual_stable_low_oof": int((df["dual_track_tier"] == "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030").sum()),
            "tier_b_blood_only_stable_new": int((df["dual_track_tier"] == "TIER_B_BLOOD_ONLY_STABLE_HIT").sum()),
            "collapsed_pancancer_hits": int((df["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT").sum()),
            "lost_rank_in_blood_only": int((df["dual_track_tier"] == "LOST_SCH_ETP_01_TOP2_RANK_IN_BLOOD_ONLY").sum()),
        },
        "failure_files": cov_meta["failure_files"],
        "domain_summary": dom_rows,
        "tables": {
            "blood_only_full_results_v2": {"path": str(full_p), "sha256": sha256_file(full_p)},
            "dual_track_intersection_v2": {"path": str(inter_p), "sha256": sha256_file(inter_p)},
            "lee_comparison_v2": {"path": str(lee_p), "sha256": sha256_file(lee_p)},
        },
        "figures": fig_meta,
    }
    (TRACK / "BLOOD_ONLY_ACCEPTANCE_v2.json").write_text(json.dumps(acc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": acc["status"], "checks": checks, "counts": acc["counts"]}, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
