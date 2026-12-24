# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 8 Step 2B: Render BMC Cancer Cell International Additional File 1 Figures (Fig S1 - Fig S6).

Strictly anchored to frozen Phase 1-7A and Phase 7B outputs.
Lowercase bold panel labels (a, b, c, ...), exports 300 DPI PNG + 300 DPI LZW TIFF + Vector PDF.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from cci_plot_style import NPG_PALETTE as P, add_panel_label, apply_cci_style, export_cci_figure  # noqa: E402

ROOT = Path(r"./workspace")
P7A = ROOT / "phase7_q1_manuscript"
P7B = P7A / "phase7b_docking_md_admet"
P8 = ROOT / "phase8_cci_manuscript"
DATA = P7A / "data"
FIGDIR = P8 / "figures"
R3D = FIGDIR / "renders_3d"

apply_cci_style()


def load_trimmed_png(path: Path, pad: int = 16) -> np.ndarray:
    """Load PNG and trim excess near-white margin cleanly."""
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im)
    mask = np.any(arr[:, :, :3] < 252, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return arr
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


def render_s1() -> dict:
    """Additional Fig S1: NPM1 vs LAMC3 Exon Depth Profile, GSE111178 Acute NPM1c Degron & Concordance."""
    exon_df = pd.read_csv(ROOT / "fusion/full_sample_report_exon_coverage.tsv", sep="\t")
    f03 = json.loads((ROOT / "phase5_manuscript/02_figures/source_data/F03.json").read_text(encoding="utf-8-sig"))

    fig = plt.figure(figsize=(15.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)

    axA = fig.add_subplot(gs[0, 0])
    npm = exon_df[exon_df["gene"] == "NPM1"].sort_values("exon_rank")
    cols_n = [P["navy"] if g == "retained_5prime" else P["grey"] for g in npm["breakpoint_group"]]
    axA.bar(npm["exon_rank"], npm["mean_base_depth"], color=cols_n, ec="#111", lw=0.5)
    axA.axvline(8.5, color=P["red"], ls="--", lw=1.1)
    axA.set_xticks(npm["exon_rank"])
    axA.set_xlabel("NPM1 Exon (ENST00000296930.5)", fontsize=8.5)
    axA.set_ylabel("Mean Base Depth (STAR primary BAM)", fontsize=8.5)
    axA.set_title("NPM1 Exon Depth Profile (E1–E11)", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axA, "a")

    axB = fig.add_subplot(gs[0, 1])
    f02 = json.loads((ROOT / "phase5_manuscript/02_figures/source_data/F02.json").read_text(encoding="utf-8-sig"))
    for cobj in f02["curves"]:
        nm = cobj["protein"]
        pts = pd.DataFrame(cobj["points"])
        if nm == "main_539aa_fusion":
            axB.plot(pts["position"], pts["probability"], color=P["red"], lw=1.4, label="Fusion 539 aa (77/539 >0.5)")
        elif nm == "LAMC3_tail_316aa":
            axB.plot(pts["position"] + 223, pts["probability"], color=P["teal"], ls="--", lw=1.2, label="Isolated LAMC3 tail +223 (77/316 >0.5)")
        elif nm == "NPM1_1_223":
            axB.plot(pts["position"], pts["probability"], color=P["navy"], lw=1.1, label="Trunc 223 aa (0/223 >0.5)")
    axB.axhline(0.5, color="#333", ls=":", lw=1.0)
    axB.axvline(223.5, color="#111", ls="--", lw=1.0)
    axB.set_xlim(1, 540)
    axB.set_ylim(-0.04, 1.08)
    axB.set_xlabel("Amino Acid Position (Fusion Coordinate)", fontsize=8.5)
    axB.set_ylabel("NCOILS2.2.1 Coiled-Coil Probability (w21)", fontsize=8.5)
    axB.legend(loc="upper left", fontsize=7.2, frameon=True)
    axB.set_title("LAMC3-Derived Coiled-Coil Profile (NCOILS)", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axB, "b")

    axC = fig.add_subplot(gs[1, 0])
    ac = pd.DataFrame(f03["acute"])
    ac["logFC_f"] = ac["logFC"].astype(float)
    ac["FDR_f"] = ac["FDR"].astype(float)
    ac["lbl"] = ac["symbol"] + " (" + ac["cell_line"] + ")"
    ac = ac.sort_values("logFC_f")
    yc = np.arange(len(ac))
    for i, (_, r) in enumerate(ac.iterrows()):
        sig = r["FDR_f"] < 0.05
        axC.barh(i, r["logFC_f"], height=0.55, color=P["navy"] if sig else "white", ec=P["navy"], lw=1.2)
        axC.text(0.05, i, f"FDR={r['FDR_f']:.3g}", va="center", ha="left", fontsize=7.2, fontweight="bold" if sig else "normal")
    axC.axvline(0.0, color="#111", lw=0.9)
    axC.set_yticks(yc)
    axC.set_yticklabels(ac["lbl"], fontsize=7.8)
    axC.set_xlim(-1.45, 0.55)
    axC.set_xlabel("6 h dTAG vs. DMSO log2 Fold Change (GSE111178)", fontsize=8.5)
    axC.set_title("Acute NPM1c Degron Response (GSE111178)", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axC, "c")

    axD = fig.add_subplot(gs[1, 1])
    conc = pd.DataFrame(f03["concordance"])
    conc["rho"] = conc["Spearman_rho"].astype(float)
    conc["lbl"] = conc["mouse_contrast"].str.replace("_vs_vector", "") + "\nvs " + conc["acute_cell_line"] + " (n=" + conc["common_eligible_genes"].astype(str) + ")"
    xd = np.arange(len(conc))
    cols_d = [P["teal"] if v > 0 else P["red"] for v in conc["rho"]]
    axD.bar(xd, conc["rho"], width=0.5, color=cols_d, ec="#111", lw=0.6)
    for i, v in enumerate(conc["rho"]):
        axD.text(i, v + (0.012 if v >= 0 else -0.02), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.6)
    axD.axhline(0, color="#111", lw=0.9)
    axD.set_xticks(xd)
    axD.set_xticklabels(conc["lbl"], fontsize=7.4)
    axD.set_ylim(-0.12, 0.28)
    axD.set_ylabel("Genome-Wide Spearman rho", fontsize=8.5)
    axD.set_title("Cross-Model NPM1 Signature Concordance", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axD, "d")

    return export_cci_figure(fig, FIGDIR, "Additional_FigS1_OriginCertificates_ExonDepth_Degron")


def render_s2() -> dict:
    """Additional Fig S2: AF3 Pentamer Target Chain Decomposition & fpocket Summary Across Constructs."""
    dec = pd.read_csv(ROOT / "phase3_mechanism/08_mechanism_v6_20261123/02_assembly_manual/analysis_assembly/postreview_target_decomposition_task.tsv", sep="\t")
    fp_sum = pd.read_csv(DATA / "fpocket_construct_summary.tsv", sep="\t")

    fig = plt.figure(figsize=(15.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

    axA = fig.add_subplot(gs[0, 0])
    grps = ["WT5", "WT4_TRUNC1", "WT4_FUSION1"]
    xa = np.arange(len(grps))
    m_other = [dec[dec["group"] == g]["other4_WT_core_CA_plddt"].mean() for g in grps]
    m_targ = [dec[dec["group"] == g]["target_core_CA_plddt"].mean() for g in grps]
    w = 0.34
    axA.bar(xa - w / 2, m_other, width=w, color=P["navy"], ec="#111", lw=0.6, label="Other 4 WT chains")
    axA.bar(xa + w / 2, m_targ, width=w, color=P["salmon"], ec="#111", lw=0.6, label="Target chain (5th chain)")
    for i in range(len(grps)):
        axA.text(i - w / 2, m_other[i] + 1.0, f"{m_other[i]:.1f}", ha="center", fontsize=7.4)
        axA.text(i + w / 2, m_targ[i] + 1.0, f"{m_targ[i]:.1f}", ha="center", fontsize=7.4)
    axA.set_xticks(xa)
    axA.set_xticklabels(["WT5", "4WT+Trunc1", "4WT+Fusion1"], fontsize=8.2)
    axA.set_ylim(60, 100)
    axA.set_ylabel("Core99 Mean CA pLDDT", fontsize=8.5)
    axA.legend(loc="lower left", fontsize=7.4, frameon=True)
    axA.set_title("AlphaFold3 Pentamer Core pLDDT by Chain", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axA, "a")

    axB = fig.add_subplot(gs[0, 1])
    p_other = [dec[dec["group"] == g]["other_native_edges_PAE_mean_A"].mean() for g in grps]
    p_targ = [dec[dec["group"] == g]["target_incident_native_PAE_mean_A"].mean() for g in grps]
    axB.bar(xa - w / 2, p_other, width=w, color=P["teal"], ec="#111", lw=0.6, label="WT-WT edges")
    axB.bar(xa + w / 2, p_targ, width=w, color=P["red"], ec="#111", lw=0.6, label="Target-incident edges")
    for i in range(len(grps)):
        axB.text(i - w / 2, p_other[i] + 0.15, f"{p_other[i]:.2f}", ha="center", fontsize=7.4)
        axB.text(i + w / 2, p_targ[i] + 0.15, f"{p_targ[i]:.2f}", ha="center", fontsize=7.4)
    axB.set_xticks(xa)
    axB.set_xticklabels(["WT5", "4WT+Trunc1", "4WT+Fusion1"], fontsize=8.2)
    axB.set_ylim(0, 10.2)
    axB.set_ylabel("Mean Cross-Chain Core PAE (A)", fontsize=8.5)
    axB.legend(loc="upper left", fontsize=7.4, frameon=True)
    axB.set_title("Cross-Chain Interface PAE Across Pentamers", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axB, "b")

    axC = fig.add_subplot(gs[1, 0])
    full_s = fp_sum[fp_sum["mode"] == "full"].sort_values("construct_group")
    xc = np.arange(len(full_s))
    axC.bar(xc - 0.18, full_s["max_druggability_all"], width=0.34, color=P["slate"], ec="#111", lw=0.6, label="All detected pockets")
    hc_vals = full_s["max_druggability_pLDDT_ge70"].fillna(0.0)
    axC.bar(xc + 0.18, hc_vals, width=0.34, color=P["navy"], ec="#111", lw=0.6, label="High-conf pockets (lining pLDDT >= 70)")
    axC.axhline(0.50, color=P["red"], ls="--", lw=1.1, label="Druggability cutoff (0.50)")
    axC.set_xticks(xc)
    axC.set_xticklabels(full_s["construct_group"], rotation=25, ha="right", fontsize=7.2)
    axC.set_ylim(0, 1.08)
    axC.set_ylabel("Max fpocket Druggability Score", fontsize=8.5)
    axC.legend(loc="upper right", fontsize=7.0, frameon=True)
    axC.set_title("Maximum fpocket Druggability Across Constructs", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axC, "c")

    axD = fig.add_subplot(gs[1, 1])
    axD.bar(xc - 0.18, full_s["n_pockets_drug_ge05_pLDDT_ge70"], width=0.34, color=P["teal"], ec="#111", lw=0.6, label="All pLDDT>=70 & Drug>=0.50 pockets")
    axD.bar(xc + 0.18, full_s["n_tail_junc_drug_ge05_pLDDT_ge70"], width=0.34, color=P["red"], ec="#111", lw=0.6, label="Tail / Junction pLDDT>=70 & Drug>=0.50")
    for i, r in enumerate(full_s.itertuples()):
        axD.text(i - 0.18, r.n_pockets_drug_ge05_pLDDT_ge70 + 0.25, str(r.n_pockets_drug_ge05_pLDDT_ge70), ha="center", fontsize=7.3)
        axD.text(i + 0.18, r.n_tail_junc_drug_ge05_pLDDT_ge70 + 0.25, str(r.n_tail_junc_drug_ge05_pLDDT_ge70), ha="center", fontsize=7.3, fontweight="bold", color="#8C1515")
    axD.annotate("Monomer-only coiled-coil\ncrevices (vanish in pentamer)", xy=(2.18, 6.2), xytext=(0.4, 13.5),
                 fontsize=7.0, color="#8C1515", arrowprops=dict(arrowstyle="->", color=P["red"], lw=0.8))
    axD.set_xticks(xc)
    axD.set_xticklabels(full_s["construct_group"], rotation=25, ha="right", fontsize=7.2)
    axD.set_ylim(0, max(5, full_s["n_pockets_drug_ge05_pLDDT_ge70"].max() + 5))
    axD.set_ylabel("Qualified Druggable Pocket Count", fontsize=8.5)
    axD.legend(loc="upper right", fontsize=7.0, frameon=True)
    axD.set_title("High-Confidence Druggable Pocket Counts", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axD, "d")

    return export_cci_figure(fig, FIGDIR, "Additional_FigS2_AF3_pLDDT_PAE_fpocket")


def render_s3() -> dict:
    """Additional Fig S3: Normal BM Static Reference & BCL11B Holdout Prediction Benchmark."""
    f05 = json.loads((ROOT / "phase5_manuscript/02_figures/source_data/F05.json").read_text(encoding="utf-8-sig"))
    bcl = pd.read_csv(ROOT / "phase4_virtual_lineage/06_recovery_v6_20261123/benchmark/evaluation_metrics.tsv", sep="\t")

    fig = plt.figure(figsize=(15.5, 8.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

    axA = fig.add_subplot(gs[0, 0])
    gates = pd.DataFrame(f05["gates"]).sort_values("state")
    xa = np.arange(len(gates))
    cols_a = [P["navy"] if "Donor_A" in d else P["amber"] for d in gates["donor_id"]]
    axA.bar(xa, gates["n_cells"], color=cols_a, ec="#111", lw=0.6)
    axA.set_xticks(xa)
    axA.set_xticklabels(gates["state"], rotation=30, ha="right", fontsize=7.2)
    axA.set_ylabel("Retained Cells (Total = 16,305)", fontsize=8.5)
    axA.set_title("Normal Bone Marrow FACS Gates (GSE117498)", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axA, "a")

    axB = fig.add_subplot(gs[0, 1])
    axB.bar(xa, gates["total_umi"] / 1e6, color=cols_a, ec="#111", lw=0.6)
    axB.set_xticks(xa)
    axB.set_xticklabels(gates["state"], rotation=30, ha="right", fontsize=7.2)
    axB.set_ylabel("Pseudobulk UMI (Millions; Total = 58.82M)", fontsize=8.5)
    axB.set_title("Donor Pseudobulk UMI Depth by Gate", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axB, "b")

    bcl_all = bcl[bcl["feature_set"] == "all_primary"].copy()
    models = ["no_change", "mean_effect", "simple_transfer", "training_shrunk_same_state_transfer"]
    mlbls = ["No Change\nBaseline", "Cross-State\nMean", "Same-State\nSimple", "Shrunk\nTransfer"]
    for st, ax, let in [("CD1a-", fig.add_subplot(gs[1, 0]), "c"), ("CD1a+", fig.add_subplot(gs[1, 1]), "d")]:
        sub = bcl_all[bcl_all["state"] == st].set_index("model")
        xm = np.arange(len(models))
        rmses = [float(sub.loc[m, "RMSE"]) for m in models]
        maes = [float(sub.loc[m, "MAE"]) for m in models]
        ax.bar(xm - 0.18, rmses, width=0.34, color=P["navy"], ec="#111", lw=0.6, label="RMSE (n=14,397 non-target)")
        ax.bar(xm + 0.18, maes, width=0.34, color=P["teal"], ec="#111", lw=0.6, label="MAE")
        for i, (r_v, m_v) in enumerate(zip(rmses, maes)):
            ax.text(i - 0.18, r_v + 0.015, f"{r_v:.3f}", ha="center", fontsize=6.9)
            ax.text(i + 0.18, m_v + 0.015, f"{m_v:.3f}", ha="center", fontsize=6.9)
        ax.set_xticks(xm)
        ax.set_xticklabels(mlbls, fontsize=7.6)
        ax.set_ylim(0, max(rmses) * 1.24)
        ax.set_ylabel("Error in Held-Out Pool 3 log2(1+CPM)", fontsize=8.3)
        ax.legend(loc="upper right", fontsize=7.1, frameon=True)
        st_lbl = "CD1a−" if st == "CD1a-" else "CD1a+"
        ax.set_title(f"BCL11B Holdout Benchmark ({st_lbl})", fontsize=9.0, fontweight="bold", pad=8)
        add_panel_label(ax, let)

    return export_cci_figure(fig, FIGDIR, "Additional_FigS3_BM_Thymus_BCL11B_Holdout")


def render_s4() -> dict:
    """Additional Fig S4: Complete 30 Blood-Only Stable Hits Bootstrap Intervals & Direction Stability."""
    top30 = pd.read_csv(DATA / "blood_only_top30_bootstrap_summary.tsv", sep="\t").sort_values(
        ["dual_track_tier", "bo_CV_spearman"], ascending=[True, False]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.8), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.35})
    y = np.arange(len(top30))
    ylabels = [f"{r['drug_id']} ({r['resource']})" for _, r in top30.iterrows()]

    ax1.barh(y - 0.17, top30["bo_ref_stab_frac"], height=0.33, color=P["teal"], ec="#111", lw=0.4, label="Reference composition stability (>=0.80)")
    ax1.barh(y + 0.17, top30["bo_boot_stab_frac"], height=0.33, color=P["navy"], ec="#111", lw=0.4, label="100-bootstrap direction stability (>=0.80)")
    ax1.axvline(0.80, color=P["red"], ls="--", lw=1.1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(ylabels, fontsize=7.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.12)
    ax1.set_xlabel("Direction Stability Fraction (SCH-ETP-01 < ETP Median)", fontsize=8.5)
    ax1.legend(loc="lower left", fontsize=7.3, frameon=True)
    ax1.set_title("Reference & Bootstrap Stability Across 30 Hits", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(ax1, "a")

    rank_mid = top30["bo_case_rank"]
    lo_r = np.maximum(0.0, rank_mid - top30["boot_etp_rank_q025"])
    hi_r = np.maximum(0.0, top30["boot_etp_rank_q975"] - rank_mid)
    cols_r = [P["forest"] if t == "TIER_A_STRICT_DUAL_TRACK_INTERSECTION" else P["navy"] for t in top30["dual_track_tier"]]
    for i in range(len(top30)):
        ax2.errorbar(rank_mid.iloc[i], i, xerr=[[lo_r.iloc[i]], [hi_r.iloc[i]]], fmt="o",
                     color=cols_r[i], capsize=3, ms=5.5, lw=1.4)
    ax2.axvline(2.0, color=P["red"], ls="--", lw=1.1, label="Top 2/7 ETP sensitivity threshold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(top30))
    ax2.invert_yaxis()
    ax2.set_xlim(0.5, 7.2)
    ax2.set_xticks(range(1, 8))
    ax2.set_xlabel("Predicted SCH-ETP-01 Sensitivity Rank Among 7 ETP-like Samples (95% Boot CI)", fontsize=8.2)
    ax2.legend(loc="lower right", fontsize=7.3, frameon=True)
    ax2.set_title("Bootstrap ETP-ALL Sensitivity Rank Precision", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(ax2, "b")

    return export_cci_figure(fig, FIGDIR, "Additional_FigS4_All30_Bootstrap_Stability")


def render_s5() -> dict:
    """Additional Fig S5 [3D-UPGRADED]: Flagship Docked Contacts, Gapped 100 ns Cα RMSF,
    and Ray-Traced PyMOL 3D 5-Timepoint (0->100 ns) MD Conformational Ensembles."""
    inter_df = pd.read_csv(P7B / "docking/key_interactions.tsv", sep="\t")
    ana_dir = P7B / "md/analysis"

    fig = plt.figure(figsize=(14.6, 14.0))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.05, 0.95, 1.05], hspace=0.40, wspace=0.28)

    # Panel a: Top pocket residue contact distances across 4 flagship docked poses
    axA = fig.add_subplot(gs[0, :])
    specs = [
        ("BCL2_6O0K", "Venetoclax", "BCL-2 + Venetoclax", P["navy"]),
        ("BCL2_6O0K", "Navitoclax", "BCL-2 + Navitoclax", P["blue"]),
        ("MEK1_1S9J_MgATP", "Trametinib", "MEK1·MgATP + Trametinib", P["red"]),
        ("MEK1_1S9J_MgATP", "PD0325901", "MEK1·MgATP + PD0325901", P["amber"]),
    ]
    rows_c = []
    for rec, lig, lbl, _ in specs:
        sub = inter_df[(inter_df["receptor"] == rec) & (inter_df["ligand"] == lig)].copy()
        sub["prio"] = sub["interaction_type"].map({"Metal_Mg_Coord": 0, "Cofactor_ATP": 1, "HBond": 2, "Halogen_or_Polar": 3, "Hydrophobic": 4}).fillna(5)
        sub = sub.sort_values(["prio", "min_dist_A"]).drop_duplicates("residue").head(6)
        for _, r in sub.iterrows():
            rows_c.append({"complex": lbl, "res": r["residue"], "dist": float(r["min_dist_A"]), "itype": r["interaction_type"]})
    cdf = pd.DataFrame(rows_c)
    itype_colors = {
        "HBond": P["navy"], "Cofactor_ATP": P["purple"], "Metal_Mg_Coord": P["red"],
        "Halogen_or_Polar": P["teal"], "Hydrophobic": P["grey"],
    }
    x_pos, x_lbl, group_centers = [], [], []
    cur = 0.0
    for _, _, lbl, gcol in specs:
        sub = cdf[cdf["complex"] == lbl]
        xs = np.arange(len(sub)) + cur
        for xi, (_, rr) in zip(xs, sub.iterrows()):
            c = itype_colors.get(rr["itype"], "#555555")
            axA.vlines(xi, 0, rr["dist"], color=c, lw=1.6, alpha=0.75)
            axA.scatter(xi, rr["dist"], color=c, s=52, zorder=4, edgecolors="#111111", linewidths=0.6)
            axA.text(xi, rr["dist"] + 0.09, f"{rr['dist']:.2f}", ha="center", va="bottom", fontsize=7.1)
            x_pos.append(xi)
            x_lbl.append(rr["res"])
        group_centers.append((xs.mean(), lbl, gcol))
        cur += len(sub) + 1.2
    axA.axhline(3.5, color="#666666", ls=":", lw=1.0)
    axA.set_xticks(x_pos)
    axA.set_xticklabels(x_lbl, rotation=38, ha="right", fontsize=7.8)
    axA.set_ylim(0, 4.55)
    axA.set_ylabel("Minimum Heavy-Atom Contact Distance (Å)")
    axA.set_title("Pocket Residue & Cofactor Contacts in Docked Poses", pad=18)
    for gx, glbl, gcol in group_centers:
        axA.text(gx, 4.22, glbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=gcol)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=itype_colors[k], markeredgecolor="#111111", markersize=6.5, label=k)
        for k in ["HBond", "Metal_Mg_Coord", "Cofactor_ATP", "Halogen_or_Polar", "Hydrophobic"]
        if k in set(cdf["itype"])
    ]
    handles.append(Line2D([0], [0], color="#666666", ls=":", lw=1.2, label="3.5 Å H-Bond Cutoff"))
    axA.legend(handles=handles, loc="lower right", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)
    add_panel_label(axA, "a", x=-0.06, y=1.07)

    # Panel b & c: Gapped 100 ns Cα RMSF for BCL-2 and MEK1 (Holo vs Apo)
    def plot_gapped(ax, rf_df: pd.DataFrame, col: str, ls: str, lbl: str) -> None:
        rs = rf_df["resSeq"].to_numpy(dtype=float)
        rv = rf_df["rmsf_A"].to_numpy(dtype=float)
        xs, ys = [], []
        for i in range(len(rs)):
            if i > 0 and (rs[i] - rs[i - 1]) > 1.5:
                xs.append(np.nan)
                ys.append(np.nan)
            xs.append(rs[i])
            ys.append(rv[i])
        ax.plot(xs, ys, color=col, ls=ls, lw=1.5, label=lbl)

    axB = fig.add_subplot(gs[1, 0])
    for tag, col, ls, lbl in [
        ("BCL2_6O0K__Apo", "#7F7F7F", "--", "BCL-2 Apo"),
        ("BCL2_6O0K__Venetoclax", P["navy"], "-", "+ Venetoclax"),
        ("BCL2_6O0K__Navitoclax", P["blue"], "-", "+ Navitoclax"),
    ]:
        plot_gapped(axB, pd.read_csv(ana_dir / f"rmsf_{tag}.tsv", sep="\t"), col, ls, lbl)
    axB.set_xlabel("BCL-2 Crystal Residue Index (6O0K)")
    axB.set_ylabel("Equilibrium Cα RMSF (Å)")
    axB.set_ylim(0, 4.2)
    axB.set_title("BCL-2 Equilibrium Cα Fluctuation (50–100 ns)")
    axB.legend(loc="upper right", frameon=True, fontsize=7.6)
    add_panel_label(axB, "b")

    axC = fig.add_subplot(gs[1, 1])
    for tag, col, ls, lbl in [
        ("MEK1_1S9J_MgATP__Apo", "#555555", "--", "MEK1·MgATP Apo"),
        ("MEK1_1S9J_MgATP__Trametinib", P["red"], "-", "+ Trametinib"),
        ("MEK1_1S9J_MgATP__PD0325901", P["amber"], "-", "+ PD0325901"),
    ]:
        plot_gapped(axC, pd.read_csv(ana_dir / f"rmsf_{tag}.tsv", sep="\t"), col, ls, lbl)
    axC.set_xlabel("MEK1 Crystal Residue Index (1S9J)")
    axC.set_ylabel("Equilibrium Cα RMSF (Å)")
    axC.set_ylim(0, 4.2)
    axC.set_title("MEK1·MgATP Equilibrium Cα Fluctuation (50–100 ns)")
    axC.legend(loc="upper right", frameon=True, fontsize=7.6)
    add_panel_label(axC, "c")

    # Panel d & e: PyMOL 3D 5-Timepoint (0, 25, 50, 75, 100 ns) Superposed MD Ensembles
    md_df = pd.read_csv(ana_dir / "md_and_mmgbsa_summary.tsv", sep="\t").set_index("tag")
    r_v = md_df.loc["BCL2_6O0K__Venetoclax"]
    r_t = md_df.loc["MEK1_1S9J_MgATP__Trametinib"]
    tp_legend = [
        Line2D([0], [0], color="#9EC9E0", lw=3.0, label="0 ns"),
        Line2D([0], [0], color="#4DBAD6", lw=3.0, label="25 ns"),
        Line2D([0], [0], color="#00A187", lw=3.0, label="50 ns"),
        Line2D([0], [0], color="#F29C80", lw=3.0, label="75 ns"),
        Line2D([0], [0], color="#B2172B", lw=3.2, label="100 ns"),
    ]
    for col_i, (img_name, pnl, title_s, badge_s, ec_col) in enumerate([
        (
            "md100ns_ensemble_bcl2_3d.png",
            "d",
            "BCL-2 + Venetoclax MD Ensemble (0–100 ns)",
            (
                f"Equilibrium Ligand RMSD: {r_v['eq_ligand_rmsd_mean_A']:.2f} ± {r_v['eq_ligand_rmsd_sd_A']:.2f} Å\n"
                f"Backbone RMSD: {r_v['eq_backbone_rmsd_mean_A']:.2f} ± {r_v['eq_backbone_rmsd_sd_A']:.2f} Å"
            ),
            P["navy"],
        ),
        (
            "md100ns_ensemble_mek1_3d.png",
            "e",
            "MEK1·MgATP + Trametinib MD Ensemble (0–100 ns)",
            (
                f"Equilibrium Ligand RMSD: {r_t['eq_ligand_rmsd_mean_A']:.2f} ± {r_t['eq_ligand_rmsd_sd_A']:.2f} Å\n"
                f"Backbone RMSD: {r_t['eq_backbone_rmsd_mean_A']:.2f} ± {r_t['eq_backbone_rmsd_sd_A']:.2f} Å | ATP retained"
            ),
            P["red"],
        ),
    ]):
        axE = fig.add_subplot(gs[2, col_i])
        axE.imshow(load_trimmed_png(R3D / img_name, pad=6))
        axE.set_xticks([])
        axE.set_yticks([])
        for sp in axE.spines.values():
            sp.set_visible(True)
            sp.set_color("#D0D7DE")
            sp.set_linewidth(0.9)
        axE.text(0.025, 0.96, badge_s, transform=axE.transAxes, ha="left", va="top", fontsize=7.2, fontweight="bold",
                 color=ec_col, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=ec_col, alpha=0.92))
        axE.legend(handles=tp_legend, loc="lower center", ncol=5, fontsize=6.9, frameon=True, facecolor="white", framealpha=0.93)
        axE.set_title(title_s, fontsize=9.1, fontweight="bold", pad=8)
        add_panel_label(axE, pnl, x=-0.06, y=1.05)

    return export_cci_figure(fig, FIGDIR, "Additional_FigS5_DockingContacts_and_RMSF")


def render_s6() -> dict:
    """Additional Fig S6: Pediatric ADMET Permeability Space & Medicinal Chemistry Scorecard."""
    admet_df = pd.read_csv(P7B / "admet/pediatric_admet_profile.tsv", sep="\t")
    fig = plt.figure(figsize=(14.0, 6.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    axA = fig.add_subplot(gs[0, 0])
    axA.add_patch(Rectangle((0, -0.5), 140.0, 6.1, facecolor="#E6F4FA", edgecolor=P["blue"], lw=1.1, ls="--", alpha=0.6, label="Oral/Veber HIA Zone (TPSA <= 140 Å², cLogP <= 5.6)"))
    axA.add_patch(Rectangle((0, 1.0), 90.0, 4.0, facecolor="#FFF4D6", edgecolor=P["amber"], lw=1.1, ls="-.", alpha=0.75, label="CNS/BBB Permissive Core (TPSA <= 90 Å²)"))

    role_colors = {
        "BCL2": P["navy"], "BCL2/BCL-XL": P["blue"], "MEK1/2": P["red"],
        "DNMT1": P["teal"], "Nucleoside/RRM1": P["forest"], "HDAC": P["grey"], "Tubulin": "#AAAAAA",
    }
    label_offsets = {
        "Venetoclax": (-14, -14), "Navitoclax": (-14, -14), "ABT-737": (10, -4),
        "Trametinib": (10, 4), "PD0325901": (-18, -22), "Selumetinib": (-20, 14),
        "PD318088": (10, -2), "Decitabine": (-54, 4), "Fludarabine": (10, -4),
        "Belinostat": (10, -2), "Docetaxel": (-24, 10),
    }

    for _, r in admet_df.iterrows():
        nm = r["drug_name"]
        col = role_colors.get(r["target_class"], "#555555")
        sz = max(45.0, float(r["MW"]) / 4.2)
        marker = "o" if bool(r["BOILED_Egg_HIA_Passive"]) else "s"
        axA.scatter(r["TPSA"], r["cLogP"], s=sz, color=col, marker=marker, edgecolors="#111111", linewidths=0.8, zorder=5)
        dx, dy = label_offsets.get(nm, (7, 4))
        axA.annotate(nm, (r["TPSA"], r["cLogP"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.8, fontweight="bold" if nm in ("Venetoclax", "Trametinib", "PD0325901", "Selumetinib", "Navitoclax") else "normal",
                     arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#555555"} if (abs(dx) > 16 or abs(dy) > 10) else None)

    axA.axvline(140.0, color="#666666", lw=0.8, ls=":")
    axA.axhline(5.0, color="#666666", lw=0.8, ls=":")
    axA.set_xlim(62, 248)
    axA.set_ylim(-3.6, 10.4)
    axA.set_xlabel("Topological Polar Surface Area, TPSA (Å²)")
    axA.set_ylabel("Consensus Lipophilicity (RDKit cLogP)")
    axA.set_title("Physicochemical Permeability & Drug-Likeness Space", pad=10)
    axA.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)
    add_panel_label(axA, "a", x=-0.10, y=1.06)

    axB = fig.add_subplot(gs[0, 1])
    ordered = admet_df.reset_index(drop=True)
    metrics = pd.DataFrame({
        "QED": ordered["QED"].astype(float).to_numpy(),
        "Sp3": ordered["Fsp3"].astype(float).to_numpy(),
        "Lipinski\nPass": np.clip(1.0 - ordered["Lipinski_Violations"].astype(float).to_numpy() / 3.0, 0.0, 1.0),
        "Solub.\n(Norm)": np.clip((ordered["ESOL_LogS"].astype(float).to_numpy() + 11.0) / 11.0, 0.0, 1.0),
        "Passive\nHIA": ordered["BOILED_Egg_HIA_Passive"].astype(float).to_numpy(),
        "PAINS=0\nClean": (ordered["PAINS_Alerts"].astype(int).to_numpy() == 0).astype(float),
    }, index=ordered["drug_name"].tolist())

    im = axB.imshow(metrics.values, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    for edge in np.arange(-0.5, metrics.shape[1] + 0.5, 1.0):
        axB.axvline(edge, color="white", lw=1.2)
    for edge in np.arange(-0.5, metrics.shape[0] + 0.5, 1.0):
        axB.axhline(edge, color="white", lw=1.2)
    axB.set_xticks(np.arange(metrics.shape[1]))
    axB.set_xticklabels(metrics.columns, fontsize=8.0, fontweight="bold")
    axB.set_yticks(np.arange(len(ordered)))
    axB.set_yticklabels(ordered["drug_name"], fontsize=8.2)
    raw_texts = [
        [f"{r['QED']:.2f}", f"{r['Fsp3']:.2f}", f"V={int(r['Lipinski_Violations'])}", f"{r['ESOL_LogS']:.1f}",
         "Yes" if bool(r["BOILED_Egg_HIA_Passive"]) else "No", "0" if int(r["PAINS_Alerts"]) == 0 else str(r["PAINS_Alerts"])]
        for _, r in ordered.iterrows()
    ]
    for i in range(metrics.shape[0]):
        for j in range(metrics.shape[1]):
            v = metrics.values[i, j]
            col = "white" if (v <= 0.22 or v >= 0.85) else "#111111"
            axB.text(j, i, raw_texts[i][j], ha="center", va="center", fontsize=7.6, color=col, fontweight="bold" if j in (0, 2, 5) else "normal")
    cbar = fig.colorbar(im, ax=axB, fraction=0.055, pad=0.04)
    cbar.set_label("Normalized Favorable Score (0 -> 1)", fontsize=8.0)
    axB.set_title("Pediatric Medicinal Chemistry & PAINS Scorecard", pad=10)
    add_panel_label(axB, "b", x=-0.16, y=1.06)

    return export_cci_figure(fig, FIGDIR, "Additional_FigS6_Pediatric_ADMET_Matrix")


def main() -> int:
    meta = {
        "Additional_FigS1": render_s1(),
        "Additional_FigS2": render_s2(),
        "Additional_FigS3": render_s3(),
        "Additional_FigS4": render_s4(),
        "Additional_FigS5": render_s5(),
        "Additional_FigS6": render_s6(),
    }
    print(json.dumps({
        "additional_figures_rendered": list(meta.keys()),
        "png_bytes": {k: v["png"]["bytes"] for k, v in meta.items()},
        "tiff_bytes": {k: v["tiff"]["bytes"] for k, v in meta.items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
