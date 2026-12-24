# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

r"""Phase 8 Step 2A: Render 7 Polished BMC Cancer Cell International Main Figures (Fig 1 - Fig 7).

Strictly anchored to frozen Phase 1-7A and Phase 7B data + clinical_update_hooks.json.
Enforces strict BMC de-identification (relative Day 0 / Day 19 / Day 38 / Day 58 only; zero calendar dates),
lowercase bold panel labels (a, b, c, ...), and exports 300 DPI PNG + 300 DPI LZW TIFF + Vector PDF.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import matplotlib.image as mpimg
from matplotlib.lines import Line2D
import mpl_toolkits.mplot3d  # noqa: F401
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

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


def load_trimmed_png(path: Path, pad: int = 18) -> np.ndarray:
    """Load PNG and trim excess near-white outer margin cleanly."""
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


def render_fig1() -> dict:
    """Fig 1: Clinical-molecular establishment, 710x LAMC3 hijacking, t(5;9) 3' ABL1 mechanism,
    authentic QX200 ddPCR 2D plot, and de-identified longitudinal MRD clearance."""
    f01 = json.loads((ROOT / "phase5_manuscript/02_figures/source_data/F01.json").read_text(encoding="utf-8-sig"))
    hooks = json.loads((P8 / "clinical_update_hooks.json").read_text(encoding="utf-8"))
    exon_df = pd.read_csv(ROOT / "fusion/full_sample_report_exon_coverage.tsv", sep="\t")
    ddpcr_img = mpimg.imread(str(DATA / "ddpcr_qx200_2d_deidentified.png"))

    fig = plt.figure(figsize=(16.5, 10.8))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.08, 1.0], hspace=0.40, wspace=0.48)

    # Panel a: Fusion ORF architecture & 32 strict origin certificates
    axA = fig.add_subplot(gs[0, 0:2])
    axA.set_xlim(0, 565)
    axA.set_ylim(-0.3, 4.55)
    y_wt = 3.72
    axA.add_patch(patches.FancyBboxPatch((0, y_wt - 0.18), 118, 0.36, boxstyle="round,pad=0.02", fc=P["navy"], ec="#111", lw=0.7))
    axA.add_patch(patches.FancyBboxPatch((118, y_wt - 0.18), 125, 0.36, boxstyle="round,pad=0.02", fc="#8DA0CB", ec="#111", lw=0.7))
    axA.add_patch(patches.FancyBboxPatch((243, y_wt - 0.18), 51, 0.36, boxstyle="round,pad=0.02", fc=P["red"], ec="#111", lw=0.7))
    axA.text(59, y_wt, "OlD (15-118)", ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
    axA.text(180, y_wt, "Acidic/NLS", ha="center", va="center", color="#111", fontsize=6.8)
    axA.text(268, y_wt, "NoLS", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    axA.text(302, y_wt, "WT NPM1 (294 aa)", va="center", fontsize=7.6, fontweight="bold")

    y_fu = 2.82
    axA.add_patch(patches.FancyBboxPatch((0, y_fu - 0.18), 118, 0.36, boxstyle="round,pad=0.02", fc=P["navy"], ec="#111", lw=0.7))
    axA.add_patch(patches.FancyBboxPatch((118, y_fu - 0.18), 105, 0.36, boxstyle="round,pad=0.02", fc="#8DA0CB", ec="#111", lw=0.7))
    axA.add_patch(patches.FancyBboxPatch((223, y_fu - 0.18), 316, 0.36, boxstyle="round,pad=0.02", fc=P["teal"], ec="#111", lw=0.7))
    axA.plot([223, 223], [y_fu - 0.21, y_fu + 0.30], color="#B2182B", ls="--", lw=1.2)
    axA.text(223, y_fu + 0.34, "K223|P224 (e8->e23)\n5:170827929 -> 9:133954536", ha="center", va="bottom", fontsize=6.8, color="#8C1515", fontweight="bold")
    axA.text(381, y_fu, "LAMC3 (1260-1575; Coiled-coil 77/316 aa)", ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
    axA.text(2, y_fu - 0.36, "539 aa in-frame | Arriba 54/113/31 | STAR-Fusion 260J/29S (FFPM 2.90) | FI 271J/34S (FFPM 3.06)", fontsize=6.5, color="#333333")

    insA = axA.inset_axes([0.10, 0.05, 0.85, 0.42])
    pts = pd.DataFrame(f01["certificate_points"])
    jit_x = np.random.default_rng(7).uniform(-0.18, 0.18, size=len(pts))
    insA.scatter(pts["P27_margin"] + jit_x, pts["P7_margin"], s=18, alpha=0.82, color=P["navy"], edgecolors="white", lw=0.35)
    insA.axvline(3, color=P["red"], ls="--", lw=0.9)
    insA.axhline(3, color=P["red"], ls="--", lw=0.9)
    insA.set_xlabel("Edit distance advantage vs. NPM1P27", fontsize=7.2)
    insA.set_ylabel("vs. NPM1P7", fontsize=7.2)
    insA.set_title("Native-Origin Reads vs. NPM1P7/P27", fontsize=7.6, fontweight="bold", pad=2)
    insA.tick_params(labelsize=6.8)
    insA.spines["top"].set_visible(False)
    insA.spines["right"].set_visible(False)

    axA.axis("off")
    axA.set_title("NPM1::LAMC3 Architecture & Origin Verification", fontsize=9.2, fontweight="bold", pad=12)
    add_panel_label(axA, "a", x=-0.04, y=1.05)

    # Panel b: LAMC3 Exon Coverage Cliff
    axB = fig.add_subplot(gs[0, 2:4])
    lam = exon_df[exon_df["gene"] == "LAMC3"].sort_values("exon_rank")
    colors_b = [P["grey"] if r < 23 else P["red"] for r in lam["exon_rank"]]
    axB.bar(lam["exon_rank"], lam["mean_base_depth"], color=colors_b, edgecolor="#222", lw=0.4, width=0.75)
    axB.axvline(22.5, color="#111111", ls="--", lw=1.1)
    axB.axvspan(22.5, 28.8, color="#FEE0D2", alpha=0.35, zorder=0)
    axB.text(11.5, 290, "Exons 1-22 (lost 5')\nMean depth = 0.22x\nCoverage = 16.6%", ha="center", va="top", fontsize=7.6, color="#444444",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F5F5F5", ec="#CCCCCC"))
    axB.text(25.5, 345, "Exons 23-28 (retained 3')\nMean = 158.83x (100% cov)\n710x exon-depth jump", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#8C1515",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec="#E64B35"))
    axB.set_xlim(0.2, 28.8)
    axB.set_ylim(0, 385)
    axB.set_xlabel("LAMC3 Exon (ENST00000361069.4)", fontsize=8.5)
    axB.set_ylabel("Mean Base Depth (STAR primary BAM)", fontsize=8.5)
    axB.set_title("NPM1 Promoter Hijacking of 3′ LAMC3 Exons", fontsize=9.2, fontweight="bold", pad=12)
    add_panel_label(axB, "b", x=-0.14, y=1.05)

    # Panel c: Genomic Proximity Mechanism + Authentic De-identified Clinical FISH Micrographs
    axC = fig.add_subplot(gs[0, 4:6])
    axC.set_xlim(0, 10.2)
    axC.set_ylim(0, 10.4)
    axC.text(0.2, 9.75, "Normal chr9q34.12 (GRCh37)", fontsize=7.6, fontweight="bold", color="#222")
    axC.plot([0.4, 9.8], [9.0, 9.0], color="#333", lw=2.3)
    axC.add_patch(patches.Rectangle((0.6, 8.60), 2.1, 0.80, fc=P["teal"], ec="#111", lw=0.7))
    axC.add_patch(patches.Rectangle((2.85, 8.60), 2.25, 0.80, fc=P["red"], ec="#111", lw=0.7))
    axC.text(1.65, 9.0, "5' ABL1", ha="center", va="center", color="white", fontsize=6.9, fontweight="bold")
    axC.text(3.975, 9.0, "3' ABL1", ha="center", va="center", color="white", fontsize=6.9, fontweight="bold")
    axC.add_patch(patches.Rectangle((5.15, 8.68), 2.1, 0.64, fc="#FC9272", ec="#8C1515", lw=0.8, ls="--"))
    axC.text(6.20, 9.0, "3' tail", ha="center", va="center", color="#6B0F0F", fontsize=6.9, fontweight="bold")
    axC.plot([7.25, 7.25], [8.15, 9.65], color="#B2182B", ls="--", lw=1.2)
    axC.add_patch(patches.Rectangle((7.25, 8.60), 2.35, 0.80, fc=P["navy"], ec="#111", lw=0.7))
    axC.text(8.425, 9.0, "LAMC3 e23-28", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    axC.annotate("", xy=(7.25, 8.05), xytext=(5.15, 8.05), arrowprops=dict(arrowstyle="<->", color="#111", lw=0.9))
    axC.text(6.20, 7.82, "191.5 kb downstream of ABL1 (chr9:133,954,536)", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#8C1515")

    axC.text(0.2, 6.72, "Cryptic t(5;9)(q35.1;q34.12) Signal Reconciliation & Primary Clinical FISH", fontsize=7.3, fontweight="bold", color="#222")
    axC.add_patch(patches.FancyBboxPatch((0.30, 5.00), 4.55, 1.45, boxstyle="round,pad=0.12", fc="#F7FBFF", ec=P["navy"], lw=0.8))
    axC.text(2.575, 6.18, "Intact ABL1 allele x2", ha="center", va="center", fontsize=7.0, fontweight="bold", color=P["navy"])
    axC.text(2.575, 5.66, "(5'/3' ABL1 colocalized) x2", ha="center", va="center", fontsize=6.7)
    axC.text(2.575, 5.20, "RNA: 0 ABL1 fusions (NUP214::ABL1 neg)", ha="center", va="center", fontsize=6.3, color="#333")

    axC.add_patch(patches.FancyBboxPatch((5.10, 5.00), 4.80, 1.45, boxstyle="round,pad=0.12", fc="#FFF5F0", ec=P["red"], lw=0.8))
    axC.text(7.50, 6.18, "Translocated distal 3' tail on der(5)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#8C1515")
    axC.text(7.50, 5.66, "+1 small 3' ABL1: 78.6% (236/300)", ha="center", va="center", fontsize=6.6)
    axC.text(7.50, 5.20, "+1 dim ABL1 (BCR/ABL1): 71.3% (214/300)", ha="center", va="center", fontsize=6.4, color="#333")

    # Embed authentic de-identified clinical FISH micrographs (strictly cropped fluorescence nuclei only)
    fish1 = mpimg.imread(str(FIGDIR / "clinical_fish_crops/fish_abl1_breakapart_dx_clean.png"))
    fish2 = mpimg.imread(str(FIGDIR / "clinical_fish_crops/fish_bcr_abl1_dx_clean.png"))
    ins_f1 = axC.inset_axes([0.03, 0.11, 0.45, 0.34])
    ins_f1.imshow(fish1)
    ins_f1.set_xticks([]); ins_f1.set_yticks([])
    for sp in ins_f1.spines.values():
        sp.set_color("#444444"); sp.set_linewidth(0.8)
    axC.text(2.60, 0.90, "ABL1 Break-Apart (Day 0: 78.6%)\n5' ABL1 (red) | 3' ABL1 (green)", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#222")

    ins_f2 = axC.inset_axes([0.52, 0.11, 0.45, 0.34])
    ins_f2.imshow(fish2)
    ins_f2.set_xticks([]); ins_f2.set_yticks([])
    for sp in ins_f2.spines.values():
        sp.set_color("#444444"); sp.set_linewidth(0.8)
    axC.text(7.55, 0.90, "BCR/ABL1 Dual-Color (Day 0: 71.3%)\nABL1 (red dim) | BCR (green)", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#222")

    axC.axis("off")
    axC.set_title("Bystander 3′ ABL1 FISH Mechanism & Primary Micrographs", fontsize=9.2, fontweight="bold", pad=12)
    add_panel_label(axC, "c", x=-0.04, y=1.05)

    # Panel d: Authentic De-identified QX200 ddPCR 2D Plot
    axD = fig.add_subplot(gs[1, 0:3])
    axD.imshow(ddpcr_img)
    axD.set_xticks([])
    axD.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        axD.spines[sp].set_visible(True)
        axD.spines[sp].set_color("#888888")
        axD.spines[sp].set_linewidth(0.8)
    axD.set_title("Cross-Breakpoint ddPCR Quantification (Day 38)", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axD, "d", x=-0.04, y=1.05)

    # Panel e: De-identified Longitudinal Clonal Clearance driven by clinical_update_hooks.json
    axE = fig.add_subplot(gs[1, 3:6])
    lpts = pd.DataFrame(hooks["verified_treatment_and_kinetics"]["longitudinal_points"])
    dd_sub = lpts[lpts["ddpcr_ratio_pct"].notna()]
    l1 = axE.plot(dd_sub["day"], dd_sub["ddpcr_ratio_pct"], "-o", color=P["red"], lw=2.3, ms=7.2, label="ddPCR NPM1::LAMC3 / ABL1 (%) [left]")[0]
    axE.annotate("288.04%\n(Day 0 Dx)", xy=(0, 288.04), xytext=(3.8, 270), fontsize=7.4, fontweight="bold", color=P["red"])
    axE.annotate("D38 ddPCR: 12.44% (-95.7%, 23.2x)\nMorph 0% | 300c FISH 0/300 | Flow 0.4%",
                 xy=(38, 12.44), xytext=(26.0, 152), fontsize=6.8, fontweight="bold", color=P["red"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F0", ec=P["red"], lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=P["red"], lw=1.0))
    axE.set_ylabel("ddPCR Fusion / ABL1 Ratio (%)", fontsize=8.5, color=P["red"])
    axE.tick_params(axis="y", labelcolor=P["red"])
    axE.set_ylim(-15, 338)
    axE.set_xlim(-3, 63)
    axE.set_xticks([0, 19, 38, 58])
    axE.set_xticklabels(["Day 0\n(Dx)", "Day 19\n(Mid-Ind)", "Day 38\n(End-Ind)", "Day 58\n(Post-CAT)"], fontsize=7.6)
    axE.set_xlabel("Relative Treatment Timeline from Diagnostic Marrow (Day 0)", fontsize=8.5)

    axE2 = axE.twinx()
    axE2.spines["top"].set_visible(False)
    m_sub = lpts[lpts["morph_blasts_pct"].notna()]
    f_sub = lpts[lpts["flow_blasts_pct"].notna()]
    fi_sub = lpts[lpts["fish_3prime_abl1_pct"].notna()]
    l2 = axE2.plot(m_sub["day"], m_sub["morph_blasts_pct"], "--s", color=P["navy"], lw=1.6, ms=5.8, label="Morphology Blasts (%) [right]")[0]
    l3 = axE2.plot(f_sub["day"], f_sub["flow_blasts_pct"], ":^", color=P["teal"], lw=1.8, ms=6.2, label="Flow Blasts / MRD (%) [right]")[0]
    l4 = axE2.plot(fi_sub["day"], fi_sub["fish_3prime_abl1_pct"], "-.D", color=P["amber"], lw=1.5, ms=5.3, label="3' ABL1 FISH (%) [right]")[0]
    axE2.annotate("D58 Post-CAT:\nddPCR 2.13% (-99.3%, 135.2x)\nMorph 0% | Flow 0.02%\n1,000c FISH 0.6% (6/1,000)",
                  xy=(58, 0.6), xytext=(37.0, 21.0), fontsize=6.7, fontweight="bold", color=P["navy"],
                  bbox=dict(boxstyle="round,pad=0.22", fc="#F7FBFF", ec=P["navy"], lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=P["navy"], lw=0.9))
    axE2.set_ylabel("Marrow Blast / Flow MRD / FISH (%)", fontsize=8.4, color=P["navy"])
    axE2.tick_params(axis="y", labelcolor=P["navy"])
    axE2.set_ylim(-5, 106)

    axE.axvspan(2, 6, color="#E0ECF4", alpha=0.55)
    axE.axvspan(6, 38, color="#E5F5E0", alpha=0.45)
    axE.axvspan(38, 58, color="#F2E6F7", alpha=0.48)
    axE.text(4, 314, "Dex", ha="center", fontsize=6.8, color="#333", fontweight="bold")
    axE.text(22, 314, "VCR + Dex + Ven + PEG-ASP", ha="center", fontsize=6.9, color="#115726", fontweight="bold")
    axE.text(48, 314, "CAT + PEG-ASP", ha="center", fontsize=6.9, color="#4A1486", fontweight="bold")

    lines = [l1, l2, l3, l4]
    labels = [ln.get_label() for ln in lines]
    axE.legend(lines, labels, loc="upper right", bbox_to_anchor=(0.99, 0.89), fontsize=6.8, frameon=True, facecolor="white", framealpha=0.94)
    axE.set_title("Multimodal Longitudinal MRD Clearance (Days 0–58)", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axE, "e", x=-0.12, y=1.05)

    return export_cci_figure(fig, FIGDIR, "Fig1_Clinical_Molecular_ddPCR_FISH")


def render_fig2() -> dict:
    """Fig 2: Hematopoietic transcriptome context (ALLCatchR2, Normal BM/Thymus vs Hijacked LAMC3,
    GSE243914 NPM1 fusion signature exclusion, and public 0/24 screen + PE51 blind spot)."""
    allc_star = pd.read_csv(ROOT / "expression/allcatchr2_star/ALLCatchR2_predictions.tsv", sep="\t").iloc[0]
    allc_sal = pd.read_csv(ROOT / "expression/allcatchr2_salmon/ALLCatchR2_predictions.tsv", sep="\t").iloc[0]
    hem = pd.read_csv(DATA / "hematopoietic_npm1_lamc3_expression.tsv", sep="\t")
    th_dist = pd.read_csv(ROOT / "phase4_virtual_lineage/07_thymus_projection_20261123/state_program_distance.tsv", sep="\t")
    f04 = json.loads((ROOT / "phase5_manuscript/02_figures/source_data/F04.json").read_text(encoding="utf-8-sig"))
    pe_df = pd.read_csv(ROOT / "phase3_mechanism/08_mechanism_v6_20261123/04_public_audit/anchor_readlength_technical_retention.tsv", sep="\t")

    fig = plt.figure(figsize=(16.2, 10.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28)

    # Panel a: ALLCatchR2 classification + Co-occurring genomic background
    axA = fig.add_subplot(gs[0, 0])
    cats = ["Immature T-ALL\n(ETP-like)", "C12 (MED12/\nHOXA13)", "C13 (NUP214/\nMLLT10/KMT2A)", "Predicted\nBlast Frac."]
    star_v = [
        float(allc_star["Immature T-ALL (ETP-like)"]),
        float(allc_star["C12 (MED12, HOXA13, ZFP36L2, CH-related)"]),
        float(allc_star["C13 (NUP214, MLLT10, KMT2A)"]),
        float(allc_star["Predicted_Blast_Fraction"]) / 100.0 if "Predicted_Blast_Fraction" in allc_star else 0.6724,
    ]
    sal_v = [
        float(allc_sal["Immature T-ALL (ETP-like)"]),
        float(allc_sal["C12 (MED12, HOXA13, ZFP36L2, CH-related)"]),
        float(allc_sal["C13 (NUP214, MLLT10, KMT2A)"]),
        float(allc_sal["Predicted_Blast_Fraction"]) / 100.0 if "Predicted_Blast_Fraction" in allc_sal else 0.6925,
    ]
    x = np.arange(len(cats))
    w = 0.33
    b1 = axA.bar(x - w / 2, star_v, width=w, color=P["navy"], ec="#111", lw=0.6, label="STAR raw counts")
    b2 = axA.bar(x + w / 2, sal_v, width=w, color=P["blue"], ec="#111", lw=0.6, label="Salmon counts")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.1)
    axA.set_xticks(x)
    axA.set_xticklabels(cats, fontsize=7.8)
    axA.set_ylim(0, 1.18)
    axA.set_ylabel("ALLCatchR2 Score / Fraction", fontsize=8.5)
    axA.legend(loc="upper right", fontsize=7.5, frameon=True)
    axA.text(0.02, 0.56,
             "Co-occurring Background (strictly preserved):\n"
             "- Karyotype: 46,XX,del(12)(p13p12)[19]/46,XX[1] | TEL loss: 86.6%\n"
             "- RNA VUS (NH1/BQ>=20): SUZ12 p.D665Y (20.3%), VCAM1 V430M (45.7%),\n"
             "  KIAA1715 R251* (2.6%), RP11-22B23.1::ITPR2 (FFPM 0.211)\n"
             "- Negative driver screens: NUP214::ABL1, SET::NUP214, KMT2A::MLLT10",
             transform=axA.transAxes, va="top", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F7F7F7", ec="#CCCCCC"))
    axA.set_title("ETP-Like Subtype Classification & Genomic Context", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axA, "a")

    # Panel b: Normal Hematopoietic NPM1 High vs LAMC3 Silence vs SCH_ETP_01 Hijacking + Side Thymus DN(Q)
    gsB = gs[0, 1].subgridspec(1, 2, width_ratios=[2.15, 1.0], wspace=0.36)
    axB = fig.add_subplot(gsB[0, 0])
    th_order = ["ETP", "DN(early)", "DN(P)", "DN(Q)", "DP(P)", "DP(Q)", "αβT(entry)"]

    groups_plot = []
    for g in ["HSC", "MPP", "MLP", "CMP", "GMP"]:
        sub = hem[(hem["cohort"] == "Normal_BM_GSE117498") & (hem["group_or_state"] == g)]
        groups_plot.append((f"BM:{g}", float(sub[sub["gene_symbol"] == "NPM1"]["log2_val_plus1"].median()), float(sub[sub["gene_symbol"] == "LAMC3"]["log2_val_plus1"].median())))
    for g in th_order:
        sub = hem[(hem["cohort"] == "Normal_Thymus_Park_primary20") & (hem["group_or_state"] == g)]
        lbl = "Thy:abT" if "αβT" in g else f"Thy:{g}"
        groups_plot.append((lbl, float(sub[sub["gene_symbol"] == "NPM1"]["log2_val_plus1"].median()), float(sub[sub["gene_symbol"] == "LAMC3"]["log2_val_plus1"].median())))
    for g, lbl in [("Disease_Other_T_ALL", "T-ALL(18)"), ("Disease_ETP_ALL", "ETP(6)"), ("SCH_ETP_01_Case", "SCH-ETP-01")]:
        sub = hem[(hem["cohort"] == "Leukemia_SamePipeline_Salmon_TPM") & (hem["group_or_state"] == g)]
        groups_plot.append((lbl, float(sub[sub["gene_symbol"] == "NPM1"]["log2_val_plus1"].median()), float(sub[sub["gene_symbol"] == "LAMC3"]["log2_val_plus1"].median())))

    xg = np.arange(len(groups_plot))
    w = 0.38
    npm_vals = [t[1] for t in groups_plot]
    lam_vals = [t[2] for t in groups_plot]
    axB.bar(xg - w / 2, npm_vals, width=w, color=P["navy"], ec="#111", lw=0.45, label="NPM1 (log2[CPM/TPM+1])")
    bar_cols = [P["grey"]] * (len(groups_plot) - 1) + [P["red"]]
    axB.bar(xg + w / 2, lam_vals, width=w, color=bar_cols, ec="#111", lw=0.45, label="LAMC3 (0.000 thymus med)")
    axB.axvline(4.5, color="#888", ls=":", lw=0.9)
    axB.axvline(11.5, color="#111", ls="--", lw=1.0)
    # Visual fix: place SCH-ETP-01 3.38 annotation above NPM1 bar at y=9.6 with clean leader arrow (zero bar overlap or border clipping)
    axB.annotate("SCH-ETP-01\nLAMC3: 3.38", xy=(len(groups_plot) - 1 + w / 2, lam_vals[-1]),
                 xytext=(len(groups_plot) - 1.35, 9.6), ha="center", fontsize=6.8, fontweight="bold", color="#8C1515",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F0", ec=P["red"]),
                 arrowprops=dict(arrowstyle="->", color=P["red"], lw=1.0, connectionstyle="arc3,rad=-0.18"))
    axB.set_xticks(xg)
    axB.set_xticklabels([t[0] for t in groups_plot], rotation=42, ha="right", fontsize=6.4)
    axB.set_xlim(-0.7, len(groups_plot) + 0.15)
    axB.set_ylim(0, 15.2)
    axB.set_ylabel("log2(CPM + 1) / log2(TPM + 1)", fontsize=7.8)
    axB.legend(loc="upper left", fontsize=6.6, frameon=True)
    axB.set_title("NPM1 vs. LAMC3 Across Hematopoiesis", fontsize=8.8, fontweight="bold", pad=10)
    add_panel_label(axB, "b", x=-0.16, y=1.06)

    axB2 = fig.add_subplot(gsB[0, 1])
    th_p = th_dist[(th_dist["age_panel"] == "postnatal") & (th_dist["analysis"] == "primary")].sort_values("distance")
    y_i = np.arange(len(th_p))
    cols_i = [P["teal"] if i == 0 else P["slate"] for i in range(len(th_p))]
    axB2.barh(y_i, th_p["distance"], color=cols_i, ec="#222", lw=0.4)
    for i_r, (_, tr) in enumerate(th_p.iterrows()):
        axB2.text(tr["distance"] + 0.002, i_r, f"{tr['distance']:.3f}", va="center", fontsize=6.4)
    axB2.set_yticks(y_i)
    axB2.set_yticklabels([s.replace("αβT", "abT") for s in th_p["state"]], fontsize=7.0)
    axB2.invert_yaxis()
    axB2.set_xlim(0, 0.075)
    axB2.set_xlabel("MAD distance", fontsize=7.5)
    axB2.set_title("Thymic Maturation Arrest\n(150,469 Cells)", fontsize=8.0, fontweight="bold", pad=6)

    # Panel c: Exclusion of Canonical NPM1-Fusion Transcriptional Signature across 7 sensitivities
    axC = fig.add_subplot(gs[1, 0])
    sens = pd.DataFrame(f04["sensitivity"])
    sens["delta"] = sens["case_minus_ETP_max"].astype(float)
    vers = ["same_Salmon_TPM", "autosomes_only", "exclude_NPM1_LAMC3", "autosomes_and_exclude_NPM1_LAMC3",
            "remove_development", "remove_inflammatory_myeloid", "remove_proliferation"]
    vlabels = ["Same Salmon TPM", "Autosomes only", "Excl. NPM1/LAMC3", "Autosomes + excl.",
               "Remove dev.", "Remove myeloid/inf.", "Remove prolif."]
    y_c = np.arange(len(vers))
    mlf1_v = [float(sens[(sens["signature"] == "edgeR_NPM1_MLF1") & (sens["version"] == v)]["delta"].iloc[0]) for v in vers]
    ccd_v = [float(sens[(sens["signature"] == "edgeR_NPM1_CCDC28A") & (sens["version"] == v)]["delta"].iloc[0]) for v in vers]
    axC.barh(y_c - 0.18, mlf1_v, height=0.34, color=P["navy"], ec="#111", lw=0.5, label="NPM1::MLF1 signature (rank 3/7)")
    axC.barh(y_c + 0.18, ccd_v, height=0.34, color=P["amber"], ec="#111", lw=0.5, label="NPM1::CCDC28A signature (rank 5/7)")
    axC.axvline(0.0, color="#B2182B", ls="--", lw=1.1)
    axC.text(-0.002, 7.52, "14/14 sensitivities < ETP-ALL max\n(Canonical NPM1-fusion program NOT exceeded)",
             ha="right", va="center", fontsize=7.0, fontweight="bold", color="#8C1515",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F0", ec="#E64B35"))
    axC.set_yticks(y_c)
    axC.set_yticklabels(vlabels, fontsize=7.8)
    axC.set_ylim(8.35, -0.70)
    axC.set_xlim(-0.075, 0.012)
    axC.set_xlabel("SCH-ETP-01 Signature Score minus Max(6 ETP-ALL Controls)", fontsize=8.5)
    axC.legend(loc="lower left", fontsize=7.1, frameon=True)
    axC.set_title("Exclusion of Canonical NPM1-Fusion Signatures", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axC, "c")

    # Panel d: Public 0/24 Screen & PE51 Read-Length Truncation Blind Spot
    axD = fig.add_subplot(gs[1, 1])
    for anc, col, lbl in [
        (20, P["red"], "40-nt panel (20+20 nt; screening window)"),
        (16, P["amber"], "32-nt panel (16+16 nt)"),
        (12, P["teal"], "24-nt panel (12+12 nt)"),
        (10, P["navy"], "20-nt panel (10+10 nt)"),
    ]:
        sub_p = pe_df[pe_df["anchor_each_side"] == anc].sort_values("read_length")
        axD.plot(sub_p["read_length"], sub_p["fraction_original216"] * 100.0, "-o", color=col, lw=1.8, ms=5.5, label=lbl)

    axD.axvline(51, color="#222222", ls="--", lw=1.2)
    axD.annotate("PE51 (GSE243914 public reads)\n40-nt recall = 19/216 (8.8%)\nStrict P7/P27 certs = 0/32 (0%)",
                 xy=(51, 8.8), xytext=(64, 24), fontsize=7.4, fontweight="bold", color="#8C1515",
                 arrowprops=dict(arrowstyle="->", color=P["red"], lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec="#E64B35"))
    axD.text(0.98, 0.14, "Public screen: 0/24 patients\n(6 ETP + 18 T-ALL, 1.26B read pairs)\nMitelman 34,844 entries: 0",
             transform=axD.transAxes, ha="right", va="bottom", fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F5F5F5", ec="#CCCCCC"))
    axD.set_xlim(35, 155)
    axD.set_ylim(-4, 108)
    axD.set_xlabel("Cropped Read Length from Original 5' Start (nt)", fontsize=8.5)
    axD.set_ylabel("Retention of Original 216 Positive Pairs (%)", fontsize=8.5)
    axD.legend(loc="upper left", fontsize=7.2, frameon=True)
    axD.set_title("Short-Read (PE51) Dropout in Public T-ALL Cohorts", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axD, "d")

    return export_cci_figure(fig, FIGDIR, "Fig2_Hematopoietic_Transcriptome_Context")


def render_fig3() -> dict:
    """Fig 3: PyMOL 3D AF3 pentamer comparison (WT5 vs 4WT+Fusion1), localization/coiled-coil,
    AF3 pLDDT curve, CALVADOS Rg, and quantitative fpocket druggability audit ruling out Track A."""
    f02 = json.loads((ROOT / "phase5_manuscript/02_figures/source_data/F02.json").read_text(encoding="utf-8-sig"))
    res_df = pd.read_csv(ROOT / "phase3_mechanism/08_mechanism_v6_20261123/02_assembly_manual/analysis_assembly/target_residue_confidence_task.tsv", sep="\t")
    cal_h = pd.read_csv(ROOT / "phase3_mechanism/08_mechanism_v6_20261123/03_ensembles/analysis_final/harmonic/per_trajectory_statistics.tsv", sep="\t")
    cal_g = pd.read_csv(ROOT / "phase3_mechanism/08_mechanism_v6_20261123/03_ensembles/analysis_final/go/per_trajectory_statistics.tsv", sep="\t")
    fp_all = pd.read_csv(DATA / "fpocket_all_pockets.tsv", sep="\t")

    fig = plt.figure(figsize=(16.2, 15.0))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.12, 1.0, 1.0], hspace=0.45, wspace=0.28)

    # Panel a: Ray-Traced PyMOL 3D AlphaFold3 Pentamer Comparison (WT5 vs 4WT + Fusion1)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, :], wspace=0.06)
    axA_l = fig.add_subplot(gs_a[0, 0])
    axA_r = fig.add_subplot(gs_a[0, 1])

    img_wt5 = load_trimmed_png(R3D / "af3_wt5_3d.png", pad=20)
    img_fus = load_trimmed_png(R3D / "af3_wt4_fusion1_3d.png", pad=20)

    axA_l.imshow(img_wt5)
    axA_l.set_xticks([])
    axA_l.set_yticks([])
    for sp in axA_l.spines.values():
        sp.set_visible(True)
        sp.set_color("#D0D7DE")
        sp.set_linewidth(0.9)
    axA_l.set_title("Wild-Type NPM1 Homopentamer (WT5)", fontsize=9.2, fontweight="bold", pad=8)
    axA_l.text(0.025, 0.96,
               "Symmetrical Oligomerization Ring (aa 15–117)\nC-term NoLS (aa 243–294) preserved",
               transform=axA_l.transAxes, ha="left", va="top", fontsize=7.2,
               bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=P["navy"], alpha=0.92))
    leg_3d = [
        patches.Patch(fc="#8FA0B4", ec="#444", label="WT Chains A–D"),
        patches.Patch(fc="#1E4E8C", ec="#444", label="Chain E pLDDT ≥ 90"),
        patches.Patch(fc="#3BA6E8", ec="#444", label="70–90"),
        patches.Patch(fc="#F0B941", ec="#444", label="50–70"),
        patches.Patch(fc="#E06D2B", ec="#444", label="< 50"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#C9142B", markeredgecolor="#111", ms=6.5, label="K223|P224 junction"),
    ]
    axA_l.legend(handles=leg_3d, loc="upper center", bbox_to_anchor=(1.03, -0.025), ncol=6, fontsize=7.0, frameon=True, facecolor="white", framealpha=0.96)
    add_panel_label(axA_l, "a", x=-0.04, y=1.06)

    axA_r.imshow(img_fus)
    axA_r.set_xticks([])
    axA_r.set_yticks([])
    for sp in axA_r.spines.values():
        sp.set_visible(True)
        sp.set_color("#D0D7DE")
        sp.set_linewidth(0.9)
    axA_r.set_title("Heteropentamer Model (4WT + 1 Fusion)", fontsize=9.2, fontweight="bold", pad=8)
    axA_r.text(0.025, 0.96,
               "Core Pentamer Intact (0.477–0.504 Å vs 2P1B)\nNative interface recall: 90.8–92.4%",
               transform=axA_r.transAxes, ha="left", va="top", fontsize=7.2,
               bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=P["navy"], alpha=0.92))
    axA_r.text(0.975, 0.04,
               "Disordered Protruding LAMC3 Tail (aa 224–539)\npLDDT 54.5–57.8 | PAE ~31 Å | 0/15 tail–core contacts",
               transform=axA_r.transAxes, ha="right", va="bottom", fontsize=7.1, fontweight="bold", color="#8C1515",
               bbox=dict(boxstyle="round,pad=0.24", fc="#FFF5F0", ec=P["red"], alpha=0.94))

    # Panel b: Sequence Coiled-Coil (NCOILS) & DeepLoc 2.1 Subcellular Prediction
    axB = fig.add_subplot(gs[1, 0])
    loc_df = pd.DataFrame(f02["localization"])
    loc_df["score_f"] = loc_df["score"].astype(float)
    labels_b = ["Fusion\nNucleus", "Trunc\nNucleus", "Fusion\nCytoplasm", "Trunc\nCytoplasm"]
    vals_b = [
        float(loc_df[(loc_df["protein"] == "main_539aa_fusion") & (loc_df["feature"] == "Nucleus")]["score_f"].iloc[0]),
        float(loc_df[(loc_df["protein"] == "NPM1_1_223") & (loc_df["feature"] == "Nucleus")]["score_f"].iloc[0]),
        float(loc_df[(loc_df["protein"] == "main_539aa_fusion") & (loc_df["feature"] == "Cytoplasm")]["score_f"].iloc[0]),
        float(loc_df[(loc_df["protein"] == "NPM1_1_223") & (loc_df["feature"] == "Cytoplasm")]["score_f"].iloc[0]),
    ]
    thrs_b = [0.5014, 0.5014, 0.4761, 0.4761]
    cols_b = [P["navy"], P["blue"], P["grey"], "#BDBDBD"]
    xb = np.arange(4)
    bars = axB.bar(xb, vals_b, width=0.52, color=cols_b, ec="#111", lw=0.7)
    for i, thr in enumerate(thrs_b):
        axB.plot([i - 0.30, i + 0.30], [thr, thr], color=P["red"], ls="--", lw=1.4)
    for idx_b, (bar, val, thr) in enumerate(zip(bars, vals_b, thrs_b)):
        cx = bar.get_x() + bar.get_width() / 2
        if val < thr:
            axB.text(cx, val - 0.035, f"{val:.4f}", ha="center", va="top", fontsize=7.6, fontweight="bold",
                     color="white" if idx_b == 2 else "#111111")
        else:
            axB.text(cx, val + 0.02, f"{val:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")

    axB.plot([], [], color=P["red"], ls="--", lw=1.4, label="DeepLoc 2.1 class threshold")
    axB.text(0.03, 0.96,
             "Sequence Features:\n"
             "- Both Fusion & Trunc predicted Nucleus/NLS (NOT Cytoplasm)\n"
             "- C-terminal NoLS (aa 243-294) lost in both; NO fusion-new NES\n"
             "- NCOILS (>0.5): Fusion 77/539 (all in LAMC3 tail 77/316) vs Trunc 0/223",
             transform=axB.transAxes, va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F7FBFF", ec=P["navy"]))
    axB.set_xticks(xb)
    axB.set_xticklabels(labels_b, fontsize=8.0)
    axB.set_ylim(0, 1.30)
    axB.set_ylabel("DeepLoc 2.1 Probability Score", fontsize=8.5)
    axB.legend(loc="upper right", bbox_to_anchor=(0.98, 0.72), fontsize=7.3, frameon=True)
    axB.set_title("Nuclear Localization Prediction & Sequence Features", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axB, "b")

    # Panel c: 105-Model AF3 Pentamer Core Compatibility vs Tail Disorder
    axC = fig.add_subplot(gs[1, 1])
    for grp, col, lbl in [
        ("WT5", P["grey"], "WT5 pentamer (mean across 15 models)"),
        ("WT4_TRUNC1", P["blue"], "4WT + Trunc1 (1-223)"),
        ("WT4_FUSION1", P["red"], "4WT + Fusion1 (1-539)"),
    ]:
        sub_r = res_df[res_df["group"] == grp].groupby("residue")["CA_plddt_0_100"].mean().reset_index()
        axC.plot(sub_r["residue"], sub_r["CA_plddt_0_100"], color=col, lw=1.5 if grp != "WT4_FUSION1" else 1.8, label=lbl, alpha=0.9)

    axC.axhline(70, color="#222", ls="--", lw=1.0)
    axC.axvline(223.5, color=P["teal"], ls="--", lw=1.2)
    axC.axvspan(15, 117, color="#DEEBF7", alpha=0.35, zorder=0)
    axC.text(66, 17, "Oligomerization Core (15-117)\nRMSD vs 2P1B: 0.477-0.504 A\nNative recall: 90.8-92.4%",
             ha="center", va="bottom", fontsize=6.9, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=P["navy"], alpha=0.92))
    axC.text(385, 17, "LAMC3 Tail in 4WT+Fusion1\npLDDT 54.5-57.8 | PAE ~31 A\nQualified new contacts: 0/15",
             ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#8C1515",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=P["red"], alpha=0.94))
    axC.set_xlim(1, 545)
    axC.set_ylim(10, 103)
    axC.set_xlabel("Target Chain Residue Index", fontsize=8.5)
    axC.set_ylabel("Mean CA pLDDT (0-100)", fontsize=8.5)
    axC.legend(loc="upper right", fontsize=7.2, frameon=True)
    axC.set_title("Per-Residue pLDDT: Intact Core vs. Disordered Tail", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axC, "c")

    # Panel d: CALVADOS Conformational Ensembles
    axD = fig.add_subplot(gs[2, 0])
    cal_h["ff"] = "Harmonic"
    cal_g["ff"] = "Go"
    cal = pd.concat([cal_h, cal_g], ignore_index=True)
    cal_rg = cal[cal["observable"] == "Rg_whole_nm"].copy()
    constructs = [("wt", "WT\n(294 aa)"), ("trunc", "Trunc\n(223 aa)"), ("tail", "Tail\n(316 aa)"), ("fusion", "Fusion*\n(539 aa)")]
    xc = np.arange(len(constructs))
    for offset, ff, col in [(-0.17, "Harmonic", P["navy"]), (0.17, "Go", P["teal"])]:
        means, lo_e, hi_e = [], [], []
        for ck, _ in constructs:
            sub_c = cal_rg[(cal_rg["construct"] == ck) & (cal_rg["ff"] == ff)]
            m = float(sub_c["mean"].mean())
            lo = m - float(sub_c["q025"].mean())
            hi = float(sub_c["q975"].mean()) - m
            means.append(m)
            lo_e.append(lo)
            hi_e.append(hi)
        axD.errorbar(xc + offset, means, yerr=[lo_e, hi_e], fmt="o", color=col, capsize=4, lw=1.6, ms=6.5, label=f"CALVADOS {ff} (mean & 95% q)")
    axD.text(0.03, 0.96,
             "12 Harmonic + 12 Go Trajectories:\n"
             "- WT, Trunc, Tail: all acceptance checks PASS\n"
             "- *Fusion: slow relaxation (incomplete ESS/convergence\n"
             "  across budget; retained explicitly without overclaiming)",
             transform=axD.transAxes, va="top", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F5F5F5", ec="#CCCCCC"))
    axD.set_xticks(xc)
    axD.set_xticklabels([c[1] for c in constructs], fontsize=8.0)
    axD.set_ylim(2.0, 10.8)
    axD.set_ylabel("Whole-Chain Radius of Gyration Rg (nm)", fontsize=8.5)
    axD.legend(loc="upper left", bbox_to_anchor=(0.02, 0.72), fontsize=7.2, frameon=True)
    axD.set_title("Coarse-Grained Ensemble Dimensions (CALVADOS)", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axD, "d")

    # Panel e: Quantitative fpocket Druggability Audit
    axE = fig.add_subplot(gs[2, 1])
    full_pk = fp_all[fp_all["mode"] == "full"].copy()
    is_cryst = full_pk["construct_group"] == "Experimental_Reference"
    af_pk = full_pk[~is_cryst].copy()
    cryst_pk = full_pk[is_cryst].copy()

    is_tail_junc = af_pk["has_fusion_tail_res"] | af_pk["has_junction_res"]
    bg_pk = af_pk[~is_tail_junc]
    pent_tj = af_pk[is_tail_junc & (af_pk["construct_group"] == "WT4_Fusion1_pentamer")]
    mono_tj = af_pk[is_tail_junc & (af_pk["construct_group"].isin(["Fusion_monomer", "Tail316_isolated"]))]

    axE.scatter(bg_pk["mean_lining_pLDDT"], bg_pk["druggability_score"], s=18, alpha=0.50, color=P["navy"], label=f"NPM1 core/linker pockets (n={len(bg_pk)})")
    axE.scatter(mono_tj["mean_lining_pLDDT"], mono_tj["druggability_score"], s=32, alpha=0.80, fc="none", ec=P["amber"], marker="^", lw=1.1, label=f"Monomer/tail-only crevices (n={len(mono_tj)}; vanish in pentamer)")
    axE.scatter(pent_tj["mean_lining_pLDDT"], pent_tj["druggability_score"], s=36, alpha=0.88, color=P["red"], marker="^", edgecolors="#111", lw=0.45, label=f"4WT+Fusion1 pentamer tail/junc (n={len(pent_tj)})")
    if len(cryst_pk):
        jx = np.full(len(cryst_pk), 98.5) + np.random.default_rng(2).uniform(-0.8, 0.8, len(cryst_pk))
        axE.scatter(jx, cryst_pk["druggability_score"], s=26, alpha=0.72, color=P["teal"], marker="D", label=f"2P1B/5EHD crystal refs (n={len(cryst_pk)})")

    axE.axvline(70.0, color="#222222", ls="--", lw=1.1)
    axE.axhline(0.50, color="#B2182B", ls="--", lw=1.1)
    axE.add_patch(patches.Rectangle((70.0, 0.50), 32.0, 0.66, fc="#E5F5E0", alpha=0.35, zorder=0))

    n_pent_pass = int(((pent_tj["mean_lining_pLDDT"] >= 70.0) & (pent_tj["druggability_score"] >= 0.50)).sum())
    n_junc_all = int((af_pk["has_junction_res"] & (af_pk["mean_lining_pLDDT"] >= 70.0) & (af_pk["druggability_score"] >= 0.50)).sum())
    axE.text(86.2, 1.12, f"High-Conf. Druggable Zone\n(pLDDT>=70 & Drug>=0.50)\n4WT+Fusion1 tail/junc: {n_pent_pass}/{len(pent_tj)}\nFusion junction (all): {n_junc_all}",
             ha="center", va="top", fontsize=7.0, fontweight="bold", color="#115726",
             bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#115726", alpha=0.95))
    axE.set_xlim(22, 102)
    axE.set_ylim(-0.04, 1.16)
    axE.set_xlabel("Pocket-Lining Mean CA pLDDT (crystal plotted at ~98.5)", fontsize=8.3)
    axE.set_ylabel("fpocket Druggability Score (0-1)", fontsize=8.5)
    axE.legend(loc="upper left", fontsize=7.1, frameon=True)
    axE.set_title("fpocket Druggability Audit Rules Out Direct Targeting", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axE, "e")

    return export_cci_figure(fig, FIGDIR, "Fig3_Structure_Pentamer_Pocket_Audit")


def render_fig4() -> dict:
    """Fig 4: Pan-cancer lineage confounding collapse (34/48), Blood-Only applicability recovery,
    top Blood-Only sensitive drugs, and Fisher's exact MoA enrichment."""
    TRACK = ROOT / "phase6_drug_prioritization_v1/continuation_v2/blood_only_track"
    df = pd.read_csv(TRACK / "tables/blood_only_full_results_v2.tsv", sep="\t")
    acc = json.loads((TRACK / "BLOOD_ONLY_ACCEPTANCE_v2.json").read_text(encoding="utf-8-sig"))
    moa = pd.read_csv(DATA / "blood_only_moa_enrichment.tsv", sep="\t")

    fig = plt.figure(figsize=(16.5, 10.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)

    # Panel a: Pan-cancer vs Blood-Only CV scatter (with clean non-overlapping white bbox callouts)
    axA = fig.add_subplot(gs[0, 0])
    sub = df[df["bo_CV_spearman"].notna() & df["pan_CV_spearman"].notna()].copy()
    c_sub = sub[sub["resource"] == "CTRP2"]
    g_sub = sub[sub["resource"] == "GDSC2"]
    axA.scatter(c_sub["pan_CV_spearman"], c_sub["bo_CV_spearman"], s=18, alpha=0.48, color=P["amber"], label=f"CTRP2 (n={len(c_sub)})", zorder=2)
    axA.scatter(g_sub["pan_CV_spearman"], g_sub["bo_CV_spearman"], s=22, alpha=0.62, color=P["navy"], label=f"GDSC2 (n={len(g_sub)})", zorder=3)

    col = sub[sub["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT"]
    win = sub[sub["dual_track_tier"] == "TIER_A_STRICT_DUAL_TRACK_INTERSECTION"]
    axA.scatter(col["pan_CV_spearman"], col["bo_CV_spearman"], s=52, fc="none", ec="#B2182B", lw=1.4, label=f"Pan-Cancer hit collapsed (n={len(col)}/34)", zorder=4)
    axA.scatter(win["pan_CV_spearman"], win["bo_CV_spearman"], s=74, fc="none", ec=P["forest"], lw=1.8, label=f"Strict dual-track intersection (n={len(win)})", zorder=5)

    for (dname, dx, dy, col_t) in [
        ("belinostat", 12, -2, "#8C1515"), ("parbendazole", 12, 10, "#8C1515"),
        ("tivantinib", 12, 16, "#8C1515"), ("omacetaxine mepesuccinate", -26, -14, "#8C1515"),
        ("Trametinib_1372", -14, 16, "#115726"), ("ABT737_1910", 16, 15, "#115726"),
        ("Navitoclax_1011", -16, 11, "#115726"), ("decitabine", -16, -8, "#115726"),
    ]:
        r = sub[sub["drug_id"] == dname]
        if len(r):
            rr = r.iloc[0]
            ha = "left" if dx >= 0 else "right"
            axA.annotate(
                dname,
                (rr["pan_CV_spearman"], rr["bo_CV_spearman"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.1,
                fontweight="bold" if "115726" in col_t else "normal",
                color=col_t,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-", lw=0.7, color=col_t, alpha=0.85),
                zorder=6,
            )

    axA.axhline(0.30, color="#333", ls="--", lw=1.0)
    axA.axvline(0.30, color="#333", ls="--", lw=1.0)
    axA.plot([-0.3, 0.85], [-0.3, 0.85], color="#999", ls=":", lw=0.9)
    n_pan_only = int(((sub["pan_CV_spearman"] >= 0.30) & (sub["bo_CV_spearman"] < 0.30)).sum())
    axA.text(0.97, 0.04, f"Pan-Cancer >=0.30 only\n(lineage-confounded): {n_pan_only}", transform=axA.transAxes,
             ha="right", va="bottom", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec="#E0B4B4"))
    axA.set_xlim(-0.32, 0.89)
    axA.set_ylim(-0.36, 0.87)
    axA.set_xlabel("Pan-Cancer 5x3 CV Spearman", fontsize=8.5)
    axA.set_ylabel("Blood-Only 5x3 CV Spearman", fontsize=8.5)
    axA.legend(loc="upper left", fontsize=7.2, frameon=True)
    axA.set_title("Lineage Confounding in Pan-Cancer vs. Blood-Only Models", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axA, "a")

    # Panel b: Applicability Domain Recovery
    axB = fig.add_subplot(gs[0, 1])
    dom = acc["domain_summary"]
    xl = np.arange(4)
    w = 0.34
    pan_v = [dom[0]["pan_before_eb_pct"], dom[0]["pan_after_eb_pct"], dom[1]["pan_before_eb_pct"], dom[1]["pan_after_eb_pct"]]
    bo_v = [dom[0]["blood_before_eb_pct"], dom[0]["blood_after_eb_pct"], dom[1]["blood_before_eb_pct"], dom[1]["blood_after_eb_pct"]]
    b1 = axB.bar(xl - w / 2, pan_v, width=w, color=P["slate"], ec="#111", lw=0.6, label="Pan-Cancer training domain")
    b2 = axB.bar(xl + w / 2, bo_v, width=w, color=P["teal"], ec="#111", lw=0.6, label="Blood-Only training domain")
    axB.axhline(0.95, color=P["red"], ls="--", lw=1.2, label="95th percentile out-of-domain threshold")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    axB.set_xticks(xl)
    axB.set_xticklabels(["GDSC2\nPre-eb", "GDSC2\nPost-eb", "CTRP2\nPre-eb", "CTRP2\nPost-eb"], fontsize=8.2)
    axB.set_ylim(0, 1.13)
    axB.set_ylabel("SCH-ETP-01 Leave-Group-Out NN Distance Percentile (PC20)", fontsize=8.3)
    axB.legend(loc="lower left", fontsize=7.3, frameon=True)
    axB.set_title("Applicability Domain Recovery in Blood-Only Models", fontsize=9.2, fontweight="bold", pad=10)
    add_panel_label(axB, "b")

    # Panel c: Top 18 Blood-Only Stable Hits with clean lower-right legend
    axC = fig.add_subplot(gs[1, 0])
    winners = df[df["dual_track_tier"].isin(["TIER_A_STRICT_DUAL_TRACK_INTERSECTION", "TIER_B_BLOOD_ONLY_STABLE_HIT"])].copy()
    winners = winners.sort_values("bo_CV_spearman", ascending=False).head(18).iloc[::-1]
    yc = np.arange(len(winners))
    cols_c = [P["forest"] if t == "TIER_A_STRICT_DUAL_TRACK_INTERSECTION" else P["navy"] for t in winners["dual_track_tier"]]
    axC.hlines(yc, 0, winners["bo_CV_spearman"], color=cols_c, lw=1.8)
    axC.scatter(winners["bo_CV_spearman"], yc, s=42, color=cols_c, zorder=3)
    for idx, (_, r) in enumerate(winners.iterrows()):
        axC.text(r["bo_CV_spearman"] + 0.015, idx, f"#{int(r['bo_case_rank'])}/7 (dETP {r['bo_case_minus_ETP_median']:+.2f})",
                 va="center", fontsize=6.7, color="#222")
    axC.axvline(0.30, color="#666", ls="--", lw=0.9)
    axC.set_yticks(yc)
    axC.set_yticklabels([f"{r['drug_id']} [{r['resource']}]" for _, r in winners.iterrows()], fontsize=7.2)
    axC.set_xlim(0.25, 0.90)
    axC.set_xlabel("Blood-Only 5x3 CV Spearman Correlation", fontsize=8.3)
    c_handles = [
        Line2D([0], [0], marker="o", color=P["forest"], lw=1.8, ms=6.0, label="Strict Dual-Track Intersection"),
        Line2D([0], [0], marker="o", color=P["navy"], lw=1.8, ms=6.0, label="Blood-Only New Discovery"),
    ]
    axC.legend(handles=c_handles, loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)
    axC.set_title("Top 18 Blood-Only Drug Sensitivity Candidates", fontsize=9.0, fontweight="bold", pad=10)
    add_panel_label(axC, "c")

    # Panel d: MoA Enrichment Contrast
    axD = fig.add_subplot(gs[1, 1])
    key_moa = moa[(moa["n_blood_only_stable_hits"] + moa["n_collapsed_pancancer_hits"] >= 2) | (moa["n_evaluable_in_622"] >= 8)].copy()
    key_moa = key_moa.sort_values(["blood_only_p", "n_collapsed_pancancer_hits"], ascending=[True, False]).head(10).iloc[::-1]
    yd = np.arange(len(key_moa))
    axD.barh(yd - 0.17, key_moa["n_blood_only_stable_hits"], height=0.33, color=P["forest"], ec="#111", lw=0.5, label="Blood-Only stable hits (n=30)")
    axD.barh(yd + 0.17, -key_moa["n_collapsed_pancancer_hits"], height=0.33, color=P["red"], ec="#111", lw=0.5, label="Pan-Cancer hits collapsed in Blood-Only (n=34)")
    for idx, (_, r) in enumerate(key_moa.iterrows()):
        if r["n_blood_only_stable_hits"] > 0 and r["blood_only_FDR"] < 0.10:
            axD.text(r["n_blood_only_stable_hits"] + 0.15, idx - 0.17, f"FDR={r['blood_only_FDR']:.1e}", va="center", fontsize=6.8, fontweight="bold", color="#115726")
    axD.axvline(0, color="#111", lw=1.0)
    axD.set_yticks(yd)
    axD.set_yticklabels([f"{r['moa_class']} (n={int(r['n_evaluable_in_622'])})" for _, r in key_moa.iterrows()], fontsize=7.3)
    axD.set_xlim(-4.2, 7.6)
    axD.set_xlabel("<-- Collapsed Pan-Cancer Count  |  Blood-Only Stable Hit Count -->", fontsize=8.0)
    axD.legend(loc="lower right", fontsize=7.2, frameon=True)
    axD.set_title("Enriched vs. Collapsed Drug Mechanisms of Action", fontsize=9.0, fontweight="bold", pad=10)
    add_panel_label(axD, "d")

    return export_cci_figure(fig, FIGDIR, "Fig4_Lineage_Confounding_BloodOnly_MoA")


def render_fig5() -> dict:
    """Fig 5: Lee et al. (Nat Med 2023) 711-patient un-imputed LC50 benchmark + Subtype-adjusted multivariable audit."""
    lee = pd.read_csv(ROOT / "phase6_drug_prioritization_v1/continuation_v2/blood_only_track/tables/lee_2023_pancancer_vs_bloodonly_comparison_v2.tsv", sep="\t")
    mv = pd.read_csv(P8 / "extensions/lee2023_subtype_multivariable/lee_2023_subtype_multivariable_results.tsv", sep="\t")
    prim = lee[lee["expression_scale"] == "log2_FPKM_plus1_primary"].copy()
    all_df = prim[prim["subgroup"] == "ALL"].sort_values(["resource", "spearman_all_measured_blood_only"])
    tall_df = prim[prim["subgroup"] == "T_ALL"].copy()
    tall_df["is_formal"] = tall_df["n_paired_measured_blood_only"] >= 20
    tall_df = tall_df.sort_values(["is_formal", "spearman_all_measured_blood_only"])

    fig = plt.figure(figsize=(16.8, 11.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.0], height_ratios=[1.22, 1.0], hspace=0.42, wspace=0.46)

    def draw_forest(ax, sub_df, title, add_divider=False):
        y = np.arange(len(sub_df))
        ylabels = []
        n_fstart = None
        for i, (_, r) in enumerate(sub_df.iterrows()):
            ylabels.append(f"{r['model_drug_id']} ({r['resource']}, n={int(r['n_paired_measured_blood_only'])})")
            if add_divider and bool(r.get("is_formal")) and n_fstart is None:
                n_fstart = i
            sp_p, lo_p, hi_p = r["spearman_all_measured_pan"], r["spearman_CI95_low_pan"], r["spearman_CI95_high_pan"]
            sp_b, lo_b, hi_b = r["spearman_all_measured_blood_only"], r["spearman_CI95_low_blood_only"], r["spearman_CI95_high_blood_only"]
            sig_p = bool(r["positive_concordance_CI_gt_0_pan"])
            sig_b = bool(r["positive_concordance_CI_gt_0_blood_only"])
            ax.plot([sp_p, sp_b], [i, i], color="#BDBDBD", lw=1.1, zorder=1)
            ax.errorbar(sp_p, i - 0.14, xerr=[[max(0, sp_p - lo_p)], [max(0, hi_p - sp_p)]], fmt="o",
                        mfc=P["purple"] if sig_p else "white", mec=P["purple"], ecolor="#BCBDDC", capsize=2.0, lw=1.0, ms=5.0, zorder=3)
            ax.errorbar(sp_b, i + 0.14, xerr=[[max(0, sp_b - lo_b)], [max(0, hi_b - sp_b)]], fmt="s",
                        mfc=P["forest"] if sig_b else "white", mec=P["forest"], ecolor="#74C476", capsize=2.0, lw=1.1, ms=5.0, zorder=4)
        if add_divider and n_fstart:
            ax.axhline(n_fstart - 0.5, color="#333", ls="--", lw=1.0)
            ax.text(0.98, n_fstart - 0.34, "Formal T-ALL (n >= 20)", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=7.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCCCCC", alpha=0.92), zorder=5)
            ax.text(0.98, n_fstart - 0.66, "Descriptive (n < 20)", transform=ax.get_yaxis_transform(), ha="right", va="top",
                    fontsize=7.2, color="#555", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCCCCC", alpha=0.92), zorder=5)
        ax.axvline(0.0, color=P["red"], ls=":", lw=1.1)
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=7.1)
        ax.set_xlabel("Predicted vs. Measured LC50 Spearman (95% CI)", fontsize=8.3)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=8)

    axA = fig.add_subplot(gs[0, 0])
    draw_forest(axA, all_df, "Ex Vivo LC50 Concordance in Pediatric ALL (Lee 2023)")
    axA.set_xlim(-0.45, 0.52)
    handles = [
        Line2D([0], [0], marker="o", color=P["purple"], mfc=P["purple"], lw=1.1, ms=5.5, label="Pan-Cancer (filled: 95% CI > 0)"),
        Line2D([0], [0], marker="s", color=P["forest"], mfc=P["forest"], lw=1.1, ms=5.5, label="Blood-Only (filled: 95% CI > 0)"),
    ]
    axA.legend(handles=handles, loc="lower right", fontsize=7.0, frameon=True)
    add_panel_label(axA, "a")

    axB = fig.add_subplot(gs[0, 1])
    draw_forest(axB, tall_df, "T-ALL Subgroup Ex Vivo LC50 Concordance", add_divider=True)
    axB.set_xlim(-0.85, 0.98)
    axB.legend(handles=handles, loc="lower left", fontsize=7.0, frameon=True)
    add_panel_label(axB, "b")

    # Panel c: Expression-Scale Sensitivity Across Key T-ALL Drugs
    axC = fig.add_subplot(gs[1, 0])
    sc_df = lee[(lee["subgroup"] == "T_ALL") & (lee["model_drug_id"].isin([
        "Bortezomib_1191", "bortezomib", "Venetoclax_1909", "ABT-199", "Nelarabine_1814",
        "Cytarabine_1006", "dexamethasone", "Trametinib_1372"
    ]))].copy()
    p1 = sc_df[sc_df["expression_scale"] == "log2_FPKM_plus1_primary"].set_index(["resource", "model_drug_id"])
    p2 = sc_df[sc_df["expression_scale"] == "log2_panel_rescaled_sensitivity"].set_index(["resource", "model_drug_id"])
    common_idx = [k for k in p1.index if k in p2.index]
    x_s = np.arange(len(common_idx))
    v_prim = [float(p1.loc[k, "spearman_all_measured_blood_only"]) for k in common_idx]
    v_resc = [float(p2.loc[k, "spearman_all_measured_blood_only"]) for k in common_idx]
    w = 0.35
    axC.bar(x_s - w / 2, v_prim, width=w, color=P["navy"], ec="#111", lw=0.6, label="log2(author FPKM + 1)")
    axC.bar(x_s + w / 2, v_resc, width=w, color=P["teal"], ec="#111", lw=0.6, label="log2(panel_CPM + 1)")
    axC.axhline(0.0, color="#222", lw=0.9)
    axC.set_xticks(x_s)
    axC.set_xticklabels([f"{k[1]}\n({k[0]}, n={int(p1.loc[k, 'n_paired_measured_blood_only'])})" for k in common_idx],
                        fontsize=6.7, rotation=24, ha="right")
    axC.set_ylim(-0.48, 0.96)
    axC.set_ylabel("Blood-Only T-ALL Spearman", fontsize=8.3)
    axC.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)
    axC.set_title("Cross-Scale Robustness in T-ALL Validation", fontsize=9.0, fontweight="bold", pad=8)
    add_panel_label(axC, "c")

    # Panel d: Subtype-Adjusted Multivariable Audit (B-ALL / non-ETP T-ALL / ETP-ALL Adjusted)
    axD = fig.add_subplot(gs[1, 1])
    key_order = [
        ("CTRP2", "trametinib"),
        ("GDSC2", "Ruxolitinib_1507"),
        ("CTRP2", "vincristine"),
        ("CTRP2", "dexamethasone"),
        ("GDSC2", "Bortezomib_1191"),
        ("GDSC2", "Venetoclax_1909"),
        ("CTRP2", "ABT-199"),
        ("CTRP2", "bortezomib"),
        ("GDSC2", "Nelarabine_1814"),
    ]
    mv_bo = mv[(mv["track"] == "Blood_Only") & (mv["expression_scale"] == "log2_FPKM_plus1_primary")].set_index(["resource", "model_drug_id"])
    sel_keys = [k for k in key_order if k in mv_bo.index][::-1]
    yd = np.arange(len(sel_keys))
    dlbls = []
    for yi, k in enumerate(sel_keys):
        r = mv_bo.loc[k]
        p_adj = float(r["subtype_adj_partial_p"])
        p_txt = f"p={p_adj:.1e}" if p_adj < 0.01 else f"p={p_adj:.2f}"
        dlbls.append(f"{k[1]} ({k[0]})\n[ALL={int(r['n_all'])}, T={int(r['n_T_ALL'])}]")
        r_un = float(r["unadj_spearman_all"])
        r_ps = float(r["subtype_adj_partial_spearman"])
        ci_l = float(r["subtype_adj_partial_CI95_low"])
        ci_h = float(r["subtype_adj_partial_CI95_high"])
        r_ta = float(r["within_TALL_spearman"])
        axD.scatter(r_un, yi + 0.16, s=36, color="#7F8C8D", marker="s", zorder=3)
        sig_ps = p_adj < 0.05
        axD.errorbar(r_ps, yi - 0.12, xerr=[[max(0, r_ps - ci_l)], [max(0, ci_h - r_ps)]], fmt="D",
                     mfc=P["navy"] if sig_ps else "white", mec=P["navy"], ecolor=P["navy"], capsize=2.2, lw=1.2, ms=5.5, zorder=4)
        axD.scatter(r_ta, yi + 0.02, s=38, color=P["red"], marker="^", edgecolors="#111", lw=0.4, zorder=5)
        axD.text(0.75, yi, p_txt, va="center", ha="left", fontsize=6.6,
                 fontweight="bold" if sig_ps else "normal", color=P["navy"] if sig_ps else "#555555")
    axD.axvline(0.0, color="#222222", ls=":", lw=1.0)
    axD.set_yticks(yd)
    axD.set_yticklabels(dlbls, fontsize=6.8)
    axD.set_xlim(-0.56, 0.96)
    axD.set_ylim(-2.15, len(sel_keys) - 0.15)
    axD.set_xlabel("Correlation (Unadj. ALL vs. Subtype-Adj. Partial vs. Within-T-ALL)", fontsize=8.0)
    axD.text(0.84, len(sel_keys) - 0.50, "Adj p", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=P["navy"])
    handles_d = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#7F8C8D", ms=5.5, label="Unadjusted ALL Spearman"),
        Line2D([0], [0], marker="D", color=P["navy"], markerfacecolor=P["navy"], lw=1.1, ms=5.5, label="Subtype-Adj. Partial Spearman (filled: p<0.05)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=P["red"], markeredgecolor="#111", ms=6.0, label="Within-T-ALL Spearman"),
    ]
    axD.legend(handles=handles_d, loc="lower left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.95)
    axD.set_title("Subtype-Adjusted Multivariable & Within-T-ALL Audit", fontsize=8.8, fontweight="bold", pad=8)
    add_panel_label(axD, "d", x=-0.20)

    return export_cci_figure(fig, FIGDIR, "Fig5_Lee2023_711Patient_External_Benchmark")


def render_fig6() -> dict:
    """Fig 6: Strict dual-track intersection matrix, SCH-ETP-01 vs ETP vs Other T-ALL cohort distributions,
    and LINCS exploratory bridge + 3-layer causal verification boundary."""
    TRACK = ROOT / "phase6_drug_prioritization_v1/continuation_v2/blood_only_track"
    df = pd.read_csv(TRACK / "tables/blood_only_full_results_v2.tsv", sep="\t")
    coh = pd.read_csv(DATA / "blood_only_case_vs_cohort_predictions.tsv", sep="\t")
    lincs = pd.read_csv(ROOT / "phase6_drug_prioritization_v1/continuation_v2/delivery/tables/lincs_standalone_summary_v2.tsv", sep="\t")

    fig = plt.figure(figsize=(16.8, 11.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.18, 1.0], height_ratios=[1.15, 0.95], hspace=0.40, wspace=0.28)

    axA = fig.add_subplot(gs[:, 0])
    w_df = df[df["dual_track_tier"] == "TIER_A_STRICT_DUAL_TRACK_INTERSECTION"].sort_values("bo_CV_spearman", ascending=False)
    b_df = df[(df["dual_track_tier"] == "TIER_B_BLOOD_ONLY_STABLE_HIT") & (df["drug_id"].isin([
        "Venetoclax_1909", "Fludarabine_1813", "SCH772984_1564", "ABT-737", "Nilotinib_1013",
        "Ulixertinib_1908", "Nutlin-3a (-)_1047", "barasertib", "BMS-754807", "tretinoin"
    ]))].sort_values("bo_CV_spearman", ascending=False)
    c_df = df[df["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT"].sort_values("pan_CV_spearman", ascending=False).head(7)
    show = pd.concat([w_df, b_df, c_df], ignore_index=True)

    cols = [
        ("pan_CV_spearman", "Pan CV", "cv"),
        ("pan_blood_OOF_spearman", "Pan bOOF", "cv"),
        ("bo_CV_spearman", "Blood CV", "cv"),
        ("pan_case_rank", "Pan ETP#", "rank"),
        ("bo_case_rank", "Blood ETP#", "rank"),
        ("bo_case_minus_ETP_median", "Blood dETP", "detp"),
        ("bo_boot_stab_frac", "BootStab", "stab"),
    ]
    n = len(show)
    mat = np.full((n, len(cols)), np.nan)
    txt = [[""] * len(cols) for _ in range(n)]
    for i, r in show.iterrows():
        for j, (k, _, kind) in enumerate(cols):
            val = r[k]
            if not (isinstance(val, (int, float)) and math.isfinite(val)):
                txt[i][j] = "NA"
                continue
            if kind == "cv":
                txt[i][j] = f"{val:.3f}"
                mat[i, j] = np.clip((val + 0.1) / 0.82, 0, 1)
            elif kind == "rank":
                rk = int(round(val))
                txt[i][j] = f"#{rk}/7"
                mat[i, j] = 1.0 if rk == 1 else (0.8 if rk == 2 else max(0.05, 1.0 - (rk - 1) / 6.0))
            elif kind == "detp":
                txt[i][j] = f"{val:+.2f}"
                mat[i, j] = 0.88 if val < -0.5 else (0.68 if val < 0 else 0.15)
            elif kind == "stab":
                txt[i][j] = f"{val:.2f}"
                mat[i, j] = np.clip(val, 0, 1)

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad("#EEEEEE")
    axA.imshow(mat, aspect="auto", cmap=cmap, vmin=0.05, vmax=0.98)
    for i in range(n):
        for j in range(len(cols)):
            v = mat[i, j]
            tc = "#111" if (np.isnan(v) or (0.26 <= v <= 0.80)) else "white"
            axA.text(j, i, txt[i][j], ha="center", va="center", fontsize=7.5, color=tc, fontweight="bold" if j in (2, 4) else "normal")

    badge_col = {
        "TIER_A_STRICT_DUAL_TRACK_INTERSECTION": ("Strict Dual-Track", "#1B7837"),
        "TIER_B_BLOOD_ONLY_STABLE_HIT": ("Blood-Only New", P["navy"]),
        "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT": ("Collapsed Ctrl", "#B2182B"),
    }
    axA.set_yticks(np.arange(n))
    axA.set_yticklabels([f"{r['drug_id']} [{r['resource']}] ({badge_col[r['dual_track_tier']][0]})" for _, r in show.iterrows()], fontsize=7.4)
    for tick, (_, r) in zip(axA.get_yticklabels(), show.iterrows()):
        tick.set_color(badge_col[r["dual_track_tier"]][1])
    axA.set_xticks(np.arange(len(cols)))
    axA.set_xticklabels([c[1] for c in cols], fontsize=7.7, fontweight="bold")
    axA.xaxis.tick_top()
    axA.axhline(len(w_df) - 0.5, color="#111", lw=1.6)
    axA.axhline(len(w_df) + len(b_df) - 0.5, color="#111", lw=1.6)
    axA.set_title("Dual-Track Drug Prioritization & Confounding Controls", fontsize=9.2, fontweight="bold", pad=24)
    add_panel_label(axA, "a", x=-0.22, y=1.03)

    # Panel b: SCH-ETP-01 vs 6 ETP vs 18 Other T-ALL predictions for 6 flagship drugs
    axB = fig.add_subplot(gs[0, 1])
    flagship = [
        ("GDSC2", "Trametinib_1372"), ("GDSC2", "ABT737_1910"), ("GDSC2", "Navitoclax_1011"),
        ("GDSC2", "PD0325901_1060"), ("GDSC2", "Venetoclax_1909"), ("CTRP2", "decitabine"),
    ]
    z_rows = []
    for res_n, drg in flagship:
        sub_c = coh[(coh["resource"] == res_n) & (coh["drug_id"] == drg)].copy()
        mu = sub_c["prediction"].mean()
        sd = sub_c["prediction"].std()
        sub_c["z_pred"] = (sub_c["prediction"] - mu) / (sd if sd > 0 else 1.0)
        z_rows.append(sub_c)
    zdf = pd.concat(z_rows, ignore_index=True)

    yf = np.arange(len(flagship))
    for i, (res_n, drg) in enumerate(flagship):
        sub_d = zdf[(zdf["resource"] == res_n) & (zdf["drug_id"] == drg)]
        oth = sub_d[sub_d["cohort_group"] == "Other_T_ALL"]["z_pred"].values
        etp = sub_d[sub_d["cohort_group"] == "ETP_ALL"]["z_pred"].values
        cas = float(sub_d[sub_d["cohort_group"] == "SCH_ETP_01_Case"]["z_pred"].iloc[0])
        axB.scatter(oth, np.full(len(oth), i + 0.14) + np.random.default_rng(i).uniform(-0.05, 0.05, len(oth)),
                    s=18, color=P["grey"], alpha=0.65, label="Other T-ALL (n=18)" if i == 0 else None)
        axB.scatter(etp, np.full(len(etp), i - 0.14) + np.random.default_rng(10 + i).uniform(-0.04, 0.04, len(etp)),
                    s=28, color=P["blue"], ec="#111", lw=0.4, label="ETP-ALL ref (n=6)" if i == 0 else None)
        axB.scatter([cas], [i - 0.14], s=85, marker="*", color=P["red"], ec="#111", lw=0.6, zorder=5,
                    label="SCH-ETP-01 case" if i == 0 else None)

    axB.axvline(0.0, color="#555", ls=":", lw=0.9)
    axB.set_yticks(yf)
    axB.set_yticklabels([f"{d} ({r})" for r, d in flagship], fontsize=7.6)
    axB.set_ylim(len(flagship) + 0.35, -0.75)
    axB.set_xlabel("<-- Lower Predicted LN_IC50 / AUC (Higher Relative Sensitivity) [Within-Drug z-score]", fontsize=7.8)
    axB.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94)
    axB.set_title("SCH-ETP-01 Sensitivity Ranking Within ETP-ALL & T-ALL", fontsize=9.0, fontweight="bold", pad=10)
    add_panel_label(axB, "b")

    # Panel c: LINCS Exploratory Summary + 3-Layer Causal Boundary
    axC = fig.add_subplot(gs[1, 1])
    top_l = lincs.sort_values(["A2_main_exploratory_screen_blood_cells", "A2_main_exploratory_screen_cells"], ascending=False).head(8).iloc[::-1]
    yl = np.arange(len(top_l))
    axC.barh(yl - 0.16, top_l["A2_main_exploratory_screen_cells"], height=0.30, color=P["slate"], ec="#111", lw=0.4, label="A2 hit cells (all)")
    axC.barh(yl + 0.16, top_l["A2_main_exploratory_screen_blood_cells"], height=0.30, color=P["purple"], ec="#111", lw=0.4, label="A2 hit cells (blood)")
    axC.set_yticks(yl)
    axC.set_yticklabels([f"{r['cmap_names']}" for _, r in top_l.iterrows()], fontsize=7.4)
    axC.set_xlim(0, 15.2)
    axC.set_xlabel("Matched Perturbation Cells (11,777 QC compounds; Primary A 42/5 insufficient)", fontsize=7.8)
    axC.legend(loc="lower right", fontsize=7.0, frameon=True)
    axC.text(0.98, 0.96,
             "Three-Layer Causal Separation:\n"
             "L1. Bulk sensitivity (MEK/BCL2/Decitabine): ESTABLISHED\n"
             "L2. Canonical NPM1 fusion signatures: NOT EXCEEDED\n"
             "L3. NPM1::LAMC3 fusion-specific addiction: PENDING\n"
             "    isogenic KI/degron proof (cannot infer from L1)",
             transform=axC.transAxes, ha="right", va="top", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.28", fc="#FFF5F0", ec=P["red"]))
    axC.set_title("LINCS L1000 Perturbation Context & Causal Boundaries", fontsize=9.0, fontweight="bold", pad=10)
    add_panel_label(axC, "c")

    return export_cci_figure(fig, FIGDIR, "Fig6_DualTrack_Intersection_CohortRank")


def render_fig7() -> dict:
    """Fig 7 [3D-UPGRADED + BCL-2 FAMILY SELECTIVITY]: PyMOL 3D Binding Pockets (a, b),
    5-Structure Crystal Redocking Validation (c), 11x4 Target-Family Selectivity Matrix (d),
    8x100 ns Explicit-Solvent Holo-MD RMSD (e), 3D FEL Funnels (f),
    6-Holo OBC2 MM/GBSA Selectivity Benchmarking (g), and Residue Selectivity Switch Hotspots (h)."""
    EXT_BCL = P8 / "extensions/bcl2_family_selectivity"
    redock = json.loads((P7B / "docking/redocking_validation.json").read_text(encoding="utf-8"))
    redock_ext = json.loads((EXT_BCL / "docking/bcl_family_redocking_validation.json").read_text(encoding="utf-8"))
    dock_df = pd.read_csv(EXT_BCL / "tables/family_selectivity_docking_matrix.tsv", sep="\t")
    md_df = pd.read_csv(P7B / "md/analysis/md_and_mmgbsa_summary.tsv", sep="\t")
    md_ext = pd.read_csv(EXT_BCL / "tables/bclxl_md_and_mmgbsa_summary.tsv", sep="\t")
    md_all = pd.concat([md_df, md_ext], ignore_index=True)
    hs_df = pd.read_csv(P7B / "md/analysis/mmgbsa_per_residue_hotspots.tsv", sep="\t")
    hs_ext = pd.read_csv(EXT_BCL / "tables/bclxl_mmgbsa_hotspots.tsv", sep="\t")
    ana_dir = P7B / "md/analysis"
    ext_tab = EXT_BCL / "tables"

    fig = plt.figure(figsize=(16.0, 18.4))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1.12, 0.98, 1.04, 1.00], hspace=0.40, wspace=0.28)

    # Panel a: PyMOL 3D BCL-2 (6O0K) + Venetoclax Equilibrium Pocket (81.0 ns) & Redock Inset
    axA = fig.add_subplot(gs[0, 0])
    axA.imshow(load_trimmed_png(R3D / "bcl2_venetoclax_pocket_3d.png", pad=6))
    axA.set_xticks([])
    axA.set_yticks([])
    for sp in axA.spines.values():
        sp.set_visible(True)
        sp.set_color("#D0D7DE")
        sp.set_linewidth(0.9)
    axA.text(0.025, 0.97,
             "ASP103 (56% HB, -23.8 kcal/mol)\nASN143 (27% HB) | GLY145 (25%)\nΔG_bind = -81.9 ± 4.4 kcal/mol",
             transform=axA.transAxes, ha="left", va="top", fontsize=7.1, fontweight="bold", color=P["navy"],
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=P["navy"], alpha=0.92))
    axA.text(0.025, 0.03,
             "Sticks: Venetoclax (blue) | Pocket residues (slate) | H-bonds (orange)",
             transform=axA.transAxes, ha="left", va="bottom", fontsize=6.7,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.90))
    axA_in = axA.inset_axes([0.65, 0.62, 0.33, 0.35])
    axA_in.imshow(load_trimmed_png(R3D / "bcl2_redock_overlay_3d.png", pad=6))
    axA_in.set_xticks([])
    axA_in.set_yticks([])
    for sp in axA_in.spines.values():
        sp.set_visible(True)
        sp.set_color("#222222")
        sp.set_linewidth(1.0)
    axA_in.text(0.5, 0.04, "Redock Mode 1: 1.44 Å", transform=axA_in.transAxes, ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color=P["navy"],
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90))
    axA.set_title("BCL-2 (6O0K) Equilibrium Complex with Venetoclax", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axA, "a", x=-0.06, y=1.05)

    # Panel b: PyMOL 3D MEK1·MgATP (1S9J) + Trametinib Allosteric Pocket (69.8 ns) & Redock Inset
    axB = fig.add_subplot(gs[0, 1])
    axB.imshow(load_trimmed_png(R3D / "mek1_trametinib_pocket_3d.png", pad=6))
    axB.set_xticks([])
    axB.set_yticks([])
    for sp in axB.spines.values():
        sp.set_visible(True)
        sp.set_color("#D0D7DE")
        sp.set_linewidth(0.9)
    axB.text(0.025, 0.97,
             "PHE209 (100% HB, -11.6 kcal/mol)\nLYS97 (31% HB, -23.5) | ATP + Mg2+\nΔG_bind = -53.6 ± 3.3 kcal/mol",
             transform=axB.transAxes, ha="left", va="top", fontsize=7.1, fontweight="bold", color="#991B1B",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=P["red"], alpha=0.92))
    axB.text(0.025, 0.03,
             "Trametinib (red) | ATP (purple) | Mg2+ (green) | H-bonds (orange)",
             transform=axB.transAxes, ha="left", va="bottom", fontsize=6.7,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.90))
    axB_in = axB.inset_axes([0.65, 0.62, 0.33, 0.35])
    axB_in.imshow(load_trimmed_png(R3D / "mek1_redock_overlay_3d.png", pad=6))
    axB_in.set_xticks([])
    axB_in.set_yticks([])
    for sp in axB_in.spines.values():
        sp.set_visible(True)
        sp.set_color("#222222")
        sp.set_linewidth(1.0)
    axB_in.text(0.5, 0.04, "PD318088 Mode 2: 0.62 Å", transform=axB_in.transAxes, ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color="#B24A00",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90))
    axB.set_title("MEK1·MgATP (1S9J) Allosteric Complex with Trametinib", fontsize=9.2, fontweight="bold", pad=8)
    add_panel_label(axB, "b", x=-0.06, y=1.05)

    # Panel c: 5-Crystal Co-Ligand Redocking Validation (< 2.0 A across BCL-2, BCL-XL, MCL-1, MEK1)
    axC = fig.add_subplot(gs[1, 0])
    all_rd = {**redock, **redock_ext}
    keys = [
        "BCL2_6O0K__Venetoclax",
        "BCLXL_2YXJ__ABT-737",
        "MCL1_6O6F__LOD",
        "MEK1_1S9J_MgATP__PD318088",
        "MEK1_3EQG_MgADP__PD0325901",
    ]
    rlabels = [
        "BCL-2\n(6O0K)\n+Ven",
        "BCL-XL\n(2YXJ)\n+ABT737",
        "MCL-1\n(6O6F)\n+LOD",
        "MEK1\n(1S9J)\n+PD318",
        "MEK1\n(3EQG)\n+PD032",
    ]
    m1 = [all_rd[k]["mode1_rmsd_A"] for k in keys]
    b3 = [all_rd[k]["best_top3_rmsd_A"] for k in keys]
    affs = [all_rd[k]["mode1_affinity_kcal_mol"] for k in keys]
    x = np.arange(len(keys))
    w = 0.35
    axC.bar(x - w / 2, m1, width=w, color=P["navy"], ec="#111", lw=0.7, label="Mode 1 RMSD")
    axC.bar(x + w / 2, b3, width=w, color=P["teal"], ec="#111", lw=0.7, label="Best Top-3 RMSD")
    axC.axhline(2.0, color=P["red"], ls="--", lw=1.2, label="Validation cutoff (2.0 Å)")
    for i, (r1, r3, af) in enumerate(zip(m1, b3, affs)):
        axC.text(i - w / 2, r1 + 0.05, f"{r1:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        axC.text(i + w / 2, r3 + 0.05, f"{r3:.2f}", ha="center", va="bottom", fontsize=6.9)
        axC.text(i, 2.11, f"{af:.1f}", ha="center", va="bottom", fontsize=6.8, color="#333333")
    axC.set_xticks(x)
    axC.set_xticklabels(rlabels, fontsize=7.4)
    axC.set_ylabel("Unaligned Heavy-Atom Symmetry RMSD (Å)")
    axC.set_ylim(0, 2.68)
    axC.set_title("Five-Crystal Co-Ligand Redocking Validation", fontsize=8.8, fontweight="bold", pad=10)
    axC.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
    add_panel_label(axC, "c", x=-0.10, y=1.06)

    # Panel d: 11-Drug x 4-Target Selectivity Cross-Docking Heatmap (BCL-2, BCL-XL, MCL-1, MEK1)
    axD = fig.add_subplot(gs[1, 1])
    drug_order = [
        "Venetoclax", "Navitoclax", "ABT-737",
        "Trametinib", "PD0325901", "Selumetinib", "PD318088",
        "Decitabine", "Fludarabine", "Belinostat", "Docetaxel",
    ]
    rec_order = ["BCL2_6O0K", "BCLXL_2YXJ", "MCL1_6O6F", "MEK1_1S9J_MgATP"]
    rec_labels = ["BCL-2\n(6O0K)", "BCL-XL\n(2YXJ)", "MCL-1\n(6O6F)", "MEK1·ATP\n(1S9J)"]
    piv_aff = dock_df.pivot(index="ligand", columns="receptor", values="top1_affinity_kcal_mol").loc[drug_order, rec_order]
    mat = piv_aff.values
    im = axD.imshow(mat, cmap="YlGnBu_r", aspect="auto", vmin=-12.5, vmax=-5.0)
    axD.set_xticks(np.arange(len(rec_order)))
    axD.set_xticklabels(rec_labels, fontsize=7.8, fontweight="bold")
    axD.set_yticks(np.arange(len(drug_order)))
    axD.set_yticklabels(drug_order, fontsize=7.9)
    for i in range(len(drug_order)):
        for j in range(len(rec_order)):
            val = mat[i, j]
            txt_col = "white" if val <= -9.1 else "#111111"
            axD.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.4, color=txt_col, fontweight="bold" if val <= -8.8 else "normal")
    for ydiv in (2.5, 6.5, 8.5):
        axD.axhline(ydiv, color="white", lw=1.6)
    axD.axvline(2.5, color="white", lw=1.8)
    cbar = fig.colorbar(im, ax=axD, fraction=0.048, pad=0.03)
    cbar.set_label("AutoDock Vina Affinity (kcal/mol)", fontsize=7.8)
    axD.set_title("Target-Family Cross-Docking Selectivity Matrix", fontsize=8.8, fontweight="bold", pad=10)
    add_panel_label(axD, "d", x=-0.16, y=1.06)

    # Panel e: 8 x 100 ns Explicit-Solvent Holo-MD Stability & Ligand Retention
    gs_e = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 0], wspace=0.28)
    axE1 = fig.add_subplot(gs_e[0, 0])
    axE2 = fig.add_subplot(gs_e[0, 1])

    md_colors = {
        "BCL2_6O0K__Apo": "#888888",
        "BCL2_6O0K__Venetoclax": P["navy"],
        "BCL2_6O0K__Navitoclax": P["blue"],
        "BCLXL_2YXJ__Venetoclax": P["teal"],
        "BCLXL_2YXJ__Navitoclax": P["purple"],
        "MEK1_1S9J_MgATP__Apo": "#555555",
        "MEK1_1S9J_MgATP__Trametinib": P["red"],
        "MEK1_1S9J_MgATP__PD0325901": P["amber"],
    }
    md_labels = {
        "BCL2_6O0K__Apo": "BCL-2 Apo",
        "BCL2_6O0K__Venetoclax": "BCL-2 + Ven",
        "BCL2_6O0K__Navitoclax": "BCL-2 + Nav",
        "BCLXL_2YXJ__Venetoclax": "BCL-XL + Ven",
        "BCLXL_2YXJ__Navitoclax": "BCL-XL + Nav",
        "MEK1_1S9J_MgATP__Apo": "MEK1 Apo",
        "MEK1_1S9J_MgATP__Trametinib": "MEK1 + Tram",
        "MEK1_1S9J_MgATP__PD0325901": "MEK1 + PD032",
    }
    ts_map = {}
    for tag in md_colors:
        p_ts = (ext_tab / f"timeseries_{tag}.tsv") if tag.startswith("BCLXL_") else (ana_dir / f"timeseries_{tag}.tsv")
        ts_map[tag] = pd.read_csv(p_ts, sep="\t")

    axE1.axvspan(50, 100, color="#F0F4F8", alpha=0.85, zorder=0)
    for tag, df in ts_map.items():
        sm = df["backbone_rmsd_A"].rolling(10, min_periods=1).mean()
        axE1.plot(df["time_ns"], df["backbone_rmsd_A"], color=md_colors[tag], alpha=0.14, lw=0.5)
        axE1.plot(df["time_ns"], sm, color=md_colors[tag], ls="--" if tag.endswith("Apo") else "-", lw=1.35, label=md_labels[tag])
    axE1.set_xlim(0, 100)
    axE1.set_ylim(0, 3.45)
    axE1.set_xlabel("Time (ns)", fontsize=8.0)
    axE1.set_ylabel("Backbone RMSD (Å)", fontsize=8.0)
    axE1.set_title("Backbone Stability (8 × 100 ns)", fontsize=8.6, fontweight="bold")
    axE1.legend(loc="upper left", ncol=2, fontsize=5.6, frameon=True, facecolor="white", framealpha=0.92, handlelength=1.4, columnspacing=0.7)

    axE2.axvspan(50, 100, color="#F0F4F8", alpha=0.85, zorder=0)
    for tag in [
        "BCL2_6O0K__Venetoclax", "BCL2_6O0K__Navitoclax",
        "BCLXL_2YXJ__Venetoclax", "BCLXL_2YXJ__Navitoclax",
        "MEK1_1S9J_MgATP__Trametinib", "MEK1_1S9J_MgATP__PD0325901",
    ]:
        df = ts_map[tag]
        mr = md_all[md_all["tag"] == tag].iloc[0]
        sm = df["ligand_rmsd_A"].rolling(10, min_periods=1).mean()
        axE2.plot(df["time_ns"], df["ligand_rmsd_A"], color=md_colors[tag], alpha=0.16, lw=0.5)
        axE2.plot(df["time_ns"], sm, color=md_colors[tag], lw=1.4,
                  label=f"{md_labels[tag]} ({mr['eq_ligand_rmsd_mean_A']:.2f} Å)")
    axE2.set_xlim(0, 100)
    axE2.set_ylim(0, 5.25)
    axE2.set_xlabel("Time (ns)", fontsize=8.0)
    axE2.set_ylabel("Ligand RMSD (Å)", fontsize=8.0)
    axE2.set_title("Ligand Stability (6 × 100 ns)", fontsize=8.6, fontweight="bold")
    axE2.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.92)
    add_panel_label(axE1, "e", x=-0.24, y=1.08)

    # Panel f: Twin 3D Free Energy Landscape Funnels (post-1 ns) for Venetoclax & Trametinib
    gs_f = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 1], wspace=0.14)
    kbt = 0.001987204 * 310.0
    axF_first = None
    last_surf = None
    for idx_f, (tag, short_t) in enumerate([
        ("BCL2_6O0K__Venetoclax", "FEL: BCL-2 + Venetoclax"),
        ("MEK1_1S9J_MgATP__Trametinib", "FEL: MEK1 + Trametinib"),
    ]):
        ax_f = fig.add_subplot(gs_f[0, idx_f], projection="3d")
        if idx_f == 0:
            axF_first = ax_f
        df = ts_map[tag].iloc[10:]
        x_v = df["backbone_rmsd_A"].values
        y_v = df["protein_rg_nm"].values * 10.0
        H, xe, ye = np.histogram2d(x_v, y_v, bins=26)
        H_smooth = gaussian_filter(H, sigma=1.15)
        prob = (H_smooth + 1e-12) / (H_smooth.sum() + 1e-12)
        F = -kbt * np.log(prob)
        F = np.minimum(F - np.min(F), 4.2)
        xc = 0.5 * (xe[:-1] + xe[1:])
        yc = 0.5 * (ye[:-1] + ye[1:])
        X, Y = np.meshgrid(xc, yc)
        Z = F.T
        last_surf = ax_f.plot_surface(
            X, Y, Z, cmap="viridis", rstride=1, cstride=1,
            linewidth=0, antialiased=True, alpha=0.92, vmin=0.0, vmax=4.2
        )
        ax_f.contourf(X, Y, Z, zdir="z", offset=-0.45, levels=np.linspace(0, 4.2, 10), cmap="viridis", alpha=0.88)
        ax_f.set_zlim(-0.45, 4.4)
        ax_f.view_init(elev=27, azim=-50)
        for pane in (ax_f.xaxis.pane, ax_f.yaxis.pane, ax_f.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor("#CCCCCC")
        ax_f.tick_params(labelsize=6.2, pad=1)
        ax_f.set_xlabel("RMSD (Å)", fontsize=7.0, labelpad=2)
        ax_f.set_ylabel("Rg (Å)", fontsize=7.0, labelpad=2)
        if idx_f == 1:
            ax_f.set_zticklabels([])
        ax_f.set_title(short_t, fontsize=8.4, fontweight="bold", pad=2)
    cb = fig.colorbar(last_surf, ax=ax_f, shrink=0.58, aspect=14, pad=0.06)
    cb.ax.tick_params(labelsize=6.6)
    cb.set_label("ΔF (kcal/mol)", fontsize=7.2)
    axF_first.text2D(-0.16, 1.09, "f", transform=axF_first.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color="#111111")

    # Panel g: 6-Holo OBC2 MM/GBSA Thermodynamic Benchmarking (BCL-2 vs BCL-XL & MEK1)
    axG = fig.add_subplot(gs[3, 0])
    holo_tags = [
        "BCL2_6O0K__Venetoclax", "BCL2_6O0K__Navitoclax",
        "BCLXL_2YXJ__Venetoclax", "BCLXL_2YXJ__Navitoclax",
        "MEK1_1S9J_MgATP__PD0325901", "MEK1_1S9J_MgATP__Trametinib",
    ]
    short_h = ["BCL-2\n+Ven", "BCL-2\n+Nav", "BCL-XL\n+Ven", "BCL-XL\n+Nav", "MEK1\n+PD032", "MEK1\n+Tram"]
    sub_m = md_all.set_index("tag").loc[holo_tags]
    xp = np.arange(len(holo_tags))
    w = 0.19
    axG.bar(xp - 1.5 * w, sub_m["dE_nb_kcal"], width=w, color=P["blue"], ec="#111", lw=0.55, label="ΔE_nb (vdW+Elec)")
    axG.bar(xp - 0.5 * w, sub_m["dG_gb_kcal"], width=w, color=P["salmon"], ec="#111", lw=0.55, label="ΔG_GB (Polar)")
    axG.bar(xp + 0.5 * w, sub_m["dG_sa_kcal"], width=w, color=P["teal"], ec="#111", lw=0.55, label="ΔG_SA (Nonpolar)")
    axG.bar(xp + 1.5 * w, sub_m["dG_total_kcal"], width=w, yerr=sub_m["dG_total_sd"], capsize=2.5, color=P["navy"], ec="#111", lw=0.75, label="ΔG_bind Total")
    for xi, (tot, sd) in zip(xp, zip(sub_m["dG_total_kcal"], sub_m["dG_total_sd"])):
        axG.text(xi + 1.5 * w, tot - sd - 3.0, f"{tot:.1f}", ha="center", va="top", fontsize=6.9, fontweight="bold", color=P["navy"])
    axG.axvline(3.5, color="#888888", ls="--", lw=0.9)
    axG.axhline(0, color="#222222", lw=0.8)
    axG.text(0.02, 0.96, "Relative BCL-2 vs. BCL-XL shift:\nΔΔG_rel = -8.37 kcal/mol (Ven vs. Nav)\n[Nav gains -8.98 kcal/mol on BCL-XL]",
             transform=axG.transAxes, ha="left", va="top", fontsize=6.6, fontweight="bold", color="#115726",
             bbox=dict(boxstyle="round,pad=0.20", fc="#F0FFF4", ec="#115726", alpha=0.95))
    axG.set_xticks(xp)
    axG.set_xticklabels(short_h, fontsize=7.6)
    axG.set_ylabel("Energy Contribution (kcal/mol)")
    axG.set_ylim(-135, 88)
    axG.set_title("Equilibrium MM/GBSA Binding Thermodynamics (50–100 ns)", fontsize=8.8, fontweight="bold", pad=10)
    axG.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6)
    add_panel_label(axG, "g", x=-0.10, y=1.06)

    # Panel h: Pocket Hotspots & BCL-2 vs BCL-XL Residue Selectivity Switch (ARG100 14.1 kcal/mol flip)
    axH = fig.add_subplot(gs[3, 1])
    hs_v = hs_df[(hs_df["system"] == "BCL2_6O0K__Venetoclax") & (~hs_df["residue"].str.startswith(("ATP", "MG")))].sort_values("mean_direct_plus_sa_kcal").head(4)
    hs_t = hs_df[(hs_df["system"] == "MEK1_1S9J_MgATP__Trametinib") & (~hs_df["residue"].str.startswith(("ATP", "MG")))].sort_values("mean_direct_plus_sa_kcal").head(4)
    xl_ven_g96 = float(hs_ext[(hs_ext["system"] == "BCLXL_2YXJ__Venetoclax") & (hs_ext["residue"] == "GLU96")]["mean_direct_plus_sa_kcal"].iloc[0])
    xl_ven_r100 = float(hs_ext[(hs_ext["system"] == "BCLXL_2YXJ__Venetoclax") & (hs_ext["residue"] == "ARG100")]["mean_direct_plus_sa_kcal"].iloc[0])
    xl_nav_r100 = float(hs_ext[(hs_ext["system"] == "BCLXL_2YXJ__Navitoclax") & (hs_ext["residue"] == "ARG100")]["mean_direct_plus_sa_kcal"].iloc[0])
    xl_nav_y195 = float(hs_ext[(hs_ext["system"] == "BCLXL_2YXJ__Navitoclax") & (hs_ext["residue"] == "TYR195")]["mean_direct_plus_sa_kcal"].iloc[0])

    combined_lbls = (
        [f"BCL2:{r} (Ven)" for r in hs_v["residue"]]
        + ["BCLXL:GLU96 (Ven)", "BCLXL:ARG100 (Ven)", "BCLXL:ARG100 (Nav)", "BCLXL:TYR195 (Nav)"]
        + [f"MEK1:{r} (Tram)" for r in hs_t["residue"]]
    )
    combined_vals = (
        list(hs_v["mean_direct_plus_sa_kcal"])
        + [xl_ven_g96, xl_ven_r100, xl_nav_r100, xl_nav_y195]
        + list(hs_t["mean_direct_plus_sa_kcal"])
    )
    combined_cols = (
        [P["navy"]] * 4
        + [P["teal"], "#D95F02", P["purple"], P["purple"]]
        + [P["red"]] * 4
    )
    yp = np.arange(len(combined_lbls))[::-1]
    axH.barh(yp, combined_vals, color=combined_cols, ec="#111", lw=0.6, height=0.68)
    for y_i, val in zip(yp, combined_vals):
        if val < 0:
            axH.text(val - 0.5, y_i, f"{val:.1f}", ha="right", va="center", fontsize=7.0, fontweight="bold")
        else:
            axH.text(val + 0.4, y_i, f"+{val:.1f} (repul.)", ha="left", va="center", fontsize=6.9, fontweight="bold", color="#B24A00")
    axH.axhline(7.5, color="#888888", ls="--", lw=0.8)
    axH.axhline(3.5, color="#888888", ls="--", lw=0.8)
    axH.set_yticks(yp)
    axH.set_yticklabels(combined_lbls, fontsize=7.3)
    axH.set_xlim(-29.5, 9.8)
    axH.axvline(0, color="#222222", lw=0.8)
    axH.set_xlabel("Mean Direct + Nonpolar SASA Energy (kcal/mol)")
    axH.set_title("Key Binding Hotspots & BCL-XL ARG100 Selectivity Switch", fontsize=8.6, fontweight="bold", pad=10)
    add_panel_label(axH, "h", x=-0.16, y=1.06)

    return export_cci_figure(fig, FIGDIR, "Fig7_Downstream_Docking_HoloMD_MMGBSA")


import matplotlib.gridspec as gridspec  # noqa: E402


def main() -> int:
    meta = {
        "Fig1": render_fig1(),
        "Fig2": render_fig2(),
        "Fig3": render_fig3(),
        "Fig4": render_fig4(),
        "Fig5": render_fig5(),
        "Fig6": render_fig6(),
        "Fig7": render_fig7(),
    }
    print(json.dumps({
        "main_figures_rendered": list(meta.keys()),
        "png_bytes": {k: v["png"]["bytes"] for k, v in meta.items()},
        "tiff_bytes": {k: v["tiff"]["bytes"] for k, v in meta.items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
