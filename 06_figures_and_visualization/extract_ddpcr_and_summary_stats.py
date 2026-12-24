# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 7A Step 1:
1A. Extract authentic Bio-Rad QX200 ddPCR 2D image XObject (xref=51) from Page 2 of the PDF.
1B. Compute Normal BM (GSE117498) & Thymus (Park et al.) vs ETP-ALL/T-ALL/SCH_ETP_01 NPM1 vs LAMC3 contrast.
1C. Compute Blood-Only vs Pan-Cancer Collapsed Drug MoA mapping & Fisher's exact enrichment.
1D. Extract SCH-ETP-01 vs 6 ETP vs 18 Other T-ALL prediction distributions & 100-bootstrap 95% CIs.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(r"./workspace")
OUT_DATA = ROOT / "phase7_q1_manuscript/data"
OUT_DATA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "micm/dependencies"))
import fitz  # PyMuPDF


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.array([pvals[i] for i in order], dtype=float)
    raw = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(raw[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.zeros(n, dtype=float)
    for idx, orig_i in enumerate(order):
        out[orig_i] = float(adj[idx])
    return out.tolist()


def extract_ddpcr_image() -> Path:
    pdf_p = Path(r"./clinical_data_restricted\SCH_ETP_01\305001_[deidentified_zh_text]_[deidentified_zh_text]_[deidentified_zh_text]_[deidentified_zh_text]__[deidentified_zh_text]_[deidentified_zh_text]_[deidentified_zh_text]PCR_[deidentified_zh_text]PCR[deidentified_zh_text]Fusion（IN）.pdf")
    doc = fitz.open(str(pdf_p))
    base = doc.extract_image(51)
    raw_out = OUT_DATA / "ddpcr_qx200_2d_raw.jpg"
    raw_out.write_bytes(base["image"])
    print(f"[1A] Extracted xref=51 ({base['width']}x{base['height']} {base['ext']}, {len(base['image'])} bytes) -> {raw_out}")
    return raw_out


def compute_hematopoietic_contrast() -> None:
    rows = []

    # 1. Normal Bone Marrow (GSE117498, 9 FACS gates, 2 adult donors)
    bm_p = ROOT / "phase3_mechanism/06_bm/bm_pseudobulk.tsv.gz"
    bm = pd.read_csv(bm_p, sep="\t")
    bm_cols = [c for c in bm.columns if c != "gene_id"]
    lib_sizes = bm[bm_cols].sum(axis=0)
    sub_bm = bm[bm["gene_id"].isin(["ENSG00000181163", "ENSG00000050555", "NPM1", "LAMC3"])].set_index("gene_id")
    # Check symbols vs ensembl
    for sym in ["NPM1", "LAMC3"]:
        if sym in sub_bm.index:
            for col in bm_cols:
                cnt = float(sub_bm.loc[sym, col])
                cpm = cnt * 1e6 / float(lib_sizes[col])
                rows.append({
                    "cohort": "Normal_BM_GSE117498",
                    "group_or_state": col.split("__")[-1],
                    "donor_or_sample": col,
                    "gene_symbol": sym,
                    "raw_count": cnt,
                    "cpm_or_tpm": cpm,
                    "log2_val_plus1": math.log2(cpm + 1.0),
                    "scale_unit": "CPM",
                })

    # 2. Normal Human Thymus (P307 Park et al., eligible_primary20 == True)
    th_meta = pd.read_csv(ROOT / "phase3_mechanism/07_thymus/thymus_pseudobulk_samples.tsv", sep="\t")
    elig = th_meta[th_meta["eligible_primary20"].astype(str).str.upper() == "TRUE"].copy()
    elig_ids = elig["pseudobulk_id"].tolist()

    # Compute library sizes cleanly across whole thymus pseudobulk
    th_p = ROOT / "phase3_mechanism/07_thymus/thymus_pseudobulk.tsv.gz"
    th_lib = {c: 0.0 for c in elig_ids}
    target_th = {}
    for chunk in pd.read_csv(th_p, sep="\t", usecols=["gene_id"] + elig_ids, chunksize=5000):
        for c in elig_ids:
            th_lib[c] += float(chunk[c].sum())
        hit = chunk[chunk["gene_id"].isin(["ENSG00000181163", "ENSG00000050555"])]
        for _, r in hit.iterrows():
            target_th[r["gene_id"]] = r

    id_to_sym = {"ENSG00000181163": "NPM1", "ENSG00000050555": "LAMC3"}
    for _, mr in elig.iterrows():
        pb_id = mr["pseudobulk_id"]
        st = mr["state"]
        for gid, sym in id_to_sym.items():
            cnt = float(target_th[gid][pb_id])
            cpm = cnt * 1e6 / th_lib[pb_id] if th_lib[pb_id] > 0 else float("nan")
            rows.append({
                "cohort": "Normal_Thymus_Park_primary20",
                "group_or_state": st,
                "donor_or_sample": f"{mr['donor_id']}_{pb_id}",
                "gene_symbol": sym,
                "raw_count": cnt,
                "cpm_or_tpm": cpm,
                "log2_val_plus1": math.log2(cpm + 1.0),
                "scale_unit": "CPM",
            })

    # 3. Same-pipeline Leukemia Cohort (SCH_ETP_01 + 6 ETP + 18 T-ALL, Salmon TPM)
    sm = pd.read_csv(ROOT / "phase6_drug_prioritization_v1/inputs/sample_manifest.tsv", sep="\t")
    grp_map = dict(zip(sm["sample_id"], sm["group"]))
    tpm_df = pd.read_csv(ROOT / "phase2_driver_20261117/tables/GSE243914_case_reference_TPM.tsv", sep="\t")
    tpm_sub = tpm_df[tpm_df["Name"].isin(["ENSG00000181163", "ENSG00000050555"])].set_index("Name")
    for s_col in [c for c in tpm_df.columns if c != "Name"]:
        g_raw = grp_map.get(s_col, "Unknown")
        st_lbl = "SCH_ETP_01_Case" if g_raw == "case" else ("Disease_ETP_ALL" if g_raw == "ETP-ALL" else "Disease_Other_T_ALL")
        for gid, sym in id_to_sym.items():
            val = float(tpm_sub.loc[gid, s_col])
            rows.append({
                "cohort": "Leukemia_SamePipeline_Salmon_TPM",
                "group_or_state": st_lbl,
                "donor_or_sample": s_col,
                "gene_symbol": sym,
                "raw_count": float("nan"),
                "cpm_or_tpm": val,
                "log2_val_plus1": math.log2(val + 1.0),
                "scale_unit": "TPM",
            })

    out_df = pd.DataFrame(rows)
    out_p = OUT_DATA / "hematopoietic_npm1_lamc3_expression.tsv"
    out_df.to_csv(out_p, sep="\t", index=False)
    print(f"[1B] Wrote {len(out_df)} rows to {out_p}")
    summary = out_df.groupby(["cohort", "group_or_state", "gene_symbol"])["log2_val_plus1"].agg(["count", "median", "mean"]).reset_index()
    print(summary.to_string(index=False))


def normalize_name(s: str) -> str:
    s = re.sub(r"_[0-9]+$", "", str(s).strip())
    s = re.sub(r"\s*\(.*?\)\s*", "", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


CANONICAL_MOA_FALLBACK = {
    "trametinib": ("MEK inhibitor", "MAP2K1;MAP2K2"),
    "selumetinib": ("MEK inhibitor", "MAP2K1;MAP2K2"),
    "pd0325901": ("MEK inhibitor", "MAP2K1;MAP2K2"),
    "pd318088": ("MEK inhibitor", "MAP2K1;MAP2K2"),
    "refametinib": ("MEK inhibitor", "MAP2K1;MAP2K2"),
    "cobimetinib": ("MEK inhibitor", "MAP2K1;MAP2K2"),
    "binimetinib": ("MEK inhibitor", "MAP2K1;MAP2K2"),
    "erk2440": ("ERK inhibitor", "MAPK1;MAPK3"),
    "erk6604": ("ERK inhibitor", "MAPK1;MAPK3"),
    "sch772984": ("ERK inhibitor", "MAPK1;MAPK3"),
    "ulixertinib": ("ERK inhibitor", "MAPK1;MAPK3"),
    "vx11e": ("ERK inhibitor", "MAPK1;MAPK3"),
    "abt737": ("BCL2/BCL-XL inhibitor", "BCL2;BCL2L1;BCL2L2"),
    "navitoclax": ("BCL2/BCL-XL inhibitor", "BCL2;BCL2L1;BCL2L2"),
    "venetoclax": ("BCL2/BCL-XL inhibitor", "BCL2"),
    "abt199": ("BCL2/BCL-XL inhibitor", "BCL2"),
    "wehi539": ("BCL2/BCL-XL inhibitor", "BCL2L1"),
    "decitabine": ("DNA methyltransferase / nucleoside analog", "DNMT1"),
    "azacitidine": ("DNA methyltransferase / nucleoside analog", "DNMT1"),
    "fludarabine": ("DNA methyltransferase / nucleoside analog", "RRM1;POLA1"),
    "cytarabine": ("DNA methyltransferase / nucleoside analog", "POLB"),
    "nelarabine": ("DNA methyltransferase / nucleoside analog", "Purine nucleoside analog"),
    "gemcitabine": ("DNA methyltransferase / nucleoside analog", "RRM1;TYMS"),
    "linsitinib": ("IGF1R inhibitor", "IGF1R;INSR"),
    "bms754807": ("IGF1R inhibitor", "IGF1R;INSR"),
    "nvpadw742": ("IGF1R inhibitor", "IGF1R"),
    "nilotinib": ("ABL/BCR-ABL tyrosine kinase inhibitor", "ABL1;KIT;PDGFRB"),
    "dasatinib": ("ABL/SRC tyrosine kinase inhibitor", "ABL1;SRC;LCK"),
    "nutlin3a": ("MDM2 inhibitor", "MDM2"),
    "olaparib": ("PARP inhibitor", "PARP1;PARP2"),
    "barasertib": ("Aurora kinase inhibitor", "AURKB"),
    "zm447439": ("Aurora kinase inhibitor", "AURKA;AURKB"),
    "tretinoin": ("Retinoid receptor agonist", "RARA;RARB;RARG"),
    "gdc0941": ("PI3K/AKT/mTOR inhibitor", "PIK3CA;PIK3CD"),
    "pictilisib": ("PI3K/AKT/mTOR inhibitor", "PIK3CA;PIK3CD"),
    "brdk79669418": ("BRD/epigenetic probe", "Unannotated BRD probe"),
    "brdk50799972": ("Unannotated BRD probe", "Unannotated BRD probe"),
    "taf15496": ("TAF1 bromodomain inhibitor", "TAF1"),
    "gsk2606414": ("PERK / integrated stress inhibitor", "EIF2AK3"),
    "gdc0810": ("Estrogen receptor degrader (SERD)", "ESR1"),
    "belinostat": ("HDAC inhibitor", "HDAC1;HDAC2;HDAC3;HDAC6"),
    "lbh589": ("HDAC inhibitor", "HDACs"),
    "panobinostat": ("HDAC inhibitor", "HDACs"),
    "apicidin": ("HDAC inhibitor", "HDACs"),
    "vorinostat": ("HDAC inhibitor", "HDACs"),
    "parbendazole": ("Microtubule / tubulin inhibitor", "TUBB"),
    "paclitaxel": ("Microtubule / tubulin inhibitor", "TUBB"),
    "docetaxel": ("Microtubule / tubulin inhibitor", "TUBB"),
    "omacetaxinemepesuccinate": ("Protein synthesis / ribosome inhibitor", "RPL3"),
    "narciclasine": ("Protein synthesis / RhoA effector", "EEF1A1;RHOA"),
    "kpt185": ("XPO1 nuclear export inhibitor", "XPO1"),
    "tivantinib": ("MET / tubulin-acting agent", "MET;TUBB"),
    "snx2112": ("HSP90 inhibitor", "HSP90AA1"),
    "pf3758309": ("PAK inhibitor", "PAK1;PAK4"),
    "gsk525762a": ("BET bromodomain inhibitor", "BRD2;BRD3;BRD4"),
    "ibet151": ("BET bromodomain inhibitor", "BRD2;BRD3;BRD4"),
    "jq1": ("BET bromodomain inhibitor", "BRD2;BRD3;BRD4"),
    "cil56": ("Ferroptosis / non-apoptotic inducer", "ACACA"),
    "cil70": ("Ferroptosis / non-apoptotic inducer", "Other"),
    "b02": ("RAD51 inhibitor", "RAD51"),
}


def group_moa(raw_moa: str, norm_drug: str) -> str:
    if norm_drug in CANONICAL_MOA_FALLBACK:
        return CANONICAL_MOA_FALLBACK[norm_drug][0]
    if not raw_moa or str(raw_moa).lower() in ("nan", "none", ""):
        return "Other / Unannotated"
    m = str(raw_moa).lower()
    if "mek inhibitor" in m or "map kinase kinase" in m:
        return "MEK inhibitor"
    if "erk inhibitor" in m or "mapk1" in m:
        return "ERK inhibitor"
    if "bcl" in m:
        return "BCL2/BCL-XL inhibitor"
    if "hdac" in m or "histone deacetylase" in m:
        return "HDAC inhibitor"
    if "bromodomain" in m or "bet " in m:
        return "BET bromodomain inhibitor"
    if "tubulin" in m or "microtubule" in m:
        return "Microtubule / tubulin inhibitor"
    if "hsp" in m:
        return "HSP90 inhibitor"
    if "igf-1" in m or "igf1" in m or "insulin-like" in m:
        return "IGF1R inhibitor"
    if "pi3k" in m or "mtor" in m or "akt inhibitor" in m:
        return "PI3K/AKT/mTOR inhibitor"
    if "dna methyltransferase" in m or "nucleoside" in m or "antimetabolite" in m or "ribonucleotide reductase" in m:
        return "DNA methyltransferase / nucleoside analog"
    if "aurora" in m:
        return "Aurora kinase inhibitor"
    if "proteasome" in m:
        return "Proteasome inhibitor"
    if "parp" in m:
        return "PARP inhibitor"
    if "mdm" in m:
        return "MDM2 inhibitor"
    if "topoisomerase" in m:
        return "Topoisomerase inhibitor"
    if "cdk" in m or "cyclin-dependent" in m:
        return "CDK inhibitor"
    if "egfr" in m:
        return "EGFR inhibitor"
    if "bcr-abl" in m or "abl" in m:
        return "ABL/SRC tyrosine kinase inhibitor"
    if "jak" in m:
        return "JAK inhibitor"
    if "chk" in m or "wee1" in m or "atr " in m:
        return "Cell-cycle checkpoint (CHK/WEE1/ATR)"
    # Keep first clean clause if rare
    first = str(raw_moa).split("|")[0].split(",")[0].strip()
    return first[:42]


def compute_moa_enrichment() -> None:
    full_df = pd.read_csv(ROOT / "phase6_drug_prioritization_v1/continuation_v2/blood_only_track/tables/blood_only_full_results_v2.tsv", sep="\t")
    eval_df = full_df[full_df["bo_CV_spearman"].notna()].copy()  # 622 blood-evaluable drugs
    ci_df = pd.read_csv(ROOT / "phase6_drug_prioritization_v1/resources/lincs/compoundinfo_beta.txt", sep="\t", dtype=str)

    # Build lookup by InChIKey, pert_id, and normalized cmap_name
    by_ik = {}
    by_pert = {}
    by_name = {}
    for _, r in ci_df.dropna(subset=["moa"]).iterrows():
        moa = str(r["moa"]).strip()
        if not moa or moa.lower() == "nan":
            continue
        tgt = str(r.get("target", "")).strip()
        ik = str(r.get("inchi_key", "")).strip()
        pid = str(r.get("pert_id", "")).strip()
        nm = normalize_name(str(r.get("cmap_name", "")))
        if ik and ik not in by_ik:
            by_ik[ik] = (moa, tgt)
        if pid and pid not in by_pert:
            by_pert[pid] = (moa, tgt)
        if nm and nm not in by_name:
            by_name[nm] = (moa, tgt)

    raw_moas, moa_classes, moa_sources, targets = [], [], [], []
    for _, r in eval_df.iterrows():
        drug_id = str(r["drug_id"])
        nd = normalize_name(drug_id)
        ik = str(r.get("PubChem_InChIKey", "")).strip()
        src = "UNMAPPED"
        raw_m, tgt = "", ""
        if nd in CANONICAL_MOA_FALLBACK:
            raw_m, tgt = CANONICAL_MOA_FALLBACK[nd]
            src = "Curated_Canonical_Oncology_MoA"
        elif ik and ik in by_ik:
            raw_m, tgt = by_ik[ik]
            src = "LINCS_compoundinfo_InChIKey"
        elif nd in by_name:
            raw_m, tgt = by_name[nd]
            src = "LINCS_compoundinfo_Name"
        cls = group_moa(raw_m, nd)
        raw_moas.append(raw_m)
        moa_classes.append(cls)
        moa_sources.append(src)
        targets.append(tgt)

    eval_df["raw_moa"] = raw_moas
    eval_df["moa_class"] = moa_classes
    eval_df["moa_source"] = moa_sources
    eval_df["moa_target"] = targets
    map_out = OUT_DATA / "blood_only_drug_moa_map.tsv"
    eval_df.to_csv(map_out, sep="\t", index=False)

    # Fisher's exact test across major classes (>= 3 evaluable drugs)
    bo_hit_mask = eval_df["dual_track_tier"].isin([
        "TIER_A_STRICT_DUAL_TRACK_INTERSECTION",
        "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030",
        "TIER_B_BLOOD_ONLY_STABLE_HIT",
    ])
    col_mask = eval_df["dual_track_tier"] == "COLLAPSED_LINEAGE_CONFOUNDED_PANCANCER_HIT"
    n_total = len(eval_df)
    n_bo_hit = int(bo_hit_mask.sum())
    n_col_hit = int(col_mask.sum())

    enr_rows = []
    class_counts = eval_df["moa_class"].value_counts()
    test_classes = [c for c, cnt in class_counts.items() if cnt >= 3 and c != "Other / Unannotated"]
    for cls in test_classes:
        in_cls = eval_df["moa_class"] == cls
        n_cls = int(in_cls.sum())
        a_bo = int((bo_hit_mask & in_cls).sum())
        b_bo = n_bo_hit - a_bo
        c_bo = n_cls - a_bo
        d_bo = (n_total - n_bo_hit) - c_bo
        or_bo, p_bo = fisher_exact([[a_bo, b_bo], [c_bo, d_bo]], alternative="greater")

        a_col = int((col_mask & in_cls).sum())
        b_col = n_col_hit - a_col
        c_col = n_cls - a_col
        d_col = (n_total - n_col_hit) - c_col
        or_col, p_col = fisher_exact([[a_col, b_col], [c_col, d_col]], alternative="greater")

        bo_drugs = "; ".join(eval_df[bo_hit_mask & in_cls]["drug_id"].tolist())
        col_drugs = "; ".join(eval_df[col_mask & in_cls]["drug_id"].tolist())
        enr_rows.append({
            "moa_class": cls,
            "n_evaluable_in_622": n_cls,
            "n_blood_only_stable_hits": a_bo,
            "blood_only_hit_rate": a_bo / n_cls,
            "blood_only_OR": or_bo,
            "blood_only_p": p_bo,
            "n_collapsed_pancancer_hits": a_col,
            "collapsed_rate": a_col / n_cls,
            "collapsed_OR": or_col,
            "collapsed_p": p_col,
            "blood_only_hit_drugs": bo_drugs,
            "collapsed_drugs": col_drugs,
        })

    enr_df = pd.DataFrame(enr_rows)
    enr_df["blood_only_FDR"] = bh_fdr(enr_df["blood_only_p"].tolist())
    enr_df["collapsed_FDR"] = bh_fdr(enr_df["collapsed_p"].tolist())
    enr_df = enr_df.sort_values(["blood_only_p", "n_blood_only_stable_hits"], ascending=[True, False])
    enr_p = OUT_DATA / "blood_only_moa_enrichment.tsv"
    enr_df.to_csv(enr_p, sep="\t", index=False)
    print(f"[1C] Wrote MoA enrichment ({len(enr_df)} classes) -> {enr_p}")
    print(enr_df[enr_df["n_blood_only_stable_hits"] + enr_df["n_collapsed_pancancer_hits"] >= 2][
        ["moa_class", "n_evaluable_in_622", "n_blood_only_stable_hits", "blood_only_p", "blood_only_FDR", "n_collapsed_pancancer_hits", "collapsed_FDR"]
    ].to_string(index=False))


def extract_cohort_predictions() -> None:
    TRACK = ROOT / "phase6_drug_prioritization_v1/continuation_v2/blood_only_track"
    full_df = pd.read_csv(TRACK / "tables/blood_only_full_results_v2.tsv", sep="\t")
    sm = pd.read_csv(ROOT / "phase6_drug_prioritization_v1/inputs/sample_manifest.tsv", sep="\t")
    grp_map = dict(zip(sm["sample_id"], sm["group"]))

    cov_map = {}
    for res_name, cov_p in [
        ("GDSC2", ROOT / "phase6_drug_prioritization_v1/tables/model_full_coverage_GDSC2.tsv"),
        ("CTRP2", ROOT / "phase6_drug_prioritization_v1/continuation_v2/colab_imported_oncopredict/CTRP2_matrix_v1/model_full_coverage_CTRP2_matrix_v1.tsv"),
    ]:
        with cov_p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if str(r.get("cv_eligible", "")).upper() == "TRUE":
                    cov_map[(res_name, r["drug_id"])] = Path(r["drug_directory"].replace("\\", "/")).name

    sel = full_df[full_df["dual_track_tier"].isin([
        "TIER_A_STRICT_DUAL_TRACK_INTERSECTION",
        "TIER_A2_DUAL_TRACK_STABLE_PANCANCER_BLOODOOF_LT030",
        "TIER_B_BLOOD_ONLY_STABLE_HIT",
    ])].copy()

    rows = []
    boot_rows = []
    for _, r in sel.iterrows():
        res_name = r["resource"]
        drug_id = r["drug_id"]
        sub = "GDSC2" if res_name == "GDSC2" else "CTRP2_matrix_v1"
        dd = TRACK / sub / "drugs" / cov_map[(res_name, drug_id)]
        pred_df = pd.read_csv(dd / "case_primary/predictions.tsv", sep="\t")
        for _, pr in pred_df.iterrows():
            sid = pr["sample_id"]
            g = grp_map.get(sid, "Other")
            rows.append({
                "resource": res_name,
                "drug_id": drug_id,
                "dual_track_tier": r["dual_track_tier"],
                "sample_id": sid,
                "cohort_group": "SCH_ETP_01_Case" if g == "case" else ("ETP_ALL" if g == "ETP-ALL" else "Other_T_ALL"),
                "prediction": float(pr["prediction"]),
            })
        st = json.loads((dd / "STABILITY_SUMMARY.json").read_text(encoding="utf-8-sig"))
        ci_v = st.get("training_bootstrap_case_value_interval95", [float("nan"), float("nan")])
        ci_r = st.get("training_bootstrap_case_ETP_rank_interval95", [float("nan"), float("nan")])
        boot_rows.append({
            "resource": res_name,
            "drug_id": drug_id,
            "dual_track_tier": r["dual_track_tier"],
            "bo_CV_spearman": r["bo_CV_spearman"],
            "bo_case_value": r["bo_case_value"],
            "bo_case_rank": r["bo_case_rank"],
            "bo_case_rank_TALL": r["bo_case_rank_TALL"],
            "bo_case_minus_ETP_median": r["bo_case_minus_ETP_median"],
            "boot_case_val_q025": ci_v[0],
            "boot_case_val_q975": ci_v[1],
            "boot_etp_rank_q025": ci_r[0],
            "boot_etp_rank_q975": ci_r[1],
            "bo_ref_stab_frac": r["bo_ref_stab_frac"],
            "bo_boot_stab_frac": r["bo_boot_stab_frac"],
            "bo_batch_qn_dir": r["bo_batch_qn_dir"],
            "bo_excl_NPM1_LAMC3_dir": r["bo_excl_NPM1_LAMC3_dir"],
        })

    pd.DataFrame(rows).to_csv(OUT_DATA / "blood_only_case_vs_cohort_predictions.tsv", sep="\t", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT_DATA / "blood_only_top30_bootstrap_summary.tsv", sep="\t", index=False)
    print(f"[1D] Extracted {len(rows)} sample prediction rows + {len(boot_rows)} bootstrap summaries.")


def main() -> int:
    extract_ddpcr_image()
    compute_hematopoietic_contrast()
    compute_moa_enrichment()
    extract_cohort_predictions()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
