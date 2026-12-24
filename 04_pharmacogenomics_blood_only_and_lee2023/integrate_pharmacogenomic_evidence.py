# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""D605 Plan-A Continuation Evidence Integration & Strict Tiering (v2).

Reads all frozen v1 and continuation_v2 verified outputs read-only; writes strictly
into continuation_v2/delivery/. Never fabricates missing values, never fills NA with
zero, never pools GDSC2 LN_IC50 with CTRP2 AUC, never uses imputed_lc50_data.csv,
and never relaxes pre-registered primary gates.
"""
from __future__ import annotations

import collections
import csv
import datetime
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path

ROOT = Path(r"./workspace\phase6_drug_prioritization_v1")
CONT = ROOT / "continuation_v2"
DELIV = CONT / "delivery"
TABLES = DELIV / "tables"

SOURCES: dict[str, dict] = {}
WARNINGS: list[dict] = []


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record_source(p: Path) -> None:
    sp = str(p)
    if sp not in SOURCES and p.is_file():
        SOURCES[sp] = {
            "path": sp,
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }


def jsread(p: Path) -> dict | None:
    if not p.is_file():
        return None
    try:
        record_source(p)
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        WARNINGS.append({"path": str(p), "read_error": repr(exc)})
        return None


def tabread(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    record_source(p)
    raw = p.read_bytes()
    if p.suffix == ".gz":
        raw = gzip.decompress(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t"))


def num(x) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def istrue(x) -> bool:
    return x is True or str(x).strip().lower() == "true"


def compact(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def atomic_write(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, p)


def save_tsv(p: Path, rows: list[dict], default_fields: list[str] | None = None) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r)) if rows else (default_fields or ["status"])
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write(p, buf.getvalue().encode("utf-8"))


def save_json(p: Path, obj) -> None:
    atomic_write(p, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)

    design = jsread(ROOT / "protocol/integration_design.json")
    protocol = jsread(ROOT / "protocol/frozen_protocol.json")
    contract = jsread(ROOT / "protocol/onco_output_contract.json")
    ct = jsread(ROOT / "inputs/INPUT_CONTRACT.json")
    cfg = jsread(ROOT / "protocol/onco_resources_approved.json")
    identity = jsread(ROOT / "protocol/identity_bridge_INDEPENDENT_ACCEPTANCE.json")
    ia = jsread(ROOT / "protocol/identity_bridge_acceptance.json")
    overlap = jsread(ROOT / "02_oncopredict/CROSSRESOURCE_IDENTITY_OVERLAP.json")
    assert design and protocol and contract and ct and cfg and identity and ia and overlap
    assert identity["all_pass"] and identity["source_acceptance_sha256"] == sha256_file(ROOT / "protocol/identity_bridge_acceptance.json")
    for row in ia["outputs"]:
        assert sha256_file(Path(row["path"])) == row["sha256"]

    # Approved run scripts (GDSC2 official + reviewed CLI exact-ID amendment; CTRP2 matrix_v1 independent acceptance)
    gdsc2_run_sha = sha256_file(ROOT / "scripts/onco_run.R")
    ctrp2_matrix_acc = jsread(CONT / "oncopredict/D602_CTRP2_MATRIX_V1_PILOT_INDEPENDENT_ACCEPTANCE.json")
    ctrp2_run_sha = sha256_file(ROOT / "scripts/onco_run_CTRP_matrix_v1.R")
    assert ctrp2_matrix_acc and ctrp2_matrix_acc.get("allow_formal_run") is True

    common_sha = sha256_file(ROOT / "scripts/onco_common.R")
    proto_sha = sha256_file(ROOT / "protocol/frozen_protocol.json")
    spec_sha = sha256_file(ROOT / "protocol/onco_resources_approved.json")
    target_sha = ct["sha256"]["inputs\\case_reference_log2TPM_unique_symbol.tsv.gz"]
    assert sha256_file(ROOT / "inputs/case_reference_log2TPM_unique_symbol.tsv.gz") == target_sha

    colab_import_dir = CONT / "colab_imported_oncopredict"
    colab_acc_path = CONT / "COLAB_IMPORT_ACCEPTANCE_v2.json"
    colab_acc = jsread(colab_acc_path) if colab_acc_path.is_file() else None
    colab_spec_sha = (
        colab_acc.get("colab_active_spec_sha256")
        if (colab_acc and colab_acc.get("status") == "PASS_COLAB_D602_IMPORT_CRYPTO_AND_EQUIVALENCE_VERIFIED")
        else None
    )
    allowed_spec_shas = {spec_sha} | ({colab_spec_sha} if colab_spec_sha else set())

    registry = tabread(ROOT / "tables/model_drug_registry.tsv")
    imap = {(r["resource"], r["drug_id"]): r for r in tabread(ROOT / "tables/drug_crossmodal_identity_models.tsv")}
    edges = tabread(ROOT / "tables/drug_crossmodal_identity_edges.tsv")
    equiv = collections.defaultdict(list)
    for row in edges:
        if istrue(row["structure_identity_eligible"]):
            equiv[(row["resource"], row["drug_id"])].append(row)

    def fingerprint_ok(z: dict | None, resource: str) -> bool:
        if not z:
            return False
        f = z.get("source_fingerprint", {})
        rr = f.get("resource_hashes", {})
        cc = cfg["resources"][resource]
        expected_run = gdsc2_run_sha if resource == "GDSC2" else ctrp2_run_sha
        ok = (
            f.get("resource") == resource
            and f.get("target_sha256") == target_sha
            and f.get("protocol_sha256") == proto_sha
            and f.get("common_script") == common_sha
            and f.get("run_script") == expected_run
            and rr.get("spec") in allowed_spec_shas
            and rr.get("expression") == cc["expression_sha256"]
            and rr.get("response") == cc["response_sha256"]
        )
        if resource == "CTRP2":
            ok = ok and f.get("implementation") == "private_single_matrix_predictor_v1"
        return ok

    # Load workflows from v1, continuation_v2, AND audited colab_imported_oncopredict (read-only)
    workflows: dict[str, list[tuple[Path, dict]]] = {"GDSC2": [], "CTRP2": []}
    for resource in ["GDSC2", "CTRP2"]:
        v1_dir = ROOT / "02_oncopredict" / resource / "workflow"
        if v1_dir.exists():
            for q in sorted(v1_dir.glob("*/WORKFLOW_STATUS.json")):
                obj = jsread(q)
                if obj:
                    workflows[resource].append((q, obj))
        if resource == "CTRP2":
            v1m_dir = ROOT / "02_oncopredict/CTRP2_matrix_v1/workflow"
            if v1m_dir.exists():
                for q in sorted(v1m_dir.glob("*/WORKFLOW_STATUS.json")):
                    obj = jsread(q)
                    if obj:
                        workflows[resource].append((q, obj))
        v2_dir = CONT / "oncopredict" / f"{resource}_workflow"
        if v2_dir.exists():
            for q in sorted(v2_dir.glob("*/WORKFLOW_STATUS.json")):
                obj = jsread(q)
                if obj:
                    workflows[resource].append((q, obj))
        c_sub = "GDSC2" if resource == "GDSC2" else "CTRP2_matrix_v1"
        cw_p = colab_import_dir / c_sub / "WORKFLOW_STATUS_COLAB_IMPORT.json"
        if colab_spec_sha and cw_p.is_file():
            obj = jsread(cw_p)
            if obj:
                workflows[resource].append((cw_p, obj))

    # Coverage & domain
    coverage: dict[str, dict[str, dict]] = {"GDSC2": {}, "CTRP2": {}}
    domains: dict[str, dict | None] = {"GDSC2": None, "CTRP2": None}
    ctrp_dom_local = ROOT / "02_oncopredict/CTRP2_matrix_v1/domain/DOMAIN_STATUS.json"
    ctrp_dom_colab = colab_import_dir / "CTRP2_matrix_v1/domain/DOMAIN_STATUS.json"
    domain_paths: dict[str, Path] = {
        "GDSC2": ROOT / "02_oncopredict/GDSC2/domain/DOMAIN_STATUS.json",
        "CTRP2": ctrp_dom_local if ctrp_dom_local.exists() else ctrp_dom_colab,
    }
    domain_rows: dict[str, list[dict]] = {"GDSC2": [], "CTRP2": []}

    ctrp_cov_local = ROOT / "tables/model_full_coverage_CTRP2_matrix_v1.tsv"
    ctrp_cov_colab = colab_import_dir / "CTRP2_matrix_v1/model_full_coverage_CTRP2_matrix_v1.tsv"
    cov_paths = {
        "GDSC2": ROOT / "tables/model_full_coverage_GDSC2.tsv",
        "CTRP2": (
            ctrp_cov_local if ctrp_cov_local.exists()
            else (ctrp_cov_colab if ctrp_cov_colab.exists() else ROOT / "tables/model_full_coverage_CTRP2.tsv")
        ),
    }
    for resource in ["GDSC2", "CTRP2"]:
        if cov_paths[resource].exists():
            coverage[resource] = {r["drug_id"]: r for r in tabread(cov_paths[resource])}
        domains[resource] = jsread(domain_paths[resource])
        dom_dir = domain_paths[resource].parent
        if dom_dir.exists():
            for stage in ["before_correction", "after_correction"]:
                for r in tabread(dom_dir / f"{stage}_target_neighbours.tsv"):
                    if r.get("sample_id") == ct["case_sample_id"]:
                        domain_rows[resource].append(r)

    def gate(resource: str, key: str, path: Path, obj: dict | None, require_fp: bool = True) -> tuple[str, dict | None]:
        records = []
        for wp, w in workflows[resource]:
            if w and key in w.get("actions", {}):
                records.append((wp, w["actions"][key]))
        if obj is None:
            if records:
                return str(records[-1][1].get("state", "PENDING_NOT_COMPUTED")), None
            return "PENDING_NOT_COMPUTED", None
        if require_fp and not fingerprint_ok(obj, resource):
            return "COMPUTED_SOURCE_FINGERPRINT_REJECTED", None

        path_sha = sha256_file(path)
        good_receipts = []
        reused_proofs = []
        for wp, a in records:
            st = a.get("state")
            pp = {str(Path(k)): v for k, v in (a.get("outputs") or {}).items()}
            if st == "SUCCEEDED":
                rp_str = a.get("resource_receipt")
                if not rp_str:
                    continue
                rp = Path(rp_str)
                r = jsread(rp)
                if not r:
                    continue
                if sha256_file(rp) != a.get("resource_receipt_sha256"):
                    continue
                if r.get("exit_code") != 0 or r.get("memory_target_met") is not True:
                    continue
                if pp.get(str(path)) != path_sha:
                    continue
                good_receipts.append({
                    "workflow": str(wp),
                    "key": key,
                    "resource_receipt": str(rp),
                    "peak_RSS_GiB": r.get("peak_process_tree_RSS_GiB"),
                    "elapsed_seconds": r.get("elapsed_seconds"),
                    "source_sha256": path_sha,
                })
            elif st in ("REUSED_VERIFIED_CHECKPOINT", "COLAB_IMPORTED_ACCEPTED") and pp.get(str(path)) == path_sha:
                reused_proofs.append({"workflow": str(wp), "key": key, "source_sha256": path_sha})

        # Deduplicate identical source_sha256 receipts from original run + reused checkpoint
        unique_receipts = {}
        for g in good_receipts:
            unique_receipts[(g["resource_receipt"], g["source_sha256"])] = g
        if len(unique_receipts) == 1:
            return "COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", next(iter(unique_receipts.values()))
        if len(unique_receipts) > 1:
            # Same exact artifact verified across workflows -> take earliest audited receipt
            chosen = sorted(unique_receipts.values(), key=lambda x: x["workflow"])[0]
            return "COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", chosen
        if reused_proofs:
            return "COMPUTED_REUSED_CHECKPOINT_ACCEPTED", reused_proofs[0]
        return (f"COMPUTED_{records[-1][1].get('state')}_NOT_ACCEPTED" if records else "COMPUTED_NO_COMPLETION_PROOF"), None

    # ---- D603 LINCS Primary (EH7297) & EH3226 Sensitivity ----
    lp = ROOT / "03_lincs/integration"
    lstatus = jsread(lp / "INTEGRATION_STATUS.json")
    lschema = jsread(lp / "SCHEMA.json")
    lsumm: list[dict] = []
    lready = False
    lincs_acc = None
    if lstatus and lstatus.get("complete") is True:
        la = jsread(lp / "ACCEPTANCE.json")
        if la and la.get("status") == "PASS_ALL_FROZEN_QUERIES_INTEGRATED_CALIBRATION_LIMITED" and sha256_file(lp / "ACCEPTANCE.json") == lstatus.get("acceptance_sha256"):
            lincs_acc = la
            declared = lstatus.get("produced_files") or lstatus.get("outputs") or {}
            if isinstance(declared, dict):
                declared = [{"path": k, "sha256": v} for k, v in declared.items()]
            matched = []
            for d in declared:
                pp = Path(d.get("path", ""))
                pp = pp if pp.is_absolute() else ROOT / pp
                if pp.name == "drug_summary.tsv" and pp.is_file() and sha256_file(pp) == d.get("sha256"):
                    matched.append(pp)
            if len(matched) == 1:
                lsumm = tabread(matched[0])
                assert all(not istrue(r.get("high_priority_eligible")) for r in lsumm)
                lready = True
        else:
            WARNINGS.append({"path": str(lp), "read_error": "LINCS integration acceptance/hash gate not satisfied"})

    ld = collections.defaultdict(list)
    for r in lsumm:
        ld[r.get("pert_id", "")].append(r)

    # Load B1 / B2 screened cross-context tables when LINCS primary integration is ready
    b1_screen_map: dict[str, dict] = {}
    b2_screen_map: dict[str, dict] = {}
    if lready:
        for qid, mp in [
            ("B1_MLF1_N150__BING", b1_screen_map),
            ("B2_CCDC28A_N150__BING", b2_screen_map),
        ]:
            rp = ROOT / "03_lincs/results" / qid / "drug_context_robustness.tsv"
            if rp.is_file():
                for r in tabread(rp):
                    mp[r["pert_id"]] = r

    eh3226_acc = jsread(ROOT / "03_lincs/EH3226_sensitivity/comparison/ACCEPTANCE.json")
    eh3226_summary = tabread(ROOT / "03_lincs/EH3226_sensitivity/comparison/per_query_sensitivity_summary.tsv") if eh3226_acc else []

    # ---- D604 Lee 2023 Real Measured LC50 External Validation ----
    lee_audit = jsread(CONT / "d604_lee_audit/LEE_AUDIT_SUMMARY.json")
    lee_gdsc_acc = jsread(CONT / "d604_lee_validation/GDSC2/D604_LEE_VALIDATION_ACCEPTANCE_GDSC2.json")
    lee_ctrp_acc = jsread(CONT / "d604_lee_validation/CTRP2/D604_LEE_VALIDATION_ACCEPTANCE_CTRP2.json")
    lee_gdsc_rows = tabread(CONT / "d604_lee_validation/GDSC2/lee_external_validation_GDSC2.tsv")
    lee_ctrp_rows = tabread(CONT / "d604_lee_validation/CTRP2/lee_external_validation_CTRP2.tsv")
    lee_all_rows = lee_gdsc_rows + lee_ctrp_rows
    lee_verified = bool(
        lee_audit
        and lee_gdsc_acc and lee_gdsc_acc.get("status") == "PASS_LEE_EXTERNAL_MEASURED_VALIDATION_NO_TUNING"
        and lee_ctrp_acc and lee_ctrp_acc.get("status") == "PASS_LEE_EXTERNAL_MEASURED_VALIDATION_NO_TUNING"
        and all(not istrue(r.get("imputed_labels_used")) and not istrue(r.get("model_tuned_to_external")) for r in lee_all_rows)
    )

    # Index Lee results by (resource, model_drug_id, expression_scale, subgroup)
    lee_idx: dict[tuple[str, str, str, str], dict] = {}
    for r in lee_all_rows:
        lee_idx[(r["resource"], r["model_drug_id"], r["expression_scale"], r["subgroup"])] = r

    # Save combined Lee external validation table
    if lee_all_rows:
        save_tsv(TABLES / "lee_external_validation_combined_v2.tsv", lee_all_rows)

    # ---- Build 743-row unified candidate_evidence_v2.tsv ----
    rows: list[dict] = []
    exclusions: list[dict] = []
    lincs_links: list[dict] = []
    ciorder = contract["CV_JSON_array_layout"]["metric_ci95_rows"]
    pointorder = contract["CV_JSON_array_layout"]["hematologic_metrics_point_order"]

    def add_excl(resource: str, drug: str, cat: str, reason: str, bio_neg: bool = False) -> None:
        exclusions.append({
            "resource": resource,
            "drug_id": drug,
            "category": cat,
            "reason": reason,
            "biological_negative": bio_neg,
        })

    # Fixed protocol exclusions outside the 743 model rows
    add_excl("GDSC2_AND_CTRP2", "Selinexor / KPT-330", "NOT_IN_FROZEN_RESPONSE_MATRIX",
             "Absent from both frozen GDSC2 and CTRP2 response matrices; no same-target substitution permitted; evaluated only if present in LINCS or external literature separately.")
    add_excl("LINCS_EH7297", "A_TPM_case_vs_ETP6_N150__BING", "PRIMARY_QUERY_COVERAGE_FAILED",
             "Prespecified primary case query mapped 42 up / 5 down (<20 per direction); permanently NOT_EVALUABLE; A2 secondary queries cannot restore primary gate.")
    add_excl("LINCS_EH7297", "B3_NPM1c_depletion_small_signatures", "SMALL_SIGNATURE_COVERAGE_INSUFFICIENT",
             "External NPM1c depletion bidirectional coverage <20/dir; retained as annotation only, never expanded to meet threshold.")
    add_excl("ONCOPREDICT_SENSITIVITY", "specimen_PB_restricted", "NOT_EVALUABLE_MIN_NUM_SAMPLES_10",
             "Peripheral blood target subset has n=7 (< minNumSamples=10); not evaluable without duplicating case or lowering minNumSamples.")
    add_excl("LEE_2023_EXTERNAL", "AALL1367", "UNMATCHED_PATIENT_ID",
             "Present in public 712-column FPKM file but absent from measured LC50 Supp Tables 1/2 (which contain ALL1367); preserved unrenamed and excluded.")

    for reg in registry:
        resource = reg["resource"]
        drug = reg["drug_id"]
        key = (resource, drug)
        cov = coverage[resource].get(drug, {})
        im = imap[key]

        row: dict = {
            "resource": resource,
            "drug_id": drug,
            "endpoint": reg["source_endpoint"],
            "source_finite_response_n": reg["n_finite_response"],
            "formal_single_agent_scope": istrue(reg["formal_included"]),
            "crossresource_shared_cell_groups_note": f"{overlap['shared_groups']}_shared_groups_robustness_not_independent",
            "included_independent_groups": cov.get("included_independent_groups", ""),
            "coverage_status": "COVERAGE_COMPUTED" if cov else "PENDING_FULL_IDENTITY_FILTERED_COVERAGE",
            "cv_eligible": cov.get("cv_eligible", ""),
            "source_type_CV": "[deidentified_zh_text]：[deidentified_zh_text]5×3[deidentified_zh_text]",
            "source_type_case": "[deidentified_zh_text]：[deidentified_zh_text]6[deidentified_zh_text]ETP[deidentified_zh_text]18[deidentified_zh_text]T-ALL[deidentified_zh_text]",
            "identity_status": im["mapping_cardinality"],
            "assigned_PubChem_CID": im.get("assigned_CID", ""),
            "PubChem_InChIKey": im.get("PubChem_InChIKey", ""),
            "exact_structure_pert_ids": ";".join(e["LINCS_pert_id"] for e in equiv[key]),
            "n_exact_structure_pert_ids": len(equiv[key]),
            "source_form_conflict": im.get("source_form_conflict", ""),
            "LINCS_primary_A_status": "NOT_EVALUABLE_LT20_EACH_DIRECTION_42_UP_5_DOWN",
            "LINCS_A2_scope": "SECONDARY_EXPLORATORY_DOES_NOT_RESTORE_PRIMARY_GATE",
            "prior_NPM1_case_signature_counterevidence": "GSE243914_case_did_not_exceed_ETP6_max_for_NPM1_MLF1_rank3of7_or_NPM1_CCDC28A_rank5of7",
            "fusion_specific_dependency": "NOT_IDENTIFIABLE_FROM_CURRENT_COMPUTATION",
            "high_priority_eligible": False,
        }

        if not row["formal_single_agent_scope"]:
            add_excl(resource, drug, "EXCLUDED_COMBINATION_SCOPE", "Explicit combination drug excluded from first-round single-agent scope.")
        if cov and not istrue(cov.get("cv_eligible")):
            add_excl(resource, drug, "NOT_EVALUABLE_COVERAGE", cov.get("exclusion_reason", "UNKNOWN_COVERAGE_REASON"))
        if not equiv[key]:
            add_excl(resource, drug, "NO_QUALIFIED_CROSSMODAL_IDENTITY", "No exact full-InChIKey LINCS pert_id; no name-only or target substitution.")

        # Locate drug directory: prefer local v1 if CV_ACCEPTANCE exists, else check audited colab_imported_oncopredict
        res_sub = "CTRP2_matrix_v1" if resource == "CTRP2" else "GDSC2"
        if cov.get("drug_directory"):
            local_dd = Path(cov["drug_directory"])
            slug_name = Path(str(cov["drug_directory"]).replace("\\", "/")).name
        else:
            local_dd = ROOT / "02_oncopredict" / res_sub / "UNCOMPUTED_NO_DIR"
            slug_name = ""
        colab_dd = (colab_import_dir / res_sub / "drugs" / slug_name) if (colab_spec_sha and slug_name) else None
        if colab_dd and colab_dd.is_dir() and ((colab_dd / "STABILITY_SUMMARY.json").is_file() or (colab_dd / "CV_ACCEPTANCE.json").is_file()) and not (local_dd / "STABILITY_SUMMARY.json").is_file():
            dd = colab_dd
        else:
            dd = local_dd

        cvp = dd / "CV_ACCEPTANCE.json"
        bsp = dd / "BLOOD_STRESS.json"
        csp = dd / "case_primary/CASE_SUMMARY.json"
        stp = dd / "STABILITY_SUMMARY.json"

        cv = jsread(cvp)
        bs = jsread(bsp)
        cs = jsread(csp)
        st = jsread(stp)

        cg, cproof = gate(resource, "cv|" + drug, cvp, cv)
        bg, bproof = gate(resource, "bloodstress|" + drug, bsp, bs)
        pg, pproof = gate(resource, "predict|" + drug, csp, cs)
        sg, sproof = gate(resource, "stability|" + drug, stp, st)

        row.update(
            CV_status=cg,
            bloodstress_status_gate=bg,
            case_status=pg,
            stability_status=sg,
            CV_pan_cancer_gate="PENDING",
            blood_status="PENDING",
            case_rank_gate="PENDING",
            reference_stability_gate="PENDING",
            bootstrap_stability_gate="PENDING",
        )

        # Initialize numeric columns as blank ("") — NEVER zero
        for col in [
            "CV_n", "CV_spearman", "CV_spearman_CI_low", "CV_spearman_CI_high",
            "CV_RMSE", "CV_MAE", "CV_R2", "CV_baseline_RMSE",
            "CV_calibration_intercept", "CV_calibration_slope",
            "blood_independent_groups", "blood_spearman", "blood_spearman_CI_low", "blood_spearman_CI_high",
            "blood_RMSE", "bloodstress_spearman", "bloodstress_RMSE",
            "case_case_value", "case_case_rank", "case_rank_denominator",
            "case_case_rank_among_TALL", "case_TALL_rank_denominator",
            "case_case_minus_ETP_median", "case_case_minus_TALL_median",
            "reference_composition_evaluable_n", "reference_composition_direction_fraction",
            "training_bootstrap_direction_fraction", "bootstrap_n",
            "batch_qn_direction", "feature_dependency_exclude_NPM1_LAMC3_direction",
        ]:
            row[col] = ""

        if cg in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED") and cv:
            met = cv["metric"]
            ci = cv["metric_ci95"]
            assert len(ci) == len(ciorder)
            for k_m, v_m in met.items():
                row["CV_" + k_m] = num(v_m) if num(v_m) is not None else ""
            sp_i = ciorder.index("spearman")
            row["CV_spearman_CI_low"] = num(ci[sp_i][0])
            row["CV_spearman_CI_high"] = num(ci[sp_i][1])
            passed = (
                num(met.get("spearman")) is not None
                and float(met["spearman"]) >= 0.30
                and num(ci[sp_i][0]) is not None
                and float(ci[sp_i][0]) > 0.0
                and float(met["RMSE"]) < float(met["baseline_RMSE"])
            )
            assert passed == bool(cv["pan_cancer_pass"])
            row["CV_pan_cancer_gate"] = "PASS" if passed else "FAIL_ACTUAL_PERFORMANCE"
            row["blood_independent_groups"] = cv["hematologic_n_independent_groups"]
            row["blood_status"] = cv["blood_domain_status"]
            hm = cv.get("hematologic_metrics")
            if hm:
                pt = hm["point"]
                hci = hm["ci"]
                sp_idx = pointorder.index("spearman")
                rmse_idx = pointorder.index("RMSE")
                row["blood_spearman"] = num(pt[sp_idx]) if isinstance(pt, list) else num(pt.get("spearman"))
                row["blood_spearman_CI_low"] = num(hci[sp_idx][0])
                row["blood_spearman_CI_high"] = num(hci[sp_idx][1])
                row["blood_RMSE"] = num(pt[rmse_idx]) if isinstance(pt, list) else num(pt.get("RMSE"))
            if not passed:
                add_excl(resource, drug, "MODEL_CV_NOT_PASSED", "Did not meet frozen pan-cancer CV threshold (rho>=0.30, CI_low>0, RMSE<mean baseline); not patient resistance.")

        if bg in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED") and bs:
            bm = (bs.get("metrics") or {}).get("point")
            if bm is not None:
                sp_idx = pointorder.index("spearman")
                rmse_idx = pointorder.index("RMSE")
                row["bloodstress_spearman"] = num(bm[sp_idx]) if isinstance(bm, list) else num(bm.get("spearman"))
                row["bloodstress_RMSE"] = num(bm[rmse_idx]) if isinstance(bm, list) else num(bm.get("RMSE"))

        if pg in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED") and cs:
            c = cs["case"]
            for k_c, v_c in c.items():
                if ("case_" + k_c) in row:
                    row["case_" + k_c] = v_c
            cpass = c.get("rank_denominator") == 7 and num(c.get("case_rank")) is not None and float(c["case_rank"]) <= 2 and num(c.get("case_minus_ETP_median")) is not None and float(c["case_minus_ETP_median"]) < 0
            row["case_rank_gate"] = "PASS_SENSITIVE_TOP2_OF_7" if cpass else "NOT_IN_TOP2_SENSITIVE_END"

        if sg in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED") and st:
            for k_s in [
                "reference_composition_evaluable_n",
                "reference_composition_direction_fraction",
                "training_bootstrap_direction_fraction",
                "bootstrap_n",
                "batch_qn_direction",
                "feature_dependency_exclude_NPM1_LAMC3_direction",
            ]:
                if k_s in st and st[k_s] is not None:
                    row[k_s] = st[k_s]
            for f_s, g_s in [
                ("reference_composition_direction_fraction", "reference_stability_gate"),
                ("training_bootstrap_direction_fraction", "bootstrap_stability_gate"),
            ]:
                v = num(st.get(f_s))
                row[g_s] = "NOT_EVALUABLE_NONFINITE" if v is None else ("PASS" if v >= 0.8 else "FAIL_ACTUAL_STABILITY")

        # Applicability domain
        dom = domains[resource]
        dg, _ = gate(resource, "domain", domain_paths[resource], dom, False)
        row["domain_status"] = dg
        if dom and dg in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED"):
            row["domain_shift_flag"] = any(istrue(d.get("outside_training_leave_group_out_95")) for d in domain_rows[resource])
            after = [d for d in domain_rows[resource] if d.get("stage") == "after_correction"]
            before = [d for d in domain_rows[resource] if d.get("stage") == "before_correction"]
            row["domain_case_nn_pct_before_eb"] = before[0]["training_leave_group_out_distance_percentile"] if before else ""
            row["domain_case_nn_pct_after_eb"] = after[0]["training_leave_group_out_distance_percentile"] if after else ""
        else:
            row["domain_shift_flag"] = ""
            row["domain_case_nn_pct_before_eb"] = ""
            row["domain_case_nn_pct_after_eb"] = ""

        # LINCS exact-InChIKey link (all equivalent pert_ids retained, never best-picked)
        linked = []
        a2_max_screen_cells = None
        a2_max_screen_blood = None
        a2_any_stable_blood = False
        b1_any_desired = False
        b2_any_desired = False
        b1_any_screened = False
        b2_any_screened = False
        b1_max_screen_cells = None
        b2_max_screen_cells = None
        for e in equiv[key]:
            pert = e["LINCS_pert_id"]
            actual = ld.get(pert, [])
            assert len(actual) <= 1
            rec = {
                "resource": resource,
                "drug_id": drug,
                "pert_id": pert,
                "identity": "FULL_INCHIKEY_EXACT",
                "LINCS_state": "ACTUAL_PUBLISHED_SUMMARY_PRESERVED_EXPLORATORY" if actual else ("ABSENT_FROM_QC_ELIGIBLE_LINCS2020" if lready else "PENDING_LINCS_COMPUTATION"),
                "source_summary_json": compact(actual[0]) if actual else "",
            }
            lincs_links.append(rec)
            linked.append(rec)
            if actual:
                s0 = actual[0]
                sc = num(s0.get("A2_main_exploratory_screen_cells"))
                sb = num(s0.get("A2_main_exploratory_screen_blood_cells"))
                stb = num(s0.get("strict_descriptive_direction_stable_blood_cells"))
                if sc is not None:
                    a2_max_screen_cells = max(a2_max_screen_cells or 0, int(sc))
                if sb is not None:
                    a2_max_screen_blood = max(a2_max_screen_blood or 0, int(sb))
                if stb is not None and stb >= 1:
                    a2_any_stable_blood = True
                if (num(s0.get("B1_desired_direction_cells")) or 0) >= 1:
                    b1_any_desired = True
                if (num(s0.get("B2_desired_direction_cells")) or 0) >= 1:
                    b2_any_desired = True
                b1r = b1_screen_map.get(pert)
                if b1r:
                    b1c = int(num(b1r.get("exploratory_screen_cells")) or 0)
                    b1_max_screen_cells = max(b1_max_screen_cells or 0, b1c)
                    if b1c >= 1:
                        b1_any_screened = True
                b2r = b2_screen_map.get(pert)
                if b2r:
                    b2c = int(num(b2r.get("exploratory_screen_cells")) or 0)
                    b2_max_screen_cells = max(b2_max_screen_cells or 0, b2c)
                    if b2c >= 1:
                        b2_any_screened = True

        row["LINCS_result_status"] = (
            "NO_QUALIFIED_CHEMICAL_BRIDGE" if not equiv[key]
            else ("ACTUAL_SUMMARIES_PRESERVED_EXPLORATORY" if any(x["source_summary_json"] for x in linked)
                  else ("NO_QC_PASS_LINCS2020_SIGNATURE" if lready else "PENDING_LINCS_COMPUTATION"))
        )
        row["LINCS_A2_screen_cells_any_pert"] = a2_max_screen_cells if a2_max_screen_cells is not None else ""
        row["LINCS_A2_screen_blood_cells_any_pert"] = a2_max_screen_blood if a2_max_screen_blood is not None else ""
        row["LINCS_A2_strict_stable_blood_any_pert"] = a2_any_stable_blood if any(x["source_summary_json"] for x in linked) else ""
        row["LINCS_B1_MLF1_any_desired_cell"] = b1_any_desired if any(x["source_summary_json"] for x in linked) else ""
        row["LINCS_B2_CCDC28A_any_desired_cell"] = b2_any_desired if any(x["source_summary_json"] for x in linked) else ""
        row["LINCS_B1_MLF1_screen_cells_any_pert"] = b1_max_screen_cells if b1_max_screen_cells is not None else ""
        row["LINCS_B2_CCDC28A_screen_cells_any_pert"] = b2_max_screen_cells if b2_max_screen_cells is not None else ""
        row["LINCS_B1_or_B2_screened_hit"] = (b1_any_screened or b2_any_screened) if any(x["source_summary_json"] for x in linked) else ""

        # D604 Lee 2023 Real Measured LC50 External Validation
        l_all_p = lee_idx.get((resource, drug, "log2_FPKM_plus1_primary", "ALL"))
        l_tall_p = lee_idx.get((resource, drug, "log2_FPKM_plus1_primary", "T_ALL"))
        l_tall_s = lee_idx.get((resource, drug, "log2_panel_rescaled_sensitivity", "T_ALL"))
        l_etp_p = lee_idx.get((resource, drug, "log2_FPKM_plus1_primary", "ETP"))

        if l_all_p and l_tall_p:
            row["lee_external_status"] = l_tall_p["evaluation_scope"]
            row["lee_ALL_n"] = l_all_p["n_paired_measured"]
            row["lee_ALL_spearman_primary"] = l_all_p["spearman_all_measured"]
            row["lee_ALL_CI95_low_primary"] = l_all_p["spearman_CI95_low"]
            row["lee_ALL_CI95_high_primary"] = l_all_p["spearman_CI95_high"]
            row["lee_TALL_n"] = l_tall_p["n_paired_measured"]
            row["lee_TALL_censored_n"] = int(l_tall_p["n_boundary_min_cluster"]) + int(l_tall_p["n_boundary_max_cluster"])
            row["lee_TALL_spearman_primary"] = l_tall_p["spearman_all_measured"]
            row["lee_TALL_CI95_low_primary"] = l_tall_p["spearman_CI95_low"]
            row["lee_TALL_CI95_high_primary"] = l_tall_p["spearman_CI95_high"]
            row["lee_TALL_interior_spearman_primary"] = l_tall_p["spearman_interior_uncensored"]
            row["lee_TALL_spearman_panel_sensitivity"] = l_tall_s["spearman_all_measured"] if l_tall_s else ""
            row["lee_TALL_CI95_low_panel_sensitivity"] = l_tall_s["spearman_CI95_low"] if l_tall_s else ""
            row["lee_ETP_n_descriptive"] = l_etp_p["n_paired_measured"] if l_etp_p else ""
            row["lee_ETP_spearman_descriptive"] = l_etp_p["spearman_all_measured"] if l_etp_p else ""
            # Formal T-ALL positive concordance requires n>=20 and CI_low > 0 on primary scale
            tall_formal_pos = (
                l_tall_p["evaluation_scope"] == "FORMAL_TALL_SUBGROUP_GE20"
                and istrue(l_tall_p["positive_concordance_CI_gt_0"])
            )
            tall_sens_pos = bool(l_tall_s and istrue(l_tall_s["positive_concordance_CI_gt_0"]))
            row["lee_formal_TALL_support"] = (
                "FORMAL_TALL_POSITIVE_PRIMARY_AND_SENSITIVITY" if (tall_formal_pos and tall_sens_pos)
                else ("FORMAL_TALL_POSITIVE_PRIMARY_ONLY_SCALE_SENSITIVE" if tall_formal_pos
                      else ("FORMAL_TALL_NOT_SUPPORTED" if l_tall_p["evaluation_scope"] == "FORMAL_TALL_SUBGROUP_GE20"
                            else "DESCRIPTIVE_ONLY_TALL_LT20"))
            )
        else:
            row["lee_external_status"] = "NOT_IN_LEE_18_DRUG_PANEL" if lee_verified else "PENDING_EXTERNAL_VALIDATION"
            for col in [
                "lee_ALL_n", "lee_ALL_spearman_primary", "lee_ALL_CI95_low_primary", "lee_ALL_CI95_high_primary",
                "lee_TALL_n", "lee_TALL_censored_n", "lee_TALL_spearman_primary", "lee_TALL_CI95_low_primary",
                "lee_TALL_CI95_high_primary", "lee_TALL_interior_spearman_primary",
                "lee_TALL_spearman_panel_sensitivity", "lee_TALL_CI95_low_panel_sensitivity",
                "lee_ETP_n_descriptive", "lee_ETP_spearman_descriptive",
            ]:
                row[col] = ""
            row["lee_formal_TALL_support"] = "NOT_EVALUABLE_ABSENT_FROM_LEE" if lee_verified else "PENDING"

        # ---- Strict Evidence Grading (NEVER auto-assign high_priority when original primary A failed) ----
        if not row["formal_single_agent_scope"]:
            tier = "EXCLUDED_COMBINATION"
        elif cov and not istrue(cov.get("cv_eligible")):
            tier = "NOT_EVALUABLE_COVERAGE_LT100"
        elif row["CV_pan_cancer_gate"] == "PENDING":
            tier = "PENDING_ONCOPREDICT_COMPUTATION"
        elif row["CV_pan_cancer_gate"] == "FAIL_ACTUAL_PERFORMANCE":
            tier = "EXCLUDED_CV_BELOW_THRESHOLD"
        elif row["case_rank_gate"] == "PENDING" or row["reference_stability_gate"] == "PENDING" or row["bootstrap_stability_gate"] == "PENDING":
            tier = "CV_PASSED_PENDING_CASE_OR_STABILITY"
        elif (
            row["case_rank_gate"] == "PASS_SENSITIVE_TOP2_OF_7"
            and row["reference_stability_gate"] == "PASS"
            and row["bootstrap_stability_gate"] == "PASS"
        ):
            # Qualified response model + stable sensitive case position; check LINCS A2 & Lee measured support
            has_lincs_a2 = (a2_max_screen_cells or 0) >= 2 and (a2_max_screen_blood or 0) >= 1
            has_lee_formal = row["lee_formal_TALL_support"].startswith("FORMAL_TALL_POSITIVE")
            if has_lincs_a2 and has_lee_formal:
                tier = "TIER2_EXPLORATORY_MULTIMODAL_CAPPED_BY_PRIMARY_A_AND_DOMAIN"
            elif has_lincs_a2:
                tier = "TIER2_EXPLORATORY_RESPONSE_AND_LINCS_A2"
            elif has_lee_formal:
                tier = "TIER2_EXPLORATORY_RESPONSE_AND_LEE_TALL"
            else:
                tier = "TIER3_EXPLORATORY_RESPONSE_ONLY"
        else:
            tier = "CV_PASSED_NOT_IN_CASE_SENSITIVE_CANDIDATE_GATE"

        row["candidate_tier"] = tier
        # High priority requires primary A reversal (failed 42/5) + qualified model + domain/external support -> NEVER True here
        row["high_priority_eligible"] = False
        rows.append(row)

    assert len(rows) == 743 and len({(r["resource"], r["drug_id"]) for r in rows}) == 743
    assert not any(r["high_priority_eligible"] for r in rows)

    save_tsv(TABLES / "candidate_evidence_v2.tsv", rows)
    save_tsv(TABLES / "candidate_exclusions_v2.tsv", exclusions)
    save_tsv(TABLES / "candidate_lincs_bridge_v2.tsv", lincs_links)

    # Standalone LINCS summary (all QC drugs ranked by exploratory blood/context robustness, NOT clinical efficacy)
    lincs_standalone_path = TABLES / "lincs_standalone_summary_v2.tsv"
    if lready and lsumm:
        # Join cmap_name from eligible signatures
        elig_sig = tabread(ROOT / "03_lincs/lincs2020_eligible_signatures.tsv")
        pert_names = collections.defaultdict(set)
        for s in elig_sig:
            if s.get("pert_id") and s.get("cmap_name"):
                pert_names[s["pert_id"]].add(s["cmap_name"])
        out_l = []
        for r in lsumm:
            rr = dict(r)
            rr["cmap_names"] = ";".join(sorted(pert_names.get(r["pert_id"], set())))
            out_l.append(rr)
        out_l.sort(
            key=lambda x: (
                -(num(x.get("A2_main_exploratory_screen_blood_cells")) or -1),
                -(num(x.get("A2_main_exploratory_screen_cells")) or -1),
                x.get("pert_id", ""),
            )
        )
        save_tsv(lincs_standalone_path, out_l)

    # Aggregate completion statistics
    def count_res(res: str) -> dict:
        sub = [r for r in rows if r["resource"] == res]
        elig = [r for r in sub if istrue(r["cv_eligible"])]
        cv_ok = [r for r in sub if r["CV_status"] in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED")]
        cv_pass = [r for r in sub if r["CV_pan_cancer_gate"] == "PASS"]
        case_ok = [r for r in sub if r["case_status"] in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED")]
        stab_ok = [r for r in sub if r["stability_status"] in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED")]
        cand_resp = [
            r for r in sub
            if r["CV_pan_cancer_gate"] == "PASS"
            and r["case_rank_gate"] == "PASS_SENSITIVE_TOP2_OF_7"
            and r["reference_stability_gate"] == "PASS"
            and r["bootstrap_stability_gate"] == "PASS"
        ]
        return {
            "total_registry": len(sub),
            "formal_single_agent": sum(1 for r in sub if r["formal_single_agent_scope"]),
            "cv_eligible": len(elig),
            "cv_accepted": len(cv_ok),
            "cv_passed": len(cv_pass),
            "case_accepted": len(case_ok),
            "stability_accepted": len(stab_ok),
            "response_candidate_gate_passed": len(cand_resp),
            "domain_accepted": any(r["domain_status"] in ("COMPUTED_SOURCE_AND_BUDGET_ACCEPTED", "COMPUTED_REUSED_CHECKPOINT_ACCEPTED") for r in sub),
            "stage_complete": len(elig) > 0 and len(cv_ok) == len(elig) and len(case_ok) == len(cv_pass) and len(stab_ok) == len(cv_pass),
        }

    gdsc2_stat = count_res("GDSC2")
    ctrp2_stat = count_res("CTRP2")
    all_complete = gdsc2_stat["stage_complete"] and ctrp2_stat["stage_complete"] and lready and bool(eh3226_acc) and lee_verified

    outputs = [
        TABLES / "candidate_evidence_v2.tsv",
        TABLES / "candidate_exclusions_v2.tsv",
        TABLES / "candidate_lincs_bridge_v2.tsv",
    ]
    if (TABLES / "lee_external_validation_combined_v2.tsv").exists():
        outputs.append(TABLES / "lee_external_validation_combined_v2.tsv")
    if lincs_standalone_path.exists():
        outputs.append(lincs_standalone_path)

    status_obj = {
        "utc": utc(),
        "status": "COMPLETE_ALL_D601_D604_INTEGRATED" if all_complete else "INTERIM_VERIFIED_EVIDENCE_INTEGRATED",
        "scientific_task_complete": all_complete,
        "GDSC2": gdsc2_stat,
        "CTRP2": ctrp2_stat,
        "D603_LINCS_EH7297_complete": lready,
        "D603_LINCS_EH3226_comparison_complete": bool(eh3226_acc),
        "D603_LINCS_n_drugs_summarized": len(lsumm),
        "D604_Lee_2023_measured_LC50_complete": lee_verified,
        "D604_Lee_matched_patients": lee_audit["match_st1_patient_id"] if lee_audit else None,
        "D604_Lee_GDSC2_drugs": len(lee_gdsc_rows) // 8 if lee_gdsc_rows else 0,
        "D604_Lee_CTRP2_drugs": len(lee_ctrp_rows) // 8 if lee_ctrp_rows else 0,
        "high_priority_eligible_count": 0,
        "high_priority_assessment": "ZERO_HIGH_PRIORITY_ELIGIBLE_ORIGINAL_PRIMARY_A_42_UP_5_DOWN_FAILED_AND_APPLICABILITY_DOMAIN_SHIFT",
        "n_model_entries": len(rows),
        "n_exclusion_entries": len(exclusions),
        "all_missing_numeric_blank_not_zero": True,
        "imputed_lee_labels_used": False,
        "outputs": [{"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in outputs],
        "read_warnings": WARNINGS,
        "script_sha256": sha256_file(Path(__file__)),
    }
    save_json(DELIV / "D605_INTEGRATION_STATUS_v2.json", status_obj)
    print(compact({k: v for k, v in status_obj.items() if k not in ("outputs", "read_warnings")}))


if __name__ == "__main__":
    main()
