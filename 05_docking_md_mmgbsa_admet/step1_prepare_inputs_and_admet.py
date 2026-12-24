# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 7B Step 1: Acquire Official RCSB PDBs, Verified PubChem Ligands, 3D Conformers & Pediatric ADMET Profile.

Runs inside WSL2 q1_dock_env (/root/miniforge3/envs/q1_dock_env/bin/python).
Writes strictly inside phase7_q1_manuscript/phase7b_docking_md_admet/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import urllib.request

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors

BASE = Path("./workspace/phase7_q1_manuscript/phase7b_docking_md_admet")
PDB_DIR = BASE / "inputs/pdb"
LIG_DIR = BASE / "inputs/ligands"
ADMET_DIR = BASE / "admet"
PDB_DIR.mkdir(parents=True, exist_ok=True)
LIG_DIR.mkdir(parents=True, exist_ok=True)
ADMET_DIR.mkdir(parents=True, exist_ok=True)

PDB_LIST = [
    ("6O0K", "Human BCL-2 in complex with Venetoclax (LBM), 1.62 A"),
    ("1S9J", "Human MEK1 in complex with MgATP and PD318088 (BBM), 2.40 A"),
    ("3EQG", "Human MEK1 in complex with MgADP and PD0325901 (4BM), 2.50 A"),
    ("4U7Z", "Human MEK1 in complex with AMP-PNP and Selumetinib (3EW), 2.81 A"),
]

LIGAND_PANEL = [
    ("Venetoclax", 49846579, "BCL2", "Blood-Only New (#1/7); Clinical Induction Match"),
    ("Navitoclax", 24978538, "BCL2/BCL-XL", "Strict Dual-Track Intersection (#1/7)"),
    ("ABT-737", 11228183, "BCL2/BCL-XL", "Strict Dual-Track Intersection (#1/7)"),
    ("Trametinib", 11707110, "MEK1/2", "Strict Dual-Track Intersection (#1/7)"),
    ("PD0325901", 9826528, "MEK1/2", "Strict Dual-Track Intersection (#1/7)"),
    ("Selumetinib", 10127622, "MEK1/2", "Strict Dual-Track Intersection (#1/7)"),
    ("PD318088", 10231331, "MEK1/2", "Strict Dual-Track Intersection (#2/7)"),
    ("Decitabine", 451668, "DNMT1", "Strict Dual-Track Intersection (#2/7)"),
    ("Fludarabine", 657237, "Nucleoside/RRM1", "Blood-Only New (#1/7)"),
    ("Belinostat", 6918638, "HDAC", "Collapsed Pan-Cancer Control (Blood CV=-0.015)"),
    ("Docetaxel", 148124, "Tubulin", "Collapsed Pan-Cancer Control (Blood CV=0.028)"),
]

CLINICAL_PK_NOTES = {
    "Venetoclax": ("FDA approved (adult AML/CLL); Pediatric ALL/ETP-ALL active regimens (used in SCH-ETP-01 induction)", "Low passive BBB (TPSA>180, MW 868); clinical CSF penetration trace/limited; monitor TLS & neutropenia"),
    "Navitoclax": ("Phase I/II clinical (solid tumors / lymphoid & myeloid)", "Low passive BBB; dose-limiting thrombocytopenia via BCL-XL inhibition"),
    "ABT-737": ("Tool BH3-mimetic precursor to Navitoclax (IV/IP tool only)", "Low passive BBB & poor oral bioavailability; not clinically oral"),
    "Trametinib": ("FDA approved (BRAF/MEK tumors incl. pediatric LGG >=1y oral soln)", "Limited brain distribution (P-gp/BCRP efflux despite moderate TPSA ~102); monitor dermatologic/cardiac LVEF"),
    "PD0325901": ("Clinical Phase II (Mirdametinib; FDA approved NF1-PN incl. pediatrics >=2y)", "Predicted CNS/BBB permeable (low MW 482, TPSA 90.8 border, lipophilic); monitor retinal/neurotoxicity"),
    "Selumetinib": ("FDA approved pediatric NF1 plexiform neurofibroma (>=2y)", "Low-to-moderate CNS entry (CSF:plasma low); pediatric PK well characterized"),
    "PD318088": ("Preclinical allosteric MEK1/2 tool compound", "Predicted moderate/borderline BBB; preclinical PK only"),
    "Decitabine": ("FDA approved (MDS/AML); pediatric AML/ALL combinations", "Crosses human BBB (CSF ~20-50% of plasma during IV infusion via nucleoside transporters); high polar nucleoside"),
    "Fludarabine": ("FDA approved (CLL/AML/ALL conditioning & salvage)", "Active nucleoside transport; neurotoxicity at supratherapeutic doses; pediatric renal clearance adjusted"),
    "Belinostat": ("FDA approved (PTCL, IV); collapsed in Blood-Only CV", "Low-to-moderate CNS entry; IV infusion; QT/hepatic monitoring"),
    "Docetaxel": ("FDA approved (solid tumors, IV); collapsed in Blood-Only CV", "Negligible CNS entry (MW 808, P-gp substrate, TPSA 224); myelosuppression & neuropathy"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def esol_logs(mol: Chem.Mol, clogp: float, mw: float, rotb: int) -> float:
    # Delaney (2004) J Chem Inf Comput Sci 44:1000-1005
    n_heavy = mol.GetNumHeavyAtoms()
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    ap = n_arom / max(1, n_heavy)
    return 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rotb - 0.74 * ap


def main() -> int:
    receipts = {"pdbs": {}, "ligands": {}}
    # 1. Fetch RCSB PDBs
    for pdb_id, desc in PDB_LIST:
        out_p = PDB_DIR / f"{pdb_id}.pdb"
        if not out_p.is_file() or out_p.stat().st_size < 10000:
            url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
            print(f"Downloading {url} -> {out_p}")
            req = urllib.request.Request(url, headers={"User-Agent": "SCH_ETP_01-Q1-Research/1.0"})
            data = urllib.request.urlopen(req, timeout=30).read()
            out_p.write_bytes(data)
        receipts["pdbs"][pdb_id] = {"path": str(out_p), "bytes": out_p.stat().st_size, "sha256": sha256_file(out_p), "desc": desc}

    # Build PAINS & Brenk structural alert catalogs
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(p_params)

    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(b_params)

    admet_rows = []
    for name, cid, target_cls, role in LIGAND_PANEL:
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/"
            "IsomericSMILES,CanonicalSMILES,MolecularFormula,MolecularWeight,InChIKey/JSON"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "SCH_ETP_01-Q1-Research/1.0"})
        obj = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        prop = obj["PropertyTable"]["Properties"][0]
        smi = prop.get("IsomericSMILES") or prop.get("SMILES") or prop.get("CanonicalSMILES") or prop.get("ConnectivitySMILES")
        ik = prop["InChIKey"]

        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Failed SMILES for {name}: {smi}"
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 20261211
        rc = AllChem.EmbedMolecule(mol_h, params)
        if rc != 0:
            AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=20261211)
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
        mol_h.SetProp("_Name", name)
        sdf_p = LIG_DIR / f"{name}.sdf"
        w = Chem.SDWriter(str(sdf_p))
        w.write(mol_h)
        w.close()

        mw = float(Descriptors.MolWt(mol))
        clogp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        rotb = int(Lipinski.NumRotatableBonds(mol))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        qed_v = float(QED.qed(mol))
        logs = float(esol_logs(mol, clogp, mw, rotb))

        lip_viol = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)
        veber = (rotb <= 10) and (tpsa <= 140.0)
        egg_gi = (tpsa <= 131.6) and (-0.7 <= clogp <= 5.88)
        # Daina & Zoete ChemMedChem 2016 BOILED-Egg ellipse approximation: center (TPSA=38.0, WLOGP=2.3), semi-axes (~40, ~3.4)
        egg_bbb = (((tpsa - 38.0) / 41.0) ** 2 + ((clogp - 2.3) / 3.4) ** 2) <= 1.0
        n_pains = len(pains_cat.GetMatches(mol))
        n_brenk = len(brenk_cat.GetMatches(mol))
        pains_names = ";".join(m.GetDescription() for m in pains_cat.GetMatches(mol)) or "None"
        brenk_names = ";".join(m.GetDescription() for m in brenk_cat.GetMatches(mol)) or "None"

        clin_stat, cns_note = CLINICAL_PK_NOTES[name]
        admet_rows.append({
            "drug_name": name,
            "PubChem_CID": cid,
            "InChIKey": ik,
            "target_class": target_cls,
            "track_role": role,
            "MW": round(mw, 2),
            "cLogP": round(clogp, 2),
            "TPSA": round(tpsa, 2),
            "HBD": hbd,
            "HBA": hba,
            "RotBonds": rotb,
            "Fsp3": round(fsp3, 3),
            "QED": round(qed_v, 3),
            "ESOL_LogS": round(logs, 2),
            "Solubility_Class": "Soluble" if logs > -4 else ("Moderately_Soluble" if logs > -6 else "Poorly_Soluble"),
            "Lipinski_Violations": lip_viol,
            "Veber_Pass": veber,
            "BOILED_Egg_HIA_Passive": egg_gi,
            "BOILED_Egg_BBB_Passive": egg_bbb,
            "PAINS_Alerts": n_pains,
            "PAINS_Desc": pains_names,
            "Brenk_Alerts": n_brenk,
            "Brenk_Desc": brenk_names,
            "Clinical_Pediatric_Status": clin_stat,
            "Pediatric_CNS_Safety_Notes": cns_note,
            "IsomericSMILES": smi,
        })
        receipts["ligands"][name] = {"cid": cid, "inchi_key": ik, "sdf": str(sdf_p), "sha256": sha256_file(sdf_p)}
        time.sleep(0.25)

    admet_df = pd.DataFrame(admet_rows)
    out_tsv = ADMET_DIR / "pediatric_admet_profile.tsv"
    admet_df.to_csv(out_tsv, sep="\t", index=False)
    (BASE / "inputs/INPUT_RECEIPT.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    print(f"Prepared {len(PDB_LIST)} PDBs and {len(admet_df)} 3D ligands + ADMET -> {out_tsv}")
    print(admet_df[["drug_name", "target_class", "MW", "cLogP", "TPSA", "QED", "ESOL_LogS", "BOILED_Egg_HIA_Passive", "BOILED_Egg_BBB_Passive", "PAINS_Alerts"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
