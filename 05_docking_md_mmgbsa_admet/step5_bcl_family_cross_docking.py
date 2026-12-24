# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 8 Extension 2A: Anti-Apoptotic Family (BCL-XL & MCL-1) Crystal Redocking & 11x4 Selectivity Cross-Docking.

Runs inside WSL2 q1_dock_env (/root/miniforge3/envs/q1_dock_env/bin/python).
Outputs strictly under ./workspace/phase8_cci_manuscript/extensions/bcl2_family_selectivity/.
Never modifies frozen Phase 1-7B files.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path("./workspace")
P7B_LIG = ROOT / "phase7_q1_manuscript/phase7b_docking_md_admet/inputs/ligands"
P7B_MAT = ROOT / "phase7_q1_manuscript/phase7b_docking_md_admet/docking/docking_affinity_matrix.tsv"

EXT = ROOT / "phase8_cci_manuscript/extensions/bcl2_family_selectivity"
PDB_DIR = EXT / "inputs/pdb"
DOCK_DIR = EXT / "docking"
REC_DIR = DOCK_DIR / "receptors"
POSE_DIR = DOCK_DIR / "poses"
TAB_DIR = EXT / "tables"
for d in (DOCK_DIR, REC_DIR, POSE_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

OBABEL = "/root/miniforge3/envs/q1_dock_env/bin/obabel"
VINA = "/root/miniforge3/envs/q1_dock_env/bin/vina"
HALOGENS = {"F", "CL", "BR", "I"}


def extract_clean_receptor_and_native(pdb_id: str, chain_id: str, native_het: str, template_sdf: Path, rec_tag: str) -> dict:
    src = PDB_DIR / f"{pdb_id}.pdb"
    rec_pdb = REC_DIR / f"{rec_tag}_raw.pdb"
    nat_pdb = REC_DIR / f"{rec_tag}_native_{native_het}.pdb"
    rec_lines, nat_lines = [], []
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ATOM  ") and line[21] == chain_id:
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            if alt == "A":
                line = line[:16] + " " + line[17:]
            rec_lines.append(line)
        elif line.startswith("HETATM") and line[21] == chain_id:
            resn = line[17:20].strip()
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            if alt == "A":
                line = line[:16] + " " + line[17:]
            if resn == native_het:
                nat_lines.append(line)
    rec_lines.append("END\n")
    nat_lines.append("END\n")
    rec_pdb.write_text("\n".join(rec_lines), encoding="utf-8")
    nat_pdb.write_text("\n".join(nat_lines), encoding="utf-8")

    rec_pdbqt = REC_DIR / f"{rec_tag}.pdbqt"
    subprocess.run(
        [OBABEL, "-ipdb", str(rec_pdb), "-opdbqt", "-O", str(rec_pdbqt), "-xr", "-p", "7.4"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    clean_qt = [ln for ln in rec_pdbqt.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
    rec_pdbqt.write_text("\n".join(clean_qt) + "\n", encoding="utf-8")

    tmpl = Chem.SDMolSupplier(str(template_sdf), removeHs=True)[0]
    nat_raw = Chem.MolFromPDBFile(str(nat_pdb), sanitize=False, removeHs=True)
    assert nat_raw is not None, f"Failed reading crystal ligand {nat_pdb}"
    try:
        nat_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, nat_raw)
    except Exception:
        Chem.SanitizeMol(nat_raw, catchErrors=True)
        nat_mol = nat_raw
    nat_sdf = REC_DIR / f"{rec_tag}_native_{native_het}.sdf"
    nat_h = Chem.AddHs(nat_mol, addCoords=True)
    w = Chem.SDWriter(str(nat_sdf))
    w.write(nat_h)
    w.close()

    conf = nat_mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(nat_mol.GetNumAtoms())])
    center = coords.mean(axis=0).tolist()
    span = (coords.max(axis=0) - coords.min(axis=0)).tolist()
    box_size = [round(max(22.0, s + 8.0), 1) for s in span]

    return {
        "rec_tag": rec_tag,
        "pdb_id": pdb_id,
        "rec_pdb": str(rec_pdb),
        "rec_pdbqt": str(rec_pdbqt),
        "native_sdf": str(nat_sdf),
        "center": [round(x, 3) for x in center],
        "box_size": box_size,
    }


def prepare_ligand_pdbqt_from_sdf(sdf_path: Path, out_pdbqt: Path) -> None:
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    assert mol is not None, f"Could not load {sdf_path}"
    prep = MoleculePreparation()
    setups = prep.prepare(mol)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
    assert is_ok, f"Meeko error on {sdf_path}: {err}"
    out_pdbqt.write_text(pdbqt_str, encoding="utf-8")


def build_etkdg_conformer(in_sdf: Path, out_sdf: Path) -> None:
    mol = Chem.SDMolSupplier(str(in_sdf), removeHs=True)[0]
    mh = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = 20261215
    rc = AllChem.EmbedMolecule(mh, ps)
    assert rc == 0, f"ETKDGv3 failed on {in_sdf}"
    AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
    w = Chem.SDWriter(str(out_sdf))
    w.write(mh)
    w.close()


def run_vina(rec_pdbqt: Path, lig_pdbqt: Path, out_pdbqt: Path, center: list[float], box_size: list[float]) -> list[dict]:
    if not (out_pdbqt.is_file() and "REMARK VINA RESULT:" in out_pdbqt.read_text(encoding="utf-8", errors="replace")):
        cmd = [
            VINA,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(lig_pdbqt),
            "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
            "--size_x", str(box_size[0]), "--size_y", str(box_size[1]), "--size_z", str(box_size[2]),
            "--exhaustiveness", "32",
            "--num_modes", "20",
            "--seed", "20261211",
            "--cpu", "10",
            "--out", str(out_pdbqt),
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    modes = []
    idx = 0
    for ln in out_pdbqt.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("REMARK VINA RESULT:"):
            idx += 1
            parts = ln.split()
            modes.append({"mode": idx, "affinity_kcal_mol": float(parts[3]), "rmsd_lb": float(parts[4]), "rmsd_ub": float(parts[5])})
    return modes


def unaligned_symmetry_rmsd(pose_mol: Chem.Mol, ref_mol: Chem.Mol) -> float:
    p_no_h = Chem.RemoveHs(pose_mol)
    r_no_h = Chem.RemoveHs(ref_mol)
    matches = p_no_h.GetSubstructMatches(r_no_h, uniquify=False)
    if not matches:
        p_copy, r_copy = Chem.Mol(p_no_h), Chem.Mol(r_no_h)
        for m in (p_copy, r_copy):
            for b in m.GetBonds():
                b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
            for a in m.GetAtoms():
                a.SetIsAromatic(False)
        matches = p_copy.GetSubstructMatches(r_copy, uniquify=False)
    assert len(matches) > 0, "Zero heavy-atom matches!"
    p_conf, r_conf = p_no_h.GetConformer(), r_no_h.GetConformer()
    r_xyz = np.array([list(r_conf.GetAtomPosition(i)) for i in range(r_no_h.GetNumAtoms())])
    p_xyz_all = np.array([list(p_conf.GetAtomPosition(i)) for i in range(p_no_h.GetNumAtoms())])
    return min(float(np.sqrt(np.mean(np.sum((p_xyz_all[list(m)] - r_xyz) ** 2, axis=1)))) for m in matches)


def compute_interactions(rec_pdb: Path, pose_sdf: Path, rec_tag: str, lig_name: str) -> list[dict]:
    rec_atoms = []
    for ln in rec_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            aname, resn, ch = ln[12:16].strip(), ln[17:20].strip(), ln[21]
            rnum = int(ln[22:26].strip())
            elem = (ln[76:78].strip() or aname[0]).upper()
            if elem == "H":
                continue
            rec_atoms.append((resn, rnum, ch, aname, elem, np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])))
    lig = Chem.RemoveHs(Chem.SDMolSupplier(str(pose_sdf), removeHs=True)[0])
    conf = lig.GetConformer()
    lig_atoms = [(i, lig.GetAtomWithIdx(i).GetSymbol().upper(), np.array(list(conf.GetAtomPosition(i))))
                 for i in range(lig.GetNumAtoms()) if lig.GetAtomWithIdx(i).GetSymbol().upper() != "H"]
    by_res = {}
    for resn, rnum, ch, aname, relem, rxyz in rec_atoms:
        for _, lelem, lxyz in lig_atoms:
            d = float(np.linalg.norm(rxyz - lxyz))
            if d > 4.0:
                continue
            key = f"{resn}{rnum}"
            is_hbond = (relem in ("N", "O", "S") and lelem in ("N", "O", "F") and d <= 3.5)
            is_hal = (lelem in HALOGENS and relem in ("O", "N", "S") and d <= 3.7)
            itype = "HBond" if is_hbond else ("Halogen_or_Polar" if is_hal else "Hydrophobic")
            prev = by_res.get((key, itype))
            if prev is None or d < prev["min_dist_A"]:
                by_res[(key, itype)] = {"receptor": rec_tag, "ligand": lig_name, "residue": key, "interaction_type": itype, "min_dist_A": round(d, 2)}
    return sorted(by_res.values(), key=lambda z: z["min_dist_A"])


def main() -> int:
    lod_etkdg = EXT / "inputs/LOD_etkdg.sdf"
    build_etkdg_conformer(EXT / "inputs/LOD_ideal.sdf", lod_etkdg)
    lod_pdbqt = EXT / "inputs/LOD.pdbqt"
    prepare_ligand_pdbqt_from_sdf(lod_etkdg, lod_pdbqt)

    rec_specs = [
        ("4QNQ", "A", "1XJ", P7B_LIG / "Navitoclax.sdf", "BCLXL_4QNQ"),
        ("2YXJ", "A", "N3C", P7B_LIG / "ABT-737.sdf", "BCLXL_2YXJ"),
        ("6O6F", "A", "LOD", lod_etkdg, "MCL1_6O6F"),
    ]
    receptors = {}
    for pdb_id, ch, nat_h, tmpl_sdf, rtag in rec_specs:
        receptors[rtag] = extract_clean_receptor_and_native(pdb_id, ch, nat_h, tmpl_sdf, rtag)
        print(f"[REC READY] {rtag}: center={receptors[rtag]['center']} box={receptors[rtag]['box_size']}", flush=True)

    # Redocking validation across BCLXL_4QNQ + Navitoclax, BCLXL_2YXJ + ABT-737, MCL1_6O6F + LOD
    redock = {}
    for rtag, lig_name, lqt in [
        ("BCLXL_4QNQ", "Navitoclax", P7B_LIG / "Navitoclax.pdbqt"),
        ("BCLXL_2YXJ", "ABT-737", P7B_LIG / "ABT-737.pdbqt"),
        ("MCL1_6O6F", "LOD", lod_pdbqt),
    ]:
        info = receptors[rtag]
        out_qt = POSE_DIR / f"REDOCK_{rtag}__{lig_name}.pdbqt"
        modes = run_vina(Path(info["rec_pdbqt"]), lqt, out_qt, info["center"], info["box_size"])
        pmol = PDBQTMolecule.from_file(str(out_qt))
        sup_mol = RDKitMolCreate.from_pdbqt_mol(pmol)[0]
        ref_mol = Chem.SDMolSupplier(info["native_sdf"], removeHs=True)[0]
        rmsds = []
        for mid in range(sup_mol.GetNumConformers()):
            m_tmp = Chem.Mol(sup_mol)
            m_tmp.RemoveAllConformers()
            m_tmp.AddConformer(Chem.Conformer(sup_mol.GetConformer(mid)), assignId=True)
            rmsds.append(unaligned_symmetry_rmsd(m_tmp, ref_mol))
        best_idx = int(np.argmin(rmsds)) + 1
        redock[f"{rtag}__{lig_name}"] = {
            "mode1_affinity_kcal_mol": modes[0]["affinity_kcal_mol"],
            "mode1_rmsd_A": round(rmsds[0], 3),
            "best_top3_rmsd_A": round(min(rmsds[:3]), 3),
            "best_any_mode_idx": best_idx,
            "best_any_rmsd_A": round(min(rmsds), 3),
            "pass_mode1_lt_2A": rmsds[0] < 2.0,
            "pass_top3_lt_2A": min(rmsds[:3]) < 2.0,
        }
        print(f"[REDOCK] {rtag} + {lig_name}: mode1={modes[0]['affinity_kcal_mol']:.3f} kcal/mol, mode1_RMSD={rmsds[0]:.3f} A, best_top3={min(rmsds[:3]):.3f} A", flush=True)

    (DOCK_DIR / "bcl_family_redocking_validation.json").write_text(json.dumps(redock, indent=2), encoding="utf-8")

    # Select canonical BCLXL structure: prefer BCLXL_4QNQ (Navitoclax co-crystal) if Mode 1 < 2.0 A, else BCLXL_2YXJ
    bclxl_tag = "BCLXL_4QNQ" if redock["BCLXL_4QNQ__Navitoclax"]["pass_mode1_lt_2A"] else "BCLXL_2YXJ"
    print(f"[SELECTED BCL-XL RECEPTOR] {bclxl_tag}", flush=True)

    # Full 11-ligand cross-docking into selected BCLXL & MCL1_6O6F
    lig_pdbqts = {p.stem: p for p in sorted(P7B_LIG.glob("*.pdbqt"))}
    assert len(lig_pdbqts) == 11, f"Expected 11 ligands, got {len(lig_pdbqts)}"

    rows, inters = [], []
    for rtag in (bclxl_tag, "MCL1_6O6F"):
        info = receptors[rtag]
        for lname, lqt in sorted(lig_pdbqts.items()):
            out_qt = POSE_DIR / f"{rtag}__{lname}.pdbqt"
            modes = run_vina(Path(info["rec_pdbqt"]), lqt, out_qt, info["center"], info["box_size"])
            pmol = PDBQTMolecule.from_file(str(out_qt))
            sup_mol = RDKitMolCreate.from_pdbqt_mol(pmol)[0]
            m0 = Chem.Mol(sup_mol)
            m0.RemoveAllConformers()
            m0.AddConformer(Chem.Conformer(sup_mol.GetConformer(0)), assignId=True)
            pose_sdf = POSE_DIR / f"{rtag}__{lname}_top1.sdf"
            w = Chem.SDWriter(str(pose_sdf))
            w.write(m0)
            w.close()
            irows = compute_interactions(Path(info["rec_pdb"]), pose_sdf, rtag, lname)
            inters.extend(irows)
            hb_res = sorted({x["residue"] for x in irows if x["interaction_type"] == "HBond"})
            hyd_res = sorted({x["residue"] for x in irows if x["interaction_type"] == "Hydrophobic"})
            rows.append({
                "receptor": rtag,
                "ligand": lname,
                "top1_affinity_kcal_mol": modes[0]["affinity_kcal_mol"],
                "top3_mean_affinity_kcal_mol": round(float(np.mean([m["affinity_kcal_mol"] for m in modes[:3]])), 3),
                "n_hbonds": len(hb_res),
                "hbond_residues": ";".join(hb_res) or "None",
                "mg_atp_contacts": "None",
                "n_hydrophobic_residues": len(hyd_res),
                "top_hydrophobic_residues": ";".join(hyd_res[:8]) or "None",
                "pose_sdf": str(pose_sdf),
            })

    ext_df = pd.DataFrame(rows)
    ext_df.to_csv(DOCK_DIR / "bclxl_mcl1_docking_matrix.tsv", sep="\t", index=False)
    pd.DataFrame(inters).to_csv(DOCK_DIR / "bclxl_mcl1_key_interactions.tsv", sep="\t", index=False)

    # Merge into unified 11 x 4 selectivity matrix alongside frozen BCL2_6O0K and MEK1_1S9J_MgATP
    p7b_df = pd.read_csv(P7B_MAT, sep="\t")
    merged = pd.concat([p7b_df, ext_df], ignore_index=True)
    merged.to_csv(TAB_DIR / "family_selectivity_docking_matrix.tsv", sep="\t", index=False)

    piv = merged.pivot(index="ligand", columns="receptor", values="top1_affinity_kcal_mol")
    piv["BCL2_minus_BCLXL"] = piv["BCL2_6O0K"] - piv[bclxl_tag]
    piv["BCL2_minus_MCL1"] = piv["BCL2_6O0K"] - piv["MCL1_6O6F"]
    piv.to_csv(TAB_DIR / "family_selectivity_pivot_kcal.tsv", sep="\t")
    print("\n=== 11 x 4 Target-Family Selectivity Matrix (kcal/mol) ===", flush=True)
    print(piv.round(3).to_string(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
