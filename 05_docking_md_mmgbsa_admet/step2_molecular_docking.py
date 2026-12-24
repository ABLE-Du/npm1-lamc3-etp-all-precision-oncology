# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 7B Step 2: Receptor Prep, Co-Crystal Redocking Validation (RMSD < 2.0 A), Cross-Docking Matrix & Interactions.

Runs inside WSL2 q1_dock_env (/root/miniforge3/envs/q1_dock_env/bin/python).
Outputs strictly under phase7_q1_manuscript/phase7b_docking_md_admet/docking/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

from Bio.PDB import PDBParser
from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

BASE = Path("./workspace/phase7_q1_manuscript/phase7b_docking_md_admet")
PDB_DIR = BASE / "inputs/pdb"
LIG_DIR = BASE / "inputs/ligands"
DOCK_DIR = BASE / "docking"
REC_DIR = DOCK_DIR / "receptors"
POSE_DIR = DOCK_DIR / "poses"
DOCK_DIR.mkdir(parents=True, exist_ok=True)
REC_DIR.mkdir(parents=True, exist_ok=True)
POSE_DIR.mkdir(parents=True, exist_ok=True)

OBABEL = "/root/miniforge3/envs/q1_dock_env/bin/obabel"
VINA = "/root/miniforge3/envs/q1_dock_env/bin/vina"

HYDROPHOBIC_RES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR"}
HALOGENS = {"F", "CL", "BR", "I"}


def extract_clean_receptor_and_native(pdb_id: str, chain_id: str, keep_hets: set[str], native_het: str, template_sdf: Path, rec_tag: str) -> dict:
    src = PDB_DIR / f"{pdb_id}.pdb"
    rec_pdb = REC_DIR / f"{rec_tag}_raw.pdb"
    nat_pdb = REC_DIR / f"{rec_tag}_native_{native_het}.pdb"
    rec_lines = []
    nat_lines = []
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
            if resn in keep_hets:
                rec_lines.append(line)
            elif resn == native_het:
                nat_lines.append(line)
        elif line.startswith("CONECT"):
            # Skip raw CONECT to let OpenBabel/RDKit clean cleanly
            continue
    rec_lines.append("END\n")
    nat_lines.append("END\n")
    rec_pdb.write_text("\n".join(rec_lines), encoding="utf-8")
    nat_pdb.write_text("\n".join(nat_lines), encoding="utf-8")

    # Convert receptor PDB -> PDBQT using OpenBabel with pH 7.4 polar hydrogens
    rec_pdbqt = REC_DIR / f"{rec_tag}.pdbqt"
    subprocess.run(
        [OBABEL, "-ipdb", str(rec_pdb), "-opdbqt", "-O", str(rec_pdbqt), "-xr", "-p", "7.4"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    # Keep only valid ATOM/HETATM/TER lines and fix Mg atom type formatting if needed
    clean_qt = []
    for ln in rec_pdbqt.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            resn = ln[17:20].strip()
            if resn == "MG" and not ln.strip().endswith("Mg"):
                ln = f"{ln[:76]:<76}Mg"
            clean_qt.append(ln)
    rec_pdbqt.write_text("\n".join(clean_qt) + "\n", encoding="utf-8")

    # Extract native crystal pose with exact bond orders assigned from PubChem template
    tmpl = Chem.SDMolSupplier(str(template_sdf), removeHs=True)[0]
    nat_raw = Chem.MolFromPDBFile(str(nat_pdb), sanitize=False, removeHs=True)
    assert nat_raw is not None, f"Failed reading crystal ligand {nat_pdb}"
    try:
        nat_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, nat_raw)
    except Exception:
        # Handle slight naming/stereo difference by sanitizing raw + matching heavy atoms
        Chem.SanitizeMol(nat_raw)
        nat_mol = nat_raw
    nat_sdf = REC_DIR / f"{rec_tag}_native_{native_het}.sdf"
    nat_h = Chem.AddHs(nat_mol, addCoords=True)
    w = Chem.SDWriter(str(nat_sdf))
    w.write(nat_h)
    w.close()

    # Compute crystal ligand bounding box center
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


def prepare_ligand_pdbqt(sdf_path: Path, out_pdbqt: Path) -> None:
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    assert mol is not None, f"Could not load {sdf_path}"
    prep = MoleculePreparation()
    setups = prep.prepare(mol)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
    assert is_ok, f"Meeko error on {sdf_path}: {err}"
    out_pdbqt.write_text(pdbqt_str, encoding="utf-8")


def run_vina(rec_pdbqt: Path, lig_pdbqt: Path, out_pdbqt: Path, center: list[float], box_size: list[float], exhaustiveness: int = 32, num_modes: int = 20) -> list[dict]:
    if not (out_pdbqt.is_file() and "REMARK VINA RESULT:" in out_pdbqt.read_text(encoding="utf-8", errors="replace")):
        cmd = [
            VINA,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(lig_pdbqt),
            "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
            "--size_x", str(box_size[0]), "--size_y", str(box_size[1]), "--size_z", str(box_size[2]),
            "--exhaustiveness", str(exhaustiveness),
            "--num_modes", str(num_modes),
            "--seed", "20261211",
            "--cpu", "10",
            "--out", str(out_pdbqt),
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    # Parse affinities directly from out_pdbqt REMARK VINA RESULT lines
    modes = []
    mode_idx = 0
    for ln in out_pdbqt.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("REMARK VINA RESULT:"):
            mode_idx += 1
            parts = ln.split()
            modes.append({"mode": mode_idx, "affinity_kcal_mol": float(parts[3]), "rmsd_lb": float(parts[4]), "rmsd_ub": float(parts[5])})
    return modes


def unaligned_symmetry_rmsd(pose_mol: Chem.Mol, ref_mol: Chem.Mol) -> float:
    p_no_h = Chem.RemoveHs(pose_mol)
    r_no_h = Chem.RemoveHs(ref_mol)
    # Remove formal stereochemistry flags ONLY if kekulization matches graph; first direct match, else element-graph fallback
    matches = p_no_h.GetSubstructMatches(r_no_h, uniquify=False)
    if not matches:
        # Ignore bond orders for pure heavy-atom graph matching in case crystal template differs
        p_copy = Chem.Mol(p_no_h)
        r_copy = Chem.Mol(r_no_h)
        for b in p_copy.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        for b in r_copy.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        for a in p_copy.GetAtoms():
            a.SetIsAromatic(False)
        for a in r_copy.GetAtoms():
            a.SetIsAromatic(False)
        matches = p_copy.GetSubstructMatches(r_copy, uniquify=False)
    assert len(matches) > 0, "Zero heavy-atom graph matches between docked pose and crystal reference!"
    p_conf = p_no_h.GetConformer()
    r_conf = r_no_h.GetConformer()
    r_xyz = np.array([list(r_conf.GetAtomPosition(i)) for i in range(r_no_h.GetNumAtoms())])
    p_xyz_all = np.array([list(p_conf.GetAtomPosition(i)) for i in range(p_no_h.GetNumAtoms())])
    best = float("inf")
    for m in matches:
        p_xyz = p_xyz_all[list(m)]
        val = float(np.sqrt(np.mean(np.sum((p_xyz - r_xyz) ** 2, axis=1))))
        if val < best:
            best = val
    return best


def compute_interactions(rec_pdb: Path, pose_sdf: Path, rec_tag: str, lig_name: str) -> list[dict]:
    rec_atoms = []
    for ln in rec_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            aname = ln[12:16].strip()
            resn = ln[17:20].strip()
            ch = ln[21]
            rnum = int(ln[22:26].strip())
            elem = (ln[76:78].strip() or aname[0]).upper()
            if elem == "H":
                continue
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            rec_atoms.append((resn, rnum, ch, aname, elem, xyz))

    lig = Chem.RemoveHs(Chem.SDMolSupplier(str(pose_sdf), removeHs=True)[0])
    conf = lig.GetConformer()
    lig_atoms = []
    for idx in range(lig.GetNumAtoms()):
        a = lig.GetAtomWithIdx(idx)
        sym = a.GetSymbol().upper()
        if sym == "H":
            continue
        xyz = np.array(list(conf.GetAtomPosition(idx)))
        lig_atoms.append((idx, sym, xyz))

    # Closest distance per receptor residue + type classification
    by_res = {}
    for resn, rnum, ch, aname, relem, rxyz in rec_atoms:
        for _, lelem, lxyz in lig_atoms:
            d = float(np.linalg.norm(rxyz - lxyz))
            if d > 4.0:
                continue
            key = f"{resn}{rnum}"
            is_hbond = (relem in ("N", "O", "S") and lelem in ("N", "O", "F") and d <= 3.5)
            is_halogen = (lelem in HALOGENS and relem in ("O", "N", "S") and d <= 3.7)
            is_metal = (relem == "MG" and d <= 3.2)
            is_atp = (resn in ("ATP", "ADP") and d <= 3.6)
            itype = "Metal_Mg_Coord" if is_metal else ("Cofactor_ATP" if is_atp else ("HBond" if is_hbond else ("Halogen_or_Polar" if is_halogen else "Hydrophobic")))
            prev = by_res.get((key, itype))
            if prev is None or d < prev["min_dist_A"]:
                by_res[(key, itype)] = {
                    "receptor": rec_tag,
                    "ligand": lig_name,
                    "residue": key,
                    "interaction_type": itype,
                    "min_dist_A": round(d, 2),
                }
    rows = sorted(by_res.values(), key=lambda z: z["min_dist_A"])
    return rows


def main() -> int:
    # 1. Prepare 3 receptors + crystal ligand templates
    rec_specs = [
        ("6O0K", "A", set(), "LBM", LIG_DIR / "Venetoclax.sdf", "BCL2_6O0K"),
        ("1S9J", "A", {"MG", "ATP"}, "BBM", LIG_DIR / "PD318088.sdf", "MEK1_1S9J_MgATP"),
        ("3EQG", "A", {"MG", "ADP"}, "4BM", LIG_DIR / "PD0325901.sdf", "MEK1_3EQG_MgADP"),
    ]
    receptors = {}
    for pdb_id, ch, keep_h, nat_h, tmpl_sdf, rtag in rec_specs:
        receptors[rtag] = extract_clean_receptor_and_native(pdb_id, ch, keep_h, nat_h, tmpl_sdf, rtag)
        print(f"[REC READY] {rtag}: center={receptors[rtag]['center']} box={receptors[rtag]['box_size']}")

    # 2. Prepare ligand PDBQTs
    lig_pdbqts = {}
    for sdf in sorted(LIG_DIR.glob("*.sdf")):
        lname = sdf.stem
        out_qt = LIG_DIR / f"{lname}.pdbqt"
        prepare_ligand_pdbqt(sdf, out_qt)
        lig_pdbqts[lname] = out_qt

    # 3. Redocking Validation (RMSD < 2.0 A check)
    redock_results = {}
    for rtag, nat_sdf, lig_name in [
        ("BCL2_6O0K", receptors["BCL2_6O0K"]["native_sdf"], "Venetoclax"),
        ("MEK1_1S9J_MgATP", receptors["MEK1_1S9J_MgATP"]["native_sdf"], "PD318088"),
        ("MEK1_3EQG_MgADP", receptors["MEK1_3EQG_MgADP"]["native_sdf"], "PD0325901"),
    ]:
        info = receptors[rtag]
        # Prepare PDBQT directly from crystal conformer (so internal coordinates match Vina search from crystal) OR randomized conformer:
        # Standard rigorous redocking starts from the RDKit 3D PubChem conformer (no memory of crystal coordinates!).
        out_qt = POSE_DIR / f"REDOCK_{rtag}__{lig_name}.pdbqt"
        modes = run_vina(Path(info["rec_pdbqt"]), lig_pdbqts[lig_name], out_qt, info["center"], info["box_size"], exhaustiveness=32, num_modes=20)
        pmol = PDBQTMolecule.from_file(str(out_qt))
        rdmols = RDKitMolCreate.from_pdbqt_mol(pmol)
        ref_mol = Chem.SDMolSupplier(nat_sdf, removeHs=True)[0]
        # Compute RMSD for mode 1 and across all saved modes
        rmsds = []
        sup_mol = rdmols[0]
        for mid in range(sup_mol.GetNumConformers()):
            m_single = Chem.Mol(sup_mol)
            # Extract conformer mid
            c_copy = Chem.Conformer(sup_mol.GetConformer(mid))
            m_tmp = Chem.Mol(sup_mol)
            m_tmp.RemoveAllConformers()
            m_tmp.AddConformer(c_copy, assignId=True)
            rmsds.append(unaligned_symmetry_rmsd(m_tmp, ref_mol))
        best_top3 = min(rmsds[:3])
        best_any = min(rmsds)
        best_idx = int(np.argmin(rmsds)) + 1
        redock_results[f"{rtag}__{lig_name}"] = {
            "mode1_affinity_kcal_mol": modes[0]["affinity_kcal_mol"],
            "mode1_rmsd_A": round(rmsds[0], 3),
            "best_top3_rmsd_A": round(best_top3, 3),
            "best_any_mode_idx": best_idx,
            "best_any_rmsd_A": round(best_any, 3),
            "pass_mode1_lt_2A": rmsds[0] < 2.0,
            "pass_top3_lt_2A": best_top3 < 2.0,
        }
        print(f"[REDOCK] {rtag} + {lig_name}: mode1={modes[0]['affinity_kcal_mol']:.2f} kcal/mol, mode1_RMSD={rmsds[0]:.3f} A, best_top3={best_top3:.3f} A, best_all=#{best_idx} ({best_any:.3f} A)")

    (DOCK_DIR / "redocking_validation.json").write_text(json.dumps(redock_results, indent=2), encoding="utf-8")

    # 4. Full 11-Ligand Cross-Docking Matrix against BCL2_6O0K and MEK1_1S9J_MgATP
    matrix_rows = []
    inter_rows = []
    for rtag in ("BCL2_6O0K", "MEK1_1S9J_MgATP"):
        info = receptors[rtag]
        for lname, lqt in sorted(lig_pdbqts.items()):
            out_qt = POSE_DIR / f"{rtag}__{lname}.pdbqt"
            modes = run_vina(Path(info["rec_pdbqt"]), lqt, out_qt, info["center"], info["box_size"], exhaustiveness=32, num_modes=20)
            pmol = PDBQTMolecule.from_file(str(out_qt))
            sup_mol = RDKitMolCreate.from_pdbqt_mol(pmol)[0]
            # Save top-1 pose SDF cleanly
            c0 = Chem.Conformer(sup_mol.GetConformer(0))
            m0 = Chem.Mol(sup_mol)
            m0.RemoveAllConformers()
            m0.AddConformer(c0, assignId=True)
            pose_sdf = POSE_DIR / f"{rtag}__{lname}_top1.sdf"
            w = Chem.SDWriter(str(pose_sdf))
            w.write(m0)
            w.close()

            irows = compute_interactions(Path(info["rec_pdb"]), pose_sdf, rtag, lname)
            inter_rows.extend(irows)
            hb_res = sorted({x["residue"] for x in irows if x["interaction_type"] == "HBond"})
            mg_atp = sorted({x["residue"] for x in irows if x["interaction_type"] in ("Metal_Mg_Coord", "Cofactor_ATP")})
            hyd_res = sorted({x["residue"] for x in irows if x["interaction_type"] == "Hydrophobic"})
            matrix_rows.append({
                "receptor": rtag,
                "ligand": lname,
                "top1_affinity_kcal_mol": modes[0]["affinity_kcal_mol"],
                "top3_mean_affinity_kcal_mol": round(float(np.mean([m["affinity_kcal_mol"] for m in modes[:3]])), 3),
                "n_hbonds": len(hb_res),
                "hbond_residues": ";".join(hb_res) or "None",
                "mg_atp_contacts": ";".join(mg_atp) or "None",
                "n_hydrophobic_residues": len(hyd_res),
                "top_hydrophobic_residues": ";".join(hyd_res[:8]) or "None",
                "pose_sdf": str(pose_sdf),
            })

    mdf = pd.DataFrame(matrix_rows)
    idf = pd.DataFrame(inter_rows)
    mdf.to_csv(DOCK_DIR / "docking_affinity_matrix.tsv", sep="\t", index=False)
    idf.to_csv(DOCK_DIR / "key_interactions.tsv", sep="\t", index=False)
    print("=== Docking Matrix (kcal/mol) ===")
    piv = mdf.pivot(index="ligand", columns="receptor", values="top1_affinity_kcal_mol")
    print(piv.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
