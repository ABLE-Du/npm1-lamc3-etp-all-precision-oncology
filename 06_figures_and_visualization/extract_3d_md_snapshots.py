# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 8 3D Prep: Extract Canonical-Numbered 100 ns Equilibrium Representatives & 5-Timepoint Ensembles.

Runs inside WSL2 q1_md_env (/root/miniforge3/envs/q1_md_env/bin/python).
Outputs clean receptor PDBs + exact-bond-order ligand/ATP SDFs into phase8_cci_manuscript/figures/renders_3d/structures/.
"""
from __future__ import annotations

import json
from pathlib import Path
import mdtraj as md
import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

ROOT = Path("./workspace")
MD_ROOT = ROOT / "phase7_q1_manuscript/phase7b_docking_md_admet/md"
OUT_DIR = ROOT / "phase8_cci_manuscript/figures/renders_3d/structures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROT_NAMES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "ACE", "NME", "CYX",
}


def load_canonical_resseq(wdir: Path, dry_top: md.Topology) -> dict[int, int]:
    raw_res, seen = [], set()
    for ln in (wdir / "protein_raw.pdb").read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  "):
            resn = ln[17:20].strip()
            ch = ln[21]
            rnum = int(ln[22:26].strip())
            if (ch, rnum, resn) not in seen:
                seen.add((ch, rnum, resn))
                raw_res.append((resn, rnum))
    dry_prot = [r for r in dry_top.residues if r.name in PROT_NAMES]
    assert len(dry_prot) == len(raw_res)
    rmap = {r.index: r.resSeq for r in dry_top.residues}
    for dr, (_, rnum) in zip(dry_prot, raw_res):
        rmap[dr.index] = rnum
    return rmap


def write_canonical_pdb(frame: md.Trajectory, atom_indices: list[int], res_map: dict[int, int], out_pdb: Path) -> None:
    sub = frame.atom_slice(atom_indices)
    lines = []
    serial = 1
    xyz_A = sub.xyz[0] * 10.0
    for i, atom in enumerate(sub.topology.atoms):
        res = atom.residue
        rname = res.name
        chain = "A" if (rname in PROT_NAMES or rname in {"MG", "ATP"}) else "L"
        orig_res = frame.topology.atom(atom_indices[i]).residue
        rnum = 536 if rname == "MG" else (535 if rname == "ATP" else res_map[orig_res.index])
        aname = atom.name
        elem = atom.element.symbol.upper() if atom.element is not None else aname[0]
        rec = "ATOM  " if rname in PROT_NAMES else "HETATM"
        afmt = f" {aname:<3s}" if len(aname) <= 3 else f"{aname:<4s}"
        x, y, z = xyz_A[i]
        lines.append(
            f"{rec}{serial:5d} {afmt} {rname:>3s} {chain}{rnum:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
        )
        serial += 1
    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_updated_sdf(template_sdf: Path, coords_A: np.ndarray, out_sdf: Path) -> None:
    mol = Chem.SDMolSupplier(str(template_sdf), removeHs=False)[0]
    assert mol is not None and mol.GetNumAtoms() == len(coords_A), f"Atom count mismatch for {template_sdf}"
    conf = mol.GetConformer()
    for i, (x, y, z) in enumerate(coords_A):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol_noh = Chem.RemoveHs(mol)
    w = Chem.SDWriter(str(out_sdf))
    w.write(mol_noh)
    w.close()


def process_system(tag: str, prefix: str, lig_name: str) -> dict:
    wdir = MD_ROOT / tag
    t = md.load(str(wdir / "prod.dcd"), top=str(wdir / "solvated_init.pdb"))
    mols = t.topology.find_molecules()
    t.image_molecules(inplace=True, anchor_molecules=[max(mols, key=len)])

    solv = {"HOH", "WAT", "NA", "CL"}
    dry_idx = [a.index for r in t.topology.residues if r.name not in solv for a in r.atoms]
    dry = t.atom_slice(dry_idx)
    res_map = load_canonical_resseq(wdir, dry.topology)

    prot_idx = [a.index for r in dry.topology.residues if r.name in PROT_NAMES for a in r.atoms]
    prot_mg_idx = [a.index for r in dry.topology.residues if (r.name in PROT_NAMES or r.name == "MG") for a in r.atoms]
    bb_idx = [a.index for r in dry.topology.residues if r.name in PROT_NAMES for a in r.atoms if a.name in {"N", "CA", "C"}]
    atp_idx = [a.index for r in dry.topology.residues if r.name == "ATP" for a in r.atoms]
    lig_idx = [a.index for r in dry.topology.residues if r.name == "LIG" for a in r.atoms]

    # Superpose all frames on initial production frame backbone
    dry.superpose(dry, frame=0, atom_indices=bb_idx)

    # Pick equilibrium centroid frame in 50-100 ns (frames 500..999) closest to mean ligand heavy coords
    lig_heavy = [i for i in lig_idx if dry.topology.atom(i).element.symbol != "H"]
    mean_xyz = dry.xyz[500:, lig_heavy, :].mean(axis=0)
    dists = np.sqrt(np.mean(np.sum((dry.xyz[500:, lig_heavy, :] - mean_xyz[None, :, :]) ** 2, axis=2), axis=1))
    eq_idx = int(500 + np.argmin(dists))

    # Write equilibrium representative (receptor+MG PDB, ATP SDF if present, ligand SDF)
    write_canonical_pdb(dry[eq_idx], prot_mg_idx, res_map, OUT_DIR / f"{prefix}_eq100ns_rec.pdb")
    write_updated_sdf(wdir / f"{lig_name}_ready.sdf", dry.xyz[eq_idx, lig_idx, :] * 10.0, OUT_DIR / f"{prefix}_eq100ns_lig.sdf")
    if atp_idx:
        write_updated_sdf(wdir / "atp_ready.sdf", dry.xyz[eq_idx, atp_idx, :] * 10.0, OUT_DIR / f"{prefix}_eq100ns_atp.sdf")

    # Write 5-timepoint ensemble (0, 25, 50, 75, 100 ns -> frames 0, 249, 499, 749, 999)
    tp_specs = [("t000", 0), ("t025", 249), ("t050", 499), ("t075", 749), ("t100", dry.n_frames - 1)]
    for tlbl, fidx in tp_specs:
        write_canonical_pdb(dry[fidx], prot_idx, res_map, OUT_DIR / f"{prefix}_{tlbl}_rec.pdb")
        write_updated_sdf(wdir / f"{lig_name}_ready.sdf", dry.xyz[fidx, lig_idx, :] * 10.0, OUT_DIR / f"{prefix}_{tlbl}_lig.sdf")
        if atp_idx:
            write_updated_sdf(wdir / "atp_ready.sdf", dry.xyz[fidx, atp_idx, :] * 10.0, OUT_DIR / f"{prefix}_{tlbl}_atp.sdf")

    return {"tag": tag, "eq_frame_idx": eq_idx, "eq_time_ns": round((eq_idx + 1) * 0.1, 1)}


def main() -> int:
    res = [
        process_system("BCL2_6O0K__Venetoclax", "BCL2_Venetoclax", "Venetoclax"),
        process_system("MEK1_1S9J_MgATP__Trametinib", "MEK1_Trametinib", "Trametinib"),
    ]
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
