# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 7B Step 4: Analyze 100 ns OpenMM Trajectories (RMSD/RMSF/Rg/FEL/H-bonds) + OBC2 MM/GBSA Decomposition.

Runs inside WSL2 q1_md_env (/root/miniforge3/envs/q1_md_env/bin/python).
Outputs under phase7_q1_manuscript/phase7b_docking_md_admet/md/analysis/.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ["PATH"] = "/root/miniforge3/envs/q1_md_env/bin:" + os.environ.get("PATH", "")

import mdtraj as md
import numpy as np
import openmm
from openmm import app, unit
from openmmforcefields.generators import SystemGenerator
from openff.toolkit.topology import Molecule
import pandas as pd

BASE = Path("./workspace/phase7_q1_manuscript/phase7b_docking_md_admet")
MD_DIR = BASE / "md"
ANA_DIR = MD_DIR / "analysis"
ANA_DIR.mkdir(parents=True, exist_ok=True)

KCAL_PER_KJ = 1.0 / 4.184
KBT_310_KCAL = 0.001987204 * 310.0  # ~0.616 kcal/mol


def split_dry_components(top: md.Topology) -> tuple[list[int], list[int], list[int], list[int]]:
    """Identify dry complex atoms, receptor atoms (protein+MG+ATP), ligand heavy atoms, and backbone."""
    solv_names = {"HOH", "WAT", "NA", "CL"}
    prot_names = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
        "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "ACE", "NME", "CYX",
    }
    dry_idx, rec_idx, lig_idx, bb_idx = [], [], [], []
    # Any non-solvent, non-protein, non-(MG/ATP) residue is the docked ligand
    for r in top.residues:
        rname = r.name.strip()
        if rname in solv_names:
            continue
        is_rec = (rname in prot_names) or (rname in {"MG", "ATP"})
        for a in r.atoms:
            dry_idx.append(a.index)
            if is_rec:
                rec_idx.append(a.index)
                if rname in prot_names and a.name in {"N", "CA", "C"}:
                    bb_idx.append(a.index)
            else:
                lig_idx.append(a.index)
    return dry_idx, rec_idx, lig_idx, bb_idx


def create_gb_context(omm_top, off_mols, use_cuda: bool = True):
    ff_cache = str(MD_DIR / "openmm_ff_cache.json")
    sys_gen = SystemGenerator(
        forcefields=["amber/protein.ff14SB.xml", "amber/tip3p_standard.xml", "implicit/obc2.xml"],
        small_molecule_forcefield="openff-2.1.0",
        molecules=off_mols,
        cache=ff_cache,
        forcefield_kwargs={"constraints": None, "removeCMMotion": False},
        nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff},
    )
    system = sys_gen.create_system(omm_top, molecules=off_mols)
    # Tag force groups: 0=bonded, 1=Nonbonded, 2=GBSAOBCForce
    groups = {}
    for idx, f in enumerate(system.getForces()):
        nm = type(f).__name__
        if "NonbondedForce" in nm:
            f.setForceGroup(1)
            groups["nb"] = 1
        elif "GBSAOBCForce" in nm or "CustomGBForce" in nm:
            f.setForceGroup(2)
            groups["gb"] = 2
        else:
            f.setForceGroup(0)
    integrator = openmm.VerletIntegrator(0.001)
    plat_name = "CUDA" if use_cuda else "CPU"
    plat = openmm.Platform.getPlatformByName(plat_name)
    ctx = openmm.Context(system, integrator, plat)
    return ctx, system


def build_sub_topology(dry_top: md.Topology, atom_indices: list[int]) -> tuple[app.Topology, np.ndarray]:
    sub = dry_top.subset(atom_indices)
    # Write a clean temporary PDB or construct directly via mdtraj -> openmm
    return sub.to_openmm(), np.array(atom_indices, dtype=int)


def load_tag_off_mols(tag: str, wdir: Path) -> tuple[list[Molecule], list[Molecule], list[Molecule]]:
    off_rec, off_lig = [], []
    atp_sdf = wdir / "atp_ready.sdf"
    if atp_sdf.is_file():
        m_atp = Molecule.from_file(str(atp_sdf), allow_undefined_stereo=True)
        m_atp.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")
        off_rec.append(m_atp)
    parts = tag.split("__")
    if len(parts) == 2 and parts[1] != "Apo":
        lig_sdf = wdir / f"{parts[1]}_ready.sdf"
        if lig_sdf.is_file():
            m_lig = Molecule.from_file(str(lig_sdf), allow_undefined_stereo=True)
            m_lig.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")
            off_lig.append(m_lig)
    return off_rec + off_lig, off_rec, off_lig


def load_canonical_resseq_map(wdir: Path, dry_top: md.Topology) -> dict[int, int]:
    """Map dry.topology residue indices back to original crystal resSeq from protein_raw.pdb."""
    raw_pdb = wdir / "protein_raw.pdb"
    raw_res = []
    seen = set()
    for ln in raw_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  "):
            resn = ln[17:20].strip()
            ch = ln[21]
            rnum = int(ln[22:26].strip())
            key = (ch, rnum, resn)
            if key not in seen:
                seen.add(key)
                raw_res.append((resn, rnum))

    prot_names = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
        "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "ACE", "NME", "CYX",
    }
    dry_prot = [r for r in dry_top.residues if r.name in prot_names]
    assert len(dry_prot) == len(raw_res), f"Protein residue count mismatch: {len(dry_prot)} vs {len(raw_res)}"

    his_eq = {"HIS", "HID", "HIE", "HIP"}
    cys_eq = {"CYS", "CYX"}
    rmap = {r.index: r.resSeq for r in dry_top.residues}
    for dr, (raw_name, raw_num) in zip(dry_prot, raw_res):
        ok = (dr.name == raw_name) or (dr.name in his_eq and raw_name in his_eq) or (dr.name in cys_eq and raw_name in cys_eq)
        assert ok, f"Residue mismatch {dr.name} vs {raw_name} at {raw_num}"
        rmap[dr.index] = raw_num
    return rmap


def analyze_one_system(wdir: Path) -> dict:
    done = json.loads((wdir / "MD_DONE.json").read_text(encoding="utf-8"))
    tag = done["tag"]
    print(f"[ANALYZE] Loading trajectory {tag}...", flush=True)
    t = md.load(str(wdir / "prod.dcd"), top=str(wdir / "solvated_init.pdb"))
    dry_idx, rec_idx, lig_idx, bb_idx = split_dry_components(t.topology)
    # Re-image molecules anchored on largest molecule (protein chain) so PBC never breaks complex
    mols = t.topology.find_molecules()
    largest_mol = max(mols, key=len)
    t.image_molecules(inplace=True, anchor_molecules=[largest_mol])

    dry = t.atom_slice(dry_idx)
    res_map = load_canonical_resseq_map(wdir, dry.topology)
    d_dry, d_rec, d_lig, d_bb = split_dry_components(dry.topology)
    has_lig = len(d_lig) > 0

    # Align on protein backbone relative to equilibrated frame 0
    dry.superpose(dry, frame=0, atom_indices=d_bb)
    bb_rmsd_A = md.rmsd(dry, dry, frame=0, atom_indices=d_bb) * 10.0
    rg_nm = md.compute_rg(dry.atom_slice(d_rec))
    sasa_complex_nm2 = md.shrake_rupley(dry, mode="residue").sum(axis=1)

    if has_lig:
        d_lig_heavy = [i for i in d_lig if dry.topology.atom(i).element.symbol != "H"]
        # Ligand RMSD without additional fitting (measured directly in protein-aligned frame!)
        xyz_l = dry.xyz[:, d_lig_heavy, :] * 10.0  # A
        lig_rmsd_A = np.sqrt(np.mean(np.sum((xyz_l - xyz_l[0:1]) ** 2, axis=2), axis=1))
    else:
        lig_rmsd_A = np.full(dry.n_frames, np.nan)

    # Protein CA RMSF over second half (50-100 ns -> frames[n//2:])
    ca_idx = [i for i in d_rec if dry.topology.atom(i).name == "CA"]
    eq_start = max(0, dry.n_frames // 2)
    rmsf_A = md.rmsf(dry[eq_start:], dry[eq_start:], frame=0, atom_indices=ca_idx) * 10.0
    ca_res = [(res_map[dry.topology.atom(i).residue.index], dry.topology.atom(i).residue.name) for i in ca_idx]
    pd.DataFrame({
        "resSeq": [x[0] for x in ca_res],
        "resName": [x[1] for x in ca_res],
        "rmsf_A": rmsf_A,
    }).to_csv(ANA_DIR / f"rmsf_{tag}.tsv", sep="\t", index=False)

    # Time series save
    time_ns = np.linspace(0.0, float(done["n_prod_ns"]), dry.n_frames + 1)[1:]
    ts_df = pd.DataFrame({
        "time_ns": time_ns,
        "backbone_rmsd_A": bb_rmsd_A,
        "ligand_rmsd_A": lig_rmsd_A,
        "protein_rg_nm": rg_nm,
        "sasa_nm2": sasa_complex_nm2,
    })
    ts_df.to_csv(ANA_DIR / f"timeseries_{tag}.tsv", sep="\t", index=False)

    # Protein-ligand H-bond occupancy (eq frames, D-H...A <= 3.5 A & angle >= 120 deg)
    hb_top_pairs = []
    if has_lig:
        hbonds = md.baker_hubbard(dry[eq_start:], freq=0.05, periodic=False)
        lig_set = set(d_lig)
        rec_set = set(d_rec)
        # Recompute exact frequencies across all equilibrated frames for cross-interface H-bonds
        for d_i, h_i, a_i in hbonds:
            cross = ((d_i in lig_set and a_i in rec_set) or (a_i in lig_set and d_i in rec_set))
            if cross:
                dist = md.compute_distances(dry[eq_start:], [[d_i, a_i]], periodic=False)[:, 0] * 10.0
                ang = md.compute_angles(dry[eq_start:], [[d_i, h_i, a_i]], periodic=False)[:, 0] * 180.0 / math.pi
                occ = float(np.mean((dist <= 3.5) & (ang >= 120.0)))
                if occ >= 0.05:
                    ra = dry.topology.atom(d_i if d_i in rec_set else a_i).residue
                    rlabel = f"{ra.name}{res_map[ra.index]}"
                    hb_top_pairs.append({"residue": rlabel, "occupancy": round(occ, 3)})
        # Keep max occupancy per canonical residue
        by_res_hb = {}
        for x in hb_top_pairs:
            if x["residue"] not in by_res_hb or x["occupancy"] > by_res_hb[x["residue"]]["occupancy"]:
                by_res_hb[x["residue"]] = x
        hb_top_pairs = sorted(by_res_hb.values(), key=lambda x: -x["occupancy"])

    # MM/GBSA over equilibrated last 50% (max 125 frames evenly strided for clean precision & speed)
    mmgbsa_res = {"dG_total_kcal": float("nan"), "dE_nb_kcal": float("nan"), "dG_gb_kcal": float("nan"), "dG_sa_kcal": float("nan")}
    hotspot_rows = []
    if has_lig:
        off_mols, off_rec, off_lig_only = load_tag_off_mols(tag, wdir)
        eq_frames = dry[eq_start:]
        stride = max(1, eq_frames.n_frames // 125)
        sub_eq = eq_frames[::stride]
        sub_rec_traj = sub_eq.atom_slice(d_rec)
        sub_lig_traj = sub_eq.atom_slice(d_lig)

        dry_pdb_init = app.PDBFile(str(wdir / "dry_init.pdb"))
        mod_c = app.Modeller(dry_pdb_init.topology, dry_pdb_init.positions)
        mod_r = app.Modeller(dry_pdb_init.topology, dry_pdb_init.positions)
        mod_r.delete([r for r in mod_r.topology.residues() if r.name == "LIG"])
        mod_l = app.Modeller(dry_pdb_init.topology, dry_pdb_init.positions)
        mod_l.delete([r for r in mod_l.topology.residues() if r.name != "LIG"])

        ctx_c, _ = create_gb_context(mod_c.topology, off_mols)
        ctx_r, _ = create_gb_context(mod_r.topology, off_rec)
        ctx_l, _ = create_gb_context(mod_l.topology, off_lig_only)

        assert ctx_c.getSystem().getNumParticles() == sub_eq.n_atoms, "Complex particle mismatch"
        assert ctx_r.getSystem().getNumParticles() == sub_rec_traj.n_atoms, "Receptor particle mismatch"
        assert ctx_l.getSystem().getNumParticles() == sub_lig_traj.n_atoms, "Ligand particle mismatch"

        sasa_c = md.shrake_rupley(sub_eq, mode="residue").sum(axis=1) * 100.0  # A^2
        sasa_r = md.shrake_rupley(sub_rec_traj, mode="residue").sum(axis=1) * 100.0
        sasa_l = md.shrake_rupley(sub_lig_traj, mode="residue").sum(axis=1) * 100.0
        d_sasa_A2 = sasa_c - (sasa_r + sasa_l)
        dG_sa_arr = 0.0072 * d_sasa_A2

        dE_nb_arr, dG_gb_arr = [], []
        for fi in range(sub_eq.n_frames):
            ctx_c.setPositions(sub_eq.xyz[fi] * unit.nanometer)
            ctx_r.setPositions(sub_rec_traj.xyz[fi] * unit.nanometer)
            ctx_l.setPositions(sub_lig_traj.xyz[fi] * unit.nanometer)

            ec_nb = ctx_c.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            er_nb = ctx_r.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            el_nb = ctx_l.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)

            ec_gb = ctx_c.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            er_gb = ctx_r.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            el_gb = ctx_l.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)

            dE_nb_arr.append((ec_nb - er_nb - el_nb) * KCAL_PER_KJ)
            dG_gb_arr.append((ec_gb - er_gb - el_gb) * KCAL_PER_KJ)

        dE_nb_arr = np.array(dE_nb_arr)
        dG_gb_arr = np.array(dG_gb_arr)
        dG_tot_arr = dE_nb_arr + dG_gb_arr + dG_sa_arr
        mmgbsa_res = {
            "dG_total_kcal": round(float(np.mean(dG_tot_arr)), 2),
            "dG_total_sd": round(float(np.std(dG_tot_arr)), 2),
            "dE_nb_kcal": round(float(np.mean(dE_nb_arr)), 2),
            "dG_gb_kcal": round(float(np.mean(dG_gb_arr)), 2),
            "dG_sa_kcal": round(float(np.mean(dG_sa_arr)), 2),
        }

        # Per-residue direct gas-phase (Coulomb + LJ) + SASA burial decomposition via System NonbondedForce parameters
        # Identify residues with min heavy distance < 5.5 A in sub_eq
        nb_force = None
        for f in ctx_c.getSystem().getForces():
            if "NonbondedForce" in type(f).__name__:
                nb_force = f
                break
        if nb_force is not None:
            q_arr = np.zeros(dry.n_atoms)
            sig_arr = np.zeros(dry.n_atoms)
            eps_arr = np.zeros(dry.n_atoms)
            for ai in range(dry.n_atoms):
                q, sig, eps = nb_force.getParticleParameters(ai)
                q_arr[ai] = q.value_in_unit(unit.elementary_charge)
                sig_arr[ai] = sig.value_in_unit(unit.nanometer)
                eps_arr[ai] = eps.value_in_unit(unit.kilojoules_per_mole)

            lig_arr = np.array(d_lig, dtype=int)
            d_rec_set = set(d_rec)
            res_list = [r for r in dry.topology.residues if any(a.index in d_rec_set for a in r.atoms)]
            sub_hs = sub_eq[::5]  # 25 frames for residue hotspot breakdown
            sub_hs_rec = sub_hs.atom_slice(d_rec)
            res_sasa_c = md.shrake_rupley(sub_hs, mode="residue") * 100.0
            res_sasa_r = md.shrake_rupley(sub_hs_rec, mode="residue") * 100.0
            ONE_4PI_EPS0 = 138.935458  # kJ*nm / (mol*e^2)
            for rec_k, res in enumerate(res_list):
                ratoms = np.array([a.index for a in res.atoms], dtype=int)
                # Fast vectorized distance over sub_hs
                dmat = np.linalg.norm(
                    sub_hs.xyz[:, ratoms, None, :] - sub_hs.xyz[:, None, lig_arr, :], axis=-1
                )  # (T, nr, nl) in nm
                if float(dmat.min()) > 0.55:
                    continue
                # Vectorized Coulomb + LJ over frames
                q_prod = q_arr[ratoms][:, None] * q_arr[lig_arr][None, :]
                sig_ij = 0.5 * (sig_arr[ratoms][:, None] + sig_arr[lig_arr][None, :])
                eps_ij = np.sqrt(eps_arr[ratoms][:, None] * eps_arr[lig_arr][None, :])
                d_safe = np.maximum(dmat, 0.05)
                e_coul = np.sum(ONE_4PI_EPS0 * q_prod[None, :, :] / d_safe, axis=(1, 2))
                sr6 = (sig_ij[None, :, :] / d_safe) ** 6
                e_lj = np.sum(4.0 * eps_ij[None, :, :] * (sr6 ** 2 - sr6), axis=(1, 2))
                d_sa_r = 0.0072 * (res_sasa_c[:, res.index] - res_sasa_r[:, rec_k])
                e_tot = (e_coul + e_lj) * KCAL_PER_KJ + d_sa_r
                canon_num = res_map[res.index]
                hotspot_rows.append({
                    "system": tag,
                    "residue": f"{res.name}{canon_num}",
                    "resSeq": canon_num,
                    "mean_elec_kcal": round(float(np.mean(e_coul) * KCAL_PER_KJ), 2),
                    "mean_vdw_kcal": round(float(np.mean(e_lj) * KCAL_PER_KJ), 2),
                    "mean_sa_kcal": round(float(np.mean(d_sa_r)), 2),
                    "mean_direct_plus_sa_kcal": round(float(np.mean(e_tot)), 2),
                })

    return {
        "tag": tag,
        "n_frames": int(dry.n_frames),
        "n_prod_ns": float(done["n_prod_ns"]),
        "throughput_ns_per_day": float(done["throughput_ns_per_day"]),
        "eq_backbone_rmsd_mean_A": round(float(np.mean(bb_rmsd_A[eq_start:])), 2),
        "eq_backbone_rmsd_sd_A": round(float(np.std(bb_rmsd_A[eq_start:])), 2),
        "eq_ligand_rmsd_mean_A": round(float(np.mean(lig_rmsd_A[eq_start:])), 2) if has_lig else float("nan"),
        "eq_ligand_rmsd_sd_A": round(float(np.std(lig_rmsd_A[eq_start:])), 2) if has_lig else float("nan"),
        "eq_rg_mean_nm": round(float(np.mean(rg_nm[eq_start:])), 3),
        "top_hbond_residues": "; ".join(f"{x['residue']}({x['occupancy']:.0%})" for x in hb_top_pairs[:5]) or ("Apo" if not has_lig else "None>=5%"),
        **mmgbsa_res,
    }, hotspot_rows


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-dir", default="")
    args = ap.parse_args()

    md_sums = []
    all_hotspots = []
    if args.only_dir:
        s, hs = analyze_one_system(MD_DIR / args.only_dir)
        md_sums.append(s)
        all_hotspots.extend(hs)
    else:
        for done_p in sorted(MD_DIR.glob("*/MD_DONE.json")):
            wdir = done_p.parent
            if wdir.name.endswith(("_1ns", "_0ns")):
                continue
            s, hs = analyze_one_system(wdir)
            md_sums.append(s)
            all_hotspots.extend(hs)
        # Fallback: if only 1ns pilot exists, analyze pilots so script works in both modes
        if not md_sums:
            for done_p in sorted(MD_DIR.glob("*_1ns/MD_DONE.json")):
                s, hs = analyze_one_system(done_p.parent)
                md_sums.append(s)
                all_hotspots.extend(hs)

    sdf = pd.DataFrame(md_sums)
    sdf.to_csv(ANA_DIR / "md_and_mmgbsa_summary.tsv", sep="\t", index=False)
    hdf = pd.DataFrame(all_hotspots)
    if len(hdf):
        hdf = hdf.sort_values(["system", "mean_direct_plus_sa_kcal"])
    hdf.to_csv(ANA_DIR / "mmgbsa_per_residue_hotspots.tsv", sep="\t", index=False)
    print(sdf.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
