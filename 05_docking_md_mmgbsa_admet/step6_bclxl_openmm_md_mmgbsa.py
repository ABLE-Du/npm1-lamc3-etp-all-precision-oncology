# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 8 Extension 2B: Explicit-Solvent CUDA OpenMM 8.4 Holo-MD (2 x 100 ns) & OBC2 MM/GBSA on BCL-XL (Navitoclax vs. Venetoclax).

Identical physics to Phase 7B:
- amber/protein.ff14SB.xml + amber/tip3p_standard.xml + openff-2.1.0 (Sage) with openff-gnn-am1bcc-1.0.0.pt NAGL charges
- Rhombic dodecahedron box, 1.0 nm padding, 0.15 M NaCl, 4 fs timestep with 3.0 amu HMR, 310 K, 1 bar NPT
- Equilibration: 250 ps NVT (k=1000) + 250 ps NPT (k=100) + 250 ps unrestrained NPT
- Production: 100 ns (25,000,000 steps; 1,000 frames @ 100 ps) + 50-100 ns MDTraj & 125-frame OBC2 MM/GBSA + per-residue hotspots.

Runs inside WSL2 q1_md_env (/root/miniforge3/envs/q1_md_env/bin/python).
"""
from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path
import time

os.environ["PATH"] = "/root/miniforge3/envs/q1_md_env/bin:" + os.environ.get("PATH", "")

import mdtraj as md
import numpy as np
import openmm
from openmm import app, unit
from openmmforcefields.generators import SystemGenerator
from openff.toolkit.topology import Molecule
import pandas as pd
from pdbfixer import PDBFixer
from rdkit import Chem

EXT = Path("./workspace/phase8_cci_manuscript/extensions/bcl2_family_selectivity")
DOCK_DIR = EXT / "docking"
REC_DIR = DOCK_DIR / "receptors"
POSE_DIR = DOCK_DIR / "poses"
MD_DIR = EXT / "md"
TAB_DIR = EXT / "tables"
for d in (MD_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

KCAL_PER_KJ = 1.0 / 4.184


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fix_protein_chain(raw_pdb: Path, out_pdb: Path) -> None:
    fixer = PDBFixer(filename=str(raw_pdb))
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    with out_pdb.open("w", encoding="utf-8") as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)


def prepare_ligand_off(pose_sdf: Path, work_dir: Path, lig_name: str) -> Molecule:
    rdm = Chem.SDMolSupplier(str(pose_sdf), removeHs=False)[0]
    assert rdm is not None, f"Failed loading {pose_sdf}"
    rdm_h = Chem.AddHs(rdm, addCoords=True)
    out_sdf = work_dir / f"{lig_name}_ready.sdf"
    w = Chem.SDWriter(str(out_sdf))
    w.write(rdm_h)
    w.close()
    off_mol = Molecule.from_file(str(out_sdf), allow_undefined_stereo=True)
    off_mol.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")
    return off_mol


def run_complex_md(job: dict, n_prod_ns: float, overwrite: bool = False) -> dict:
    tag = job["tag"]
    wdir = MD_DIR / f"{tag}_{int(n_prod_ns)}ns" if n_prod_ns < 5 else MD_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    done_json = wdir / "MD_DONE.json"
    if done_json.is_file() and not overwrite:
        print(f"[SKIP MD] {tag} already completed -> {done_json}", flush=True)
        return json.loads(done_json.read_text(encoding="utf-8"))

    print(f"\n[{utc()}] === Building BCL-XL System: {tag} ({n_prod_ns} ns) ===", flush=True)
    prot_lines = [ln for ln in Path(job["rec_pdb"]).read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("ATOM  ")]
    prot_raw = wdir / "protein_raw.pdb"
    prot_fixed = wdir / "protein_fixed.pdb"
    prot_raw.write_text("\n".join(prot_lines) + "\nEND\n", encoding="utf-8")
    fix_protein_chain(prot_raw, prot_fixed)

    pdb_prot = app.PDBFile(str(prot_fixed))
    modeller = app.Modeller(pdb_prot.topology, pdb_prot.positions)

    off_lig = prepare_ligand_off(Path(job["pose_sdf"]), wdir, job["lig_name"])
    off_mols = [off_lig]
    ltop = off_lig.to_topology().to_openmm()
    for r in ltop.residues():
        r.name = "LIG"
    modeller.add(ltop, off_lig.conformers[0].to_openmm())

    dry_pdb = wdir / "dry_init.pdb"
    with dry_pdb.open("w", encoding="utf-8") as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f, keepIds=False)

    ff_cache = str(MD_DIR / "openmm_ff_cache.json")
    sys_gen = SystemGenerator(
        forcefields=["amber/protein.ff14SB.xml", "amber/tip3p_standard.xml"],
        small_molecule_forcefield="openff-2.1.0",
        molecules=off_mols,
        cache=ff_cache,
        forcefield_kwargs={
            "constraints": app.HBonds,
            "rigidWater": True,
            "hydrogenMass": 3.0 * unit.amu,
            "removeCMMotion": True,
        },
        periodic_forcefield_kwargs={
            "nonbondedMethod": app.PME,
            "nonbondedCutoff": 1.0 * unit.nanometer,
        },
    )

    modeller.addSolvent(
        sys_gen.forcefield,
        model="tip3p",
        boxShape="dodecahedron",
        padding=1.0 * unit.nanometer,
        ionicStrength=0.15 * unit.molar,
        neutralize=True,
    )
    print(f"  Solvated system atoms: {modeller.topology.getNumAtoms()}", flush=True)

    solv_pdb = wdir / "solvated_init.pdb"
    with solv_pdb.open("w", encoding="utf-8") as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f, keepIds=False)

    system = sys_gen.create_system(modeller.topology, molecules=off_mols)

    restraint = openmm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    restraint.addGlobalParameter("k", 1000.0 * unit.kilojoules_per_mole / unit.nanometer ** 2)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")
    for atom in modeller.topology.atoms():
        if atom.residue.name not in ("HOH", "NA", "CL") and atom.element is not None and atom.element.symbol != "H":
            pos = modeller.positions[atom.index].value_in_unit(unit.nanometer)
            restraint.addParticle(atom.index, pos)
    r_idx = system.addForce(restraint)

    integrator = openmm.LangevinMiddleIntegrator(310.0 * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picosecond)
    platform = openmm.Platform.getPlatformByName("CUDA")
    props = {"Precision": "mixed"}
    sim = app.Simulation(modeller.topology, system, integrator, platform, props)
    sim.context.setPositions(modeller.positions)

    print("  Minimizing energy...", flush=True)
    sim.minimizeEnergy(tolerance=10.0 * unit.kilojoules_per_mole / unit.nanometer, maxIterations=2000)

    sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin, 20261215)
    sim.step(62500)  # 250 ps NVT

    barostat = openmm.MonteCarloBarostat(1.0 * unit.bar, 310.0 * unit.kelvin, 25)
    system.addForce(barostat)
    sim.context.reinitialize(preserveState=True)
    sim.context.setParameter("k", 100.0 * unit.kilojoules_per_mole / unit.nanometer ** 2)
    sim.step(62500)
    sim.context.setParameter("k", 0.0)
    sim.step(62500)

    system.removeForce(r_idx)
    sim.context.reinitialize(preserveState=True)

    n_steps = int(round(n_prod_ns * 1e6 / 4.0))
    report_interval = 25000 if n_prod_ns >= 10 else 2500
    dcd_path = wdir / "prod.dcd"
    log_csv = wdir / "prod_state.csv"
    chk_path = wdir / "prod.chk"
    sim.reporters.append(app.DCDReporter(str(dcd_path), report_interval))
    sim.reporters.append(app.StateDataReporter(
        str(log_csv), report_interval,
        step=True, time=True, potentialEnergy=True, kineticEnergy=True,
        temperature=True, volume=True, density=True, speed=True, separator="\t"
    ))
    sim.reporters.append(app.CheckpointReporter(str(chk_path), 250000))

    print(f"  Running {n_prod_ns} ns CUDA production ({n_steps} steps)...", flush=True)
    t0 = time.monotonic()
    sim.step(n_steps)
    dt = time.monotonic() - t0
    ns_per_day = n_prod_ns / (dt / 86400.0)
    final_pdb = wdir / "prod_final.pdb"
    state = sim.context.getState(getPositions=True)
    with final_pdb.open("w", encoding="utf-8") as f:
        app.PDBFile.writeFile(modeller.topology, state.getPositions(), f, keepIds=False)

    res = {
        "status": "PASS_MD_COMPLETED",
        "tag": tag,
        "n_prod_ns": n_prod_ns,
        "n_atoms": modeller.topology.getNumAtoms(),
        "wall_seconds": round(dt, 2),
        "throughput_ns_per_day": round(ns_per_day, 1),
        "solvated_pdb": str(solv_pdb),
        "prod_dcd": str(dcd_path),
        "prod_csv": str(log_csv),
        "completed_utc": utc(),
    }
    done_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [{utc()}] DONE {tag}: {dt:.1f}s ({ns_per_day:.1f} ns/day)", flush=True)
    return res


def split_dry_components(top: md.Topology) -> tuple[list[int], list[int], list[int], list[int]]:
    solv_names = {"HOH", "WAT", "NA", "CL"}
    prot_names = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
        "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "ACE", "NME", "CYX",
    }
    dry_idx, rec_idx, lig_idx, bb_idx = [], [], [], []
    for r in top.residues:
        rname = r.name.strip()
        if rname in solv_names:
            continue
        is_rec = rname in prot_names
        for a in r.atoms:
            dry_idx.append(a.index)
            if is_rec:
                rec_idx.append(a.index)
                if a.name in {"N", "CA", "C"}:
                    bb_idx.append(a.index)
            else:
                lig_idx.append(a.index)
    return dry_idx, rec_idx, lig_idx, bb_idx


def create_gb_context(omm_top, off_mols):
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
    for f in system.getForces():
        nm = type(f).__name__
        if "NonbondedForce" in nm:
            f.setForceGroup(1)
        elif "GBSAOBCForce" in nm or "CustomGBForce" in nm:
            f.setForceGroup(2)
        else:
            f.setForceGroup(0)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"))
    return ctx


def load_canonical_resseq_map(wdir: Path, dry_top: md.Topology) -> dict[int, int]:
    raw_res, seen = [], set()
    for ln in (wdir / "protein_raw.pdb").read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  "):
            resn, ch, rnum = ln[17:20].strip(), ln[21], int(ln[22:26].strip())
            if (ch, rnum, resn) not in seen:
                seen.add((ch, rnum, resn))
                raw_res.append((resn, rnum))
    prot_names = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
        "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "ACE", "NME", "CYX",
    }
    dry_prot = [r for r in dry_top.residues if r.name in prot_names]
    assert len(dry_prot) == len(raw_res), f"Count mismatch {len(dry_prot)} vs {len(raw_res)}"
    rmap = {r.index: r.resSeq for r in dry_top.residues}
    for dr, (_, raw_num) in zip(dry_prot, raw_res):
        rmap[dr.index] = raw_num
    return rmap


def analyze_one_system(wdir: Path) -> tuple[dict, list[dict]]:
    done = json.loads((wdir / "MD_DONE.json").read_text(encoding="utf-8"))
    tag = done["tag"]
    lig_name = tag.split("__")[1]
    print(f"[ANALYZE] {tag} ...", flush=True)

    t = md.load(str(wdir / "prod.dcd"), top=str(wdir / "solvated_init.pdb"))
    dry_idx, _, _, _ = split_dry_components(t.topology)
    largest_mol = max(t.topology.find_molecules(), key=len)
    t.image_molecules(inplace=True, anchor_molecules=[largest_mol])

    dry = t.atom_slice(dry_idx)
    res_map = load_canonical_resseq_map(wdir, dry.topology)
    _, d_rec, d_lig, d_bb = split_dry_components(dry.topology)

    dry.superpose(dry, frame=0, atom_indices=d_bb)
    bb_rmsd_A = md.rmsd(dry, dry, frame=0, atom_indices=d_bb) * 10.0
    rg_nm = md.compute_rg(dry.atom_slice(d_rec))
    sasa_nm2 = md.shrake_rupley(dry, mode="residue").sum(axis=1)

    d_lig_heavy = [i for i in d_lig if dry.topology.atom(i).element.symbol != "H"]
    xyz_l = dry.xyz[:, d_lig_heavy, :] * 10.0
    lig_rmsd_A = np.sqrt(np.mean(np.sum((xyz_l - xyz_l[0:1]) ** 2, axis=2), axis=1))

    eq_start = max(0, dry.n_frames // 2)
    ca_idx = [i for i in d_rec if dry.topology.atom(i).name == "CA"]
    rmsf_A = md.rmsf(dry[eq_start:], dry[eq_start:], frame=0, atom_indices=ca_idx) * 10.0
    pd.DataFrame({
        "resSeq": [res_map[dry.topology.atom(i).residue.index] for i in ca_idx],
        "resName": [dry.topology.atom(i).residue.name for i in ca_idx],
        "rmsf_A": rmsf_A,
    }).to_csv(TAB_DIR / f"rmsf_{tag}.tsv", sep="\t", index=False)

    time_ns = np.linspace(0.0, float(done["n_prod_ns"]), dry.n_frames + 1)[1:]
    pd.DataFrame({
        "time_ns": time_ns,
        "backbone_rmsd_A": bb_rmsd_A,
        "ligand_rmsd_A": lig_rmsd_A,
        "protein_rg_nm": rg_nm,
        "sasa_nm2": sasa_nm2,
    }).to_csv(TAB_DIR / f"timeseries_{tag}.tsv", sep="\t", index=False)

    hbonds = md.baker_hubbard(dry[eq_start:], freq=0.05, periodic=False)
    lig_set, rec_set = set(d_lig), set(d_rec)
    by_res_hb = {}
    for d_i, h_i, a_i in hbonds:
        if (d_i in lig_set and a_i in rec_set) or (a_i in lig_set and d_i in rec_set):
            dist = md.compute_distances(dry[eq_start:], [[d_i, a_i]], periodic=False)[:, 0] * 10.0
            ang = md.compute_angles(dry[eq_start:], [[d_i, h_i, a_i]], periodic=False)[:, 0] * 180.0 / math.pi
            occ = float(np.mean((dist <= 3.5) & (ang >= 120.0)))
            if occ >= 0.05:
                ra = dry.topology.atom(d_i if d_i in rec_set else a_i).residue
                rlbl = f"{ra.name}{res_map[ra.index]}"
                if rlbl not in by_res_hb or occ > by_res_hb[rlbl]["occupancy"]:
                    by_res_hb[rlbl] = {"residue": rlbl, "occupancy": round(occ, 3)}
    hb_top = sorted(by_res_hb.values(), key=lambda x: -x["occupancy"])

    off_lig = Molecule.from_file(str(wdir / f"{lig_name}_ready.sdf"), allow_undefined_stereo=True)
    off_lig.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")

    eq_frames = dry[eq_start:]
    stride = max(1, eq_frames.n_frames // 125)
    sub_eq = eq_frames[::stride]
    sub_rec = sub_eq.atom_slice(d_rec)
    sub_lig = sub_eq.atom_slice(d_lig)

    dry_init = app.PDBFile(str(wdir / "dry_init.pdb"))
    mod_c = app.Modeller(dry_init.topology, dry_init.positions)
    mod_r = app.Modeller(dry_init.topology, dry_init.positions)
    mod_r.delete([r for r in mod_r.topology.residues() if r.name == "LIG"])
    mod_l = app.Modeller(dry_init.topology, dry_init.positions)
    mod_l.delete([r for r in mod_l.topology.residues() if r.name != "LIG"])

    ctx_c = create_gb_context(mod_c.topology, [off_lig])
    ctx_r = create_gb_context(mod_r.topology, [])
    ctx_l = create_gb_context(mod_l.topology, [off_lig])

    d_sasa_A2 = (md.shrake_rupley(sub_eq, mode="residue").sum(axis=1)
                 - md.shrake_rupley(sub_rec, mode="residue").sum(axis=1)
                 - md.shrake_rupley(sub_lig, mode="residue").sum(axis=1)) * 100.0
    dG_sa_arr = 0.0072 * d_sasa_A2

    dE_nb_arr, dG_gb_arr = [], []
    for fi in range(sub_eq.n_frames):
        ctx_c.setPositions(sub_eq.xyz[fi] * unit.nanometer)
        ctx_r.setPositions(sub_rec.xyz[fi] * unit.nanometer)
        ctx_l.setPositions(sub_lig.xyz[fi] * unit.nanometer)
        ec_nb = ctx_c.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        er_nb = ctx_r.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        el_nb = ctx_l.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        ec_gb = ctx_c.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        er_gb = ctx_r.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        el_gb = ctx_l.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        dE_nb_arr.append((ec_nb - er_nb - el_nb) * KCAL_PER_KJ)
        dG_gb_arr.append((ec_gb - er_gb - el_gb) * KCAL_PER_KJ)

    dE_nb_arr, dG_gb_arr = np.array(dE_nb_arr), np.array(dG_gb_arr)
    dG_tot_arr = dE_nb_arr + dG_gb_arr + dG_sa_arr

    # Per-residue direct + SASA decomposition
    nb_force = next(f for f in ctx_c.getSystem().getForces() if "NonbondedForce" in type(f).__name__)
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
    sub_hs = sub_eq[::5]
    sub_hs_rec = sub_hs.atom_slice(d_rec)
    res_sasa_c = md.shrake_rupley(sub_hs, mode="residue") * 100.0
    res_sasa_r = md.shrake_rupley(sub_hs_rec, mode="residue") * 100.0
    hotspot_rows = []
    for rec_k, res in enumerate(res_list):
        ratoms = np.array([a.index for a in res.atoms], dtype=int)
        dmat = np.linalg.norm(sub_hs.xyz[:, ratoms, None, :] - sub_hs.xyz[:, None, lig_arr, :], axis=-1)
        if float(dmat.min()) > 0.55:
            continue
        q_prod = q_arr[ratoms][:, None] * q_arr[lig_arr][None, :]
        sig_ij = 0.5 * (sig_arr[ratoms][:, None] + sig_arr[lig_arr][None, :])
        eps_ij = np.sqrt(eps_arr[ratoms][:, None] * eps_arr[lig_arr][None, :])
        d_safe = np.maximum(dmat, 0.05)
        e_coul = np.sum(138.935458 * q_prod[None, :, :] / d_safe, axis=(1, 2))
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
        "eq_ligand_rmsd_mean_A": round(float(np.mean(lig_rmsd_A[eq_start:])), 2),
        "eq_ligand_rmsd_sd_A": round(float(np.std(lig_rmsd_A[eq_start:])), 2),
        "eq_rg_mean_nm": round(float(np.mean(rg_nm[eq_start:])), 3),
        "top_hbond_residues": "; ".join(f"{x['residue']}({x['occupancy']:.0%})" for x in hb_top[:5]) or "None>=5%",
        "dG_total_kcal": round(float(np.mean(dG_tot_arr)), 2),
        "dG_total_sd": round(float(np.std(dG_tot_arr)), 2),
        "dE_nb_kcal": round(float(np.mean(dE_nb_arr)), 2),
        "dG_gb_kcal": round(float(np.mean(dG_gb_arr)), 2),
        "dG_sa_kcal": round(float(np.mean(dG_sa_arr)), 2),
    }, hotspot_rows


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "production"], required=True)
    args = ap.parse_args()

    redock = json.loads((DOCK_DIR / "bcl_family_redocking_validation.json").read_text(encoding="utf-8"))
    bclxl_tag = "BCLXL_4QNQ" if redock["BCLXL_4QNQ__Navitoclax"]["pass_mode1_lt_2A"] else "BCLXL_2YXJ"
    n_ns = 1.0 if args.mode == "pilot" else 100.0

    jobs = [
        {
            "tag": f"{bclxl_tag}__Navitoclax",
            "rec_pdb": str(REC_DIR / f"{bclxl_tag}_raw.pdb"),
            "pose_sdf": str(POSE_DIR / f"{bclxl_tag}__Navitoclax_top1.sdf"),
            "lig_name": "Navitoclax",
        },
        {
            "tag": f"{bclxl_tag}__Venetoclax",
            "rec_pdb": str(REC_DIR / f"{bclxl_tag}_raw.pdb"),
            "pose_sdf": str(POSE_DIR / f"{bclxl_tag}__Venetoclax_top1.sdf"),
            "lig_name": "Venetoclax",
        },
    ]

    md_done = []
    for j in jobs:
        md_done.append(run_complex_md(j, n_ns))

    if args.mode == "production":
        sums, hs_all = [], []
        for j in jobs:
            s, hs = analyze_one_system(MD_DIR / j["tag"])
            sums.append(s)
            hs_all.extend(hs)
        sdf = pd.DataFrame(sums)
        sdf.to_csv(TAB_DIR / "bclxl_md_and_mmgbsa_summary.tsv", sep="\t", index=False)
        hdf = pd.DataFrame(hs_all).sort_values(["system", "mean_direct_plus_sa_kcal"])
        hdf.to_csv(TAB_DIR / "bclxl_mmgbsa_hotspots.tsv", sep="\t", index=False)
        acc = {
            "status": "PASS_BCLXL_2X100NS_COMPLETE",
            "bclxl_receptor_used": bclxl_tag,
            "completed_utc": utc(),
            "md_summary": sums,
        }
        (EXT / "BCLXL_MD_ACCEPTANCE.json").write_text(json.dumps(acc, indent=2), encoding="utf-8")
        print("\n=== BCL-XL 2 x 100 ns Summary ===", flush=True)
        print(sdf.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
