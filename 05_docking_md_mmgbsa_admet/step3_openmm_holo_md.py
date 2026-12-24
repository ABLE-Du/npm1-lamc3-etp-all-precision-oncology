# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 7B Step 3: Explicit-Solvent CUDA OpenMM 8.4 Holo-MD Driver (Pilot 1 ns & Production 100 ns).

Runs inside WSL2 q1_md_env (/root/miniforge3/envs/q1_md_env/bin/python).
Force fields: amber/protein.ff14SB.xml + amber/tip3p_standard.xml + openff-2.1.0 (Sage) via OpenMMForceFields.
Timestep: 4 fs with Hydrogen Mass Repartitioning (3.0 amu) and HBonds constraints, 310 K, 1 bar NPT, 0.15 M NaCl.
Writes strictly under phase7_q1_manuscript/phase7b_docking_md_admet/md/.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import time

os.environ["PATH"] = "/root/miniforge3/envs/q1_md_env/bin:" + os.environ.get("PATH", "")

import numpy as np
import openmm
from openmm import app, unit
from openmmforcefields.generators import SystemGenerator
from openff.toolkit.topology import Molecule
from pdbfixer import PDBFixer
from rdkit import Chem
from rdkit.Chem import AllChem

BASE = Path("./workspace/phase7_q1_manuscript/phase7b_docking_md_admet")
DOCK_REC = BASE / "docking/receptors"
POSE_DIR = BASE / "docking/poses"
MD_DIR = BASE / "md"
MD_DIR.mkdir(parents=True, exist_ok=True)

ATP_SMILES = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O"


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fix_protein_chain(raw_pdb_no_het: Path, out_pdb: Path) -> None:
    fixer = PDBFixer(filename=str(raw_pdb_no_het))
    fixer.missingResidues = {}  # Keep crystal construct intact without fabricating missing flexible loops
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    with out_pdb.open("w", encoding="utf-8") as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)


def split_protein_and_cofactors(rec_pdb: Path, work_dir: Path) -> tuple[Path, Path | None, list[tuple[str, Molecule, app.Modeller | None]]]:
    prot_lines = []
    atp_lines = []
    mg_lines = []
    for ln in rec_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  "):
            prot_lines.append(ln)
        elif ln.startswith("HETATM"):
            rn = ln[17:20].strip()
            if rn == "ATP":
                atp_lines.append(ln)
            elif rn == "MG":
                mg_lines.append(ln)

    prot_raw = work_dir / "protein_raw.pdb"
    prot_fixed = work_dir / "protein_fixed.pdb"
    prot_raw.write_text("\n".join(prot_lines) + "\nEND\n", encoding="utf-8")
    fix_protein_chain(prot_raw, prot_fixed)

    mg_pdb = None
    if mg_lines:
        mg_pdb = work_dir / "mg.pdb"
        mg_pdb.write_text("\n".join(mg_lines) + "\nEND\n", encoding="utf-8")

    cofactors = []
    if atp_lines:
        atp_pdb = work_dir / "atp_raw.pdb"
        atp_pdb.write_text("\n".join(atp_lines) + "\nEND\n", encoding="utf-8")
        tmpl = Chem.AddHs(Chem.MolFromSmiles(ATP_SMILES))
        # Read crystal ATP heavy atoms and map bond orders + add Hs cleanly preserving crystal coordinates
        raw_atp = Chem.MolFromPDBFile(str(atp_pdb), sanitize=False, removeHs=True)
        Chem.SanitizeMol(raw_atp, catchErrors=True)
        tmpl_noh = Chem.RemoveHs(Chem.MolFromSmiles(ATP_SMILES))
        mapped = AllChem.AssignBondOrdersFromTemplate(tmpl_noh, raw_atp)
        atp_h = Chem.AddHs(mapped, addCoords=True)
        atp_sdf = work_dir / "atp_ready.sdf"
        w = Chem.SDWriter(str(atp_sdf))
        w.write(atp_h)
        w.close()
        off_atp = Molecule.from_file(str(atp_sdf), allow_undefined_stereo=True)
        off_atp.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")
        cofactors.append(("ATP", off_atp, None))

    return prot_fixed, mg_pdb, cofactors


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
        print(f"[SKIP] {tag} already completed -> {done_json}")
        return json.loads(done_json.read_text(encoding="utf-8"))

    print(f"\n[{utc()}] === Building System: {tag} ({n_prod_ns} ns) ===", flush=True)
    prot_fixed, mg_pdb, cofactors = split_protein_and_cofactors(Path(job["rec_pdb"]), wdir)
    pdb_prot = app.PDBFile(str(prot_fixed))
    modeller = app.Modeller(pdb_prot.topology, pdb_prot.positions)

    off_mols = []
    if mg_pdb is not None:
        mg_p = app.PDBFile(str(mg_pdb))
        modeller.add(mg_p.topology, mg_p.positions)

    for cname, cmol, _ in cofactors:
        off_mols.append(cmol)
        ctop = cmol.to_topology().to_openmm()
        for r in ctop.residues():
            r.name = cname
        modeller.add(ctop, cmol.conformers[0].to_openmm())

    if job.get("pose_sdf") is not None:
        off_lig = prepare_ligand_off(Path(job["pose_sdf"]), wdir, job["lig_name"])
        off_mols.append(off_lig)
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

    # Save dry complex topology (without water/ions) AND solvated initial PDB for trajectory analysis
    solv_pdb = wdir / "solvated_init.pdb"
    with solv_pdb.open("w", encoding="utf-8") as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f, keepIds=False)

    system = sys_gen.create_system(modeller.topology, molecules=off_mols)

    # Add positional restraints on protein + cofactor/ligand heavy atoms for equilibration
    restraint = openmm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    restraint.addGlobalParameter("k", 1000.0 * unit.kilojoules_per_mole / unit.nanometer ** 2)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")
    heavy_idx = []
    for atom in modeller.topology.atoms():
        if atom.residue.name not in ("HOH", "NA", "CL") and atom.element is not None and atom.element.symbol != "H":
            pos = modeller.positions[atom.index].value_in_unit(unit.nanometer)
            restraint.addParticle(atom.index, pos)
            heavy_idx.append(atom.index)
    r_idx = system.addForce(restraint)

    integrator = openmm.LangevinMiddleIntegrator(310.0 * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picosecond)
    platform = openmm.Platform.getPlatformByName("CUDA")
    props = {"Precision": "mixed"}
    sim = app.Simulation(modeller.topology, system, integrator, platform, props)
    sim.context.setPositions(modeller.positions)

    print("  Minimizing energy...", flush=True)
    sim.minimizeEnergy(tolerance=10.0 * unit.kilojoules_per_mole / unit.nanometer, maxIterations=2000)

    # 250 ps NVT heating/equilibration with 1000 kJ/mol/nm^2 restraints
    sim.context.setVelocitiesToTemperature(310.0 * unit.kelvin, 20261211)
    sim.step(62500)  # 62,500 * 4 fs = 250 ps

    # 500 ps NPT equilibration: 250 ps at k=100, 250 ps unrestrained (k=0)
    barostat = openmm.MonteCarloBarostat(1.0 * unit.bar, 310.0 * unit.kelvin, 25)
    b_idx = system.addForce(barostat)
    sim.context.reinitialize(preserveState=True)
    sim.context.setParameter("k", 100.0 * unit.kilojoules_per_mole / unit.nanometer ** 2)
    sim.step(62500)
    sim.context.setParameter("k", 0.0)
    sim.step(62500)

    # Save equilibrated starting checkpoint & remove restraint force cleanly before production
    system.removeForce(r_idx)
    sim.context.reinitialize(preserveState=True)

    # Production NPT: 100 ns = 25,000,000 steps @ 4 fs; save DCD every 100 ps (25,000 steps) -> 1000 frames
    n_steps = int(round(n_prod_ns * 1e6 / 4.0))
    if n_prod_ns >= 10:
        report_interval = 25000
    elif n_prod_ns >= 1:
        report_interval = 2500
    else:
        report_interval = 1250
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


def get_jobs(mode: str) -> list[dict]:
    if mode == "pilot":
        return [
            {
                "tag": "BCL2_6O0K__Venetoclax",
                "rec_pdb": str(DOCK_REC / "BCL2_6O0K_raw.pdb"),
                "pose_sdf": str(POSE_DIR / "BCL2_6O0K__Venetoclax_top1.sdf"),
                "lig_name": "Venetoclax",
            },
            {
                "tag": "MEK1_1S9J_MgATP__Trametinib",
                "rec_pdb": str(DOCK_REC / "MEK1_1S9J_MgATP_raw.pdb"),
                "pose_sdf": str(POSE_DIR / "MEK1_1S9J_MgATP__Trametinib_top1.sdf"),
                "lig_name": "Trametinib",
            },
        ]
    return [
        {
            "tag": "BCL2_6O0K__Venetoclax",
            "rec_pdb": str(DOCK_REC / "BCL2_6O0K_raw.pdb"),
            "pose_sdf": str(POSE_DIR / "BCL2_6O0K__Venetoclax_top1.sdf"),
            "lig_name": "Venetoclax",
        },
        {
            "tag": "BCL2_6O0K__Navitoclax",
            "rec_pdb": str(DOCK_REC / "BCL2_6O0K_raw.pdb"),
            "pose_sdf": str(POSE_DIR / "BCL2_6O0K__Navitoclax_top1.sdf"),
            "lig_name": "Navitoclax",
        },
        {
            "tag": "BCL2_6O0K__Apo",
            "rec_pdb": str(DOCK_REC / "BCL2_6O0K_raw.pdb"),
            "pose_sdf": None,
            "lig_name": None,
        },
        {
            "tag": "MEK1_1S9J_MgATP__Trametinib",
            "rec_pdb": str(DOCK_REC / "MEK1_1S9J_MgATP_raw.pdb"),
            "pose_sdf": str(POSE_DIR / "MEK1_1S9J_MgATP__Trametinib_top1.sdf"),
            "lig_name": "Trametinib",
        },
        {
            "tag": "MEK1_1S9J_MgATP__PD0325901",
            "rec_pdb": str(DOCK_REC / "MEK1_1S9J_MgATP_raw.pdb"),
            "pose_sdf": str(POSE_DIR / "MEK1_1S9J_MgATP__PD0325901_top1.sdf"),
            "lig_name": "PD0325901",
        },
        {
            "tag": "MEK1_1S9J_MgATP__Apo",
            "rec_pdb": str(DOCK_REC / "MEK1_1S9J_MgATP_raw.pdb"),
            "pose_sdf": None,
            "lig_name": None,
        },
    ]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "production"], required=True)
    ap.add_argument("--ns", type=float, default=0.0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    n_ns = args.ns if args.ns > 0 else (1.0 if args.mode == "pilot" else 100.0)
    jobs = get_jobs(args.mode)
    if args.only:
        jobs = [j for j in jobs if args.only in j["tag"]]
    for j in jobs:
        run_complex_md(j, n_ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
