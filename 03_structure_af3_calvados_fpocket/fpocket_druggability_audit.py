# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 7A Step 2: Quantitative fpocket Druggability Audit across AF3 & Experimental Reference Structures.

Runs inside WSL2 q1_struct_env (./local_tools/q1_struct_env/bin/python).
Evaluates:
  - Experimental crystal references: 2p1b_selected_pentamer.pdb, 5ehd_pentamer.pdb
  - v5 Single-chain 3-seed monomers (model_0): wt_1..3, trunc_1..3, fusion_1..3
  - v6 Pentamers & isolated tail 3-seed (model_0): wt5, wt4_trunc1, wt4_fusion1, tail316
Evaluates both FULL-length coordinates and pLDDT >= 70 confidence-filtered coordinates.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Select
import pandas as pd

ROOT = Path("./workspace")
RUNS_DIR = ROOT / "phase7_q1_manuscript/data/fpocket_runs"
OUT_ALL = ROOT / "phase7_q1_manuscript/data/fpocket_all_pockets.tsv"
OUT_SUM = ROOT / "phase7_q1_manuscript/data/fpocket_construct_summary.tsv"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


class HighPLDDTSelect(Select):
    def __init__(self, threshold: float = 70.0):
        self.threshold = threshold

    def accept_residue(self, residue) -> int:
        cas = [a for a in residue.get_atoms() if a.get_name() == "CA"]
        if cas:
            return int(cas[0].get_bfactor() >= self.threshold)
        vals = [a.get_bfactor() for a in residue.get_atoms()]
        return int((sum(vals) / len(vals) >= self.threshold) if vals else False)


def collect_targets() -> list[dict]:
    targets = []
    ref_dir = ROOT / "phase3_mechanism/08_mechanism_v6_20261123/02_assembly_manual/reference_derived"
    for name in ("2p1b_selected_pentamer.pdb", "5ehd_pentamer.pdb"):
        targets.append({
            "tag": name.replace(".pdb", ""),
            "construct_group": "Experimental_Reference",
            "construct": name.replace("_selected_pentamer.pdb", "").replace("_pentamer.pdb", "").upper(),
            "seed_or_id": "crystal",
            "path": ref_dir / name,
            "is_af3": False,
        })

    # v5 3-seed monomers (official model_0; exclude wrong-length trunc_1 dir name if residue length differs - verify from structure!)
    mono_dir = ROOT / "phase3_mechanism/03_structures_alternative_v5/afserver_monomers_3seed_20261123/original_extracted"
    for dname, grp in [
        ("wt_1", "WT_monomer"), ("wt_2", "WT_monomer"), ("wt_3", "WT_monomer"),
        ("trunc_1", "Trunc_monomer"), ("trunc_2", "Trunc_monomer"), ("trunc_3", "Trunc_monomer"),
        ("fusion_1", "Fusion_monomer"), ("fusion_2", "Fusion_monomer"), ("fusion_3", "Fusion_monomer"),
    ]:
        cifs = list((mono_dir / dname).glob("*_model_0.cif"))
        assert len(cifs) == 1, f"Expected 1 model_0.cif in {mono_dir / dname}, got {len(cifs)}"
        targets.append({
            "tag": f"mono_{dname}",
            "construct_group": grp,
            "construct": grp,
            "seed_or_id": dname,
            "path": cifs[0],
            "is_af3": True,
        })

    # v6 official 12 multi-chain / tail tasks
    v6_dir = ROOT / "phase3_mechanism/08_mechanism_v6_20261123/02_assembly_manual/intake"
    for cif in sorted(v6_dir.glob("*/original_extracted/fold_v6_*_model_0.cif")):
        nm = cif.name.replace("_model_0.cif", "")
        if "wt5" in nm:
            grp = "WT5_pentamer"
        elif "wt4_trunc1" in nm:
            grp = "WT4_Trunc1_pentamer"
        elif "wt4_fusion1" in nm:
            grp = "WT4_Fusion1_pentamer"
        elif "tail316" in nm:
            grp = "Tail316_isolated"
        else:
            continue
        seed = nm.split("seed")[-1]
        targets.append({
            "tag": nm,
            "construct_group": grp,
            "construct": grp,
            "seed_or_id": f"seed{seed}",
            "path": cif,
            "is_af3": True,
        })
    return targets


def parse_fpocket_info(info_path: Path) -> list[dict]:
    txt = info_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"Pocket\s+(\d+)\s*:", txt)
    pockets = []
    for i in range(1, len(blocks), 2):
        pid = int(blocks[i])
        body = blocks[i + 1]
        def grab(pat: str) -> float:
            m = re.search(pat, body)
            return float(m.group(1)) if m else float("nan")
        pockets.append({
            "pocket_id": pid,
            "fpocket_score": grab(r"Score\s*:\s*([0-9.\-]+)"),
            "druggability_score": grab(r"Druggability Score\s*:\s*([0-9.\-]+)"),
            "n_alpha_spheres": grab(r"Number of Alpha Spheres\s*:\s*([0-9.\-]+)"),
            "total_sasa": grab(r"Total SASA\s*:\s*([0-9.\-]+)"),
            "polar_sasa": grab(r"Polar SASA\s*:\s*([0-9.\-]+)"),
            "apolar_sasa": grab(r"Apolar SASA\s*:\s*([0-9.\-]+)"),
            "volume": grab(r"Volume\s*:\s*([0-9.\-]+)"),
            "hydrophobicity_score": grab(r"Mean local hydrophobic density\s*:\s*([0-9.\-]+)"),
            "polarity_score": grab(r"Polarity score\s*:\s*([0-9.\-]+)"),
        })
    return pockets


def classify_lining_residues(pocket_pdb: Path, residue_bfac: dict[tuple[str, int], float], chain_lengths: dict[str, int], construct_group: str, is_af3: bool) -> dict:
    res_set = set()
    for line in pocket_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            ch = line[21].strip() or "A"
            try:
                rnum = int(line[22:26].strip())
            except ValueError:
                continue
            res_set.add((ch, rnum))

    if not res_set:
        return {
            "n_lining_residues": 0,
            "mean_lining_pLDDT": float("nan"),
            "min_lining_pLDDT": float("nan"),
            "frac_lining_pLDDT_ge70": float("nan"),
            "has_fusion_tail_res": False,
            "has_junction_res": False,
            "region_class": "EMPTY",
        }

    bfacs = [residue_bfac[k] for k in res_set if k in residue_bfac]
    mean_b = sum(bfacs) / len(bfacs) if bfacs else float("nan")
    min_b = min(bfacs) if bfacs else float("nan")
    frac70 = sum(1 for x in bfacs if x >= 70.0) / len(bfacs) if bfacs else float("nan")

    # Classify residues by sequence role
    # Fusion length = 539 (1-223 NPM1, 224-539 LAMC3 tail; Junction 215-235)
    # Tail316 length = 316
    # Trunc length = 223, WT length = 294
    in_tail = False
    in_junc = False
    in_core = False
    in_linker = False
    for ch, rnum in res_set:
        clen = chain_lengths.get(ch, 0)
        if construct_group == "Tail316_isolated":
            in_tail = True
        elif construct_group in ("Fusion_monomer", "WT4_Fusion1_pentamer") and clen >= 500:
            if rnum >= 224:
                in_tail = True
            if 215 <= rnum <= 235:
                in_junc = True
            if rnum <= 117:
                in_core = True
            elif 118 <= rnum <= 223:
                in_linker = True
        else:
            if rnum <= 117:
                in_core = True
            elif 118 <= rnum <= 223:
                in_linker = True
            else:
                in_linker = True

    if construct_group == "Tail316_isolated":
        rclass = "LAMC3_tail_isolated"
    elif in_junc:
        rclass = "Junction_spanning_215_235"
    elif in_tail and (in_core or in_linker):
        rclass = "Mixed_core_and_tail"
    elif in_tail:
        rclass = "LAMC3_tail_224_539"
    elif in_core and not in_linker:
        rclass = "NPM1_core_1_117"
    elif in_core and in_linker:
        rclass = "NPM1_core_plus_linker"
    else:
        rclass = "NPM1_C_or_linker"

    return {
        "n_lining_residues": len(res_set),
        "mean_lining_pLDDT": round(mean_b, 2) if is_af3 else float("nan"),
        "min_lining_pLDDT": round(min_b, 2) if is_af3 else float("nan"),
        "frac_lining_pLDDT_ge70": round(frac70, 3) if is_af3 else float("nan"),
        "has_fusion_tail_res": in_tail,
        "has_junction_res": in_junc,
        "region_class": rclass,
    }


def main() -> int:
    targets = collect_targets()
    print(f"Collected {len(targets)} target structures for fpocket audit.")
    mmcif_parser = MMCIFParser(QUIET=True)
    pdb_parser = PDBParser(QUIET=True)
    io = PDBIO()

    all_pockets = []
    for t in targets:
        tag = t["tag"]
        src: Path = t["path"]
        wdir = RUNS_DIR / tag
        wdir.mkdir(parents=True, exist_ok=True)
        struct = mmcif_parser.get_structure(tag, str(src)) if src.suffix == ".cif" else pdb_parser.get_structure(tag, str(src))

        residue_bfac = {}
        chain_lengths = {}
        for ch in struct[0]:
            res_list = [r for r in ch.get_residues() if r.id[0] == " "]
            chain_lengths[ch.id] = len(res_list)
            for r in res_list:
                cas = [a for a in r.get_atoms() if a.get_name() == "CA"]
                if cas:
                    residue_bfac[(ch.id, r.id[1])] = float(cas[0].get_bfactor())

        modes = [("full", None)]
        if t["is_af3"]:
            modes.append(("plddt_ge70", 70.0))

        for mode_name, thr in modes:
            pdb_file = wdir / f"{tag}_{mode_name}.pdb"
            io.set_structure(struct)
            if thr is None:
                io.save(str(pdb_file))
            else:
                io.save(str(pdb_file), HighPLDDTSelect(thr))

            out_dir = wdir / f"{tag}_{mode_name}_out"
            info_txt = out_dir / f"{tag}_{mode_name}_info.txt"
            if not info_txt.is_file():
                res = subprocess.run(
                    ["/root/miniforge3/envs/q1_struct_env/bin/fpocket", "-f", str(pdb_file)],
                    cwd=str(wdir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                if res.returncode != 0:
                    print(f"WARNING: fpocket rc={res.returncode} for {tag} ({mode_name}): {res.stdout}")
                    continue

            if not info_txt.is_file():
                continue
            pockets = parse_fpocket_info(info_txt)
            for pk in pockets:
                pk_pdb = out_dir / "pockets" / f"pocket{pk['pocket_id']}_atm.pdb"
                meta = classify_lining_residues(pk_pdb, residue_bfac, chain_lengths, t["construct_group"], t["is_af3"]) if pk_pdb.is_file() else {}
                all_pockets.append({
                    "tag": tag,
                    "construct_group": t["construct_group"],
                    "seed_or_id": t["seed_or_id"],
                    "mode": mode_name,
                    "chain_lengths": ";".join(f"{k}:{v}" for k, v in sorted(chain_lengths.items())),
                    **pk,
                    **meta,
                })

    df = pd.DataFrame(all_pockets)
    df.to_csv(OUT_ALL, sep="\t", index=False)
    print(f"Saved {len(df)} pocket records to {OUT_ALL}")

    # Construct-level summary (mode == full, and separate plddt_ge70)
    sum_rows = []
    for (grp, mode), gdf in df.groupby(["construct_group", "mode"]):
        hc_df = gdf[(gdf["mean_lining_pLDDT"].isna()) | (gdf["mean_lining_pLDDT"] >= 70.0)]
        tail_junc = gdf[gdf["has_fusion_tail_res"] | gdf["has_junction_res"]]
        tail_junc_hc_drug = tail_junc[(tail_junc["druggability_score"] >= 0.50) & ((tail_junc["mean_lining_pLDDT"].isna()) | (tail_junc["mean_lining_pLDDT"] >= 70.0))]
        sum_rows.append({
            "construct_group": grp,
            "mode": mode,
            "n_structures": int(gdf["tag"].nunique()),
            "total_pockets_detected": int(len(gdf)),
            "max_druggability_all": float(gdf["druggability_score"].max()),
            "max_druggability_pLDDT_ge70": float(hc_df["druggability_score"].max()) if len(hc_df) else float("nan"),
            "n_pockets_drug_ge05_pLDDT_ge70": int((hc_df["druggability_score"] >= 0.50).sum()),
            "n_tail_or_junc_pockets": int(len(tail_junc)),
            "max_tail_or_junc_druggability": float(tail_junc["druggability_score"].max()) if len(tail_junc) else float("nan"),
            "n_tail_junc_drug_ge05_pLDDT_ge70": int(len(tail_junc_hc_drug)),
        })
    sum_df = pd.DataFrame(sum_rows).sort_values(["mode", "construct_group"])
    sum_df.to_csv(OUT_SUM, sep="\t", index=False)
    print("=== Construct Summary ===")
    print(sum_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
