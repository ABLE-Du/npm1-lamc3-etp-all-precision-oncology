# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Phase 8 Step 3: Headless PyMOL 3.1.0 Ray-Traced 3D Molecular Panel Generator.

Runs inside WSL2 q1_pymol_env (/root/miniforge3/envs/q1_pymol_env/bin/python).
Produces 8 white-background ray-traced PNGs under phase8_cci_manuscript/figures/renders_3d/.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pymol
from pymol import cmd

ROOT = Path("./workspace")
STRUC_DIR = ROOT / "phase8_cci_manuscript/figures/renders_3d/structures"
OUT_DIR = ROOT / "phase8_cci_manuscript/figures/renders_3d"
DOCK_REC = ROOT / "phase7_q1_manuscript/phase7b_docking_md_admet/docking/receptors"
DOCK_POS = ROOT / "phase7_q1_manuscript/phase7b_docking_md_admet/docking/poses"
AF3_WT5 = ROOT / "phase3_mechanism/08_mechanism_v6_20261123/02_assembly_manual/intake/05859e5baf1fce94/original_extracted/fold_v6_wt5_seed20261119_model_0.cif"
AF3_FUS = ROOT / "phase3_mechanism/08_mechanism_v6_20261123/02_assembly_manual/intake/6c8d996c7c288a4c/original_extracted/fold_v6_wt4_fusion1_seed20261119_model_0.cif"


def init_pymol_defaults() -> None:
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_shadow", 0)
    cmd.set("depth_cue", 0)
    cmd.set("specular", 0.30)
    cmd.set("ambient", 0.42)
    cmd.set("direct", 0.58)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_sampling", 10)
    cmd.set("stick_radius", 0.20)
    cmd.set("stick_quality", 16)
    cmd.set("valence", 1)
    cmd.set("dash_gap", 0.25)
    cmd.set("dash_length", 0.30)
    cmd.set("dash_width", 3.5)
    cmd.set("surface_quality", 1)
    cmd.set("transparency_mode", 2)


def ray_save(path: Path, w: int, h: int) -> None:
    cmd.ray(w, h)
    cmd.png(str(path), width=w, height=h, dpi=300, ray=1)
    print(f"[PYMOL OK] {path.name} ({path.stat().st_size} bytes)", flush=True)


def set_outward_pocket_view(rec_sel: str, lig_sel: str, span_scale: float = 1.55) -> None:
    """Compute camera matrix looking straight into the binding groove (along vector rec_core -> lig)."""
    rc = np.array(cmd.centerofmass(f"{rec_sel} and name CA"))
    lc = np.array(cmd.centerofmass(lig_sel))
    z_axis = lc - rc
    norm = np.linalg.norm(z_axis)
    if norm < 1e-4:
        cmd.zoom(lig_sel, 6.0)
        return
    z_axis /= norm
    # Choose stable up-vector orthogonal to z_axis
    ref_up = np.array([0.0, 1.0, 0.0]) if abs(z_axis[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref_up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    # PyMOL 3x3 rotation matrix rows are camera x, y, z in world coordinates (column-major in set_view first 9)
    # Specifically PyMOL set_view expects R_world_to_cam stored row-wise -> basis vectors x_axis, y_axis, z_axis
    coords = cmd.get_coords(lig_sel, 1)
    max_r = float(np.max(np.linalg.norm(coords - lc[None, :], axis=1))) if coords is not None and len(coords) else 6.0
    cam_dist = -(max_r * span_scale * 2.6 + 10.0)
    view = [
        float(x_axis[0]), float(y_axis[0]), float(z_axis[0]),
        float(x_axis[1]), float(y_axis[1]), float(z_axis[1]),
        float(x_axis[2]), float(y_axis[2]), float(z_axis[2]),
        0.0, 0.0, cam_dist,
        float(lc[0]), float(lc[1]), float(lc[2]),
        10.0, 200.0, -20.0,
    ]
    cmd.set_view(view)


def color_chain_by_af3_plddt(sel: str) -> None:
    cmd.set_color("af_vhi", [0.00, 0.33, 0.84])   # >=90 Very high
    cmd.set_color("af_con", [0.40, 0.80, 0.95])   # 70-90 Confident
    cmd.set_color("af_low", [0.95, 0.72, 0.00])   # 50-70 Low (rich gold)
    cmd.set_color("af_vlo", [0.90, 0.35, 0.08])   # <50 Very low (burnt orange)
    cmd.color("af_vlo", sel)
    cmd.color("af_low", f"({sel}) and b > 50")
    cmd.color("af_con", f"({sel}) and b > 70")
    cmd.color("af_vhi", f"({sel}) and b > 90")


def render_af3_pentamers() -> None:
    init_pymol_defaults()
    cmd.load(str(AF3_FUS), "fus")
    cmd.load(str(AF3_WT5), "wt5")
    # Align WT5 pentamer core onto 4WT+Fusion1 core for identical visual framing
    cmd.align("wt5 and chain A+B+C+D+E and resi 15-117", "fus and chain A+B+C+D+E and resi 15-117")
    cmd.set_color("core_slate", [0.76, 0.80, 0.85])

    for obj in ("wt5", "fus"):
        cmd.hide("everything", obj)
        # Show clean 5-fold oligomerization core (resi 15-120) on bystander chains A-D so spaghetti IDR loops never occlude the pentamer ring
        cmd.show("cartoon", f"{obj} and chain A+B+C+D and resi 15-120")
        cmd.color("core_slate", f"{obj} and chain A+B+C+D")
        cmd.show("surface", f"{obj} and chain A+B+C+D and resi 15-120")
        cmd.set("surface_color", "core_slate", f"{obj} and chain A+B+C+D")
        cmd.set("transparency", 0.72, f"{obj} and chain A+B+C+D")
        # Full Chain E (WT 294 aa vs Fusion 539 aa) colored strictly by AF3 pLDDT
        cmd.show("cartoon", f"{obj} and chain E")
        color_chain_by_af3_plddt(f"{obj} and chain E")

    # Mark fusion junction K223|P224 on Chain E
    cmd.show("spheres", "fus and chain E and resi 223+224 and name CA")
    cmd.set_color("junc_red", [0.84, 0.15, 0.16])
    cmd.color("junc_red", "fus and chain E and resi 223+224 and name CA")
    cmd.set("sphere_scale", 1.8, "fus and chain E and resi 223+224")

    # Frame around 4WT+Fusion1 looking obliquely at the 5-fold ring + extended LAMC3 tail filling frame
    cmd.disable("wt5")
    cmd.orient("fus and (chain A+B+C+D and resi 15-120 or chain E)")
    cmd.turn("x", 22)
    cmd.zoom("fus and (chain A+B+C+D and resi 15-120 or chain E)", 2.0)
    ray_save(OUT_DIR / "af3_wt4_fusion1_3d.png", 1750, 1200)

    # Render WT5 pentamer core + WT Chain E NoLS clearly centered
    cmd.disable("fus")
    cmd.enable("wt5")
    cmd.orient("wt5 and (chain A+B+C+D and resi 15-120 or chain E)")
    cmd.turn("x", 22)
    cmd.zoom("wt5 and (chain A+B+C+D and resi 15-120 or chain E)", 4.0)
    ray_save(OUT_DIR / "af3_wt5_3d.png", 1350, 1200)


def color_elements_custom(sel: str, c_hex: list[float], name: str) -> None:
    cmd.set_color(name, c_hex)
    cmd.set_color("el_n", [0.12, 0.30, 0.68])
    cmd.set_color("el_o", [0.78, 0.16, 0.16])
    cmd.set_color("el_s", [0.85, 0.65, 0.08])
    cmd.set_color("el_hal", [0.13, 0.55, 0.13])
    cmd.set_color("el_i", [0.48, 0.20, 0.65])
    cmd.set_color("el_p", [0.90, 0.45, 0.05])
    cmd.color(name, f"({sel}) and elem C")
    cmd.color("el_n", f"({sel}) and elem N")
    cmd.color("el_o", f"({sel}) and elem O")
    cmd.color("el_s", f"({sel}) and elem S")
    cmd.color("el_hal", f"({sel}) and (elem F+CL)")
    cmd.color("el_i", f"({sel}) and elem I")
    cmd.color("el_p", f"({sel}) and elem P")


def render_bcl2_pocket_and_redock() -> None:
    init_pymol_defaults()
    cmd.load(str(STRUC_DIR / "BCL2_Venetoclax_eq100ns_rec.pdb"), "rec")
    cmd.load(str(STRUC_DIR / "BCL2_Venetoclax_eq100ns_lig.sdf"), "lig")

    cmd.set_color("rec_ice", [0.85, 0.88, 0.92])
    cmd.set_color("res_slate", [0.36, 0.44, 0.52])
    cmd.hide("everything", "all")
    cmd.show("cartoon", "rec")
    cmd.color("rec_ice", "rec")
    cmd.show("surface", "rec")
    cmd.set("surface_color", "rec_ice", "rec")
    cmd.set("transparency", 0.74, "rec")

    # Key pocket residues (canonical 6O0K numbering)
    ksel = "rec and resi 103+104+108+111+143+145+202"
    cmd.show("sticks", ksel)
    cmd.set("stick_radius", 0.14, ksel)
    color_elements_custom(ksel, [0.42, 0.49, 0.58], "res_slate_c")

    # Ligand Venetoclax
    cmd.show("sticks", "lig")
    cmd.set("stick_radius", 0.24, "lig")
    color_elements_custom("lig", [0.09, 0.34, 0.56], "ven_navy")

    # Polar H-bond contacts <= 3.5 A
    cmd.distance("hb_bcl", "lig and (elem N+O)", "rec and resi 103+111+143+145 and (elem N+O)", 3.5, 0)
    cmd.hide("labels", "hb_bcl")
    cmd.set_color("hb_gold", [0.85, 0.37, 0.01])
    cmd.color("hb_gold", "hb_bcl")

    set_outward_pocket_view("rec", "lig", span_scale=1.42)
    cmd.turn("y", 10)
    ray_save(OUT_DIR / "bcl2_venetoclax_pocket_3d.png", 1800, 1350)

    # Redocking 3D overlay inset (crystal LBM vs Vina Mode-1 Venetoclax, 1.44 A)
    init_pymol_defaults()
    cmd.load(str(DOCK_REC / "BCL2_6O0K_raw.pdb"), "rec0")
    cmd.load(str(DOCK_REC / "BCL2_6O0K_native_LBM.sdf"), "nat")
    cmd.load(str(DOCK_POS / "BCL2_6O0K__Venetoclax_top1.sdf"), "dock")
    cmd.hide("everything", "all")
    cmd.show("cartoon", "rec0")
    cmd.color("gray85", "rec0")
    cmd.set("cartoon_transparency", 0.55, "rec0")
    cmd.show("sticks", "nat")
    cmd.set("stick_radius", 0.16, "nat")
    color_elements_custom("nat", [0.65, 0.65, 0.68], "nat_gray")
    cmd.show("sticks", "dock")
    cmd.set("stick_radius", 0.21, "dock")
    color_elements_custom("dock", [0.00, 0.63, 0.53], "dock_teal")
    set_outward_pocket_view("rec0", "nat", span_scale=1.22)
    ray_save(OUT_DIR / "bcl2_redock_overlay_3d.png", 900, 750)


def render_mek1_pocket_and_redock(only_pocket: bool = False) -> None:
    init_pymol_defaults()
    cmd.load(str(STRUC_DIR / "MEK1_Trametinib_eq100ns_rec.pdb"), "rec")
    cmd.load(str(STRUC_DIR / "MEK1_Trametinib_eq100ns_atp.sdf"), "atp")
    cmd.load(str(STRUC_DIR / "MEK1_Trametinib_eq100ns_lig.sdf"), "lig")

    cmd.set_color("rec_warm", [0.88, 0.87, 0.85])
    cmd.hide("everything", "all")
    cmd.show("cartoon", "rec")
    cmd.color("rec_warm", "rec")
    cmd.set("cartoon_transparency", 0.35, "rec")
    cmd.show("surface", "rec")
    cmd.set("surface_color", "rec_warm", "rec")
    cmd.set("transparency", 0.78, "rec")

    # MG2+ cofactor
    cmd.show("spheres", "rec and resn MG")
    cmd.set_color("mg_emerald", [0.11, 0.62, 0.47])
    cmd.color("mg_emerald", "rec and resn MG")
    cmd.set("sphere_scale", 0.60, "rec and resn MG")

    # ATP cofactor
    cmd.show("sticks", "atp")
    cmd.set("stick_radius", 0.18, "atp")
    color_elements_custom("atp", [0.46, 0.28, 0.69], "atp_purp")

    # Key pocket residues (canonical 1S9J numbering)
    ksel = "rec and resi 97+190+208+209+210+216+219"
    cmd.show("sticks", ksel)
    cmd.set("stick_radius", 0.14, ksel)
    color_elements_custom(ksel, [0.42, 0.49, 0.58], "res_slate_m")

    # Trametinib
    cmd.show("sticks", "lig")
    cmd.set("stick_radius", 0.24, "lig")
    color_elements_custom("lig", [0.85, 0.24, 0.16], "tram_red")

    # Polar contacts <= 3.5 A
    cmd.distance("hb_mek", "lig and (elem N+O)", "rec and resi 97+190+208+209 and (elem N+O)", 3.5, 0)
    cmd.hide("labels", "hb_mek")
    cmd.set_color("hb_gold2", [0.85, 0.37, 0.01])
    cmd.color("hb_gold2", "hb_mek")

    set_outward_pocket_view("rec", "lig", span_scale=1.70)
    cmd.turn("y", 16)
    cmd.turn("x", -14)
    ray_save(OUT_DIR / "mek1_trametinib_pocket_3d.png", 1800, 1350)
    if only_pocket:
        return

    # Redocking 3D overlay inset (crystal BBM vs PD318088 Mode 2, 0.62 A)
    init_pymol_defaults()
    cmd.load(str(DOCK_REC / "MEK1_1S9J_MgATP_raw.pdb"), "rec0")
    cmd.load(str(DOCK_REC / "MEK1_1S9J_MgATP_native_BBM.sdf"), "nat")
    cmd.load(str(STRUC_DIR / "MEK1_PD318088_redock_mode2.sdf"), "dock")
    cmd.hide("everything", "all")
    cmd.show("cartoon", "rec0 and polymer")
    cmd.color("gray85", "rec0 and polymer")
    cmd.set("cartoon_transparency", 0.55, "rec0")
    cmd.show("spheres", "rec0 and resn MG")
    cmd.set_color("mg_emerald2", [0.11, 0.62, 0.47])
    cmd.color("mg_emerald2", "rec0 and resn MG")
    cmd.set("sphere_scale", 0.5, "rec0 and resn MG")
    cmd.show("sticks", "nat")
    cmd.set("stick_radius", 0.16, "nat")
    color_elements_custom("nat", [0.65, 0.65, 0.68], "nat_gray2")
    cmd.show("sticks", "dock")
    cmd.set("stick_radius", 0.21, "dock")
    color_elements_custom("dock", [0.85, 0.37, 0.01], "dock_amber")
    set_outward_pocket_view("rec0 and polymer", "nat", span_scale=1.22)
    ray_save(OUT_DIR / "mek1_redock_overlay_3d.png", 900, 750)


def render_md_ensembles() -> None:
    tp_cols = [
        ("t000", [0.62, 0.79, 0.88]),
        ("t025", [0.30, 0.73, 0.84]),
        ("t050", [0.00, 0.63, 0.53]),
        ("t075", [0.95, 0.61, 0.50]),
        ("t100", [0.70, 0.09, 0.17]),
    ]
    for prefix, out_name in [
        ("BCL2_Venetoclax", "md100ns_ensemble_bcl2_3d.png"),
        ("MEK1_Trametinib", "md100ns_ensemble_mek1_3d.png"),
    ]:
        init_pymol_defaults()
        cmd.load(str(STRUC_DIR / f"{prefix}_t000_rec.pdb"), "rec0")
        cmd.hide("everything", "rec0")
        cmd.show("cartoon", "rec0")
        cmd.set("cartoon_tube_radius", 0.26, "rec0")
        cmd.set("cartoon_transparency", 0.58, "rec0")
        cmd.set_color("ens_bg", [0.78, 0.82, 0.86])
        cmd.color("ens_bg", "rec0")

        atp_p = STRUC_DIR / f"{prefix}_t100_atp.sdf"
        if atp_p.is_file():
            cmd.load(str(atp_p), "atp_ref")
            cmd.show("sticks", "atp_ref")
            cmd.set("stick_radius", 0.15, "atp_ref")
            color_elements_custom("atp_ref", [0.55, 0.42, 0.75], "atp_ens")

        for idx, (tlbl, rgb) in enumerate(tp_cols):
            obj = f"lig_{tlbl}"
            cmd.load(str(STRUC_DIR / f"{prefix}_{tlbl}_lig.sdf"), obj)
            cmd.show("sticks", obj)
            cmd.set("stick_radius", 0.17 if idx < 4 else 0.21, obj)
            cname = f"tp_col_{tlbl}"
            cmd.set_color(cname, rgb)
            cmd.color(cname, obj)

        set_outward_pocket_view("rec0", "lig_t100", span_scale=1.32)
        cmd.turn("y", 10)
        ray_save(OUT_DIR / out_name, 1600, 1200)


def main() -> int:
    import sys

    pymol.finish_launching(["pymol", "-cq"])
    if "--only-mek1-pocket" in sys.argv:
        render_mek1_pocket_and_redock(only_pocket=True)
        print("[MEK1 POCKET PYMOL RENDER COMPLETE]", flush=True)
        return 0
    render_af3_pentamers()
    render_bcl2_pocket_and_redock()
    render_mek1_pocket_and_redock()
    render_md_ensembles()
    print("[ALL 8 PYMOL RENDERS COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
