# Software Versions

Verified versions recorded in the study pipeline (`software_lock.tsv` and Methods):

| Tool / Package | Version | Role |
|---|---|---|
| `fastp` | `1.4.0` | Raw paired-end `PE150` FASTQ QC |
| `MultiQC` | `1.35` | Aggregated QC reporting |
| `STAR` | `2.7.10a` (main) / `2.7.11b` (FusionInspector) | Splice-aware alignment |
| `STAR-Fusion` | `1.15.0` (asset `v1.15.1`) | Fusion transcript discovery |
| `Arriba` | `2.5.1` | Fusion transcript discovery |
| `FusionInspector` | `2.11.4` | In silico fusion validation |
| `Salmon` | `1.10.3` | Transcript quantification |
| `samtools` / `bgzip` / `tabix` | `1.13` / `1.25` / `1.25` | BAM/VCF/indexing utilities |
| `g++` | `11.4.0` (`-O3 -std=c++17 -lz`) | Custom junction scanner (`full_pair_scan.cpp`) |
| `ALLCatchR2` | `1.1` (commit `5362ef7f360c385c11722add8bf0bffcd052b628`) | T-ALL subtype classification |
| `DeepLoc 2.1` / `NCOILS` | `2.1` / `w21` | Localization and coiled-coil prediction |
| `AlphaFold 3` | Server release (105 models) | Pentamer/monomer modeling |
| `CALVADOS` | Coarse-grained MD (`24` trajectories) | Ensemble flexibility sampling |
| `fpocket` | Open-source cavity detection | Druggability auditing (`2,114` pockets) |
| `AutoDock Vina` / `Meeko` | `1.2.x` / `0.8.0` | Redocking & `11 × 4` cross-docking |
| `OpenMM` | `8.4` (`CUDA`, `RTX 4060`) | `8 × 100 ns` explicit-solvent MD |
| `OpenFF` | `openff-2.1.0` + `openff-gnn-am1bcc-1.0.0.pt` | Small-molecule parameterization |
| `MDTraj` | `1.11.1` | RMSD, RMSF, H-bond, and FEL analysis |
| `RDKit` | `2026.03.1` | Physicochemical & pediatric ADMET profiling |
