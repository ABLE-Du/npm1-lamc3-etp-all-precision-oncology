# Profiling a Novel *NPM1::LAMC3* Fusion in Pediatric ETP-ALL

Analysis, modeling, and figure-generation code supporting the manuscript:

> **Profiling a Novel *NPM1::LAMC3* Fusion Informs Precision Diagnosis and Pharmacogenomic Targeting in Pediatric ETP-ALL**  
> ChengKan Du, LinLin Jiang, SiJian Wang, Na Zhang *(Shanghai Children's Hospital, School of Medicine, Shanghai Jiao Tong University)*

## Repository Structure

| Module | Contents | Key Methods |
|---|---|---|
| `01_rnaseq_fusion_and_pseudogene/` | C++17 junction scanning, `NPM1P7`/`NPM1P27` pseudogene-exclusion validation, empirical `PE150 → PE51` read-length cropping, and PubMed/Europe PMC/Mitelman/Pölönen novelty audits | `full_pair_scan.cpp`, `junction_scan.cpp`, Python 3.11+ |
| `02_developmental_and_signature_analysis/` | Canonical `NPM1`-fusion transcriptional signature tests (`GSE243914`, `GSE111178`), `edgeR` degron/knock-in contrasts, normal bone marrow (`GSE117498`) and thymus (`Park et al. 2020`) reference builders, and thymic projection | `edgeR`, Python, R |
| `03_structure_af3_calvados_fpocket/` | `AlphaFold 3` pentamer assembly & `LAMC3` tail geometry, `CALVADOS` coarse-grained MD ensembles, and `fpocket` druggability audit (`2,114` pockets; `0/179` physiological tail/junction pockets) | `CALVADOS`, `fpocket`, `MDTraj` |
| `04_pharmacogenomics_blood_only_and_lee2023/` | Lineage-deconfounded (`Blood-Only`) vs. Pan-Cancer ridge regression (`GDSC2`/`CTRP2`), zero-tuning validation across `711` pediatric ALL patients (*Lee et al., Nat Med 2023*), immunophenotype-adjusted HC3/partial Spearman regression, and evidence integration | `oncoPredict`, `ComBat`, `glmnet`, `statsmodels` |
| `05_docking_md_mmgbsa_admet/` | `AutoDock Vina` `5`-crystal redocking & `11 × 4` target-family cross-docking (`BCL-2`, `BCL-XL`, `MCL-1`, `MEK1·MgATP`), `8 × 100 ns` explicit-solvent CUDA MD (`OpenMM 8.4`), OBC2 MM/GBSA per-residue decomposition (`Arg100` switch), and pediatric ADMET (`RDKit`) | `AutoDock Vina`, `Meeko`, `OpenMM 8.4`, `OpenFF 2.1.0`, `MDTraj`, `RDKit` |
| `06_figures_and_visualization/` | Publication plot styling, ddPCR summary statistics, main/supplementary figure rendering, MD snapshot extraction, and ray-traced PyMOL 3D panels | `matplotlib`, `seaborn`, `PyMOL` |

## Public Datasets & Structures

All public cohorts and crystal structures used by these scripts are openly available from their original repositories:

- Pediatric T-ALL / ETP-ALL RNA-seq: `GEO: GSE243914`
- Normal human bone marrow progenitors: `GEO: GSE117498`
- Acute *NPM1c* degron profiles: `GEO: GSE111178`
- Normal human thymic single-cell atlas: *Park et al., Science 2020*
- Pharmacogenomic screening panels: `GDSC2` and `CTRP2` (`CTRPv2`)
- Primary pediatric ALL *ex vivo* pharmacotypes (`n = 711`): *Lee et al., Nat Med 2023*
- Protein Data Bank structures: `2P1B`, `5EHD`, `6O0K`, `2YXJ`, `6O6F`, `1S9J`, `3EQG`

## Controlled-Access Primary Patient Data

De-identified raw paired-end `PE150` bone marrow RNA-seq data from pediatric case `SCH-ETP-01` (`Day 0` diagnosis) are prepared for **controlled-access** deposition at **GSA-Human (NGDC)** *(accession pending upload completion)*. Due to pediatric patient privacy and institutional ethics governance (`Shanghai Children's Hospital`, Approval No. `2025R051-F01`), access to raw sequencing files requires an approved Data Access Request jointly reviewed by:

- **ChengKan Du** (`duchengkan@163.com`) — Department of Molecular Genetic Medicine
- **Na Zhang** (`abczhangna@hotmail.com`) — Department of Haematology (Corresponding Author)

## Reproducibility Note & Paths

This public release contains **sanitized scripts** with local machine paths and internal staging identifiers replaced by portable relative defaults (`./workspace`, `./clinical_data_restricted`, `./local_tools`, `SCH-ETP-01`). Users reproducing individual stages should download the corresponding public inputs above and adjust path constants at the top of each script. Processed summary tables are supplied as **Supplementary Data 1** with the manuscript.

See [`SOFTWARE_VERSIONS.md`](SOFTWARE_VERSIONS.md) and [`requirements.txt`](requirements.txt) for exact tool and package versions.

## License

Released under the [MIT License](LICENSE).
