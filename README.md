# CMCG on LAV-DF: replication package

Code and aggregate results for the paper *Cross-Modal Consistency Graphs: specifying, verifying and evolving
cross-modal consistency in multimodal AI systems* (submitted to the Journal of Systems and Software).

[![DOI](https://zenodo.org/badge/1476267622.svg)](https://doi.org/10.5281/zenodo.24669524)

## Contents
| Path | What |
|---|---|
| `src/cmcg_core.py` | feature extraction (official SyncNet + classical proxies), CMCG `Contract`, `compile_cmcg` (incremental), `runtime_verify` |
| `notebooks/CMCG_LAVDF_revalidation.ipynb` | full pipeline: sampling, extraction, statistics, audit, evolvability, replication package |
| `scripts/figure_paper_cell.py` | the Figure 1 cell (already included as Part E of the notebook) |
| `scripts/extra_checks_cell.py` | the exploratory-checks cell for Table 8 (already included in Part E) |
| `case_study/` | repository case study: commits, extraction, replay through the compiler |
| `results/` | aggregate result tables and figures (see its README) |

## Data: not included
LAV-DF videos and per-clip derived data are **not** redistributed (dataset terms). Obtain LAV-DF from its
authors (https://github.com/ControlNet/LAV-DF; Hugging Face `ControlNet/LAV-DF`) and accept the terms.
The 650-clip sample is regenerated from the official `metadata.json` with seed 1337.

## Reproduce (Google Colab, GPU)
1. Open `notebooks/CMCG_LAVDF_revalidation.ipynb` in Colab, runtime = GPU (T4 is enough).
2. In Section 1 set `SMOKE_TEST = False` (the default `True` runs a 26-clip test).
3. **First run:** run Sections 0-3, then Section 2 (needs a Hugging Face token of an account that accepted the LAV-DF
   terms; the archive is 25.6 GB), then Section 4 cells 4b-4c. Optionally set `BACKUP_TO_DRIVE = True` in 4d so a reset
   session can be restored.
4. Section 5 extracts features (about 3.5 s per clip, roughly 40 minutes for 650 clips). Run Sections 6-10 and Parts B-E.
5. **Later session:** run Sections 0-3, set `RESTORE_FROM_DRIVE = True` in 4a (skip Section 2), run 4a-4b, then Section 5
   (it skips clips already in `features_raw_full.csv`), then the rest.
6. Outputs (tables, figures, `environment_full.json` with the SyncNet commit and weights hash) are written to the output folder.

Runs are deterministic given the sample seed (1337); small numeric differences can arise from library versions.

## Case study only (no GPU, no data)
```
pip install numpy scipy opencv-contrib-python
python case_study/replay_contracts.py
```

## Known limitations
V and A are classical proxies by design; SyncNet crops use a Haar face detector, not S3FD; results are
for LAV-DF only; the prototype is Python and is not a production system.

## Citation
See `CITATION.cff`. Licence: MIT (code). LAV-DF and SyncNet have their own licences/terms.
