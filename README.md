# CMCG on LAV-DF: replication package

Code and aggregate results for the paper *Cross-Modal Consistency Graphs: specifying, verifying and evolving
cross-modal consistency in multimodal AI systems* (submitted to the Journal of Systems and Software).

DOI: **10.5281/zenodo.XXXXXXX** (to be added)

## Contents
| Path | What |
|---|---|
| `src/cmcg_core.py` | feature extraction (official SyncNet + classical proxies), CMCG `Contract`, `compile_cmcg` (incremental), `runtime_verify` |
| `notebooks/CMCG_LAVDF_revalidation.ipynb` | full pipeline: sampling, extraction, statistics, audit, evolvability, replication package |
| `scripts/figure_paper_cell.py` | cell that draws the paper's Figure 1 (paste at the end of the notebook) |
| `scripts/extra_checks_cell.py` | cell for the exploratory CIs reported in the paper's Table 8 |
| `case_study/` | repository case study: commits, extraction, replay through the compiler |
| `results/` | aggregate result tables and figures (see its README) |

## Data: not included
LAV-DF videos and per-clip derived data are **not** redistributed (dataset terms). Obtain LAV-DF from its
authors (https://github.com/ControlNet/LAV-DF; Hugging Face `ControlNet/LAV-DF`) and accept the terms.
The 650-clip sample is regenerated from the official `metadata.json` with seed 1337.

## Reproduce (Google Colab, GPU)
1. Open `notebooks/CMCG_LAVDF_revalidation.ipynb` in Colab, runtime = GPU.
2. Set `SMOKE_TEST = False` in the configuration cell (the default `True` runs a 26-clip test).
3. Run the cells in order. Section 2 downloads the 25.6 GB archive (needs a Hugging Face token for an account
   that accepted the dataset terms); only the sampled clips are extracted. Section 5 takes roughly 40 minutes
   (about 3.5 s per clip).
4. Outputs (tables, figures, `environment_full.json` with the SyncNet commit and weights hash) go to the
   output folder.

Runs are deterministic given the sample seed; small numeric differences can arise from library versions
(see `environment_full.json`).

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
