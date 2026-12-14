# CMCG: replication package (LAV-DF and FakeAVCeleb)

Code and aggregate results for the paper *Engineering Cross-Modal Consistency in Multimodal AI Systems:
Contract-Based Specification, Runtime Verification and Evolution with Cross-Modal Consistency Graphs*
(submitted to the Journal of Systems and Software).

[![DOI](https://zenodo.org/badge/1476267622.svg)](https://doi.org/10.5281/zenodo.24669524)

## Contents
| Path | What |
|---|---|
| `src/cmcg_core.py` | feature extraction (official SyncNet + classical proxies), CMCG `Contract`, `compile_cmcg` (incremental), `runtime_verify` |
| `src/cmcg_extensions.py` | CSL parser with unary contracts and grammar, versioned hash, impact analysis, conflict and structural checks, estimator validation (unit-tested; not used in the paper's LAV-DF / FakeAVCeleb experiments) |
| `tests/` | `test_ext.py` (unit tests and impact-query benchmark), `fault_inj.py` (100 injected CSL faults over nine categories) |
| `notebooks/CMCG_LAVDF_revalidation.ipynb` | LAV-DF study: sampling, extraction, statistics, audit, evolvability, replication package |
| `notebooks/CMCG_FakeAVCeleb_revalidation.ipynb` | FakeAVCeleb study (second dataset), same pipeline, speaker-disjoint calibration/test split |
| `scripts/` | the figure cell and exploratory-checks cell of the LAV-DF notebook (already included as Part E) |
| `case_study/` | repository case study: commits, extraction, replay through the compiler |
| `results/` | aggregate result tables and figures (see its README) |

## Data: not included
Neither dataset is redistributed (dataset terms). No videos, archives, per-clip feature files or download links are in this repository.
* **LAV-DF**: obtain it from its authors (https://github.com/ControlNet/LAV-DF; Hugging Face `ControlNet/LAV-DF`) and accept the terms. The 650-clip sample is regenerated from the official `metadata.json` with seed 1337.
* **FakeAVCeleb**: request access from its authors (see the FakeAVCeleb project page) and accept their terms. The notebook's `FILE_ID` cell expects the Google Drive file id of the archive that the authors share with *your* account. The 720-clip sample is drawn with seed 1337 after a speaker-disjoint split (175 calibration / 325 test source-speaker folders).

## Reproduce (Google Colab, GPU)
1. Open the notebook of the dataset you want in Colab, runtime = GPU (T4 is enough).
2. In Section 1 set `SMOKE_TEST = False` (the default `True` runs a small test).
3. **First run:** run Sections 0-3, Section 2 (data download), then Section 4 cells 4b-4c. Optionally set `BACKUP_TO_DRIVE = True` in 4d so a reset session can be restored.
4. Section 5 extracts features (LAV-DF about 3.5 s per clip; FakeAVCeleb about 2 s per clip). Run the remaining sections and Parts B-E.
5. **Later session:** run Sections 0-3, set `RESTORE_FROM_DRIVE = True` in 4a (skip Section 2), run 4a-4b, then Section 5 (it resumes from the saved features), then the rest.
6. Outputs (tables, figures, `environment_*.json` with the SyncNet commit and weights hash) are written to the output folder.

Runs are deterministic given the sample seed; small numeric differences can arise from library versions.

## Extensions and case study (no GPU, no data)
```
pip install numpy scipy opencv-contrib-python
python case_study/replay_contracts.py
python tests/test_ext.py
python tests/fault_inj.py
```

## Known limitations
V and A are classical proxies by design; SyncNet crops use a Haar face detector, not S3FD; two datasets only;
FakeAVCeleb target-speaker identity overlap between calibration and test is not excluded; the prototype is Python and is not a production system.

## Citation
See `CITATION.cff`. Licence: MIT (code). LAV-DF, FakeAVCeleb and SyncNet have their own licences/terms.
