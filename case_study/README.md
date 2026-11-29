# Repository case study (paper Section 7, RQ6)

An artifact study of two public repositories. Not a developer or industrial study.

| Repository | Commit studied | Check found |
|---|---|---|
| bytedance/LatentSync | a229c3948406bc2cf6eaf4873e662e70c6a04746 (2025-06-20) | `preprocess/sync_av.py:65` keeps a clip if `conf >= sync_conf_threshold and abs(av_offset) <= 6`; value 3 set in `data_processing_pipeline.sh:7`, argparse default in `preprocess/data_processing_pipeline.py:78`, README step 6 |
| mlfoundations/datacomp | 4a8df1992566ef8334773f7152e1855b1f716162 | `baselines.py` requires exactly one of `--threshold` / `--fraction`; values 0.25 (B/32), 0.28 (LAION-2B reproduction), top 0.3 (L/14) appear in README only |

Screened (12): LatentSync, Wav2Lip, MuseTalk, video-retalking, datacomp, img2dataset, mmc4, coyo-dataset,
laion-prepro, Panda-70M, Open-Sora, LAVIS. Screen = keyword search (`sync_conf`, `threshold`, `fraction`,
`clip_score`) plus manual reading; not exhaustive.

Reproduce the git-history observations:
```
git clone https://github.com/bytedance/LatentSync && cd LatentSync && git checkout a229c39
git log --format='%h %ad %s' --date=short -S"sync_conf_threshold"
git ls-files | grep -i -E "(^|/)(tests?|\.github)(/|$)|test_|_test\.py"      # no output = no tests/CI
```
Replay of the five extracted contracts through the prototype compiler:
```
python case_study/replay_contracts.py      # compare with replay_expected.json (timings differ)
```
`practitioner_protocol.md` is an optional protocol; no results from it exist.
