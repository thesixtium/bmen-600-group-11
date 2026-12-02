# Provenance of the v2.2b full run

> The run was made in a development workspace and copied here afterwards. This file says what differs between the files here and the files as run, so that every checksum in the records can be traced.

## 1. Code

Every job record stores the SHA-256 checksum of each code file as it was when the job ran (`provenance.code_sha256`). The table gives these checksums and says whether the file in this repository is identical.

| File in this repository | Checksum as run (first 16 characters) | File here |
|---|---|---|
| `experiments/v3/code/full_run.py` | `3492f03e2d95fade...` | paths only, see code_diffs.txt |
| `experiments/v3/code/screen_v3.py` | `081199dbfa818984...` | paths only, see code_diffs.txt |
| `experiments/v3/code/screen_v3_spiking.py` | `c2de7ebbcf19641d...` | identical |
| `experiments/v2.x/code/screen_v2x.py` | `3a80d94dad5c97bf...` | paths only, see code_diffs.txt |
| `experiments/v1.5/code/screen_common.py` | `21c7f3a6d68486c6...` | paths only, see code_diffs.txt |
| `experiments/v1.4/code/src/models.py` | `ea616ce4ae8f54b9...` | identical |
| `experiments/v1.4/code/src/training.py` | `bfdad0a0463cb130...` | identical |
| `experiments/v1.4/code/src/folds.py` | `d25d80035904dbdb...` | identical |
| `experiments/v1.4/code/src/benchmark_config.py` | `d3f09ba7a340b083...` | identical |
| `experiments/v1.4/code/src/preprocess_data.py` | `25427b591d2c91ae...` | identical |
| `experiments/v1.4/code/src/download_data.py` | `0a2957af2287492b...` | identical |
| `experiments/v2.2b-full/code/full_run_frozen.py` | `3485e0e7134af530...` | paths only, see code_diffs.txt |
| `experiments/v2.x/code/screen_v2x_frozen.py` | `0768e90acec872a0...` | paths only, see code_diffs.txt |
| `experiments/v2.2b-full/code/run_full.sh` | `e6552949b252e693...` | paths only, see code_diffs.txt |

| Item | Detail |
|---|---|
| "paths only" | The file here differs from the file as run only in folder paths (the layout of `experiments/`) and in comments that name folders. `code_diffs.txt` shows every changed line of the three files of this folder and of `analyze_frozen.py` and `check_before_start.py`. The other files are described by the provenance notes of their own folders |
| EEGNet checkpoints | As run, `full_run_frozen.py` took their folder from `screen_v2x_frozen.py`. Here it sets the folder itself: `../v1/results/20261029_141407/checkpoints/ann/` |
| Two audit scripts | `sanity.py` and `split_audit.py` wrote and audited the split manifest of each fold. They belong to a separate audit tool set and are not in this repository. Their checksums are in every record under the keys `sanity.py (audit tool)` and `split_audit.py (audit tool)` |

## 2. Records

| Field | Change |
|---|---|
| `provenance.git_commit` | Replaced by a note. The commit belongs to the development workspace, which is not public. The code is identified by `code_sha256` |
| Keys of `provenance.code_sha256` | Renamed from workspace paths to the paths in this repository. The checksum values are unchanged |
| Every other field | Unchanged |

`results/MANIFEST.json` has the same two changes. Histories, predictions and weights are byte-identical to the files of the run.

## 3. Files that are not here

| Not copied | Why |
|---|---|
| Split manifests (`results/manifests/`, 182 files, 21 MB) | They can be built again from the fold definition in each record. Each record holds the checksum of its manifest, and `results/split_audit/split_audit_summary.csv` holds the audit outcome of every fold |
| Weights of the checks before the start | Not needed to check a number |

`results/SHA256SUMS` was written again in this folder over the 731 files that are here. In the run it listed 913 files. For the files that are in both lists, the checksums of all histories, predictions and weights are equal; the checksums of the records differ because of the changes of section 2.
