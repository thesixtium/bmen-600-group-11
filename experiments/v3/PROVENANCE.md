# Provenance of the v3 files in this repository

> The runs were made in a separate development workspace. This file states how the files here relate to what ran, so that every number can be traced and checked.

| Item | Detail |
|---|---|
| Result files | Copied without change, except the JSON records and `MANIFEST.json` (next row). Weights, histories and predictions are byte-identical to the files the run wrote: their SHA-256 values in `results_full/SHA256SUMS` equal the ones written at the end of the run (checked for all 720 of each) |
| What was changed in the records | Two fields of `provenance`: `git_commit` (an id of the private development workspace) is replaced by a note, and the keys of `code_sha256` are renamed from workspace paths to the paths of the same files in this repository. The hash values are unchanged: they are the hashes of the files as they ran |
| `SHA256SUMS` | Rewritten for this copy, because the cleaned records differ from the originals |
| Analysis | `results_full/analysis/` was produced by running `code/analyze_full.py` inside this copy. All tables are byte-identical to the analysis in the development workspace, except one text column of `checks.csv` that listed the workspace commit ids; every check has the same result (all pass) |
| Logs | Local folder paths are replaced by `<workspace>` |
| Not copied | Weights of the 9-fold screen (the screen records refer to them), outputs of the label-shuffle check (their values are in `PROTOCOL_full_run.md` section 6.1), notes of the workspace |

## Code that ran and code in this repository

The code files were moved into the layout of this repository, which changes only the lines that build folder paths. `code_diffs.txt` lists every changed line. The hash in the table is the hash of the file as it ran, which is the value stored in every job record.

| File in this repository | SHA-256 of the file as it ran (first 16 hex digits) | Relation |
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
