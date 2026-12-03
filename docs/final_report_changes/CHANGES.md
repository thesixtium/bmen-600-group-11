# Changes to the final report

> Compared: `docs/Final Report/main.tex` on the `main` branch of the group repository (commit `19e81922`, 25 November 2026) against the local file on branch `report-fixes` (saved 2 December 2026, 22:15). The changes are not committed.

## Files in this folder

| File | Content |
|---|---|
| `changes_marked.pdf` | The report with every text change marked. Red text is new. Red text with a line through it was removed |
| `CHANGES.md` | This list |

The marked PDF does not colour changes inside tables or in the reference list. Those are in rows 3 and 5 of the table below.

## List of changes

| # | Where (new file) | Change | Reason |
|---|---|---|---|
| 1 | Title block, l.9–11 | Author names and affiliation in place of the placeholders | Required by the assignment |
| 2 | Author Contributions, l.312–314 | One item per author in place of the placeholders | Rubric criterion 6 |
| 3 | l.124; Table II; l.170 | The secondary family now names its third comparison (RSNN-n − ANN: median −0.256, 95% CI [−0.355, −0.151], 9/9, Holm p 0.012), states "three comparisons", and the row is in Table II | A Holm value of 0.012 needs three comparisons (3 × 0.0039). The pipeline ran three; the text and table showed two. Recomputed from the fold files of run `20261113_124400` |
| 4 | l.115 | Software named with versions and citations: Python 3.12, PyTorch 2.4.0, snnTorch 1.0.0, MOABB 1.7.2, MNE-Python 1.13.2, scikit-learn 1.9.1, SciPy 1.18.1 | Rubric criterion 2: software clearly identified. Versions from the `pip freeze` logs of the run |
| 5 | `references.bib` | Five entries added: PyTorch, snnTorch, MNE-Python, scikit-learn, SciPy | Needed by change 4. Checked against Crossref and the publishers' pages |
| 6 | Introduction, l.41 | The sentence "To the best of our knowledge … has not been used …" is replaced by eight short sentences on the three cited recurrent decoders: each has a separate feature-extraction stage before the recurrent stage; the two spiking studies did not test on a held-out session of dataset 2a | Rubric criterion 1: the closest studies establish the open problem. Read from the full texts of the three papers |
| 7 | Discussion, "Answer to the research question", l.230 | New short paragraph: EEGNet reached 0.600 here; 76.58% was reported with a random split of each subject's trials; the two values are not directly comparable | Rubric criterion 4: findings related to prior studies. Value from Table 1 of the cited paper |
| 8 | Discussion, "Spatial extraction", l.238 | One sentence: earlier recurrent decoders placed a dedicated feature-extraction stage before the recurrent stage | Same as change 7 |
| 9 | Discussion, l.264 | The citation of the EEGNet paper now says that the study averaged over its 90 folds | The earlier sentence cited that paper for subject-level reporting; the paper reports over folds |
| 10 | Discussion, l.286 | Two sentences on the DelRec paper reworded to what its current abstract states; "myelination-inspired" became "local" | The earlier wording went beyond the abstracts of the cited papers. The authors still have to confirm this against the full texts |

## Not changed

| Item | State |
|---|---|
| Research question, title, abstract, conclusion, figures | As on `main` |
| AI-Assisted Work statement | As on `main`. To be updated by the authors so that it covers the references and sentences added in this revision |
| Comment lines at l.6–7 and l.309–311 of the source | Still in the file; they do not show in the PDF |
