# DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Team: **Alikhan**. Member: Turmaganbet Alikhan.
Repository: https://github.com/XyZbCz/dlc-a1-Alikhan

## Files
| File | Purpose |
|---|---|
| `DLC_A1_pipeline.ipynb` | Whole pipeline (Tasks 1-6 and team extensions E1, E2). Executed top to bottom, outputs saved in the notebook. |
| `src/dlc_a1.py` | Same code as a plain script (`# %%` cells). The notebook is generated from it with `python src/py2nb.py`. |
| `tests/make_synthetic.py` | Builds a tiny **synthetic** stand-in dataset to smoke-test the code. Never used for reported results. |
| `report/` | Report sources (`report.tex`, figures) and the PDF. |
| `outputs/tables/*.csv`, `outputs/figures/*.png` | Result tables and figures written by the notebook; every number in the report comes from them. |
| `outputs/split_manifest.npz` | Split manifest: row indices and row hashes of train/validation/test (seed 42). |
| `git_log.txt` | Export of the Git history. |

## Data (not in the repository, not in the archive)
CIC-IDS2017, `MachineLearningCSV` (8 CSV files, 78 features + label). The files used here came from a third-party copy of the archive
(`archive_1.zip`); file names, features and per-label counts match the official release, but the official MD5 checksum could not be verified.
To rerun: put the 8 CSV files (or the zip) into `./data/` (or set the environment variable `DLC_DATA`). Do not commit or upload the data.
Reduced copy: set `MAX_ROWS_PER_FILE` in the first code cell. **Not used in the reported run (full data).**

## Run order
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt     # exact versions of the reported run: requirements-lock.txt
jupyter notebook                    # open DLC_A1_pipeline.ipynb, Kernel -> Restart & Run All
```
Smoke test without the real data (seconds):
`python tests/make_synthetic.py data_synth` then set `DLC_FAST=1`, `DLC_DATA=data_synth`, `DLC_OUT=outputs_synth` and run `python src/dlc_a1.py`.

## Seeds and settings
`SEED = 42` for NumPy, Python, PyTorch and every scikit-learn estimator and split. MLP seeds: 0, 1, 2.
Split 70/15/15, stratified by the binary label (BENIGN = 0, all attacks = 1). Preprocessing (median imputation, log1p, variance filter, standard scaler) is fitted on the training set only.
Pipeline order: drop duplicated columns and Destination Port -> repair labels -> Inf to NaN -> flag and clip negatives -> exact deduplication -> drop conflicting duplicates -> split -> fit preprocessing on train.
The test set is evaluated once (Task 5) and once for the deliberately naive pipeline (Task 6); extensions E1 and E2 use the validation set only.

## Hardware and run time of the reported run
Python 3.14.11, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, PyTorch 2.16.0 (CPU).
Total run time of the notebook (Restart & Run All): about 50 minutes (MLP training about 13 minutes per seed, three seeds).

## Reproducibility notes
Results should be reproducible within normal seed variation (MLP validation PR-AUC std about 1e-5 across seeds).
Split manifest: `outputs/split_manifest.npz`. Exact package versions: `requirements-lock.txt`.

