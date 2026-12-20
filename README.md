# DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Team: **<TeamName>** — members: <Name 1>, <Name 2>, <Name 3>

## What is here
| File | Purpose |
|---|---|
| `DLC_A1_pipeline.ipynb` | Whole pipeline (Tasks 1–6 + team extensions). Run top to bottom. |
| `src/dlc_a1.py` | Same code as a plain script (`# %%` cells); the notebook is generated from it with `python src/py2nb.py`. |
| `tests/make_synthetic.py` | Builds a tiny **synthetic** stand-in dataset to smoke-test the code. Never used for reported results. |
| `report/report.tex` | IEEE-template report draft (fill in numbers from `outputs/tables`). |
| `outputs/` | Created by the run: `tables/*.csv`, `figures/*.png`, `split_manifest.npz`, MLP checkpoints. |

## Data (not in the repository)
1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page (folder `CIC-IDS-2017/CSVs`).
2. Verify: `md5sum MachineLearningCSV.zip` and compare with the `.md5` file.
3. Unzip the 8 CSV files into `./data/` (or set `DLC_DATA=/path`).
Do **not** commit or upload the data. Do not use `GeneratedLabelledFlows.zip` or the PCAPs.
If RAM < 16 GB: set `MAX_ROWS_PER_FILE` in the first cell (e.g. `200_000`) and state this in the report.

## Run order
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute DLC_A1_pipeline.ipynb --output DLC_A1_pipeline_executed.ipynb   # or run in Jupyter
```
Smoke test without the real data (seconds): `python tests/make_synthetic.py data_synth && DLC_FAST=1 DLC_DATA=data_synth DLC_OUT=outputs_synth python src/dlc_a1.py`

## Seeds and settings
`SEED = 42` for NumPy, Python, PyTorch and every scikit-learn estimator / split. MLP seeds: 0, 1, 2. Split 70/15/15, stratified by the binary label.
Pipeline order: drop duplicated columns -> repair labels -> Inf->NaN -> flag+clip negatives -> exact dedup -> drop conflicting duplicates -> split -> fit preprocessing on train only.
Destination Port is dropped in the main pipeline (extension E1 measures its effect on validation).

## Hardware and run time (fill in after your run)
CPU: <...> | RAM: <...> | OS: <...> | expected total run time: <... min> (LogReg/HistGB/MLP on ~1.75M training rows).

## Reproducibility notes
Test set is evaluated once (Task 5) and once for the deliberately naive pipeline (Task 6). Extensions E1/E2 use validation data only.
Split manifest: `outputs/split_manifest.npz` (indices and row hashes of the cleaned frame).
