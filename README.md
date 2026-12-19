# Deep Learning Project CS-2427

## Participants
* **Yerassyl Duisembay - 240679@astanait.edu.kz**

* **Aldiyar Askar - 241287@astanait.edu.kz**

* **Anuar Bogis - 242110@astanait.edu.kz**

# DLC Assignment 1 (team Deez): leakage-free data preparation and MLP-based intrusion detection on CIC-IDS2017

Binary intrusion detection (BENIGN = 0, any attack = 1): logistic regression vs HistGradientBoosting vs a PyTorch MLP, plus a leakage experiment.
Repository: https://github.com/Era7ik/Deez

## Contents of this archive
| Item | Purpose |
|---|---|
| `DLC_A1.ipynb` | The notebook with Tasks 1-6, already executed top to bottom; all outputs are stored in the file. No hard-coded results. |
| `DLC_A1_Report.pdf` | The report (IEEE style) with Appendix A (evidence: code cells with outputs and execution counters) and Appendix B. |
| `requirements.txt` | Pinned package versions. |
| `csv/` | The eight CIC-IDS2017 `MachineLearningCSV` files (zip archive only, not in Git). |
| `artifacts/results.json` | Every number quoted in the report (written by the notebook). |
| `artifacts/split_manifest.csv.gz` | Split manifest: original row position, feature hash and split name of every cleaned row. |
| `artifacts/mlp_history_seed42/43/44.csv` | Per-epoch training/validation loss and validation PR-AUC of the MLP. |
| `figures/label_per_day.png`, `figures/learning_curves.png`, `figures/confusion_matrix.png` | Plots produced by the notebook (label distribution per day, MLP learning curves, test confusion matrix). |

The eight CIC-IDS2017 CSV files are included in the zip archive under `csv/` for convenience (they are not stored in the Git repository, see `.gitignore`).

## Data path
In the zip archive the data is already in `csv/`. If it is missing (for example after cloning the repository), download `MachineLearningCSV.zip` from the official CIC-IDS2017 page (folder `CIC-IDS-2017/CSVs`), check it with `MachineLearningCSV.md5` (`md5sum`), and extract the eight CSV files into a folder `csv/` next to the notebook:
```
DLC_A1.ipynb
csv/
    Monday-WorkingHours.pcap_ISCX.csv
    Tuesday-WorkingHours.pcap_ISCX.csv
    Wednesday-workingHours.pcap_ISCX.csv
    Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
    Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
    Friday-WorkingHours-Morning.pcap_ISCX.csv
    Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
    Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```
Another folder can be used by setting the environment variable `CICIDS_DIR`. The full data is used (no reduction). RAM: about 4 GB in the kernel, peak about 6 GB.

## Run order
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --user --name dlc-a1
.venv\Scripts\jupyter.exe notebook DLC_A1.ipynb      # select kernel "dlc-a1", then Kernel > Restart & Run All
```
The notebook runs the tasks in this order: setup, Task 1 audit, Task 2 cleaning/splits/overlap check, Task 3 baselines, Task 4 MLP, Task 5 test evaluation, Task 6 leakage experiment; at the end it rewrites `artifacts/results.json` and the figures in `figures/` (the folder is created automatically if missing).
The test set is scored once, in the Task 5 cell.

## Seeds
`SEED = 42` for NumPy, Python `random`, PyTorch and all scikit-learn calls (`random_state=42`, including the stratified splits). Final MLP runs use seeds 42, 43, 44.

## Hardware used and expected run time
Intel Core Ultra 7 155H (22 logical cores), 23.4 GB RAM, Windows 11, CPU only. Python 3.14.0, torch 2.15.0+cpu, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5.
Expected run time of the whole notebook: about 45-60 minutes (the MLP runs take 4-15 minutes each depending on CPU load; HistGB about 13 s; logistic regression about 22 s). Metrics reproduce exactly on the same versions; timings vary between runs.

## Rebuilding the splits from the manifest
`artifacts/split_manifest.csv.gz` has columns `orig_row` (position of the row in the concatenation of the eight files in alphabetical file order), `hash` (64-bit `pd.util.hash_pandas_object` of the cleaned feature vector) and `split`. After applying the cleaning of Task 2, selecting rows by `orig_row` gives the exact train/validation/test rows.

## Protocol summary
1. Drop duplicate columns and `Destination Port`, repair labels, flag and clip negatives. 2. Remove exact duplicates, then drop conflicting duplicates. 3. Stratified 70/15/15 split (seed 42). 4. Fit imputer, log1p, constant-feature removal and scaler on train only. 5. Hash check: 0 / 0 / 0 overlaps. 6. Tune on validation PR-AUC only; threshold = maximum F1 on validation; test scored once. 7. The naive pipeline (Task 6) is built from the raw rows separately.
