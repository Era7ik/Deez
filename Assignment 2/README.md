# DLC Assignment 2 (team Deez): CNN for phishing URLs and LSTM for HDFS log anomalies

**Participants:** Yerassyl Duisembay (240679@astanait.edu.kz), Aldiyar Askar (241287@astanait.edu.kz), Anuar Bogis (242110@astanait.edu.kz)
Repository: https://github.com/Era7ik/Deez

Label in all code: **1 = phishing / anomaly, 0 = legitimate / normal**. Seed: 42 everywhere.

## Contents
| Item | Purpose |
|---|---|
| `part1_phishing.ipynb` | Part 1: data, domain split, TF-IDF baseline, character CNN, red team |
| `part2_logs.ipynb` | Part 2: sequences, block split, count baseline, LSTM, order test, three explained blocks |
| `part3_handover.ipynb` | Part 3: runs `predict.py`, forecast, live triage helper |
| `predict.py` | Scores a CSV with a column `url` or `events`; adds `score` and `alert` |
| `models/` | `cnn_url.pt`, `rnn_logs.pt`, `baseline_tfidf.joblib`, `baseline_counts.joblib`, `thresholds.json` (2.7 MB in total) |
| `redteam_urls.csv`, `redteam_urls_scored.csv` | The 10 red-team URLs and their scores |
| `sample_blocks.csv`, `sample_blocks_scored.csv` | 20 random test blocks and their scores |
| `artifacts/` | Split manifests, training histories, every number quoted in the report (`results_part1/2/3.json`) |
| `figures/` | Plots made by the notebooks |
| `DLC_A2_Deez_report.pdf` | The report with Appendix A (evidence) and Appendix B (contributions) |

## 1. Put the datasets here (not included in the archive)
```
data/
    PhiUSIIL_Phishing_URL_Dataset.csv    https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
    Event_traces.csv                     https://zenodo.org/records/8196385  -> HDFS_v1.zip, folder "preprocessed"
    anomaly_label.csv                    same folder
    HDFS.log_templates.csv               same folder
```
Another folder can be set with the environment variable `DLC_DATA`. `part2_logs.ipynb` also writes `data/test_blocks.csv` (our test split), which Part 3 needs.

## 2. Install (Python 3.13, Windows PowerShell)
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
The separate torch line is needed on Windows ARM64, because the ARM wheel is only on the PyTorch index. It also works on Intel and AMD.

## 3. Run order
```powershell
.venv\Scripts\python.exe -m notebook
```
Open and run (Kernel > Restart & Run All): **1.** `part1_phishing` **2.** `part2_logs` **3.** `part3_handover`.
Part 2 reads the CNN threshold saved by Part 1, and Part 3 needs the results of both.

To score new data only (no training and no datasets needed):
```powershell
.venv\Scripts\python.exe predict.py redteam_urls.csv redteam_urls_scored.csv
```

## Split manifests
* `artifacts/split_manifest_urls.csv.gz`: `csv_row` = row position in the PhiUSIIL file (from 0), `split`.
* `artifacts/split_manifest_blocks.csv.gz`: `BlockId`, `split` for the 150,000 sampled blocks.

## Environment of the stored run
Linux, 2 CPU cores, no GPU, Python 3.13.18. Part 1 took about 3.5 minutes, Part 2 about 2.5 minutes, Part 3 about 10 seconds.
A second run on the same machine gave identical results. On another CPU the last digits can differ slightly.

## Protocol
1. Test data is separated first: by domain for URLs, by block for logs. 2. Vocabularies, L, TF-IDF and counts use train only.
3. C, epoch and thresholds (maximum F1) use validation only. 4. Models and thresholds are fixed before the test split is scored.
URLs are handled as text and are never opened or resolved.
