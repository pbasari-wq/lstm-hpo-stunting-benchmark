# LSTM hyperparameter optimization benchmark for stunting prediction

Code and results for the article *Benchmarking Metaheuristic LSTM Hyperparameter Optimization against Exhaustive Search for Stunting Prediction* (A. Purbasari, R. M. Fikri, A. Zulianto, W. G. Purnama; submitted to IEEE Access).

The study trains every configuration of a six-dimensional LSTM search space (3,375 configurations) and compares a default configuration, the best observed configuration, random search, a Genetic Algorithm (GA), a Clonal Selection Algorithm (CSA) and Ant Colony Optimization (ACO). Every selected configuration is retrained with the same ten seeds, and the arms are compared with a paired child-level bootstrap and equivalence tests.

Script and variable names are in Indonesian, the language the authors work in. The tables below give their meaning.

## What is here

```
src/                         all code (Python)
results/exhaustive_map/      peta_ruang.csv: validation and test metrics of all 3,375 configurations
results/original_runs/       ga_csa_runs.json, aco_runs.json: the 30 metaheuristic runs of the main experiment
results/independent_search/  sim_search.json: 40 independent runs (GA, CSA, ACO, random search) with empty caches
results/predictions/         predicted probabilities of every retrained model, plus labels.csv
results/tables/              the numbers behind Tables 3 to 6 and 8 of the article
setup_workdir.sh             builds a flat working directory in which the scripts run as written
```

### Child-level data

The cohort data (`dataset_v2_a.npz`, 3,258 sequences from 1,715 children, iPosyandu application) are **not** included. They are health records of minors collected under ethics approval and could be re-identified from dates and growth measurements. Researchers can request them from the corresponding author (Ayi Purbasari, pbasari@unpas.ac.id); release requires approval by the data custodian and the ethics committee.

Everything in `results/` can be inspected without the cohort data. `labels.csv` gives, for every validation and test sequence of each partition, the outcome, the stunting status at the last observed visit and a child index that was randomly reassigned for this release, so that the bootstrap and the incident-case analysis can be recomputed from the stored predictions. No original identifier, date or measurement is included.

## Code (`src/`)

| File | Purpose |
|---|---|
| `optimasi.py` | Model, training, fitness, and the GA, CSA, ACO and random-search engines. Final version, md5 `98eda583d4d1d1d2b30b9f0d15451823` (see *ACO correction* below). |
| `varian.py` | Data partitions (`indeks(split)`), feature variants for the ablations, median imputation. |
| `runner.py`, `tugas_a.py`, `tugas_bc.py` | Resumable job runner and job lists: A = ten-seed retraining of every selected configuration; B = ablations and comparison models; C = five extra child-wise partitions. |
| `sim_search.py` | Independent search runs with an empty cache, using the exhaustive map as fitness (no training needed). Writes `sim_search.json` and checks that the winners match the original runs. |
| `analisis_utama.py` | Arm construction, metrics per arm (Table 4), training and search SD. |
| `bootstrap.py` | Paired child-level bootstrap, Holm correction, TOST and margin sensitivity (Table 5). |
| `analisis_lanjut.py` | Comparison models, persistence baseline, incident vs persistent cases, calibration (Table 8, Fig. 7). |
| `analisis_biaya.py` | Search cost and budget-matched random search (Table 6). |
| `analisis_a.py` | Partition stability (Table 3). |
| `analisis_data.py` | Visit intervals, horizon, missingness and region. Needs the raw cohort files (`DATA_DIR`). |
| `hitung_tambahan.py`, `figs.py` | Sensitivity and specificity with child-level CIs (Table 9), calibration data, Figs. 4, 5 and 7. |
| `muat.py` | Helper to load the prediction files. |

### Reproducing

```bash
pip install -r requirements.txt
./setup_workdir.sh /path/to/dataset_v2_a.npz
cd work
python sim_search.py        # search costs, no training
python analisis_utama.py    # writes arm.pkl
python bootstrap.py
python analisis_lanjut.py
python hitung_tambahan.py && python figs.py
```

Retraining from scratch (`python runner.py`) needs the cohort data and takes several CPU hours. Each LSTM trains in 2 to 12 s on a laptop CPU. Store predicted probabilities at full precision: rounding to five decimals moves the F1-optimal threshold.

## Result files

`peta_ruang.csv`, one row per configuration (fitness seed 0, partition seed 42):

| Column | Meaning |
|---|---|
| HL, NL, AF, DO, OP, LR | hidden layers, units per layer, activation of the dense head, dropout, optimizer, learning rate |
| f1_validasi | validation F1 (the fitness) |
| akurasi, sensitivitas, presisi, f1, auc_roc, auc_pr, mcc | test accuracy, sensitivity, precision, F1, AUC-ROC, AUC-PR, MCC |
| n_parameter, epoch, ambang, detik | parameters, epochs trained, F1-optimal threshold from validation, training time in seconds |

Prediction files (`*.jsonl.gz`), one JSON object per trained model: `t` = task (`split`, configuration `k`, training seed `benih`, `varian` = feature variant), `pV` and `pU` = predicted probabilities for the validation and test sequences, in the order of `labels.csv` (`position`). `konfigurasi_a.json` maps each configuration to the arm labels (`BASELINE`, `GA0` to `GA9`, and so on).

`sim_search.json`: per method, ten runs with `konfigurasi` (winner), `bugar` (best validation F1), `generasi` (generations), `n_unik` (unique evaluations), `detik_latih` (summed training time from the map) and `riwayat` (generation, best fitness so far, cumulative unique evaluations).

Variant names: `penuh` = all inputs; `tanpa_statis` = sequence only; `statis_saja` = static only; `statis_terbatas` = without the 19 undated static features.

## ACO correction

An earlier version of `optimasi.py` called `np.random.seed()` inside the training function. ACO draws its candidates from the same NumPy generator, so each new training reset the generator and the ants repeated their proposals. Training results were unaffected; ACO's search behaviour and cost were not. The line was removed on 21 September 2026, all ACO runs were repeated (`aco_runs.json`), and only the corrected version is used in the article. GA and CSA do not use the NumPy generator to choose genes and were not affected.

## Citation

See `CITATION.cff`. Archived on Zenodo: DOI to be added.

## Licence

Code: MIT. Result files: CC BY 4.0.
