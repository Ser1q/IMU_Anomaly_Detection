# Federated vs centralized Random Forest for IMU fall detection

This repository compares a federated Random Forest, trained in Flower with one client per person, against a centralized Random Forest on wearable IMU data. Both models are tested on a person who never took part in training. The work was done as a research assistant in Prof. Adnan Yazici's group at Nazarbayev University.

## Result

Held-out subject: sub9, never used in training.

| Metric | Centralized RF | Federated RF (FedForest) | Difference |
|---|---:|---:|---:|
| Accuracy | 0.8956 | 0.8031 | -0.0925 |
| ROC-AUC | 0.9516 | 0.8710 | -0.0806 |
| Log-loss | 0.3068 | 0.5131 | +0.2063 |

Federated training lost about 9 percentage points of accuracy, 80.3% against 89.6%. Each client sees only one person's movements, so its trees do not learn how people differ from each other. The centralized model sees all nine training subjects at once.

## Setup

Python 3.10 or later.

```bash
git clone https://github.com/Ser1q/IMU_Anomaly_Detection.git
cd IMU_Anomaly_Detection
pip install pandas numpy scikit-learn openpyxl "flwr[simulation]"
```

## Data

The data are IMU recordings from 10 subjects of daily activities, falls and near falls. The scripts expect each subject's Excel files in three folders:

```
raw dataset/
  sub1/ ADLs/*.xlsx  Falls/*.xlsx  Near_Falls/*.xlsx
  ...
  sub10/
```

The raw files are not included in this repository.

## How to run

1. Merge the raw Excel files into one CSV:

```bash
python data_cleaning.py
mkdir -p "cleaned datasets"
mv imu_fall_detection_combined.csv "cleaned datasets/"
```

On the first run, `data_cleaning.py` saves the CSV and then stops with a file-not-found error, because its last lines read the CSV from `cleaned datasets/`. The CSV is already saved at that point, so move it and go on.

2. Federated run in Flower:

```bash
python federated_fall_detection.py
```

It prints per-round accuracy and ROC-AUC on the clients and on the held-out subject.

3. Centralized baseline. The script for the centralized numbers is not in this repository yet. That run fits one Random Forest with the same settings on all windows from the nine training subjects, with one scaler, and tests it on sub9.

## Setup details

| Setting | Value |
|---|---|
| Subjects | 10, one held out (sub9), 9 federated clients |
| Input | 63 IMU channels, windows of 128 rows with a stride of 32 rows, flattened |
| Label | 1 if most rows in the window come from a Falls or Near_Falls trial, else 0 |
| Model | RandomForest, 100 trees, max_depth 10, class_weight balanced |
| Federated aggregation | FedForest, the server pools every client's trees (9 x 100 = 900 trees) |
| Rounds | 20 |
| Scaling | centralized uses one scaler on all training windows, each federated client fits its own |

## Why the federated result does not change after round 1

A Random Forest has no weights to average. Each client grows the same trees every round from the same data and seed, so the pooled forest is identical from round 1 to round 20. The per-round table shows this.

| Round | Client accuracy | Client ROC-AUC | Held-out accuracy | Held-out ROC-AUC |
|---|---:|---:|---:|---:|
| 0 (initial) | | | 0.7208 | 0.7874 |
| 1 | 0.8344 | 0.9617 | 0.8031 | 0.8710 |
| 2 to 20 | 0.8344 | 0.9617 | 0.8031 | 0.8710 |

## Limitations

- One held-out subject and one seed. The gap may differ for other people.
- The comparison uses a tree model, which gains nothing from more rounds. A neural model with FedAvg is the next test.
- `main.ipynb` is an earlier experiment on the same data, with trial-level features and a comparison of Random Forest, logistic regression and LLM predictions. It is not needed for the results above.

## Files

```
data_cleaning.py             merges raw Excel files into one CSV
federated_fall_detection.py  Flower simulation of the federated Random Forest
main.ipynb                   earlier trial-level experiment
```
