import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import pickle
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split

import flwr as fl
from flwr.common import (
    Context, Metrics, NDArrays, Scalar,
    Parameters,
    ndarrays_to_parameters, parameters_to_ndarrays,
)


# 1.  Config

WINDOW_SIZE  = 128    # rows per sample  (~1 second at 128 Hz)
STEP_SIZE    = 32     # stride between windows  (75% overlap)

N_ESTIMATORS = 100    # trees each client trains per round
MAX_DEPTH    = 10     # max tree depth (None = unlimited)
NUM_ROUNDS   = 20


# 2.  Load raw data  (no aggregation)

df = pd.read_csv("./cleaned datasets/imu_fall_detection_combined.csv")

ANOMALOUS = {"Falls", "Near_Falls"}
df["Anomaly"] = df["TrialType"].isin(ANOMALOUS).astype(int)
df["Time"]    = pd.to_datetime(df["Time"])

META_COLS   = {"Subject", "TrialType", "TrialFile", "Label", "Anomaly", "Time"}
sensor_cols = [c for c in df.columns if c not in META_COLS and df[c].dtype != "O"]
N_SENSORS   = len(sensor_cols)
INPUT_DIM   = WINDOW_SIZE * N_SENSORS

print(f"Sensor columns  : {N_SENSORS}")
print(f"Window size     : {WINDOW_SIZE} rows  x  {N_SENSORS} sensors  =  {INPUT_DIM} features")
print(f"Model type      : RandomForest  "
      f"(n_estimators={N_ESTIMATORS}  max_depth={MAX_DEPTH})")


# 3.  Sliding window  +  subject partition


def make_windows(subject_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slice one subject's raw sensor rows into overlapping windows.

    Returns:
      X : (n_windows, WINDOW_SIZE * N_SENSORS)   flattened
      y : (n_windows,)  binary labels
    """
    sub = (df[df["Subject"] == subject_id]
           .sort_values("Time")
           .reset_index(drop=True))

    vals   = sub[sensor_cols].values.astype(np.float32)
    labels = sub["Anomaly"].values

    X_wins, y_wins = [], []
    for start in range(0, len(vals) - WINDOW_SIZE, STEP_SIZE):
        end    = start + WINDOW_SIZE
        window = vals[start:end]
        label  = int(labels[start:end].mean() > 0.5)
        X_wins.append(window.flatten())
        y_wins.append(label)

    return (
        np.array(X_wins, dtype=np.float32),
        np.array(y_wins, dtype=np.int32),
    )


ALL_SUBJECTS   = sorted(df["Subject"].unique())
HELD_OUT       = ALL_SUBJECTS[-1]           # "sub9" - never trains
TRAIN_SUBJECTS = [s for s in ALL_SUBJECTS if s != HELD_OUT]
NUM_CLIENTS    = len(TRAIN_SUBJECTS)

for s in ALL_SUBJECTS:
    X_s, y_s = make_windows(s)
    print(f"  {s:>6}  windows={len(X_s):>5}  fall_ratio={y_s.mean():.1%}")

print(f"\nHeld-out : {HELD_OUT}   Training clients : {TRAIN_SUBJECTS}\n")


# 4.  Scaler  +  held-out data for server-side evaluation


_X_all_train = np.concatenate(
    [make_windows(s)[0] for s in TRAIN_SUBJECTS], axis=0
)
global_eval_scaler = StandardScaler().fit(_X_all_train)
del _X_all_train

_X_held_raw, y_held = make_windows(HELD_OUT)
X_held = global_eval_scaler.transform(_X_held_raw).astype(np.float32)
print(f"Held-out windows : {len(X_held)}  fall_ratio={y_held.mean():.1%}")


def get_client_data(
    subject_id: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build train/test arrays for one FL client.
    Scaler is fit on the client's OWN training windows only.
    """
    X_raw, y = make_windows(subject_id)

    X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, stratify=y, random_state=42,
    )

    client_scaler = StandardScaler().fit(X_tr_raw)
    X_train = client_scaler.transform(X_tr_raw).astype(np.float32)
    X_test  = client_scaler.transform(X_te_raw).astype(np.float32)

    return X_train, y_train, X_test, y_test


# 5.  Serialisation helpers


def rf_to_ndarrays(rf: RandomForestClassifier) -> NDArrays:
    return [np.frombuffer(pickle.dumps(rf), dtype=np.uint8)]


def ndarrays_to_rf(params: NDArrays) -> RandomForestClassifier:
    return pickle.loads(params[0].tobytes())


# 6.  Training & evaluation helpers


def train_local_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        class_weight="balanced",   # handles imbalanced fall / non-fall ratio
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate_rf(
    rf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[float, float, float]:
    if len(X_test) == 0:
        return 0.0, 0.0, 0.5

    probs = rf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    try:
        loss = log_loss(y_test, probs)
    except Exception:
        loss = 0.0

    acc = float((preds == y_test).mean())

    try:
        auc = roc_auc_score(y_test, probs)
        if np.isnan(auc):
            auc = 0.5
    except ValueError:
        auc = 0.5

    return loss, acc, auc


# 7.  Server-side evaluation on the held-out subject


def get_server_evaluate_fn():
    def evaluate(
        server_round: int,
        parameters:   NDArrays,
        config:       Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        try:
            rf = ndarrays_to_rf(parameters)
            loss, acc, auc = evaluate_rf(rf, X_held, y_held)
        except Exception:
            return None

        print(
            f"  [Global / {HELD_OUT}]  "
            f"round={server_round:>2}  loss={loss:.4f}  acc={acc:.4f}  auc={auc:.4f}"
        )
        return loss, {"accuracy": acc, "auc": auc}
    return evaluate


# 8.  Flower Client


class FallDetectionClient(fl.client.NumPyClient):
    def __init__(self, subject_id: str):
        self.subject_id = subject_id
        self.rf: Optional[RandomForestClassifier] = None
        self.X_train, self.y_train, self.X_test, self.y_test = get_client_data(subject_id)
        print(
            f"  Client [{subject_id}]  "
            f"train={len(self.X_train):>5}  test={len(self.X_test):>4}  "
            f"fall_ratio={self.y_train.mean():.1%}"
        )

    def get_parameters(self, config: Dict) -> NDArrays:
        if self.rf is None:
            self.rf = train_local_rf(self.X_train, self.y_train)
        return rf_to_ndarrays(self.rf)

    def fit(self, parameters: NDArrays, config: Dict) -> Tuple[NDArrays, int, Dict]:
        # Tree pooling: always train a fresh local RF each round;
        # global parameters are not used here (no gradient fine-tuning).
        self.rf = train_local_rf(self.X_train, self.y_train)
        return rf_to_ndarrays(self.rf), len(self.X_train), {}

    def evaluate(self, parameters: NDArrays, config: Dict) -> Tuple[float, int, Dict]:
        # Evaluate the global (pooled) forest on this client's local test split.
        try:
            global_rf = ndarrays_to_rf(parameters)
            loss, acc, auc = evaluate_rf(global_rf, self.X_test, self.y_test)
        except Exception:
            loss, acc, auc = 0.0, 0.0, 0.5
        return loss, len(self.X_test), {"accuracy": acc, "auc": auc}


# 9.  FedForest strategy  (tree-pooling aggregation)


class FedForest(fl.server.strategy.FedAvg):
    """
    Overrides aggregate_fit to pool trees from all clients instead of
    averaging neural-network weights.
    """

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple],
        failures,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        all_estimators = []
        ref_rf: Optional[RandomForestClassifier] = None

        for _, fit_res in results:
            client_rf = ndarrays_to_rf(parameters_to_ndarrays(fit_res.parameters))
            all_estimators.extend(client_rf.estimators_)
            if ref_rf is None:
                ref_rf = client_rf   # keep one fitted RF as attribute template

        # Build global RF by merging all trees
        global_rf = RandomForestClassifier(n_estimators=len(all_estimators))
        global_rf.estimators_    = all_estimators
        global_rf.classes_       = ref_rf.classes_
        global_rf.n_classes_     = ref_rf.n_classes_
        global_rf.n_features_in_ = ref_rf.n_features_in_
        global_rf.n_outputs_     = ref_rf.n_outputs_
        # Copy estimator template for sklearn internal validation
        for attr in ("estimator_", "base_estimator_"):
            if hasattr(ref_rf, attr):
                setattr(global_rf, attr, getattr(ref_rf, attr))

        print(
            f"  [FedForest]  round={server_round:>2}  "
            f"total_trees={len(all_estimators)}"
        )
        return ndarrays_to_parameters(rf_to_ndarrays(global_rf)), {}


# 10. Aggregation helpers


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    total   = sum(n for n, _ in metrics)
    agg_acc = sum(n * m["accuracy"] for n, m in metrics) / total
    agg_auc = sum(n * m["auc"]      for n, m in metrics) / total
    return {"accuracy": agg_acc, "auc": agg_auc}


# 11. FL Simulation


def client_fn(context: Context) -> fl.client.Client:
    partition_id = context.node_config["partition-id"]
    subject = TRAIN_SUBJECTS[int(partition_id)]
    return FallDetectionClient(subject).to_client()


# Build initial parameters from the first client so Flower has a valid RF
# before round 1 (avoids cold-start evaluate_fn failure).
_init_X, _init_y, _, _ = get_client_data(TRAIN_SUBJECTS[0])
_init_rf = train_local_rf(_init_X, _init_y)
initial_parameters = ndarrays_to_parameters(rf_to_ndarrays(_init_rf))
del _init_X, _init_y, _init_rf


strategy = FedForest(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=NUM_CLIENTS,
    min_available_clients=NUM_CLIENTS,
    initial_parameters=initial_parameters,
    evaluate_fn=get_server_evaluate_fn(),
    evaluate_metrics_aggregation_fn=weighted_average,
)


if __name__ == "__main__":
    print(f"\n{'='*65}")
    print(f" FL Simulation  |  model=RandomForest  "
          f"window={WINDOW_SIZE}  step={STEP_SIZE}  rounds={NUM_ROUNDS}")
    print(f" Training clients : {NUM_CLIENTS}   Held-out : {HELD_OUT}")
    print(f"{'='*65}\n")

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0},
        ray_init_args={"log_to_driver": False},
    )

    # ── Results table ─────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print(f" Training Complete  |  held-out = {HELD_OUT}")
    print("="*65)

    d_accs    = dict(history.metrics_distributed.get("accuracy", []))
    d_aucs    = dict(history.metrics_distributed.get("auc", []))
    ho_losses = dict(history.losses_centralized)
    ho_accs   = dict(history.metrics_centralized.get("accuracy", []))
    ho_aucs   = dict(history.metrics_centralized.get("auc", []))

    print(f"\n{'Rnd':>4}  {'LocalAcc':>9}  {'LocalAUC':>9}  "
          f"{'HeldAcc':>8}  {'HeldAUC':>8}")
    print("-" * 48)
    for rnd in range(1, NUM_ROUNDS + 1):
        print(
            f"{rnd:>4}  "
            f"{d_accs.get(rnd, float('nan')):>9.4f}  "
            f"{d_aucs.get(rnd, float('nan')):>9.4f}  "
            f"{ho_accs.get(rnd, float('nan')):>8.4f}  "
            f"{ho_aucs.get(rnd, float('nan')):>8.4f}"
        )
