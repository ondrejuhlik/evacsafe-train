# -*- coding: utf-8 -*-
"""
EvacSafe — MLP surrogate model for tunnel RSET prediction.

Sjednocená struktura s XGBoost_RSET.py. Liší se pouze v:
- Pipeline step (MLPWithDynamicLayers vs XGBRegressor)
- Hyperparametrický prostor
- SHAP explainer (KernelExplainer vs TreeExplainer)
- Threading přepínač (threadpoolctl-only vs n_jobs)

Threading strategie (identická koncepčně pro oba modely, jen jiné API):
- Trénink: BayesSearchCV paralelizuje přes foldy × search iterace (n_jobs=-1);
           každý jednotlivý fit běží na 1 threadu (BLAS limit přes threadpoolctl).
           Tím se zabrání oversubscription a timing je stabilní a férový.
- Inference: vše uvolněno na všechna jádra, realistický throughput.
"""

# ============================================================
# Imports
# ============================================================
import os
import time
import random
import pickle
from rename_stat_suffix import rename_dataframe
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, max_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical

# ============================================================
# 1) Configuration
# ============================================================
MODEL_NAME = "MLP"
MODEL_KEY = "mlp"  # název modelového kroku v Pipeline

REPRODUCIBILITY_SEED = 11
version = 5
data_name = "0_50910_v2"

# === Nested CV parametry ===
N_RS = 1
N_INNER = 5
N_OUTER = 5
N_ITER_SEARCH = 100
SCORING = "neg_mean_absolute_error"

# === Cesty ===
TRAIN_XLSX = f"D:/02_PAPERS/J-IMP_TUNEL/{data_name}.xlsx"
VAL_XLSX = "D:/02_PAPERS/J-IMP_TUNEL/Validation_data.xlsx"

# === Feature names pro SHAP graf (None = použít sloupce DataFrame) ===
FEATURE_NAMES = [
    "LenCong", "CountOccCars", "CountExit", "ExitStep",
    "MaxDistTruck", "MaxDistCar", "WsMin", "PreEvacStd",
    "DistPreEvacMax", "DistWsMin", "ExitOrigin", "MobilityRatio",
    "FlowBottleIndex", "AnalyticalRSET", "ExitDensPressure",
    "PreEvacDensImpact", "PreEvacRSETRatio"
]

# === Výstupní adresáře ===
os.makedirs("./folds", exist_ok=True)

def out(suffix, ext):
    """Sjednocené pojmenování výstupních souborů."""
    return f"{MODEL_NAME}_{suffix}_{data_name}_v{version}.{ext}"

# ============================================================
# 2) Reproducibilita
# ============================================================
def set_all_seeds(seed_value: int):
    random.seed(seed_value)
    np.random.seed(seed_value)
    os.environ["PYTHONHASHSEED"] = str(seed_value)

set_all_seeds(REPRODUCIBILITY_SEED)
#%%
# ============================================================
# 3) Auto-setup (model-specifické pomocné moduly)
# ============================================================
# MLP wrapper musí být v samostatném modulu, jinak pickle uloží odkaz na __main__
# a načítání v jiném scriptu (dashboard, API) selže.
WRAPPER_MODULE = "mlp_wrapper.py"
WRAPPER_CODE = r'''
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.neural_network import MLPRegressor

class MLPWithDynamicLayers(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        n_layers=2,
        n1=256, n2=128, n3=64, n4=32,
        activation="relu",
        solver="adam",
        learning_rate="constant",
        learning_rate_init=1e-3,
        alpha=1e-6,
        batch_size=64,
        max_iter=500,
        random_state=None,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        tol=1e-4,
    ):
        self.n_layers = n_layers
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
        self.n4 = n4
        self.activation = activation
        self.solver = solver
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.alpha = alpha
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.random_state = random_state
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.model_ = None

    def _make_hidden(self):
        sizes = [self.n1, self.n2, self.n3, self.n4]
        n = max(1, min(4, int(self.n_layers)))
        return tuple(int(s) for s in sizes[:n])

    def fit(self, X, y):
        self.model_ = MLPRegressor(
            hidden_layer_sizes=self._make_hidden(),
            activation=self.activation,
            solver=self.solver,
            learning_rate=self.learning_rate,
            learning_rate_init=self.learning_rate_init,
            alpha=self.alpha,
            batch_size=self.batch_size,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=self.early_stopping,
            validation_fraction=self.validation_fraction,
            n_iter_no_change=self.n_iter_no_change,
            tol=self.tol,
        )
        self.model_.fit(X, y)
        self.n_iter_ = getattr(self.model_, "n_iter_", None)
        return self

    def predict(self, X):
        return self.model_.predict(X)
'''
with open(WRAPPER_MODULE, "w", encoding="utf-8") as f:
    f.write(WRAPPER_CODE)
from mlp_wrapper import MLPWithDynamicLayers

# ============================================================
# 4) Načtení dat
# ============================================================
data = pd.read_excel(TRAIN_XLSX)

data = rename_dataframe(data, style='unicode')
FEATURE_NAMES = data.columns
# Explicitní jméno cílového sloupce (robustní k přerovnání sloupců)
y_all = data["RSET"]
X_all = data.drop(["Scenario", "RSET"], axis=1)

print(f"Loaded {len(X_all)} samples × {X_all.shape[1]} features")

# ============================================================
# 5) Pipeline definition
# ============================================================
# MLP nemá n_jobs parametr — threading se řídí pouze přes BLAS thread limit
# nastavený v sekci 7 přes threadpool_limits.
base_pipe = Pipeline([
    ("qt", QuantileTransformer(
        output_distribution="normal",
        n_quantiles=1000,
        random_state=REPRODUCIBILITY_SEED
    )),
    (MODEL_KEY, MLPWithDynamicLayers(
        random_state=REPRODUCIBILITY_SEED
    ))
])

# ============================================================
# 6) Hyperparametrický prostor
# ============================================================
param_dist = {
    "mlp__n_layers":             Categorical([1, 2, 3]),
    "mlp__n1":                   Integer(32, 128),
    "mlp__n2":                   Integer(16, 64),
    "mlp__n3":                   Integer(8, 32),
    "mlp__activation":           Categorical(["relu"]),
    "mlp__solver":               Categorical(["adam"]),
    "mlp__learning_rate":        Categorical(["adaptive"]),
    "mlp__learning_rate_init":   Real(1e-4, 1e-2, prior="log-uniform"),
    "mlp__alpha":                Real(1e-5, 1e-3, prior="log-uniform"),
    "mlp__batch_size":           Categorical([256, 512]),
    "mlp__max_iter":             Integer(100, 300),
    "mlp__early_stopping":       Categorical([True]),
    "mlp__validation_fraction":  Real(0.1, 0.2),
    "mlp__n_iter_no_change":     Integer(5, 15),
    "mlp__tol":                  Real(1e-4, 1e-3, prior="log-uniform"),
}

# ============================================================
# 7) Nested CV + BayesSearchCV
# ============================================================
# Limit BLAS na 1 thread — každý jednotlivý MLP fit single-thread.
# BayesSearchCV paralelizuje přes (outer × inner × search_iter), takže
# multi-thread per fit by způsobil oversubscription.
threadpool_limits(limits=1)

runs_summary = []
params_per_run = []
fold_rows = []

for rs in range(N_RS):
    t0 = time.time()
    print(f"\n==== RS {rs} (Bayes Search) ====")

    inner_cv = KFold(n_splits=N_INNER, shuffle=True, random_state=rs)
    outer_cv = KFold(n_splits=N_OUTER, shuffle=True, random_state=rs)

    r2_tr, r2_te, me_tr, me_te, mae_tr, mae_te = [], [], [], [], [], []
    oof_predictions = []

    for fold_id, (train_idx, test_idx) in enumerate(outer_cv.split(X_all), start=1):
        X_train = X_all.iloc[train_idx, :]
        y_train = y_all.iloc[train_idx]
        X_test  = X_all.iloc[test_idx, :]
        y_test  = y_all.iloc[test_idx]

        clf = BayesSearchCV(
            estimator=base_pipe,
            search_spaces=param_dist,
            n_iter=N_ITER_SEARCH,
            cv=inner_cv,
            scoring=SCORING,
            n_jobs=-1,  # paralelizace na úrovni CV (každý fit je single-thread)
            verbose=3,
            refit=True,
            random_state=rs
        )

        # === Měření doby tréninku foldu ===
        fold_t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        fold_train_time = time.perf_counter() - fold_t0

        best_pipe = clf.best_estimator_

        y_pred_tr = best_pipe.predict(X_train)
        y_pred_te = best_pipe.predict(X_test)

        r2_tr.append(r2_score(y_train, y_pred_tr))
        r2_te.append(r2_score(y_test,  y_pred_te))
        me_tr.append(max_error(y_train, y_pred_tr))
        me_te.append(max_error(y_test,  y_pred_te))
        mae_tr.append(mean_absolute_error(y_train, y_pred_tr))
        mae_te.append(mean_absolute_error(y_test,  y_pred_te))

        # Uložení fold modelu
        fold_path = f"./folds/{MODEL_NAME}_fold_F{fold_id}_rs{rs}_{data_name}_v{version}.pkl"
        with open(fold_path, "wb") as f:
            pickle.dump(best_pipe, f)

        fold_rows.append({
            "rs": rs,
            "outer_fold": fold_id,
            "r2_train": r2_tr[-1],
            "r2_test":  r2_te[-1],
            "me_train": me_tr[-1],
            "me_test":  me_te[-1],
            "mae_train": mae_tr[-1],
            "mae_test":  mae_te[-1],
            "fold_train_time_sec": fold_train_time,
            "fold_train_time_min": fold_train_time / 60.0,
            "best_params": clf.best_params_
        })

        oof_predictions.append(pd.DataFrame({
            "y_true": y_test.values,
            "y_pred": y_pred_te
        }, index=X_test.index))

        print(f"  Fold {fold_id}: train time = {fold_train_time:.1f} s "
              f"({fold_train_time/60.0:.2f} min), MAE_test = {mae_te[-1]:.3f}")

    # === Analýza extrémních chyb ===
    df_all_oof = pd.concat(oof_predictions)
    df_all_oof["error"] = df_all_oof["y_pred"] - df_all_oof["y_true"]
    df_all_oof["abs_error"] = df_all_oof["error"].abs()

    df_errors = df_all_oof.join(X_all)
    if "Scenario" in data.columns:
        df_errors = df_errors.join(data[["Scenario"]])
    df_errors_sorted = df_errors.sort_values(by="abs_error", ascending=False)
    df_errors_sorted.to_csv(out(f"prediction_errors_rs{rs}", "csv"), index=True)

    print(f"\n--- TOP 10 chyb (RS {rs}) ---")
    cols_to_show = ([c for c in ["Scenario", "y_true", "y_pred", "error", "abs_error"]
                     if c in df_errors_sorted.columns]
                    + list(X_all.columns[:5]))
    print(df_errors_sorted[cols_to_show].head(10))

    # === Per-RS souhrn ===
    fold_times = [fr["fold_train_time_sec"] for fr in fold_rows if fr["rs"] == rs]
    runs_summary.append({
        "rs": rs,
        "r2_train_mean": np.mean(r2_tr),
        "r2_train_std":  np.std(r2_tr, ddof=1) if len(r2_tr) > 1 else 0.0,
        "r2_test_mean":  np.mean(r2_te),
        "r2_test_std":   np.std(r2_te, ddof=1) if len(r2_te) > 1 else 0.0,
        "mae_test_mean": np.mean(mae_te),
        "mae_test_std":  np.std(mae_te, ddof=1) if len(mae_te) > 1 else 0.0,
        "me_test_mean":  np.mean(me_te),
        "me_test_std":   np.std(me_te, ddof=1) if len(me_te) > 1 else 0.0,
        "time_min": (time.time() - t0) / 60.0,
        "fold_train_time_mean_min":  np.mean(fold_times) / 60.0,
        "fold_train_time_std_min":   np.std(fold_times, ddof=1) / 60.0 if len(fold_times) > 1 else 0.0,
        "fold_train_time_min_min":   np.min(fold_times) / 60.0,
        "fold_train_time_max_min":   np.max(fold_times) / 60.0,
        "fold_train_time_total_min": np.sum(fold_times) / 60.0
    })
    params_per_run.append({"rs": rs, **fold_rows[-1]["best_params"]})

runs_df = pd.DataFrame(runs_summary).sort_values("mae_test_mean")
folds_df = pd.DataFrame(fold_rows)
params_df = pd.DataFrame(params_per_run)

runs_df.to_csv(out("summary", "csv"), index=False)
folds_df.to_csv(out("folds", "csv"), index=False)

print("\n=== Agregace přes RS (podle MAE_test_mean) ===")
print(runs_df[["rs", "r2_test_mean", "r2_test_std", "mae_test_mean", "mae_test_std", "time_min"]])
print("\n=== Statistika doby tréninku foldů ===")
print(runs_df[["rs", "fold_train_time_mean_min", "fold_train_time_std_min",
               "fold_train_time_min_min", "fold_train_time_max_min", "fold_train_time_total_min"]])

# === Výběr finálních parametrů ===
best_rs = int(runs_df.iloc[0]["rs"])
best_row = folds_df[folds_df["rs"] == best_rs].sort_values("mae_test").iloc[0]
final_params = best_row["best_params"].copy()
print(f"\nVybraný rs: {best_rs}")
print("Finální hyperparametry:")
for k, v in final_params.items():
    print(f"  {k}: {v}")

# ============================================================
# 8) Finální model na všech datech (s měřením)
# ============================================================
final_params_clean = {k.replace(f"{MODEL_KEY}__", ""): v for k, v in final_params.items()}

final_pipe = Pipeline([
    ("qt", QuantileTransformer(
        output_distribution="normal",
        n_quantiles=1000,
        random_state=REPRODUCIBILITY_SEED
    )),
    (MODEL_KEY, MLPWithDynamicLayers(
        random_state=REPRODUCIBILITY_SEED,
        **final_params_clean
    ))
])

final_t0 = time.perf_counter()
final_pipe.fit(X_all, y_all)
final_train_time = time.perf_counter() - final_t0
print(f"\nDoba finálního tréninku: {final_train_time:.2f} s ({final_train_time/60:.2f} min)")

final_pipe_path = out("pipeline_final", "pkl")
with open(final_pipe_path, "wb") as f:
    pickle.dump(final_pipe, f)
print(f"Finální pipeline uložena: {final_pipe_path}")

#%%

with open(f"./MLP_pipeline_final_0_50910_v2_v5.pkl", "rb") as file:
    final_pipe = pickle.load(file)

def benchmark_inference(pipe, X_sample, n_warmup=20, n_repeat=200, label=""):
    """Inference latency s warm-upem."""
    for _ in range(n_warmup):
        _ = pipe.predict(X_sample)
    times = np.empty(n_repeat, dtype=np.float64)
    for i in range(n_repeat):
        t = time.perf_counter()
        _ = pipe.predict(X_sample)
        times[i] = time.perf_counter() - t
    n_rows = len(X_sample)
    return {
        "label": label,
        "batch_size": n_rows,
        "n_repeat": n_repeat,
        "mean_ms":   times.mean() * 1000,
        "std_ms":    times.std(ddof=1) * 1000,
        "median_ms": np.median(times) * 1000,
        "min_ms":    times.min() * 1000,
        "max_ms":    times.max() * 1000,
        "p95_ms":    np.percentile(times, 95) * 1000,
        "p99_ms":    np.percentile(times, 99) * 1000,
        "throughput_samples_per_s": n_rows / times.mean(),
        "ms_per_sample": (times.mean() * 1000) / n_rows
    }

# Scénáře nasazení EvacSafe:
# - batch=1   ... real-time dispatch (TSK Praha, Eltodo SCADA volání)
# - batch=200 ... Monte Carlo iterace v dashboardu
# - batch=N   ... throughput na celém datasetu
X_sample_1    = X_all.iloc[[0]]
X_sample_200  = X_all.sample(n=min(30, len(X_all)), random_state=REPRODUCIBILITY_SEED)
X_sample_full = X_all

inference_stats = [
    benchmark_inference(final_pipe, X_sample_1,    n_warmup=20, n_repeat=100, label="single_sample"),
    benchmark_inference(final_pipe, X_sample_200,  n_warmup=20, n_repeat=100, label="monte_carlo_200"),
    benchmark_inference(final_pipe, X_sample_full, n_warmup=20, n_repeat=100, label="full_dataset")
]
inference_df = pd.DataFrame(inference_stats)
inference_df.to_csv(out("inference_benchmark", "csv"), index=False)

print("\n=== Inference benchmark ===")
print(inference_df[["label", "batch_size", "mean_ms", "std_ms", "median_ms",
                    "p95_ms", "p99_ms", "throughput_samples_per_s", "ms_per_sample"]]
      .to_string(index=False))



