import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from models import train_deepsurv
from results import save_result

SEPSIS_PATH = "results/sepsis_results.csv"
torch.manual_seed(42)


def to_tensors(d, cols):
    X = torch.tensor(d[cols].values, dtype=torch.float32)
    time = torch.tensor(d["time"].values, dtype=torch.float32)
    event = torch.tensor(d["event"].values, dtype=torch.float32)
    return X, time, event

df = pd.read_csv("data/sepsis/cleaned.csv")

clinical_cols = ["age", "gender_male"]
probe_cols = [c for c in df.columns if c.startswith("probe_")]
all_cols = clinical_cols + probe_cols

print(df.shape)
print(len(probe_cols))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = {
    "Cox (clinical)": [],
    "Cox (clinical + probes)": [],
    "Random survival forest": [],
    "DeepSurv": [],
}

for fold, (train_idx, test_idx) in enumerate(skf.split(df, df["event"])):
    print(f"--- fold {fold + 1} ---")

    df_tr = df.iloc[train_idx].copy()
    df_te = df.iloc[test_idx].copy()

    scaler = StandardScaler()
    df_tr[all_cols] = scaler.fit_transform(df_tr[all_cols])
    df_te[all_cols] = scaler.transform(df_te[all_cols])

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df_tr[clinical_cols + ["time", "event"]], duration_col="time", event_col="event")
    scores["Cox (clinical)"].append(
        cph.score(df_te[clinical_cols + ["time", "event"]], scoring_method="concordance_index")
    )

    cph_all = CoxPHFitter(penalizer=1.0)
    cph_all.fit(df_tr[all_cols + ["time", "event"]], duration_col="time", event_col="event")
    scores["Cox (clinical + probes)"].append(
        cph_all.score(df_te[all_cols + ["time", "event"]], scoring_method="concordance_index")
    )
    y_tr = Surv.from_arrays(event=df_tr["event"].astype(bool), time=df_tr["time"])
    y_te = Surv.from_arrays(event=df_te["event"].astype(bool), time=df_te["time"])

    rsf = RandomSurvivalForest(
        n_estimators=300,
        min_samples_leaf=10,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    rsf.fit(df_tr[all_cols], y_tr)
    scores["Random survival forest"].append(rsf.score(df_te[all_cols], y_te))

    df_fit, df_val = train_test_split(
        df_tr, test_size=0.2, random_state=42, stratify=df_tr["event"]
    )
    X_fit, time_fit, event_fit = to_tensors(df_fit, all_cols)
    X_val, time_val, event_val = to_tensors(df_val, all_cols)
    X_te, time_te, event_te = to_tensors(df_te, all_cols)

    model = train_deepsurv(X_fit, time_fit, event_fit, X_val, time_val, event_val)

    with torch.no_grad():
        risk = model(X_te)

    scores["DeepSurv"].append(
        concordance_index(time_te.numpy(), -risk.numpy(), event_te.numpy())
    )
for name, values in scores.items():
    mean = np.mean(values)
    std = np.std(values)
    print(f"{name}: {mean:.3f} ± {std:.3f}")
    save_result(name, mean, path=SEPSIS_PATH, std=std)
