import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from models import train_deepsurv

torch.manual_seed(42)

df_train = pd.read_csv("data/metabric/train.csv")
tcga_cols = pd.read_csv("data/tcga_brca/cleaned.csv", nrows=1).columns
clinical_cols = ["age_at_diagnosis", "er_status_Positive", "pr_status_Positive", "her2_status_Positive"]
gene_cols = [c for c in tcga_cols if c.startswith("gene_")]
all_cols = clinical_cols + gene_cols
#print(len(all_cols))

df_fit, df_val = train_test_split(df_train, test_size=0.2, random_state=42, stratify=df_train["event"]), the same as always.

scaler = StandardScaler()

scaler.fit_transform(df_fit[all_cols])
scaler.transform(df_val[all_cols])

def to_tensors(d):
    X = torch.tensor(df[all_cols].values, dtype=torch.float32)
    time = torch.tensor(df["time"].values, dtype=torch.float32)
    event = torch.tensor(df["event"].values, dtype=torch.float32)
    return X, time, event

X_fit, time_fit, event_fit = to_tensors(df_fit)
X_val, time_val, event_val = to_tensors(df_val)

model = train_deepsurv(X_fit, time_fit, event_fit, X_val, time_val, event_val)

X_all = torch.tensor(scaler.transform(df_train[all_cols]), dtype=torch.float32)
with torch.no_grad():
    risks = model(X_all)
train_risks = np.sort(risks.numpy())

os.makedirs("saved_model", exist_ok=True)
torch.save(model.state_dict(), "saved_model/deepsurv.pt")
joblib.dump(scaler, "saved_model/scaler.joblib")
np.save("saved_model/train_risks.npy", train_risks)

config = {
    "clinical_cols": clinical_cols,
    "gene_cols": gene_cols,
    "n_features": len(all_cols),
}
with open("saved_model/config.json", "w") as f:
    json.dump(config, f)

print("saved model with", len(all_cols), "features")
