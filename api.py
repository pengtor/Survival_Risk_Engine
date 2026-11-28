import json
import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from models import DeepSurv

with open("saved_model/config.json") as f:
    config = json.load(f)

clinical_cols = config["clinical_cols"]
gene_cols = config["gene_cols"]
all_cols = clinical_cols + gene_cols

scaler = joblib.load("saved_model/scaler.joblib")
train_risks = np.load("saved_model/train_risks.npy")

model = DeepSurv(config["n_features"])
model.load_state_dict(torch.load("saved_model/deepsurv.pt"))
model.eval()

app = FastAPI(title="Survival Risk Engine")


class Patient(BaseModel):
    age_at_diagnosis: float
    er_positive: int
    pr_positive: int
    her2_positive: int
    genes: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "n_genes": len(gene_cols)}


@app.post("/predict")
def predict(patient: Patient):
    needed = [g.removeprefix("gene_") for g in gene_cols]
    missing = [g for g in needed if g not in patient.genes]

    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"{len(missing)} genes missing, e.g. {missing[:5]}",
        )

    values = {
        "age_at_diagnosis": patient.age_at_diagnosis,
        "er_status_Positive": patient.er_positive,
        "pr_status_Positive": patient.pr_positive,
        "her2_status_Positive": patient.her2_positive,
    }
    for g in needed:
        values["gene_" + g] = patient.genes[g]

    row = pd.DataFrame([values], columns=all_cols)
    X = torch.tensor(scaler.transform(row), dtype=torch.float32)

    with torch.no_grad():
        risk = model(X).item()

    percentile = float((train_risks < risk).mean() * 100)

    return {
        "risk_score": round(risk, 4),
        "risk_percentile": round(percentile, 1),
        "interpretation": f"Higher predicted risk than {percentile:.0f}% of training patients",
        "disclaimer": "Research demo only. Not for medical use.",
    }
