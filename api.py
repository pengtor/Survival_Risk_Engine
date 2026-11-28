import json
import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI
from fastapi import HTTPException
from pydantic import BaseModel
from models import DeepSurv

with open json.load(open("saved_model/config.json")) as f:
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
