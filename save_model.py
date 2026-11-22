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


