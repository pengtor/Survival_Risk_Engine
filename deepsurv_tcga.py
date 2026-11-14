import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from models import train_deepsurv
from results import save_result

TCGA_PATH = "results/tcga_results.csv"

torch.manual_seed(42)

df_train = pd.read_csv("data/metabric/train.csv")
df_test = pd.read_csv("data/metabric/test.csv")
df_tcga = pd.read_csv("data/tcga_brca/cleaned.csv")

clinical_cols = ["age_at_diagnosis", "er_status_Positive", "pr_status_Positive", "her2_status_Positive"]
gene_cols = [c for c in df_tcga.columns if c.startswith("gene_")]
all_cols = clinical_cols + gene_cols

df_fit, df_val = train_test_split(
    df_train, test_size=0.2, random_state=42, stratify=df_train["event"]
)

clin_scaler = StandardScaler()
df_fit[clinical_cols] = clin_scaler.fit_transform(df_fit[clinical_cols])
df_val[clinical_cols] = clin_scaler.transform(df_val[clinical_cols])
df_test[clinical_cols] = clin_scaler.transform(df_test[clinical_cols])
df_tcga[clinical_cols] = clin_scaler.transform(df_tcga[clinical_cols])

gene_scaler = StandardScaler()
df_fit[gene_cols] = gene_scaler.fit_transform(df_fit[gene_cols])
df_val[gene_cols] = gene_scaler.transform(df_val[gene_cols])
df_test[gene_cols] = gene_scaler.transform(df_test[gene_cols])

tcga_gene_scaler = StandardScaler()
df_tcga[gene_cols] = tcga_gene_scaler.fit_transform(df_tcga[gene_cols])


def to_tensors(df, cols):
    X = torch.tensor(df[cols].values, dtype=torch.float32)
    time = torch.tensor(df["time"].values, dtype=torch.float32)
    event = torch.tensor(df["event"].values, dtype=torch.float32)
    return X, time, event


X_fit, time_fit, event_fit = to_tensors(df_fit, all_cols)
X_val, time_val, event_val = to_tensors(df_val, all_cols)
X_test, time_test, event_test = to_tensors(df_test, all_cols)
X_tcga, time_tcga, event_tcga = to_tensors(df_tcga, all_cols)

model = train_deepsurv(X_fit, time_fit, event_fit, X_val, time_val, event_val)

with torch.no_grad():
    test_risk = model(X_test)
    tcga_risk = model(X_tcga)

score_test = concordance_index(time_test.numpy(), -test_risk.numpy(), event_test.numpy())
score_tcga = concordance_index(time_tcga.numpy(), -tcga_risk.numpy(), event_tcga.numpy())
print("DeepSurv (4 clinical + genes):", score_test, score_tcga)

save_result("DeepSurv (4 clinical + genes) - METABRIC test", score_test, path=TCGA_PATH)
save_result("DeepSurv (4 clinical + genes) - TCGA", score_tcga, path=TCGA_PATH)
