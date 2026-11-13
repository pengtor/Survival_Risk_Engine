import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from results import save_result

df_train = pd.read_csv("data/metabric/train.csv")
df_test = pd.read_csv("data/metabric/test.csv")

print(df_train.shape)
print(df_test.shape)

clinical_cols = [col for col in df_train.columns
                 if not col.startswith("gene_") and col not in ["time", "event", "cohort"]]
print(len(clinical_cols))

scaler = StandardScaler()
df_train[clinical_cols] = scaler.fit_transform(df_train[clinical_cols])
df_test[clinical_cols] = scaler.transform(df_test[clinical_cols])
print(df_train["age_at_diagnosis"].mean())

cph = CoxPHFitter(penalizer=0.1)
cph.fit(df_train[clinical_cols + ["time", "event"]], duration_col="time", event_col="event")

score_clinical = cph.score(df_test[clinical_cols + ["time", "event"]], scoring_method="concordance_index")
print("Cox (clinical) C-index:", score_clinical)

save_result("Cox (clinical)", score_clinical)

gene_cols = [col for col in df_train.columns if col.startswith("gene_")]
print(len(gene_cols))

gene_scaler = StandardScaler()
df_train[gene_cols] = gene_scaler.fit_transform(df_train[gene_cols])
df_test[gene_cols] = gene_scaler.transform(df_test[gene_cols])

all_cols = clinical_cols + gene_cols

df_fit, df_val = train_test_split(
    df_train, test_size=0.2, random_state=42, stratify=df_train["event"]
)

best_pen = None
best_val = 0

for pen in [0.1, 0.5, 1.0, 5.0, 10.0]:
    model = CoxPHFitter(penalizer=pen)
    model.fit(df_fit[all_cols + ["time", "event"]], duration_col="time", event_col="event")
    val_score = model.score(df_val[all_cols + ["time", "event"]], scoring_method="concordance_index")
    print(f"penalizer {pen}: validation C-index {val_score:.3f}")

    if val_score > best_val:
        best_pen = pen
        best_val = val_score

print("best penalizer:", best_pen)

cph_genes = CoxPHFitter(penalizer=best_pen)
cph_genes.fit(df_train[all_cols + ["time", "event"]], duration_col="time", event_col="event")

score_genes = cph_genes.score(df_test[all_cols + ["time", "event"]], scoring_method="concordance_index")
print("Cox (clinical + genes) C-index:", score_genes)

save_result("Cox (clinical + genes)", score_genes)
