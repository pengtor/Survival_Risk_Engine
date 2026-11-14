import pandas as pd
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from results import save_result

TCGA_PATH = "results/tcga_results.csv"

df_train = pd.read_csv("data/metabric/train.csv")
df_test = pd.read_csv("data/metabric/test.csv")
df_tcga = pd.read_csv("data/tcga_brca/cleaned.csv")

clinical_cols = ["age_at_diagnosis", "er_status_Positive", "pr_status_Positive", "her2_status_Positive"]
gene_cols = [c for c in df_tcga.columns if c.startswith("gene_")]
all_cols = clinical_cols + gene_cols
print(len(gene_cols))

clin_scaler = StandardScaler()
df_train[clinical_cols] = clin_scaler.fit_transform(df_train[clinical_cols])
df_test[clinical_cols] = clin_scaler.transform(df_test[clinical_cols])
df_tcga[clinical_cols] = clin_scaler.transform(df_tcga[clinical_cols])

gene_scaler = StandardScaler()
df_train[gene_cols] = gene_scaler.fit_transform(df_train[gene_cols])
df_test[gene_cols] = gene_scaler.transform(df_test[gene_cols])

tcga_gene_scaler = StandardScaler()
df_tcga[gene_cols] = tcga_gene_scaler.fit_transform(df_tcga[gene_cols])

cph = CoxPHFitter(penalizer=0.1)
cph.fit(df_train[clinical_cols + ["time", "event"]], duration_col="time", event_col="event")
score_test = cph.score(df_test[clinical_cols + ["time", "event"]], scoring_method="concordance_index")
score_tcga = cph.score(df_tcga[clinical_cols + ["time", "event"]], scoring_method="concordance_index")
print("Cox (4 clinical):", score_test, score_tcga)
save_result("Cox (4 clinical) - METABRIC test", score_test, path=TCGA_PATH)
save_result("Cox (4 clinical) - TCGA", score_tcga, path=TCGA_PATH)

cph_genes = CoxPHFitter(penalizer=1.0)
cph_genes.fit(df_train[all_cols + ["time", "event"]], duration_col="time", event_col="event")
score_test = cph_genes.score(df_test[all_cols + ["time", "event"]], scoring_method="concordance_index")
score_tcga = cph_genes.score(df_tcga[all_cols + ["time", "event"]], scoring_method="concordance_index")
print("Cox (4 clinical + genes):", score_test, score_tcga)
save_result("Cox (4 clinical + genes) - METABRIC test", score_test, path=TCGA_PATH)
save_result("Cox (4 clinical + genes) - TCGA", score_tcga, path=TCGA_PATH)

y_train = Surv.from_arrays(event=df_train["event"].astype(bool), time=df_train["time"])
y_test = Surv.from_arrays(event=df_test["event"].astype(bool), time=df_test["time"])
y_tcga = Surv.from_arrays(event=df_tcga["event"].astype(bool), time=df_tcga["time"])

rsf = RandomSurvivalForest(
    n_estimators=300,
    min_samples_leaf=15,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42,
)
rsf.fit(df_train[all_cols], y_train)
score_test = rsf.score(df_test[all_cols], y_test)
score_tcga = rsf.score(df_tcga[all_cols], y_tcga)
print("Random survival forest:", score_test, score_tcga)
save_result("Random survival forest - METABRIC test", score_test, path=TCGA_PATH)
save_result("Random survival forest - TCGA", score_tcga, path=TCGA_PATH)
