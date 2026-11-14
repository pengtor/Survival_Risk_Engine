import pandas as pd

expr = pd.read_csv("data/tcga_brca/HiSeqV2.gz", sep="\t", index_col=0)
surv = pd.read_csv("data/tcga_brca/BRCA_survival.txt", sep="\t")
clin = pd.read_csv("data/tcga_brca/BRCA_clinicalMatrix.txt", sep="\t")

print(expr.shape)
print(surv.shape)
print(clin.shape)

expr = expr.T
expr = expr[expr.index.str.endswith("-01")]

surv = surv[surv["sample"].str.endswith("-01")].copy()
surv["event"] = surv["OS"]
surv["time"] = surv["OS.time"] / 30.44
surv = surv.dropna(subset=["time", "event"])
surv["event"] = surv["event"].astype(int)
surv = surv[["sample", "time", "event"]]
print(surv["event"].value_counts())

clinical_map = {
    "age_at_initial_pathologic_diagnosis": "age_at_diagnosis",
    "breast_carcinoma_estrogen_receptor_status": "er_status_Positive",
    "breast_carcinoma_progesterone_receptor_status": "pr_status_Positive",
    "lab_proc_her2_neu_immunohistochemistry_receptor_status": "her2_status_Positive",
}

clin = clin[clin["sampleID"].str.endswith("-01")]
clin = clin[["sampleID"] + list(clinical_map.keys())].rename(columns=clinical_map)

for col in ["er_status_Positive", "pr_status_Positive", "her2_status_Positive"]:
    clin[col] = clin[col].map({"Positive": 1, "Negative": 0})
    clin[col] = clin[col].fillna(clin[col].mode()[0])

clin["age_at_diagnosis"] = clin["age_at_diagnosis"].fillna(clin["age_at_diagnosis"].median())
print(clin.isna().sum())

expr.columns = ["gene_" + g.lower() for g in expr.columns]
expr = expr.loc[:, ~expr.columns.duplicated()]

metabric = pd.read_csv("data/metabric/train.csv", nrows=1)
metabric_genes = [c for c in metabric.columns if c.startswith("gene_")]
shared_genes = [g for g in metabric_genes if g in expr.columns]
print(len(shared_genes))

expr = expr[shared_genes]
expr.index.name = "sample"
expr = expr.reset_index()

df = expr.merge(surv, on="sample").merge(clin, left_on="sample", right_on="sampleID")
df = df.drop(columns=["sample", "sampleID"])

print(df.shape)
print(df.isna().sum().sum())

df.to_csv("data/tcga_brca/cleaned.csv", index=False)
