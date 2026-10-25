import pandas as pd

df = pd.read_csv("data/metabric/METABRIC_RNA_Mutation.csv", low_memory=False)
print(df.shape)

gene_start = df.columns.get_loc("brca1")
print("brca1 is at column", gene_start)

print(list(df.columns[:gene_start]))

print(list(df.columns[-10:]))

print(pd.crosstab(df["overall_survival"], df["death_from_cancer"]))

df["time"] = df["overall_survival_months"]
df["event"] = 1 - df["overall_survival"]

print(df["event"].value_counts())

mut_list = [col for col in df.columns if col.endswith("_mut")]
print(len(mut_list))

df = df.drop(columns=mut_list)
print(df.shape)

drop_list = [
    "overall_survival", "overall_survival_months", "death_from_cancer", "patient_id",
    "er_status_measured_by_ihc", "her2_status_measured_by_snp6", "oncotree_code","cancer_type",]

df = df.drop(columns=drop_list)
print(df.shape)

