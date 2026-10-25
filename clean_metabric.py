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


missing = df.isna().sum()
print(missing[missing > 0].sort_values(ascending=False))
print(df.isna().sum().sum())

col_drop_2 = ['tumor_stage', '3-gene_classifier_subtype', 'primary_tumor_laterality']
df = df.drop(columns=col_drop_2)
print(df.shape)

text_cols = ['cellularity', 'type_of_breast_surgery', 'cancer_type_detailed', 'tumor_other_histologic_subtype']
df[text_cols] = df[text_cols].fillna('Unknown')

col_to_fill = ['neoplasm_histologic_grade', 'mutation_count', 'tumor_size']
df[col_to_fill] = df[col_to_fill].fillna(df[col_to_fill].median())
print(df.isna().sum().sum())

start = df.columns.get_loc("brca1")
end = df.columns.get_loc("time")
gene_cols = list(df.columns[start:end])
print(len(gene_cols))

df = df.rename(columns={col: "gene_" + col for col in gene_cols})
print(sum(col.startswith("gene_") for col in df.columns))

text_cols = df.select_dtypes(include="object").columns
print(list(text_cols))

df = pd.get_dummies(df, columns=text_cols, drop_first=True, dtype=int)

print(list(df.select_dtypes(include="object").columns))
print(df.shape)

df.to_csv("data/metabric/cleaned.csv", index=False)

check = pd.read_csv("data/metabric/cleaned.csv")
print(check.shape)
print(check[["time", "event"]].head())
