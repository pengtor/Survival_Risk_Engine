import gzip
import pandas as pd

PATH = "data/sepsis/GSE65682_series_matrix.txt.gz"

expr = pd.read_csv(PATH, sep="\t", comment="!", index_col=0)
print(expr.shape)

sample_ids = []
char_lines = []

with gzip.open(PATH, "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"):
            sample_ids = [x.strip('""') for x in line.strip().split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            char_lines.append([x.strip('"') for x in line.strip().split("\t")[1:]])
        elif line.startswith("!series_matrix_table_begin"):
            break

print(len(sample_ids))
print(len(char_lines))

records = [{} for _ in sample_ids]

for values in char_lines:
    for i, value in enumerate(values):
        if ": " in value:
            key, val = value.split(": ", 1)
            records[i][key.strip()] = val.strip()

clin = pd.DataFrame(records, index=sample_ids)
print(clin.columns.tolist())

clin["time"] = pd.to_numeric(clin["time_to_event_28days"], errors="coerce")
clin["event"] = pd.to_numeric(clin["mortality_event_28days"], errors="coerce")
clin = clin.dropna(subset=["time", "event"])
clin["event"] = clin["event"].astype(int)

clin["age"] = pd.to_numeric(clin["age"], errors="coerce")
clin["age"] = clin["age"].fillna(clin["age"].median())
clin["gender_male"] = (clin["gender"] == "male").astype(int)

clin = clin[["time", "event", "age", "gender_male"]]
print(clin.shape)
print(clin["event"].value_counts())

expr = expr.T
expr = expr.loc[clin.index]

top_probes = expr.var().sort_values(ascending=False).index[:1000]
expr = expr[top_probes]
expr.columns = ["probe_" + str(p) for p in expr.columns]
print(expr.shape)

df = clin.join(expr)
print(df.shape)
print(df.isna().sum().sum())

df.to_csv("data/sepsis/cleaned.csv", index=False)
