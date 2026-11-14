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
            sample_ids = [x.strip('""') for x in line.strip()split("\t")[1:]]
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
