import pandas as pd

df = pd.read_csv("data/metabric/METABRIC_RNA_Mutation.csv", low_memory=False)
print(df.shape)
