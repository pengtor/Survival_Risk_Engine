import pandas as pd 
from sklearn.model_selection import train_test_split

df = pd.read_csv('data/metabric/cleaned.csv')
print(df.shape)

df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["event"])

print(df_train.shape)
print(df_train["event"].mean())
print(df_test.shape)
print(df_test["event"].mean())

df_train.to_csv("data/metabric/train.csv", index=False)
df_test.to_csv("data/metabric/test.csv", index=False)

