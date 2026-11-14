import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from models import train_deepsurv
from results import save_result

torch.manual_seed(42)

df_train = pd.read_csv("data/metabric/train.csv")
df_test = pd.read_csv("data/metabric/test.csv")

feature_cols = [col for col in df_train.columns if col not in ["time", "event", "cohort"]]
print(len(feature_cols))

df_fit, df_val = train_test_split(
    df_train, test_size=0.2, random_state=42, stratify=df_train["event"]
)

scaler = StandardScaler()
df_fit[feature_cols] = scaler.fit_transform(df_fit[feature_cols])
df_val[feature_cols] = scaler.transform(df_val[feature_cols])
df_test[feature_cols] = scaler.transform(df_test[feature_cols])


def to_tensors(df, cols):
    X = torch.tensor(df[cols].values, dtype=torch.float32)
    time = torch.tensor(df["time"].values, dtype=torch.float32)
    event = torch.tensor(df["event"].values, dtype=torch.float32)
    return X, time, event


X_fit, time_fit, event_fit = to_tensors(df_fit, feature_cols)
X_val, time_val, event_val = to_tensors(df_val, feature_cols)
X_test, time_test, event_test = to_tensors(df_test, feature_cols)

model = train_deepsurv(X_fit, time_fit, event_fit, X_val, time_val, event_val)

with torch.no_grad():
    test_risk = model(X_test)

test_c = concordance_index(time_test.numpy(), -test_risk.numpy(), event_test.numpy())
print("DeepSurv test C-index:", test_c)

save_result("DeepSurv (clinical + genes)", test_c)
