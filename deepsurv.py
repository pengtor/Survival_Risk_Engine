import pandas as pd
import numpy as np
import torch.nn as nn 
import torch
import copy
from results import save_result
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)

df_train = pd.read_csv("data/metabric/train.csv") 
df_test = pd.read_csv("data/metabric/test.csv")

feature_cols = [col for col in df_train.columns if col not in ["time", "event", "cohort"]]
#print(len(feature_cols))

df_fit, df_val = train_test_split(df_train, test_size=0.2, random_state=42, stratify=df_train["event"])
#print(df_fit)
#print(df_val)

scaler = StandardScaler()

df_fit[feature_cols] = scaler.fit_transform(df_fit[feature_cols])
df_val[feature_cols] = scaler.transform(df_val[feature_cols])
df_test[feature_cols] = scaler.transform(df_test[feature_cols])

#print(df_fit["age_at_diagnosis"].mean())

X_fit = torch.tensor(df_fit[feature_cols].values, dtype=torch.float32)
time_fit = torch.tensor(df_fit["time"].values, dtype=torch.float32)
event_fit = torch.tensor(df_fit["event"].values, dtype=torch.float32)

X_val = torch.tensor(df_val[feature_cols].values, dtype=torch.float32)
time_val = torch.tensor(df_val["time"].values, dtype=torch.float32)
event_val = torch.tensor(df_val["event"].values, dtype=torch.float32)

X_test = torch.tensor(df_test[feature_cols].values, dtype=torch.float32)
time_test = torch.tensor(df_test["time"].values, dtype=torch.float32)
event_test = torch.tensor(df_test["event"].values, dtype=torch.float32)

#print(X_fit.shape)
#print(X_val.shape)
#print(X_test.shape)

class DeepSurv(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
                nn.Linear(n_features, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(32, 1),
                )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# print(DeepSurv(537)(X_fit).shape)

def cox_loss(risk, time, event):    
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]

    log_cum_risk = torch.logcumsumexp(risk, dim=0) 
    return -torch.sum((risk - log_cum_risk) * event) / event.sum()

#print(cox_loss(DeepSurv(537)(X_fit), time_fit, event_fit))

model = DeepSurv(X_fit.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr= 1e-3, weight_decay=1e-4)

best_val = 0
best_state = None
patience = 30
epcohs_without_improvement = 0

for epoch in range(500):
    #train 
    model.train()
    optimizer.zero_grad()
    risk = model(X_fit)
    loss = cox_loss(risk, time_fit, event_fit)
    loss.backward()
    optimizer.step()
    #validation
    model.eval()
    with torch.no_grad():
        val_risk = model(X_val)
    val_c = concordance_index(time_val.numpy(), -val_risk.numpy(), event_val.numpy())
    
    if val_c > best_val:
        best_val = val_c
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epoch % 10 == 0:
        print(f"epoch {epoch}: loss {loss.item():.4f}, validation C-index {val_c:.3f}")

    if epochs_without_improvement >= patience:
        print(f"stopped at epoch {epoch}")
        break

print("best validation C-index:", best_val)

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_risk = model(X_test)

test_c = concordance_index(time_test.numpy(), -test_risk.numpy(), event_test.numpy())
print("DeepSurv test C-index:", test_c)

save_result("DeepSurv (clinical + genes)", test_c)


        
