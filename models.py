import copy
import torch
import torch.nn as nn
from lifelines.utils import concordance_index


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


def cox_loss(risk, time, event):
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]
    log_cum_risk = torch.logcumsumexp(risk, dim=0)
    return -torch.sum((risk - log_cum_risk) * event) / event.sum()


def train_deepsurv(X_fit, time_fit, event_fit, X_val, time_val, event_val):
    model = DeepSurv(X_fit.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val = 0
    best_state = None
    patience = 30
    epochs_without_improvement = 0

    for epoch in range(500):
        model.train()
        optimizer.zero_grad()
        loss = cox_loss(model(X_fit), time_fit, event_fit)
        loss.backward()
        optimizer.step()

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
    return model
