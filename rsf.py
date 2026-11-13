import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from results import save_result

df_train = pd.read_csv("data/metabric/train.csv")
df_test = pd.read_csv("data/metabric/test.csv")

feature_cols = [col for col in df_train.columns if col not in ["time", "event", "cohort"]]
print(len(feature_cols))

X_train = df_train[feature_cols]
X_test = df_test[feature_cols]

y_train = Surv.from_arrays(event=df_train["event"].astype(bool), time=df_train["time"])
y_test = Surv.from_arrays(event=df_test["event"].astype(bool), time=df_test["time"])

rsf = RandomSurvivalForest(
    n_estimators=300,
    min_samples_leaf=15,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42,
)
rsf.fit(X_train, y_train)

score_rsf = rsf.score(X_test, y_test)
print("Random survival forest C-index:", score_rsf)

save_result("Random survival forest (clinical + genes)", score_rsf)
