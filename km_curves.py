import pandas as pd
import matplotlib.pyplot as plt 
from lifelines import KaplanMeierFitter


df =pd.read_csv('data/metabric/cleaned.csv')
print(df.shape)

durations = df["time"]
event_observed = df["event"]

kmf = KaplanMeierFitter()
kmf.fit(durations, event_observed=event_observed, label="All patients (n=1904)")

kmf.plot_survival_function()
plt.title("Kaplan-Meier Survival Curve")
plt.xlabel("Time (months)")
plt.ylabel("Survival Probability")
plt.xlim(0, 300)
plt.savefig("images/km_overall.png")

print("Median Survival Time:", kmf.median_survival_time_)

plt.figure()

for value, name in [(0, "ER negative"), (1, "ER positive")]:
    group = df[df["er_status_Positive"] == value]

    kmf = KaplanMeierFitter()
    kmf.fit(group["time"], event_observed=group["event"],
            label=f"{name} (n={len(group)})")
    kmf.plot_survival_function()

plt.title("Survival by ER Status")
plt.xlabel("Time (months)")
plt.ylabel("Survival Probability")
plt.xlim(0, 300)
plt.savefig("images/km_er_status.png")
