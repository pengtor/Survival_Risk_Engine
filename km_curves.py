import pandas as pd
import matplotlib.pyplot as plt 
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test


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

er_neg = df[df["er_status_Positive"] == 0]
er_pos = df[df["er_status_Positive"] == 1]

res = logrank_test(
    er_neg["time"], er_pos["time"],
    event_observed_A=er_neg["event"],
    event_observed_B=er_pos["event"],
)

print("ER log-rank p-value:", res.p_value)

print(df["neoplasm_histologic_grade"].unique()) 

plt.figure()

for grade in sorted(df["neoplasm_histologic_grade"].unique()):
    group = df[df["neoplasm_histologic_grade"] == grade]

    kmf = KaplanMeierFitter()
    kmf.fit(group["time"], event_observed=group["event"],
            label=f"Grade {int(grade)} (n={len(group)})")
    kmf.plot_survival_function()

plt.title("Survival by Tumour Grade")
plt.xlabel("Time (months)")
plt.ylabel("Survival Probability")
plt.xlim(0, 300)
plt.savefig("images/km_grade.png")

res_grade = multivariate_logrank_test(
    df["time"],
    df["neoplasm_histologic_grade"],
    df["event"],
)

print("Grade log-rank p-value:", res_grade.p_value)

plt.figure()

for value, name in [(0, "No chemo"), (1, "Chemo")]:
    group = df[df["chemotherapy"] == value]

    kmf = KaplanMeierFitter()
    kmf.fit(group["time"], event_observed=group["event"],
            label=f"{name} (n={len(group)})")
    kmf.plot_survival_function()

plt.title("Survival by Chemotherapy")
plt.xlabel("Time (months)")
plt.ylabel("Survival Probability")
plt.xlim(0, 300)
plt.savefig("images/km_chemo.png")

no_chemo = df[df["chemotherapy"] == 0]
chemo = df[df["chemotherapy"] == 1]

res_chemo = logrank_test(
    no_chemo["time"], chemo["time"],
    event_observed_A=no_chemo["event"],
    event_observed_B=chemo["event"],
)
print("Chemo log-rank p-value:", res_chemo.p_value)
