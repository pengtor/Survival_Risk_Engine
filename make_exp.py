import json
import pandas as pd

with open("saved_model/config.json") as f:
    config = json.load(f)

patient = pd.read_csv("data/metabric/test.csv").iloc[0]

example = {
    "age_at_diagnosis": float(patient["age_at_diagnosis"]),
    "er_positive": int(patient["er_status_Positive"]),
    "pr_positive": int(patient["pr_status_Positive"]),
    "her2_positive": int(patient["her2_status_Positive"]),
    "genes": {g.removeprefix("gene_"): float(patient[g]) for g in config["gene_cols"]},
}

with open("example_patient.json", "w") as f:
    json.dump(example, f, indent=2)

print("saved example_patient.json")
print("actual outcome: time =", round(patient["time"], 1), "months, event =", int(patient["event"]))
