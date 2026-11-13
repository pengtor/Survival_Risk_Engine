import os
import pandas as pd

RESULTS_PATH = "results/metabric_results.csv"


def save_result(model, c_index):
    os.makedirs("results", exist_ok=True)

    if os.path.exists(RESULTS_PATH):
        df = pd.read_csv(RESULTS_PATH)
        df = df[df["model"] != model]
        rows = df.to_dict("records")
    else:
        rows = []

    rows.append({"model": model, "c_index": round(c_index, 4)})
    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
