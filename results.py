import os
import pandas as pd

RESULTS_PATH = "results/metabric_results.csv"


def save_result(model, c_index, path=RESULTS_PATH):
    os.makedirs("results", exist_ok=True)

    if os.path.exists(path):
        df = pd.read_csv(path)
        df = df[df["model"] != model]
        rows = df.to_dict("records")
    else:
        rows = []

    rows.append({"model": model, "c_index": round(c_index, 4)})
