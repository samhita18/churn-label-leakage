"""Run every experiment and write results/results.json (about 20 minutes on 2 CPU cores).

    python src/data.py && python src/run.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import data
import features as F
from models import cross_validate, summarise

OUT = Path(__file__).resolve().parents[1] / "results" / "results.json"
CUTOFFS = pd.date_range("2018-10-13", "2018-11-17", freq="7D")
TABLE = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


def evaluate(x, seq, y, groups, **kw):
    p = cross_validate(x, seq, y, groups, **kw)
    return {"rows": len(y), "users": len(set(groups)), "churners": int(y.sum()),
            "models": {m: summarise(y, q, groups) for m, q in p.items()}}


def main():
    res = {}
    e = data.sparkify()
    for name, cancel, recency in (("everything, cancel pages included", True, True),
                                  ("cancel pages removed", False, True),
                                  ("cancel pages and recency removed", False, False)):
        x, seq, y, users = F.whole_history(e, cancel, recency)
        res[f"sparkify: {name}"] = evaluate(x, seq, y, users)
        print(name, json.dumps(res[f"sparkify: {name}"]), flush=True)
    x, seq, y, users, when = F.forecast(e, CUTOFFS)
    res["sparkify: forecast"] = evaluate(x, seq, y, users)
    res["sparkify: forecast"]["registration date only"] = evaluate(
        x[["days since registration"]], seq, y, users, models=("Logistic regression",))["models"]["Logistic regression"]
    print("forecast", json.dumps(res["sparkify: forecast"]), flush=True)

    d = data.telco()
    y, ids = d.Churn.to_numpy(), d.customerID.to_numpy()
    table = pd.concat([d[TABLE], pd.get_dummies(d.drop(columns=TABLE + ["customerID", "Churn"]), drop_first=True)], axis=1)
    for name, look in (("sequences made from the answer", True), ("sequences made without the answer", False)):
        seq = F.telco_sequences(d, look, np.random.default_rng(42))
        seq = (seq - seq.mean(0)) / seq.std(0)
        res[f"telco: {name}"] = evaluate(table, seq, y, ids, numeric_sequence=True, seeds=range(2))
        print(name, json.dumps(res[f"telco: {name}"]), flush=True)
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
