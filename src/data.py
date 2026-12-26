"""Load the two public datasets. `python src/data.py` downloads them into data/."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
TELCO = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
SPARKIFY = "https://raw.githubusercontent.com/jrpete/sparkify_churn_project/master/medium-sparkify-event-data.zip"
CHURN_PAGE = "Cancellation Confirmation"


def download():
    DATA.mkdir(exist_ok=True)
    if not (DATA / "telco.csv").exists():
        urllib.request.urlretrieve(TELCO, DATA / "telco.csv")
    if not (DATA / "medium-sparkify-event-data.json").exists():
        with urllib.request.urlopen(SPARKIFY) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)


def sparkify() -> pd.DataFrame:
    """One row per event, sorted by time. Logged-out events have no user and are dropped."""
    e = pd.read_json(DATA / "medium-sparkify-event-data.json", lines=True,
                     dtype={"userId": str})[["userId", "ts", "sessionId", "page", "level", "length", "registration"]]
    e = e[e.userId.str.strip() != ""]
    e["t"] = pd.to_datetime(e.ts, unit="ms")
    e["registered"] = pd.to_datetime(e.registration, unit="ms")
    return e.sort_values(["t", "userId"], kind="stable").reset_index(drop=True)


def telco() -> pd.DataFrame:
    d = pd.read_csv(DATA / "telco.csv")
    d["TotalCharges"] = pd.to_numeric(d.TotalCharges, errors="coerce").fillna(0)   # blank = first month
    d["Churn"] = (d.Churn == "Yes").astype(int)
    return d


if __name__ == "__main__":
    sys.exit(download())
