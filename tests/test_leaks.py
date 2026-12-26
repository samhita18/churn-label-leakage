"""Small hand-made users: the forecast must be blind to everything at or after the cutoff."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import features as F  # noqa: E402
from models import cross_validate, lift_at  # noqa: E402

CUT = pd.Timestamp("2018-10-20")


def events(*rows):
    """(user, date, page)"""
    e = pd.DataFrame(rows, columns=["userId", "t", "page"])
    e["t"] = pd.to_datetime(e.t)
    e["registered"] = pd.Timestamp("2018-09-20")
    return e.assign(sessionId=1, level="paid", length=200.0).sort_values("t", kind="stable")


BASE = [("a", "2018-10-15", "NextSong"), ("a", "2018-10-16", "Thumbs Up"), ("b", "2018-10-18", "NextSong"),
        ("c", "2018-10-10", "NextSong"), ("c", "2018-10-11", "Cancel"), ("c", "2018-10-11", F.CHURN_PAGE)]


def test_label_is_a_cancellation_inside_the_window():
    late = [("a", "2018-10-25", F.CHURN_PAGE), ("b", "2018-11-20", F.CHURN_PAGE)]
    _, _, y, users, _ = F.forecast(events(*BASE, *late), [CUT])
    assert dict(zip(users, y)) == {"a": 1, "b": 0}       # c had already left, b leaves after the 14 days


def test_future_events_do_not_change_the_inputs():
    x1, s1, *_ = F.forecast(events(*BASE), [CUT])
    future = [("a", "2018-10-20", "NextSong"), ("a", "2018-10-25", F.CHURN_PAGE), ("b", "2018-10-21", "Thumbs Up"),
              ("new", "2018-10-22", "NextSong")]
    x2, s2, *_ = F.forecast(events(*BASE, *future), [CUT])
    pd.testing.assert_frame_equal(x1, x2[x1.columns])
    assert (s1 == s2).all()


def test_cancel_pages_are_never_an_input_of_the_forecast():
    x, *_ = F.forecast(events(*BASE), [CUT])
    assert not set(F.CANCEL_PAGES) & set(x.columns)


def test_whole_history_leaks_the_cancel_page():
    x, _, y, _ = F.whole_history(events(*BASE), keep_cancel_pages=True, keep_recency=True)
    assert (x[F.CHURN_PAGE].to_numpy() == y).all()       # the input is the label


def test_invented_sequences_leak_only_when_they_look_at_the_answer():
    d = pd.DataFrame({"MonthlyCharges": 50.0, "tenure": 24, "Churn": [0, 1] * 200, "Contract": "Month-to-month"})
    rise = {}
    for look in (True, False):
        s = F.telco_sequences(d, look, np.random.default_rng(0))
        rise[look] = [(s[d.Churn == c, -1] - s[d.Churn == c, 0]).mean() for c in (0, 1)]
    assert rise[True][1] > 4 * rise[True][0]
    assert rise[False][1] == pytest.approx(rise[False][0], abs=.5)


def test_rows_of_one_user_never_split_between_training_and_test(monkeypatch):
    seen = []

    class Spy:
        def fit(self, x, y):
            self.train = set(x[:, 0])
            return self

        def predict_proba(self, x):
            seen.append(self.train & set(x[:, 0]))
            return np.zeros((len(x), 2))

    monkeypatch.setattr("models.logistic", lambda seed: Spy())
    users = np.repeat(np.arange(40), 3)
    cross_validate(users[:, None], None, np.repeat(np.arange(40) % 2, 3), users, seeds=[0], models=["Logistic regression"])
    assert len(seen) == 5 and not any(seen)


def test_lift():
    y = np.array([1, 1] + [0] * 18)
    assert lift_at(y, -np.arange(20.0)) == 10


def test_readme_table_matches_the_results():
    r = json.loads((ROOT / "results" / "results.json").read_text())
    rows = re.findall(r"^\| (Sparkify|Telco) \|.*<!-- (.+?) -->.*?\| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$",
                      (ROOT / "README.md").read_text(encoding="utf-8"), re.M)
    assert len(rows) == 6
    for data, key, *shown in rows:
        got = [m["auc"] for m in r[f"{data.lower()}: {key}"]["models"].values()]
        assert [float(v) for v in shown] == pytest.approx(got, abs=.0051)
