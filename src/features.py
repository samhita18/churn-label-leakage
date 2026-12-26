"""Turn events into model inputs, either the way the original notebook did or as a real forecast."""
import numpy as np
import pandas as pd

from data import CHURN_PAGE

CANCEL_PAGES = ["Cancel", CHURN_PAGE]
SEQ_LEN = 50


def _counts(e, users):
    return e.groupby(["userId", "page"]).size().unstack(fill_value=0).reindex(users, fill_value=0)


def _sequences(e, users, pages):
    """The last 50 pages of each user as integers, padded with 0 on the left."""
    ids = {p: i + 1 for i, p in enumerate(pages)}
    last = e.groupby("userId").page.apply(lambda p: [ids[x] for x in p.iloc[-SEQ_LEN:] if x in ids])
    out = np.zeros((len(users), SEQ_LEN), dtype=np.int64)
    for row, u in enumerate(users):
        s = last.get(u, [])
        if len(s):
            out[row, -len(s):] = s
    return out


def whole_history(e, keep_cancel_pages, keep_recency):
    """The notebook's design: summarise everything a user ever did, then 'predict' whether they cancelled."""
    churned = e.loc[e.page == CHURN_PAGE, "userId"].unique()
    if not keep_cancel_pages:
        e = e[~e.page.isin(CANCEL_PAGES)]
    users = np.sort(e.userId.unique())
    g = e.groupby("userId")
    x = _counts(e, users)
    x["sessions"] = g.sessionId.nunique()
    x["listening_time"] = g.length.sum()
    x["paid"] = (g["level"].last() == "paid").astype(int)
    if keep_recency:
        x["recency_days"] = (e.t.max() - g.t.max()).dt.total_seconds() / 86400
    return x, _sequences(e, users, sorted(e.page.unique())), np.isin(users, churned).astype(int), users


def forecast(e, cutoffs, horizon_days=14, window_days=7):
    """At each cutoff, use only what happened before it to predict a cancellation in the next `horizon_days`."""
    cancelled = e[e.page == CHURN_PAGE].groupby("userId").t.min()
    pages = sorted(set(e.page) - set(CANCEL_PAGES))
    day = pd.Timedelta(days=1)
    xs, seqs, ys, groups, when = [], [], [], [], []
    for c in cutoffs:
        past = e[e.t < c]
        gone = cancelled.index[cancelled < c]
        past = past[~past.userId.isin(gone)]
        users = np.sort(past.userId.unique())
        g = past.groupby("userId")
        now = past[past.t >= c - window_days * day]
        before = past[(past.t < c - window_days * day) & (past.t >= c - 2 * window_days * day)]
        x = _counts(now, users).reindex(columns=pages, fill_value=0).astype(float)
        songs = x["NextSong"]
        for p in ("Thumbs Up", "Thumbs Down", "Roll Advert", "Add Friend", "Add to Playlist"):
            if p in x:
                x[p + " per song"] = x[p] / (songs + 1)
        x["sessions"] = now.groupby("userId").sessionId.nunique().reindex(users, fill_value=0)
        x["songs change"] = songs - (before.page == "NextSong").groupby(before.userId).sum().reindex(users, fill_value=0)
        x["days since last seen"] = (c - g.t.max()).dt.total_seconds() / 86400
        x["days since registration"] = (c - g.registered.first()).dt.total_seconds() / 86400
        x["paid"] = (g["level"].last() == "paid").astype(int)
        when_cancelled = cancelled.reindex(users)
        xs.append(x)
        seqs.append(_sequences(past, users, pages))
        ys.append((when_cancelled < c + horizon_days * day).astype(int).to_numpy())
        groups.append(users)
        when.append(np.repeat(np.datetime64(c), len(users)))
    return pd.concat(xs, ignore_index=True), np.vstack(seqs), np.concatenate(ys), np.concatenate(groups), np.concatenate(when)


def telco_sequences(d, look_at_churn, rng, length=12):
    """The notebook's invented monthly charges. It gave churners a different shape, i.e. it read the answer."""
    out = np.zeros((len(d), length))
    for row, (charge, tenure, churn, contract) in enumerate(zip(d.MonthlyCharges, d.tenure, d.Churn, d.Contract)):
        n = min(int(tenure), length)
        slope, noise = .005, .02
        if look_at_churn and churn:
            slope, noise = (.03, .1) if contract == "Month-to-month" else (-.01, .05)
        out[row, length - n:] = np.maximum(0, charge * (1 + slope * np.arange(n)) + rng.normal(0, charge * noise, n))
    return out
