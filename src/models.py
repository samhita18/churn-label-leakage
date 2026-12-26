"""The three models and grouped cross-validation (all rows of a user stay in one fold)."""
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.set_num_threads(1)      # faster than 2 for a network this small


def logistic(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10, max_iter=5000))


def boosting(seed):
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_depth=3, min_samples_leaf=20, random_state=seed)


class Hybrid(nn.Module):
    """The notebook's network: BiLSTM with 4-head attention over the events, joined with the table features."""

    def __init__(self, n_pages, n_table, numeric_sequence=False):
        super().__init__()
        self.numeric = numeric_sequence
        self.embed = None if numeric_sequence else nn.Embedding(n_pages + 1, 32, padding_idx=0)
        self.lstm = nn.LSTM(1 if numeric_sequence else 32, 32, batch_first=True, bidirectional=True)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.table = nn.Sequential(nn.Linear(n_table, 64), nn.ReLU(), nn.Dropout(.3))
        self.out = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))

    def forward(self, seq, table):
        h, _ = self.lstm(seq.unsqueeze(-1).float() if self.numeric else self.embed(seq))
        h = h + self.attention(h, h, h, need_weights=False)[0]
        return self.out(torch.cat([h.mean(1), self.table(table)], 1)).squeeze(1)


def fit_hybrid(x, seq, y, x_new, seq_new, seed, epochs=30, numeric_sequence=False):
    """Trains with early stopping on 15% of the training rows, never on the test rows."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = StandardScaler().fit(x)
    as_x = lambda a: torch.tensor(scale.transform(a), dtype=torch.float32)  # noqa: E731
    as_seq = lambda a: torch.tensor(a, dtype=torch.float32 if numeric_sequence else torch.long)  # noqa: E731
    hold = np.zeros(len(y), bool)
    for c in (0, 1):
        i = np.flatnonzero(y == c)
        hold[rng.choice(i, max(1, int(.15 * len(i))), replace=False)] = True
    X, S, Y = as_x(x), as_seq(seq), torch.tensor(y, dtype=torch.float32)
    model = Hybrid(int(seq.max()), x.shape[1], numeric_sequence)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y == 0).sum() / max(1, y.sum()))))
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    best, best_state, bad = -1, None, 0
    train = np.flatnonzero(~hold)
    for _ in range(epochs):
        model.train()
        for batch in np.array_split(rng.permutation(train), max(1, len(train) // 64)):
            opt.zero_grad()
            loss(model(S[batch], X[batch]), Y[batch]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = roc_auc_score(y[hold], model(S[hold], X[hold]).numpy())
        if score > best:
            best, best_state, bad = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad == 6:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(as_seq(seq_new), as_x(x_new))).numpy()


def cross_validate(x, seq, y, groups, seeds=range(5), models=("Logistic regression", "Gradient boosting", "BiLSTM + attention"),
                   numeric_sequence=False):
    """Out-of-fold predictions per model and seed: array of shape (seeds, rows).

    Each fold is a separately trained model with its own scale, so its scores are turned into ranks
    (0 to 1) before the folds are put together."""
    x = np.asarray(x, dtype=float)
    out = {m: np.zeros((len(seeds), len(y))) for m in models}
    for s, seed in enumerate(seeds):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, y, groups):
            for m in models:
                if m == "BiLSTM + attention":
                    p = fit_hybrid(x[tr], seq[tr], y[tr], x[te], seq[te], seed, numeric_sequence=numeric_sequence)
                else:
                    make = logistic if m == "Logistic regression" else boosting
                    p = make(seed).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
                out[m][s, te] = rankdata(p) / len(p)
    return out


def lift_at(y, p, share=.1):
    k = max(1, int(round(share * len(y))))
    return y[np.argsort(-p, kind="stable")[:k]].mean() / y.mean()


def summarise(y, p, groups, n_boot=500):
    """Scores averaged over seeds; the interval resamples users, because rows of one user are not independent."""
    users, inverse = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(inverse == i) for i in range(len(users))]
    rng, boot = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(users), len(users))])
        if 0 < y[i].sum() < len(i):
            boot.append(np.mean([roc_auc_score(y[i], q[i]) for q in p]))
    return {"auc": float(np.mean([roc_auc_score(y, q) for q in p])),
            "auc_ci": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "average_precision": float(np.mean([average_precision_score(y, q) for q in p])),
            "lift_top_10pct": float(np.mean([lift_at(y, q) for q in p]))}
