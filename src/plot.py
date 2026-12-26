"""Draw results/auc.png from results/results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
STEPS = {"Sparkify": [("everything, cancel pages included", "Notebook, first model"), ("cancel pages removed", "Notebook, final model"),
                      ("cancel pages and recency removed", "Recency removed too"), ("forecast", "Real forecast,\nnext 14 days")],
         "Telco": [("sequences made from the answer", "Notebook's sequences"), ("sequences made without the answer", "Same, without\nthe answer")]}
STYLE = {"Logistic regression": ("#8a8f98", "o"), "Gradient boosting": ("#d08a2e", "s"), "BiLSTM + attention": ("#0b5cad", "D")}


def main():
    r = json.loads((OUT / "results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, width_ratios=[2, 1.1])
    for ax, (data, steps) in zip(axes, STEPS.items()):
        for k, (model, (color, marker)) in enumerate(STYLE.items()):
            m = [r[f"{data.lower()}: {key}"]["models"][model] for key, _ in steps]
            x = [i + (k - 1) * .16 for i in range(len(steps))]
            low, high = [v["auc"] - v["auc_ci"][0] for v in m], [v["auc_ci"][1] - v["auc"] for v in m]
            ax.errorbar(x, [v["auc"] for v in m], [[max(0, v) for v in low], [max(0, v) for v in high]], fmt=marker, color=color, ms=7, capsize=3, label=model)
        ax.axhline(.5, color="#999", lw=1, ls="--")
        ax.set_xticks(range(len(steps)), [label for _, label in steps], fontsize=9)
        ax.set_title(data, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eee")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AUC (0.5 = guessing)")
    axes[0].set_ylim(.45, 1.03)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "auc.png", dpi=160)


if __name__ == "__main__":
    main()
