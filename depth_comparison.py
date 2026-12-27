"""Stratified training-only cross-validation across three tree depths."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from decision_tree.common import OUTPUTS, ensure_outputs, load_splits


def main():
    ensure_outputs()
    _, (_, _, _, yX, _, _) = load_splits()
    X_train = load_splits()[1][0]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy",
               "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
               "recall_macro": "recall_macro", "f1_macro": "f1_macro"}
    rows = []
    for depth in [1, 3, 5]:
        scores = cross_validate(DecisionTreeClassifier(max_depth=depth, random_state=42),
                                X_train, yX, cv=cv, scoring=scoring)
        row = {"max_depth": depth}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()
            row[f"{metric}_folds"] = ";".join(f"{v:.6f}" for v in values)
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUTS / "depth_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for metric in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
        ax.plot(result.max_depth, result[f"{metric}_mean"], marker="o", label=metric.replace("_", " "))
    ax.set(title="Wine Decision Tree Depth Comparison (5-fold CV)", xlabel="Maximum depth", ylabel="Mean score", ylim=(0, 1))
    ax.legend(); fig.tight_layout(); fig.savefig(OUTPUTS / "depth_comparison.png", dpi=160); plt.close(fig)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
