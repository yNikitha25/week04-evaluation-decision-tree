"""Inspect Wine data and compare shallow/unrestricted train and dev scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from decision_tree.common import OUTPUTS, ensure_outputs, load_splits, split_summary


def main():
    ensure_outputs()
    wine, (Xt, Xd, Xtest, yt, yd, ytest) = load_splits()
    info = (f"Dataset: {wine.DESCR.splitlines()[0]}\nRows: {len(wine.data)}\n"
            f"Columns/features: {wine.data.shape[1]}\nFeatures: {list(wine.feature_names)}\n"
            f"Target classes: {list(wine.target_names)}\nMissing values: {int(wine.data.isna().sum().sum())}\n")
    (OUTPUTS / "dataset_information.txt").write_text(info, encoding="utf-8")
    split_summary(yt, yd, ytest).to_csv(OUTPUTS / "data_splits.csv", index=False)
    rows = []
    for label, depth in [("shallow (depth 1)", 1), ("unrestricted", None)]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(Xt, yt)
        rows.append({"model": label, "max_depth": depth,
                     "training_accuracy": accuracy_score(yt, model.predict(Xt)),
                     "development_accuracy": accuracy_score(yd, model.predict(Xd)),
                     "training_macro_f1": f1_score(yt, model.predict(Xt), average="macro"),
                     "development_macro_f1": f1_score(yd, model.predict(Xd), average="macro")})
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUTS / "model_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    result.set_index("model")[["training_accuracy", "development_accuracy"]].plot.bar(ax=ax)
    ax.set(title="Training vs Development Accuracy", ylabel="Accuracy", ylim=(0, 1))
    fig.tight_layout(); fig.savefig(OUTPUTS / "training_vs_development.png", dpi=160); plt.close(fig)
    print(info)
    print("Split rows:", len(yt), len(yd), len(ytest))
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
