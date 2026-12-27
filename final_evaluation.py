"""Fit selected tree on training data and evaluate once on held-out test data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from decision_tree.common import OUTPUTS, ensure_outputs, load_splits


def main():
    ensure_outputs()
    wine, (X_train, _, X_test, y_train, _, y_test) = load_splits()
    candidates = pd.read_csv(OUTPUTS / "candidate_results.csv")
    best = candidates.sort_values(["cv_macro_f1_mean", "cv_macro_f1_std"], ascending=[False, True]).iloc[0]
    depth = None if pd.isna(best.max_depth) else int(best.max_depth)
    leaf = int(best.min_samples_leaf)
    model = Pipeline([("tree", DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"test_accuracy": accuracy_score(y_test, pred),
               "test_macro_precision": precision_score(y_test, pred, average="macro", zero_division=0),
               "test_macro_recall": recall_score(y_test, pred, average="macro", zero_division=0),
               "test_macro_f1": f1_score(y_test, pred, average="macro", zero_division=0)}
    matrix = confusion_matrix(y_test, pred, labels=list(range(len(wine.target_names))))
    pd.DataFrame(matrix, index=wine.target_names, columns=wine.target_names).rename_axis("actual\\predicted").to_csv(OUTPUTS / "confusion_matrix.csv")
    report = classification_report(y_test, pred, target_names=wine.target_names, zero_division=0)
    (OUTPUTS / "classification_report.txt").write_text(report, encoding="utf-8")
    errors = [(int(i), int(a), int(p)) for i, (a, p) in enumerate(zip(y_test.to_numpy(), pred)) if a != p]
    error_text = (f"Test misclassification(s) (position within held-out test rows, actual class id, predicted class id): {errors}\n"
                  if errors else "No test misclassifications were observed.\n")
    content = (f"Selected parameters: max_depth={depth}, min_samples_leaf={leaf}\n" +
               "Test metrics (held-out test set used only here):\n" +
               "".join(f"{k}: {v:.6f}\n" for k, v in metrics.items()) + error_text)
    (OUTPUTS / "model_results.txt").write_text(content, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=wine.target_names,
                yticklabels=wine.target_names, ax=ax)
    ax.set(title="Wine Test Confusion Matrix", xlabel="Predicted class", ylabel="Actual class")
    fig.tight_layout(); fig.savefig(OUTPUTS / "confusion_matrix.png", dpi=160); plt.close(fig)
    print(content); print("Confusion matrix (rows=actual, columns=predicted):"); print(pd.DataFrame(matrix, index=wine.target_names, columns=wine.target_names))
    print(report)


if __name__ == "__main__":
    main()
