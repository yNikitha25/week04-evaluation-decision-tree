"""Tune max_depth and min_samples_leaf using training-only CV."""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from decision_tree.common import OUTPUTS, ensure_outputs, load_splits


def main():
    ensure_outputs()
    _, (X_train, _, _, y_train, _, _) = load_splits()
    pipeline = Pipeline([("tree", DecisionTreeClassifier(random_state=42))])
    params = {"tree__max_depth": [1, 2, 3, 4, 5, None],
              "tree__min_samples_leaf": [1, 2, 4]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(pipeline, params, scoring="f1_macro", cv=cv,
                          refit=True, return_train_score=False, n_jobs=1)
    search.fit(X_train, y_train)
    results = pd.DataFrame(search.cv_results_)[[
        "param_tree__max_depth", "param_tree__min_samples_leaf", "mean_test_score", "std_test_score", "rank_test_score"]
    ].rename(columns={"param_tree__max_depth": "max_depth",
                      "param_tree__min_samples_leaf": "min_samples_leaf",
                      "mean_test_score": "cv_macro_f1_mean", "std_test_score": "cv_macro_f1_std"})
    results.to_csv(OUTPUTS / "candidate_results.csv", index=False)
    best = f"Best parameters: {search.best_params_}\nBest mean 5-fold training CV macro F1: {search.best_score_:.6f}\n"
    (OUTPUTS / "selected_model.txt").write_text(best, encoding="utf-8")
    print(results.to_string(index=False)); print(best, end="")


if __name__ == "__main__":
    main()
