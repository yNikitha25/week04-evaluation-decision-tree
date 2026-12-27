"""Evaluate linear regression on reproducible synthetic numeric data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from decision_tree.common import OUTPUTS, ensure_outputs


def validate_regression_data(X, y):
    """Validate finite one-dimensional targets and 2D numeric features."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.size == 0 or y.size == 0:
        raise ValueError("X and y must not be empty")
    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("X must be 2D and y must be 1D")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows")
    if len(y) < 2:
        raise ValueError("At least two samples are required for a train/test split")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must contain only finite numeric values")
    return X, y


def main():
    ensure_outputs()
    X = np.arange(1, 11, dtype=float).reshape(-1, 1)
    noise = np.array([0.2, -0.1, 0.15, -0.2, 0.05, 0.1, -0.15, 0.2, -0.05, 0.1])
    y = 2.5 * X.ravel() + 3.0 + noise
    X, y = validate_regression_data(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    content = ("Synthetic regression metrics\n" +
               f"MAE: {mean_absolute_error(y_test, pred):.6f}\nMSE: {mse:.6f}\n"
               f"RMSE: {np.sqrt(mse):.6f}\nR-squared: {r2_score(y_test, pred):.6f}\n"
               f"Actual: {np.array2string(y_test, precision=4)}\nPredicted: {np.array2string(pred, precision=4)}\n")
    (OUTPUTS / "regression_metrics.txt").write_text(content, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(X_test.ravel(), y_test, label="Actual", color="navy")
    ax.scatter(X_test.ravel(), pred, label="Predicted", marker="x", color="orange")
    ax.set(title="Regression: Actual vs Predicted", xlabel="Input value", ylabel="Target value")
    ax.legend(); fig.tight_layout(); fig.savefig(OUTPUTS / "regression_actual_vs_predicted.png", dpi=160); plt.close(fig)
    print(content, end="")


if __name__ == "__main__":
    main()
