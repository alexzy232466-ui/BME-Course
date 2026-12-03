from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed.cleveland.data"
ARTIFACT_DIR = ROOT / "artifacts"
STATIC_DIR = ROOT / "static"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Download processed.cleveland.data from the UCI Heart Disease dataset."
        )
    data = pd.read_csv(DATA_PATH, names=COLUMNS, na_values="?")
    data["target"] = (data["target"] > 0).astype(int)
    return data


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def calculate_metrics(y_true, probability, threshold):
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "accuracy": accuracy_score(y_true, prediction),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "sensitivity": recall_score(y_true, prediction, zero_division=0),
        "specificity": specificity,
        "f1_score": f1_score(y_true, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_threshold(y_true, probability):
    fpr, tpr, thresholds = roc_curve(y_true, probability)
    # Youden's J balances sensitivity and specificity without consulting the test set.
    idx = np.argmax(tpr - fpr)
    threshold = thresholds[idx]
    return float(np.clip(threshold, 0.20, 0.80))


def save_confusion_matrix(metrics):
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, matrix[row, col], ha="center", va="center", fontsize=24,
                    color="white" if matrix[row, col] > matrix.max() / 2 else "#17324d")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted absent", "Predicted present"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual absent", "Actual present"])
    ax.set_title("Test Set Confusion Matrix", fontsize=16, weight="bold")
    ax.set_xlabel("Model prediction"); ax.set_ylabel("True label")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(STATIC_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve(y_test, probabilities):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for name, probability in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, probability)
        score = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2.4, label="{} (AUC {:.3f})".format(name, score))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#8796a5", label="Random classifier")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curve on the Held-out Test Set", fontsize=16, weight="bold")
    ax.grid(alpha=0.2); ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(STATIC_DIR / "roc_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance(model, x_test, y_test):
    result = permutation_importance(
        model, x_test, y_test, scoring="roc_auc", n_repeats=30, random_state=42
    )
    order = np.argsort(result.importances_mean)[-8:]
    labels = np.array(x_test.columns)[order]
    values = result.importances_mean[order]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.barh(labels, values, color="#17a398")
    ax.set_xlabel("Mean decrease in ROC-AUC after permutation")
    ax.set_title("Most Influential Input Features", fontsize=16, weight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(STATIC_DIR / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    STATIC_DIR.mkdir(exist_ok=True)

    data = load_data()
    x = data.drop(columns="target")
    y = data["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    baseline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    baseline.fit(x_train, y_train)
    baseline_probability = baseline.predict_proba(x_test)[:, 1]

    neural_pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", MLPClassifier(
            activation="relu", solver="adam", early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=30, max_iter=2000,
            random_state=42,
        )),
    ])
    parameters = {
        "model__hidden_layer_sizes": [(16,), (32, 16), (64, 32, 16)],
        "model__alpha": [0.0001, 0.001, 0.01],
        "model__learning_rate_init": [0.001, 0.005],
    }
    search = GridSearchCV(
        neural_pipeline, parameters, scoring="roc_auc", cv=cv, n_jobs=-1,
        return_train_score=True,
    )
    search.fit(x_train, y_train)
    best_model = search.best_estimator_

    cv_probability = cross_val_predict(
        best_model, x_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold = select_threshold(y_train, cv_probability)
    best_model.fit(x_train, y_train)
    neural_probability = best_model.predict_proba(x_test)[:, 1]

    baseline_metrics = calculate_metrics(y_test, baseline_probability, 0.5)
    neural_metrics = calculate_metrics(y_test, neural_probability, threshold)
    cv_results = pd.DataFrame(search.cv_results_)
    best_index = search.best_index_

    report = {
        "student": "ZHOU Ying",
        "student_id": "60930919",
        "dataset": {
            "name": "UCI Cleveland Heart Disease",
            "samples": int(len(data)),
            "features": int(x.shape[1]),
            "positive_samples": int(y.sum()),
            "negative_samples": int((1 - y).sum()),
            "missing_values": int(data.isna().sum().sum()),
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
        },
        "selected_threshold": threshold,
        "best_parameters": search.best_params_,
        "cross_validation": {
            "mean_validation_auc": float(cv_results.loc[best_index, "mean_test_score"]),
            "std_validation_auc": float(cv_results.loc[best_index, "std_test_score"]),
            "mean_training_auc": float(cv_results.loc[best_index, "mean_train_score"]),
        },
        "logistic_regression": baseline_metrics,
        "optimized_neural_network": neural_metrics,
        "disclaimer": "For education and research only. Not for clinical diagnosis.",
    }

    joblib.dump(best_model, ARTIFACT_DIR / "heart_disease_model.joblib")
    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    save_confusion_matrix(neural_metrics)
    save_roc_curve(y_test, {
        "Logistic regression": baseline_probability,
        "Optimized neural network": neural_probability,
    })
    save_feature_importance(best_model, x_test, y_test)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
