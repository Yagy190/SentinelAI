"""Train failure probability classifier, RUL regressor, and failure mode classifier."""

import json
from pathlib import Path
from typing import Dict, Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_generator import DEFAULT_DATA_PATH, generate_dataset
from src.preprocessing import FEATURE_COLS, extract_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def train_models(data_path: Path = DEFAULT_DATA_PATH, models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Load/generate telemetry data, train ML models, evaluate, and persist artifacts."""
    if not data_path.exists():
        df = generate_dataset(output_path=data_path)
    else:
        df = pd.read_csv(data_path)

    X = extract_features(df)
    y_fail = df["failure_within_24h"].astype(int)
    y_rul = df["rul_hours"].astype(float)
    y_mode = df["failure_mode"].astype(str)
    groups = df["cycle_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y_fail, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_fail_train, y_fail_test = y_fail.iloc[train_idx], y_fail.iloc[test_idx]
    y_rul_train, y_rul_test = y_rul.iloc[train_idx], y_rul.iloc[test_idx]
    y_mode_train, y_mode_test = y_mode.iloc[train_idx], y_mode.iloc[test_idx]

    # 1. Failure within 24h classifier
    failure_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=12,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    failure_clf.fit(X_train, y_fail_train)
    fail_pred = failure_clf.predict(X_test)
    fail_prob = failure_clf.predict_proba(X_test)[:, 1]

    # 2. Remaining Useful Life (RUL) regressor
    rul_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "reg",
                GradientBoostingRegressor(
                    n_estimators=160,
                    max_depth=4,
                    learning_rate=0.06,
                    random_state=42,
                ),
            ),
        ]
    )
    rul_reg.fit(X_train, y_rul_train)
    rul_pred = np.clip(rul_reg.predict(X_test), 0.0, 240.0)

    # 3. Failure mode classifier
    mode_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=140,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    mode_clf.fit(X_train, y_mode_train)
    mode_pred = mode_clf.predict(X_test)

    # Feature importances from failure classifier
    rf_model = failure_clf.named_steps["clf"]
    importances = sorted(
        [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(FEATURE_COLS, rf_model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    metrics: Dict[str, Any] = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_rate": round(float(y_fail.mean()), 4),
        },
        "failure_classifier": {
            "accuracy": round(float(accuracy_score(y_fail_test, fail_pred)), 4),
            "precision": round(float(precision_score(y_fail_test, fail_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_fail_test, fail_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_fail_test, fail_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_fail_test, fail_prob)), 4),
        },
        "rul_regressor": {
            "mae_hours": round(float(mean_absolute_error(y_rul_test, rul_pred)), 2),
            "rmse_hours": round(float(np.sqrt(mean_squared_error(y_rul_test, rul_pred))), 2),
            "r2_score": round(float(r2_score(y_rul_test, rul_pred)), 4),
        },
        "failure_mode_classifier": {
            "accuracy": round(float(accuracy_score(y_mode_test, mode_pred)), 4),
        },
        "top_features": importances[:10],
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(failure_clf, models_dir / "failure_classifier.joblib")
    joblib.dump(rul_reg, models_dir / "rul_regressor.joblib")
    joblib.dump(mode_clf, models_dir / "failure_mode_classifier.joblib")
    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    result = train_models()
    print("Training complete. Metrics:")
    print(json.dumps(result, indent=2))
