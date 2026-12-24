import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train_baseline_logistic(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    target_col: str = "default_label",
    test_size: float = 0.25,
    threshold: float = 0.50,
    random_state: int = 42,
) -> dict:
    """Train a leakage-safe Logistic Regression baseline inside a training-only Pipeline."""
    eligible = df[df[target_col].isin([0, 1])].copy()
    feat_cols = numeric_features + categorical_features
    if not feat_cols:
        return {"error": "Select at least one predictor feature."}

    X = eligible[feat_cols].copy()
    y = eligible[target_col].astype(int)

    if y.nunique() < 2 or len(eligible) < 20:
        return {"error": "Need at least 20 eligible records and both outcome classes (0 and 1)."}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    transformers = []
    if numeric_features:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_features))

    if categorical_features:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    model = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ]
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)
    pr_auc = round(float(average_precision_score(y_test, y_prob)), 4)

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "threshold": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm,
        "y_test": y_test.to_numpy(),
        "y_prob": y_prob,
    }