"""The scikit-learn pipeline shared by the first model and every challenger."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from driftops.config import feature_lists

CANDIDATES = ("logistic_regression", "random_forest", "gradient_boosting")


def make_classifier(name: str, seed: int):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed)
    raise ValueError(f"Unknown classifier '{name}'. Choose one of {', '.join(CANDIDATES)}.")


def make_preprocessor() -> ColumnTransformer:
    numeric, categorical = feature_lists()
    numeric_steps = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_steps, numeric), ("cat", categorical_steps, categorical)]
    )


def build_pipeline(name: str, seed: int) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()), ("clf", make_classifier(name, seed))])


def algorithm_name(pipeline: Pipeline) -> str:
    return type(pipeline.named_steps["clf"]).__name__
