"""
ml_tools.py — Machine Learning Tool Registry for Autonomous Local LLM Agent
CSE 445: Machine Learning — Assignment #3 (Problem #2)

Includes:
  Baseline Tools:
    1. load_dataset_summary
    2. train_sklearn_model
    3. train_pytorch_mlp

  Task 2.2 Expanded Tools:
    4. tune_hyperparameters       (GridSearchCV / RandomizedSearchCV for SVC & DecisionTree)
    5. feature_engineering_pipeline (PCA & Sequential Feature Selection)
    6. train_regularized_pytorch_mlp (Dropout, BatchNorm1d, LR Scheduler, NaN guard)
"""

import json
import math
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import torch
import torch.nn as nn
import torch.optim as optim

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DATASETS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}


def _load_dataset(dataset_name: str):
    """Validate and load a supported benchmark dataset."""
    if not isinstance(dataset_name, str):
        raise ValueError(
            f"dataset_name must be a string, got {type(dataset_name).__name__}. "
            f"Valid options: {list(DATASETS.keys())}"
        )
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        raise ValueError(
            f"Unknown dataset '{name}'. Valid options: {list(DATASETS.keys())}"
        )
    return name, DATASETS[name]()


def load_dataset_summary(dataset_name: str) -> str:
    """Load a standard benchmark dataset and return summary statistics as JSON."""
    try:
        name, data = _load_dataset(dataset_name)
    except ValueError as e:
        return json.dumps({"error": str(e), "hint": f"Use one of: {list(DATASETS.keys())}"})

    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

    class_counts = {
        str(c): int(cnt) for c, cnt in zip(*np.unique(data.target, return_counts=True))
    }

    return json.dumps(
        {
            "dataset": name,
            "n_samples": int(df.shape[0]),
            "n_features": int(len(data.feature_names)),
            "feature_names": list(data.feature_names),
            "classes": [str(c) for c in np.unique(data.target)],
            "class_distribution": class_counts,
            "missing_values": int(df.isnull().sum().sum()),
        }
    )


def train_sklearn_model(
    dataset_name: str,
    model_type: str,
    test_size: float = 0.2,
    cv_folds: int = 5,
) -> str:
    """Train a Scikit-Learn classifier (decision_tree, logistic_regression, random_forest, svc)."""
    try:
        name, data = _load_dataset(dataset_name)
    except ValueError as e:
        return json.dumps({"error": str(e), "hint": f"Use one of: {list(DATASETS.keys())}"})

    try:
        test_size = float(test_size)
        if not (0.05 <= test_size <= 0.5):
            return json.dumps(
                {
                    "error": f"Invalid test_size={test_size}. Must be between 0.05 and 0.5.",
                    "hint": "Retry with test_size=0.2.",
                }
            )
        cv_folds = int(cv_folds)
        if cv_folds < 2 or cv_folds > 10:
            return json.dumps(
                {
                    "error": f"Invalid cv_folds={cv_folds}. Must be between 2 and 10.",
                    "hint": "Retry with cv_folds=5.",
                }
            )
    except (TypeError, ValueError) as e:
        return json.dumps({"error": f"Parameter type error: {e}"})

    model_type_norm = str(model_type).lower().strip()
    if model_type_norm == "decision_tree":
        estimator = DecisionTreeClassifier(max_depth=4, random_state=SEED)
    elif model_type_norm == "logistic_regression":
        estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
    elif model_type_norm == "random_forest":
        estimator = RandomForestClassifier(n_estimators=100, random_state=SEED)
    elif model_type_norm in ("svc", "svm"):
        model_type_norm = "svc"
        estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", random_state=SEED)),
            ]
        )
    else:
        return json.dumps(
            {
                "error": f"Unsupported model_type '{model_type_norm}'.",
                "hint": "Use one of: ['decision_tree', 'logistic_regression', 'random_forest', 'svc']",
            }
        )

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=test_size, random_state=SEED, stratify=data.target
    )

    estimator.fit(X_train, y_train)
    preds = estimator.predict(X_test)
    acc = accuracy_score(y_test, preds)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(estimator, data.data, data.target, cv=cv)

    return json.dumps(
        {
            "framework": "scikit-learn",
            "model": model_type_norm,
            "dataset": name,
            "test_size": test_size,
            "cv_folds": cv_folds,
            "test_accuracy": round(float(acc), 4),
            "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
            "cv_std": round(float(cv_scores.std()), 4),
        }
    )


def train_pytorch_mlp(
    dataset_name: str,
    hidden_dim: int = 32,
    epochs: int = 50,
    lr: float = 0.01,
) -> str:
    """Train a baseline PyTorch Multilayer Perceptron on a classification dataset."""
    try:
        name, data = _load_dataset(dataset_name)
    except ValueError as e:
        return json.dumps({"error": str(e), "hint": f"Use one of: {list(DATASETS.keys())}"})

    try:
        hidden_dim = int(hidden_dim)
        epochs = int(epochs)
        lr = float(lr)
        if hidden_dim < 1 or hidden_dim > 512:
            return json.dumps(
                {
                    "error": f"Invalid hidden_dim={hidden_dim}. Must be between 1 and 512.",
                    "hint": "Retry with hidden_dim=32.",
                }
            )
        if epochs < 1 or epochs > 1000:
            return json.dumps(
                {
                    "error": f"Invalid epochs={epochs}. Must be between 1 and 1000.",
                    "hint": "Retry with epochs=50.",
                }
            )
        if not (1e-6 <= lr <= 1.0):
            return json.dumps(
                {
                    "error": f"Unsafe learning rate lr={lr}. High learning rates can cause NaN loss.",
                    "hint": "Retry with lr between 1e-4 and 0.05 (e.g., lr=0.01).",
                }
            )
    except (TypeError, ValueError) as e:
        return json.dumps({"error": f"Parameter type error: {e}"})

    torch.manual_seed(SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )

    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-7
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_test, dtype=torch.float32)
    y_val_t = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, len(np.unique(data.target))),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_val = float("nan")
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        if torch.isnan(loss) or torch.isinf(loss):
            return json.dumps(
                {
                    "error": f"NaN/Inf loss detected at epoch {epoch + 1} with lr={lr}.",
                    "hint": "Retry with a smaller learning rate such as lr=0.005 or lr=0.001.",
                }
            )
        loss.backward()
        optimizer.step()
        loss_val = float(loss.item())

    with torch.no_grad():
        test_preds = torch.argmax(model(X_val_t), dim=1)
        acc = (test_preds == y_val_t).float().mean().item()

    return json.dumps(
        {
            "framework": "PyTorch",
            "model": "baseline_mlp",
            "dataset": name,
            "hidden_dim": hidden_dim,
            "epochs": epochs,
            "lr": lr,
            "final_loss": round(loss_val, 4),
            "test_accuracy": round(float(acc), 4),
        }
    )


# ---------------------------------------------------------------------------
# Task 2.2 — Expanded Tool 1: Hyperparameter Tuning (GridSearchCV / RandomizedSearchCV)
# ---------------------------------------------------------------------------
def tune_hyperparameters(
    dataset_name: str,
    model_type: str = "svc",
    search_method: str = "grid",
    cv_folds: int = 5,
    n_iter: int = 10,
) -> str:
    """
    Tune hyperparameters for SVC (Kernel SVM) or Decision Tree using
    GridSearchCV or RandomizedSearchCV.
    """
    try:
        name, data = _load_dataset(dataset_name)
    except ValueError as e:
        return json.dumps({"error": str(e), "hint": f"Use one of: {list(DATASETS.keys())}"})

    model_type_norm = str(model_type).lower().strip()
    search_method_norm = str(search_method).lower().strip()

    if search_method_norm not in ("grid", "randomized", "random"):
        return json.dumps(
            {
                "error": f"Unsupported search_method '{search_method_norm}'.",
                "hint": "Use 'grid' or 'randomized'.",
            }
        )

    try:
        cv_folds = int(cv_folds)
        n_iter = int(n_iter)
        if not (2 <= cv_folds <= 10):
            return json.dumps({"error": f"cv_folds={cv_folds} must be between 2 and 10."})
    except (TypeError, ValueError) as e:
        return json.dumps({"error": f"Parameter type error: {e}"})

    if model_type_norm in ("svc", "svm"):
        model_type_norm = "svc"
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(random_state=SEED)),
            ]
        )
        param_grid = {
            "clf__C": [0.1, 1, 10, 100],
            "clf__kernel": ["linear", "rbf", "poly"],
            "clf__gamma": ["scale", "auto"],
        }
    elif model_type_norm == "decision_tree":
        pipe = Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))])
        param_grid = {
            "clf__max_depth": [2, 3, 4, 6, 8, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__criterion": ["gini", "entropy"],
        }
    else:
        return json.dumps(
            {
                "error": f"Unsupported model_type '{model_type_norm}' for tuning.",
                "hint": "Supported options: 'svc' (Kernel SVM) or 'decision_tree'.",
            }
        )

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    if search_method_norm == "grid":
        search = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
    else:
        total_combos = math.prod(len(v) for v in param_grid.values())
        actual_iter = min(max(1, n_iter), total_combos)
        search = RandomizedSearchCV(
            pipe,
            param_grid,
            n_iter=actual_iter,
            cv=cv,
            scoring="accuracy",
            random_state=SEED,
            n_jobs=-1,
        )

    search.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, search.best_estimator_.predict(X_test))

    return json.dumps(
        {
            "tool": "tune_hyperparameters",
            "dataset": name,
            "model": model_type_norm,
            "search_method": "grid" if search_method_norm == "grid" else "randomized",
            "cv_folds": cv_folds,
            "best_params": search.best_params_,
            "best_cv_accuracy": round(float(search.best_score_), 4),
            "test_accuracy": round(float(test_acc), 4),
        }
    )


# ---------------------------------------------------------------------------
# Task 2.2 — Expanded Tool 2: Feature Selection & Dimensionality Reduction
# ---------------------------------------------------------------------------
def feature_engineering_pipeline(
    dataset_name: str,
    method: str = "pca",
    n_components: int = 2,
    direction: str = "forward",
    classifier: str = "logistic_regression",
    cv_folds: int = 5,
) -> str:
    """
    Apply PCA dimensionality reduction or Sequential Feature Selection (SFS)
    in a pipeline with StandardScaler and a classifier.
    """
    try:
        name, data = _load_dataset(dataset_name)
    except ValueError as e:
        return json.dumps({"error": str(e), "hint": f"Use one of: {list(DATASETS.keys())}"})

    n_features = data.data.shape[1]
    method_norm = str(method).lower().strip()
    direction_norm = str(direction).lower().strip()
    clf_norm = str(classifier).lower().strip()

    try:
        n_components = int(n_components)
        cv_folds = int(cv_folds)
    except (TypeError, ValueError) as e:
        return json.dumps({"error": f"Parameter type error: {e}"})

    if n_components < 1 or n_components >= n_features:
        return json.dumps(
            {
                "error": (
                    f"Shape/dimension error: n_components={n_components} is invalid "
                    f"for dataset '{name}' with {n_features} features."
                ),
                "hint": f"Retry with n_components between 1 and {n_features - 1}.",
            }
        )

    if clf_norm == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
    elif clf_norm == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    elif clf_norm in ("svc", "svm"):
        clf_norm = "svc"
        clf = SVC(kernel="rbf", random_state=SEED)
    elif clf_norm == "decision_tree":
        clf = DecisionTreeClassifier(max_depth=4, random_state=SEED)
    else:
        return json.dumps(
            {
                "error": f"Unsupported classifier '{clf_norm}'.",
                "hint": "Use: 'logistic_regression', 'random_forest', 'svc', or 'decision_tree'.",
            }
        )

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    extra_info = {}
    if method_norm == "pca":
        reducer = PCA(n_components=n_components, random_state=SEED)
        pipe = Pipeline([("scaler", StandardScaler()), ("reducer", reducer), ("clf", clf)])
        pipe.fit(X_train, y_train)
        explained = pipe.named_steps["reducer"].explained_variance_ratio_
        extra_info["explained_variance_ratio"] = [round(float(v), 4) for v in explained]
        extra_info["total_explained_variance"] = round(float(explained.sum()), 4)
    elif method_norm in ("sfs", "sequential"):
        method_norm = "sfs"
        if direction_norm not in ("forward", "backward"):
            return json.dumps(
                {
                    "error": f"Invalid SFS direction '{direction_norm}'.",
                    "hint": "Use 'forward' or 'backward'.",
                }
            )
        selector = SequentialFeatureSelector(
            clf, n_features_to_select=n_components, direction=direction_norm, cv=3
        )
        pipe = Pipeline([("scaler", StandardScaler()), ("selector", selector), ("clf", clf)])
        pipe.fit(X_train, y_train)
        mask = pipe.named_steps["selector"].get_support()
        selected_names = [str(f) for f, m in zip(data.feature_names, mask) if m]
        extra_info["direction"] = direction_norm
        extra_info["selected_features"] = selected_names
    else:
        return json.dumps(
            {
                "error": f"Unsupported method '{method_norm}'.",
                "hint": "Use 'pca' or 'sfs'.",
            }
        )

    test_acc = accuracy_score(y_test, pipe.predict(X_test))
    cv_scores = cross_val_score(pipe, data.data, data.target, cv=cv)

    result = {
        "tool": "feature_engineering_pipeline",
        "dataset": name,
        "method": method_norm,
        "original_features": int(n_features),
        "n_components": int(n_components),
        "classifier": clf_norm,
        "cv_folds": cv_folds,
        "test_accuracy": round(float(test_acc), 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
    }
    result.update(extra_info)
    return json.dumps(result)


# ---------------------------------------------------------------------------
# Task 2.2 — Expanded Tool 3: Regularized Deep PyTorch Classifier
# ---------------------------------------------------------------------------
class RegularizedMLP(nn.Module):
    """Configurable MLP with BatchNorm1d, ReLU, and Dropout regularization."""

    def __init__(self, input_dim: int, hidden_dims: list, num_classes: int, dropout: float):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_regularized_pytorch_mlp(
    dataset_name: str,
    hidden_dims: list = None,
    dropout: float = 0.25,
    epochs: int = 80,
    lr: float = 0.01,
    scheduler_type: str = "step",
    weight_decay: float = 1e-4,
) -> str:
    """
    Train a deep PyTorch MLP with BatchNorm1d, Dropout, AdamW/weight decay,
    and a learning rate scheduler ('step' or 'plateau').
    """
    try:
        name, data = _load_dataset(dataset_name)
    except ValueError as e:
        return json.dumps({"error": str(e), "hint": f"Use one of: {list(DATASETS.keys())}"})

    if hidden_dims is None:
        hidden_dims = [64, 32]
    elif isinstance(hidden_dims, int):
        hidden_dims = [hidden_dims]
    elif not isinstance(hidden_dims, list) or not all(isinstance(d, int) and d > 0 for d in hidden_dims):
        return json.dumps(
            {
                "error": f"Invalid hidden_dims={hidden_dims}. Must be a list of positive integers.",
                "hint": "Retry with hidden_dims=[64, 32].",
            }
        )

    try:
        dropout = float(dropout)
        epochs = int(epochs)
        lr = float(lr)
        weight_decay = float(weight_decay)
    except (TypeError, ValueError) as e:
        return json.dumps({"error": f"Parameter type error: {e}"})

    if not (0.0 <= dropout < 0.9):
        return json.dumps(
            {
                "error": f"Invalid dropout={dropout}. Must be in [0.0, 0.9).",
                "hint": "Retry with dropout=0.25.",
            }
        )
    if not (1e-6 <= lr <= 1.0):
        return json.dumps(
            {
                "error": f"Unsafe learning rate lr={lr}. Risks exploding gradients / NaN loss.",
                "hint": "Retry with lr=0.005 or lr=0.01.",
            }
        )
    if epochs < 1 or epochs > 1000:
        return json.dumps({"error": f"Invalid epochs={epochs}. Must be between 1 and 1000."})

    scheduler_norm = str(scheduler_type).lower().strip()
    if scheduler_norm not in ("step", "plateau", "none"):
        return json.dumps(
            {
                "error": f"Unsupported scheduler_type='{scheduler_norm}'.",
                "hint": "Use 'step', 'plateau', or 'none'.",
            }
        )

    torch.manual_seed(SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_test, dtype=torch.float32)
    y_val_t = torch.tensor(y_test, dtype=torch.long)

    num_classes = len(np.unique(data.target))
    model = RegularizedMLP(X_train.shape[1], hidden_dims, num_classes, dropout)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = None
    if scheduler_norm == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.5)
    elif scheduler_norm == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    final_loss = float("nan")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_t)
        loss = criterion(outputs, y_t)

        if torch.isnan(loss) or torch.isinf(loss):
            return json.dumps(
                {
                    "error": f"NaN/Inf loss encountered at epoch {epoch + 1} (lr={lr}).",
                    "hint": "Retry with a smaller learning rate (e.g., lr=0.001) or lower dropout.",
                }
            )

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        final_loss = float(loss.item())

        if scheduler_norm == "step":
            scheduler.step()
        elif scheduler_norm == "plateau":
            scheduler.step(final_loss)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_loss = float(criterion(val_logits, y_val_t).item())
        test_preds = torch.argmax(val_logits, dim=1)
        acc = (test_preds == y_val_t).float().mean().item()

    current_lr = optimizer.param_groups[0]["lr"]

    return json.dumps(
        {
            "tool": "train_regularized_pytorch_mlp",
            "framework": "PyTorch",
            "dataset": name,
            "hidden_dims": hidden_dims,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "scheduler": scheduler_norm,
            "epochs": epochs,
            "initial_lr": lr,
            "final_lr": round(float(current_lr), 6),
            "final_train_loss": round(final_loss, 4),
            "val_loss": round(val_loss, 4),
            "test_accuracy": round(float(acc), 4),
        }
    )


AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_hyperparameters": tune_hyperparameters,
    "feature_engineering_pipeline": feature_engineering_pipeline,
    "train_regularized_pytorch_mlp": train_regularized_pytorch_mlp,
}
