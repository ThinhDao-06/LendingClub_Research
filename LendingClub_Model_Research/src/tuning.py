import numpy as np
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import randint, loguniform, uniform

def parameter_spaces(model_names, seed=42):
    spaces = {}
    if "LogisticRegression" in model_names:
        spaces["LogisticRegression"] = {"model__C": loguniform(1e-3, 10)}
    if "ProposedMLP" in model_names:
        spaces["ProposedMLP"] = {"model__hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128)], "model__alpha": loguniform(1e-6, 1e-2),
                                 "model__learning_rate_init": loguniform(3e-4, 5e-3), "model__batch_size": [1024, 2048, 4096]}
    if "DecisionTree" in model_names:
        spaces["DecisionTree"] = {"model__max_depth": randint(3, 16), "model__min_samples_leaf": randint(30, 300), "model__min_samples_split": randint(60, 600)}
    if "RandomForest" in model_names:
        spaces["RandomForest"] = {"model__n_estimators": randint(150, 451), "model__max_depth": randint(6, 22), "model__min_samples_leaf": randint(20, 160), "model__max_features": ["sqrt", 0.5, 0.8]}
    if "ExtraTrees" in model_names:
        spaces["ExtraTrees"] = {"model__n_estimators": randint(150, 451), "model__max_depth": randint(6, 22), "model__min_samples_leaf": randint(20, 160), "model__max_features": ["sqrt", 0.5, 0.8]}
    if "XGBoost" in model_names:
        spaces["XGBoost"] = {"model__n_estimators": randint(150, 501), "model__max_depth": randint(3, 9), "model__learning_rate": loguniform(0.015, 0.15), "model__subsample": uniform(0.65, 0.3), "model__colsample_bytree": uniform(0.65, 0.3), "model__reg_lambda": loguniform(0.1, 15)}
    if "LightGBM" in model_names:
        spaces["LightGBM"] = {"model__n_estimators": randint(150, 501), "model__num_leaves": randint(15, 64), "model__learning_rate": loguniform(0.015, 0.15), "model__min_child_samples": randint(20, 120), "model__reg_lambda": loguniform(0.1, 15)}
    if "CatBoost" in model_names:
        spaces["CatBoost"] = {"model__iterations": randint(150, 501), "model__depth": randint(4, 9), "model__learning_rate": loguniform(0.015, 0.15), "model__l2_leaf_reg": loguniform(1, 15)}
    return spaces

def tune_one(name, estimator, X, y, n_iter=4, cv_splits=3, random_state=42):
    cv = TimeSeriesSplit(n_splits=cv_splits)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_spaces([name])[name],
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        verbose=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X, y)
    return search.best_estimator_, {
        "best_cv_average_precision": float(search.best_score_),
        "best_params": search.best_params_,
        "n_trials": int(n_iter),
        "cv": f"TimeSeriesSplit({cv_splits})",
    }


# ----------------------------------------------------------------- Optuna (Bayesian, TPE) + TimeSeriesSplit
def _optuna_params(name, trial):
    if name == "LogisticRegression":
        return {"model__C": trial.suggest_float("C", 1e-3, 10, log=True)}
    if name == "RandomForest":
        return {"model__n_estimators": trial.suggest_int("n_estimators", 150, 450), "model__max_depth": trial.suggest_int("max_depth", 6, 22),
                "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 160), "model__max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.8])}
    if name == "XGBoost":
        return {"model__n_estimators": trial.suggest_int("n_estimators", 150, 500), "model__max_depth": trial.suggest_int("max_depth", 3, 8),
                "model__learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True), "model__subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95), "model__reg_lambda": trial.suggest_float("reg_lambda", 0.1, 15, log=True)}
    if name == "LightGBM":
        return {"model__n_estimators": trial.suggest_int("n_estimators", 150, 500), "model__num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "model__learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True), "model__min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
                "model__reg_lambda": trial.suggest_float("reg_lambda", 0.1, 15, log=True)}
    return None


OPTUNA_MODELS = {"LogisticRegression", "RandomForest", "XGBoost", "LightGBM"}


def tune_optuna(name, estimator, X, y, n_trials=8, cv_splits=3, random_state=42):
    import optuna
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = TimeSeriesSplit(n_splits=cv_splits)

    def objective(trial):
        model = clone(estimator).set_params(**_optuna_params(name, trial))
        return float(np.mean(cross_val_score(model, X, y, cv=cv, scoring="average_precision", n_jobs=1, error_score="raise")))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=int(n_trials))
    best = clone(estimator).set_params(**{f"model__{k}": v for k, v in study.best_params.items()}).fit(X, y)
    return best, {"best_cv_average_precision": float(study.best_value), "best_params": {f"model__{k}": v for k, v in study.best_params.items()},
                  "n_trials": int(n_trials), "cv": f"TimeSeriesSplit({cv_splits})", "method": "Optuna (TPE, Bayesian)"}


def tune_model(name, estimator, X, y, method="optuna", n_iter=4, cv_splits=3, random_state=42):
    """Optuna cho 4 mô hình của đề cương (Logistic, Random Forest, XGBoost, LightGBM); các mô hình mở rộng dùng RandomizedSearchCV."""
    if method == "optuna" and name in OPTUNA_MODELS:
        return tune_optuna(name, estimator, X, y, n_iter, cv_splits, random_state)
    best, meta = tune_one(name, estimator, X, y, n_iter, cv_splits, random_state)
    meta["method"] = "RandomizedSearchCV"
    return best, meta
