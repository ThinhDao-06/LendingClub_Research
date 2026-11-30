from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from src.features import make_preprocessor

def build_models(numeric_cols, categorical_cols, cfg, pos_weight=None):
    rs = int(cfg["project"]["random_state"])
    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs", random_state=rs),
        "DecisionTree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=100, class_weight="balanced", random_state=rs),
        "RandomForest": RandomForestClassifier(n_estimators=int(cfg["models"]["random_forest_n_estimators"]), max_depth=14, min_samples_leaf=50, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=rs),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=250, max_depth=14, min_samples_leaf=50, max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=rs),
    }
    if not cfg["models"].get("include_decision_tree", True):
        models.pop("DecisionTree", None)
    if not cfg["models"].get("include_extra_trees", True):
        models.pop("ExtraTrees", None)
    if cfg["models"].get("include_mlp", True):
        from src.models.neural import EpochMLPClassifier
        models["ProposedMLP"] = EpochMLPClassifier(hidden_layer_sizes=(128, 64), max_epochs=int(cfg["models"].get("mlp_max_epochs", 30)),
                                                   patience=int(cfg["models"].get("mlp_patience", 4)), random_state=rs)
    if cfg["models"].get("include_deep", False):
        from src.models.deep import DeepTabularClassifier
        m = cfg["models"]
        models["DeepNet"] = DeepTabularClassifier(hidden_layer_sizes=tuple(m.get("deep_hidden", [256, 128, 64])), dropout=float(m.get("deep_dropout", 0.2)),
                                                  max_epochs=int(m.get("deep_max_epochs", 25)), patience=int(m.get("deep_patience", 4)),
                                                  batch_size=int(m.get("deep_batch_size", 2048)), max_train_rows=m.get("deep_max_train_rows"), random_state=rs)
    if cfg["models"].get("include_xgboost", True):
        try:
            from xgboost import XGBClassifier
            models["XGBoost"] = XGBClassifier(scale_pos_weight=(pos_weight or 1.0), n_estimators=350, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=3, eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=rs)
        except ImportError: pass
    if cfg["models"].get("include_lightgbm", True):
        try:
            from lightgbm import LGBMClassifier
            models["LightGBM"] = LGBMClassifier(n_estimators=350, learning_rate=0.04, num_leaves=31, max_depth=-1, subsample=0.85, colsample_bytree=0.85, reg_lambda=2, class_weight="balanced", verbosity=-1, n_jobs=-1, random_state=rs)
        except ImportError: pass
    if cfg["models"].get("include_catboost", True):
        try:
            from catboost import CatBoostClassifier
            models["CatBoost"] = CatBoostClassifier(iterations=400, depth=6, learning_rate=0.04, loss_function="Logloss", eval_metric="AUC", verbose=False, random_seed=rs, allow_writing_files=False, thread_count=-1, auto_class_weights="Balanced")
        except ImportError: pass
    # Mỗi pipeline có preprocessor RIÊNG: tránh việc nhiều mô hình dùng chung một object đã fit.
    return {name: Pipeline([("preprocess", make_preprocessor(numeric_cols, categorical_cols)), ("model", model)])
            for name, model in models.items()}
