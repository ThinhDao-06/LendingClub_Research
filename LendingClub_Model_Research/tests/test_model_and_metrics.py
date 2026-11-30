import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.features import make_preprocessor
from src.evaluation.metrics import choose_threshold, evaluate
from src.data import prepare_dataset, select_features
from src.splitting import temporal_split

def test_pipeline_fit_and_metrics(synthetic_loans):
    df=prepare_dataset(synthetic_loans)
    num,cat=select_features(df)
    tr,va,te=temporal_split(df,min_split_size=50)
    pipe=Pipeline([('preprocess',make_preprocessor(num,cat)),('model',LogisticRegression(max_iter=300))])
    pipe.fit(tr[num+cat],tr.loan_default)
    prob=pipe.predict_proba(va[num+cat])[:,1]
    threshold,score=choose_threshold(va.loan_default,prob)
    metrics=evaluate(va.loan_default,prob,threshold)
    assert 0.05 <= threshold <= 0.95
    assert 0 <= metrics['pr_auc_average_precision'] <= 1
    assert metrics['confusion_matrix'] and len(metrics['confusion_matrix'])==2
