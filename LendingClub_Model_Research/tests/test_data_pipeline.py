from src.data import prepare_dataset, select_features
from src.splitting import temporal_split

def test_target_mapping_and_other_status_removed(synthetic_loans):
    df=synthetic_loans.copy(); df.loc[0,'loan_status']='Current'
    out=prepare_dataset(df)
    assert set(out.loan_default.unique()).issubset({0,1})
    assert 'Current' not in set(out.loan_status)
    assert out.loan_default.dtype.name=='int8'

def test_post_origination_fields_not_features(synthetic_loans):
    out=prepare_dataset(synthetic_loans)
    num,cat=select_features(out)
    cols=set(num+cat)
    assert 'total_pymnt' not in cols
    assert 'recoveries' not in cols
    assert 'loan_status' not in cols
    assert 'issue_d' not in cols

def test_temporal_split_is_ordered(synthetic_loans):
    out=prepare_dataset(synthetic_loans)
    tr,va,te=temporal_split(out,min_split_size=50)
    assert tr.issue_date.max() <= va.issue_date.min()
    assert va.issue_date.max() <= te.issue_date.min()
    assert len(tr)+len(va)+len(te)==len(out)
