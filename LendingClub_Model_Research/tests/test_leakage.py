from src.data import LEAKAGE_OR_POST_ORIGINATION

def test_known_leakage_list_contains_repayment_columns():
    assert {'total_pymnt','recoveries','last_pymnt_d','out_prncp'}.issubset(LEAKAGE_OR_POST_ORIGINATION)
