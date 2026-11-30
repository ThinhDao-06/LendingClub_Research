import numpy as np
import pandas as pd
import pytest

@pytest.fixture
def synthetic_loans():
    rng=np.random.default_rng(7); n=900
    dates=pd.date_range('2014-01-01',periods=n,freq='D')
    income=rng.lognormal(10.5,0.5,n)
    rate=np.clip(rng.normal(13,4,n),5,28)
    p=1/(1+np.exp(-(-3.5+0.000012*(60000-income)+0.09*(rate-12))))
    status=np.where(rng.random(n)<p,'Charged Off','Fully Paid')
    return pd.DataFrame({
        'loan_status':status,'issue_d':dates.strftime('%b-%Y'),
        'loan_amnt':rng.integers(1000,35000,n),'int_rate':rate,
        'annual_inc':income,'dti':rng.uniform(1,40,n),
        'grade':rng.choice(list('ABCDEFG'),n),'term':rng.choice([' 36 months',' 60 months'],n),
        'total_pymnt':rng.uniform(0,50000,n),'recoveries':rng.uniform(0,1000,n),
    })
