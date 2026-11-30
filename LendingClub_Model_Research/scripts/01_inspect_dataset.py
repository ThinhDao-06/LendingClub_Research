from pathlib import Path
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import load_config, project_path
from src.data import load_raw
cfg=load_config(); path=project_path(cfg['data']['raw_csv'])
df=load_raw(path,cfg['project'].get('max_rows',0))
print('Shape:',df.shape)
print('\nTarget distribution:')
print(df['loan_status'].value_counts(dropna=False).head(20))
print('\nMissingness top 30:')
print(df.isna().mean().sort_values(ascending=False).head(30).to_string())
print('\nDuplicate rows:',df.duplicated().sum())
