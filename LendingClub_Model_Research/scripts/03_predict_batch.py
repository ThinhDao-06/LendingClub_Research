import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.inference import predict_file
parser=argparse.ArgumentParser(description='Batch inference with final LendingClub model')
parser.add_argument('--input',required=True,help='CSV containing raw LendingClub origination columns; derived model features are created automatically')
parser.add_argument('--output',default='reports/batch_predictions.csv')
args=parser.parse_args()
predict_file(args.input,args.output,ROOT)
print('Saved:',args.output)
