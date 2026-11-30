#!/usr/bin/env python3
"""Chunked, non-destructive Lending Club CSV audit. Outputs aggregate files only.

Usage:
  python src/dataset_audit.py path/to/accepted.csv --out reports/audit_raw
"""
from __future__ import annotations
import argparse, hashlib, json, os
from collections import Counter
from datetime import datetime, timezone
import pandas as pd

TARGET_MAP = {"Fully Paid": 0, "Charged Off": 1}
STATUS = "loan_status"
DATE = "issue_d"
LEAKAGE_CANDIDATES = [
    "loan_status", "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
    "total_rec_int", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "out_prncp", "out_prncp_inv",
    "debt_settlement_flag", "hardship_flag", "settlement_status", "settlement_date",
    "settlement_amount", "settlement_percentage", "settlement_term",
]

def sha256_file(path: str) -> str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv_path")
    p.add_argument("--out",default="reports/audit_raw")
    p.add_argument("--chunksize",type=int,default=100_000)
    args=p.parse_args()
    os.makedirs(args.out,exist_ok=True)
    totals=Counter(); missing=Counter(); status=Counter(); date_counts=Counter()
    columns=None; dtype_counts=Counter()
    for chunk in pd.read_csv(args.csv_path, chunksize=args.chunksize, low_memory=False):
        if columns is None: columns=list(chunk.columns)
        totals["rows"] += len(chunk)
        totals["duplicate_rows_chunk"] += int(chunk.duplicated().sum())
        for c in chunk.columns:
            missing[c]+=int(chunk[c].isna().sum())
            dtype_counts[str(chunk[c].dtype)]+=1
        if STATUS in chunk:
            status.update(chunk[STATUS].fillna("<missing>").astype(str).value_counts().to_dict())
        if DATE in chunk:
            date_counts.update(chunk[DATE].fillna("<missing>").astype(str).value_counts().to_dict())
    summary={
      "audit_timestamp_utc":datetime.now(timezone.utc).isoformat(),
      "file_basename":os.path.basename(args.csv_path),
      "sha256":sha256_file(args.csv_path),
      "file_size_bytes":os.path.getsize(args.csv_path),
      "rows":totals["rows"], "columns":columns,
      "missing_count_by_column":dict(missing),
      "status_counts":dict(status),
      "issue_date_value_counts":dict(date_counts),
      "candidate_leakage_columns_present":[c for c in LEAKAGE_CANDIDATES if c in (columns or [])],
      "duplicate_rows_chunkwise_sum":totals["duplicate_rows_chunk"],
      "notes":["Duplicate counts are chunk-local and can miss duplicates spanning chunk boundaries.",
                "No borrower-level rows are written to outputs.",
                "Candidate leakage fields require timestamp/scenario review; the list is not an automatic feature filter."]
    }
    with open(os.path.join(args.out,"dataset_audit.json"),"w",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,ensure_ascii=False)
    pd.DataFrame({"column":columns or [],"missing_count":[missing[c] for c in columns or []],
                  "missing_pct":[missing[c]/max(totals["rows"],1)*100 for c in columns or []]}).to_csv(
                  os.path.join(args.out,"missingness.csv"),index=False)
    pd.DataFrame(status.items(),columns=["loan_status","count"]).to_csv(os.path.join(args.out,"status_counts.csv"),index=False)
    print(json.dumps({"rows":totals["rows"],"columns":len(columns or []),"sha256":summary["sha256"],
                      "outputs":args.out},indent=2))
if __name__=="__main__": main()
