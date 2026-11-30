# Raw Data Handling

Place the source CSV locally (never commit borrower-level records). Run the aggregate audit from the project root:

```bash
python LendingClub_Model_Research/src/dataset_audit.py path/to/accepted_2007_to_2018Q4.csv --out LendingClub_Model_Research/reports/audit_raw
```

The audit writes aggregate JSON/CSV outputs, SHA-256, column missingness and loan-status/date counts. It does not write row-level borrower records. Its duplicate counter is chunk-local and may undercount duplicates across chunk boundaries.

## Privacy and repository policy
- Do not commit raw Lending Club files or borrower-level data/predictions.
- Review aggregate artifacts for sensitive disclosure before sharing.
- Keep local raw data outside tracked repository directories when possible.
- Record dataset source, terms, date and checksum for reproducibility.
