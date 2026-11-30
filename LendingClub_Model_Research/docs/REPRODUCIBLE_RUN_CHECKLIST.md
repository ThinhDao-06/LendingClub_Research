# Reproducible Run Checklist

Before a run:
- [ ] Raw file is kept private; no borrower rows committed to Git.
- [ ] SHA-256 and file metadata recorded.
- [ ] Target labels and exclusions are documented.
- [ ] Decision timestamp and feature scenario are documented.
- [ ] Split boundaries are locked and temporal.
- [ ] Preprocessing is fitted only on training data.
- [ ] Validation is used for selection/calibration/threshold decisions.
- [ ] Test predictions are generated only after model selection is locked.

After a run:
- [ ] Save config, seed, versions, commit SHA, run timestamp.
- [ ] Save aggregate data audit and target counts.
- [ ] Save test predictions only if policy/privacy permits; otherwise aggregate metrics only.
- [ ] Report prevalence, threshold, confusion matrix and confidence intervals.
- [ ] Calibration and economic analysis use explicit assumptions.
- [ ] Describe selection bias (only loans with observable outcomes).
- [ ] Results are marked reproducible only after rerunning from raw data.
