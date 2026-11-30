# Results Interpretation Guide

- ROC-AUC measures ranking discrimination across thresholds; it does not validate calibration or policy utility.
- Average Precision is prevalence-sensitive; always report the test prevalence and define the implementation used.
- Precision/recall/F1 are threshold-specific. State how the threshold was chosen and never tune it on test.
- Brier score and log loss assess probabilistic predictions; lower is better but comparisons depend on prevalence and calibration.
- Calibration should be examined visually and numerically, ideally by period and on validation/test without fitting on test.
- Period-wise results may be noisy; report group sizes and uncertainty.
- A policy/approval simulation is not causal evidence: outcomes for rejected applicants are unobserved, selection bias exists, and cost assumptions drive simulated results.
- Fairness metrics are diagnostics, not a legal compliance determination. Protected attributes may be unavailable or inappropriate to infer.
- Lending Club's accepted/originated loans are not representative of every applicant or rejected applicant. Results should be framed accordingly.
- Existing experiment artifacts are not independently verified until the full run is reproduced with provenance.
