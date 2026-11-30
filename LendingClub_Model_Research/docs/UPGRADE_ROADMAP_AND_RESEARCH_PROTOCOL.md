# Lending Club Research Upgrade Protocol

## Scope and reproducibility
This upgrade is additive and is proposed on branch `research-upgrade-audit-2026`. It does not replace existing results or claim that experiments have been rerun on the raw dataset. The raw Lending Club file is not committed to this repository.

## Research question
How well do models trained on historical Lending Club loans distinguish observed charged-off loans from fully-paid loans, and how robust, calibrated and decision-useful are predictions over later origination periods?

## Target definition
- Positive (1): `Charged Off`
- Negative (0): `Fully Paid`
- Exclude other loan statuses from the primary binary outcome unless a separately documented outcome-maturity analysis supports inclusion.
- This label is observed only for accepted/originated loans with outcome status available. Do not generalize to all applicants or rejected applicants.

## Temporal design
1. Freeze an origination-date cutoff scheme before inspecting final test results.
2. Fit transformations, imputation, encoding, feature selection, calibration and threshold selection using training/validation only.
3. Use validation for model selection, threshold and calibration-method selection.
4. Use test once for the locked final evaluation. Additional exploratory test analyses must be labelled exploratory.
5. Document the exact date ranges, sample counts, target prevalence, exclusions and cutoff boundaries in run metadata.

## Feature timing and leakage
Document each feature's availability at decision time. The candidate list in `docs/FEATURE_TIMING_AUDIT.md` is a screening aid, not an automatic ban. Pricing/underwriting outputs (for example grade, sub_grade or interest rate) may be valid in a pricing-aware prediction scenario but should not be conflated with an applicant-only/origination scenario. Remove post-origination payment, delinquency, recovery, settlement and loan outcome fields from predictive inputs.

## Experiments to report
- Baselines: prevalence-only, Logistic Regression.
- Tree/boosting models only if the same splits and feature timing are used.
- ROC-AUC, average precision (PR-AUC/AP), precision, recall, F1, confusion matrix, Brier score and log loss; report threshold and prevalence.
- Calibration curves and Brier score; fit calibrators without test data.
- Bootstrap confidence intervals on locked test predictions (if computationally feasible).
- Period-level metrics and target prevalence; PSI/drift metrics with explicit bins and caveats.
- Economic policy simulations with assumptions (EAD, LGD, revenue, costs) stated; they are not actual bank profit or regulatory capital estimates.
- Group diagnostics for permitted and available groups, reporting sample size, rates and uncertainty; avoid unsupported claims of fairness.

## Data provenance
Every run should record: data source URL/license/terms as known, download date, SHA-256, row/column counts, filter definitions, split boundaries, package versions, seed, config, run timestamp and code commit SHA. Do not publish sensitive data or raw borrower-level files.

## Reproducibility status
The repository's existing experiment artifacts are historical artifacts until they are regenerated and their provenance is verified. This upgrade branch adds audit tooling and protocol documentation only; it does not certify existing metrics.
