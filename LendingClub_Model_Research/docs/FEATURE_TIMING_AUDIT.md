# Feature Timing Audit (screening list)

The decision-time definition must be explicit for every feature. A field is acceptable only if its value is demonstrably available at the prediction timestamp in the intended use case.

| Field/group | Screening guidance | Scenario |
|---|---|---|
| Applicant profile / income / employment / credit history | Verify collection time, freshness, missingness and lawful/appropriate use | Applicant-only if available at application |
| `loan_amnt` | Usually requested at application; verify definition | Applicant-only |
| `funded_amnt`, `funded_amnt_inv` | Funding outcomes/amounts may be post-decision; verify timestamp | Pricing/funding-aware only if available |
| `installment`, `int_rate` | May be calculated/assigned during pricing; explicitly define decision point | Pricing-aware scenario |
| `grade`, `sub_grade` | Lending Club underwriting outputs; not independent applicant attributes | Pricing-aware scenario |
| `issue_d` | Origination date; split key, not ordinarily a predictive feature | Temporal split |
| `loan_status` | Target/eligibility filter; never feature | Target |
| Payment history, delinquency, recovery, collection, settlement, balance after origination | Post-origination outcomes | Exclude |
| `total_pymnt`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `out_prncp`, `out_prncp_inv` | Outcome/servicing fields; exclude from origination prediction | Exclude |
| `pymnt_plan`, `hardship_flag`, `debt_settlement_flag`, `settlement_*` | Usually post-origination servicing/outcome information | Exclude |
| `*_d` date fields | Audit individually; some dates are target/servicing dates | Avoid blanket use |

This table is a review checklist, not an assertion about every historical schema variant. Keep a feature dictionary with definition, source, timestamp and scenario.
