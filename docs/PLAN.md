# Delivery plan and verification gates

Each phase ends in a gate: something that can be run and that can fail.

| # | Phase | Output | Gate |
|---|-------|--------|------|
| 1 | Understand the data | Data-quality findings, assumptions | `profile` regenerates every finding in `reports/data_quality.json` |
| 2 | Load into PostgreSQL | `raw.leads`, faithful to the CSV | Row count equals the CSV; repeated or concurrent loads add nothing; a malformed file changes nothing |
| 3 | Clean | One row per lead, typed, validated | Tests: duplicates collapse deterministically, impossible values become missing, input is not mutated |
| 4 | Features | Fixed allow-list | Tests: changing the target, margin or ID cannot change the model matrix |
| 5 | Model selection | Rolling-origin validation on April-July | Each curve grows the training history before a fixed validation month. Only validation scores drive selection. August remains separate. |
| 6 | Final evaluation | Metrics with confidence intervals on August | Evaluate the saved artifact, keep tied scores together and handle unavailable outcomes without blocking scoring |
| 7 | Scoring | `ml.lead_predictions`, `sales.call_queue` | One prediction per lead, valid scores and tiers, consecutive ranks in both the full batch and the held-out queue |
| 8 | Monitoring | `ml.monitoring_metrics` | Tests separate conversion drift from calibration drift, handle zero purchases and defer checks without labels |
| 9 | Reproducibility | Same input, same output | Two runs give the same model version, probabilities and chart files |
| 10 | Integrity | `audit` | Replay full and partial batches, detect corrupted fields and independently check the ordered sales queue |
| 11 | Docker | `docker compose up --build` | CI builds from a clean checkout, runs everything, then queries the database |

## Decisions fixed before looking at August performance

1. August is the final test month. It is evaluated after the model is chosen.
2. Compute average precision (PR-AUC) for each candidate in May, June and July, then average the three scores.
3. Choose the first candidate in simplicity order within 0.005 of the best mean PR-AUC.
   Standard logistic regression precedes the version with balanced class weights.
4. Keep the original class mix. Review calibration and precision at call capacity separately.

August conversion rates were visible during exploration. The first August evaluation followed
model selection. A subsequent revision added policy expiry to the business rule while keeping
the fitted model unchanged. The comparison with that rule needs a fresh test period.
