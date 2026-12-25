# Lead scoring for telesales

Estimates the probability that each abandoned lead completes a purchase, and gives the sales
team a ranked call list in PostgreSQL.

**August results.** The model's top 938 leads (10%) included **173 recorded buyers**.
At the same capacity, the [business rule](#business-rule) would select about **158** buyers
on average and random selection about **69**. The 95% interval for the model's advantage
over the rule includes zero. These results cannot tell us how many extra sales a call would cause.

**Can sales rely on the scores?** The top 10% converted at 2.5 times the August average.
The model predicted 9.55% overall, while the export recorded 7.38%. I kept the original model
because [the August outcomes may be incomplete](#why-i-kept-the-original-model).
The [production workflow](#proposed-production-workflow) explains how to verify outcomes
and decide when to update the model.

For a guided tour of every stage and the reason for each choice, open
[docs/explainer.html](docs/explainer.html) in a browser (GitHub shows only its source, so clone or
download it first).

## Run it

Use Docker with Compose v2.24 or later. To reproduce the results, place the original Okala
export in `data/leads.csv`. The repository excludes the export. Without it, you can still
run the tests on synthetic data with `docker compose run --rm --build test`.

Run the full pipeline from the repository root with the export in place.

```bash
docker compose run --rm --build app
```

This starts PostgreSQL, waits for it, and runs every stage: load, profile, train, evaluate,
predict, monitor, audit. PostgreSQL keeps running afterwards. Then ask for the ten best leads:

```bash
docker compose exec db psql -U leads -d leads -c "SELECT lead_id, purchase_probability, priority_rank, predicted_at, model_version FROM sales.call_queue ORDER BY priority_rank LIMIT 10"
```

The default run scores all 50,000 leads. The sales view keeps the 9,380 held-out leads and
assigns consecutive ranks from 1 to 9,380. This simulates a call list on historical data.
The export does not say who was still open and contactable.

To refresh the queue without retraining, run `predict` again.

| Command | What it does |
|---|---|
| `docker compose run --rm app load` | Appends the CSV to `raw.leads`. Loading the same file again adds nothing. For a new file: put it in `data/` and add `--file data/<name>.csv` |
| `docker compose run --rm app profile` | Data-quality report and EDA charts |
| `docker compose run --rm app train` | Compares models, generates fold diagnostics and learning curves, then fits, registers and activates the winner. `--test-start 2026-09-01` retrains on newer data |
| `docker compose run --rm app activate <version>` | Rolls back to an earlier model. Run `predict` afterwards: the queue keeps the old scores until then |
| `docker compose run --rm app evaluate` | Evaluates labelled leads after training. If none are labelled, records `awaiting_labels` |
| `docker compose run --rm app predict` | Scores all leads; `--since 2026-08-20` scores only recent ones, and the visible queue then holds only those |
| `docker compose run --rm app monitor` | Drift checks; `--fail-on-alert` exits with code 2 for a scheduler |
| `docker compose run --rm app audit` | Replays the latest scoring batch and verifies the sales queue |
| `docker compose run --rm --build test` | All tests, against a separate in-memory PostgreSQL |
| `docker compose --profile test down -v` | Stops everything and deletes the database |

- **After changing code**, add `--build`. `data/` is mounted read-only, so new files need no rebuild
  and the pipeline can never change its source.
- **Without Docker**, for development: `uv sync --locked`, then `uv run pytest`. `uv.lock` is the only
  list of resolved versions; Docker and CI install from it too. The integration tests also need
  `TEST_DATABASE_URL`.
- **File ownership:** output files belong to whoever owns the project folder. Nothing to configure.
- **Docker Hub or PyPI not reachable:** set mirrors in `.env`; see [.env.example](.env.example).
- **From the host**, the database is `postgresql://leads:leads@localhost:5433/leads`.

## Assumptions

1. **The domain is insurance.** The brief describes fast-moving consumer goods, but the data has
   insurers, policy expiry dates and third-party/car-body products. I followed the data.
2. **I assume the inputs were available at scoring time.** `Created At` orders the leads.
   A recent enquiry and a payment choice can both signal intent before abandonment, so
   I kept `Incoming Call Last 24h` and `Payment Type` for this analysis. The target is
   excluded from the inputs. The export cannot verify the timing assumptions below.

   | Input | Required at the scoring cutoff | How leakage could occur |
   |---|---|---|
   | `Incoming Call Last 24h` | The 24-hour window ends at the cutoff | A later support call about a completed purchase is counted |
   | `Payment Type` | The recorded method was shown or selected before abandonment | Checkout writes it only after the sale |
   | Sessions, offer views and offer page visits | Only activity available by the cutoff is included | The counts include a later purchase session |

   In a separate check, removing both fields reduced mean validation precision at 10% from
   **25.1% to 24.5%** and PR-AUC from **0.208 to 0.204**. This measures sensitivity.
   It cannot establish when either value was known. The [automated check](reports/feature_ablation.csv)
   removes the incoming call field alone.

   **Before deployment**, verify event times and data arrival times in the source logs.
   Rebuild historical features using only values available by each cutoff. Exclude any field
   whose timing cannot be verified, then retrain and re-evaluate the model and any affected rule.

3. **I use `Completed Purchase` as supplied.** A zero counts as a negative in this evaluation.
   The export gives no purchase window, purchase timestamp or extraction time. Recent zeros
   could still represent pending outcomes.

4. **A later file is newer information.** If a lead appears again in a later file, for example with
   its outcome, that version replaces the earlier one in everything derived.
5. **Prices and margins share one currency unit.** The data does not name it.

## What the data showed, and what I did about it

50,180 rows, April to 28 August 2026. 9.2% of unique leads have a recorded purchase. The numbers are regenerated in
[reports/data_quality.json](reports/data_quality.json). For each incomplete field, the report
counts raw rows and unique cleaned leads separately. The conversion rate uses only cleaned
leads with that field missing and a recorded outcome.

| Finding | Decision |
|---|---|
| 180 repeated lead IDs, identical except for a few minutes in `Created At` | Keep the first, *before* splitting, so no lead is in both training and test data |
| August has fewer recorded purchases per lead despite similar input distributions | Use time splits and monitor outcomes as well as inputs |
| Missing values before → after cleaning. Price 930 → 928, discount 542 → 541, city 936 → 932 | Impute inside the model pipeline from training data, plus a "was missing" flag for price and discount. Price uses the median *per product*, because car-body policies cost about 2.6 times as much |
| 7,135 leads have an expired policy (negative days) | Keep them: they convert at 13.1%, so this is signal and not an error |
| 7,554 leads viewed offers but "never visited the offer page"; 18,214 had sessions in the last 7 days but a last visit over 7 days ago | The columns do not mean quite what their names say. Reported, not "fixed". `Days Since Last Visit` is also left out of the model |
| No impossible values. Long tails, and values piled up at limits such as 360 minutes | No outliers removed. Values are clipped to the training range so that a future extreme cannot distort a score |
| `Expected Margin` is always 2.4-3.0% (third-party) or 3.6-4.2% (car-body) of price | Not a model input: it repeats price. Used afterwards for expected value |

![Conversion over time](charts/01_weekly_conversion.png)

## Modelling

**Validation.** Three rolling folds: train on everything before May, June or July, then predict
that month. August is evaluated only after the model is chosen. These folds preserve creation
order. The export cannot establish when the training labels became available.

**Model selection.** I fixed the selection criterion before evaluating August. The
[selector](src/lead_scoring/train.py) takes the first candidate in the order below whose
mean validation average precision (PR-AUC) is within 0.005 of the best. This favours simpler
models. Precision at call capacity and calibration are separate checks.

| Model (mean of 3 folds) | PR-AUC | ROC-AUC | Precision, top 10% | Calibration error |
|---|---|---|---|---|
| Base rate | 0.095 | 0.500 | - | 0.002 |
| [Business rule](#business-rule) | 0.167 | 0.693 | 22.0% | 0.005 |
| **Logistic regression (selected)** | **0.208** | **0.714** | **25.1%** | **0.007** |
| Logistic regression, balanced class weights | 0.208 | 0.714 | 25.0% | 0.347 |
| Gradient boosting | 0.200 | 0.709 | 24.0% | 0.007 |

Calibration error is the lead-weighted mean absolute gap between the average score and
recorded conversion in each group. I use up to ten quantile groups and keep equal scores
together. With ten or fewer distinct scores each gets its own group. The base rate has just
one group, so its small error says little about its ability to prioritise calls.

- **Why logistic regression?** It ranked buyers more accurately than gradient boosting in
  all three validation months, had low validation calibration error and supports per-lead explanations.
- **Class imbalance.** About 9% of leads had a recorded purchase, giving several thousand positives.
  I kept the original class mix and tested balanced weights. Weighting changed which leads
  made the top 10% but barely moved mean validation PR-AUC (0.20821 to 0.20827). The unweighted
  model came first under the 0.005 rule. Its calibration error was also much lower
  (0.007 vs 0.347). See the [monthly results](reports/model_comparison.csv).
- **Features.** I kept four categorical and nine numeric inputs. Adding city, device, partner,
  price comparisons and days since last visit together changed PR-AUC from 0.20821 to
  0.20803. Adding engineered features to the compact set gave 0.20849. Neither variant
  improved precision in the top 10%. Each run repeats this
  [comparison](reports/feature_ablation.csv) with logistic regression.
- **No tuning search.** Settings are ordinary, fixed values. In a quick check, regularisation from
  C=0.01 to C=1 moved validation PR-AUC by less than 0.001.

![Feature effects](charts/05_feature_effects.png)

### Business rule

Could sales prioritise leads with a simple checklist? The [rule](src/lead_scoring/modeling.py)
gives **two points** for visiting the offer page and **one point each** for at least three
offer views in seven days, a previous purchase, an incoming call in the past 24 hours, abandonment
in the past 60 minutes and a policy already expired or expiring within seven days. A logistic
regression fitted on the point total alone converts it to a probability for comparison.

I added the expiry point after reviewing the August results. The fitted logistic model
stayed the same. The tables use the revised rule throughout. Both rankings should be fixed
before comparing them again on a fresh month.

### How well do the models generalize?

The [fold report](reports/generalization_gap.csv) compares each fitted model on its training
data and on the next month. It covers all five candidates and the six metrics used in
[model comparison](reports/model_comparison.csv). A **positive gap** means training was better.
For average precision (labelled PR-AUC), ROC-AUC and precision at 10%, the gap is training
minus validation. For log loss, Brier score and calibration error, it is validation minus
training. Gaps are calculated before rounding. Only mean validation PR-AUC drives selection.

| Average precision, mean of three folds | Train | Validation | Gap |
|---|---:|---:|---:|
| Logistic regression | 0.2210 | 0.2082 | +0.0127 |
| Gradient boosting | 0.2611 | 0.1999 | +0.0613 |

Boosting fit the training leads better but ranked buyers worse in every validation month.
The larger gap is consistent with overfitting. A small gap alone cannot rule out underfitting.

![Training and validation average precision for logistic regression and gradient boosting as training history grows](charts/10_learning_curve.png)

Each panel keeps the validation month fixed. Start with the most recent 20% of earlier leads,
then extend the window backwards to 40%, 60%, 80% and 100%. Each size gets its own fitted
preprocessing and model. The final point reuses the full fold fit. Windows with only one
outcome class are skipped. The [curve data](reports/learning_curve.csv) show the actual sample
sizes. Including older leads changes both sample size and recency. Changes in purchase rate
also affect average precision. August plays no role in these diagnostics.

## Evaluation on August

| Metric | Value | 95% interval |
|---|---|---|
| ROC-AUC | 0.701 | 0.683-0.721 |
| PR-AUC (random = 0.074) | 0.156 | 0.139-0.180 |
| Precision in the top 10% | 18.4% (2.5 times average) | 16.5%-21.1% |
| Predicted / observed conversion | 1.29 | 1.22-1.38 |

PR-AUC fell from 0.208 in validation to 0.156. A lower purchase rate can reduce precision
even when ranking quality changes little. ROC-AUC moved from 0.714 to 0.701.

**Historical results at different call capacities** ([capacity.csv](reports/capacity.csv), [gain_over_rule.csv](reports/gain_over_rule.csv))

| Call capacity | Random (expected) | Rule (expected) | Model | Model minus rule, 95% interval |
|---|---|---|---|---|
| 5% (469) | 35 | 80 | **103** | +10.70 to +38.37 |
| 10% (938) | 69 | 158 | **173** | −0.03 to +32.96 |
| 20% (1,876) | 138 | 263 | **276** | −3.85 to +30.05 |
| 30% (2,814) | 208 | 354 | **376** | +4.28 to +41.71 |

For both rankings, [evaluation](src/lead_scoring/evaluation.py) gives proportional credit
for ties at the cutoff. If 10 slots remain for 20 equally ranked leads, each recorded buyer
in that group counts as half. This gives the expected result of breaking ties at random.

At 938 slots, the model selected 173 recorded buyers. The revised rule's expected count was
157.78, rounded to 158 in the table. The difference of about 15 buyers has a paired 95%
bootstrap interval that includes zero, so the advantage needs confirmation.

![Cumulative gains](charts/06_cumulative_gains.png)

### Why I kept the original model

**Ranking and calibration answer different questions.** The top 10% contained 173 of the
692 recorded August buyers. Across all August leads, the mean score was 9.55%, **2.17 percentage
points** above the recorded 7.38%. At that rate the model would forecast about 29% more purchases
than recorded. Treat forecasts and `expected_value` with caution. [Monitoring](reports/monitoring.csv)
flagged the gap while the input and score distributions changed little.

| Lead creation period | Leads | Recorded purchases | Conversion |
|---|---:|---:|---:|
| April–July | 40,620 | 3,892 | 9.58% |
| August 1–14 | 4,741 | 334 | 7.04% |
| August 15–28 | 4,639 | 358 | 7.72% |

**Could August leads have had less time to buy?** Yes. If the export was taken soon after
their creation, some purchases may have happened or been recorded later. August 28 is the
last creation date in the file. The extraction date is unknown. If shorter follow-up were
the main cause, we would expect a lower rate among the newest leads, all else equal.
The later group had a higher rate. Delayed outcomes and a real change in buying behaviour
both remain possible.

<details>
<summary>Reproduce the three cohorts in PostgreSQL</summary>

Run after loading the original export. This follows the pipeline's duplicate handling.

```sql
WITH leads AS (
    SELECT DISTINCT ON (lead_id) created_at, completed_purchase
    FROM raw.leads
    ORDER BY lead_id, ingestion_id DESC, created_at, source_row
)
SELECT CASE WHEN created_at < DATE '2026-08-01' THEN 'April–July'
            WHEN created_at < DATE '2026-08-15' THEN 'August 1–14'
            ELSE 'August 15–28' END AS cohort,
       count(*) AS leads, sum(completed_purchase) AS purchases,
       round(100 * avg(completed_purchase), 2) AS conversion_pct
FROM leads
WHERE created_at >= DATE '2026-04-01' AND created_at < DATE '2026-08-29'
GROUP BY 1 ORDER BY min(created_at);
```

</details>

**What I tested.** In a [retrospective check](reports/evaluation.json), I adjusted only the
logistic intercept using August 1–14. On August 15–28, the mean prediction moved from
**9.68% to 7.25%** against 7.72% recorded. Calibration error fell from 0.022 to 0.015.
The adjustment preserved the ranking.

**Why I left the adjustment out.** The split uses lead creation dates. We cannot tell whether
the first half's outcomes were final by August 15. Treating pending purchases as negatives
could push probabilities too low. The correction also uses August test labels, so applying
it to the original model would compromise the full-month evaluation.

**How to decide.** Obtain scoring and purchase timestamps, then revisit the same leads
in a later extract. Check which zeros became purchases within an agreed window after
scoring. Compare cohorts with equal follow-up time and test any correction on a later,
untouched cohort with complete outcomes.

### Monitoring and incomplete outcomes

The [monitoring report](reports/monitoring.csv) shows two independent comparisons.

| Check | August result | Reference |
|---|---|---|
| Conversion | 7.38% recorded, down 23.0% relative to training | Training conversion of 9.58% |
| Calibration | 9.55% predicted vs 7.38% recorded, a ratio of 1.29 | Predicted / observed ratio of 1.00 |

Each check warns at a 10% relative deviation and alerts at 20%. These are initial operating
thresholds. Each needs 100 expected purchases among labelled leads, based on the training rate
for conversion and the sum of predictions for calibration. A drop in conversion can trigger
an alert even if the model tracks it perfectly. The monitor waits for 300 leads in the window.

- **Pending outcomes.** A blank label stays pending. [Evaluation](reports/evaluation.json)
  reports labelled and pending counts. Metrics use only labelled leads and may be biased if
  early outcomes differ. With none labelled, `run-all` defers evaluation, clears stale test
  outputs and continues scoring, input monitoring and audit.
- **Zero recorded purchases.** Precision is zero. Undefined metrics such as lift, recall
  and ROC-AUC are null in JSON and blank in CSV. The monitor flags a collapse once there
  is enough volume. It omits the undefined predicted-to-observed ratio. Training and model
  selection still need historical folds with both outcomes.

### Historical capacity by day

Selecting the top 10% of each day's new leads gives 176 recorded buyers against about 155
for the rule. For a fixed limit of ten leads per day, use `daily_rank`.

```sql
SELECT lead_date, daily_rank, lead_id, purchase_probability
FROM sales.call_queue
WHERE daily_rank <= 10
ORDER BY lead_date, daily_rank;
```

The historical queue keeps eventual buyers. Filtering on `Completed Purchase` would use the
answer to select the leads and remove the very buyers the ranking is meant to find.

### Two ways to rank

| Top 10% of leads by | Buyers reached | Share of all buyers' margin |
|---|---|---|
| Purchase probability (default) | **173** | 22% |
| Expected value (probability × margin) | 117 | **33%** |

The brief asks for the leads most likely to purchase, so probability is the default. If the team is
measured on margin, sort by `expected_value`; it is stored for every lead. This is a business
decision, not a modelling one.

## Architecture

```
data/leads.csv
   │ load       strict parsing, append-only, one transaction
   ▼
raw.leads ──► clean ──► features ──► train ──► artifacts/<version>/model.joblib
   │                                   └─────► ml.model_versions (one active)
   │                                                 │
   └──────────► clean ──► features ──► predict ◄─────┘
                                          ▼
                  ml.scoring_runs, ml.lead_predictions ──► sales.call_queue
                                          │
                                    monitor ──► ml.monitoring_metrics
                                    audit: raw data ──► same scores?
```

| Module in `src/lead_scoring` | Responsibility |
|---|---|
| `config.py` | Environment settings, and modelling decisions in one place |
| `ingest.py`, `db.py`, `sql/schema.sql` | CSV to PostgreSQL, connections, tables and the view |
| `processing.py` | Cleaning and duplicates |
| `features.py` | Allowed inputs, imputation |
| `splits.py`, `modeling.py`, `train.py` | Time folds, candidate models, selection |
| `evaluation.py`, `evaluate.py` | Metric functions; the August evaluation |
| `registry.py` | Model versions, checksums, the active model |
| `predict.py`, `monitor.py`, `audit.py` | Scoring with reasons; drift checks; integrity check |
| `profile.py`, `charts.py`, `reporting.py` | Data-quality report, charts, report files |

### Historical call queue

`ml.lead_predictions` has one row per lead and scoring run: `lead_id`, `purchase_probability`,
`priority_tier`, `priority_rank`, `expected_value`, `top_reasons`, `predicted_at`, `model_version`,
`is_out_of_sample`. Its `priority_rank` covers the entire scoring run.

The simulation uses `sales.call_queue`. It filters the latest run to leads created on or after the
model's training cutoff, then numbers them from 1 in the original order (full-precision
probability descending, lead ID ascending). The view rounds scores for display only.
A held-out lead may already have bought or opted out by the time of a real call. The export
lacks the history needed to determine eligibility at that moment.
`daily_rank` restarts each day and is only for daily capacity analysis.

| Tier | Meaning | August leads | Recorded conversion |
|---|---|---|---|
| high | Score in the top 10% of validation | 870 | 19.2% |
| medium | Next 20% | 1,864 | 10.7% |
| low | The rest | 6,646 | 4.9% |

### Proposed production workflow

The project supports batch scoring with a saved model. A live queue would also need time-stamped
CRM events, purchases and feature history. The current CLI has no scheduler.
Today `train` activates its winner immediately and `monitor` recomputes scores from the latest
lead records. The proposal separates training from deployment and retains the original scores
for performance reviews.

![Proposed workflow for ranking eligible leads and reviewing the model after outcomes mature](docs/production.svg)

**Who gets a call?** At one cutoff per batch, include open, contactable leads from any day.
Exclude leads who have already bought or opted out, whose offer expired, or who have reached
the attempt limit or need more time between calls. Score with the active model using only
data available at the cutoff. Rank by probability, breaking ties by lead ID. Take the top K, where K is
call capacity. Recheck eligibility just before dialling and replace any ineligible lead
with the next eligible one.

**When is a label final?** Agree with sales on a purchase window H after scoring at time t.
Count a purchase in `(t, t + H]` as positive. Wait for the window and reporting delay to
pass before assigning a zero. Keep unresolved cases pending. Use complete cohorts for
training and evaluation so that early buyers do not enter ahead of slower buyers.

#### Retraining policy

| When | Proposed action |
|---|---|
| Daily or on demand | Refresh scores with the active model. Save each lead's feature snapshot, cutoff, score and version. Check data freshness and shifts in inputs and scores. |
| Weekly | Join the original predictions to mature outcomes. Review precision and lift at call capacity, ROC-AUC, predicted versus observed conversion and log loss. |
| Monthly | Fit a candidate on expanding history. Repeat rolling validation, using only labels available at each training cutoff. Reserve the latest complete cohort for the final comparison. |
| Persistent alert or a major change in checkout | Check data quality and label delays first. If ranking holds but probabilities drift, test an intercept update. If ranking deteriorates, bring retraining forward. |

A full month adds roughly 10,000 leads in this export. Start monthly and revisit that
cadence as volume and reporting delays change. Compare the candidate and active
model on the same later cohort. Promote only after a meaningful improvement at call capacity
without worse calibration, or better calibration with ranking preserved. Otherwise keep the
current model. Retain the previous version for rollback.

### Design decisions

- **Tier cut-offs are fixed at training.** A lead's tier does not depend on who else is in the batch.
- **The model version is a fingerprint** of data, code, settings and the scikit-learn version. The
  same inputs give the same version and the same scores.
- **Batches on demand, not an API.** The output is a call list. An API would add operations without
  a user.

### Data-system principles

The storage design follows Martin Kleppmann's *Designing Data-Intensive Applications*:

| Principle | Here |
|---|---|
| One system of record; the rest is derived and can be rebuilt | `raw.leads` is append-only. Cleaning, scores and reports are derived from it |
| Never destroy input, so mistakes can be undone | New files add rows. A correction supersedes the old version without erasing it |
| Idempotent operations make retries safe | A unique checksum per file, enforced by the database, also when two loads run at once |
| All-or-nothing output | Each load, scoring run and activation is one transaction; readers never see half a run |
| Easy rollback | Models and scoring runs are kept; `activate` switches back after verifying the file |
| Provenance | Every new run records the model version, last ingestion and optional `--since` cutoff |
| Trust, but verify | `audit` counts rows in all runs. It verifies all fields in the latest batch, then independently checks queue membership, overall rank and daily rank |
| Describe load with numbers | Before adding the learning curves, at 10 times the data (500,000 leads) on a laptop: load 36 s, train 138 s, score 77 s, under 1.5 GB of memory; one day's call list in about 30 ms |

Replication, partitioning and streaming are left out on purpose: at this size, one PostgreSQL
server and batches on demand are enough. Scoring reads all leads into memory, which is the first limit
growth would reach.

## Tests

The tests cover the ways this system could be quietly wrong: the target or margin reaching the
features, a fold training on the future, imputation using new data, a malformed file damaging the
table, a conversion drop hidden by stable inputs, calibration error changing when equal scores are
reordered, missing labels, zero purchases, a modified artifact, concurrent loads, swapped ranks,
incorrect sales queue membership and a rerun giving different scores. CI builds the images from a clean checkout, runs the tests and the full pipeline, and
queries the database. The plan and its gates are in [docs/PLAN.md](docs/PLAN.md).

## Limitations

- **Likely buyers are not the same as leads worth calling.** Some would buy without a call. The data
  has no record of calls made, so the effect of calling cannot be estimated.
- **One test month.** The cause of the August gap and its persistence remain uncertain.
- **The signal is modest** (ROC-AUC 0.70). In the high tier, about four in five leads do not buy.
- **August was not fully unseen by me.** I saw its conversion rates during exploration, before
  building the model. No model was scored on it until the design was fixed.
- **Feedback loop.** Once the team calls by score, future outcomes are shaped by past scores. A
  model retrained on them partly learns its own choices. Calling a small random share of leads keeps
  a clean sample.
- **Append-only data and personal data.** Nothing expires. A production system needs a retention
  period, and a way to erase a person's rows on request.
- **Older installations.** Setup adds `scoring_since` to existing databases. Older partial
  runs lack a saved cutoff, so repeat `predict --since` before auditing one. Older model
  bundles use the available pre-cutoff labels as the conversion reference until retraining.

## With more time

1. **Run an experiment:** call a random share of leads regardless of score, then model the *effect*
   of a call. This would add more value than any better classifier.
2. **Verify timing.** Collect feature, purchase and arrival timestamps, then repeat validation
   with a fixed purchase window.
3. **Build the live queue** with CRM eligibility checks at scoring and again before each call.
4. **Separate training from activation** and implement the [retraining policy](#retraining-policy)
   with scheduled reviews, alerts and a rollback check.

## Data access

- `data/leads.csv` was supplied by Okala for this task. No licence to reuse it is given here.
- The automated tests use synthetic leads and never read the export.
