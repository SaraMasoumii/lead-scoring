# Lead scoring for telesales

Estimates the probability that each abandoned lead completes a purchase, and gives the sales
team a ranked call list in PostgreSQL.

**Result on August, held out from training and model selection:** calling the top 10% of leads
reaches **173 eventual buyers**. A strong hand-written rule reaches 158, and random calls about 69.
This is a retrospective evaluation, and August had been looked at before; see
[Limitations](#limitations).

**Main warning:** conversion fell from about 9.6% to 7.4% in August. The ranking still works,
but the probabilities are 29% too high. Monitoring raises an alert for this, and
[recalibration](#august-the-ranking-holds-the-probabilities-do-not) removes most of the average bias.

For a guided tour of every stage and the reason for each choice, open
[docs/explainer.html](docs/explainer.html) in a browser (GitHub shows only its source, so clone or
download it first).

## Run it

You need Docker with Compose v2.24 or later. Nothing else has to be installed or configured.
The export that came with the task belongs in `data/leads.csv`; if your copy of this repository
does not contain it, put it there first.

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
| `docker compose run --rm app evaluate` | Evaluates the active model on the leads after its training period |
| `docker compose run --rm app predict` | Scores all leads; `--since 2026-08-20` scores only recent ones, and the visible queue then holds only those |
| `docker compose run --rm app monitor` | Drift checks; `--fail-on-alert` exits with code 2 for a scheduler |
| `docker compose run --rm app audit` | Derives the stored scores again from raw data and compares them |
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
2. **Every input was known when the lead could be called.** The export has no feature cutoff time, so
   this cannot be verified. `Created At` only stands in for the order of events. What must be true:

   | Column | Must be true | If not |
   |---|---|---|
   | `Incoming Call Last 24h` | The 24 hours end at the scoring cutoff | A call about a finished purchase gives the answer away |
   | `Payment Type` | It was chosen or shown before the lead left | It may be recorded only at checkout |
   | Sessions, offer views, offer page | Counted up to the cutoff | They include activity during the purchase itself |

   The first two are the most doubtful. In a one-off check without both, validation precision in the
   top 10% falls from 25.1% to 24.5% and PR-AUC from 0.208 to 0.204, so the result does not depend
   on them. If they turn out to be recorded late, they must go. The target and anything recorded after
   the prediction are never inputs.
3. **The outcomes are final.** The export does not say how long a lead had to buy, so recent zeros
   could still be pending. If many were, conversion would fall towards the end of August. It does
   not, which points to a real change but does not prove it.
4. **A later file is newer information.** If a lead appears again in a later file, for example with
   its outcome, that version replaces the earlier one in everything derived.
5. **Prices and margins share one currency unit.** The data does not name it.

## What the data showed, and what I did about it

50,180 rows, April to 28 August 2026. 9.2% of leads purchased. The numbers are regenerated in
[reports/data_quality.json](reports/data_quality.json).

| Finding | Decision |
|---|---|
| 180 repeated lead IDs, identical except for a few minutes in `Created At` | Keep the first, *before* splitting, so no lead is in both training and test data |
| Conversion drops in August while every input stays the same | Split by time, never randomly; monitor outcomes as well as inputs |
| Missing price (930), discount (542) and city (936) | Impute inside the model pipeline from training data, plus a "was missing" flag for price and discount. Price uses the median *per product*, because car-body policies cost about 2.6 times as much |
| 7,135 leads have an expired policy (negative days) | Keep them: they convert at 13.1%, so this is signal and not an error |
| 7,554 leads viewed offers but "never visited the offer page"; 18,214 had sessions in the last 7 days but a last visit over 7 days ago | The columns do not mean quite what their names say. Reported, not "fixed". `Days Since Last Visit` is also left out of the model |
| No impossible values. Long tails, and values piled up at limits such as 360 minutes | No outliers removed. Values are clipped to the training range so that a future extreme cannot distort a score |
| `Expected Margin` is always 2.4-3.0% (third-party) or 3.6-4.2% (car-body) of price | Not a model input: it repeats price. Used afterwards for expected value |

![Conversion over time](charts/01_weekly_conversion.png)

## Modelling

**Validation.** Three rolling folds: train on everything before May, June or July, then predict
that month. August is evaluated only after the model is chosen. This copies real use, where a model
trained on the past scores the future.

**Selection rule, fixed before August was evaluated.** Highest mean PR-AUC, but the simplest model
within 0.005 wins.

| Model (mean of 3 folds) | PR-AUC | ROC-AUC | Precision, top 10% | Calibration error |
|---|---|---|---|---|
| Base rate | 0.095 | 0.500 | - | 0.007 |
| Business rule (offer page, 3+ views, returning, called us, recent, policy expiring) | 0.167 | 0.693 | 22.0% | 0.006 |
| **Logistic regression (selected)** | **0.208** | **0.714** | **25.1%** | **0.007** |
| Logistic regression, balanced class weights | 0.208 | 0.714 | 25.0% | 0.347 |
| Gradient boosting | 0.200 | 0.709 | 24.0% | 0.007 |

- **Why logistic regression?** It ranked buyers more accurately than gradient boosting in
  all three validation months, had low validation calibration error and supports per-lead explanations.
- **Class imbalance.** 9% positives with thousands of buyers needs no resampling. Balanced weights
  leave the ranking unchanged and ruin the probabilities, as the table shows. The imbalance is
  handled in the metrics instead: PR-AUC and precision at capacity, not accuracy.
- **Features.** Four categories and nine numbers. City, device, partner, price comparisons and days
  since last visit add nothing. Neither do engineered features such as expiry urgency, log minutes
  and views × visit: PR-AUC stays between 0.208 and 0.209. Every training run repeats this test in
  [reports/feature_ablation.csv](reports/feature_ablation.csv), always with logistic regression so
  that runs stay comparable.
- **No tuning search.** Settings are ordinary, fixed values. In a quick check, regularisation from
  C=0.01 to C=1 moved validation PR-AUC by less than 0.001.

![Feature effects](charts/05_feature_effects.png)

### How well do the models generalize?

The [fold report](reports/generalization_gap.csv) compares each fitted model on its training
data and on the next month. It covers all five candidates and the six metrics used in
[model comparison](reports/model_comparison.csv). A **positive gap** means training was better.
For average precision (labelled PR-AUC), ROC-AUC and precision at 10%, the gap is training
minus validation. For log loss, Brier score and calibration error, it is validation minus
training. Gaps are calculated before rounding. Only validation scores drive model selection.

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

PR-AUC is below validation mostly because it depends on the conversion rate, which fell.
ROC-AUC does not, and it only moved from 0.714 to 0.701.

**What a limited team gets** ([capacity.csv](reports/capacity.csv), [gain_over_rule.csv](reports/gain_over_rule.csv)):

| Leads called | Buyers: random | Buyers: rule | Buyers: model | Model minus rule, 95% interval |
|---|---|---|---|---|
| 5% (469) | 35 | 80 | **103** | +11 to +38 |
| 10% (938) | 69 | 158 | **173** | 0 to +33 |
| 20% (1,876) | 138 | 263 | **276** | -4 to +30 |
| 30% (2,814) | 208 | 354 | **376** | +4 to +42 |

The model finds more buyers at each of these capacities, but against a good rule the gain is moderate, and at
10-20% one month of data cannot fully separate it from chance. Beyond the gain, the model gives
probabilities, which a rule does not, and it can be retrained.

"Buyers" means leads that eventually bought. It does not mean sales caused by a call.

The rule was strengthened after August had been evaluated: a review noticed that it ignored policy
expiry. That made the model's advantage smaller (the first rule reached 142). The model did not
change. Leads that tie in the rule are counted in proportion, not by row order.

![Cumulative gains](charts/06_cumulative_gains.png)

### August: the ranking holds, the probabilities do not

Every input distribution is stable (all PSI below 0.002), but the same kind of lead now buys less
often. Input monitoring alone would have reported that everything was fine. As a backtest, I
corrected only the model's intercept with 1-14 August and judged it on 15-28 August: predicted /
observed moved from 1.25 to 0.94 and calibration error from 0.022 to 0.015, with an unchanged
ranking. The registered model is *not* corrected this way, because that would use test data. Until
it is, stored probabilities and `expected_value` for August-like leads are too high by the same factor.

### Historical scenario: a fixed number of calls per day

This compares daily capacity on past data. It is *not* how the live queue should work, because a
good lead from yesterday would lose to a weak one from today. Calling the top 10% of each creation
day's leads gives the same picture as above: 176 buyers against 155 for the rule. The view has
`daily_rank` for this:

```sql
SELECT lead_date, daily_rank, lead_id, purchase_probability
FROM sales.call_queue
WHERE daily_rank <= 10
ORDER BY lead_date, daily_rank;
```

Historical queues must never be filtered by the eventual purchase: nobody knew it at the time.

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

### Output for the sales team

`ml.lead_predictions` has one row per lead and scoring run: `lead_id`, `purchase_probability`,
`priority_tier`, `priority_rank`, `expected_value`, `top_reasons`, `predicted_at`, `model_version`,
`is_out_of_sample`. Its `priority_rank` covers the entire scoring run.

For sales, use `sales.call_queue`. It filters the latest run to leads created on or after the
model's training cutoff, then numbers them from 1 in the original order (full-precision
probability descending, lead ID ascending). The view rounds scores for display only.
Filtering by `priority_rank <= 100` gives the same leads as ordering by rank and taking 100.
`daily_rank` restarts each day and is only for daily capacity analysis.

| Tier | Meaning | August leads | Actually bought |
|---|---|---|---|
| high | Score in the top 10% of validation | 870 | 19.2% |
| medium | Next 20% | 1,864 | 10.7% |
| low | The rest | 6,646 | 4.9% |

### How it would run in production: on demand, with one shared cutoff

When sales asks for a queue:

1. Fix **one cutoff time** for the whole batch.
2. Take every lead that is open and contactable at that moment, **including leads from earlier days**.
3. Build their features only from what was known by the cutoff.
4. Score them with the saved model, without retraining.
5. Rank all of them together by probability, break ties by lead ID, and take the top K.

A refresh is the same with a new cutoff. One cutoff keeps the comparison fair: every lead is judged
with information up to the same moment. Creation date never divides the queue.

**What exists today** is steps 4 and 5, through `predict` and the query above. The export has no
history of which leads were open, or when each value arrived, so steps 1 to 3 are a design and not
code. They need a live feed of eligible leads.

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
| Provenance | Each run records its model version and the last file it read, so its exact input can be read again |
| Trust, but verify | `audit` counts rows and re-derives the latest scores. Artifact checksums are checked on every load |
| Describe load with numbers | Before adding the learning curves, at 10 times the data (500,000 leads) on a laptop: load 36 s, train 138 s, score 77 s, under 1.5 GB of memory; one day's call list in about 30 ms |

Replication, partitioning and streaming are left out on purpose: at this size, one PostgreSQL
server and batches on demand are enough. Scoring reads all leads into memory, which is the first limit
growth would reach.

## Tests

The tests cover the ways this system could be quietly wrong: the target or margin reaching the
features, a fold training on the future, imputation using new data, a malformed file damaging the
table, a conversion drop hidden by stable inputs, purchases collapsing to zero, the sales rule beating
every model, a modified artifact, concurrent loads, damaged rows, and
a rerun giving different scores. CI builds the images from a clean checkout, runs the tests and the full pipeline, and
queries the database. The plan and its gates are in [docs/PLAN.md](docs/PLAN.md).

## Limitations

- **Likely buyers are not the same as leads worth calling.** Some would buy without a call. The data
  has no record of calls made, so the effect of calling cannot be estimated.
- **One test month, and an unusual one.** It shows how the model behaves under a drop in conversion,
  not how it behaves in a normal month.
- **The signal is modest** (ROC-AUC 0.70). In the high tier, about four in five leads do not buy.
- **August was not fully unseen by me.** I saw its conversion rates during exploration, before
  building the model. No model was scored on it until the design was fixed.
- **Feedback loop.** Once the team calls by score, future outcomes are shaped by past scores. A
  model retrained on them partly learns its own choices. Calling a small random share of leads keeps
  a clean sample.
- **Append-only data and personal data.** Nothing expires. A production system needs a retention
  period, and a way to erase a person's rows on request.
- **No schema migrations.** The tables are created if missing. The first change to a live database
  needs a migration tool.
- **Purchased leads are not removed from the queue.** Here every outcome is already known; in
  production the queue must exclude leads that have purchased.

## With more time

1. **Run an experiment:** call a random share of leads regardless of score, then model the *effect*
   of a call. This would add more value than any better classifier.
2. **Recalibrate on a schedule** from recent outcomes, and retrain when monitoring alerts.
3. **Record a snapshot time** for every feature, to settle the leakage question.
4. **Build the live queue** described above, and shrink it as leads age. Minutes matter: the chance of purchase halves between the
   freshest and the oldest leads.
5. **Schedule the stages** and send alerts to a channel people read.

## Data access

- `data/leads.csv` was supplied by Okala for this task. No licence to reuse it is given here.
- The automated tests use synthetic leads and never read the export.
