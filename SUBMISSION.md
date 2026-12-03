# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

`exam_result` records the group's result when an examination closed: `change` (the examination
changed the tax as filed; the positive class) or `no change`. An empty `exam_result` means the
examination had not closed when the extract was made; it is neither outcome (rule 4), so those
rows are left out of training and judging. Source: notebook step 1 (cell 8).

| Tax year | change | no change | empty (left out) |
|---|---|---|---|
| 2020 | 62 | 588 | 50 |
| 2021 | 77 | 573 | 50 |
| 2022 | 53 | 647 | 50 |
| 2023 | 95 | 905 | 60 |

Training (2020-2022): 2,000 closed results, 192 change and 1,808 no change. Judging (2023):
1,000 closed results, 95 change and 905 no change. Predicting "no change" for every 2023 return
is right 905 times in 1,000: **every candidate must beat an accuracy of 0.905 on the 1,000 closed
2023 returns.**

## What the model learns from

Source: notebook step 2 (cells 10-11). Every feature is on the filed return or known before it
is filed, so it exists when a new return is scored (rule 1).

| Feature | Source field | Why it may relate to a change | When it is known |
|---|---|---|---|
| `wages_amt` | wages | Size of the return; income level relates to how often examinations change the tax | At filing |
| `wages_prior_year_amt` | previous year's wages | Baseline for this year's wages | Before this year's filing |
| `agi_amt` | adjusted gross income | Total income; compared with wages it shows other income | At filing |
| `deduction_amt` | standard or itemized deduction | Large deductions are a common reason an examination changes the tax | At filing |
| `total_tax_amt` | total tax | The tax claimed | At filing |
| `withholding_amt` | federal income tax withheld | Withholding far above the tax means a large refund claimed | At filing |
| `withholding_missing` | derived: withholding is empty | Keeps "no amount in the extract" apart from a true 0 | At filing |
| `prior_year_amended` | amended previous year's return | May signal earlier reporting problems | Before this year's filing |
| `wage_change` | derived: wages - prior-year wages | A sudden change in wages | At filing |
| `other_income` | derived: AGI - wages | Income not shown as wages | At filing |
| `deduction_share` | derived: deduction / AGI | Deductions large compared with income | At filing |
| `refund_gap` | derived: withholding - total tax | Size of the refund claimed | At filing |

Left out: `posted_adjustment_amt` (written when a case closes, so it leaks the result, rule 1),
`exam_result` (the label), `synthetic_group` (rule 3), `filer_zip` (where the filer lives, rule 2),
`return_id` (identifies the return, rule 2), `tax_year` (marks the split only).

Empty amounts: empty strings and the text "null" become real nulls; true zeros stay 0. Only
`withholding_amt` has empty amounts (157 empty vs 92 true zeros in 2020-2022). The
`withholding_missing` flag keeps the two apart; `refund_gap` stays empty when withholding is
empty. The logistic regression fills empties with the 2020-2022 median (fitted on training only);
the gradient boosting model handles them natively.

## Two candidates, from the record

Both runs are in the MLflow experiment `week-04-challenge`, trained on 2020-2022 and judged on
2023 only (rule 5). Source: notebook step 3 (cell 13) and `outputs/runs.csv` (cell 15).

| | `logistic_regression` | `gradient_boosting` |
|---|---|---|
| Run ID | `11c491c03b504d85971a75a6eadacabd` | `46d8b5fe3c55403e96b39ace60b9630a` |
| Model type and settings | Logistic regression, C=1.0, balanced class weights, median imputer and standard scaler fitted on 2020-22 | Histogram gradient boosting, max_depth 3, learning rate 0.05, 200 iterations, min 30 per leaf, L2 1.0, balanced class weights, random_state 42 |
| Accuracy at a 0.5 cut | 0.792 | 0.844 |
| Accuracy on the final list (top 30) | 0.917 | 0.913 |
| Accuracy at capacity (top 40) | 0.911 | 0.915 |
| Baseline to beat | 0.905 | 0.905 |
| Precision / recall, final list (top 30) | 0.700 / 0.221 | 0.633 / 0.200 |
| Precision / recall, capacity (top 40) | 0.575 / 0.242 | 0.625 / 0.263 |
| PR-AUC | 0.424 | 0.395 |
| ROC-AUC | 0.812 | 0.771 |

Each run logs `metrics.tp`, `fp`, `fn`, `tn`, `precision` and `recall` for the final list (3 per
100), and the same model at capacity as `tp_at_capacity`, `fp_at_capacity` and
`accuracy_at_capacity`. At a 0.5 cut both fall below the baseline (balanced class weights flag many
returns). On the final list and at capacity, both beat 0.905. Gradient boosting is ahead at 40;
logistic regression is ahead at 30 and ranks better over the whole holdout (PR-AUC and ROC-AUC).

## Which error costs more for this group, and the list

**TODO (your own words): which error costs more for this group, and why.**

Capacity: 4 returns for every 100 scored, so 40 of the 1,000 closed 2023 returns and 20 of the 500
2024 returns. **The list is shorter than capacity: 3 per 100, so 30 on 2023 and 15 on 2024.**

Counts on 2023 for the final list (30), from notebook step 4 (cell 17) and
`outputs/holdout_predictions.csv` (cell 18):

| Candidate | Change, listed (TP) | No change, listed (FP) | Change, missed (FN) | No change, not listed (TN) | Precision | Recall |
|---|---|---|---|---|---|---|
| `logistic_regression` | 21 | 9 | 74 | 896 | 0.700 | 0.221 |
| `gradient_boosting` | 19 | 11 | 76 | 894 | 0.633 | 0.200 |

The same candidates cut at 10, 20, 30 and 40 returns (cell 17), with the errors at both cutoffs:

| Returns listed | LR: TP / FP / FN | GB: TP / FP / FN |
|---|---|---|
| 10 | 8 / 2 / 87 | 6 / 4 / 89 |
| 20 | 13 / 7 / 82 | 13 / 7 / 82 |
| **30 (final list)** | **21 / 9 / 74** | 19 / 11 / 76 |
| 40 (capacity) | 23 / 17 / 72 | 25 / 15 / 70 |

Why the shorter list serves the group: for logistic regression, moving from the capacity cutoff
(40) to the final list (30) misses 2 more changes (FN 72 -> 74) but saves 8 examinations of
returns that change nothing (FP 17 -> 9); precision rises from 0.575 to 0.700. At 30, logistic
regression lists more changes and wastes fewer examinations than gradient boosting (21 / 9 vs
19 / 11), so it is the chosen candidate.

**TODO (your own words): connect this to your sentence on which error costs more.** The notebook
sets `CHOSEN = "logistic_regression"` and `LIST_RATE = 0.03` (cells 13 and 17), which follows
only if an examination spent on a no-change return is weighed as the costlier error.

Thresholds, each read from its own year's eligible batch:

| Batch | Capacity cut-off | Final-list cut-off |
|---|---|---|
| 2023, `logistic_regression` | 0.894243 (40th) | 0.922172 (30th) |
| 2023, `gradient_boosting` | 0.892536 (40th) | 0.921212 (30th) |
| 2024, `logistic_regression` (chosen) | 0.903624 (20th) | 0.929918 (15th) |

No returns share the score at any cut. If they did, the group would take the larger `refund_gap`
first (an empty gap last), then the lower `return_id`, so the list never holds more than its
length.

The 2024 list: 15 of 500 returns, in `outputs/new_returns_list.csv` (`selected` = 1, the first 15
rows), scored by run `11c491c03b504d85971a75a6eadacabd`.

### Checks from the submitted notebook

Produced by notebook cell 19, "Check table for the report: baseline and capacity cut-offs",
from the exported CSVs.

| Baseline step | Tax years | Eligible rows | Majority class | Share |
|---|---|---|---|---|
| Learn majority class | 2020-2022 | 2,000 | no change | 0.904 |
| Measure baseline accuracy | 2023 | 1,000 | no change | 0.905 |

| Batch | Run ID | Batch size | Capacity | Capacity cut-off | Above / equal | List length | Final-list cut-off | Above / equal | Flagged |
|---|---|---|---|---|---|---|---|---|---|
| 2023, `logistic_regression` | `11c491c03b504d85971a75a6eadacabd` | 1,000 | 40 | 0.8942430477540465 | 39 / 1 | 30 | 0.9221724002933103 | 29 / 1 | 30 |
| 2023, `gradient_boosting` | `46d8b5fe3c55403e96b39ace60b9630a` | 1,000 | 40 | 0.892536358734689 | 39 / 1 | 30 | 0.9212116347145854 | 29 / 1 | 30 |
| 2024, `logistic_regression` (chosen) | `11c491c03b504d85971a75a6eadacabd` | 500 | 20 | 0.9036236217786447 | 19 / 1 | 15 | 0.9299177418130707 | 14 / 1 | 15 |

## Why a return is on the list

HN-2024-0241 is first on the list (score 0.9997) mainly because its deduction of $48,610 is
2.84 times its adjusted gross income of $17,130, far above the 2020-2022 median of 0.37, which
raised the model's log-odds by 8.21. A $39,450 drop in wages from the previous year (+0.86) and
zero total tax (+0.77) raised it a little more, while the deduction and income amounts themselves
pulled slightly down (-0.40, -0.31); this orders the return for an examiner to open first and is
not a finding about the taxpayer.

Source: notebook step 5, cell 22 (the given `pushes` cell, logistic regression, pushes in log-odds).

## Groups A and B

The chosen candidate's final flags on the 1,000 closed 2023 returns (notebook cell 23):

| Group | Selected | Eligible | Rate |
|---|---|---|---|
| A | 24 | 663 | 3.62% |
| B | 6 | 337 | 1.78% |

Gap: 1.84 percentage points, higher for group A. (At the full capacity of 40 the gap was 0.66
points, 28/663 vs 12/337: the shorter list widens it.) `synthetic_group` is not a feature, so the gap
comes through the features the model uses. The comparison shows how the list falls across the two
groups; it cannot tell the group what causes the difference, whether it reflects a difference in
how often each group's returns change, or whether it would hold on 2024.

**TODO (your own words): what this means for the examiner.**

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

### Cover-sheet summaries | Use a prompted language model

- **Labelled data.** The group has no past summaries rated good or bad, so it lacks labelled examples for training or evaluating a model. Use an existing language model with clear instructions and, if helpful, a few illustrative examples.
- **Cost.** Prompting a hosted model, such as through Databricks `ai_query`, avoids the examiner time needed to write and grade a training set. Each draft incurs a small per-request cost.
- **Risk.** An omitted or invented fact could mislead an examiner. Use the draft as a guide to the return and verify it against the source. The summary must comply with Rule 8, which bars it from stating findings about the taxpayer.
- **Review.** The assigned examiner checks and corrects every draft before it goes on the cover sheet. A team lead spot-checks a sample. Examiners can record a quality rating alongside each corrected summary to build a labelled set for future evaluation or training.

### Letters about paying over time, sent to one of three teams

Routing letters about paying over time
Train a three-way text classifier using TF-IDF and logistic regression.
- Labelled data. There are 6,000 past letters, each labelled with the team that answered it. Hold back the most recent letters and use them to measure routing accuracy before deployment.
- Cost. Training a simple classifier takes some setup, and running it costs very little. At about 40 letters a week, prompting a hosted model would also be inexpensive. The 6,000 labelled letters make supervised training and predeployment evaluation practical.
- Risk. A misrouted letter can delay a response until the receiving team forwards it. The model only assigns letters to teams. Decisions about payment arrangements stay with staff.
- Review. Mailroom staff route low-confidence letters by hand. Receiving teams forward misrouted letters and record the correct destination. Use those corrections to monitor accuracy over time and retrain as needed.

## Files and limits

Files for this report:
- `outputs/runs.csv`: the two candidate runs read back from MLflow (cell 15).
- `outputs/holdout_predictions.csv`: 2,000 rows, one per eligible 2023 return per candidate (cell 18).
- `outputs/new_returns_list.csv`: the 500 new returns, score order, 15 selected (cell 17).

Chosen MLflow run ID: `11c491c03b504d85971a75a6eadacabd` (`logistic_regression`).

Notebook source commit SHA: `541154393a6a859f37a6d7a9b5fa753a42574ed8` (committed before the
evidence run; the run that wrote these exports executed that source top to bottom).

Input versions (Delta time travel, `versionAsOf`, set in notebook cell 8):
`training.to6_challenge4_inputs.closed_returns` version 32 and
`training.to6_challenge4_inputs.new_returns` version 13.

Versions: Python 3.12.3, scikit-learn 1.7.2, MLflow 3.12.0, SHAP 0.49.1, NumPy 2.3.4,
pandas 2.3.3 (Databricks serverless, Python 3.12 environment).

Seeds and tie rule: gradient boosting `random_state=42`; logistic regression (lbfgs) has no
random step. Ties at the cut go to the larger `refund_gap` (empty last), then the lower `return_id`.

To regenerate: attach the notebook to the serverless Python 3.12 environment, run all cells top
to bottom (the `%pip install shap==0.49.1` cell and `restartPython` first). The run writes two
new MLflow runs to `/Users/<user>/week-04-challenge` and the three CSVs to `outputs/` beside the
notebook. A replay creates new run IDs; match the candidates by run name.

Input row order: each input is sorted by `return_id` before training and scoring (cell 11).

What I could not check: **TODO**. The MLflow experiment also holds runs with the same names from
earlier executions; cell 13's comparison and every export use only the evidence run's two run IDs.
