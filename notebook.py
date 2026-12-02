# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# MAGIC %md
# MAGIC ### What the label records
# MAGIC
# MAGIC   exam_result is the result the group recorded when an examination closed:
# MAGIC   - change: the examination changed the tax as filed. This is the positive class
# MAGIC   - no change: the examination closed with the return unchanged.
# MAGIC
# MAGIC   Rule 4 applied: an empty exam_result means the examination had not closed when
# MAGIC   the extract was made. It is not a "no change", and it is not a "change".
# MAGIC   Those rows are dropped from training and from judging, because they have no
# MAGIC   outcome yet.

# COMMAND ----------

from pyspark.sql import functions as F

# Pinned input versions (Delta time travel), so a replay reads the same rows
CLOSED_VERSION = 32   # training.to6_challenge4_inputs.closed_returns
NEW_VERSION = 13      # training.to6_challenge4_inputs.new_returns
closed = spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
print(f"Inputs: {CLOSED_TABLE} v{CLOSED_VERSION}, {NEW_TABLE} v{NEW_VERSION}")

# Rule 4: only a closed examination's result is a label
labelled = (closed
    .filter(F.col("exam_result").isNotNull() & (F.trim(F.col("exam_result")) != "")
            & (F.lower(F.col("exam_result")) != "null"))
    .withColumn("label", (F.col("exam_result") == "change").cast("int")))

# Counts before training, including the excluded rows
display(closed.groupBy("tax_year", "exam_result").count().orderBy("tax_year", "exam_result"))

train = labelled.filter(F.col("tax_year").between(2020, 2022))
judge = labelled.filter(F.col("tax_year") == 2023)

def counts(df, name):
    r = df.agg(F.count("*").alias("n"), F.sum("label").alias("change")).first()
    nc = r.n - r.change
    print(f"{name}: n={r.n}, change={r.change}, no change={nc}, "
          f"majority accuracy={nc / r.n:.3f}")
    return nc / r.n

counts(train, "Train 2020-22")
baseline_acc = counts(judge, "Judge 2023")   

# 0.905: every candidate must beat this

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Model may learn from
# MAGIC
# MAGIC   How rules 1 and 3 apply
# MAGIC
# MAGIC   - Rule 1 (only what is known when a return is scored): every feature must
# MAGIC     exist at filing time or earlier. Anything written after an examination
# MAGIC     starts or closes would leak the answer.
# MAGIC   - Rule 3 (synthetic_group is for the group question only): synthetic_group is
# MAGIC     never a feature. It is set aside for step 5 only.
# MAGIC   - Rule 2 (nothing that identifies the filer or where they live) also removes
# MAGIC     columns, so it is noted below.
# MAGIC
# MAGIC Features kept
# MAGIC
# MAGIC   Feature: wages_amt
# MAGIC   Why it may relate to a change: Sets the size of the return; income level relates to how often examinations change the tax
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC   Feature: wages_prior_year_amt
# MAGIC   Why it may relate to a change: Baseline for this year's wages
# MAGIC   When it is known (rule 1): Before this year's filing
# MAGIC
# MAGIC   Feature: agi_amt
# MAGIC   Why it may relate to a change: Total income; compared with wages it shows income other than wages
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC   Feature: deduction_amt
# MAGIC   Why it may relate to a change: Large deductions are a common reason an  examination changes the tax
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC   Feature: total_tax_amt
# MAGIC   Why it may relate to a change: The tax claimed (200 true zeros, no missing values)
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC   Feature: withholding_amt
# MAGIC   Why it may relate to a change: Withholding far above the tax means a large refund claimed
# MAGIC   When it is known (rule 1): At filing (272 missing in past returns, 49 in 2024)
# MAGIC
# MAGIC   Feature: withholding_missing (derived)
# MAGIC   Why it may relate to a change: Keeps "no amount in the extract" apart from a true 0 (147 true zeros)
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC   Feature: prior_year_amended
# MAGIC   Why it may relate to a change: Amending last year's return may signal reporting problems
# MAGIC   When it is known (rule 1): Before this year's filing
# MAGIC
# MAGIC   Feature: wage_change (derived)
# MAGIC   Source field: wages − prior-year wages
# MAGIC   Why it may relate to a change: A sudden change in wages
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC   Feature: other_income (derived)
# MAGIC   Source field: AGI − wages
# MAGIC   Why it may relate to a change: Income not reported on W-2s 
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC   Feature: deduction_share (derived)
# MAGIC   Source field: deduction ÷ AGI
# MAGIC   Why it may relate to a change: Deductions that are large compared with income
# MAGIC   When it is known (rule 1): At filing (AGI is never 0 in the data)
# MAGIC
# MAGIC   Feature: refund_gap (derived)
# MAGIC   Source field: withholding − total tax
# MAGIC   Why it may relate to a change: Size of the refund claimed; left empty when withholding is missing
# MAGIC   When it is known (rule 1): At filing
# MAGIC
# MAGIC
# MAGIC   Columns left out: 
# MAGIC 	- posted_adjustment_amt: (written when a case closes, so it leaks the result under rule 1), 
# MAGIC 	- exam_result (the label), 
# MAGIC 	- synthetic_group (rule 3),
# MAGIC 	- filer_zip (where the filer lives, rule 2), 
# MAGIC     - return_id (identifies the return, rule 2), 
# MAGIC     - tax_year (only marks the split, and 2024 is a value the model never saw in training).
# MAGIC

# COMMAND ----------

import numpy as np
from pyspark.sql import functions as F

def to_double(c):
    # Turn empty strings and the text "null" into real NULLs; keep true zeros
    return F.when(F.trim(F.col(c).cast("string")).isin("", "null"), None).otherwise(F.col(c).cast("double"))

def build_features(df):
    num = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
           "total_tax_amt", "withholding_amt", "prior_year_amended"]
    for c in num:
        df = df.withColumn(c, to_double(c))
    return (df
        .withColumn("withholding_missing", F.col("withholding_amt").isNull().cast("int"))
        .withColumn("wage_change", F.col("wages_amt") - F.col("wages_prior_year_amt"))
        .withColumn("other_income", F.col("agi_amt") - F.col("wages_amt"))
        .withColumn("deduction_share",
                    F.when(F.col("agi_amt") > 0, F.col("deduction_amt") / F.col("agi_amt")))
        .withColumn("refund_gap", F.col("withholding_amt") - F.col("total_tax_amt")))  # NULL stays NULL

FEATURES = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt", "total_tax_amt",
            "withholding_amt", "withholding_missing", "prior_year_amended",
            "wage_change", "other_income", "deduction_share", "refund_gap"]
EXCLUDED = ["posted_adjustment_amt", "exam_result", "synthetic_group", "filer_zip", "return_id", "tax_year"]

# Check that no excluded column is in the feature list (rules 1, 2, 3)
assert not set(FEATURES) & set(EXCLUDED)

# Fixed input row order (by return_id) so a replay fits and scores the same rows in the same order
train_pd = build_features(train).orderBy("return_id").toPandas()   # 2020-22, closed results (step 1)
judge_pd = build_features(judge).orderBy("return_id").toPandas()   # 2023, closed results
new_pd   = (build_features(spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE))
            .orderBy("return_id").toPandas())
for _df in (train_pd, judge_pd, new_pd):
    assert _df["return_id"].is_unique and _df["return_id"].is_monotonic_increasing

X_train, y_train = train_pd[FEATURES], train_pd["label"]
X_judge, y_judge = judge_pd[FEATURES], judge_pd["label"]
X_new = new_pd[FEATURES]

# Check: missing and zero stay different
print(train_pd["withholding_amt"].isna().sum(), (train_pd["withholding_amt"] == 0).sum())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

import mlflow, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

mlflow.set_experiment(EXPERIMENT)          # EXPERIMENT is defined in the notebook's setup cell

BASELINE_ACC = baseline_acc                 # step 1 (cell 8): always "no change" on the closed 2023 returns
SPLIT = "train 2020-2022 / judge 2023 (closed results only)"
CAPACITY = 0.04     # the group can examine 4 per 100 scored
LIST_RATE = 0.03    # the final list: 3 per 100, stricter than capacity (rule 7); justified in step 4
MEASURE = (f"precision and recall for the final list (3 per 100) on 2023, also reported at capacity "
           f"(4 per 100); accuracy vs baseline {BASELINE_ACC:.3f}")

def tie_order(df, score_col):
    """The list order (rule 7): score high to low; ties go to the larger refund_gap (empty last), then return_id."""
    return (df.assign(_gap=df["refund_gap"].fillna(-np.inf))
              .sort_values([score_col, "_gap", "return_id"], ascending=[False, False, True]).index)

def rank_flags(df, score_col, rate=CAPACITY):
    """Rule 7: flag the top floor(n*rate) in tie_order. Used for the logged metrics, the 2023 counts and the 2024 list."""
    k = int(len(df) * rate)
    ordered = tie_order(df, score_col)
    on = pd.Series(0, index=df.index); on.loc[ordered[:k]] = 1
    threshold = df.loc[ordered[k - 1], score_col]
    tie_at_cut = int((df[score_col] == threshold).sum()) > 1
    return on, k, threshold, tie_at_cut

candidates = {
    "logistic_regression": (
        Pipeline([("impute", SimpleImputer(strategy="median")),
                  ("scale", StandardScaler()),
                  ("model", LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000))]),
        {"model_type": "logistic_regression", "C": 1.0, "class_weight": "balanced",
         "imputer": "median (fitted 2020-22)", "scaler": "standard (fitted 2020-22)"}),
    "gradient_boosting": (
        Pipeline([("model", HistGradientBoostingClassifier(
                    max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=30,
                    l2_regularization=1.0, class_weight="balanced", random_state=42))]),
        {"model_type": "hist_gradient_boosting", "max_depth": 3, "learning_rate": 0.05,
         "max_iter": 200, "min_samples_leaf": 30, "l2_regularization": 1.0,
         "class_weight": "balanced", "missing": "native NaN handling"}),
}

results = {}
for name, (pipe, settings) in candidates.items():
    with mlflow.start_run(run_name=name) as run:
        pipe.fit(X_train, y_train)                        # rule 5: fit only on 2020-22
        s = pipe.predict_proba(X_judge)[:, 1]             # 2023: scored, never fitted

        scored = judge_pd[["return_id", "refund_gap"]].assign(score=s)
        on, k, _, _ = rank_flags(scored, "score", rate=LIST_RATE)
        flags = on.values                                 # the same final flags as step 4
        tp = int(((flags == 1) & (y_judge == 1)).sum()); fp = int(((flags == 1) & (y_judge == 0)).sum())
        fn = int(((flags == 0) & (y_judge == 1)).sum()); tn = int(((flags == 0) & (y_judge == 0)).sum())
        on_cap, k_cap, _, _ = rank_flags(scored, "score", rate=CAPACITY)   # for comparison only
        tp_cap = int(((on_cap.values == 1) & (y_judge == 1)).sum())

        metrics = {
            "accuracy_at_0_5": accuracy_score(y_judge, (s >= 0.5).astype(int)),
            "accuracy_at_list": (tp + tn) / len(y_judge),
            "baseline_accuracy": BASELINE_ACC,
            # final list (CHALLENGE.md: exact metric names)
            "precision": tp / k, "recall": tp / int(y_judge.sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "list_k": k,
            # the same model at full capacity, for comparison
            "tp_at_capacity": tp_cap, "fp_at_capacity": k_cap - tp_cap, "capacity_k": k_cap,
            "accuracy_at_capacity": (len(y_judge) - (k_cap - tp_cap) - (int(y_judge.sum()) - tp_cap)) / len(y_judge),
            "pr_auc": average_precision_score(y_judge, s),
            "roc_auc": roc_auc_score(y_judge, s),
        }
        mlflow.log_params({**settings, "features": ",".join(FEATURES), "split": SPLIT, "measure": MEASURE,
                           "capacity": "4 per 100", "list_rate": "3 per 100"})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, "model", input_example=X_train.head(3))

        results[name] = {"run_id": run.info.run_id, "pipe": pipe, "scores_2023": s, **metrics}

# Compare the two runs side by side, read back from MLflow (as rule 6 requires)
cmp = mlflow.search_runs(experiment_names=[EXPERIMENT])
cmp = cmp[cmp["run_id"].isin([r["run_id"] for r in results.values()])]   # this execution's runs only
assert len(cmp) == 2
display(cmp[["tags.mlflow.runName", "metrics.baseline_accuracy", "metrics.accuracy_at_0_5",
             "metrics.accuracy_at_list", "metrics.precision", "metrics.recall",
             "metrics.accuracy_at_capacity", "metrics.tp_at_capacity", "metrics.fp_at_capacity",
             "metrics.pr_auc", "metrics.roc_auc"]])



# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,Export candidate runs to runs.csv
# Export both final candidate runs to outputs/runs.csv
export_candidate_runs(results["logistic_regression"]["run_id"],
                      results["gradient_boosting"]["run_id"])

exported = pd.read_csv(OUTPUTS / "runs.csv")
print(OUTPUTS / "runs.csv", exported.shape)
display(exported[["run_id", "run_name"] + [c for c in exported.columns if c.startswith("metrics.")]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

import numpy as np, pandas as pd
# tie_order and rank_flags (rule 7) are defined in step 3 and used for every flag below

# 2023: both kinds of correct and wrong prediction for each candidate, on the final list (3 per 100)
rows, ev = [], judge_pd[["return_id", "refund_gap", "synthetic_group", "label"]].copy()
for name, r in results.items():
    ev[f"score_{name}"] = r["scores_2023"]
    on, k, thr, tie = rank_flags(ev, f"score_{name}", rate=LIST_RATE)
    y = ev["label"]
    tp = int(((on == 1) & (y == 1)).sum()); fp = int(((on == 1) & (y == 0)).sum())
    fn = int(((on == 0) & (y == 1)).sum()); tn = int(((on == 0) & (y == 0)).sum())
    rows.append({"candidate": name, "k": k, "threshold": thr, "tie_at_cut": tie,
                 "TP (change, listed)": tp, "FP (no change, listed)": fp,
                 "FN (change, missed)": fn, "TN (no change, not listed)": tn,
                 "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                 "accuracy": (tp + tn) / len(y), "baseline_accuracy": BASELINE_ACC})
    assert (tp, fp, fn, tn) == (results[name]["tp"], results[name]["fp"], results[name]["fn"], results[name]["tn"])  # = logged
    ev[f"on_{name}"] = on
confusion = pd.DataFrame(rows); display(confusion)

# The trade-off within capacity: the same candidate cut at 10/20/30/40 slots
trade = []
for name in results:
    s = ev.loc[tie_order(ev, f"score_{name}")]          # same order and tie rule as the list
    for kk in (10, 20, 30, 40):
        tp = int(s["label"].head(kk).sum())
        trade.append({"candidate": name, "slots_used": kk, "TP": tp, "FP": kk - tp,
                      "FN": int(ev["label"].sum()) - tp,
                      "precision": tp / kk, "recall": tp / int(ev["label"].sum())})
trade = pd.DataFrame(trade); display(trade)

# Choice (outcome 4, rule 7). An examination of a return that changes nothing costs the group an
# examiner's time it cannot use on a return that would change, so wasted examinations are weighed
# against changes found. On 2023, logistic regression at 30 (3 per 100) lists 21 changes and wastes
# 9; filling the full capacity of 40 adds only 2 changes (23) but 8 more wasted examinations (17).
# At 30, logistic regression also lists more changes than gradient boosting (21 vs 19).
CHOSEN = "logistic_regression"
t = trade.set_index(["candidate", "slots_used"])
assert t.loc[(CHOSEN, 30), "TP"] > t.loc[("gradient_boosting", 30), "TP"]
print("Chosen:", CHOSEN, "| 2023 at 30 vs 40 slots: TP", t.loc[(CHOSEN, 30), "TP"], "vs", t.loc[(CHOSEN, 40), "TP"],
      "| FP", t.loc[(CHOSEN, 30), "FP"], "vs", t.loc[(CHOSEN, 40), "FP"])
print("Chosen candidate:", CHOSEN)

# 2024: score with the chosen candidate; cut-offs are read from 2024 itself (500 -> capacity 20, list 15)
pipe = results[CHOSEN]["pipe"]
new_scored = new_pd[["return_id", "refund_gap", "synthetic_group"]].copy()
new_scored["score"] = pipe.predict_proba(X_new)[:, 1]
on, k, thr_2024, tie = rank_flags(new_scored, "score", rate=LIST_RATE)
_, k_cap_2024, thr_cap_2024, tie_cap = rank_flags(new_scored, "score", rate=CAPACITY)
new_scored["on_list"] = on.astype(int)

assert len(new_scored) == 500 and k == 15 and k_cap_2024 == 20 and new_scored["on_list"].sum() == 15   # rule 7
print(f"2024 capacity cut-off = score of 20th return = {thr_cap_2024:.4f} (tie: {tie_cap}); "
      f"list cut-off = score of 15th return = {thr_2024:.4f} (tie: {tie})")

# Export: columns return_id,change_score,selected, in score order with the tie rule from rank_flags
OUTPUTS.mkdir(exist_ok=True)
new_list = (new_scored.loc[tie_order(new_scored, "score")]
            .rename(columns={"score": "change_score", "on_list": "selected"})
            [["return_id", "change_score", "selected"]])
assert new_list["selected"].head(15).all() and new_list["selected"].sum() == 15   # list = first 15 rows
new_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False)
display(new_list[new_list["selected"] == 1])


# COMMAND ----------

# DBTITLE 1,Export 2023 holdout predictions for both candidates
# outputs/holdout_predictions.csv: one row per eligible 2023 return per candidate,
# from the same scores and final flags used for the confusion counts above
holdout = pd.concat([
    pd.DataFrame({"run_id": results[name]["run_id"],
                  "return_id": ev["return_id"],
                  "change_score": ev[f"score_{name}"],
                  "selected": ev[f"on_{name}"].astype(int),
                  "actual_change": ev["label"].astype(int)})
    for name in results], ignore_index=True)
holdout.to_csv(OUTPUTS / "holdout_predictions.csv", index=False)

# Check: the file's flags and labels give back the logged MLflow counts for each run
logged = pd.read_csv(OUTPUTS / "runs.csv").set_index("run_id")
for run_id, g in pd.read_csv(OUTPUTS / "holdout_predictions.csv").groupby("run_id"):
    tp = int(((g.selected == 1) & (g.actual_change == 1)).sum()); fp = int(((g.selected == 1) & (g.actual_change == 0)).sum())
    fn = int(((g.selected == 0) & (g.actual_change == 1)).sum()); tn = int(((g.selected == 0) & (g.actual_change == 0)).sum())
    m = logged.loc[run_id]
    assert (tp, fp, fn, tn) == (m["metrics.tp"], m["metrics.fp"], m["metrics.fn"], m["metrics.tn"]), run_id
    assert np.isclose(tp / (tp + fp), m["metrics.precision"]) and np.isclose(tp / (tp + fn), m["metrics.recall"])
    print(m["run_name"], run_id, f"rows={len(g)} selected={g.selected.sum()} TP={tp} FP={fp} FN={fn} TN={tn}")

# COMMAND ----------

# DBTITLE 1,Check table for the report: baseline and capacity cut-offs
# Check table for SUBMISSION.md, generated from this execution's exports
# Baseline: majority class learned on 2020-22, its accuracy measured on 2023 (closed results only)
majority = int(y_train.mode()[0])
baseline_check = pd.DataFrame([
    {"step": "learn majority class", "tax_years": "2020-2022", "eligible_rows": len(y_train),
     "majority_class": "change" if majority == 1 else "no change",
     "majority_share": round(float((y_train == majority).mean()), 4)},
    {"step": "measure baseline accuracy", "tax_years": "2023", "eligible_rows": len(y_judge),
     "majority_class": "change" if majority == 1 else "no change",
     "majority_share": round(float((y_judge == majority).mean()), 4)}])
assert np.isclose(baseline_check.loc[1, "majority_share"], BASELINE_ACC)
display(baseline_check)

# Cut-offs = score of the k-th return: capacity k = floor(4 per 100), list k = floor(3 per 100).
# Flags are counted from the exported files.
def capacity_row(label, run_id, scores, selected):
    n = len(scores); desc = np.sort(scores)[::-1]
    k_cap, k_list = int(n * CAPACITY), int(n * LIST_RATE)
    cap_cut, list_cut = desc[k_cap - 1], desc[k_list - 1]
    return {"batch": label, "run_id": run_id, "batch_size": n,
            "capacity_k": k_cap, "capacity_cutoff": cap_cut,
            "above_capacity_cutoff": int((scores > cap_cut).sum()), "equal_capacity_cutoff": int((scores == cap_cut).sum()),
            "list_k": k_list, "list_cutoff": list_cut,
            "above_list_cutoff": int((scores > list_cut).sum()), "equal_list_cutoff": int((scores == list_cut).sum()),
            "flagged": int(selected.sum())}

hold = pd.read_csv(OUTPUTS / "holdout_predictions.csv", float_precision="round_trip")
lst = pd.read_csv(OUTPUTS / "new_returns_list.csv", float_precision="round_trip")
cap_rows = [capacity_row(f"2023 holdout, {name}", results[name]["run_id"],
                     hold.loc[hold.run_id == results[name]["run_id"], "change_score"].values,
                     hold.loc[hold.run_id == results[name]["run_id"], "selected"].values)
        for name in results]
cap_rows.append(capacity_row(f"2024 new returns, {CHOSEN} (chosen)", results[CHOSEN]["run_id"],
                         lst["change_score"].values, lst["selected"].values))
check_table = pd.DataFrame(cap_rows)

# The table must agree with the decision cell (cell 17) and never exceed capacity
thr_by_name = confusion.set_index("candidate")["threshold"]
for i, name in enumerate(results):
    assert check_table.loc[i, "list_cutoff"] == thr_by_name[name]
assert check_table.loc[2, "list_cutoff"] == thr_2024 and check_table.loc[2, "capacity_cutoff"] == thr_cap_2024
assert (check_table["flagged"] == check_table["list_k"]).all() and (check_table["list_k"] < check_table["capacity_k"]).all()
assert (check_table["above_list_cutoff"] + check_table["equal_list_cutoff"] >= check_table["flagged"]).all()
display(check_table)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,Feature pushes for the top return on the 2024 list
# Feature pushes for the top return on the final 2024 list, from the chosen model
chosen_pipe = results[CHOSEN]["pipe"]
top_idx = new_list.index[0]                     # first row of the exported list; shares X_new's index
assert new_list.loc[top_idx, "selected"] == 1
print("Chosen model:", CHOSEN, "| top return:", new_list.loc[top_idx, "return_id"],
      "| score:", round(new_list.loc[top_idx, "change_score"], 4))

top_pushes = pushes(chosen_pipe, X_train, X_new.loc[[top_idx], X_train.columns])
display(top_pushes)

# COMMAND ----------

# DBTITLE 1,Groups A and B: share of 2023 returns the list takes
# Groups A and B (rule 3: synthetic_group is used here only, never as a feature).
# The chosen candidate's final flags on the same eligible 2023 holdout as step 4.
grp = (ev.assign(selected=ev[f"on_{CHOSEN}"])
         .groupby("synthetic_group")
         .agg(eligible=("return_id", "count"), selected=("selected", "sum")))
grp["rate"] = grp["selected"] / grp["eligible"]
grp["rate_pct"] = (100 * grp["rate"]).round(2)
assert grp["eligible"].sum() == len(ev) and grp["selected"].sum() == int(ev[f"on_{CHOSEN}"].sum())
display(grp.reset_index())

gap_pp = 100 * (grp["rate"].max() - grp["rate"].min())
print(f"Chosen: {CHOSEN} | higher-rate group: {grp['rate'].idxmax()} | "
      f"gap = {gap_pp:.2f} percentage points (higher rate minus lower)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.