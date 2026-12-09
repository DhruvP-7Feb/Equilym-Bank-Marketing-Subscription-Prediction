# Bank Marketing Subscription Prediction (Set E)

End-to-end, leakage-safe machine learning solution to predict whether a bank customer will subscribe to a term deposit (`y = yes/no`) **before** placing a marketing call, using the 4,119-row UCI Bank Marketing subset (`bank-additional.csv`).

---

## 1. Dataset Source & Problem Framing

- **Dataset:** `bank-additional.csv` (4,119 rows, 20 original input features + 1 target `y`, semicolon-delimited)
- **Official Source:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Task Type:** Imbalanced binary classification (`yes` = 451 / 10.95%, `no` = 3,668 / 89.05%; imbalance ratio ~8.13:1)
- **Critical Leakage Constraint:** `duration` (call length in seconds) is **strictly excluded** from modeling and inference because it is only known *after* the call finishes.

---

## 2. Project Structure

```text
.
├── bank-additional.csv          # Raw UCI dataset (4,119 rows)
├── schema.py                    # Shared 19-feature pre-call contract & input validator
├── eda.py                       # Task 1: Exploratory data analysis & EDA figures
├── train.py                     # Tasks 2-5: Preprocessing, 5-fold CV, test eval & serialization
├── predict.py                   # Task 5: CLI inference script (no duration required)
├── app.py                       # Optional Bonus: FastAPI /health and /predict service
├── example_input.json           # Valid 19-feature pre-call sample input
├── model.joblib                 # Serialized sklearn Pipeline (preprocessor + rf_balanced)
├── requirements.txt             # Python dependencies
├── figures/                     # Generated EDA and evaluation plots
├── metrics/                     # Saved JSON/CSV metrics, threshold sweep, misclassifications
└── tests/
    └── test_pipeline.py         # Automated verification tests
```

---

## 3. System Requirements & Setup

- **Python:** 3.10 or later (tested on Python 3.10.11; CPU-only, no GPU required)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest`

### Installation

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# (Or Linux/macOS: source .venv/bin/activate)

pip install -r requirements.txt
```

---

## 4. Exact Commands to Reproduce

### Run Exploratory Data Analysis (Task 1)
```bash
python eda.py
```
Outputs `metrics/eda_summary.json` and 3 figures in `figures/` (`01_class_distribution.png`, `02_subscription_rates_categorical.png`, `03_numeric_and_leakage_eda.png`).

### Train, Cross-Validate, Evaluate & Serialize Pipeline (Tasks 2–5)
```bash
python train.py
```
Outputs `model.joblib`, `example_input.json`, `metrics/cv_results.{csv,json}`, `metrics/test_evaluation.json`, `metrics/threshold_analysis.csv`, `metrics/sample_misclassifications.json`, and 4 evaluation figures in `figures/`.

### Make a New Prediction via CLI (Task 5)
```bash
python predict.py --input example_input.json
```
Custom decision threshold or inline JSON:
```bash
python predict.py --input example_input.json --threshold 0.40
```

### Run Optional Bonus FastAPI Server
```bash
uvicorn app:app --reload
```
Test `POST /predict` (interactive Swagger docs available at `http://127.0.0.1:8000/docs`):
```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d @example_input.json
```

### Run Automated Verification Tests
```bash
pytest -v
```

---

## 5. Exploratory Data Analysis (Task 1 Summary)

- **Data Completeness:** 4,119 rows, 21 columns, 0 explicit `NaN` values, 0 duplicate rows.
- **Implicit Missing (`"unknown"`) Categoricals:**
  - `default`: 803 (19.50%)
  - `education`: 167 (4.05%)
  - `housing`: 105 (2.55%) and `loan`: 105 (2.55%) — identical 105 rows
  - `job`: 39 (0.95%)
  - `marital`: 11 (0.27%)
- **Unusual Numeric Values:**
  - `pdays = 999` appears in **3,959 / 4,119 rows (96.12%)** as a sentinel encoding *"client was not previously contacted"*, whereas actual prior contact gaps range from `0` to `21` days.
  - `duration` ranges from `0`s (1 row) to `3,643`s and has the highest linear correlation with `y` (`r = 0.419`), confirming severe post-call leakage.
  - `campaign` is right-skewed (median `2`, max `35`; 87 records > 10 contacts).
- **Pre-Call Feature Groups (19 Allowed Features):**
  - **Numeric (9):** `age`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`
  - **Categorical (10):** `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`
- **Key Subscription-Rate Drivers:**
  - `poutcome = success` subscribes at **64.8%** vs `8.3%` for `nonexistent`.
  - `contact = cellular` subscribes at **14.1%** vs `5.2%` for `telephone`.
  - Lower `euribor3m` quartile (`0.63–1.33`) subscribes at **25.8%** vs ~`5.2–6.9%` in higher rate quartiles.
  - `student` (**23.2%**) and `retired` (**22.9%**) subscribe at over twice the `10.95%` baseline.

---

## 6. Preprocessing & Leakage-Safe Pipeline (Task 2)

1. **Feature Exclusion:** `duration` is dropped before splitting/modeling because call duration cannot be observed prior to making the call.
2. **Stratified Split:** 80% training (`3,295` rows; `361` `yes` = `10.96%`) / 20% held-out test (`824` rows; `90` `yes` = `10.92%`) using `random_state=42`. The test set is touched **only once** for final evaluation.
3. **In-Pipeline `ColumnTransformer`:**
   - **Standard Numeric (8 features):** `SimpleImputer(strategy="median")` + `StandardScaler()`
   - **`pdays` Sentinel Pipeline:** `SimpleImputer(strategy="median")` → `SimpleImputer(missing_values=999, strategy="constant", fill_value=0, add_indicator=True)` → `StandardScaler()`. This separates the `"never contacted"` indicator (`999`) from actual contact recency (`0–21` days) cleanly inside standard `scikit-learn` transformers.
   - **Categoricals (10 features):** `SimpleImputer(strategy="constant", fill_value="unknown")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. Unseen categories at inference are safely ignored without crashing.
   - All learned statistics (medians, means, variances, category vocabularies) are fit strictly inside `Pipeline` folds during CV.

---

## 7. Cross-Validation Results (Task 3)

Evaluated via **5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** on the 3,295-row training split:

| Model | Accuracy | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) | Average Precision (PR-AUC) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **`rf_balanced`** (`max_depth=8, min_samples_leaf=5, class_weight="balanced_subsample"`) | 0.8674 ± 0.0148 | 0.4250 ± 0.0452 | 0.5792 ± 0.0654 | **0.4891 ± 0.0476** | **0.4476 ± 0.0666** | **0.7788 ± 0.0320** |
| `logreg_default` | **0.8989 ± 0.0060** | **0.5990 ± 0.0616** | 0.2383 ± 0.0601 | 0.3369 ± 0.0657 | 0.4348 ± 0.0594 | 0.7701 ± 0.0336 |
| `logreg_balanced` (`class_weight="balanced"`) | 0.8155 ± 0.0110 | 0.3218 ± 0.0181 | **0.6152 ± 0.0573** | 0.4217 ± 0.0234 | 0.4303 ± 0.0597 | 0.7665 ± 0.0319 |
| `rf_default` | 0.8944 ± 0.0083 | 0.5382 ± 0.0815 | 0.2245 ± 0.0576 | 0.3155 ± 0.0706 | 0.4109 ± 0.0613 | 0.7554 ± 0.0377 |
| `dummy_most_frequent` | 0.8904 ± 0.0006 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1096 ± 0.0006 | 0.5000 ± 0.0000 |

### Effect of Class Imbalance & Model Selection Justification
- Unweighted models (`logreg_default`, `rf_default`) optimize overall error dominated by the 89% `no` class, yielding ~89–90% accuracy but missing >76% of true subscribers (`recall` = `0.238` / `0.225`).
- `rf_balanced` achieves the **highest Average Precision (`0.4476`)**, **highest ROC-AUC (`0.7788`)**, and **highest F1 (`0.4891`)** by combining non-linear feature interactions (macroeconomic rates × previous campaign history) with depth/leaf regularization and class-balanced bootstrap subsampling.

---

## 8. Final Held-Out Test Evaluation & Error Analysis (Task 4)

Evaluated once on the held-out 20% test set (`824` rows, `90` positives, default threshold `0.50`):

- **Accuracy:** `0.8799`
- **Precision (`yes`):** `0.4587` (`50 / 109` contacted subscribed — ~4.2× conversion lift over the `10.92%` baseline)
- **Recall (`yes`):** `0.5556` (`50 / 90` subscribers captured)
- **F1 (`yes`):** `0.5025`
- **Average Precision (PR-AUC):** `0.4409` (vs `0.1092` no-skill baseline)
- **ROC-AUC:** `0.7846`
- **Confusion Matrix:** `TN = 675`, `FP = 59`, `FN = 40`, `TP = 50`

### Why High Accuracy Alone Has Low Business Utility
The `dummy_most_frequent` classifier achieves **89.04% accuracy** by predicting `no` for every customer. In a marketing campaign, that means **0% recall** and **zero term-deposit conversions**—the bank saves call costs only by abandoning the entire campaign. For imbalanced propensity modeling, **Average Precision (PR-AUC)**, **Recall**, **Precision**, and **F1** on class `yes` directly reflect campaign ROI.

### Threshold Tuning & Outreach Workload Trade-off (Test Set)

| Threshold | Customers Contacted | Outreach Workload | True Positives Captured (of 90) | Precision (`yes`) | Recall (`yes`) | F1 (`yes`) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 354 | 42.96% | 68 | 0.1921 | 0.7556 | 0.3063 |
| 0.40 | 169 | 20.51% | 58 | 0.3432 | 0.6444 | 0.4479 |
| **0.50** | **109** | **13.23%** | **50** | **0.4587** | **0.5556** | **0.5025** |
| 0.60 | 78 | 9.47% | 39 | 0.5000 | 0.4333 | 0.4643 |
| 0.70 | 66 | 8.01% | 34 | 0.5152 | 0.3778 | 0.4359 |

- **High call-center capacity / high LTV:** Lowering the threshold from `0.50` to `0.40` increases outreach from `13.2%` to `20.5%` of leads and boosts subscriber capture from `55.6%` to `64.4%`.
- **Tight call-center capacity:** Raising the threshold to `0.60` trims outreach to `9.5%` of leads while increasing conversion precision to `50.0%`.

### Representative Misclassifications (`metrics/sample_misclassifications.json`)
- **False Positive (`prob_yes = 0.8555`, actual `no`):** 30-year-old `student`, `cellular`, `sep`, `euribor3m = 0.879`, `nr.employed = 4963.6`, `pdays = 9`, `previous = 2`. Pre-call signals strongly resemble historical converters, but unobserved personal preferences caused them to decline during the call.
- **False Negative (`prob_yes = 0.1687`, actual `yes`):** 33-year-old `blue-collar`, `telephone`, `may`, `euribor3m = 4.855`, `pdays = 999`, `poutcome = nonexistent`. Prior to calling, this profile matches a low-converting cohort (~5–6% base rate), so without post-call engagement data the model assigns low propensity.

---

## 9. Special Reasoning Question

> **What is the difference between a feature that is correlated with the target and a feature that is unavailable at the time of prediction?**

- **Correlated with the target** is a purely *statistical* relationship observed in historical data ($X$ and $y$ co-vary). Correlation can arise because $X$ causes/precedes $y$ (useful signal) **or** because $y$ / the decision process causes $X$ (post-event effect).
- **Unavailable at the time of prediction** is a *temporal / causal availability* constraint in the deployment workflow. A feature may be strongly correlated with the target (`duration` has $r = 0.419$ with `y`) yet still be unusable because its value does not exist when the model must act (deciding whom to call *before* dialing).
- **Why this distinction matters:** Pre-call features such as `euribor3m` ($r = -0.299$) and `nr.employed` ($r = -0.349$) are both correlated with `y` **and** known before the call—making them valid predictors. Including `duration` introduces **target leakage**: offline CV/test metrics look artificially high, while production inference either crashes (missing field) or receives a placeholder (`0`), collapsing real-world accuracy.

---

## 10. Known Limitations

1. **Macroeconomic Regime Dependence:** Top model drivers (`euribor3m`, `nr.employed`, `emp.var.rate`) reflect Portuguese economic conditions from 2008–2010; concept drift is likely under different interest-rate or labor environments.
2. **Pre-Call Predictability Ceiling:** Without post-call interaction signals, pre-call attributes yield AP `0.4409` / ROC-AUC `0.7846`, as unmeasured customer liquidity and conversation dynamics affect final outcomes.
3. **Probability Calibration:** `class_weight="balanced_subsample"` upweights the minority class, shifting predicted scores upward compared to empirical base-rate probabilities; applying `CalibratedClassifierCV` is recommended if raw probabilities are multiplied by dollar LTV for expected-profit optimization.
4. **Random Stratified vs. Temporal Split:** Following assessment requirements, we used an 80/20 stratified split (`random_state=42`). In production deployment, an out-of-time validation split should also be monitored to measure forward temporal generalization.

---

## 11. External References, Integrity & AI Assistance Disclosure

- **Dataset & Research Reference:**
  - Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31.
  - UCI Machine Learning Repository — Bank Marketing Dataset (`bank-additional.csv`): https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Open-Source Libraries & Documentation:**
  - `scikit-learn` (`ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `StratifiedKFold`, `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`)
  - `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib`, `FastAPI`, `uvicorn`, `pydantic`, `httpx`, `pytest`
- **Substantive AI Assistance Disclosure:**
  - **Model Used:** **Gemini 4 Hydrogen** (via Google Antigravity)
  - **Scope of Assistance:** Substantive AI assistance was used to scaffold and implement the modular codebase (`schema.py`, `eda.py`, `train.py`, `predict.py`, `app.py`), configure the `ColumnTransformer` + `Pipeline` leakage-safe workflow, generate EDA and evaluation visualizations, write automated tests (`tests/test_pipeline.py`), and structure this `README.md`.
- **Candidate Verification & Explainability:**
  - Every metric, plot, preprocessing decision (e.g., excluding post-call `duration`, encoding `pdays=999` with an indicator, handling unseen categories with `handle_unknown="ignore"`), class-imbalance comparison, threshold trade-off, and sample misclassification has been executed, inspected, and verified against the actual outputs of `eda.py`, `train.py`, `predict.py`, and `pytest`, and can be explained end-to-end.
