# Next-Month Plan Change Classification (`stay`, `upgrade`, `downgrade`)

## Overview for the Client
This project predicts whether a mobile customer will **stay**, **upgrade**, or **downgrade** their plan next month so your team can take proactive action—especially for **downgrades**, which represent lost revenue when missed.

- **How reliable is it?** On a held-out test set of 1,200 customers (20% stratified split), the selected **RandomForest (balanced)** model reaches **0.5867 accuracy** and **0.5404 macro-F1**, while catching **68.29% (84 of 123)** of actual downgrades (compared to **0%** recall if a baseline model always predicted `stay`).
- **Which class is hardest to predict?** **`downgrade`** is the hardest class because it is the rarest (`~10.3%` of customers, only `123` cases in the test set) and its signals overlap with normal usage patterns.
- **Cost vs. benefit trade-off:** Using `class_weight="balanced"` increases downgrade recall so fewer at-risk customers slip through unflagged, at the cost of some false alarms (flagging customers who end up staying or upgrading). In practice, this works best when follow-up actions for flagged downgrades are low-cost (such as targeted check-ins or value reminders) compared to losing a plan tier.

## Library Versions
Recorded from the training run:
- `pandas`: `2.2.3`
- `numpy`: `2.4.6`
- `scikit-learn`: `1.6.1`
- `joblib`: `1.6.0`

Note: RandomForest numbers vary slightly between scikit-learn library versions, while LogisticRegression results remain identical.

## Data Decisions & Preparation
- **Deduplication:** Removed `30` exact duplicate rows from `customers_plans.csv` (`6,030` -> `6,000` unique rows).
- **No future leakage & schema alignment:** Excluded `retention_offer_sent` and only used customer attributes available prior to next month and present in new customer scoring files (`tenure_months`, `current_plan`, `contract_type`, `monthly_data_gb`, `monthly_minutes`, `support_calls_3m`, `late_payments_6m`, `device_age_years`, `city`, `avg_bill`).
- **Text normalization & missing values:** Standardized text casing/whitespace on categorical fields (`current_plan`, `contract_type`, `city`), imputed missing numeric values (`monthly_minutes`, `device_age_years`) with training medians inside the pipeline, and configured `OneHotEncoder(handle_unknown="ignore")` so unseen categories or missing values in new customer files do not break scoring.

## How to Run

### 1. Train the model
Place `customers_plans.csv` in the working directory and run:
```bash
python train_model.py
```
This prints library versions, trains candidate balanced models (LogisticRegression and RandomForestClassifier) using a 20% stratified split (random_state=42), evaluates per-class precision/recall/F1 and macro-F1, saves confusion_matrix.png, refits the winning model on the full cleaned dataset, and exports model.joblib.

### 2. Score new customers

Run `predict.py` with an input CSV and desired output CSV path:

```bash
python predict.py nuevos.csv salida.csv
```
The output CSV includes customer_id, predicted_change, and predicted probabilities for each class (prob_stay, prob_upgrade, prob_downgrade).

## Test Set Results (n = 1,200, Stratified 20% Split)

### Selected Model: `RandomForest (balanced)`
- **Accuracy:** `0.5867`
- **Macro-F1:** `0.5404`

#### Confusion Matrix (`rows = actual`, `cols = predicted` for `['downgrade', 'stay', 'upgrade']`)
| Actual \ Predicted | `downgrade` | `stay` | `upgrade` | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`downgrade`** | `84` | `35` | `4` | `123` |
| **`stay`** | `160` | `448` | `199` | `807` |
| **`upgrade`** | `22` | `76` | `172` | `270` |

<img width="1600" height="1024" alt="imagen" src="https://github.com/user-attachments/assets/7e16466c-85fa-4ff2-a6b1-fcb718affb33" />

#### Per-Class Metrics
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`downgrade`** | `0.3158` | `0.6829` | `0.4319` | `123` |
| **`stay`** | `0.8014` | `0.5551` | `0.6559` | `807` |
| **`upgrade`** | `0.4587` | `0.6370` | `0.5333` | `270` |

### Comparison Model: `LogisticRegression (balanced)`
- **Accuracy:** `0.4875` | **Macro-F1:** `0.4783`
- **Per-class F1:** `downgrade` `0.4221` (recall `0.8699`, precision `0.2786`), `stay` `0.4991` (recall `0.3507`, precision `0.8654`), `upgrade` `0.5138` (recall `0.7222`, precision `0.3988`).
