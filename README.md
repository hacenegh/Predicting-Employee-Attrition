# Kaggle Playground Series S6E12: Predicting Employee Attrition

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20Series%20S6E12-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e12)
[![Metric](https://img.shields.io/badge/Evaluation-ROC--AUC-brightgreen)]()
[![Best 5-Fold OOF](https://img.shields.io/badge/5--Fold%20OOF%20AUC-0.835939-blue)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)]()

End-to-end tabular machine learning solution for the **2026 Kaggle Playground Series — Season 6, Episode 12 (*Predicting Employee Attrition*)**, achieving **0.835939 5-Fold Stratified Out-of-Fold (OOF) ROC-AUC** using domain-specific HR interaction engineering, leak-free out-of-fold target encoding, and a 5-model shallow-tree ensemble across **LightGBM**, **XGBoost**, and **CatBoost**.

---

## 1. Problem & Dataset Overview

The goal is to predict the probability (`[0, 1]`) of employee attrition (`attrition = "Yes"`), evaluated on **Area Under the ROC Curve (ROC-AUC)**.

| Split | File | Rows | Columns | ID Range | Missing Values | Target Distribution |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `train.csv` | `699,689` | `29` | `0` – `699,688` | `0` | `No`: `575,202` (`82.21%`) / `Yes`: `124,487` (`17.79%`) |
| **Test** | `test.csv` | `299,867` | `28` | `699,689` – `999,555` | `0` | Continuous probability `[0, 1]` |
| **Submission** | `sample_submission.csv` | `299,867` | `2` | `699,689` – `999,555` | `0` | Baseline constant `0.177918` |

---

## 2. Exploratory Data Analysis & Key Empirical Findings

### Top Univariate Predictors
Evaluating single-feature ROC-AUC (`max(AUC, 1 - AUC)`) and Pearson correlation against binary attrition across all `699,689` training records revealed that workplace well-being and workload metrics dominate raw demographic features:

| Feature | Type | Unique Values | Predictive ROC-AUC | Correlation ($r$) |
| :--- | :---: | :---: | :---: | :---: |
| `engagement_score` | `float64` | `91` | `0.7785` | `-0.3790` |
| `burnout_score` | `float64` | `91` | `0.7784` | `+0.3773` |
| `manager_support_score` | `float64` | `91` | `0.7136` | `-0.2905` |
| `work_life_balance_score` | `float64` | `90` | `0.6812` | `-0.2502` |
| `overtime_hours_per_week` | `float64` | `320` | `0.6643` | `+0.2405` |
| `performance_rating` | `int64` | `4` | `0.6245` | `-0.1896` |
| `salary_hike_pct` | `float64` | `218` | `0.6227` | `-0.1688` |
| `years_since_promotion` | `float64` | `112` | `0.5859` | `+0.1219` |
| `work_mode` | `object` | `3` | `0.5787` | `+0.1142` |
| `perceived_ai_job_risk` | `float64` | `91` | `0.5785` | `+0.1058` |

### High-Leverage Structural Interactions
1. **Burnout $\times$ Manager Support Cliff:** Employees with low burnout ($\le 3.0$) and strong manager support ($> 7.5$) exhibit a **1.74%** attrition rate, whereas high burnout ($> 5.0$) paired with low manager support ($\le 5.0$) surges **34$\times$** to **59.62%**.
2. **Work Mode $\times$ Commute Exposure:** `Onsite` (`23.79%` attrition, mean `39.08 min`) and `Hybrid` (`17.11%` attrition, mean `38.34 min`) share nearly identical single-trip commute durations (`Remote` is `11.26%` attrition, mean `3.95 min`), meaning true weekly commute burden scales directly with weekly office attendance (`5`, `2.5`, and `0.5` days).
3. **Performance $\times$ Compensation Alignment:** Attrition drops from `41.06%` (`performance_rating = 2`) to `5.56%` (`performance_rating = 5`), with sharp quartile stratification by `salary_hike_pct` within every rating tier (`3.20%` in top-quartile hikes at rating 5 vs. `49.71%` in bottom-quartile hikes at rating 2).

---

## 3. Modeling Insights & Architecture

### Why Shallow Trees Outperform Deep Trees
Ablation experiments on Fold 1 demonstrated that the synthetic generator for S6E12 follows a low-order additive and pairwise log-odds structure where deep leaf-wise trees overfit high-order noise:

| Architecture (Fold 1 Holdout, Raw Features) | Iterations | Fold-1 ROC-AUC | Delta vs. Deep Trees |
| :--- | :---: | :---: | :---: |
| Deep Trees (`max_depth=None`, `max_leaf_nodes=63`) | `252` | `0.834681` | Baseline |
| Shallow Depth-4 (`max_depth=4`, `max_leaf_nodes=12`) | `743` | `0.835249` | `+0.000568` |
| Shallow Depth-3 (`max_depth=3`, `max_leaf_nodes=8`) | `840` | `0.835480` | `+0.000799` |
| Shallow Depth-2 (`max_depth=2`, `max_leaf_nodes=4`) | `1,121` | `0.835499` | `+0.000818` |
| **Raw Shallow Blend (`D2 + D3 + D4`)** | — | **`0.835560`** | **`+0.000879`** |

To overcome the 2-way and 3-way split limit of shallow trees without increasing tree depth, higher-order domain ratios and peer-group residuals were explicitly pre-computed.

---

## 4. Feature Engineering Pipeline (58 Total Features)

Starting from the 27 raw predictors (`54` engineered features + `4` leak-free OOF target encodings = **`58` modeling features**):

* **Psychometric & Burnout Ratios:** `wellbeing_index` (`engagement + support + wlb - burnout`), `burnout_to_support`, `burnout_to_engagement`, `burnout_to_wlb`, `burnout_x_overtime`, and `engagement_x_support`.
* **Work-Mode-Adjusted Time Strain:** `weekly_commute_mins` (`commute_minutes * mode_days * 2`), `total_weekly_hrs` (`40 + overtime + weekly_commute_hrs`), and `overtime_wlb_strain`.
* **Compensation & Reward Alignment:** `income_per_level`, `income_per_work_yr`, `hike_per_perf`, `hike_x_review`, `review_vs_perf`, and `total_comp_proxy`.
* **Career Trajectory & Stagnation:** `promo_stagnation` (`years_since_promotion / (years_at_company + 0.5)`), `tenure_share`, `avg_tenure_per_job`, and `level_per_work_yr`.
* **2026 AI Workplace Risk:** `ai_risk_unprotected` (`perceived_ai_job_risk * (1 - uses_ai_tools_at_work)`).
* **Peer-Group Residuals:** Mean-centered `monthly_income` and `burnout_score` grouped by `(job_role, job_level)` and `(department, work_mode)`.
* **Pairwise Categoricals & Leak-Free OOF Target Encoding:** Combined pairs (`pair_mode_role`, `pair_mode_perf`, `pair_level_stock`) plus smoothed ($m = 25$) 5-fold out-of-fold target encoding on `job_role`, `pair_mode_role`, `pair_mode_perf`, and `pair_level_stock`.

---

## 5. Validation & Final 5-Fold Results

All models were trained using identical **5-Fold Stratified Cross-Validation** (`random_state=42`, `max_bin=255` for histogram learners) on Kaggle GPU (`~47.2 min` total runtime):

| Model ID | Family & Structure | Depth / Leaves | 5-Fold OOF ROC-AUC | Optimal Ensemble Weight |
| :--- | :--- | :---: | :---: | :---: |
| **`cat_d4`** | CatBoost GPU (Symmetric Oblivious Trees) | `depth=4` | **`0.835615`** | `0.3629` |
| **`cat_d3`** | CatBoost GPU (Symmetric Oblivious Trees) | `depth=3` | `0.835576` | `0.1498` |
| **`lgb_d2`** | LightGBM (Leaf-wise GA2M Learner) | `depth=2` / `4` leaves | `0.835554` | `0.2455` |
| **`lgb_d3`** | LightGBM (Leaf-wise 3-Way Learner) | `depth=3` / `8` leaves | `0.835473` | `0.1771` |
| **`xgb_d3`** | XGBoost CUDA Hist (Depth-wise Learner) | `depth=3` | `0.835395` | `0.0648` |
| **Logit Blend** | Nelder-Mead OOF Log-Odds Weighted Blend | — | `0.835938` | — |
| **Rank Blend** | Nelder-Mead OOF Rank Weighted Blend | — | **`0.835939`** | **`+0.000324` over best single** |

---

## 6. Repository Structure & Usage

```text
├── s6e12_kaggle_best.py   # Full 5-fold FE, OOF TE, 5-model training & Nelder-Mead blending pipeline
├── oof_s6e12.npy          # Saved 5-fold out-of-fold probability dictionary (699,689 rows x 5 models)
├── pred_s6e12.npy         # Saved 5-fold test probability dictionary (299,867 rows x 5 models)
├── submission.csv         # Final verified submission file (299,867 rows, mean = 0.500002)
└── README.md              # Methodology, EDA insights, and validation benchmark documentation
```

### Quickstart
```bash
# Install dependencies
pip install numpy pandas scikit-learn scipy lightgbm xgboost catboost

# Run full 5-fold training and generate submission.csv, oof_s6e12.npy, and pred_s6e12.npy
python s6e12_kaggle_best.py
```

---

## 7. Future Improvements

* **Neural & Spline Diversity:** Blend a 5-fold PyTorch Tabular ResNet (with entity embeddings + `SiLU` residual blocks) or Spline-GAM Logistic Regression onto the saved `oof_s6e12.npy` and `pred_s6e12.npy` arrays for non-tree decision boundary diversity.
* **Out-of-Fold Ridge / Logistic Meta-Stacker:** Train an L2-regularized meta-classifier on out-of-fold log-odds (`logit(p)`) plus top psychometric interaction terms.
