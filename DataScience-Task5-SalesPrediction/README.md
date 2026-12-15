<div align="center">

# Sales Prediction from Advertising Spend

**Regression modelling of product sales from TV, radio and newspaper budgets, with an analysis of channel impact**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-2ea44f)

*Oasis Infobyte Data Science Internship (OIBSIP), Task 5*

</div>

---

## Table of contents

1. [Overview](#1-overview)
2. [Dataset](#2-dataset)
3. [Methodology](#3-methodology)
4. [Results](#4-results)
5. [Which channel drives sales?](#5-which-channel-drives-sales)
6. [Limitations and future work](#6-limitations-and-future-work)
7. [Reproducibility](#7-reproducibility)
8. [Repository structure](#8-repository-structure)
9. [Task requirements coverage](#9-task-requirements-coverage)
10. [References](#10-references)
11. [Author](#11-author)

---

## 1. Overview

| | |
|---|---|
| **Problem** | Predict unit sales of a product from its advertising budget on three media channels. |
| **Task type** | Supervised learning, regression |
| **Approach** | EDA and correlation analysis, then a linear regression baseline compared with degree-2 polynomial regression and a random forest, evaluated on a hold-out set and with 5-fold CV |
| **Selected model** | **Polynomial Regression (degree 2)** |
| **Performance** | **R² = 0.987 · RMSE = 0.643 · MAE = 0.526** (test set; sales in thousands of units) |

**Key findings**

- Moving from a linear to a degree-2 polynomial model cuts the RMSE by **64 %** (from 1.782 to 0.643), because it captures the **TV × Radio interaction** and the diminishing returns of TV.
- **TV has the largest overall effect** on sales and **radio has the highest return per dollar**. Once TV and radio are accounted for, **newspaper has no measurable effect**.

---

## 2. Dataset

| Property | Value |
|---|---|
| Name | `Advertising.csv` |
| Source | James, Witten, Hastie & Tibshirani, *An Introduction to Statistical Learning* ([statlearning.com](https://www.statlearning.com/resources-second-edition)) |
| Observations | 200 markets |
| Missing values / duplicates | None / none |
| Location | `data/Advertising.csv` |

| Variable | Role | Unit | Mean | Std | Min | Max | Corr. with Sales |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| `TV` | Feature | k$ | 147.04 | 85.85 | 0.7 | 296.4 | **0.78** |
| `Radio` | Feature | k$ | 23.26 | 14.85 | 0.0 | 49.6 | **0.58** |
| `Newspaper` | Feature | k$ | 30.55 | 21.78 | 0.3 | 114.0 | 0.23 |
| `Sales` | Target | k units | 14.02 | 5.22 | 1.6 | 27.0 | — |

Collinearity between features is low (|r| ≤ 0.35; the largest is Radio–Newspaper at 0.35), so the regression coefficients are stable and interpretable.

---

## 3. Methodology

```mermaid
flowchart LR
    A[Advertising.csv] --> B[EDA<br/>nulls · stats · pairplot]
    B --> C[Scatter plots<br/>+ correlation heatmap]
    C --> D[80/20 split]
    D --> E1[Linear Regression<br/>baseline]
    D --> E2[Polynomial deg 2]
    D --> E3[Random Forest]
    E1 & E2 & E3 --> F[MAE · RMSE · R²<br/>+ 5-fold CV]
    F --> G[Residual analysis]
    G --> H[Channel impact<br/>coefficients · importance]
```

### 3.1 Models

| Model | Configuration | Rationale |
|---|---|---|
| Linear Regression | `LinearRegression()` | Required baseline. Its coefficients can be read directly. |
| Polynomial Regression | `PolynomialFeatures(degree=2, include_bias=False)` + `LinearRegression()` | Adds squared and pairwise interaction terms (9 features) to model curvature and channel synergy. |
| Random Forest | `RandomForestRegressor(n_estimators=300, random_state=42)` | Non-parametric benchmark that captures non-linearities without any manual feature engineering. |

### 3.2 Evaluation protocol

| Setting | Value |
|---|---|
| Train/test split | 80 / 20 (160 / 40 observations), `random_state=42` |
| Cross-validation | `KFold(n_splits=5, shuffle=True, random_state=42)` on the full dataset |
| Metrics | **MAE** (mean absolute error), **RMSE** (root mean squared error, which penalises large errors more), **R²** (share of variance explained) |
| Diagnostics | Residuals vs fitted values, residual distribution, actual vs predicted |

---

## 4. Results

### 4.1 Model comparison

| Rank | Model | MAE | RMSE | R² (test) | R² (5-fold CV) | RMSE (5-fold CV) |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| 1 | **Polynomial Regression (deg 2)** | **0.526** | **0.643** | **0.987** | **0.983 ± 0.008** | **0.640 ± 0.160** |
| 2 | Random Forest | 0.614 | 0.741 | 0.983 | 0.980 ± 0.005 | 0.709 ± 0.113 |
| 3 | Linear Regression (baseline) | 1.461 | 1.782 | 0.899 | 0.883 ± 0.040 | 1.706 ± 0.236 |

*Lower MAE and RMSE and higher R² are better. MAE and RMSE are in thousands of units. The target has a standard deviation of 5.22.*

![Model comparison](images/model_comparison.png)

### 4.2 Residual analysis: are the errors random or systematic?

| Best model: Polynomial (deg 2) | Baseline: Linear Regression |
|:---:|:---:|
| ![Residuals best](images/residuals_best_model.png) | ![Residuals linear](images/residuals_linear.png) |

- **Polynomial regression.** The residuals are scattered randomly around zero, with no trend and no funnel shape, within about ±1.6k units. The distribution is centred and roughly symmetric, and the actual-vs-predicted points lie on the identity line. The errors are **random**, which means the model has captured the structure of the data.
- **Linear regression.** The residuals form a clear **U-shape**: sales are under-predicted at both ends of the range and over-predicted in the middle. This is a **systematic** misspecification, because an additive linear model cannot represent the TV × Radio interaction.

### 4.3 Exploratory visualisations

| Sales vs each channel | Correlation matrix |
|:---:|:---:|
| ![Scatter plots](images/scatter_sales_vs_channels.png) | ![Correlation heatmap](images/correlation_heatmap.png) |

![Pairplot](images/pairplot.png)

---

## 5. Which channel drives sales?

Three complementary views, which all agree:

| Channel | Raw coefficient<br/>(k units per k$) | Standardised coefficient | Random forest importance |
|---|:---:|:---:|:---:|
| **TV** | 0.0447 | **3.764** | **62.5 %** |
| **Radio** | **0.1892** | 2.792 | 36.2 % |
| Newspaper | 0.0028 | 0.056 | 1.3 % |

*Linear regression intercept: 2.979k units, the expected sales with no advertising.*

![Channel impact](images/channel_impact.png)

**Interpretation**

1. **TV has the largest total impact.** One standard deviation of TV spend (≈ 86k$) adds about 3.8k units, the largest standardised effect.
2. **Radio is the most efficient per dollar.** Each extra 1k$ brings ≈ 189 units, about 4× the marginal return of TV (≈ 45 units). It ranks second overall only because radio budgets are smaller and vary less.
3. **Newspaper has no effect of its own.** Its partial coefficient is practically zero. Its weak raw correlation with sales (0.23) comes from its correlation with radio (0.35), which is a confounding effect.
4. **Synergy.** The large gain of the polynomial model shows that TV and radio **reinforce each other**: spending on both yields more than the sum of their separate effects.

> **Business recommendation:** reallocate the newspaper budget to radio and run combined TV + radio campaigns to exploit the interaction effect.

---

## 6. Limitations and future work

- **Small sample** (n = 200) from a single, simplified dataset. The results show associations, not causal effects, because budgets were not randomly assigned.
- **Extrapolation.** Predictions are reliable only within the observed budget ranges (TV ≤ 296k$, Radio ≤ 50k$).
- **Inference.** Fitting the model with `statsmodels` OLS would add p-values and confidence intervals on the coefficients and confirm formally that newspaper is not significant.
- **Model extensions.** A sparse model with only `TV`, `Radio`, `TV×Radio` and `TV²` could match the full degree-2 model with fewer parameters. Regularisation (Ridge or Lasso) and gradient boosting could also be benchmarked.

---

## 7. Reproducibility

```bash
git clone https://github.com/MrArtemix/OIBSIP.git
cd OIBSIP
pip install -r requirements.txt
jupyter notebook DataScience-Task5-SalesPrediction/Sales_Prediction.ipynb
```

| Package | Tested version |
|---|---|
| Python | 3.13.5 |
| scikit-learn | 1.10.0 |
| pandas | 2.3.1 |
| NumPy | 1.26.4 |
| matplotlib / seaborn | 3.10.0 / 0.13.2 |

The dataset is included in the repository. Every stochastic step uses `random_state=42`.

---

## 8. Repository structure

```
DataScience-Task5-SalesPrediction/
├── Sales_Prediction.ipynb      # Full commented analysis
├── README.md
├── data/
│   └── Advertising.csv         # ISLR Advertising dataset
└── images/
    ├── distributions.png
    ├── pairplot.png
    ├── scatter_sales_vs_channels.png
    ├── correlation_heatmap.png
    ├── model_comparison.png
    ├── residuals_best_model.png
    ├── residuals_linear.png
    └── channel_impact.png
```

---

## 9. Task requirements coverage

| Requirement (task brief) | Status | Notebook section |
|---|:---:|---|
| Download a suitable dataset | Done: `Advertising.csv` | §1 |
| EDA: nulls, descriptive statistics, pairplot | Done | §1 |
| Scatter plots: sales vs TV, radio and newspaper | Done | §2 |
| Correlation heatmap | Done | §3 |
| Train/test split | Done | §4 |
| Linear regression baseline | Done | §5–6 |
| At least one additional model | Done (Polynomial and Random Forest) | §5–6 |
| MAE, RMSE, R² | Done | §7 |
| Residual plot for the best model | Done | §8 |
| Interpretation: most impactful channel | Done | §9 |
| Clean, commented Jupyter notebook | Done | All |

---

## 10. References

1. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), ch. 3: Linear Regression. Springer.
2. Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.

---

## 11. Author

| | |
|---|---|
| **Name** | Goudi Bernard Gnazou |
| **Role** | Data Science Intern, Oasis Infobyte |
| **Program** | Oasis Infobyte Skill Internship Program (OIBSIP), Data Science track |
| **Project** | Task 5: Sales Prediction |
| **Email** | [bernard.gnazou01@gmail.com](mailto:bernard.gnazou01@gmail.com) |
| **GitHub** | [github.com/MrArtemix](https://github.com/MrArtemix) |

Feedback and suggestions are welcome: open an issue on this repository.

---

<div align="center">

Completed as part of the **Oasis Infobyte** Data Science Internship · `#oasisinfobyte`

</div>
