<div align="center">

# Iris Flower Classification

**Supervised multi-class classification of *Iris* species from morphological measurements**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-2ea44f)

*Oasis Infobyte Data Science Internship (OIBSIP), Task 1*

</div>

---

## Table of contents

1. [Overview](#1-overview)
2. [Dataset](#2-dataset)
3. [Methodology](#3-methodology)
4. [Results](#4-results)
5. [Discussion](#5-discussion)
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
| **Problem** | Predict the species of an iris flower (*setosa*, *versicolor*, *virginica*) from four physical measurements. |
| **Task type** | Supervised learning, multi-class classification (3 balanced classes) |
| **Approach** | EDA, statistical feature ranking, comparison of four classifiers using a hold-out test set and 10-fold stratified cross-validation |
| **Selected model** | **K-Nearest Neighbors** (k = 5, standardised features) |
| **Performance** | **96.0 % ± 5.3 %** mean 10-fold CV accuracy · **93.3 %** hold-out test accuracy |

**Key findings**

- **Petal length** and **petal width** are by far the most discriminating features (ANOVA F = 1180 and 960; random forest importance 0.455 and 0.417).
- *Setosa* is linearly separable from the other two species, and every model classifies it perfectly. All residual errors come from the *versicolor* / *virginica* overlap.

---

## 2. Dataset

| Property | Value |
|---|---|
| Source | Fisher (1936), distributed with scikit-learn as `sklearn.datasets.load_iris()`. No download required. |
| Samples | 150 (50 per class, perfectly balanced) |
| Features | 4 continuous variables, in cm |
| Target | `species` ∈ {setosa, versicolor, virginica} |
| Missing values | None |
| Duplicates | 1 exact duplicate row. It is kept because it is a genuine repeated measurement. |
| License | CC BY 4.0 (UCI Machine Learning Repository) |

| Feature | Description | Mean | Std |
|---|---|---|---|
| `sepal length (cm)` | Sepal length | 5.84 | 0.83 |
| `sepal width (cm)` | Sepal width | 3.06 | 0.44 |
| `petal length (cm)` | Petal length | 3.76 | 1.77 |
| `petal width (cm)` | Petal width | 1.20 | 0.76 |

---

## 3. Methodology

```mermaid
flowchart LR
    A[load_iris] --> B[EDA<br/>shape · dtypes · nulls · stats]
    B --> C[Visualisation<br/>pairplot · box plots · heatmap]
    C --> D[Feature ranking<br/>ANOVA F-test · RF importance]
    D --> E[Stratified 80/20 split]
    E --> F[Train 4 classifiers]
    F --> G[Evaluate<br/>accuracy · CM · P/R/F1]
    G --> H[10-fold stratified CV]
    H --> I[Model selection]
```

### 3.1 Exploratory data analysis
- The notebook checks the shape, data types, missing values and duplicates, and computes descriptive statistics and per-class means.
- It plots a pairplot coloured by species, a box plot for each feature by species, and a Pearson correlation heatmap.

### 3.2 Feature selection
Two independent criteria are used to rank the features:
- The **ANOVA F-test** (`sklearn.feature_selection.f_classif`), which is the ratio of between-class to within-class variance.
- **Random forest impurity-based importance** (300 trees).

All four features are significant (p < 10⁻¹⁶). With only four features there is no reason to drop any, so all of them are kept.

### 3.3 Experimental protocol
| Setting | Value |
|---|---|
| Train/test split | 80 / 20 (120 / 30 samples), `stratify=y` |
| Cross-validation | `StratifiedKFold(n_splits=10, shuffle=True)` on the full dataset |
| Selection criterion | Mean CV accuracy. It is more reliable than a 30-sample test set, where a single error changes accuracy by 3.3 points. |
| Random seed | `42` everywhere |

### 3.4 Models
| Model | Configuration |
|---|---|
| Logistic Regression | `StandardScaler` + `LogisticRegression(max_iter=1000)` |
| K-Nearest Neighbors | `StandardScaler` + `KNeighborsClassifier(n_neighbors=5)` |
| Decision Tree | `DecisionTreeClassifier(random_state=42)` |
| Random Forest | `RandomForestClassifier(n_estimators=200, random_state=42)` |

The scale-sensitive models (LR, KNN) are wrapped in a `Pipeline`, so the scaler is fitted only on the training folds and no information leaks from the validation data.

---

## 4. Results

### 4.1 Model comparison

| Rank | Model | Test accuracy | CV accuracy (mean ± std) |
|:---:|---|:---:|:---:|
| 1 | **K-Nearest Neighbors** | **0.933** | **0.960 ± 0.053** |
| 2 | Logistic Regression | 0.933 | 0.953 ± 0.052 |
| 3 | Random Forest | 0.900 | 0.953 ± 0.052 |
| 4 | Decision Tree | 0.933 | 0.933 ± 0.052 |

### 4.2 Confusion matrices (test set, n = 30)

Rows are true classes and columns are predicted classes, in the order *setosa / versicolor / virginica*.

| Model | Matrix | Errors |
|---|---|---|
| K-Nearest Neighbors | `[[10,0,0],[0,10,0],[0,2,8]]` | 2 *virginica* predicted as *versicolor* |
| Logistic Regression | `[[10,0,0],[0,9,1],[0,1,9]]` | 1 in each direction |
| Decision Tree | `[[10,0,0],[0,9,1],[0,1,9]]` | 1 in each direction |
| Random Forest | `[[10,0,0],[0,9,1],[0,2,8]]` | 3 *versicolor*/*virginica* confusions |

![Confusion matrices](images/confusion_matrices.png)

### 4.3 Feature ranking

| Feature | ANOVA F | p-value | RF importance |
|---|:---:|:---:|:---:|
| petal length | 1180.2 | 2.9 × 10⁻⁹¹ | 0.455 |
| petal width | 960.0 | 4.2 × 10⁻⁸⁵ | 0.417 |
| sepal length | 119.3 | 1.7 × 10⁻³¹ | 0.107 |
| sepal width | 49.2 | 4.5 × 10⁻¹⁷ | 0.021 |

### 4.4 Visualisations

| Pairplot by species | Box plots per feature |
|:---:|:---:|
| ![Pairplot](images/pairplot.png) | ![Box plots](images/boxplots.png) |

| Correlation matrix | Model comparison |
|:---:|:---:|
| ![Correlation](images/correlation.png) | ![Model comparison](images/model_comparison.png) |

---

## 5. Discussion

- **Why KNN?** It has the highest mean CV accuracy and ties for the best test accuracy. The species form compact, well-separated clusters in the standardised feature space, which is the situation where a nearest-neighbour vote works best.
- **Close alternatives.** Logistic regression is within 0.7 points in CV and offers interpretable coefficients. It would be preferred if explaining the decisions mattered more than the last fraction of accuracy.
- **Overfitting signal.** The single decision tree has the lowest CV accuracy, which is consistent with the high variance of unpruned trees. Averaging trees in a random forest recovers that loss.
- **Statistical caution.** The CV standard deviations (≈ 0.05) are larger than the gaps between models. On a dataset of this size, the top three models are statistically equivalent.

---

## 6. Limitations and future work

- The dataset is small (n = 150), so the performance estimates have high variance. **Repeated** stratified CV would narrow the confidence intervals.
- Hyperparameters were left at sensible defaults. A `GridSearchCV` over `k`, the distance weighting and the regularisation strength `C` would be the natural next step.
- A paired statistical test (for example a corrected resampled t-test) would make the model ranking more rigorous.
- An SVM with an RBF kernel and a 2-D PCA projection of the decision boundaries could be added.

---

## 7. Reproducibility

```bash
git clone https://github.com/MrArtemix/OIBSIP.git
cd OIBSIP
pip install -r requirements.txt
jupyter notebook DataScience-Task1-IrisClassification/Iris_Classification.ipynb
```

| Package | Tested version |
|---|---|
| Python | 3.13.5 |
| scikit-learn | 1.10.0 |
| pandas | 2.3.1 |
| NumPy | 1.26.4 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |

Every stochastic component uses `random_state=42`, so a fresh run reproduces the reported numbers. The notebook is saved with its outputs and can be read on GitHub without running it.

---

## 8. Repository structure

```
DataScience-Task1-IrisClassification/
├── Iris_Classification.ipynb   # Full commented analysis
├── README.md
└── images/                     # Figures exported by the notebook
    ├── pairplot.png
    ├── boxplots.png
    ├── correlation.png
    ├── feature_importance.png
    ├── confusion_matrices.png
    └── model_comparison.png
```

---

## 9. Task requirements coverage

| Requirement (task brief) | Status | Notebook section |
|---|:---:|---|
| Load the Iris dataset via `load_iris()` | Done | §1 |
| EDA: shape, dtypes, nulls, descriptive statistics | Done | §2 |
| Pairplot and box plots for each feature | Done | §3 |
| Feature selection: most discriminating features | Done | §4 |
| 80/20 split with `train_test_split` | Done | §5 |
| At least 2 classifiers | Done (4) | §6 |
| Accuracy, confusion matrix, classification report | Done | §7 |
| Best model declared with justification | Done | §8 |
| Clean, commented Jupyter notebook | Done | All |

---

## 10. References

1. Fisher, R. A. (1936). *The use of multiple measurements in taxonomic problems.* Annals of Eugenics, 7(2), 179–188.
2. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.
3. scikit-learn User Guide: [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html), [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).

---

## 11. Author

| | |
|---|---|
| **Name** | Goudi Bernard Gnazou |
| **Role** | Data Science Intern, Oasis Infobyte |
| **Program** | Oasis Infobyte Skill Internship Program (OIBSIP), Data Science track |
| **Project** | Task 1: Iris Flower Classification |
| **Email** | [bernard.gnazou01@gmail.com](mailto:bernard.gnazou01@gmail.com) |
| **GitHub** | [github.com/MrArtemix](https://github.com/MrArtemix) |

Feedback and suggestions are welcome: open an issue on this repository.

---

<div align="center">

Completed as part of the **Oasis Infobyte** Data Science Internship · `#oasisinfobyte`

</div>
