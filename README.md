<div align="center">

# OIBSIP · Data Science Internship Portfolio

**Oasis Infobyte Skill Internship Program: Data Science track**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.10-154F5B)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Tasks](https://img.shields.io/badge/tasks%20completed-3%20%2F%203%20required-2ea44f)

</div>

---

## About

This repository contains my submissions for the **Oasis Infobyte Data Science Internship**. The track requires at least 3 of the 5 proposed tasks. Each project is self-contained in its own folder, named according to the program convention `[TrackName]-[Task]-[ProjectName]`, and includes:

- a **fully executed, commented Jupyter notebook**, readable directly on GitHub;
- a **detailed README**: problem statement, dataset, methodology, results, discussion, limitations and a map from the task brief to the notebook;
- the **dataset**, when it is not built into scikit-learn, so every project runs offline;
- the **exported figures**.

---

## Projects

| # | Project | Problem type | Best model | Headline result |
|:---:|---|---|---|---|
| 1 | [**Iris Flower Classification**](DataScience-Task1-IrisClassification/) | Multi-class classification | K-Nearest Neighbors | **96.0 %** 10-fold CV accuracy |
| 4 | [**Email / SMS Spam Detection**](DataScience-Task4-EmailSpamDetection/) | Binary NLP classification | Logistic Regression (TF-IDF) | **F1 0.958** · spam recall **94.7 %** |
| 5 | [**Sales Prediction**](DataScience-Task5-SalesPrediction/) | Regression | Polynomial Regression (deg 2) | **R² 0.987** · RMSE 0.64k units |

### Task 1: Iris Flower Classification
Compares Logistic Regression, KNN, a Decision Tree and a Random Forest on the Fisher Iris dataset. An ANOVA F-test and random forest importances show that the petal measurements carry almost all of the discriminative information. Models are selected with stratified 10-fold cross-validation.
[Read the full report](DataScience-Task1-IrisClassification/README.md)

### Task 4: Email / SMS Spam Detection
A complete NLP pipeline (normalisation, placeholder tokens, stopword removal, stemming) followed by TF-IDF on unigrams and bigrams. Multinomial Naive Bayes, Logistic Regression and a linear SVM are compared on the UCI SMS Spam Collection. The evaluation focuses on recall and precision for the minority class.
[Read the full report](DataScience-Task4-EmailSpamDetection/README.md)

### Task 5: Sales Prediction
Models sales from TV, radio and newspaper budgets. A degree-2 polynomial model captures the TV × Radio synergy, removes the systematic residual pattern of the linear baseline, and cuts the RMSE by 64 %. Coefficients and feature importances show which channel drives sales.
[Read the full report](DataScience-Task5-SalesPrediction/README.md)

---

## Repository structure

```
OIBSIP/
├── README.md
├── requirements.txt
├── DataScience-Task1-IrisClassification/
│   ├── Iris_Classification.ipynb
│   ├── README.md
│   └── images/
├── DataScience-Task4-EmailSpamDetection/
│   ├── Spam_Detection.ipynb
│   ├── README.md
│   ├── data/
│   └── images/
└── DataScience-Task5-SalesPrediction/
    ├── Sales_Prediction.ipynb
    ├── README.md
    ├── data/
    └── images/
```

---

## Getting started

```bash
# 1. Clone the repository
git clone https://github.com/MrArtemix/OIBSIP.git
cd OIBSIP

# 2. (Recommended) create an isolated environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
python -m nltk.downloader stopwords   # required by Task 4

# 4. Launch Jupyter
jupyter notebook
```

All notebooks were executed end to end with **Python 3.13.5**, **scikit-learn 1.10.0**, **pandas 2.3.1** and **NumPy 1.26.4**. Every random process is seeded (`random_state=42`), so the results are fully reproducible.

---

## Methodological standards applied across projects

- **No data leakage.** Scalers and TF-IDF vectorisers are fitted on the training data only, through scikit-learn `Pipeline`s or an explicit fit/transform order.
- **Robust model selection.** Hold-out results are cross-checked with k-fold cross-validation and reported as mean ± standard deviation.
- **Metrics suited to each problem.** Precision, recall and F1 on the minority class for imbalanced classification, and MAE, RMSE and R² with residual diagnostics for regression.
- **Interpretation, not just scores.** Every project explains which features drive the predictions and states its limitations.

---

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `NLTK` · `matplotlib` · `seaborn` · `wordcloud` · `Jupyter Notebook`

## Author

| | |
|---|---|
| **Name** | Goudi Bernard Gnazou |
| **Role** | Data Science Intern, Oasis Infobyte |
| **Program** | Oasis Infobyte Skill Internship Program (OIBSIP), Data Science track |
| **Project** | Data Science track: Tasks 1, 4 and 5 |
| **Email** | [bernard.gnazou01@gmail.com](mailto:bernard.gnazou01@gmail.com) |
| **GitHub** | [github.com/MrArtemix](https://github.com/MrArtemix) |

Feedback and suggestions are welcome: open an issue on this repository.

---

<div align="center">

Completed as part of the **[Oasis Infobyte](https://www.oasisinfobyte.com)** Skill Internship Program

`#oasisinfobyte` `#datascience` `#machinelearning` `#python` `#internship`

</div>
