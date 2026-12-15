<div align="center">

# Email / SMS Spam Detection

**Binary text classification with an NLP preprocessing pipeline, TF-IDF features and linear classifiers**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.10-154F5B)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-2ea44f)

*Oasis Infobyte Data Science Internship (OIBSIP), Task 4*

</div>

---

## Table of contents

1. [Overview](#1-overview)
2. [Dataset](#2-dataset)
3. [Methodology](#3-methodology)
4. [Results](#4-results)
5. [Why recall matters for spam detection](#5-why-recall-matters-for-spam-detection)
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
| **Problem** | Automatically separate unsolicited messages (**spam**) from legitimate ones (**ham**). |
| **Task type** | Supervised learning, binary classification on an imbalanced dataset (12.6 % positive class) |
| **Approach** | Text normalisation, then TF-IDF on unigrams and bigrams, then a comparison of Multinomial Naive Bayes, Logistic Regression and a linear SVM |
| **Selected model** | **Logistic Regression** (`C = 10`, `class_weight="balanced"`) |
| **Performance (spam class)** | **Recall 0.947 · Precision 0.969 · F1 0.958 · Accuracy 0.989** |

**Key findings**

- All three models exceed 98 % accuracy, but accuracy alone hides real differences: Naive Bayes misses **12** spam messages, while logistic regression misses **7**.
- Logistic regression flags only **4 legitimate messages out of 904** as spam (false-positive rate 0.44 %).
- The strongest spam indicators are phone numbers, URLs, currency symbols and the words *txt*, *reply*, *claim* and *free*.

---

## 2. Dataset

| Property | Value |
|---|---|
| Name | SMS Spam Collection v.1 |
| Source | [UCI Machine Learning Repository #228](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida, Gómez Hidalgo & Yamakami, 2011) |
| License | CC BY 4.0 |
| Raw size | 5,574 messages in English |
| After de-duplication | **5,171** messages (403 exact duplicates removed) |
| Class distribution | ham 4,518 (**87.37 %**) · spam 653 (**12.63 %**) |
| Format | Tab-separated `label<TAB>message`, no header. Stored in `data/SMSSpamCollection.tsv`. |

**Why de-duplicate?** The duplicates are mostly identical promotional messages. If they were kept, a copy could land in both the training set and the test set, and the scores would be optimistically biased.

| Statistic (characters) | ham | spam |
|---|:---:|:---:|
| Mean length | 70.9 | 137.7 |
| Median length | 53 | 148 |

---

## 3. Methodology

```mermaid
flowchart LR
    A[Raw SMS] --> B[De-duplication]
    B --> C[Text preprocessing]
    C --> D[Stratified 80/20 split]
    D --> E[TF-IDF<br/>fit on train only]
    E --> F1[Multinomial NB]
    E --> F2[Logistic Regression]
    E --> F3[Linear SVM]
    F1 & F2 & F3 --> G[Evaluation<br/>Acc · P · R · F1 · CM]
```

### 3.1 Text preprocessing pipeline

| Step | Operation | Rationale |
|:---:|---|---|
| 1 | Remove the `&lt;#&gt;` artefact | It is a placeholder the dataset uses for anonymised numbers. |
| 2 | Lowercase | Makes "FREE" and "free" the same token. |
| 3 | Replace URLs with `url`, `£ $ €` with `moneysymbol`, and runs of 5+ digits with `phonenumber` | Keeps the strong spam patterns as a single token each instead of thousands of unique numbers. |
| 4 | Remove punctuation and remaining digits | Reduces noise. |
| 5 | Remove English stopwords (NLTK, 198 words) | Drops very common words that carry no signal. |
| 6 | Porter stemming | Merges inflected forms (*winning* and *wins* both become *win*). |

### 3.2 Feature extraction: TF-IDF

$$\text{tf-idf}(t, d) = \underbrace{\left(1 + \ln \text{tf}(t, d)\right)}_{\text{sublinear TF}} \times \underbrace{\left(\ln\frac{1 + N}{1 + \text{df}(t)} + 1\right)}_{\text{smoothed IDF}}$$

Here `N` is the number of training messages and `df(t)` is the number of messages that contain term `t`. Each message vector is then L2-normalised. A term gets a high weight when it is **frequent in the message** but **rare across the corpus**.

Configuration: `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)`, which gives **5,657 features**.

**Data-leakage control:** the vectoriser is fitted on the training split only. The test split is only transformed.

### 3.3 Models

| Model | Configuration | Rationale |
|---|---|---|
| Multinomial Naive Bayes | `alpha=0.1` | The industry-standard baseline for text classification |
| Logistic Regression | `C=10, class_weight="balanced", max_iter=2000` | Linear, calibrated and interpretable |
| Linear SVM | `LinearSVC(C=1.0, class_weight="balanced")` | A maximum-margin classifier that is strong on sparse, high-dimensional data |

`class_weight="balanced"` re-weights the training loss in inverse proportion to class frequency to compensate for the imbalance.

### 3.4 Evaluation protocol
- Stratified 80/20 split (4,136 / 1,035 messages), `random_state=42`
- Metrics computed with **spam as the positive class**: accuracy, precision, recall, F1, confusion matrix

---

## 4. Results

### 4.1 Model comparison (test set, n = 1,035)

| Rank | Model | Accuracy | Precision | Recall | F1 |
|:---:|---|:---:|:---:|:---:|:---:|
| 1 | **Logistic Regression** | **0.989** | 0.969 | **0.947** | **0.958** |
| 2 | Linear SVM | 0.989 | **0.976** | 0.939 | 0.957 |
| 3 | Multinomial Naive Bayes | 0.984 | 0.960 | 0.908 | 0.933 |

### 4.2 Confusion matrices

| Model | TN | FP | FN | TP |
|---|:---:|:---:|:---:|:---:|
| Logistic Regression | 900 | 4 | **7** | **124** |
| Linear SVM | 901 | **3** | 8 | 123 |
| Multinomial Naive Bayes | 899 | 5 | 12 | 119 |

*FP is a legitimate message flagged as spam. FN is a spam message that reached the inbox.*

![Confusion matrices](images/confusion_matrices.png)

### 4.3 Model selection rationale
Logistic regression and the linear SVM are practically tied on F1. **Logistic regression is selected because it has the highest recall**, which is the priority metric (see §5), and its extra false positive compared with the SVM is a small cost. It also outputs calibrated probabilities, so the decision threshold can be tuned in production.

### 4.4 Interpretability

| Most influential tokens (LR coefficients) | Word clouds (spam vs ham) |
|:---:|:---:|
| ![Top tokens](images/top_tokens.png) | ![Word clouds](images/wordclouds.png) |

| Class distribution | Message length by class |
|:---:|:---:|
| ![Class distribution](images/class_distribution.png) | ![Message length](images/message_length.png) |

---

## 5. Why recall matters for spam detection

**Recall (spam)** = TP / (TP + FN) is the share of real spam that the filter catches.

1. **Missed spam is a security risk.** A large share of SMS spam is phishing or premium-rate fraud. Every false negative exposes a user to a malicious link or number.
2. **Accuracy is misleading on imbalanced data.** A trivial "always ham" classifier reaches 87.4 % accuracy with a recall of 0. Recall measures exactly what that trivial baseline fails at.
3. **Precision cannot be ignored.** A false positive can hide an important legitimate message, such as a bank alert or a job offer. The goal is therefore to **maximise recall subject to very high precision**, and F1 summarises that balance.

---

## 6. Limitations and future work

- **Domain shift.** The corpus consists of SMS messages collected around 2011, mainly from the UK and Singapore. Performance on modern e-mail, with HTML, headers and attachments, is not guaranteed.
- **Single hold-out split.** Stratified k-fold CV would give confidence intervals on the metrics.
- **No hyperparameter search.** `GridSearchCV` over `C`, `alpha`, `ngram_range` and `min_df`, and tuning the decision threshold on the precision-recall curve, would likely improve recall further.
- **Representation.** Character n-grams handle obfuscations such as "fr33". Transformer embeddings (for example a DistilBERT fine-tune) could also be benchmarked.

---

## 7. Reproducibility

```bash
git clone https://github.com/MrArtemix/OIBSIP.git
cd OIBSIP
pip install -r requirements.txt
python -m nltk.downloader stopwords
jupyter notebook DataScience-Task4-EmailSpamDetection/Spam_Detection.ipynb
```

| Package | Tested version |
|---|---|
| Python | 3.13.5 |
| scikit-learn | 1.10.0 |
| pandas | 2.3.1 |
| NLTK | 3.10.4 |
| wordcloud | 1.9.6 |
| matplotlib / seaborn | 3.10.0 / 0.13.2 |

The dataset is included in the repository, so no account or download is needed. Every stochastic step uses `random_state=42`.

---

## 8. Repository structure

```
DataScience-Task4-EmailSpamDetection/
├── Spam_Detection.ipynb        # Full commented analysis
├── README.md
├── data/
│   └── SMSSpamCollection.tsv   # UCI SMS Spam Collection (CC BY 4.0)
└── images/
    ├── class_distribution.png
    ├── message_length.png
    ├── confusion_matrices.png
    ├── model_comparison.png
    ├── top_tokens.png
    └── wordclouds.png
```

---

## 9. Task requirements coverage

| Requirement (task brief) | Status | Notebook section |
|---|:---:|---|
| Download a suitable dataset | Done: UCI SMS Spam Collection | §1 |
| Class distribution (count and %) | Done | §1 |
| Preprocessing: lowercase, punctuation, stopwords, stemming | Done | §2 |
| TF-IDF features and markdown explanation | Done | §3 |
| Train/test split | Done | §4 |
| Multinomial NB and at least one alternative | Done (LR and SVM) | §5 |
| Accuracy, precision, recall, F1, confusion matrix | Done | §6 |
| Discussion: why recall matters | Done | §7 |
| (Bonus) Word clouds for spam and ham | Done | §8 |
| Clean, commented Jupyter notebook | Done | All |

---

## 10. References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* Proceedings of the 2011 ACM Symposium on Document Engineering (DocEng '11).
2. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*, ch. 6 (TF-IDF) and ch. 13 (Naive Bayes). Cambridge University Press.
3. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.
4. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python.* O'Reilly.

---

## 11. Author

| | |
|---|---|
| **Name** | Goudi Bernard Gnazou |
| **Role** | Data Science Intern, Oasis Infobyte |
| **Program** | Oasis Infobyte Skill Internship Program (OIBSIP), Data Science track |
| **Project** | Task 4: Email / SMS Spam Detection |
| **Email** | [bernard.gnazou01@gmail.com](mailto:bernard.gnazou01@gmail.com) |
| **GitHub** | [github.com/MrArtemix](https://github.com/MrArtemix) |

Feedback and suggestions are welcome: open an issue on this repository.

---

<div align="center">

Completed as part of the **Oasis Infobyte** Data Science Internship · `#oasisinfobyte`

</div>
