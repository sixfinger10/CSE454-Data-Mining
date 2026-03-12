# 📊 CSE454 — Data Mining | Gebze Technical University (Python, NumPy, Scikit-learn)

> 🇬🇧 **English** | 🇹🇷 **Türkçe** — scroll down for Turkish version

---

## 🇬🇧 ENGLISH

### 📌 About This Repository

Course assignments and term project for **CSE454 Data Mining** at Gebze Technical University. All core algorithms are implemented **from scratch** in Python — no high-level ML libraries for the core logic.

---

### 🚀 Technologies & Tools

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)

---

### 📂 Repository Structure

```
cse454-data-mining/
│
├── hw1/                          # Assignment 1
│   ├── DENEME.ipynb              # Random Forest + k-NN Anomaly Detection
│   ├── worms_2d.txt              # Worms dataset
│   ├── HW1_rapor.pdf             # Report
│   └── README.md                 # → See hw1/README.md
│
├── hw2/                          # Assignment 2
│   ├── main_notebook.ipynb       # AdaBoost from scratch
│   ├── application_data.csv      # Home Credit dataset (download separately)
│   ├── ProjectRapor.pdf          # Report
│   └── README.md                 # → See hw2/README.md
│
└── README.md                     # This file
```

---

### 📋 Assignments Overview

| Assignment | Algorithm | Dataset | Key Result |
|---|---|---|---|
| [HW1 — Q1](./hw1/) | Random Forest (from scratch) | Pima Indians Diabetes | 74.23% accuracy (5-Fold CV) |
| [HW1 — Q2](./hw1/) | k-NN Anomaly Detection (from scratch) | Worms 2D (105,600 pts) | 60 anomalies detected (3%) |
| [HW2](./hw2/) | AdaBoost + Decision Stumps (from scratch) | Home Credit Default Risk (307K rows) | **65.66% Recall** — beats Sklearn AdaBoost |

---

### 🧠 Algorithms Implemented From Scratch

| Algorithm | Key Components | Dataset Scale |
|---|---|---|
| **Random Forest** | `DecisionTree`, `Node`, Gini Impurity, Bootstrap Sampling, Majority Voting, k-Fold CV | 768 × 9 |
| **k-NN Anomaly Detection** | Euclidean distance matrix, k-th neighbor score, percentile threshold | 2,000 / 105,600 × 2 |
| **AdaBoost** | `DecisionStump`, `MyAdaBoost`, alpha calculation, sample weight update, weighted voting | 307,511 × 122 |

---

### 💬 Course Notes

- ❌ **Prohibited methods in this course:** k-means, k-NN (for classification), Apriori, deep learning
- ✅ **Custom implementations required** for all core algorithms
- ✅ Sklearn allowed only for preprocessing and benchmark comparison

---
---

## 🇹🇷 TÜRKÇE

### 📌 Bu Repo Hakkında

Gebze Teknik Üniversitesi **CSE454 Veri Madenciliği** dersi ödev ve projeleri. Tüm temel algoritmalar Python ile **sıfırdan** implement edilmiştir.

---

### 📂 Klasör Yapısı

```
cse454-data-mining/
│
├── hw1/                          # Ödev 1
│   ├── DENEME.ipynb              # Random Forest + k-NN Anomali Tespiti
│   ├── worms_2d.txt              # Worms veri seti
│   ├── HW1_rapor.pdf             # Rapor
│   └── README.md
│
├── hw2/                          # Ödev 2
│   ├── main_notebook.ipynb       # Sıfırdan AdaBoost
│   ├── application_data.csv      # Home Credit veri seti (ayrı indirin)
│   ├── ProjectRapor.pdf          # Rapor
│   └── README.md
│
└── README.md                     # Bu dosya
```

---

### 📋 Ödevler Özeti

| Ödev | Algoritma | Veri Seti | Sonuç |
|---|---|---|---|
| [HW1 — Q1](./hw1/) | Random Forest (sıfırdan) | Pima Indians Diyabet | %74.23 accuracy |
| [HW1 — Q2](./hw1/) | k-NN Anomali Tespiti (sıfırdan) | Worms 2D | 60 anomali |
| [HW2](./hw2/) | AdaBoost (sıfırdan) | Home Credit (307K satır) | **%65.66 Recall** |

---

### 🧠 Sıfırdan Uygulanan Algoritmalar

| Algoritma | Temel Bileşenler |
|---|---|
| **Random Forest** | `DecisionTree`, `Node`, Gini, Bootstrap, Çoğunluk Oylaması, k-Katlı CV |
| **k-NN Anomali Tespiti** | Öklid uzaklık matrisi, k. komşu skoru, yüzdelik eşik |
| **AdaBoost** | `DecisionStump`, `MyAdaBoost`, alpha hesabı, ağırlık güncelleme, ağırlıklı oylama |

---

## 📣 GitHub About & Topics

### ✏️ GitHub About metni (kopyala-yapıştır):
```
CSE454 Data Mining assignments — Random Forest, AdaBoost, k-NN Anomaly Detection implemented from scratch. Gebze Technical University.
```

### 🏷️ GitHub Topics etiketleri (kopyala-yapıştır):
```
data-mining  machine-learning  python  numpy  random-forest  adaboost  anomaly-detection  decision-tree  ensemble-learning  classification  imbalanced-data  jupyter-notebook  gebze-technical-university  cse454  from-scratch
```

---

*CSE454 Data Mining — Gebze Technical University / Gebze Teknik Üniversitesi*
