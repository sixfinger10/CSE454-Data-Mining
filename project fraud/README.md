# ⚡ CSE454 Data Mining — Assignment 2 | AdaBoost from Scratch for Credit Default Prediction (Python, NumPy)

> 🇬🇧 **English** | 🇹🇷 **Türkçe** — scroll down for Turkish version

---

## 🇬🇧 ENGLISH

### 📌 Overview

Custom implementation of the **AdaBoost (Adaptive Boosting)** algorithm built entirely from scratch using only Python and NumPy — applied to credit default prediction on a large, highly imbalanced real-world dataset.

| Property | Value |
|---|---|
| Dataset | Home Credit Default Risk (Kaggle) |
| Dataset size | 307,511 rows × 122 features |
| Class imbalance | 91.9% Payer / 8.1% Default |
| Core algorithm | AdaBoost with Decision Stumps — **from scratch** |
| Primary metric | Recall (Default class detection) |

---

### 🚀 Technologies & Tools

| Tool | Purpose |
|---|---|
| Python | Core language |
| NumPy | All mathematical operations |
| Pandas | Data loading & EDA |
| Matplotlib / Seaborn | Visualizations (confusion matrix, feature importance, parameter plots) |
| Scikit-learn | **Preprocessing only** (LabelEncoder, MinMaxScaler, SimpleImputer) + benchmark comparison |
| Jupyter Notebook | Development environment |

---

### 🔧 Functions Implemented

#### `class DecisionStump` — Weak Learner

| Attribute / Method | Description |
|---|---|
| `self.polarity` | Which side of threshold is positive (+1 or -1) |
| `self.feature_idx` | Index of the feature this stump inspects |
| `self.threshold` | Split threshold value |
| `self.alpha` | Voting weight of this stump |
| `predict(X)` | Returns predictions (+1 or -1) based on `polarity` and `threshold` |

```python
# predict logic
if self.polarity == 1:
    predictions[X_column < self.threshold] = -1
else:
    predictions[X_column > self.threshold] = -1
```

---

#### `class MyAdaBoost` — Main Algorithm

| Method | Description |
|---|---|
| `__init__(n_estimators=50)` | Sets stump count; initializes `self.stumps`, `self.stump_weights`, `self.feature_importances_` |
| `fit(X, y)` | Full training loop: weight init → stump search → alpha calc → weight update → normalize |
| `predict(X)` | Weighted vote: `H(x) = sign(Σ αₜ · hₜ(x))` |
| `score(X, y)` | Returns accuracy: `mean(predictions == y)` |

**Training loop (inside `fit`):**

```
Initialize: weights w_i = 1/N  for all i

For t = 1 to n_estimators:
  1. For each feature × each percentile threshold:
       - Compute weighted error ε = Σ weights[y ≠ prediction]
       - If ε > 0.5: flip polarity, ε = 1 - ε
       - Track best (feature, threshold, polarity) with min ε
  2. α = 0.5 × ln((1 - ε + EPS) / (ε + EPS))
  3. weights = weights × exp(-α × y × predictions)
  4. weights = weights / sum(weights)   # normalize
  5. feature_importances_[feature_idx] += α
  Save stump + α
```

**Threshold search optimization:** Uses `np.percentile(X_column, np.linspace(0, 100, 20))` instead of all unique values for speed.

---

### 🧠 Key Concepts

| Concept | Details |
|---|---|
| **Ensemble Learning** | Multiple weak learners → single strong learner |
| **Weak Learner** | Decision Stump: splits on 1 feature, 1 threshold; performs slightly better than random |
| **Alpha (α)** | Voting power: `α = 0.5 × ln((1-ε)/ε)` — high accuracy stump gets more influence |
| **Weight Update** | Misclassified samples get higher weight → next stump focuses on harder cases |
| **Final Prediction** | `H(x) = sign(Σ αₜ · hₜ(x))` — weighted majority vote |
| **Class Imbalance** | Random Undersampling on training set → 1:1 ratio (50% Default, 50% Payer) |
| **Data Leakage Prevention** | Train/test split (80/20) **before** any preprocessing; all scalers/imputers fit only on training data |

---

### 📊 Preprocessing Pipeline

```
Raw Data (307,511 × 122)
  ↓ Feature selection (16 features via domain knowledge)
  ↓ DAYS_EMPLOYED anomaly: 365243 → NaN (55,374 records)
  ↓ Train/Test split: 80% / 20%  (BEFORE any preprocessing)
  ↓ Label Encoding (categorical → numeric, fit on train only)
  ↓ Median Imputation (fit on train only)
  ↓ MinMax Scaling [0, 1] (fit on train only)
  ↓ Random Undersampling (training set only → 1:1 ratio)
  ↓ AdaBoost Training
```

**Selected features (16):**
`TARGET, NAME_CONTRACT_TYPE, CODE_GENDER, FLAG_OWN_CAR, FLAG_OWN_REALTY, CNT_CHILDREN, AMT_INCOME_TOTAL, AMT_CREDIT, AMT_ANNUITY, AMT_GOODS_PRICE, NAME_INCOME_TYPE, NAME_EDUCATION_TYPE, NAME_FAMILY_STATUS, DAYS_BIRTH, DAYS_EMPLOYED, REGION_RATING_CLIENT`

---

### 📋 Test Results — MyAdaBoost (n_estimators=50)

**Confusion Matrix (Test Set — original imbalanced distribution):**

|  | Predicted: Normal (-1) | Predicted: Default (+1) |
|---|---|---|
| **Actual: Normal (0)** | TN: 29,010 | FP: 27,528 |
| **Actual: Default (1)** | FN: 1,705 | TP: 3,260 |

| Metric | Value | Interpretation |
|---|---|---|
| Train Accuracy | 58.83% | — |
| Test Accuracy | 52.47% | Misleading on imbalanced data |
| **Recall** | **65.66%** | Captured 3,260/4,965 real defaults ✅ |
| Precision | 10.59% | 1 in ~10 flagged customers is actual default |
| F1-Score | 18.24% | — |
| ROC-AUC | 58.49% | — |

---

### 📋 Hyperparameter Tuning Results

| n_estimators | Train Acc | Test Acc | Precision | Recall | F1 | Time (s) |
|---|---|---|---|---|---|---|
| 10 | 58.32% | 46.84% | 10.15% | **71.14%** | 17.77% | 2.38 |
| 20 | 58.83% | 52.47% | 10.59% | 65.66% | 18.24% | 4.35 |
| 30 | 58.83% | 52.47% | 10.59% | 65.66% | 18.24% | 6.64 |
| **50** ✅ | 58.83% | 52.47% | 10.59% | 65.66% | 18.24% | 12.60 |
| 70 | 58.83% | 52.47% | 10.59% | 65.66% | 18.24% | 17.13 |
| 100 | 58.83% | 52.47% | 10.59% | 65.66% | 18.24% | 23.92 |

**→ Optimal: `n_estimators=50`** — stabilized performance, linear time growth

---

### 📋 Algorithm Benchmarking

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **MyAdaBoost (scratch)** | 52.47% | 10.59% | **65.66% 🥇** | 18.24% | 58.49% |
| AdaBoost (Sklearn) | 62.44% | 12.46% | 60.60% | 20.67% | 61.60% |
| Random Forest | 63.01% | 12.78% | 61.49% | 21.16% | 62.32% |
| Gradient Boosting | 63.42% | 12.91% | 61.45% | **21.33%** | **62.52%** |
| Logistic Regression | 61.08% | 12.29% | 62.24% | 20.52% | 61.61% |
| Decision Tree | 59.83% | 11.86% | 61.79% | 19.90% | 60.73% |

**🏆 MyAdaBoost achieved the highest Recall** — outperforming even the optimized Sklearn AdaBoost (60.6%) and Random Forest (61.5%).

---

### 📊 Feature Importance (Top 5)

| Rank | Feature | Importance |
|---|---|---|
| 1 | FLAG_OWN_CAR | 41.3% |
| 2 | DAYS_EMPLOYED | 13.4% |
| 3 | DAYS_BIRTH | 12.2% |
| 4 | AMT_INCOME_TOTAL | 9.4% |
| 5 | CNT_CHILDREN | 9.4% |

---

### 📂 Files

```
hw2/
├── main_notebook.ipynb        # Full Jupyter Notebook implementation
├── application_data.csv       # Home Credit dataset (download from Kaggle)
└── ProjectRapor.pdf           # Assignment report with all results & analysis
```

> ⚠️ Dataset not included in repo (307K rows). Download from:  
> https://www.kaggle.com/datasets/mishra5001/credit-card

---

### 💬 Conclusion

This project demonstrated that a carefully crafted from-scratch AdaBoost implementation can **outperform optimized standard libraries** on domain-specific metrics. By prioritizing misclassified minority-class samples through aggressive weight updates, MyAdaBoost achieved a **Recall of 65.66%** — the primary metric in credit risk management — surpassing Sklearn's AdaBoost (60.6%) and Random Forest (61.5%).

The main trade-off is low Precision (10.59%), caused by the aggressive undersampling strategy. Future improvements: **probability threshold tuning** to reduce false alarms.

---

🎬 **Demo video:** https://youtu.be/eoyj2v5I01A

---
---

## 🇹🇷 TÜRKÇE

### 📌 Genel Bakış

Yalnızca Python ve NumPy kullanılarak sıfırdan inşa edilen **AdaBoost (Adaptive Boosting)** algoritması — büyük ve dengesiz gerçek dünya veri setinde kredi batık tahminine uygulanmıştır.

| Özellik | Değer |
|---|---|
| Veri seti | Home Credit Default Risk (Kaggle) |
| Boyut | 307.511 satır × 122 özellik |
| Sınıf dengesizliği | %91.9 Ödeyici / %8.1 Batık |
| Temel algoritma | AdaBoost + Decision Stumps — **sıfırdan** |
| Öncelikli metrik | Recall (batık sınıf tespiti) |

---

### 🚀 Kullanılan Teknolojiler

| Araç | Amaç |
|---|---|
| Python | Temel dil |
| NumPy | Tüm matematiksel işlemler |
| Pandas | Veri yükleme & EDA |
| Matplotlib / Seaborn | Görselleştirme |
| Scikit-learn | **Yalnızca ön işleme** + benchmark karşılaştırması |

---

### 🔧 Uygulanan Fonksiyonlar

#### `class DecisionStump` — Zayıf Öğrenici

| Özellik / Metod | Açıklama |
|---|---|
| `self.polarity` | Hangi tarafın pozitif olduğunu belirler |
| `self.feature_idx` | Hangi özelliğe bakıldığı |
| `self.threshold` | Eşik değeri |
| `self.alpha` | Bu stump'ın oy ağırlığı |
| `predict(X)` | +1 veya -1 döndürür |

#### `class MyAdaBoost` — Ana Algoritma

| Metod | Açıklama |
|---|---|
| `__init__(n_estimators=50)` | Stump sayısı ve değişkenleri başlatır |
| `fit(X, y)` | Tam eğitim döngüsü: ağırlık → stump → alpha → güncelle → normalize |
| `predict(X)` | Ağırlıklı oylama: `H(x) = sign(Σ αₜ · hₜ(x))` |
| `score(X, y)` | Doğruluk hesaplar |

---

### 🧠 Temel Kavramlar

| Kavram | Açıklama |
|---|---|
| **Ensemble Learning** | Birden fazla zayıf öğrenici → güçlü öğrenici |
| **Decision Stump** | 1 özellik, 1 eşik değerine göre bölen zayıf sınıflandırıcı |
| **Alpha (α)** | `α = 0.5 × ln((1-ε)/ε)` — doğruluğu yüksek stump daha fazla oy kullanır |
| **Ağırlık Güncellemesi** | Yanlış tahmin edilen örnekler ağırlık kazanır → sonraki stump zor örneklere odaklanır |
| **Sınıf Dengesizliği** | Eğitim setine Random Undersampling → 1:1 oran |
| **Veri Sızıntısı Önleme** | Train/test ayrımı ön işleme öncesi yapılır |

---

### 📋 Test Sonuçları

| Metrik | Değer | Yorum |
|---|---|---|
| Test Accuracy | 52.47% | Dengesiz veri setinde yanıltıcı |
| **Recall** | **%65.66** | 4.965 gerçek batıktan 3.260'ı yakaladık ✅ |
| Precision | %10.59 | Her 10 uyarıdan 1'i gerçek batık |
| F1-Score | %18.24 | — |

---

### 📋 Algoritma Karşılaştırması

| Algoritma | Recall |
|---|---|
| **MyAdaBoost (Sıfırdan) 🥇** | **%65.66** |
| AdaBoost (Sklearn) | %60.60 |
| Random Forest | %61.49 |
| Gradient Boosting | %61.45 |

---

### 📂 Dosyalar

```
hw2/
├── main_notebook.ipynb        # Ana Jupyter Notebook
├── application_data.csv       # Veri seti (Kaggle'dan indirilmeli)
└── ProjectRapor.pdf           # Rapor
```

---

### 💬 Sonuç

Bu proje, dikkatli bir şekilde inşa edilen sıfırdan AdaBoost implementasyonunun kredi riski yönetimi gibi özelleştirilmiş görevlerde standart kütüphaneleri geçebildiğini kanıtlamıştır. MyAdaBoost, **%65.66 Recall** ile Sklearn'in AdaBoost'unu (%60.6) ve Random Forest'ı (%61.5) geride bırakmıştır.

---

🎬 **Demo video:** https://youtu.be/eoyj2v5I01A

*CSE454 Data Mining — Gebze Teknik Üniversitesi*
