# 🌲 CSE454 Data Mining — Assignment 1 | Random Forest & k-NN Anomaly Detection (Python, NumPy, Scikit-learn)

> 🇬🇧 **English** | 🇹🇷 **Türkçe** — scroll down for Turkish version

---

## 🇬🇧 ENGLISH

### 📌 Overview

Implementation of two core data mining algorithms **from scratch** using only Python and NumPy — no high-level ML libraries for the core logic.

| Question | Algorithm | Dataset |
|---|---|---|
| Q1 | Random Forest Classifier | Pima Indians Diabetes |
| Q2 | k-NN Distance-Based Anomaly Detection | Worms 2D |

---

### 🚀 Technologies & Tools

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.x | Core language |
| NumPy | Latest | Array operations, math |
| Pandas | Latest | Data loading & cleaning |
| Matplotlib | Latest | Visualization |
| Scikit-learn | Latest | Preprocessing only (LabelEncoder, etc.) |
| Jupyter Notebook | Latest | Development & screenshots |

---

### 🔧 Q1 — Random Forest: Functions Implemented

| Class / Function | Description |
|---|---|
| `class Node` | Decision tree node — stores `feature_index`, `threshold`, `left`, `right`, `value`; `is_leaf_node()` returns bool |
| `class DecisionTree` | CART-based binary classifier; params: `max_depth=10`, `min_samples_split=2`, `n_features=None` |
| `_calculate_gini(y)` | Gini Impurity: `1 - (p1² + (1-p1)²)` |
| `_split(X_column, threshold)` | Splits data into left (≤ threshold) and right (> threshold) index groups |
| `_information_gain(y, X_column, threshold)` | Measures reduction in Gini Impurity after a split |
| `_best_split(X, y, feat_idxs)` | Iterates randomly selected features × all unique thresholds → returns best `(feature_idx, threshold)` |
| `fit(X, y)` | Entry point; sets `n_features = sqrt(total)` then calls `_grow_tree` |
| `_grow_tree(X, y, depth=0)` | Recursively builds tree; checks depth/purity stopping criteria, applies random feature selection |
| `predict(X)` | Calls `_traverse_tree` per sample |
| `_traverse_tree(x, node)` | Recursive root→leaf traversal using learned thresholds |
| `class RandomForest` | Ensemble: `n_trees=10`, `max_depth=10`, `min_samples_split=2` |
| `fit(X, y)` | Bagging: bootstrap samples → train `n_trees` independent DecisionTrees |
| `_bootstrap_samples(X, y)` | Random sampling with replacement → unique training set per tree |
| `predict(X)` | Majority voting across all trees |
| `calculate_metrics(y_true, y_pred)` | Returns `accuracy`, `precision`, `recall` from confusion matrix components (TP, TN, FP, FN) |
| `k_fold_cross_validation(X, y, k=5, ...)` | 5-Fold CV: shuffles data, trains on k-1 folds, tests on held-out fold, reports mean ± std |

---

### 🧠 Q1 — Key Concepts

- **Bagging (Bootstrap Aggregating):** Each tree sees a different random subset → reduces variance
- **Random Feature Selection:** At each split, `√m` features are randomly selected → decorrelates trees
- **Majority Voting:** Final prediction = class with most votes across all trees
- **Formula:** `RandomForest = DecisionTrees + Bagging + Random Feature Selection`

---

### 📋 Q1 — Test Results (5-Fold Cross Validation)

Dataset: **Pima Indians Diabetes** (768 samples, 9 features)  
Model: `RandomForest(n_trees=10, max_depth=10)`

| Fold | Accuracy | Precision | Recall |
|---|---|---|---|
| Fold 1 | 0.7320 | 0.6296 | 0.6182 |
| Fold 2 | 0.7320 | 0.5789 | 0.4681 |
| Fold 3 | 0.7582 | 0.7805 | 0.5333 |
| Fold 4 | 0.7647 | 0.6341 | 0.5532 |
| Fold 5 | 0.7244 | 0.6905 | 0.4915 |
| **MEAN** | **74.23%** | **66.27%** | **53.29%** |
| **Std Dev** | ±0.0160 | ±0.0687 | ±0.0521 |

---

### 🔧 Q2 — k-NN Anomaly Detection: Functions Implemented

| Function | Description |
|---|---|
| `knn_anomaly_detection(X, k=10, threshold_percentile=97)` | Main detection function — computes Euclidean distances for all pairs, extracts k-th nearest neighbor distance as anomaly score |

**Algorithm steps inside `knn_anomaly_detection`:**
```
For each point p_i:
  1. distances[j] = Euclidean Distance(p_i, p_j) for all j
  2. sorted_distances = sort(distances)
  3. k_dist = sorted_distances[k]   # skip index 0 (self)
  4. anomaly_scores[i] = k_dist
threshold = np.percentile(anomaly_scores, 97)
anomaly_indices = np.where(anomaly_scores > threshold)
```

---

### 🧠 Q2 — Key Concepts

- **Core Idea:** Normal points exist in dense clusters; anomalies are isolated (high k-NN distance)
- **Low distance** → dense region → Normal
- **High distance** → isolated → Anomaly
- **Threshold:** 97th percentile (top 3% flagged as anomalies)
- **Time Complexity:** O(N²) — sampled 2,000 from 105,600 points for tractability

---

### 📋 Q2 — Test Results

Dataset: **Worms 2D** (105,600 points; sampled 2,000)  
Parameters: `k=10`, `threshold_percentile=97`

| Metric | Value |
|---|---|
| Threshold (k-dist) | 275.7983 |
| Anomalies detected | 60 points |
| Anomaly rate | 3.0% |
| Min score | 35.7351 |
| Max score | 1174.2447 |
| Mean score | 101.2311 |

---

### 📂 Files

```
hw1/
├── DENEME.ipynb           # Main Jupyter Notebook (full implementation)
├── application_data.csv   # Not used here (Assignment 2 dataset)
├── worms_2d.txt           # Worms dataset (place in same directory as notebook)
└── HW1_rapor.pdf          # Assignment report with handwritten answers + screenshots
```

---

### 💬 Conclusion

The Random Forest implementation achieved **74.23% accuracy** with 5-fold cross validation on the Pima Indians dataset. The k-NN anomaly detector successfully identified **60 anomalous points (3%)** from the Worms dataset using a percentile-based threshold, demonstrating that unsupervised distance-based methods work effectively on 2D spatial data with well-separated clusters.

**Time Complexity Summary:**
- Random Forest Training: O(k × m × n × log n) → ~230,000 ops for this dataset
- k-NN Anomaly Detection: O(N²) → 4,000,000 distance computations

---
---

## 🇹🇷 TÜRKÇE

### 📌 Genel Bakış

Python ve NumPy kullanılarak iki temel veri madenciliği algoritmasının **sıfırdan implementasyonu** — çekirdek algoritma için yüksek seviyeli ML kütüphanesi kullanılmamıştır.

| Soru | Algoritma | Veri Seti |
|---|---|---|
| Q1 | Random Forest Sınıflandırıcı | Pima Indians Diyabet |
| Q2 | k-NN Uzaklık Tabanlı Anomali Tespiti | Worms 2D |

---

### 🚀 Kullanılan Teknolojiler

| Araç | Amaç |
|---|---|
| Python | Temel dil |
| NumPy | Dizi işlemleri, matematik |
| Pandas | Veri yükleme & temizleme |
| Matplotlib | Görselleştirme |
| Scikit-learn | Yalnızca ön işleme (LabelEncoder vb.) |
| Jupyter Notebook | Geliştirme & ekran görüntüleri |

---

### 🔧 Q1 — Uygulanan Fonksiyonlar

| Sınıf / Fonksiyon | Açıklama |
|---|---|
| `class Node` | Karar ağacı düğümü — `feature_index`, `threshold`, `left`, `right`, `value` depolar |
| `class DecisionTree` | CART tabanlı ikili sınıflandırıcı |
| `_calculate_gini(y)` | Gini Saflıksızlığı hesaplar |
| `_split(X_column, threshold)` | Veriyi eşik değerine göre sol/sağ gruplara böler |
| `_information_gain(...)` | Bölünme sonrası Gini düşüşünü ölçer |
| `_best_split(X, y, feat_idxs)` | En iyi özellik+eşik kombinasyonunu bulur |
| `fit(X, y)` | Eğitim başlangıç noktası |
| `_grow_tree(X, y, depth=0)` | Ağacı özyinelemeli olarak inşa eder |
| `predict(X)` | Her örnek için `_traverse_tree` çağırır |
| `class RandomForest` | Ensemble: bootstrap + çoğunluk oylaması |
| `_bootstrap_samples(X, y)` | Yerine koyarak rastgele örnekleme |
| `calculate_metrics(y_true, y_pred)` | Accuracy, Precision, Recall döndürür |
| `k_fold_cross_validation(X, y, k=5)` | 5-Katlı çapraz doğrulama |

---

### 🧠 Q1 — Temel Kavramlar

- **Bagging:** Her ağaç farklı veri alt kümesi görür → varyansı azaltır
- **Rastgele Özellik Seçimi:** Her bölünmede `√m` özellik → ağaçları birbirinden bağımsız kılar
- **Çoğunluk Oylaması:** Final tahmin = en çok oy alan sınıf

---

### 📋 Q1 — Test Sonuçları (5-Katlı Çapraz Doğrulama)

| Metrik | Değer |
|---|---|
| Ortalama Accuracy | **%74.23** |
| Ortalama Precision | **%66.27** |
| Ortalama Recall | **%53.29** |

---

### 🔧 Q2 — Uygulanan Fonksiyonlar

| Fonksiyon | Açıklama |
|---|---|
| `knn_anomaly_detection(X, k=10, threshold_percentile=97)` | k-NN uzaklık tabanlı anomali tespiti — tüm çiftler için Öklid uzaklığı hesaplar, k. en yakın komşu uzaklığını anomali skoru olarak kullanır |

---

### 📋 Q2 — Test Sonuçları

| Metrik | Değer |
|---|---|
| Eşik değeri | 275.7983 |
| Tespit edilen anomali | 60 nokta |
| Anomali oranı | %3.0 |

---

### 💬 Sonuç

Random Forest implementasyonu 5-katlı çapraz doğrulamada **%74.23 doğruluk** elde etti. k-NN anomali dedektörü, yüzdelik tabanlı eşik ile Worms veri setinden **60 anomalik nokta (%3)** başarıyla tespit etti.

---

*CSE454 Data Mining — Gebze Technical University*
