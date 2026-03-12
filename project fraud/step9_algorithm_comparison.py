# ============================================
# ADIM 9: ALGORİTMA KARŞILAŞTIRMA (Sklearn)
# ============================================
# Bu dosyayı main_step8_adaboost.py'den SONRA çalıştır!
# ============================================

import time
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

print("="*60)
print("ADIM 9: ALGORİTMA KARŞILAŞTIRMA")
print("="*60)

# Sklearn 0/1 etiket istiyor
y_train_sklearn = np.where(y_train_ada == -1, 0, 1)
y_test_sklearn = np.where(y_test_ada == -1, 0, 1)

results = []

# ------------------------------
# 1. KENDİ ADABOOST'UMUZ
# ------------------------------
print("\n[1/6] Kendi AdaBoost'umuz (Zaten eğitildi)...")

y_pred_my = np.where(model.predict(X_test_final) == -1, 0, 1)

results.append({
    'Algoritma': 'MyAdaBoost (Sıfırdan)',
    'Accuracy': accuracy_score(y_test_sklearn, y_pred_my),
    'Precision': precision_score(y_test_sklearn, y_pred_my),
    'Recall': recall_score(y_test_sklearn, y_pred_my),
    'F1-Score': f1_score(y_test_sklearn, y_pred_my),
    'ROC-AUC': roc_auc_score(y_test_sklearn, y_pred_my)
})
print("   ✅ Tamamlandı")

# ------------------------------
# 2. SKLEARN ADABOOST
# ------------------------------
print("\n[2/6] Sklearn AdaBoost eğitiliyor...")
start = time.time()

sk_ada = AdaBoostClassifier(n_estimators=50, random_state=42, algorithm='SAMME')
sk_ada.fit(X_train_final, y_train_sklearn)
y_pred_sk_ada = sk_ada.predict(X_test_final)

results.append({
    'Algoritma': 'AdaBoost (Sklearn)',
    'Accuracy': accuracy_score(y_test_sklearn, y_pred_sk_ada),
    'Precision': precision_score(y_test_sklearn, y_pred_sk_ada),
    'Recall': recall_score(y_test_sklearn, y_pred_sk_ada),
    'F1-Score': f1_score(y_test_sklearn, y_pred_sk_ada),
    'ROC-AUC': roc_auc_score(y_test_sklearn, y_pred_sk_ada)
})
print(f"   ✅ Tamamlandı ({time.time()-start:.2f} sn)")

# ------------------------------
# 3. RANDOM FOREST
# ------------------------------
print("\n[3/6] Random Forest eğitiliyor...")
start = time.time()

rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train_final, y_train_sklearn)
y_pred_rf = rf.predict(X_test_final)

results.append({
    'Algoritma': 'Random Forest',
    'Accuracy': accuracy_score(y_test_sklearn, y_pred_rf),
    'Precision': precision_score(y_test_sklearn, y_pred_rf),
    'Recall': recall_score(y_test_sklearn, y_pred_rf),
    'F1-Score': f1_score(y_test_sklearn, y_pred_rf),
    'ROC-AUC': roc_auc_score(y_test_sklearn, y_pred_rf)
})
print(f"   ✅ Tamamlandı ({time.time()-start:.2f} sn)")

# ------------------------------
# 4. GRADIENT BOOSTING
# ------------------------------
print("\n[4/6] Gradient Boosting eğitiliyor...")
start = time.time()

gb = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
gb.fit(X_train_final, y_train_sklearn)
y_pred_gb = gb.predict(X_test_final)

results.append({
    'Algoritma': 'Gradient Boosting',
    'Accuracy': accuracy_score(y_test_sklearn, y_pred_gb),
    'Precision': precision_score(y_test_sklearn, y_pred_gb),
    'Recall': recall_score(y_test_sklearn, y_pred_gb),
    'F1-Score': f1_score(y_test_sklearn, y_pred_gb),
    'ROC-AUC': roc_auc_score(y_test_sklearn, y_pred_gb)
})
print(f"   ✅ Tamamlandı ({time.time()-start:.2f} sn)")

# ------------------------------
# 5. LOGISTIC REGRESSION
# ------------------------------
print("\n[5/6] Logistic Regression eğitiliyor...")
start = time.time()

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_final, y_train_sklearn)
y_pred_lr = lr.predict(X_test_final)

results.append({
    'Algoritma': 'Logistic Regression',
    'Accuracy': accuracy_score(y_test_sklearn, y_pred_lr),
    'Precision': precision_score(y_test_sklearn, y_pred_lr),
    'Recall': recall_score(y_test_sklearn, y_pred_lr),
    'F1-Score': f1_score(y_test_sklearn, y_pred_lr),
    'ROC-AUC': roc_auc_score(y_test_sklearn, y_pred_lr)
})
print(f"   ✅ Tamamlandı ({time.time()-start:.2f} sn)")

# ------------------------------
# 6. DECISION TREE
# ------------------------------
print("\n[6/6] Decision Tree eğitiliyor...")
start = time.time()

dt = DecisionTreeClassifier(max_depth=10, random_state=42)
dt.fit(X_train_final, y_train_sklearn)
y_pred_dt = dt.predict(X_test_final)

results.append({
    'Algoritma': 'Decision Tree',
    'Accuracy': accuracy_score(y_test_sklearn, y_pred_dt),
    'Precision': precision_score(y_test_sklearn, y_pred_dt),
    'Recall': recall_score(y_test_sklearn, y_pred_dt),
    'F1-Score': f1_score(y_test_sklearn, y_pred_dt),
    'ROC-AUC': roc_auc_score(y_test_sklearn, y_pred_dt)
})
print(f"   ✅ Tamamlandı ({time.time()-start:.2f} sn)")

# ============================================
# SONUÇ TABLOSU
# ============================================

print("\n" + "="*60)
print("📊 KARŞILAŞTIRMA TABLOSU")
print("="*60)

results_df = pd.DataFrame(results)
results_df = results_df.set_index('Algoritma')

results_df_display = results_df.copy()
for col in results_df_display.columns:
    results_df_display[col] = results_df_display[col].apply(lambda x: f"{x*100:.2f}%")

print(results_df_display)

print("\n" + "-"*60)
print("🏆 EN İYİ SONUÇLAR:")
print("-"*60)
print(f"   📌 En Yüksek Accuracy:  {results_df['Accuracy'].idxmax()} ({results_df['Accuracy'].max()*100:.2f}%)")
print(f"   📌 En Yüksek Precision: {results_df['Precision'].idxmax()} ({results_df['Precision'].max()*100:.2f}%)")
print(f"   📌 En Yüksek Recall:    {results_df['Recall'].idxmax()} ({results_df['Recall'].max()*100:.2f}%)")
print(f"   📌 En Yüksek F1-Score:  {results_df['F1-Score'].idxmax()} ({results_df['F1-Score'].max()*100:.2f}%)")
print(f"   📌 En Yüksek ROC-AUC:   {results_df['ROC-AUC'].idxmax()} ({results_df['ROC-AUC'].max()*100:.2f}%)")

print("\n" + "="*60)
print("✅ ADIM 9 TAMAMLANDI!")
print("="*60)
