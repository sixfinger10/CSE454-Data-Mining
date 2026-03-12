# ============================================
# ADIM 10: PARAMETRE DENEMESİ (Hyperparameter Tuning)
# ============================================
# Bu dosyayı main_step9_comparison.py'den SONRA çalıştır!
# "Neden 50 stump?" sorusuna cevap veriyoruz
# ============================================

import numpy as np
import time
import pandas as pd
import matplotlib.pyplot as plt

print("="*60)
print("ADIM 10: PARAMETRE DENEMESİ")
print("="*60)

# Test edeceğimiz parametre değerleri
n_estimators_list = [10, 20, 30, 50, 70, 100]

param_results = []

print(f"\n🔬 Test edilecek n_estimators değerleri: {n_estimators_list}")
print("-"*60)

for n_est in n_estimators_list:
    print(f"\n🚀 n_estimators = {n_est} test ediliyor...")
    
    start_time = time.time()
    
    # Model oluştur ve eğit
    test_model = MyAdaBoost(n_estimators=n_est)
    test_model.fit(X_train_final, y_train_ada)
    
    # Tahmin yap
    y_pred_train = test_model.predict(X_train_final)
    y_pred_test = test_model.predict(X_test_final)
    
    # Metrikleri hesapla
    train_acc = np.mean(y_pred_train == y_train_ada)
    test_acc = np.mean(y_pred_test == y_test_ada)
    
    # Confusion matrix değerleri
    TP = np.sum((y_pred_test == 1) & (y_test_ada == 1))
    TN = np.sum((y_pred_test == -1) & (y_test_ada == -1))
    FP = np.sum((y_pred_test == 1) & (y_test_ada == -1))
    FN = np.sum((y_pred_test == -1) & (y_test_ada == 1))
    
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    elapsed = time.time() - start_time
    
    param_results.append({
        'n_estimators': n_est,
        'Train_Acc': train_acc,
        'Test_Acc': test_acc,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1,
        'Süre (sn)': elapsed
    })
    
    print(f"   ✅ Tamamlandı - Test Acc: {test_acc*100:.2f}%, Recall: {recall*100:.2f}%, Süre: {elapsed:.2f}sn")

# ============================================
# SONUÇ TABLOSU
# ============================================

print("\n" + "="*60)
print("📊 PARAMETRE DENEMESİ SONUÇLARI")
print("="*60)

param_df = pd.DataFrame(param_results)
param_df = param_df.set_index('n_estimators')

param_df_display = param_df.copy()
for col in ['Train_Acc', 'Test_Acc', 'Precision', 'Recall', 'F1_Score']:
    param_df_display[col] = param_df_display[col].apply(lambda x: f"{x*100:.2f}%")
param_df_display['Süre (sn)'] = param_df_display['Süre (sn)'].apply(lambda x: f"{x:.2f}")

print(param_df_display)

best_recall_idx = param_df['Recall'].idxmax()
best_f1_idx = param_df['F1_Score'].idxmax()
best_acc_idx = param_df['Test_Acc'].idxmax()

print("\n" + "-"*60)
print("🏆 EN İYİ PARAMETRELER:")
print("-"*60)
print(f"   📌 En Yüksek Test Accuracy: n_estimators = {best_acc_idx} ({param_df.loc[best_acc_idx, 'Test_Acc']*100:.2f}%)")
print(f"   📌 En Yüksek Recall:        n_estimators = {best_recall_idx} ({param_df.loc[best_recall_idx, 'Recall']*100:.2f}%)")
print(f"   📌 En Yüksek F1-Score:      n_estimators = {best_f1_idx} ({param_df.loc[best_f1_idx, 'F1_Score']*100:.2f}%)")

# ============================================
# GRAFİK
# ============================================

print("\n📊 Grafik oluşturuluyor...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Grafik 1: Performans
ax1 = axes[0]
ax1.plot(n_estimators_list, param_df['Test_Acc'].values * 100, 'b-o', label='Test Accuracy', linewidth=2, markersize=8)
ax1.plot(n_estimators_list, param_df['Recall'].values * 100, 'r-s', label='Recall', linewidth=2, markersize=8)
ax1.plot(n_estimators_list, param_df['F1_Score'].values * 100, 'g-^', label='F1-Score', linewidth=2, markersize=8)
ax1.set_xlabel('n_estimators (Stump Sayisi)', fontsize=12)
ax1.set_ylabel('Skor (%)', fontsize=12)
ax1.set_title('Parametre Etkisi: n_estimators vs Performans', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xticks(n_estimators_list)

# Grafik 2: Süre
ax2 = axes[1]
ax2.bar(n_estimators_list, param_df['Süre (sn)'].values, color='#9b59b6', edgecolor='black')
ax2.set_xlabel('n_estimators (Stump Sayisi)', fontsize=12)
ax2.set_ylabel('Egitim Suresi (saniye)', fontsize=12)
ax2.set_title('Parametre Etkisi: n_estimators vs Egitim Suresi', fontsize=14, fontweight='bold')
ax2.set_xticks(n_estimators_list)

plt.tight_layout()
plt.savefig('grafik6_parametre_denemesi.png', dpi=150)
plt.show()
print("   ✅ Kaydedildi: grafik6_parametre_denemesi.png")

print("\n" + "="*60)
print("✅ ADIM 10 TAMAMLANDI!")
print("="*60)
