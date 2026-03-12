# ============================================
# ADIM 11: GÖRSELLEŞTİRME VE GRAFİKLER
# ============================================
# Bu dosyayı main_step10_parameter_tuning.py'den SONRA çalıştır!
# ============================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

print("="*60)
print("ADIM 11: GÖRSELLEŞTİRME")
print("="*60)

plt.rcParams['font.family'] = 'DejaVu Sans'

# ------------------------------
# GRAFİK 1: ALGORİTMA KARŞILAŞTIRMA
# ------------------------------
print("\n📊 Grafik 1: Algoritma Karşılaştırma...")

algorithms = ['MyAdaBoost\n(Sifirdan)', 'AdaBoost\n(Sklearn)', 'Random\nForest', 'Gradient\nBoosting', 'Logistic\nRegression', 'Decision\nTree']
accuracy = [52.47, 62.44, 63.01, 63.42, 61.08, 59.83]
recall = [65.66, 60.60, 61.49, 61.45, 62.24, 61.79]
f1_scores = [18.24, 20.67, 21.16, 21.33, 20.52, 19.90]

x = np.arange(len(algorithms))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width, accuracy, width, label='Accuracy (%)', color='#3498db')
bars2 = ax.bar(x, recall, width, label='Recall (%)', color='#e74c3c')
bars3 = ax.bar(x + width, f1_scores, width, label='F1-Score (%)', color='#2ecc71')

ax.set_xlabel('Algoritma', fontsize=12)
ax.set_ylabel('Skor (%)', fontsize=12)
ax.set_title('Algoritma Performans Karsilastirmasi', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms)
ax.legend()
ax.set_ylim(0, 80)

plt.tight_layout()
plt.savefig('grafik1_algoritma_karsilastirma.png', dpi=150)
plt.show()
print("   ✅ Kaydedildi: grafik1_algoritma_karsilastirma.png")

# ------------------------------
# GRAFİK 2: CONFUSION MATRIX
# ------------------------------
print("\n📊 Grafik 2: Confusion Matrix (MyAdaBoost)...")

cm = np.array([[29010, 27528],
               [1705, 3260]])

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Normal (0)', 'Batik (1)'],
            yticklabels=['Normal (0)', 'Batik (1)'],
            annot_kws={'size': 14})
ax.set_xlabel('Tahmin', fontsize=12)
ax.set_ylabel('Gercek', fontsize=12)
ax.set_title('Confusion Matrix - MyAdaBoost (Sifirdan)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('grafik2_confusion_matrix.png', dpi=150)
plt.show()
print("   ✅ Kaydedildi: grafik2_confusion_matrix.png")

# ------------------------------
# GRAFİK 3: FEATURE IMPORTANCE
# ------------------------------
print("\n📊 Grafik 3: Feature Importance...")

features = ['FLAG_OWN_CAR', 'DAYS_EMPLOYED', 'DAYS_BIRTH', 'AMT_INCOME_TOTAL', 'CNT_CHILDREN',
            'AMT_CREDIT', 'AMT_ANNUITY', 'NAME_INCOME_TYPE', 'REGION_RATING_CLIENT', 'AMT_GOODS_PRICE']
importance = [41.3, 13.4, 12.2, 9.4, 9.4, 5.2, 4.1, 2.8, 1.5, 0.7]

fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(features)))
bars = ax.barh(features[::-1], importance[::-1], color=colors)
ax.set_xlabel('Onem Skoru (%)', fontsize=12)
ax.set_title('Feature Importance - Kredi Batik Belirleyicileri', fontsize=14, fontweight='bold')

for bar, val in zip(bars, importance[::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
            f'{val}%', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('grafik3_feature_importance.png', dpi=150)
plt.show()
print("   ✅ Kaydedildi: grafik3_feature_importance.png")

# ------------------------------
# GRAFİK 4: TARGET DAĞILIMI
# ------------------------------
print("\n📊 Grafik 4: Target Dagilimi...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sizes_original = [91.9, 8.1]
labels = ['Normal (0)', 'Batik (1)']
colors_pie = ['#3498db', '#e74c3c']
explode = (0, 0.1)

axes[0].pie(sizes_original, explode=explode, labels=labels, colors=colors_pie,
            autopct='%1.1f%%', shadow=True, startangle=90)
axes[0].set_title('Orijinal Veri Dagilimi\n(Dengesiz)', fontsize=12, fontweight='bold')

sizes_balanced = [50, 50]
axes[1].pie(sizes_balanced, explode=explode, labels=labels, colors=colors_pie,
            autopct='%1.1f%%', shadow=True, startangle=90)
axes[1].set_title('Train Verisi (Undersampling)\n(Dengeli)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('grafik4_target_dagilimi.png', dpi=150)
plt.show()
print("   ✅ Kaydedildi: grafik4_target_dagilimi.png")

# ------------------------------
# GRAFİK 5: RECALL KARŞILAŞTIRMA
# ------------------------------
print("\n📊 Grafik 5: Recall Karsilastirma...")

fig, ax = plt.subplots(figsize=(10, 6))
colors_recall = ['#e74c3c' if r == max(recall) else '#95a5a6' for r in recall]
bars = ax.bar(algorithms, recall, color=colors_recall, edgecolor='black')

ax.set_xlabel('Algoritma', fontsize=12)
ax.set_ylabel('Recall (%)', fontsize=12)
ax.set_title('Recall Karsilastirma\n(Batiklari Yakalama Orani - Bankalar Icin Kritik)', 
             fontsize=14, fontweight='bold')
ax.set_ylim(0, 80)

for i, (bar, val) in enumerate(zip(bars, recall)):
    color = 'white' if val == max(recall) else 'black'
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 5,
            f'{val}%', ha='center', va='top', fontsize=11, fontweight='bold', color=color)

ax.annotate('EN YUKSEK!', xy=(0, recall[0]), xytext=(0.5, 75),
            fontsize=12, fontweight='bold', color='#e74c3c',
            arrowprops=dict(arrowstyle='->', color='#e74c3c'))

plt.tight_layout()
plt.savefig('grafik5_recall_karsilastirma.png', dpi=150)
plt.show()
print("   ✅ Kaydedildi: grafik5_recall_karsilastirma.png")

# ============================================
# ÖZET
# ============================================
print("\n" + "="*60)
print("📋 TÜM GRAFİKLER TAMAMLANDI!")
print("="*60)
print("""
Kaydedilen Dosyalar:
   1. grafik1_algoritma_karsilastirma.png
   2. grafik2_confusion_matrix.png
   3. grafik3_feature_importance.png
   4. grafik4_target_dagilimi.png
   5. grafik5_recall_karsilastirma.png
   6. grafik6_parametre_denemesi.png (Adım 10'dan)


""")

print("="*60)
print("✅ ADIM 11 TAMAMLANDI!")
print("="*60)

