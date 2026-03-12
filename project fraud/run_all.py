# ============================================
# KREDİ BATIK TAHMİNİ - ADABOOST PROJESİ
# ============================================
# Tüm projeyi tek komutla çalıştırır
# Kullanım: python run_all.py
# ============================================
# Burak Altıparmak - 210104004237
# CSE 454 - Data Mining - Assignment 2
# ============================================

print("="*60)
print("   KREDİ BATIK TAHMİNİ - ADABOOST PROJESİ")
print("   Burak Altıparmak - 210104004237")
print("="*60)

print("\n[1/5] Veri Hazırlama (Adım 1-7)...")
exec(open('step1_to_7_data_preparation.py', encoding='utf-8').read())

print("\n[2/5] AdaBoost Implementasyonu (Adım 8)...")
exec(open('step8_adaboost_implementation.py', encoding='utf-8').read())

print("\n[3/5] Algoritma Karşılaştırma (Adım 9)...")
exec(open('step9_algorithm_comparison.py', encoding='utf-8').read())

print("\n[4/5] Parametre Denemesi (Adım 10)...")
exec(open('step10_parameter_tuning.py', encoding='utf-8').read())

print("\n[5/5] Görselleştirme (Adım 11)...")
exec(open('step11_visualization.py', encoding='utf-8').read())

print("\n" + "="*60)
print("   🎉 TÜM PROJE BAŞARIYLA TAMAMLANDI!")
print("="*60)
print("""
Oluşturulan Grafikler:
   - grafik1_algoritma_karsilastirma.png
   - grafik2_confusion_matrix.png
   - grafik3_feature_importance.png
   - grafik4_target_dagilimi.png
   - grafik5_recall_karsilastirma.png
   - grafik6_parametre_denemesi.png
""")
