# ============================================
# ADIM 8: ADABOOST (SIFIRDAN IMPLEMENTASYON)
# ============================================
# Bu dosyayı main_step1_to_7.py'den SONRA çalıştır!
# ============================================

import numpy as np
import time

print("="*50)
print("ADIM 8: ADABOOST (SIFIRDAN IMPLEMENTASYON)")
print("="*50)

# ============================================
# DECISION STUMP (Zayıf Sınıflandırıcı)
# ============================================

class DecisionStump:
    """
    Tek seviyeli karar ağacı (Decision Stump)
    - Sadece bir özelliğe bakar
    - Sadece bir eşik değeri (threshold) kullanır
    - En basit sınıflandırıcı
    """
    def __init__(self):
        self.polarity = 1          # Eşiğin hangi tarafı pozitif?
        self.feature_idx = None    # Hangi özelliğe bakıyoruz?
        self.threshold = None      # Eşik değeri ne?
        self.alpha = None          # Bu stump'ın oy ağırlığı
    
    def predict(self, X):
        """Tahmin yap"""
        n_samples = X.shape[0]
        X_column = X[:, self.feature_idx]
        predictions = np.ones(n_samples)
        
        if self.polarity == 1:
            predictions[X_column < self.threshold] = -1
        else:
            predictions[X_column > self.threshold] = -1
        
        return predictions


# ============================================
# ADABOOST SINIFI
# ============================================

class MyAdaBoost:
    """
    AdaBoost Algoritması (Sıfırdan Implementasyon)
    
    Mantık:
    1. Tüm örneklere eşit ağırlık ver
    2. Zayıf sınıflandırıcı (stump) eğit
    3. Yanlış tahminlerin ağırlığını artır
    4. Tekrarla
    5. Tüm stump'ların ağırlıklı oyuyla karar ver
    """
    
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.stumps = []
        self.stump_weights = []
        self.feature_importances_ = None
    
    def fit(self, X, y):
        """Modeli eğit"""
        n_samples, n_features = X.shape
        
        # ADIM 1: Başlangıç ağırlıkları (hepsi eşit)
        weights = np.full(n_samples, 1 / n_samples)
        
        self.stumps = []
        self.stump_weights = []
        self.feature_importances_ = np.zeros(n_features)
        
        print(f"\n🚀 Eğitim Başlıyor ({self.n_estimators} stump)...")
        print("-" * 40)
        start_time = time.time()
        
        for t in range(self.n_estimators):
            stump = DecisionStump()
            min_error = float('inf')
            
            # ADIM 2: En iyi stump'ı bul
            for feature_i in range(n_features):
                X_column = X[:, feature_i]
                thresholds = np.percentile(X_column, np.linspace(0, 100, 20))
                
                for threshold in thresholds:
                    polarity = 1
                    predictions = np.ones(n_samples)
                    predictions[X_column < threshold] = -1
                    
                    # Ağırlıklı hata hesapla
                    error = np.sum(weights[y != predictions])
                    
                    if error > 0.5:
                        error = 1 - error
                        polarity = -1
                    
                    if error < min_error:
                        min_error = error
                        stump.polarity = polarity
                        stump.threshold = threshold
                        stump.feature_idx = feature_i
            
            # ADIM 3: Alpha hesapla
            EPS = 1e-10
            alpha = 0.5 * np.log((1 - min_error + EPS) / (min_error + EPS))
            stump.alpha = alpha
            
            # ADIM 4: Ağırlıkları güncelle
            predictions = stump.predict(X)
            weights = weights * np.exp(-alpha * y * predictions)
            weights = weights / np.sum(weights)
            
            # Feature importance güncelle
            self.feature_importances_[stump.feature_idx] += alpha
            
            self.stumps.append(stump)
            self.stump_weights.append(alpha)
            
            if (t + 1) % 10 == 0:
                print(f"   ✅ {t + 1}/{self.n_estimators} stump tamamlandı (hata: {min_error:.4f})")
        
        self.feature_importances_ = self.feature_importances_ / np.sum(self.feature_importances_)
        
        elapsed = time.time() - start_time
        print("-" * 40)
        print(f"✅ Eğitim Tamamlandı! Süre: {elapsed:.2f} saniye")
    
    def predict(self, X):
        """Tahmin yap"""
        stump_predictions = np.array([
            stump.alpha * stump.predict(X) for stump in self.stumps
        ])
        y_pred = np.sign(np.sum(stump_predictions, axis=0))
        return y_pred
    
    def score(self, X, y):
        """Accuracy hesapla"""
        predictions = self.predict(X)
        return np.mean(predictions == y)


# ============================================
# MODELİ EĞİT
# ============================================

print("\n📊 Veri Boyutları:")
print(f"   Train: {X_train_final.shape}")
print(f"   Test:  {X_test_final.shape}")

# Model oluştur (50 stump)
model = MyAdaBoost(n_estimators=50)

# Eğit
model.fit(X_train_final, y_train_ada)

# ============================================
# TAHMİN VE DEĞERLENDİRME
# ============================================

print("\n" + "="*50)
print("📈 MODEL DEĞERLENDİRME")
print("="*50)

y_train_pred = model.predict(X_train_final)
y_test_pred = model.predict(X_test_final)

train_acc = np.mean(y_train_pred == y_train_ada)
test_acc = np.mean(y_test_pred == y_test_ada)

print(f"\n🎯 Accuracy:")
print(f"   Train: {train_acc*100:.2f}%")
print(f"   Test:  {test_acc*100:.2f}%")

# Confusion Matrix
print(f"\n📊 Confusion Matrix (Test Seti):")
TP = np.sum((y_test_pred == 1) & (y_test_ada == 1))
TN = np.sum((y_test_pred == -1) & (y_test_ada == -1))
FP = np.sum((y_test_pred == 1) & (y_test_ada == -1))
FN = np.sum((y_test_pred == -1) & (y_test_ada == 1))

print(f"""
                 Tahmin
              -1      +1
Gerçek  -1   {TN:5d}   {FP:5d}   (Normal)
        +1   {FN:5d}   {TP:5d}   (Batık)
""")

# Metrikler
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"📊 Metrikler (Batık Sınıfı için):")
print(f"   Precision: {precision*100:.2f}%")
print(f"   Recall:    {recall*100:.2f}%")
print(f"   F1-Score:  {f1*100:.2f}%")

# Feature Importance
print(f"\n📊 Feature Importance (En Önemli 5 Özellik):")
importance_idx = np.argsort(model.feature_importances_)[::-1]
for i in range(min(5, len(feature_names))):
    idx = importance_idx[i]
    print(f"   {i+1}. {feature_names[idx]}: {model.feature_importances_[idx]*100:.1f}%")

print("\n" + "="*50)
print("✅ ADIM 8 TAMAMLANDI!")
print("="*50)
