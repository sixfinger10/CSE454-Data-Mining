# ============================================
# Credit Card Fraud Detection - ADABOOST PROJESİ
# ============================================
# ADIM 1-7: VERİ HAZIRLAMA
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# ADIM 1: VERİYİ YÜKLE VE GENEL BAKIŞ
# ============================================

print("="*50)
print("ADIM 1: VERİ YÜKLEME")
print("="*50)

# Veriyi oku
df = pd.read_csv('application_data.csv')

# Genel bilgi
print(f"\n Dataset Boyutu: {df.shape[0]} satır, {df.shape[1]} kolon")

# TARGET dağılımı
print(f"\n TARGET Dağılımı:")
print(df['TARGET'].value_counts())
print(f"\nDengesizlik Oranı: %{df['TARGET'].mean()*100:.2f} batık (default)")

# ============================================
# ADIM 2: FEATURE SELECTION (16 Kolon Seçimi)
# ============================================

print("\n" + "="*50)
print("ADIM 2: FEATURE SELECTION")
print("="*50)

# Domain bilgisine göre en anlamlı kolonları seçiyoruz
selected_features = [
    'TARGET',              # Hedef değişken (0: Ödedi, 1: Batık)
    'NAME_CONTRACT_TYPE',  # Kredi tipi (Cash/Revolving)
    'CODE_GENDER',         # Cinsiyet
    'FLAG_OWN_CAR',        # Araba sahibi mi?
    'FLAG_OWN_REALTY',     # Ev sahibi mi?
    'CNT_CHILDREN',        # Çocuk sayısı
    'AMT_INCOME_TOTAL',    # Toplam gelir
    'AMT_CREDIT',          # Kredi miktarı
    'AMT_ANNUITY',         # Yıllık ödeme
    'AMT_GOODS_PRICE',     # Alınan ürün fiyatı
    'NAME_INCOME_TYPE',    # Gelir tipi (Çalışan/Emekli/vs)
    'NAME_EDUCATION_TYPE', # Eğitim seviyesi
    'NAME_FAMILY_STATUS',  # Medeni durum
    'DAYS_BIRTH',          # Yaş (gün cinsinden, negatif)
    'DAYS_EMPLOYED',       # Çalışma süresi (gün cinsinden)
    'REGION_RATING_CLIENT' # Bölge puanı
]

df_selected = df[selected_features].copy()

print(f"\n✅ Seçilen kolon sayısı: {len(selected_features)}")
print(f"📋 Kolonlar: {selected_features}")
print(f"\n📊 Yeni Dataset Boyutu: {df_selected.shape}")

# ============================================
# ADIM 3: MISSING VALUE ANALİZİ
# ============================================

print("\n" + "="*50)
print("ADIM 3: MISSING VALUE ANALİZİ")
print("="*50)

missing_stats = pd.DataFrame({
    'Eksik Sayısı': df_selected.isnull().sum(),
    'Eksik Oranı (%)': (df_selected.isnull().sum() / len(df_selected) * 100).round(2)
})

missing_stats = missing_stats[missing_stats['Eksik Sayısı'] > 0].sort_values('Eksik Oranı (%)', ascending=False)

if len(missing_stats) > 0:
    print("\n⚠️ Eksik Değer İçeren Kolonlar:")
    print(missing_stats)
else:
    print("\n✅ Hiçbir kolonda eksik değer yok!")

# ============================================
# VERİ TİPLERİ ANALİZİ
# ============================================

print("\n" + "="*50)
print("VERİ TİPLERİ ANALİZİ")
print("="*50)

categorical_cols = df_selected.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df_selected.select_dtypes(include=['number']).columns.tolist()
numerical_cols.remove('TARGET')

print(f"\n📝 Kategorik Kolonlar ({len(categorical_cols)} adet):")
for col in categorical_cols:
    unique_vals = df_selected[col].nunique()
    print(f"   - {col}: {unique_vals} unique değer")

print(f"\n🔢 Numerik Kolonlar ({len(numerical_cols)} adet):")
for col in numerical_cols:
    print(f"   - {col}")

# ============================================
# OUTLIER TESPİTİ (DAYS_EMPLOYED)
# ============================================

print("\n" + "="*50)
print("OUTLIER TESPİTİ")
print("="*50)

days_employed_max = df_selected['DAYS_EMPLOYED'].max()
days_employed_anomaly_count = (df_selected['DAYS_EMPLOYED'] == 365243).sum()

print(f"\n🔍 DAYS_EMPLOYED Kolonunda:")
print(f"   - Maksimum değer: {days_employed_max}")
print(f"   - Anormal değer (365243) sayısı: {days_employed_anomaly_count}")
print(f"   - Bu değerler 'işsiz/emekli' anlamına geliyor, NaN yapılacak")

# ============================================
# ADIM 4: OUTLIER HANDLING (Düzeltme)
# ============================================

print("\n" + "="*50)
print("ADIM 4: OUTLIER HANDLING")
print("="*50)

df_selected['DAYS_EMPLOYED'] = df_selected['DAYS_EMPLOYED'].replace(365243, np.nan)

print(f"✅ DAYS_EMPLOYED'daki 55,374 anormal değer NaN yapıldı")
print(f"   Yeni NaN sayısı: {df_selected['DAYS_EMPLOYED'].isnull().sum()}")

# ============================================
# ADIM 5: TRAIN-TEST SPLIT
# ============================================

print("\n" + "="*50)
print("ADIM 5: TRAIN-TEST SPLIT")
print("="*50)

from sklearn.model_selection import train_test_split

X = df_selected.drop('TARGET', axis=1)
y = df_selected['TARGET']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

feature_names = X.columns.tolist()

print(f"✅ Veri başarıyla bölündü (Data Leakage önlendi)")
print(f"\n📊 Train Seti: {X_train.shape[0]} satır ({y_train.mean()*100:.2f}% batık)")
print(f"📊 Test Seti:  {X_test.shape[0]} satır ({y_test.mean()*100:.2f}% batık)")

# ============================================
# ADIM 6: PREPROCESSING
# ============================================

print("\n" + "="*50)
print("ADIM 6: PREPROCESSING")
print("="*50)

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer

# A) LABEL ENCODING
print("\n📝 A) Label Encoding (Kategorik → Sayı)")

cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    X_test[col] = X_test[col].astype(str).apply(
        lambda x: le.transform([x])[0] if x in le.classes_ else -1
    )
    label_encoders[col] = le
    print(f"   ✅ {col}: {len(le.classes_)} kategori → sayıya çevrildi")

# B) IMPUTATION
print("\n🔧 B) Imputation (Eksik Değer Doldurma)")

num_cols = X_train.select_dtypes(include=['number']).columns.tolist()
imputer = SimpleImputer(strategy='median')

X_train[num_cols] = imputer.fit_transform(X_train[num_cols])
X_test[num_cols] = imputer.transform(X_test[num_cols])

print(f"   ✅ {len(num_cols)} numerik kolon median ile dolduruldu")

# C) SCALING
print("\n📏 C) Scaling (MinMax 0-1)")

scaler = MinMaxScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print(f"   ✅ {len(num_cols)} numerik kolon 0-1 arasına ölçeklendi")

# ============================================
# ADIM 7: IMBALANCE HANDLING (Undersampling)
# ============================================

print("\n" + "="*50)
print("ADIM 7: IMBALANCE HANDLING (Undersampling)")
print("="*50)

print(f"\n📊 Mevcut Train Dağılımı:")
print(f"   - Normal (0): {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%)")
print(f"   - Batık (1):  {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")

train_df = X_train.copy()
train_df['TARGET'] = y_train.values

normal_train = train_df[train_df['TARGET'] == 0]
fraud_train = train_df[train_df['TARGET'] == 1]

normal_sampled = normal_train.sample(n=len(fraud_train), random_state=42)

balanced_train = pd.concat([fraud_train, normal_sampled])
balanced_train = balanced_train.sample(frac=1, random_state=42).reset_index(drop=True)

X_train_balanced = balanced_train.drop('TARGET', axis=1)
y_train_balanced = balanced_train['TARGET']

print(f"\n✅ Undersampling Uygulandı (Sadece Train'e!)")
print(f"\n📊 Yeni Train Dağılımı:")
print(f"   - Normal (0): {(y_train_balanced == 0).sum()}")
print(f"   - Batık (1):  {(y_train_balanced == 1).sum()}")
print(f"   - Oran: 1:1 ✅")

# Numpy array'e çevir
X_train_final = X_train_balanced.values
y_train_final = y_train_balanced.values
X_test_final = X_test.values
y_test_final = y_test.values

# AdaBoost için -1/+1 etiketleri
y_train_ada = np.where(y_train_final == 0, -1, 1)
y_test_ada = np.where(y_test_final == 0, -1, 1)

print(f"\n" + "="*50)
print("✅ ADIM 1-7 TAMAMLANDI!")
print("="*50)
print(f"""
📊 Özet:
   - Train: {X_train_final.shape[0]} satır × {X_train_final.shape[1]} özellik
   - Test:  {X_test_final.shape[0]} satır × {X_test_final.shape[1]} özellik
   - Etiketler: -1 (Normal), +1 (Batık)
""")
