import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import streamlit as st
import os

# -----------------------------
# 1️⃣ Model Eğitimi
# -----------------------------
if not os.path.exists("model.pkl"):
    st.write("Model bulunamadı, eğitiliyor...")

    # CSV veri setini yükle
    df = pd.read_csv("Medicaldataset.csv", delimiter=",")
    print(df.head())  # ilk 5 satırı gör
    print(df.columns) # kolon isimlerini kontrol et
    print(df.shape)   # kaç satır var
    # 1. Result sütunundaki boşlukları NaN'e çevir
    df['Result'] = df['Result'].replace(r'^\s*$', pd.NA, regex=True)

    # 2. Result sütunundaki değerleri normalize et
    df['Result'] = df['Result'].str.strip().str.title()  # "positive" -> "Positive"

    # 3. Eksik hedef verilerini sil
    df = df.dropna(subset=['Result'])

    # 4. Target sütununu sayısala çevir
    df['target'] = df['Result'].map({'Positive': 1, 'Negative': 0})

    # Eğer tüm target NaN ise hata ver
    if df['target'].isna().all():
        st.error("❌ Veri kümesinde 'Positive' veya 'Negative' sonucu yok!")
        st.stop()

    # 5. Gender sütununu normalize et
    df['Gender'] = df['Gender'].astype(str).str.strip().str.title()
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

    # Gender'de NaN varsa doldur
    df['Gender'] = df['Gender'].fillna(0)

    # Özellikler ve hedef ayır
    X = df.drop(['Result', 'target'], axis=1)
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
    y = df['target']

    # Satır sayısını kontrol et
    if len(X) < 2:
        st.error(f"❌ Yeterli veri yok! Toplam {len(X)} satır var.")
        st.stop()

    # Train/Test böl
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
)

    # 9. Modeli oluştur ve eğit
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 10. Model ve sütun sırasını kaydet
    joblib.dump(model, "model.pkl")
    joblib.dump(X.columns.tolist(), "features.pkl")

    st.write("✅ Model başarıyla eğitildi ve kaydedildi.")

else:
    st.write("Model yüklendi.")
    model = joblib.load("model.pkl")
    feature_order = joblib.load("features.pkl")

# -----------------------------
# 2️⃣ Streamlit Arayüzü
# -----------------------------
st.title("Kalp Hastalığı Tahmini")

# Kullanıcıdan giriş al
age = st.number_input("Age", min_value=0, max_value=120, value=30)
gender = st.selectbox("Gender", ["Male", "Female"])
gender_val = 1 if gender == "Male" else 0
heart_rate = st.number_input("Heart Rate", min_value=0, max_value=200, value=70)
sys_bp = st.number_input("Systolic BP", min_value=0, max_value=300, value=120)
dia_bp = st.number_input("Diastolic BP", min_value=0, max_value=200, value=80)
blood_sugar = st.number_input("Blood Sugar", min_value=0, max_value=300, value=100)
ck_mb = st.number_input("CK-MB", min_value=0.0, max_value=100.0, value=5.0)
troponin = st.number_input("Troponin", min_value=0.0, max_value=100.0, value=0.1)

# Yeni veri dict formatında
new_data_dict = {
    "Age": age,
    "Gender": gender_val,
    "Heart rate": heart_rate,
    "Systolic blood pressure": sys_bp,
    "Diastolic blood pressure": dia_bp,
    "Blood sugar": blood_sugar,
    "CK-MB": ck_mb,
    "Troponin": troponin
}

if st.button("Tahmin Et"):
    # Özellik sırasını yükle
    if not os.path.exists("features.pkl"):
        st.error("Feature sırası bulunamadı! Lütfen modeli tekrar eğitin.")
    else:
        feature_order = joblib.load("features.pkl")

        # DataFrame'e çevir ve sütun sırasını koru
        new_df = pd.DataFrame([new_data_dict])[feature_order]

        # Tahmin yap
        prediction = model.predict(new_df)[0]
        if prediction == 1:
            st.success("🔴 Tahmin: Risk Var")
        else:
            st.success("🟢 Tahmin: Risk Yok")

