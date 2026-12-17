import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

st.set_page_config(
    page_title="Heart Disease Cleveland - EDA & Prediksi",
    page_icon="❤️",
    layout="wide",
)

st.title("❤️ Prediksi Penyakit Jantung (Kaggle Cleveland Dataset)")
st.markdown(
    "Aplikasi end-to-end sederhana: **Exploratory Data Analysis (EDA)**, "
    "**Evaluasi Metrik Model**, dan **Simulasi Prediksi**."
)

@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "heart.csv")
    df = pd.read_csv(csv_path)

    if "condition" in df.columns and "target" not in df.columns:
        df = df.rename(columns={"condition": "target"})

    df["target"] = (df["target"] > 0).astype(int)
    df = df.dropna().reset_index(drop=True)
    return df

try:
    df = load_data()
except Exception as e:
    st.error(f"Gagal membaca heart.csv: {e}")
    st.stop()

tab1, tab2, tab3 = st.tabs([
    "📊 1. EDA Standar",
    "📈 2. Training & Metrik Model",
    "🩺 3. Simulasi Prediksi"
])

with tab1:
    st.subheader("Ringkasan Dataset Heart Disease (Kaggle)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Baris", df.shape[0])
    col2.metric("Jumlah Fitur", df.shape[1] - 1)
    col3.metric("Kasus Positif (Sakit = 1)", int(df["target"].sum()))
    col4.metric("Kasus Negatif (Sehat = 0)", int((df["target"] == 0).sum()))

    st.write("### 10 Data Teratas")
    st.dataframe(df.head(10), use_container_width=True)

    col_stat, col_info = st.columns([2, 1])
    with col_stat:
        st.write("### Statistik Deskriptif")
        st.dataframe(df.describe().T, use_container_width=True)

    with col_info:
        st.write("### Keterangan Singkat Kolom")
        st.markdown("""
        * **age**: Usia (tahun)
        * **sex**: 1 = Pria, 0 = Wanita
        * **cp**: Tipe nyeri dada (0–3)
        * **trestbps**: Tekanan darah istirahat (mm Hg)
        * **chol**: Kolesterol serum (mg/dl)
        * **fbs**: Gula darah puasa > 120 mg/dl (1 = Ya)
        * **restecg**: Hasil EKG istirahat (0–2)
        * **thalach**: Detak jantung maksimal
        * **exang**: Angina akibat olahraga (1 = Ya)
        * **oldpeak**: Depresi ST akibat olahraga
        * **slope**: Kemiringan segmen ST (0–2)
        * **ca**: Jumlah pembuluh darah utama (0–4)
        * **thal**: Thalassemia (0–3)
        * **target**: 1 = Sakit Jantung, 0 = Sehat
        """)

    st.divider()
    st.write("### Visualisasi Distribusi & Korelasi")
    viz_col1, viz_col2 = st.columns(2)

    with viz_col1:
        st.write("**Distribusi Target (0 = Sehat, 1 = Sakit)**")
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        sns.countplot(data=df, x="target", palette="Set2", ax=ax1)
        ax1.set_xlabel("Target")
        ax1.set_ylabel("Jumlah Pasien")
        st.pyplot(fig1)

    with viz_col2:
        st.write("**Distribusi Usia Berdasarkan Status Penyakit**")
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        sns.histplot(data=df, x="age", hue="target", kde=True, bins=15, palette="Set1", ax=ax2)
        ax2.set_xlabel("Usia")
        ax2.set_ylabel("Frekuensi")
        st.pyplot(fig2)

    st.write("**Heatmap Korelasi Antar Fitur**")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax3)
    st.pyplot(fig3)

with tab2:
    st.subheader("Konfigurasi & Evaluasi Model Klasifikasi")
    
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        model_choice = st.selectbox(
            "Pilih Algoritma",
            ["Logistic Regression", "Random Forest"]
        )
    with col_cfg2:
        test_size = st.slider("Rasio Data Uji (Test Size)", 0.15, 0.40, 0.20, 0.05)
    with col_cfg3:
        threshold = st.slider("Decision Threshold (Batas Probabilitas)", 0.10, 0.90, 0.50, 0.05)

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    if model_choice == "Logistic Regression":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42))
        ])
    else:
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42))
        ])

    clf.fit(X_train, y_train)
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.2%}")
    m3.metric("Recall (Sensitivitas)", f"{recall_score(y_test, y_pred, zero_division=0):.2%}")
    m4.metric("F1-Score", f"{f1_score(y_test, y_pred, zero_division=0):.2%}")
    m5.metric("ROC-AUC", f"{roc_auc_score(y_test, y_proba):.3f}")

    st.caption(
        "Catatan Medis: Menurunkan threshold akan meningkatkan **Recall** (meminimalkan pasien sakit yang lolos/False Negative)."
    )

    st.divider()
    eval_col1, eval_col2 = st.columns(2)

    with eval_col1:
        st.write("### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Prediksi Sehat (0)", "Prediksi Sakit (1)"],
            yticklabels=["Aktual Sehat (0)", "Aktual Sakit (1)"],
            ax=ax_cm
        )
        st.pyplot(fig_cm)

    with eval_col2:
        st.write("### Classification Report")
        report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report_dict).T, use_container_width=True)

with tab3:
    st.subheader("Simulasi Input Data Pasien")
    st.write(f"Menggunakan model aktif: **{model_choice}** (Threshold: **{threshold}**)")

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Usia (age)", 20, 100, 54)
            sex = st.selectbox("Jenis Kelamin (sex)", [1, 0], format_func=lambda x: "1 - Pria" if x == 1 else "0 - Wanita")
            cp = st.selectbox("Tipe Nyeri Dada (cp)", sorted(df["cp"].unique().tolist()))
            trestbps = st.number_input("Tekanan Darah Istirahat (trestbps)", 80, 220, 130)
            chol = st.number_input("Kolesterol (chol)", 100, 600, 246)
        with c2:
            fbs = st.selectbox("Gula Darah Puasa > 120 (fbs)", [0, 1], format_func=lambda x: "1 - Ya" if x == 1 else "0 - Tidak")
            restecg = st.selectbox("Hasil EKG Istirahat (restecg)", sorted(df["restecg"].unique().tolist()))
            thalach = st.number_input("Detak Jantung Maksimal (thalach)", 60, 220, 150)
            exang = st.selectbox("Angina Akibat Olahraga (exang)", [0, 1], format_func=lambda x: "1 - Ya" if x == 1 else "0 - Tidak")
        with c3:
            oldpeak = st.number_input("Depresi ST (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
            slope = st.selectbox("Kemiringan ST (slope)", sorted(df["slope"].unique().tolist()))
            ca = st.selectbox("Jumlah Pembuluh Utama (ca)", sorted(df["ca"].unique().tolist()))
            thal = st.selectbox("Thalassemia (thal)", sorted(df["thal"].unique().tolist()))

        submitted = st.form_submit_button("🔍 Prediksi Sekarang")

    if submitted:
        input_data = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
        }])

        prob_sakit = clf.predict_proba(input_data)[0][1]
        pred_kelas = int(prob_sakit >= threshold)

        st.divider()
        if pred_kelas == 1:
            st.error(f"⚠️ **Hasil: TERINDIKASI PENYAKIT JANTUNG** (Probabilitas: **{prob_sakit:.1%}**)")
        else:
            st.success(f"✅ **Hasil: RISIKO RENDAH / SEHAT** (Probabilitas Sakit: **{prob_sakit:.1%}**)")
        st.caption("Disclaimer: Aplikasi ini dibuat untuk tujuan edukasi/portofolio data science dan bukan pengganti diagnosis medis.")
