import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Prediksi Hidrometeorologi Kepri", page_icon="🌧️")

FITUR = ["curah_hujan_h1", "suhu_h1", "kelembapan_h1"]
NAMA = {0: "Kekeringan", 1: "Normal", 2: "Potensi Banjir"}


@st.cache_data
def muat_data():
    df = pd.read_csv("data.csv", parse_dates=["tanggal"])
    df = df.sort_values(["stasiun", "tanggal"]).reset_index(drop=True)
    g = df.groupby("stasiun")
    df["curah_hujan_h1"] = g["curah_hujan"].shift(1)
    df["suhu_h1"] = g["suhu"].shift(1)
    df["kelembapan_h1"] = g["kelembapan"].shift(1)
    return df


@st.cache_resource
def latih_model(df):
    tr = df[(~df["uji"]) & df[FITUR].notna().all(axis=1)]
    scaler = StandardScaler().fit(tr[FITUR])
    model = RandomForestClassifier(
        n_estimators=200, max_depth=20, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ).fit(scaler.transform(tr[FITUR]), tr["label"])
    return model, scaler


df = muat_data()
with st.spinner("Menyiapkan model (sekitar 10–30 detik saat pertama kali)..."):
    model, scaler = latih_model(df)

st.title("🌧️ Prediksi Kondisi Hidrometeorologi Kepulauan Riau")
st.caption("Random Forest + Class Weight (split 80:20) | fitur: kondisi hari sebelumnya (H-1)")

stasiun = st.sidebar.selectbox("Stasiun", sorted(df["stasiun"].unique()))
d = df[df["stasiun"] == stasiun].set_index("tanggal").sort_index()

tgl = st.sidebar.date_input(
    "Tanggal yang diprediksi",
    value=pd.Timestamp("2025-12-31").date(),
    min_value=(d.index.min() + pd.Timedelta(days=1)).date(),
    max_value=d.index.max().date(),
)
tgl = pd.Timestamp(tgl)

baris = d.loc[tgl]
X = pd.DataFrame([baris[FITUR].astype(float).values], columns=FITUR)
proba = model.predict_proba(scaler.transform(X))[0]
pred = int(model.classes_[proba.argmax()])

st.subheader(f"Data H-1 ({(tgl - pd.Timedelta(days=1)).date()}) di {stasiun}")
c1, c2, c3 = st.columns(3)
c1.metric("Curah hujan", f"{baris.curah_hujan_h1:.1f} mm")
c2.metric("Suhu", f"{baris.suhu_h1:.1f} °C")
c3.metric("Kelembapan", f"{baris.kelembapan_h1:.1f} %")

st.subheader(f"Prediksi untuk {tgl.date()}")
if pred == 2:
    st.error(f"**{NAMA[pred]}**")
elif pred == 0:
    st.warning(f"**{NAMA[pred]}**")
else:
    st.success(f"**{NAMA[pred]}**")

st.bar_chart(pd.Series({NAMA[int(k)]: float(p) for k, p in zip(model.classes_, proba)}))

aktual = int(baris["label"])
cocok = "✅ sesuai prediksi" if aktual == pred else "❌ berbeda dari prediksi"
st.write(f"Kondisi aktual: **{NAMA[aktual]}** ({baris.curah_hujan:.1f} mm) — {cocok}")
st.caption(
    "📌 Tanggal ini termasuk **data uji** (belum pernah dilihat model)."
    if baris["uji"]
    else "⚠️ Tanggal ini termasuk **data latih** (sudah pernah dilihat model), jadi kecocokannya kurang bermakna."
)
st.info(
    "Alat bantu pendukung keputusan. Deteksi kelas banjir pada model ini masih di bawah 50%, "
    "dan label banjir = curah hujan > 100 mm/hari."
)
