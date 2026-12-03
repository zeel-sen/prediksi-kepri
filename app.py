import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Iklim Kepulauan Riau", page_icon="🌦️", layout="wide")

PARAM = {
    "Suhu udara": ("suhu", "°C"),
    "Kelembapan udara": ("kelembapan", "%"),
    "Curah hujan": ("curah_hujan", "mm/bulan"),
}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


# ---------- data ----------
@st.cache_data
def muat_harian():
    return pd.read_csv("data.csv", parse_dates=["tanggal"])


@st.cache_data
def muat_bulanan():
    d = muat_harian().copy()
    d["bulan"] = d["tanggal"].dt.to_period("M").dt.to_timestamp()
    return (
        d.groupby(["stasiun", "bulan"])
        .agg(curah_hujan=("curah_hujan", "sum"), suhu=("suhu", "mean"), kelembapan=("kelembapan", "mean"))
        .reset_index()
    )


def deret(stasiun, kolom, sampai=None):
    m = muat_bulanan()
    y = m[m["stasiun"] == stasiun].set_index("bulan")[kolom].asfreq("MS")
    return y[:sampai] if sampai else y


# ---------- peramalan ----------
def ramal(y, h, kolom):
    """Suhu: Holt-Winters (tren linear + musiman). Lainnya: pola musiman + rentang persentil 10-90."""
    idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    if kolom == "suhu":
        fit = ExponentialSmoothing(
            y, trend="add", seasonal="add", seasonal_periods=12
        ).fit()
        tengah = fit.forecast(h).values
        sim = fit.simulate(h, repetitions=500, error="add", anchor="end", random_state=42)
        bawah, atas = np.percentile(np.asarray(sim), [10, 90], axis=1)
    else:
        grup = y.groupby(y.index.month)
        rata, p10, p90 = grup.mean(), grup.quantile(0.1), grup.quantile(0.9)
        tengah = np.array([rata[t.month] for t in idx])
        bawah = np.array([p10[t.month] for t in idx])
        atas = np.array([p90[t.month] for t in idx])
    return pd.DataFrame({"tanggal": idx, "ramalan": tengah, "bawah": bawah, "atas": atas})


@st.cache_data
def ramal_cache(stasiun, kolom, h):
    return ramal(deret(stasiun, kolom), h, kolom)


@st.cache_data
def uji_cache(stasiun, kolom):
    y = deret(stasiun, kolom)
    latih, uji = y[:"2019-12-01"], y["2020-01-01":]
    fc = ramal(latih, len(uji), kolom)
    fc["aktual"] = uji.values
    return fc


def grafik(hist, fc, satuan, aktual=None):
    zero = satuan == "mm/bulan"
    sumbu_y = alt.Y("nilai:Q", title=satuan, scale=alt.Scale(zero=zero))
    h = alt.Chart(hist).mark_line(color="#1f77b4").encode(x=alt.X("tanggal:T", title=""), y=sumbu_y)
    pita = alt.Chart(fc).mark_area(opacity=0.25, color="#ff7f0e").encode(
        x="tanggal:T", y=alt.Y("bawah:Q", scale=alt.Scale(zero=zero)), y2="atas:Q"
    )
    garis = alt.Chart(fc.rename(columns={"ramalan": "nilai"})).mark_line(color="#ff7f0e").encode(
        x="tanggal:T", y=alt.Y("nilai:Q", scale=alt.Scale(zero=zero))
    )
    lapis = [h, pita, garis]
    if aktual is not None:
        lapis.append(
            alt.Chart(aktual).mark_line(color="#2ca02c").encode(
                x="tanggal:T", y=alt.Y("nilai:Q", scale=alt.Scale(zero=zero))
            )
        )
    return alt.layer(*lapis).properties(height=380).interactive()


# ---------- sidebar ----------
st.sidebar.title("📌 Menu Navigasi")
halaman = st.sidebar.radio(
    "Pilih tampilan:",
    ["Dashboard Peramalan", "Pola Musim & Peluang Ekstrem", "Uji Validitas",
     "Prediksi Harian (dari Skripsi)", "Profil & Metode"],
)
daftar_stasiun = sorted(muat_harian()["stasiun"].unique())


# ---------- 1. Dashboard ----------
if halaman == "Dashboard Peramalan":
    st.title("📈 Peramalan Iklim Kepulauan Riau")
    st.caption("Data historis 1996–2025 (4 stasiun di Kepulauan Riau). Ramalan dimulai Januari 2026.")
    stasiun = st.sidebar.selectbox("Stasiun", daftar_stasiun)
    nama = st.sidebar.selectbox("Parameter iklim", list(PARAM))
    kolom, satuan = PARAM[nama]
    h = st.sidebar.slider("Horizon ramalan (tahun)", 1, 10, 5)
    mulai = st.sidebar.slider("Tampilkan historis mulai tahun", 1996, 2025, 1996)

    y = deret(stasiun, kolom)
    fc = ramal_cache(stasiun, kolom, h * 12)
    hist = y[str(mulai):].rename("nilai").reset_index().rename(columns={"bulan": "tanggal"})
    st.subheader(f"{nama} bulanan — {stasiun}")
    st.altair_chart(grafik(hist, fc, satuan), width="stretch")
    st.caption("Biru: data historis · Oranye: ramalan · Area oranye: rentang ketidakpastian (persentil 10–90).")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rata-rata historis 1996–2025", f"{y.mean():.1f} {satuan}")
    c2.metric("Ramalan 12 bulan pertama (rata-rata)", f"{fc['ramalan'][:12].mean():.1f} {satuan}")
    c3.metric(f"Ramalan tahun ke-{h} (rata-rata)", f"{fc['ramalan'][-12:].mean():.1f} {satuan}")

    if kolom == "suhu":
        st.info("Suhu diramal dengan Holt-Winters (tren + musiman). Makin jauh ke depan, rentang ketidakpastian makin lebar.")
    else:
        st.warning(
            f"{nama} diramal dari **pola musiman** 30 tahun. Setelah 1–2 tahun, garisnya akan tampak berulang "
            "setiap tahun. Itu batas data ini, bukan kesalahan. Fluktuasi antartahun (El Niño, IOD) tercermin di rentang oranye."
        )
    unduh = fc.rename(columns={"tanggal": "bulan", "bawah": "batas_bawah_P10", "atas": "batas_atas_P90"})
    st.download_button("📥 Download Data Ramalan (CSV)", unduh.to_csv(index=False).encode(),
                       f"ramalan_{kolom}_{stasiun}.csv", "text/csv")


# ---------- 2. Pola musim ----------
elif halaman == "Pola Musim & Peluang Ekstrem":
    st.title("🗓️ Pola Musim & Peluang Kejadian Ekstrem")
    stasiun = st.sidebar.selectbox("Stasiun", daftar_stasiun)
    b1, b2 = st.sidebar.select_slider("Periode (bulan)", options=BULAN, value=("Okt", "Des"))
    i1, i2 = BULAN.index(b1) + 1, BULAN.index(b2) + 1

    d = muat_harian()
    d = d[d["stasiun"] == stasiun].copy()
    d["bln"] = d["tanggal"].dt.month
    d["thn"] = d["tanggal"].dt.year
    total_bln = d.groupby(["thn", "bln"])["curah_hujan"].sum().groupby("bln").mean()
    peringkat = total_bln.rank(ascending=False)
    kat = peringkat.map(lambda r: "Puncak hujan" if r <= 4 else ("Peralihan" if r <= 8 else "Relatif kering"))
    tabel = pd.DataFrame({
        "Bulan": [BULAN[i - 1] for i in range(1, 13)],
        "Rata-rata hujan (mm/bulan)": total_bln.round(0).values,
        "Kategori": kat.values,
        "Hari kering (%)": (d.groupby("bln")["curah_hujan"].apply(lambda s: (s < 1).mean() * 100)).round(0).values,
        "Hari >100 mm (1996–2025)": d[d["curah_hujan"] > 100].groupby("bln").size().reindex(range(1, 13), fill_value=0).values,
    })
    sel = tabel.iloc[i1 - 1 : i2] if i1 <= i2 else pd.concat([tabel.iloc[i1 - 1 :], tabel.iloc[:i2]])

    st.subheader(f"{stasiun}: periode {b1} – {b2}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rata-rata hujan per bulan", f"{sel['Rata-rata hujan (mm/bulan)'].mean():.0f} mm")
    c2.metric("Rata-rata hari kering", f"{sel['Hari kering (%)'].mean():.0f} %")
    c3.metric("Hari >100 mm selama 30 tahun", int(sel["Hari >100 mm (1996–2025)"].sum()))

    warna = alt.Scale(domain=["Puncak hujan", "Peralihan", "Relatif kering"], range=["#1f77b4", "#aec7e8", "#ff7f0e"])
    bar = alt.Chart(tabel).mark_bar().encode(
        x=alt.X("Bulan:N", sort=BULAN), y="Rata-rata hujan (mm/bulan):Q",
        color=alt.Color("Kategori:N", scale=warna),
        opacity=alt.condition(alt.FieldOneOfPredicate("Bulan", list(sel["Bulan"])), alt.value(1), alt.value(0.3)),
    ).properties(height=330)
    st.altair_chart(bar, width="stretch")
    st.dataframe(sel, hide_index=True, width="stretch")
    st.caption(
        "Kategori ditentukan relatif per stasiun: 4 bulan terbasah = Puncak hujan, 4 bulan terkering = Relatif kering, "
        "sisanya Peralihan. Kepri hujan sepanjang tahun, jadi hampir tidak ada bulan berhujan <150 mm (ambang kemarau BMKG). "
        "Hari kering = curah hujan <1 mm. Hari >100 mm = kelas banjir pada skripsi."
    )


# ---------- 3. Uji validitas ----------
elif halaman == "Uji Validitas":
    st.title("✅ Uji Validitas Ramalan (2020–2025)")
    st.caption("Model dilatih hanya dengan data 1996–2019, lalu ramalannya dibandingkan dengan kenyataan 2020–2025.")
    stasiun = st.sidebar.selectbox("Stasiun", daftar_stasiun)
    nama = st.sidebar.selectbox("Parameter iklim", list(PARAM))
    kolom, satuan = PARAM[nama]

    fc = uji_cache(stasiun, kolom)
    sisa = fc["aktual"] - fc["ramalan"]
    rmse, mae, bias = np.sqrt((sisa**2).mean()), sisa.abs().mean(), sisa.mean()
    r = np.corrcoef(fc["aktual"], fc["ramalan"])[0, 1]
    dalam = ((fc["aktual"] >= fc["bawah"]) & (fc["aktual"] <= fc["atas"])).mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{rmse:.2f} {satuan}")
    c2.metric("MAE", f"{mae:.2f} {satuan}")
    c3.metric("Korelasi (r)", f"{r:.2f}")
    c4.metric("Aktual dalam rentang P10–P90", f"{dalam:.0f} %")

    hist = deret(stasiun, kolom, "2019-12-01").rename("nilai").reset_index().rename(columns={"bulan": "tanggal"})
    aktual = fc[["tanggal", "aktual"]].rename(columns={"aktual": "nilai"})
    st.altair_chart(grafik(hist[hist["tanggal"] >= "2010-01-01"], fc, satuan, aktual), width="stretch")
    st.caption("Biru: data latih · Oranye: ramalan · Hijau: kenyataan 2020–2025.")
    arah = "lebih rendah" if bias > 0 else "lebih tinggi"
    st.write(f"Rata-rata ramalan {abs(bias):.2f} {satuan} **{arah}** dari kenyataan (bias).")
    if kolom == "curah_hujan":
        st.warning("Periode 2020–2025 lebih basah dari rata-rata 30 tahun, jadi ramalan cenderung terlalu rendah. Korelasi rendah menunjukkan hujan bulanan sulit diramal hanya dari pola musiman.")
    elif kolom == "kelembapan":
        st.info("Kelembapan mengikuti pola musiman cukup baik. Tren jangka panjangnya tidak terlalu jelas.")
    else:
        st.info("Suhu paling bisa diramal karena pola musimnya kuat dan ada tren naik.")


# ---------- 4. Prediksi harian ----------
elif halaman == "Prediksi Harian (dari Skripsi)":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    FITUR = ["curah_hujan_h1", "suhu_h1", "kelembapan_h1"]
    NAMA = {0: "Kekeringan", 1: "Normal", 2: "Potensi Banjir"}

    @st.cache_data
    def data_h1():
        df = muat_harian().sort_values(["stasiun", "tanggal"]).reset_index(drop=True)
        g = df.groupby("stasiun")
        df["curah_hujan_h1"] = g["curah_hujan"].shift(1)
        df["suhu_h1"] = g["suhu"].shift(1)
        df["kelembapan_h1"] = g["kelembapan"].shift(1)
        return df

    @st.cache_resource
    def latih(df):
        tr = df[(~df["uji"]) & df[FITUR].notna().all(axis=1)]
        sc = StandardScaler().fit(tr[FITUR])
        rf = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight="balanced",
                                    random_state=42, n_jobs=-1).fit(sc.transform(tr[FITUR]), tr["label"])
        return rf, sc

    st.title("🌧️ Prediksi Harian Kondisi Hidrometeorologi")
    st.caption("Model skripsi: Random Forest + Class Weight (80:20), fitur kondisi hari sebelumnya (H-1).")
    df = data_h1()
    with st.spinner("Menyiapkan model (sekitar 10–30 detik saat pertama kali)..."):
        model, scaler = latih(df)

    stasiun = st.sidebar.selectbox("Stasiun", daftar_stasiun)
    d = df[df["stasiun"] == stasiun].set_index("tanggal").sort_index()
    tgl = pd.Timestamp(st.sidebar.date_input(
        "Tanggal yang diprediksi", value=pd.Timestamp("2025-12-31").date(),
        min_value=(d.index.min() + pd.Timedelta(days=1)).date(), max_value=d.index.max().date()))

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
    {2: st.error, 0: st.warning, 1: st.success}[pred](f"**{NAMA[pred]}**")
    st.bar_chart(pd.Series({NAMA[int(k)]: float(p) for k, p in zip(model.classes_, proba)}))
    aktual = int(baris["label"])
    st.write(f"Kondisi aktual: **{NAMA[aktual]}** ({baris.curah_hujan:.1f} mm) — "
             + ("✅ sesuai prediksi" if aktual == pred else "❌ berbeda dari prediksi"))
    st.caption("📌 Tanggal ini termasuk **data uji** (belum dilihat model)." if baris["uji"]
               else "⚠️ Tanggal ini termasuk **data latih**, jadi kecocokannya kurang bermakna.")
    st.info("Alat bantu pendukung keputusan. Recall kelas banjir pada model ini masih di bawah 50%, "
            "dan label banjir = curah hujan > 100 mm/hari.")


# ---------- 5. Profil & metode ----------
else:
    st.title("👤 Profil Peneliti & Metode")
    st.markdown(
        """
**Muhammad Afrizal**, Program Studi Pendidikan Fisika, FKIP, Universitas Sriwijaya.
Pembimbing: Dr. Melly Ariska.

Web ini adalah proyek pendamping skripsi *Analisis Komparatif Algoritma Machine Learning dalam Prediksi
Bencana Hidrometeorologi di Wilayah Kepulauan Riau*.

### Data
Data harian 1 Januari 1996 – 31 Desember 2025 dari empat stasiun (Hang Nadim, Raja Haji Fisabilillah, Dabo,
Raja Haji Abdullah): curah hujan, suhu udara rata-rata, dan kelembapan udara rata-rata (43.832 baris).
Data bulanan dihitung dari data harian (hujan = jumlah, suhu dan kelembapan = rata-rata).

### Metode
- **Peramalan suhu:** Holt-Winters aditif dengan tren linear (data menunjukkan pemanasan sekitar 0,3 °C per dekade) dan musiman 12 bulan. Rentang ketidakpastian dari 500 simulasi (persentil 10–90).
- **Peramalan kelembapan dan curah hujan:** rata-rata pola musiman per bulan, dengan rentang persentil 10–90 dari 30 tahun data. Pada pengujian 2020–2025, model yang lebih kompleks tidak lebih baik dari pola musiman untuk kedua parameter ini.
- **Kategori musim:** 4 bulan terbasah = puncak hujan, 4 bulan terkering = relatif kering, sisanya peralihan (relatif per stasiun).
- **Prediksi harian:** Random Forest + Class Weight pada fitur H-1, dari skripsi.

### Keterbatasan
- Ramalan jangka panjang untuk hujan dan kelembapan pada dasarnya mengulang pola musiman, bukan memprediksi anomali (El Niño, IOD) tahun tertentu.
- Curah hujan bulanan sulit diramal dari pola musiman saja (korelasi rendah pada uji 2020–2025).
- Label "banjir" = curah hujan >100 mm/hari, bukan data kejadian banjir yang sebenarnya.
- Recall kelas banjir pada prediksi harian masih di bawah 50%. Gunakan sebagai alat bantu keputusan, bukan satu-satunya dasar keputusan.
"""
    )
