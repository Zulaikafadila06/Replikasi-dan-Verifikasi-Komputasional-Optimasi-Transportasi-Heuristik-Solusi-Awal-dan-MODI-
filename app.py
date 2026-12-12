"""Dasbor Streamlit: Masalah Transportasi (replikasi Szkutnik-Rogoz dkk., Energies 2021, 14, 7010).
Jalankan:  streamlit run app.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import analysis as A

st.set_page_config(page_title="Solver Masalah Transportasi", layout="wide")
st.title("Solver Masalah Transportasi")
st.caption("NW, Row Minimum, Least Cost, VAM + metode potensial (MODI), diimplementasikan dari awal dan divalidasi dengan SciPy.")

# ---------------- Sidebar: data ----------------
st.sidebar.header("Data")
DEFAULT = pathlib.Path(__file__).parent / "data" / "transport_poland.csv"
up = st.sidebar.file_uploader("Unggah CSV (format sama dengan data/transport_poland.csv)", type="csv")
raw = pd.read_csv(up if up else DEFAULT, index_col=0)
st.sidebar.caption("Baris terakhir = demand, kolom terakhir = supply. Edit nilai di tabel utama bila perlu.")

edited = st.data_editor(raw, key="editor")
try:
    tab = edited.copy()
    a = tab["supply"].iloc[:-1].astype(float).values
    b = tab.iloc[-1, :-1].astype(float).values
    C = tab.iloc[:-1, :-1].astype(float).values
    if (C < 0).any() or (a < 0).any() or (b < 0).any(): raise ValueError("Nilai tidak boleh negatif.")
    C, a, b, note = A.build_problem(C, a, b)
except Exception as e:
    st.error(f"Data tidak valid: {e}"); st.stop()
if note: st.warning(note)
m, n = C.shape
sup_names = list(edited.index[:-1]) + (["Dummy"] if m > len(edited.index) - 1 else [])
dem_names = list(edited.columns[:-1]) + (["Dummy"] if n > len(edited.columns) - 1 else [])
fmt = lambda X: pd.DataFrame(X, index=sup_names, columns=dem_names)

res = A.run_all(C, a, b)
Zopt = res["VAM"]["hist"][-1]

tabs = st.tabs(["Ringkasan", "Iterasi MODI", "Konvergensi", "Validasi", "Sensitivitas", "Jarak & CO2"])

# ---------------- Ringkasan ----------------
with tabs[0]:
    st.subheader("Perbandingan solusi awal dan jumlah iterasi")
    st.dataframe(pd.DataFrame({
        "Biaya awal": {k: v["hist"][0] for k, v in res.items()},
        "Deviasi dari optimum (%)": {k: 100 * (v["hist"][0] - Zopt) / Zopt for k, v in res.items()},
        "Iterasi MODI": {k: len(v["hist"]) - 1 for k, v in res.items()},
        "Biaya optimal": {k: v["hist"][-1] for k, v in res.items()}}).round(2))
    st.subheader("Solusi optimal X")
    st.dataframe(fmt(res["VAM"]["X"]).astype(int))
    c1, c2, c3 = st.columns(3)
    c1.metric("Biaya optimal Z*", f"{Zopt:,.0f}")
    c2.metric("Rute aktif", int((res["VAM"]["X"] > 1e-9).sum()))
    c3.metric("Total supply = demand", f"{a.sum():,.0f}")

# ---------------- Iterasi MODI ----------------
with tabs[1]:
    meth = st.selectbox("Metode solusi awal", list(res.keys()), index=3)
    r = res[meth]; K = len(r["Xh"])
    it = st.slider("Iterasi MODI (0 = solusi awal)", 0, K - 1, 0) if K > 1 else 0
    X = r["Xh"][it]
    from modi import potentials, _complete_basis
    u, v = potentials(C, _complete_basis(X)); D = C - u[:, None] - v[None, :]
    st.write(f"**Biaya:** {r['hist'][it]:,.0f}   |   **Jarak aktif:** {A.active_distance(C, X):,.0f}   |   "
             f"**min d_ij:** {D.min():,.0f}  ({'optimal' if D.min() >= -1e-9 else 'belum optimal'})")
    l, rr = st.columns(2)
    l.write("Alokasi X"); l.dataframe(fmt(X).astype(int))
    rr.write("Indikator d_ij = c_ij - u_i - v_j (optimal jika semua >= 0)")
    rr.dataframe(fmt(D).astype(int).style.map(lambda z: "background-color:#f8d7da" if z < 0 else ""))
    st.write("Potensial u (pemasok):", dict(zip(sup_names, u.astype(int))), " v (penerima):", dict(zip(dem_names, v.astype(int))))

# ---------------- Konvergensi ----------------
with tabs[2]:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, v in res.items():
        ax[0].plot(v["hist"], "o-", ms=4, label=k)
        ax[1].plot([100 * (z - Zopt) / Zopt for z in v["hist"]], "o-", ms=4, label=k)
    ax[0].set(xlabel="Iterasi MODI", ylabel="Biaya total", title="Konvergensi biaya")
    ax[1].set(xlabel="Iterasi MODI", ylabel="Deviasi (%)", title="Deviasi dari optimum")
    for x in ax: x.grid(alpha=.3); x.legend()
    st.pyplot(fig)

# ---------------- Validasi ----------------
with tabs[3]:
    v_ = A.validate(C, a, b, res["VAM"]["X"], Zopt)
    st.write(f"Z MODI = **{Zopt:,.0f}**  |  Z `scipy.linprog` = **{v_['Z_linprog']:,.0f}**")
    if v_["match_cost"]:
        st.success("Biaya optimal cocok.")
    else:
        st.error("Biaya tidak cocok!")
    if v_["match_X"]:
        st.success("Matriks X identik dengan linprog (optimum unik).")
    else:
        st.info("X berbeda dengan linprog namun biaya sama: kemungkinan ada solusi optimal alternatif.")
    r = res["VAM"]; st.write(f"Strong duality: primal = {Zopt:,.0f}, dual = {a @ r['u'] + b @ r['v']:,.0f}")

# ---------------- Sensitivitas ----------------
with tabs[4]:
    st.subheader("Harga bayangan")
    i = st.selectbox("Pemasok", range(m), format_func=lambda x: sup_names[x])
    j = st.selectbox("Penerima", range(n), format_func=lambda x: dem_names[x])
    r = res["VAM"]
    st.write(f"Menambah 1 unit muatan {sup_names[i]} → {dem_names[j]} menaikkan biaya optimal sebesar **{r['u'][i] + r['v'][j]:,.0f}** "
             f"(biaya langsung c_ij = {C[i, j]:,.0f}). Berlaku selama basis optimal tidak berubah.")
    st.subheader("Rentang c_ij yang menjaga solusi optimal tetap")
    rows = A.cost_ranges(C, r["X"], r["D"])
    if rows is None:
        st.info("Solusi optimal degenerate; analisis rentang sederhana tidak ditampilkan.")
    else:
        df = pd.DataFrame(rows, columns=["i", "j", "status", "c_ij", "batas bawah", "batas atas"])
        df["Rute"] = [f"{sup_names[a_]} → {dem_names[b_]}" for a_, b_ in zip(df.i, df.j)]
        st.dataframe(df[["Rute", "status", "c_ij", "batas bawah", "batas atas"]])

# ---------------- Jarak & CO2 ----------------
with tabs[5]:
    st.write("Jarak aktif = jumlah c_ij pada rute yang dipakai. Asumsi makalah: c_ij adalah km, CO2 = k × jarak aktif.")
    k = st.number_input("Faktor emisi (kg CO2 per km)", 0.0, 10.0, 0.44, 0.01)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    allp = []
    for name, v in res.items():
        d = [A.active_distance(C, X) for X in v["Xh"]]; z = v["hist"]
        ax.plot(d, z, "o-", ms=4, label=name); allp += [(name, q, d[q], z[q]) for q in range(len(d))]
    ax.set(xlabel="Jarak aktif", ylabel="Biaya total"); ax.grid(alpha=.3); ax.legend(); st.pyplot(fig)
    bd = min(allp, key=lambda t: t[2]); bc = min(allp, key=lambda t: t[3])
    st.write(f"Jarak aktif terendah di antara solusi yang dikunjungi: **{bd[2]:,.0f}** ({bd[0]}, iterasi {bd[1]}, "
             f"biaya {bd[3]:,.0f}, CO2 ≈ {k * bd[2]:,.1f} kg). Biaya terendah: **{bc[3]:,.0f}** (jarak {bc[2]:,.0f}, CO2 ≈ {k * bc[2]:,.1f} kg).")
    st.caption("Catatan: ini bukan optimum jarak sebenarnya, hanya titik terbaik pada lintasan MODI.")
