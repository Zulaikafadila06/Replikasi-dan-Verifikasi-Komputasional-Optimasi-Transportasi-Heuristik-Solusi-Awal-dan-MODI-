"""Jarak aktif, bahan bakar, CO2 sepanjang lintasan MODI; cocokkan dengan Tabel 15-16 makalah."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from heuristics import load_data, METHODS
from modi import modi

C, a, b = load_data("../data/transport_poland.csv")
dist_paper = {"NW":[11226,10241,9930,9787,9102,8454,8312,8442,8717,7498,7446,6875,7030],
              "MKW":[9218,9036,7778,7778,6559,6714,6597,7030],
              "MK":[9307,8503,7777,7194,7090,6597,7030],
              "VAM":[7030]}
co2_paper = {"NW":[4939.4,4506.0,4369.2,4306.3,4004.9,3719.8,3657.3,3714.5,3835.5,3299.1,3276.2,3025.0,3093.2],
             "MKW":[4055.9,3975.8,3422.3,3422.3,2886.0,2954.2,2902.7,3093.2],
             "MK":[4095.1,3741.3,3421.9,3165.4,3119.6,2902.7,3093.2],"VAM":[3093.2]}
fuel_paper = {"NW":[3143.3,2867.5,2780.4,2740.4,2548.6,2367.1,2327.4,2363.8,2440.8,2099.4,2084.9,1925.0,1968.4],
              "VAM":[1968.4]}
traj = {}
for name, f in METHODS.items():
    Xh = []; modi(C, f(C, a, b)[0], X_hist=Xh); traj[name] = Xh
act = lambda X: float(C[X > 1e-9].sum())     # jumlah c_ij pada rute aktif (tanpa bobot muatan)
print("Jarak aktif = jumlah c_ij pada rute yang dipakai. Perbandingan dengan Tabel 15:")
for name, Xh in traj.items():
    d = [act(X) for X in Xh]
    same = [int(x) == p for x, p in zip(d, dist_paper[name])]
    print(f"  {name:4s} kode : {[int(x) for x in d]}")
    print(f"       makalah: {dist_paper[name]}   cocok {sum(same)}/{len(dist_paper[name])} titik (panjang kode={len(d)})")
# Rasio tetap?
r = np.array([c/d for k in co2_paper for c, d in zip(co2_paper[k], dist_paper[k])])
print(f"\nCO2/jarak: min={r.min():.4f} maks={r.max():.4f} rata2={r.mean():.4f} kg/km")
rf = np.array([c/d for k in fuel_paper for c, d in zip(fuel_paper[k], dist_paper[k])])
print(f"BBM/jarak: min={rf.min():.4f} maks={rf.max():.4f} L/km;  CO2/BBM = {np.mean([c/f for k in fuel_paper for c,f in zip(co2_paper[k],fuel_paper[k])]):.4f} kg/L")
# CO2 di titik-titik kunci dengan rasio 0.44
d_nw0, d_mkw4 = dist_paper["NW"][0], dist_paper["MKW"][4]
print(f"\nCO2 NW awal = {0.44*d_nw0:.1f} kg; MKW iter-4 = {0.44*d_mkw4:.1f} kg; "
      f"selisih = {0.44*(d_nw0-d_mkw4):.1f} kg; penurunan = {100*(1-d_mkw4/d_nw0):.1f}%  (makalah: 2053,5 / 2053,3 / '58,0%')")
# Trade-off: biaya vs jarak sepanjang lintasan
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for name, Xh in traj.items():
    ax.plot([act(X) for X in Xh], [float((X*C).sum()) for X in Xh], "o-", ms=4, label=name)
ax.set(xlabel="Jarak aktif (km)", ylabel="Biaya total (muatan x km)", title="Trade-off biaya vs jarak sepanjang lintasan MODI")
ax.grid(alpha=.3); ax.legend(); plt.tight_layout(); plt.savefig("../results/biaya_vs_jarak.png", dpi=150)
# Titik terbaik tiap kriteria pada seluruh solusi yang dikunjungi
allp = [(n_, i, act(X), float((X*C).sum())) for n_, Xh in traj.items() for i, X in enumerate(Xh)]
print("\nJarak aktif terendah:", min(allp, key=lambda t: t[2]), "\nBiaya terendah      :", min(allp, key=lambda t: t[3]))
