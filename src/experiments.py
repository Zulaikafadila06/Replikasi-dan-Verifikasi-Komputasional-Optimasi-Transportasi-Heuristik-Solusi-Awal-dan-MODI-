"""Eksperimen: (1) konvergensi MODI dari 4 titik awal, (2) analisis sensitivitas."""
import numpy as np, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from heuristics import load_data, METHODS, total_cost
from modi import modi
from validate import solve_linprog

C, a, b = load_data("../data/transport_poland.csv")
m, n = C.shape

# ---------- 1. Konvergensi ----------
hist = {}
for name, f in METHODS.items():
    X0, _ = f(C, a, b)
    hist[name] = modi(C, X0)[4]
Zopt = hist["VAM"][-1]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, h in hist.items():
    ax[0].plot(range(len(h)), h, "o-", label=name, ms=4)
    ax[1].plot(range(len(h)), [100*(z-Zopt)/Zopt for z in h], "o-", label=name, ms=4)
ax[0].set(xlabel="Iterasi MODI (0 = solusi awal)", ylabel="Biaya total", title="Konvergensi biaya")
ax[1].set(xlabel="Iterasi MODI", ylabel="Deviasi dari optimum (%)", title="Deviasi relatif", yscale="symlog", yticks=[0,1,5,10,20,50])
ax[1].set_yticklabels(["0","1","5","10","20","50"])
for x in ax: x.grid(alpha=.3); x.legend()
plt.tight_layout(); plt.savefig("../results/konvergensi.png", dpi=150)
print("Konvergensi (deviasi awal % dari optimum, jumlah iterasi):")
for k, h in hist.items(): print(f"  {k:4s} awal={h[0]:.0f} dev={100*(h[0]-Zopt)/Zopt:5.1f}% iterasi={len(h)-1}")

# ---------- 2. Sensitivitas ----------
X, Z, u, v = solve_linprog(C, a, b)
D = C - u[:, None] - v[None, :]
def resolve(Cm, am=a, bm=b):
    Xn, Zn, _, _ = solve_linprog(Cm, am, bm); return Xn, Zn

# 2a. Shadow price: tambah 1 unit supply di P_i DAN 1 unit demand di S_j (agar tetap seimbang)
print("\nHarga bayangan u_i+v_j  (kenaikan biaya optimal jika +1 muatan dikirim P_i -> S_j), diverifikasi resolve:")
ok = True
for i, j in [(0,0),(2,2),(3,6),(1,7),(4,3)]:
    a2, b2 = a.copy(), b.copy(); a2[i] += 1; b2[j] += 1
    dz = resolve(C, a2, b2)[1] - Z
    ok &= abs(dz - (u[i]+v[j])) < 1e-6
    print(f"  P{i+1}->S{j+1}: u+v={u[i]+v[j]:.0f}  resolve={dz:.0f}  (c_ij={C[i,j]:.0f})")
print("  semua cocok:", ok)

# 2b. Rentang kestabilan c_ij (solusi optimal X tetap) -- analitik via siklus.
# d_ij = c_ij - u_i - v_j = (jumlah c pada sel '+' siklus) - (jumlah c pada sel '-').
# Ubah c_pq sebesar delta: d_ij berubah +delta bila (p,q) sel '+', -delta bila sel '-'.
from modi import find_cycle
basis = {(int(i), int(j)) for i, j in zip(*np.where(X > 1e-9))}
dec = {c: np.inf for c in basis}; inc = {c: np.inf for c in basis}
for i in range(m):
    for j in range(n):
        if (i, j) in basis: continue
        cyc = find_cycle(basis, (i, j), m, n)
        for k, c in enumerate(cyc[1:], start=1):
            if k % 2 == 0: dec[c] = min(dec[c], D[i, j])   # sel '+' : penurunan c dibatasi
            else:          inc[c] = min(inc[c], D[i, j])   # sel '-' : kenaikan c dibatasi
rows = []
for (i, j) in sorted(basis):
    rows.append((f"P{i+1}", f"S{j+1}", "basis", C[i,j], C[i,j]-dec[(i,j)], C[i,j]+inc[(i,j)]))
for i in range(m):
    for j in range(n):
        if (i, j) not in basis: rows.append((f"P{i+1}", f"S{j+1}", "non-basis", C[i,j], C[i,j]-D[i,j], np.inf))
with open("../results/rentang_biaya.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pemasok","penerima","status","c_ij","batas_bawah","batas_atas"]); w.writerows(rows)
print("\nRentang c_ij agar solusi optimal tidak berubah (13 sel basis):")
for r in rows:
    if r[2] == "basis": print(f"  {r[0]}->{r[1]}: c={r[3]:.0f}  rentang [{r[4]:.0f}, {r[5]:.0f}]")
nb = [r for r in rows if r[2]=="non-basis"]
print("Sel non-basis paling dekat masuk basis:")
for r in sorted(nb, key=lambda r: r[3]-r[4])[:5]:
    print(f"  {r[0]}->{r[1]}: c={r[3]:.0f}, batas bawah={r[4]:.0f}, selisih={r[3]-r[4]:.0f}")

# Verifikasi numerik batas analitik dengan resolve (tepat di dalam & tepat di luar batas)
def at(i, j, val): Cm = C.copy(); Cm[i, j] = val; return Cm
chk = True
for (i, j) in sorted(basis):
    for val, expect_same in [(C[i,j]+inc[(i,j)]-1, True), (C[i,j]-dec[(i,j)]+1, True)]:
        if np.isfinite(val): chk &= np.allclose(resolve(at(i,j,val))[0], X) == expect_same
    if np.isfinite(inc[(i,j)]): chk &= not np.allclose(resolve(at(i,j,C[i,j]+inc[(i,j)]+1))[0], X)
    if np.isfinite(dec[(i,j)]): chk &= not np.allclose(resolve(at(i,j,C[i,j]-dec[(i,j)]-1))[0], X)
print("Verifikasi batas rentang dengan resolve linprog:", chk)
