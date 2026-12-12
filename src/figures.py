"""Figure 1-8 replikasi Szkutnik-Rogoz dkk. (Energies 2021, 14, 7010).
Hasil: ../results/figure1.png ... figure8.png
Angka diambil dari kode sendiri (heuristics.py + modi.py), 
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from heuristics import load_data, METHODS
from modi import modi

OUT = pathlib.Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
C, a, b = load_data()
m, n = C.shape
COL = {"NW": "red", "MKW": "orange", "MK": "green", "VAM": "deepskyblue"}
K_CO2, K_FUEL = 0.44, 0.28          # kg CO2/km dan L/km (terbukti dari Tabel 15-16)

# ---------- data lintasan ----------
traj = {}
for name, f in METHODS.items():
    Xh = []
    modi(C, f(C, a, b)[0], X_hist=Xh)
    traj[name] = Xh
cost = {k: [float((X * C).sum()) for X in v] for k, v in traj.items()}
dist = {k: [float(C[X > 1e-9].sum()) for X in v] for k, v in traj.items()}
Zopt = cost["VAM"][-1]
X_opt = traj["VAM"][-1]
labels = ["awal"] + [str(i) for i in range(1, 13)]


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("tersimpan:", OUT / name)


# =============== Figure 1: diagram alir ===============
def figure1():
    fig, ax = plt.subplots(figsize=(8, 10.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 21); ax.axis("off")
    X0 = 3.0                                   # kolom utama

    def box(x, y, w, h, text, fs=8):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, lw=1))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1))

    def line(xs, ys):
        ax.plot(xs, ys, color="k", lw=1)

    def group(y, h, color, label):
        ax.add_patch(Rectangle((0.3, y), 8.9, h, fill=False, ls="--", ec=color, lw=1.3))
        ax.text(9.4, y + h / 2, label, fontsize=8, va="center", color=color)

    group(14.6, 6.0, "green", "Asumsi\nmodel")
    group(7.0, 7.2, "red", "Implementasi\nmetode:\nNW, Row Min,\nLeast Cost,\nVAM")
    group(0.3, 6.4, "deepskyblue", "Prosedur\noptimasi\n(MODI)")

    # --- asumsi model ---
    box(X0, 19.9, 3.4, 1.0, "Masukkan matriks\nbiaya, supply, demand")
    box(X0, 18.1, 4.4, 1.0, "Total demand = total supply?")
    box(7.4, 18.1, 3.2, 1.2, "Tambah pemasok/penerima\ndummy (biaya 0)")
    arrow(X0, 19.4, X0, 18.6)
    arrow(X0 + 2.2, 18.1, 7.4 - 1.6, 18.1); ax.text(5.35, 18.3, "TIDAK", fontsize=7, ha="center")
    line([7.4, 7.4, X0], [17.5, 16.3, 16.3])
    arrow(X0, 17.6, X0, 13.1); ax.text(X0 + 0.15, 17.2, "YA", fontsize=7)

    # --- implementasi metode ---
    box(X0, 12.6, 4.4, 1.0, "Cari solusi basis layak awal")
    box(X0, 10.9, 4.6, 1.1, "Sel basis positif < m + n − 1\n(degenerate)?")
    box(X0, 9.2, 4.0, 1.0, "Terapkan perturbasi\n(tambah sel basis bernilai 0)")
    box(X0, 7.7, 3.2, 0.7, "Hitung fungsi tujuan Z")
    arrow(X0, 13.1 - 0.0, X0, 13.1)
    arrow(X0, 12.1, X0, 11.45)
    arrow(X0, 10.35, X0, 9.7); ax.text(X0 + 0.15, 10.0, "YA", fontsize=7)
    arrow(X0, 8.7, X0, 8.05)
    line([X0 + 2.3, 6.7, 6.7], [10.9, 10.9, 7.7]); arrow(6.7, 7.7, X0 + 1.6, 7.7)
    ax.text(5.9, 11.1, "TIDAK", fontsize=7)
    arrow(X0, 7.35, X0, 6.1)

    # --- optimasi ---
    box(X0, 5.7, 3.6, 0.8, "Hitung potensial u, v")
    box(X0, 4.6, 4.4, 0.8, "Hitung indikator d_ij = c_ij − u_i − v_j")
    box(X0, 3.3, 3.4, 0.9, "Semua d_ij ≥ 0 ?")
    box(2.0, 1.9, 2.8, 0.8, "Tentukan siklus")
    box(5.6, 1.9, 2.6, 0.8, "Solusi optimal")
    box(2.0, 0.85, 2.8, 0.7, "Solusi layak baru")
    arrow(X0, 5.3, X0, 5.0); arrow(X0, 4.2, X0, 3.75)
    arrow(X0 - 1.0, 3.0, 2.0, 2.3); ax.text(1.6, 2.85, "TIDAK", fontsize=7)
    arrow(X0 + 1.0, 3.0, 5.6, 2.3); ax.text(5.1, 2.85, "YA", fontsize=7)
    arrow(2.0, 1.5, 2.0, 1.2)
    line([0.6 + 0.2, 0.6, 0.6], [0.85, 0.85, 5.7]); line([0.6 + 0.2, 2.0 - 1.4], [0.85, 0.85])
    arrow(0.6, 5.7, X0 - 1.8, 5.7)
    ax.set_title("Figure 1. Diagram alir masalah transportasi", fontsize=10)
    save(fig, "figure1.png")


# =============== Figure 2: lokasi pemasok dan penerima ===============
# Garis batas Polandia: poligon KASAR (lon, lat) hanya sebagai ilustrasi.
POLAND = [(14.12, 53.93), (14.2, 52.9), (14.6, 52.6), (14.75, 51.8), (15.0, 51.0), (15.3, 50.85),
          (16.3, 50.65), (16.9, 50.2), (17.7, 50.3), (18.8, 49.95), (19.7, 49.2), (20.9, 49.3),
          (22.0, 49.2), (22.7, 49.05), (23.5, 50.4), (24.1, 50.85), (23.6, 51.6), (23.55, 52.5),
          (23.2, 52.9), (23.9, 53.9), (23.5, 54.2), (22.8, 54.4), (21.3, 54.35), (19.9, 54.4),
          (19.3, 54.35), (18.4, 54.8), (17.0, 54.6), (15.5, 54.2), (14.12, 53.93)]
CITY = {  # nama: (lon, lat)
    "P1": ("Złocieniec", 16.02, 53.53), "P2": ("Wesoła", 21.23, 52.25), "P3": ("Giżycko", 21.77, 54.04),
    "P4": ("Rzeszów", 22.0, 50.04), "P5": ("Kraków", 19.94, 50.06), "P6": ("Brzeg", 17.47, 50.86),
    "S1": ("Żagań", 15.32, 51.62), "S2": ("Bartoszyce", 20.81, 54.25), "S3": ("Gołdap", 22.31, 54.31),
    "S4": ("Białobrzegi", 20.95, 51.65), "S5": ("Tomaszów Maz.", 20.01, 51.53),
    "S6": ("Inowrocław", 18.26, 52.80), "S7": ("Nisko", 22.14, 50.52), "S8": ("Białystok", 23.17, 53.13)}


def figure2():
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.add_patch(Polygon(POLAND, closed=True, fc="#d9ead3", ec="#38761d", lw=1.2))
    for code, (nm, x, y) in CITY.items():
        c = "#4a90e2" if code[0] == "P" else "#e84a4a"
        ax.scatter(x, y, s=330, c=c, ec="k", zorder=3)
        ax.text(x, y, code, ha="center", va="center", fontsize=7, color="white", zorder=4, weight="bold")
        ax.text(x, y + 0.2, nm, ha="center", va="bottom", fontsize=7)
    ax.scatter([], [], c="#4a90e2", ec="k", label="Pemasok (P)")
    ax.scatter([], [], c="#e84a4a", ec="k", label="Penerima (S)")
    ax.legend(loc="lower left"); ax.set_aspect(1.6)
    ax.set_xlabel("Bujur"); ax.set_ylabel("Lintang")
    ax.set_title("Figure 2. Lokasi pemasok dan penerima di Polandia\n(batas negara kasar, hanya ilustrasi)", fontsize=10)
    save(fig, "figure2.png")


# =============== Figure 3 dan 4: jaringan ===============
def pos():
    p = {}
    for i in range(3): p[f"P{i+1}"] = (0.0, 6 - 3 * i)
    for i in range(3, 6): p[f"P{i+1}"] = (10.0, 6 - 3 * (i - 3))
    for j in range(8): p[f"S{j+1}"] = (5.0, 9.5 - 9.0 * j / 7)
    return p


def draw_nodes(ax, p):
    for k, (x, y) in p.items():
        ax.scatter(x, y, s=900, c="#4a90e2" if k[0] == "P" else "#e84a4a", ec="k", zorder=3)
        ax.text(x, y, k, ha="center", va="center", fontsize=9, zorder=4)


def figure3():
    fig, ax = plt.subplots(figsize=(7, 7.5)); p = pos()
    for i in range(m):
        for j in range(n):
            (x1, y1), (x2, y2) = p[f"P{i+1}"], p[f"S{j+1}"]
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                        arrowprops=dict(arrowstyle="-|>", lw=0.5, shrinkA=14, shrinkB=14))
    draw_nodes(ax, p); ax.axis("off")
    ax.set_title("Figure 3. Struktur jaringan masalah transportasi", fontsize=10)
    save(fig, "figure3.png")


def figure4():
    fig, ax = plt.subplots(figsize=(7, 7.5)); p = pos()
    for i in range(m):
        for j in range(n):
            q = X_opt[i, j]
            if q > 1e-9:
                (x1, y1), (x2, y2) = p[f"P{i+1}"], p[f"S{j+1}"]
                ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                            arrowprops=dict(arrowstyle="-|>", lw=1, shrinkA=14, shrinkB=14))
                t = 0.35
                ax.text(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, f"{int(q)}", fontsize=8,
                        bbox=dict(fc="white", ec="none", pad=0.5), zorder=5)
    draw_nodes(ax, p); ax.axis("off")
    ax.set_title(f"Figure 4. Solusi biaya terendah (Z = {Zopt:,.0f})", fontsize=10)
    save(fig, "figure4.png")


# =============== Figure 5: batang 3D biaya per perbaikan ===============
def figure5():
    fig = plt.figure(figsize=(9, 6)); ax = fig.add_subplot(111, projection="3d")
    order = ["VAM", "MK", "MKW", "NW"]
    for yi, name in enumerate(order):
        v = cost[name]
        ax.bar(range(len(v)), v, zs=yi, zdir="y", color=COL[name], alpha=0.9, width=0.7, label=name)
    ax.set_xticks(range(13)); ax.set_xticklabels(labels, fontsize=7, rotation=45)
    ax.set_yticks(range(4)); ax.set_yticklabels(order, fontsize=7)
    ax.set_xlabel("Perbaikan MODI"); ax.set_zlabel("Biaya transportasi")
    ax.legend(loc="upper right")
    ax.set_title("Figure 5. Biaya pada tiap perbaikan solusi", fontsize=10)
    save(fig, "figure5.png")


# =============== Figure 6: deviasi dari optimum ===============
def figure6():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, v in cost.items():
        dev = [100 * (z - Zopt) / Zopt for z in v]
        ax.plot(range(len(dev)), dev, "o-", color=COL[name], label=name, ms=4)
    ax.set_xticks(range(13)); ax.set_xticklabels(labels)
    ax.set_xlabel("Perbaikan MODI"); ax.set_ylabel("Deviasi dari biaya terendah (%)")
    ax.grid(alpha=.3); ax.legend()
    ax.set_title("Figure 6. Deviasi dari solusi optimal", fontsize=10)
    save(fig, "figure6.png")


# =============== Figure 7: jarak ===============
def figure7():
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, d in dist.items():
        ax.plot(range(len(d)), d, "o-", color=COL[name], label=name, ms=5)
        for x, y in enumerate(d): ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points",
                                              xytext=(0, 5), ha="center", fontsize=6)
    ax.set_xticks(range(13)); ax.set_xticklabels(labels)
    ax.set_xlabel("Perbaikan MODI"); ax.set_ylabel("Jarak aktif (km)")
    ax.grid(alpha=.3); ax.legend()
    ax.set_title("Figure 7. Jarak tempuh pada tiap solusi", fontsize=10)
    save(fig, "figure7.png")


# =============== Figure 8: radar CO2 ===============
def figure8():
    fig = plt.figure(figsize=(7, 7)); ax = fig.add_subplot(111, polar=True)
    ang = np.linspace(0, 2 * np.pi, 13, endpoint=False)
    for name, d in dist.items():
        co2 = np.full(13, np.nan); co2[:len(d)] = K_CO2 * np.array(d)
        ax.plot(ang, co2, "o-", color=COL[name], label=name, ms=4)
    ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 5500); ax.set_title("Figure 8. Emisi CO₂ (kg) pada tiap solusi", fontsize=10, pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    save(fig, "figure8.png")


if __name__ == "__main__":
    for f in (figure1, figure2, figure3, figure4, figure5, figure6, figure7, figure8):
        f()
