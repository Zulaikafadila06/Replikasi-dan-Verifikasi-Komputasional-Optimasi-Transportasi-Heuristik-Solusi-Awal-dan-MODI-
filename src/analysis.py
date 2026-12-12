"""Fungsi analisis yang dipakai dasbor (tanpa dependensi Streamlit, jadi bisa diuji)."""
import numpy as np
from heuristics import METHODS
from modi import modi, find_cycle
from validate import solve_linprog

def build_problem(C, a, b):
    """Seimbangkan masalah: tambah pemasok/penerima dummy (biaya 0) bila total tak sama."""
    C, a, b = np.array(C, float), np.array(a, float), np.array(b, float)
    note = ""
    if a.sum() > b.sum():
        C = np.hstack([C, np.zeros((C.shape[0], 1))]); b = np.r_[b, a.sum() - b.sum()]
        note = f"Supply > demand: ditambah penerima dummy dengan demand {b[-1]:.0f}."
    elif b.sum() > a.sum():
        C = np.vstack([C, np.zeros((1, C.shape[1]))]); a = np.r_[a, b.sum() - a.sum()]
        note = f"Demand > supply: ditambah pemasok dummy dengan supply {a[-1]:.0f}."
    return C, a, b, note

def run_all(C, a, b):
    """Jalankan 4 heuristik + MODI. Kembalikan dict per metode."""
    out = {}
    for name, f in METHODS.items():
        X0, steps = f(C, a, b)
        Xh = []
        X, u, v, D, hist = modi(C, X0, X_hist=Xh)
        out[name] = dict(X0=X0, X=X, u=u, v=v, D=D, hist=hist, Xh=Xh)
    return out

def active_distance(C, X):
    return float(C[X > 1e-9].sum())

def cost_ranges(C, X, D):
    """Rentang c_ij sehingga basis optimal tetap (analitik via siklus). Baris: (i,j,status,c,lo,hi)."""
    m, n = C.shape
    basis = {(int(i), int(j)) for i, j in zip(*np.where(X > 1e-9))}
    if len(basis) < m + n - 1:
        return None  # optimum degenerate: analisis rentang sederhana tidak berlaku
    dec = {c: np.inf for c in basis}; inc = {c: np.inf for c in basis}
    for i in range(m):
        for j in range(n):
            if (i, j) in basis: continue
            for k, c in enumerate(find_cycle(basis, (i, j), m, n)[1:], start=1):
                tgt = dec if k % 2 == 0 else inc
                tgt[c] = min(tgt[c], D[i, j])
    rows = [(i, j, "basis", C[i, j], C[i, j] - dec[(i, j)], C[i, j] + inc[(i, j)]) for i, j in sorted(basis)]
    rows += [(i, j, "non-basis", C[i, j], C[i, j] - D[i, j], np.inf)
             for i in range(m) for j in range(n) if (i, j) not in basis]
    return rows

def validate(C, a, b, X, Z):
    Xl, Zl, yu, yv = solve_linprog(C, a, b)
    return dict(Z_linprog=Zl, match_cost=abs(Zl - Z) < 1e-6, match_X=bool(np.allclose(X, Xl)), X_linprog=Xl)
