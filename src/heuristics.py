"""Heuristik solusi awal masalah transportasi (NW, Row Minimum, Least Cost, VAM).
Notasi: C (m x n) baris = pemasok P_i, kolom = penerima S_j. a = supply, b = demand.
Setiap fungsi mengembalikan X (m x n) dan log langkah. Sel basis tanpa alokasi = 0.
"""
import csv
import pathlib
import numpy as np

DEFAULT_CSV = pathlib.Path(__file__).resolve().parent.parent / "data" / "transport_poland.csv"

def load_data(path=DEFAULT_CSV):
    rows = list(csv.reader(open(path)))
    body = rows[1:-1]
    C = np.array([[float(v) for v in r[1:9]] for r in body])
    a = np.array([float(r[9]) for r in body])
    b = np.array([float(v) for v in rows[-1][1:9]])
    assert a.sum() == b.sum(), "masalah tidak seimbang: tambahkan dummy"
    return C, a, b

def total_cost(X, C):
    return float((X * C).sum())

def n_basic(X):
    return int((X > 0).sum())

def northwest_corner(C, a, b):
    a, b = a.copy(), b.copy()
    X = np.zeros_like(C); i = j = 0; steps = 0
    while i < len(a) and j < len(b):
        q = min(a[i], b[j]); X[i, j] = q; a[i] -= q; b[j] -= q; steps += 1
        if a[i] == 0 and i < len(a) - 1: i += 1
        elif b[j] == 0: j += 1
        else: i += 1
    return X, steps

def row_minimum(C, a, b):
    """'Row' mengikuti makalah: baris = penerima S_j, diproses berurutan;
    untuk tiap penerima dipilih pemasok sisa dengan biaya terendah."""
    a, b = a.copy(), b.copy()
    X = np.zeros_like(C); steps = 0
    for j in range(len(b)):
        while b[j] > 0:
            cand = [i for i in range(len(a)) if a[i] > 0]
            i = min(cand, key=lambda k: C[k, j])
            q = min(a[i], b[j]); X[i, j] += q; a[i] -= q; b[j] -= q; steps += 1
    return X, steps

def least_cost(C, a, b):
    a, b = a.copy(), b.copy()
    X = np.zeros_like(C); steps = 0
    while b.sum() > 0:
        M = np.where((a[:, None] > 0) & (b[None, :] > 0), C, np.inf)
        # tie-break: urut baris penerima dulu (seperti makalah), lalu pemasok
        j, i = np.unravel_index(np.argmin(M.T), M.T.shape)
        q = min(a[i], b[j]); X[i, j] += q; a[i] -= q; b[j] -= q; steps += 1
    return X, steps

def vam(C, a, b):
    a, b = a.copy(), b.copy()
    X = np.zeros_like(C); steps = 0
    while b.sum() > 0:
        ri = [i for i in range(len(a)) if a[i] > 0]
        cj = [j for j in range(len(b)) if b[j] > 0]
        def pen(vals):
            v = sorted(vals)
            return (v[1] - v[0]) if len(v) > 1 else v[0]
        rp = {i: pen([C[i, j] for j in cj]) for i in ri}
        cp = {j: pen([C[i, j] for i in ri]) for j in cj}
        pmax = max(list(rp.values()) + list(cp.values()))
        best = None
        for i in ri:
            if rp[i] == pmax:
                for j in cj:
                    if best is None or C[i, j] < C[best]: best = (i, j)
        for j in cj:
            if cp[j] == pmax:
                for i in ri:
                    if best is None or C[i, j] < C[best]: best = (i, j)
        i, j = best
        q = min(a[i], b[j]); X[i, j] += q; a[i] -= q; b[j] -= q; steps += 1
    return X, steps

METHODS = {"NW": northwest_corner, "MKW": row_minimum, "MK": least_cost, "VAM": vam}

if __name__ == "__main__":
    C, a, b = load_data()
    target = {"NW": 165109, "MKW": 119478, "MK": 114888, "VAM": 102152}
    for name, f in METHODS.items():
        X, s = f(C, a, b)
        ok = "OK" if total_cost(X, C) == target[name] else "BEDA"
        print(f"{name:4s} biaya={total_cost(X,C):>9.0f} (makalah {target[name]}) basis={n_basic(X)} langkah={s} {ok}")
