"""Metode potensial (MODI / u-v) untuk masalah transportasi, from scratch.
Konvensi standar: pada sel basis u_i + v_j = c_ij; indikator d_ij = c_ij - u_i - v_j.
Optimal jika semua d_ij >= 0. (Makalah memakai tanda berlawanan.)
"""
import numpy as np
from collections import deque

def _complete_basis(X):
    """Pastikan basis berisi m+n-1 sel tanpa siklus (perturbasi: tambah sel basis bernilai 0)."""
    m, n = X.shape
    parent = list(range(m + n))
    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]; p = parent[p]
        return p
    basis = set()
    for i, j in zip(*np.where(X > 0)):
        parent[find(i)] = find(m + j); basis.add((int(i), int(j)))
    for i in range(m):
        for j in range(n):
            if len(basis) == m + n - 1: return basis
            if (i, j) not in basis and find(i) != find(m + j):
                parent[find(i)] = find(m + j); basis.add((i, j))
    return basis

def potentials(C, basis):
    m, n = C.shape
    u = [None] * m; v = [None] * n; u[0] = 0.0
    changed = True
    while changed:
        changed = False
        for i, j in basis:
            if u[i] is not None and v[j] is None: v[j] = C[i, j] - u[i]; changed = True
            elif v[j] is not None and u[i] is None: u[i] = C[i, j] - v[j]; changed = True
    return np.array(u), np.array(v)

def find_cycle(basis, enter, m, n):
    """Cari siklus unik pada pohon basis + sel masuk. Kembalikan daftar sel bergantian (+,-,+,-...)."""
    adj = {}
    for i, j in basis:
        adj.setdefault(("r", i), []).append(("c", j))
        adj.setdefault(("c", j), []).append(("r", i))
    start, goal = ("r", enter[0]), ("c", enter[1])
    prev = {start: None}; q = deque([start])
    while q:
        x = q.popleft()
        if x == goal: break
        for y in adj.get(x, []):
            if y not in prev: prev[y] = x; q.append(y)
    path = []; x = goal
    while x is not None: path.append(x); x = prev[x]
    path.reverse()  # r_enter ... c_enter
    cells = [(path[k][1], path[k + 1][1]) if path[k][0] == "r" else (path[k + 1][1], path[k][1])
             for k in range(len(path) - 1)]
    return [enter] + cells[::-1]  # enter(+), lalu bergantian -, +, ...

def modi(C, X0, max_iter=1000, verbose=False, X_hist=None):
    m, n = C.shape
    X = X0.astype(float).copy()
    basis = _complete_basis(X)
    history = [float((X * C).sum())]
    if X_hist is not None: X_hist.append(X.copy())
    for it in range(max_iter):
        u, v = potentials(C, basis)
        D = C - u[:, None] - v[None, :]
        k = np.unravel_index(np.argmin(D), D.shape)
        if D[k] >= -1e-9:
            return X, u, v, D, history   # optimal
        cyc = find_cycle(basis, (int(k[0]), int(k[1])), m, n)
        minus = cyc[1::2]
        theta = min(X[c] for c in minus)
        leave = next(c for c in minus if X[c] == theta)
        for idx, c in enumerate(cyc):
            X[c] += theta if idx % 2 == 0 else -theta
        basis.add(cyc[0]); basis.discard(leave)
        history.append(float((X * C).sum()))
        if X_hist is not None: X_hist.append(X.copy())
        if verbose: print(f"iter {it+1}: masuk {cyc[0]} keluar {leave} theta={theta:.0f} biaya={history[-1]:.0f}")
    raise RuntimeError("tidak konvergen")

if __name__ == "__main__":
    from heuristics import load_data, METHODS
    C, a, b = load_data("../data/transport_poland.csv")
    paper = {"NW": [165109,162866,150356,146232,138616,131311,124333,120769,118600,115072,112349,108137,102152],
             "MKW": [119478,118060,116218,113397,106665,102675,102201,102152],
             "MK": [114888,113931,108991,107213,105503,102201,102152],
             "VAM": [102152]}
    for name, f in METHODS.items():
        X0, _ = f(C, a, b)
        X, u, v, D, h = modi(C, X0)
        print(f"{name}: perbaikan={len(h)-1} akhir={h[-1]:.0f} | lintasan sama dgn makalah: {h == paper[name]}")
        print("   ", [int(x) for x in h])
        print("    makalah:", paper[name])
    print("u =", u, "\nv =", v)
    print("dual W =", float(a @ u + b @ v), " primal Z =", float((X * C).sum()))
