"""Validasi implementasi from scratch terhadap solver standar (SciPy HiGHS dan NetworkX)."""
import numpy as np
import networkx as nx
from scipy.optimize import linprog
from heuristics import load_data, vam
from modi import modi

def solve_linprog(C, a, b):
    m, n = C.shape
    A = np.zeros((m + n, m * n))
    for i in range(m):
        A[i, i * n:(i + 1) * n] = 1          # sum_j x_ij = a_i
    for j in range(n):
        A[m + j, j::n] = 1                   # sum_i x_ij = b_j
    res = linprog(C.ravel(), A_eq=A, b_eq=np.r_[a, b], bounds=(0, None), method="highs")
    return res.x.reshape(m, n), res.fun, res.eqlin.marginals[:m], res.eqlin.marginals[m:]

def solve_networkx(C, a, b):
    m, n = C.shape; G = nx.DiGraph()
    for i in range(m): G.add_node(("P", i), demand=-int(a[i]))
    for j in range(n): G.add_node(("S", j), demand=int(b[j]))
    for i in range(m):
        for j in range(n): G.add_edge(("P", i), ("S", j), weight=int(C[i, j]))
    flow = nx.min_cost_flow(G)
    X = np.array([[flow[("P", i)][("S", j)] for j in range(n)] for i in range(m)], float)
    return X, float((X * C).sum())

if __name__ == "__main__":
    C, a, b = load_data("../data/transport_poland.csv")
    X0, _ = vam(C, a, b)
    X, u, v, D, hist = modi(C, X0)
    Z = float((X * C).sum())

    Xl, Zl, yu, yv = solve_linprog(C, a, b)
    Xn, Zn = solve_networkx(C, a, b)
    print(f"Z MODI={Z:.0f} | linprog={Zl:.0f} | networkx={Zn:.0f}  -> sama: {Z==round(Zl)==Zn}")
    print("X MODI == X linprog  :", np.allclose(X, Xl))
    print("X MODI == X networkx :", np.allclose(X, Xn))

    # Dual: u,v tidak unik (u+t, v-t). Bandingkan setelah normalisasi u_1 = 0.
    yv_n = yv + yu[0]; yu_n = yu - yu[0]
    print("dual u cocok (u1=0):", np.allclose(u, yu_n), "| dual v cocok:", np.allclose(v, yv_n))
    print(f"strong duality: primal={Z:.0f}  dual MODI={a@u + b@v:.0f}  dual linprog={a@yu + b@yv:.0f}")

    # Kelayakan, complementary slackness, dan cek optimal alternatif
    print("kelayakan supply/demand:", np.allclose(X.sum(1), a), np.allclose(X.sum(0), b), "| X>=0:", (X >= 0).all())
    print("dual layak (d_ij >= 0):", (D >= -1e-9).all(), "| CS (d_ij*x_ij = 0):", np.allclose(D * X, 0))
    alt = [(int(i)+1, int(j)+1) for i, j in zip(*np.where((np.abs(D) < 1e-9) & (X == 0)))]
    print("sel non-basis dengan d_ij = 0 (indikasi optimum alternatif):", [f"P{i}-S{j}" for i, j in alt] or "tidak ada -> optimum unik")
    print("\nSolusi optimal X (baris P1-P6, kolom S1-S8):\n", X.astype(int))
    print("u =", u.astype(int), "\nv =", v.astype(int))
