"""Hubbard model on the periodic 4x4 square lattice: geometry, single-spin hopping
matrices and the Kronecker-structured Hamiltonian of a fixed (N_up, N_dn) sector.

H = -t sum_<ij>,s (c+_is c_js + h.c.) - t' sum_<<ij>>,s (c+_is c_js + h.c.) + U sum_i n_iu n_id

Site index i = x + 4 y, 0 <= x, y < 4. 32 nearest-neighbour and 32 next-nearest-neighbour
bonds; on this torus no two bonds join the same pair of sites.

Basis of a sector: |a, b> = (prod over set bits of a, ascending, of c+_iu)
                            (prod over set bits of b, ascending, of c+_id) |0>,
with all up operators to the left of all down operators. A state vector is stored as a
matrix Psi[a_index, b_index]. Then
    H Psi = T_up Psi + Psi T_dn^T + U * D o Psi,    D[a, b] = popcount(a & b),
where T_s is the hopping matrix in the N_s-particle space of one spin (the down hopping
passes an even number of up operators, so no cross sign appears).
"""
import itertools
import numpy as np
import scipy.sparse as sp

L = 4
NS = L * L


def site(x, y):
    return (x % L) + L * (y % L)


def bonds():
    nn, nnn = [], []
    for y in range(L):
        for x in range(L):
            i = site(x, y)
            nn += [(i, site(x + 1, y)), (i, site(x, y + 1))]
            nnn += [(i, site(x + 1, y + 1)), (i, site(x + 1, y - 1))]
    for b in (nn, nnn):
        assert len({frozenset(p) for p in b}) == len(b) == 2 * NS
    return nn, nnn


def configs(n):
    """All NS-bit integers with n bits set, ascending."""
    out = [sum(1 << k for k in c) for c in itertools.combinations(range(NS), n)]
    return np.array(sorted(out), dtype=np.int64)


def popcount(a):
    a = np.asarray(a, dtype=np.int64)
    c = np.zeros_like(a)
    for k in range(NS):
        c += (a >> k) & 1
    return c


def hop_sign(a, i, j):
    """Sign of c+_i c_j |a> (bit j set, bit i clear): parity of set bits strictly between."""
    lo, hi = min(i, j), max(i, j)
    mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    return -1.0 if bin(a & mask).count("1") % 2 else 1.0


def hopping(n, tp, t=1.0):
    """Sparse single-spin hopping matrix in the n-particle space (CSR, real symmetric)."""
    cf = configs(n)
    idx = {int(a): k for k, a in enumerate(cf)}
    nn, nnn = bonds()
    rows, cols, vals = [], [], []
    for amp, blist in ((-t, nn), (-tp, nnn)):
        if amp == 0.0:
            continue
        for (i, j) in blist:
            for (p, q) in ((i, j), (j, i)):
                for k, a in enumerate(cf):
                    a = int(a)
                    if (a >> q) & 1 and not (a >> p) & 1:
                        b = a ^ (1 << q) ^ (1 << p)
                        rows.append(idx[b]); cols.append(k)
                        vals.append(amp * hop_sign(a, p, q))
    T = sp.csr_matrix((vals, (rows, cols)), shape=(len(cf), len(cf)))
    T.sum_duplicates()
    assert abs(T - T.T).max() < 1e-15
    return T


def annihilator(n, i):
    """c_i from the n-particle to the (n-1)-particle space of one spin (CSR)."""
    src, dst = configs(n), configs(n - 1)
    idx = {int(a): k for k, a in enumerate(dst)}
    rows, cols, vals = [], [], []
    for k, a in enumerate(src):
        a = int(a)
        if (a >> i) & 1:
            s = -1.0 if bin(a & ((1 << i) - 1)).count("1") % 2 else 1.0
            rows.append(idx[a ^ (1 << i)]); cols.append(k); vals.append(s)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(dst), len(src)))


def stagger():
    """(-1)^(x+y) per site."""
    return np.array([(-1) ** ((i % L) + (i // L)) for i in range(NS)], dtype=float)


def sector_diag(nu, nd, U):
    """Interaction diagonal U*popcount(a&b) and staggered moment M_s = sum (-1)^r S^z_r
    as (dim_up, dim_dn) arrays."""
    cu, cd = configs(nu), configs(nd)
    D = np.zeros((len(cu), len(cd)), dtype=np.int8)
    s = stagger()
    mu = np.zeros(len(cu)); md = np.zeros(len(cd))
    for k in range(NS):
        bu = (cu >> k) & 1; bd = (cd >> k) & 1
        D += (bu[:, None] & bd[None, :]).astype(np.int8)
        mu += s[k] * bu; md += s[k] * bd
    Ms = 0.5 * (mu[:, None] - md[None, :])
    return U * D.astype(float), Ms


def pair_d_matrix(nu, nd):
    """Sparse Delta_d from (nu, nd) to (nu-1, nd-1), up to a global sign:
    Delta_d = NS^(-1/2) sum_i sum_delta f(delta) c_{i,up} c_{i+delta,dn},
    f = +1 for delta = +-x, -1 for delta = +-y."""
    Au = [annihilator(nu, i) for i in range(NS)]
    Ad = [annihilator(nd, j) for j in range(NS)]
    out = None
    for y in range(L):
        for x in range(L):
            i = site(x, y)
            for (dx, dy, f) in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)):
                j = site(x + dx, y + dy)
                term = f * sp.kron(Au[i], Ad[j], format="csr")
                out = term if out is None else out + term
    return out / np.sqrt(NS)
