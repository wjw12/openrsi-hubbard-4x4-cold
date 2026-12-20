"""Independent construction for the N = 2 and 3 convention check: one 32-bit string per state
(site i spin up = bit 2i, spin down = bit 2i+1), Jordan-Wigner signs over all 32 modes,
operators built from c_k directly, blocks by S^z. Compares with small.json.

    python fock_check.py       # about a core-minute
"""
import itertools
import json
import numpy as np
import scipy.sparse as sp

L, NS, U = 4, 16, 8.0
M = 2 * NS


def mode(i, s):
    return 2 * i + s


def apply_ann(state, k):
    if not (state >> k) & 1:
        return None, 0.0
    sign = -1.0 if bin(state & ((1 << k) - 1)).count("1") % 2 else 1.0
    return state ^ (1 << k), sign


def apply_cre(state, k):
    if (state >> k) & 1:
        return None, 0.0
    sign = -1.0 if bin(state & ((1 << k) - 1)).count("1") % 2 else 1.0
    return state | (1 << k), sign


def basis(n, sz2):
    out = []
    for c in itertools.combinations(range(M), n):
        s = sum(1 << k for k in c)
        up = sum(1 for k in c if k % 2 == 0)
        if 2 * up - n == sz2:
            out.append(s)
    return sorted(out)


def op_matrix(src, dst, terms):
    """terms: list of (amp, [ops]) with ops applied right to left, op = ('c'|'a', mode)."""
    idx = {s: k for k, s in enumerate(dst)}
    rows, cols, vals = [], [], []
    for col, s0 in enumerate(src):
        for amp, ops in terms:
            s, sg = s0, amp
            for kind, k in reversed(ops):
                s, f = (apply_cre if kind == "c" else apply_ann)(s, k)
                if s is None:
                    break
                sg *= f
            if s is not None and s in idx:
                rows.append(idx[s]); cols.append(col); vals.append(sg)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(dst), len(src)))
    A.sum_duplicates()
    return A


def ham_terms(tp):
    terms = []
    for y in range(L):
        for x in range(L):
            i = x + L * y
            nbr = [((x + 1) % L + L * y, -1.0), (x + L * ((y + 1) % L), -1.0),
                   ((x + 1) % L + L * ((y + 1) % L), -tp), ((x + 1) % L + L * ((y - 1) % L), -tp)]
            for j, amp in nbr:
                for s in (0, 1):
                    terms.append((amp, [("c", mode(i, s)), ("a", mode(j, s))]))
                    terms.append((amp, [("c", mode(j, s)), ("a", mode(i, s))]))
            terms.append((U, [("c", mode(i, 0)), ("a", mode(i, 0)), ("c", mode(i, 1)), ("a", mode(i, 1))]))
    return terms


def main():
    ref = json.load(open("small.json"))
    st = [(-1) ** ((i % L) + (i // L)) for i in range(NS)]
    ms_terms = [(0.5 * st[i] * (1 if s == 0 else -1), [("c", mode(i, s)), ("a", mode(i, s))])
                for i in range(NS) for s in (0, 1)]
    dterms = []
    for y in range(L):
        for x in range(L):
            i = x + L * y
            for dx, dy, f in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)):
                j = (x + dx) % L + L * ((y + dy) % L)
                dterms.append((f / np.sqrt(NS), [("a", mode(i, 0)), ("a", mode(j, 1))]))
    worst = 0.0
    for N, tp in ((N, tp) for N in (2, 3) for tp in (0.0, -0.2)):
        secs = []
        for sz2 in range(-N, N + 1, 2):
            B = basis(N, sz2)
            H = op_matrix(B, B, ham_terms(tp))
            assert abs(H - H.T).max() < 1e-13
            E, V = np.linalg.eigh(H.toarray())
            Ms = op_matrix(B, B, ms_terms)
            MsV = Ms @ V
            s2 = np.einsum("ik,ik->k", MsV, MsV)
            B2 = basis(N - 2, sz2)
            pd = np.zeros(len(E))
            if B2:
                DV = op_matrix(B, B2, dterms) @ V
                pd = np.einsum("ik,ik->k", DV, DV)
            secs.append((E, V, MsV, s2, pd))
        e0 = min(s[0][0] for s in secs)
        r = ref[f"N={N}"][f"tp={tp:+.1f}"]
        worst = max(worst, abs(e0 - r["E0"]))
        for beta in (2.0, 10.0):
            Z = e = S = chi = P = 0.0
            for E, V, MsV, s2, pd in secs:
                w = np.exp(-beta * (E - e0))
                Z += w.sum(); e += w @ E; S += w @ s2; P += w @ pd
                for k0 in range(0, len(E), 2048):
                    Mm = V[:, k0:k0 + 2048].T @ MsV
                    dE = E[None, :] - E[k0:k0 + 2048, None]
                    wk = w[k0:k0 + 2048, None]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        kern = np.where(np.abs(dE) > 1e-10, (wk - w[None, :]) / dE,
                                        beta * 0.5 * (wk + w[None, :]))
                    chi += np.sum(Mm * Mm * kern)
            got = {"e": e / Z / NS, "S_pipi": S / Z / NS, "chi_pipi": chi / Z / NS, "P_d": P / Z}
            want = r[f"beta={beta:g}"]
            for k in got:
                d = abs(got[k] - want[k])
                worst = max(worst, d)
                print(f"N={N} tp={tp:+.1f} beta={beta:<4g} {k:9s} {got[k]:.12f}  diff {d:.1e}")
    print(f"largest difference from small.json: {worst:.1e}")
    assert worst < 1e-9


if __name__ == "__main__":
    main()
