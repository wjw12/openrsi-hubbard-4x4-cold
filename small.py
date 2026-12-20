"""Convention check: exact canonical thermal values on the 4x4 torus at N = 2 and 3 electrons
(all S^z sectors, full diagonalization), U = 8, t' = 0 and -0.2, beta = 2 and 10.
Same observables and normalizations as the problem. Writes small.json.

    python small.py            # about 10 core-seconds
"""
import json
import numpy as np
import scipy.sparse as sp
from hubbard import NS, configs, hopping, sector_diag, pair_d_matrix

U = 8.0
BETAS = (2.0, 10.0)


def sector(nu, nd, tp):
    Tu, Td = hopping(nu, tp), hopping(nd, tp)
    du, dd = Tu.shape[0], Td.shape[0]
    Dg, Ms = sector_diag(nu, nd, U)
    H = sp.kron(Tu, sp.identity(dd), format="csr") + sp.kron(sp.identity(du), Td, format="csr") \
        + sp.diags(Dg.ravel())
    E, V = np.linalg.eigh(H.toarray())
    m = Ms.ravel()
    s2 = np.einsum("ik,i,ik->k", V, m * m, V)   # <k|M_s^2|k>
    if nu > 0 and nd > 0:
        DV = pair_d_matrix(nu, nd) @ V
        pd = np.einsum("ik,ik->k", DV, DV)      # ||Delta_d |k>||^2
    else:
        pd = np.zeros(len(E))
    return E, V, m, s2, pd


def chi_sum(E, V, m, w, beta, block=2048):
    """sum_kl |<k|M_s|l>|^2 (w_k - w_l)/(E_l - E_k), degenerate limit beta*w_k."""
    MV = m[:, None] * V
    tot = 0.0
    for r0 in range(0, len(E), block):
        Mk = V[:, r0:r0 + block].T @ MV          # rows k in block, all l
        dE = E[None, :] - E[r0:r0 + block, None]
        wk = w[r0:r0 + block, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            kern = np.where(np.abs(dE) > 1e-10, (wk - w[None, :]) / dE, beta * 0.5 * (wk + w[None, :]))
        tot += np.sum(Mk * Mk * kern)
    return tot


def thermal(secs, beta):
    e0 = min(s[0][0] for s in secs)
    Z = sum(np.exp(-beta * (s[0] - e0)).sum() for s in secs)
    acc = dict(e=0.0, S=0.0, chi=0.0, P_d=0.0)
    for E, V, m, s2, pd in secs:
        w = np.exp(-beta * (E - e0))
        acc["e"] += w @ E
        acc["S"] += w @ s2
        acc["P_d"] += w @ pd
        acc["chi"] += chi_sum(E, V, m, w, beta)
    return {"e": acc["e"] / Z / NS, "S_pipi": acc["S"] / Z / NS,
            "chi_pipi": acc["chi"] / Z / NS, "P_d": acc["P_d"] / Z}


def main():
    out = {}
    for N in (2, 3):
        for tp in (0.0, -0.2):
            secs = [sector(nu, N - nu, tp) for nu in range(N + 1)]
            e0 = min(s[0][0] for s in secs)
            out.setdefault(f"N={N}", {})[f"tp={tp:+.1f}"] = {
                "E0": e0, **{f"beta={b:g}": thermal(secs, b) for b in BETAS}}
    json.dump(out, open("small.json", "w"), indent=1)
    for N, blk in out.items():
        for k, v in blk.items():
            print(N, k, f"E0={v['E0']:.12f}")
            for b in BETAS:
                r = v[f"beta={b:g}"]
                print(f"  beta={b:<4g} e={r['e']:.12f} S={r['S_pipi']:.12f} "
                      f"chi={r['chi_pipi']:.12f} P_d={r['P_d']:.12f}")


if __name__ == "__main__":
    main()
