"""Lowest energy of the 4x4 Hubbard torus in a fixed (N_up, N_dn) sector by plain Lanczos
(no momentum reduction), with a numba-parallel Kronecker matrix-vector product.

    python ground.py TP NUP NDN [--seed 1]      # 14 electrons: about 1 GB per vector, 3 vectors
    python ground.py --collect                  # merge the runs into ground.json

Prints and writes ground_<tp>_<nup>_<ndn>.json: the lowest Ritz value, the Lanczos residual
bound beta_k |y_k| (an eigenvalue lies within it of the Ritz value), and the iteration count.
"""
import argparse
import json
import time
import numpy as np
from numba import njit, prange
from hubbard import hopping, sector_diag

U = 8.0


@njit(parallel=True, cache=True)
def matvec(ui, uj, uv, di, dj, dv, Dg, psi, out):
    nu, nd = psi.shape
    for a in prange(nu):
        for b in range(nd):
            out[a, b] = Dg[a, b] * psi[a, b]
        for p in range(ui[a], ui[a + 1]):
            k = uj[p]
            v = uv[p]
            for b in range(nd):
                out[a, b] += v * psi[k, b]
        for b in range(nd):
            s = 0.0
            for p in range(di[b], di[b + 1]):
                s += dv[p] * psi[a, dj[p]]
            out[a, b] += s


@njit(parallel=True, cache=True)
def update(w, v, vprev, a, b):
    """w <- w - a v - b vprev in place; returns |w|^2."""
    nu, nd = w.shape
    acc = np.zeros(nu)
    for i in prange(nu):
        s = 0.0
        for j in range(nd):
            x = w[i, j] - a * v[i, j] - b * vprev[i, j]
            w[i, j] = x
            s += x * x
        acc[i] = s
    return acc.sum()


def lanczos(tp, nu, nd, seed=1, tol=1e-9, maxit=600):
    Tu, Td = hopping(nu, tp), hopping(nd, tp)
    Dg, _ = sector_diag(nu, nd, U)
    args = (Tu.indptr, Tu.indices, Tu.data, Td.indptr, Td.indices, Td.data, Dg)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(Dg.shape)
    v /= np.linalg.norm(v)
    vprev = np.zeros_like(v)
    w = np.empty_like(v)
    alpha, beta = [], []
    b = 0.0
    theta, res = None, None
    for it in range(1, maxit + 1):
        matvec(*args, v, w)
        a = float(np.vdot(v, w))
        alpha.append(a)
        b = float(np.sqrt(update(w, v, vprev, a, b)))
        beta.append(b)
        if it % 10 == 0 or b < 1e-14:
            T = np.diag(alpha) + np.diag(beta[:-1], 1) + np.diag(beta[:-1], -1)
            ev, ey = np.linalg.eigh(T)
            theta, res = float(ev[0]), abs(b * ey[-1, 0])
            print(f"  it {it:4d}  E {theta:.12f}  residual bound {res:.1e}", flush=True)
            if res < tol:
                break
        w *= 1.0 / b
        vprev, v, w = v, w, vprev
    return dict(tp=tp, nup=nu, ndn=nd, U=U, dim=int(Dg.size), E=theta, residual_bound=res,
                iterations=it, seed=seed)


def collect():
    import glob
    out = {}
    for f in sorted(glob.glob("ground_*_*_*.json")):
        r = json.load(open(f))
        out.setdefault(f"tp={r['tp']:+.1f}", {})[f"Sz={(r['nup'] - r['ndn']) // 2}"] = {
            k: r[k] for k in ("nup", "ndn", "dim", "E", "residual_bound", "iterations")}
    json.dump(out, open("ground.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--collect"]:
        collect()
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("tp", type=float)
    ap.add_argument("nup", type=int)
    ap.add_argument("ndn", type=int)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    r = lanczos(a.tp, a.nup, a.ndn, a.seed)
    r["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(r))
    json.dump(r, open(f"ground_{a.tp:+.1f}_{a.nup}_{a.ndn}.json", "w"), indent=1)
