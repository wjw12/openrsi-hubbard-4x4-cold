# Cold thermal values of the doped 4×4 Hubbard torus

Materials for the Physics Commons problem "What are the exact energy, staggered spin response and d-wave pair factor of the 4×4 Hubbard torus with 14 electrons at βt = 20 and 40?". Everything here is a double-precision baseline, not a certificate.

## Model

$$H=-t\sum_{\langle ij\rangle\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\text{h.c.})-t'\sum_{\langle\langle ij\rangle\rangle\sigma}(c^\dagger_{i\sigma}c_{j\sigma}+\text{h.c.})+U\sum_i n_{i\uparrow}n_{i\downarrow},\qquad t=1,\ U=8,\ t'\in\{0,-0.2\}.$$

Sites $r_i=(x,y)$, $0\le x,y<4$, periodic in both directions; site index $i=x+4y$. 32 nearest-neighbour bonds $(x,y)$–$(x+1,y)$, $(x,y)$–$(x,y+1)$ and 32 next-nearest-neighbour bonds $(x,y)$–$(x+1,y\pm1)$; on this torus no two bonds join the same pair of sites (`hubbard.py` asserts it).

Canonical ensemble at fixed electron number $N$, all $S^z$: $\langle A\rangle=\mathrm{Tr}_N(e^{-\beta H}A)/\mathrm{Tr}_N e^{-\beta H}$.

## Observables

$S^z_i=(n_{i\uparrow}-n_{i\downarrow})/2$, $M_s=\sum_i(-1)^{x_i+y_i}S^z_i$, $N_s=16$.

| Key | Definition |
|---|---|
| `e` | $\langle H\rangle/N_s$ |
| `S_pipi` | $S(\pi,\pi)=\langle M_s^2\rangle/N_s$ |
| `chi_pipi` | $\chi(\pi,\pi)=\frac1{N_s}\int_0^\beta d\tau\,\langle e^{\tau H}M_se^{-\tau H}M_s\rangle$ |
| `P_d` | $\langle\Delta_d^\dagger\Delta_d\rangle$, $\Delta_d=N_s^{-1/2}\sum_i\sum_{\delta}f(\delta)\,c_{i\uparrow}c_{i+\delta,\downarrow}$, $\delta\in\{\pm\hat x,\pm\hat y\}$, $f(\pm\hat x)=1$, $f(\pm\hat y)=-1$ |

In a Lehmann basis $\chi=\frac1{N_sZ}\sum_{k,l}|\langle k|M_s|l\rangle|^2\,\frac{e^{-\beta E_l}-e^{-\beta E_k}}{E_k-E_l}$ (the degenerate terms are $\beta e^{-\beta E_k}$). Since $\tau\mapsto\langle M_s(\tau)M_s\rangle$ is convex with equal end values, $0\le\chi\le\beta S$.

## Baseline

| File | Content |
|---|---|
| `small.json` | Exact thermal values of all four observables at $N=2$ and $3$, $\beta=2$ and $10$, both $t'$, from full diagonalization of all $S^z$ sectors. A convention check, not physics; $N=2$ has $S^z=0$ multiplets and tests a solver's multiplet weighting. |
| `ground.json` | Lowest energies at $N=14$ in the sectors $(N_\uparrow,N_\downarrow)=(7,7)$ and $(8,6)$, both $t'$, by Lanczos with residual bounds. |

The $N=14$ cold thermal values asked for in the problem are not computed here.

## Code

- `hubbard.py`: geometry, single-spin hopping matrices, the Kronecker form $H\Psi=T_\uparrow\Psi+\Psi T_\downarrow^{T}+U\,D\circ\Psi$ of a fixed $(N_\uparrow,N_\downarrow)$ sector (all up operators ordered before all down operators), $M_s$ and $\Delta_d$.
- `small.py`: writes `small.json` (about 10 core-seconds).
- `fock_check.py`: an independent construction of the same $N=2$ and $3$ values with one 32-bit string per state (site $i$ up = bit $2i$, down = bit $2i+1$), Jordan–Wigner signs over all 32 modes and operators assembled from $c_k$; asserts agreement with `small.json` to $10^{-9}$.
- `ground.py TP NUP NDN`: plain Lanczos (random start, seed 1, no reorthogonalization, no momentum reduction) with a numba-parallel matrix–vector product; stops when the residual bound $\beta_k|y_k|$ of the lowest Ritz pair is below $10^{-9}$. Uses three vectors of about 1 GB at $N=14$. `python ground.py --collect` writes `ground.json` from the four runs.
- `check.py submission.json`: format and consistency of an answer (t′ keys, error bars within the asked tolerances, $e(\beta)$ above the ground-state energy and not rising on cooling, $0\le\chi\le\beta S$, $S,P_d\ge0$) and reproduction of `small.json` and `ground.json` for the asked t′ values submitted. It certifies nothing; a second code does.

## Replay

```sh
python -m pip install numpy scipy numba        # tested: Python 3.12, NumPy 2.5, SciPy 1.18, Numba 0.68
python small.py && python fock_check.py         # N = 2, 3 convention check, two constructions
for a in "0.0 7 7" "0.0 8 6" "-0.2 7 7" "-0.2 8 6"; do python ground.py $a; done   # 10–17 min each on 4 cores, about 6 GB
python ground.py --collect
```

`log.md` records what was tried. `trace/excerpts.md` holds reviewed excerpts of the drafting run.
