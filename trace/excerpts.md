# Drafting excerpts (redacted)

Reviewed excerpts of the agent run that drafted this problem (Pi coding agent, Claude Opus 5.5), 2026-12-20, times in US Eastern. Local paths and scheduler output are removed. Commands run from the materials folder.

**10:05 · Question.** A referee ladder for cold doped-Hubbard methods (n = 0.875, U = 8, t′ = 0 and −0.2, βt = 20–40) needs exact 4×4 values at the same temperatures. Our random-vector estimates stop near β = 10. Searches of the Physics Commons catalogue and issues for 4×4 Hubbard exact-diagonalization and finite-temperature Lanczos topics found no matching problem; the literature search found ground-state energies (Mirone; Luo and Clark) and a stochastic 4×4-cylinder check at U = 10 (Wietek et al.), but no cold thermal values on the torus.

**10:40 · Convention check, first try at N = 4.** The (2,2) sector has 14 400 states; dense diagonalization plus the χ double sum took 22 minutes on 8 cores. Too heavy for every solver to replay, so the check moved to N = 3.

**10:50–11:10 · Lanczos at N = 14.** The first version allocated a fresh 1 GB vector every step (about 15 s per step on 4 cores). The in-place update cut that to about 2 s with identical Ritz values:

```
old  it   30  E -11.643590453051  residual bound 8.9e-01      (t' = -0.2, (7,7))
new  it   30  E -11.643590453051  residual bound 8.9e-01
```

**11:08 · N = 3, two constructions** (N = 2 was added after review; same code, same agreement).

```
$ python small.py
tp=+0.0 E0=-9.538286371661
  beta=2    e=-0.572362942956 S=0.047734086626 chi=0.018131830422 P_d=0.007114203790
  beta=10   e=-0.596142832158 S=0.047852389964 chi=0.016656485301 P_d=0.001066026316
tp=-0.2 E0=-8.019420989614
  beta=2    e=-0.456964531784 S=0.047157198015 chi=0.020997980355 P_d=0.020236925798
  beta=10   e=-0.501167436883 S=0.047226432352 chi=0.016424095837 P_d=0.001759380405
$ python fock_check.py | tail -1
largest difference from small.json: 8.9e-15
```

**11:45 · Results** (`python ground.py --collect`):

```
t' =  0.0  (7,7) E = -11.868835569564  residual 2.6e-10   (8,6) E = -11.776179270088  residual 2.7e-10
t' = -0.2  (7,7) E = -12.098486705374  residual 6.4e-10   (8,6) E = -11.905618630487  residual 3.1e-10
```

The t′ = 0 value matches −11.868840 (Mirone's rounded sum of −8.468875 and −3.399965) to 5e-6. The lowest S^z = 1 level is only 0.0927t (t′ = 0) and 0.1929t (t′ = −0.2) above the ground state, so at βt = 40 the triplet alone carries Boltzmann factors 3e^{−3.7} ≈ 0.07 (t′ = 0): the cold values are genuinely thermal, not ground-state values.
