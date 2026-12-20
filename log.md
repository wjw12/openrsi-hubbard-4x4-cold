# Log

2026-12-20, times US Eastern.

- **10:05** Question: exact 4×4 values at 14 electrons, U = 8, t′ = 0 and −0.2, βt = 20 and 40, for the energy, S(π,π), χ(π,π) and the d-wave pair factor. Our earlier random-vector estimates stop near β = 10 and lose control of the staggered susceptibility at low temperature; nothing deterministic exists at βt ≥ 20 or at t′ = −0.2.
- **10:10** Literature and catalogue: Mirone (arXiv:1701.08542) and Luo–Clark (PRL 122, 226401) give the 4×4 ground-state energy at t′ = 0; Wietek et al. (PRX 11, 031007) compare METTS with thermal pure quantum states on a 4×4 cylinder. Finite- and low-temperature Lanczos (Jaklič–Prelovšek 1994, Aichhorn et al. 2003) are the standard routes. No Physics Commons problem or issue asks for these values.
- **10:15** `hubbard.py`, `small.py`, `fock_check.py`, `check.py`.
- **10:40** First convention check at N = 4: the dense 14 400-state sector took 22 minutes on 8 cores, too much for every solver to replay.
- **10:50** `ground.py`, plain Lanczos in the (7,7) and (8,6) sectors. The first version allocated a new vector every step (15 s per step on 4 cores).
- **11:08** Convention check moved to N = 3 (largest sector 1 920). The two constructions agree to 8.9e-15.
- **11:10** In-place Lanczos update: about 2 s per step, Ritz values unchanged to the printed digits (−11.643590453051 at step 30 in both versions at t′ = −0.2). All final values are from this version.
- **11:45** Results in `ground.json`. The S^z = 1 minimum lies 0.093t (t′ = 0) and 0.193t (t′ = −0.2) above the ground state, so excited multiplets carry much of the weight at βt = 20 and 40.
- **12:30** First independent review: all numbers reproduced, an independent N = 3 code and two N = 14 sectors re-run. Changes made after it: tolerances set to 10⁻⁵ (e), 10⁻⁴ (S, P_d) and 10⁻³ relative (χ), since a strict tail bound at β = 20 needs levels up to about 1.6t; partial credit for either temperature; a note on S^z = 0-only solvers; Bonča–Prelovšek (PRB 67, 085103) cited; `check.py` reports malformed or partial answers instead of crashing.
- **13:40** Second independent review (a first attempt timed out before reporting; one of its own momentum-resolved runs reproduced the (7,7) minimum at t′ = −0.2). Changes after it: the Luo–Clark value is −11.868 citing Dagotto et al. ("[56]" is a reference number); an N = 2 check added to `small.json` for the S^z = 0 multiplet weighting; `check.py` requires reproduction only for the submitted t′ and rejects malformed t′ keys; notes on the hypercube symmetry at t′ = 0, memory for β = 20 and the canonical ensemble.
