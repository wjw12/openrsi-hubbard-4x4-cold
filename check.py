"""Format and consistency check of an answer. It certifies nothing; a second code does.

    python check.py submission.json

submission.json:
{
  "values": {"tp=+0.0": {"beta=20": {"e": [value, abs_error], "S_pipi": [..], "chi_pipi": [..], "P_d": [..]},
                         "beta=40": {...}},
             "tp=-0.2": {...}},
  "reproduced": {"small": <small.json as produced by the solver's code>,
                 "ground": {"tp=+0.0": {"Sz=0": E, "Sz=1": E}, "tp=-0.2": {...}}}
}
t' keys are "tp=+0.0", "tp=-0.2" or "tp=-0.25" (further result). Any subset of t' values,
temperatures and observables may be submitted (partial credit); reproduction of small.json
and ground.json is required for the asked t' values present in "values". Further results
(other beta) use the same layout.
"""
import json
import sys

TOL = {"e": 1e-5, "S_pipi": 1e-4, "P_d": 1e-4}          # absolute
TOL_REL = {"chi_pipi": 1e-3}                            # relative
GROUND = json.load(open("ground.json"))
SMALL = json.load(open("small.json"))


def main(path):
    sub = json.load(open(path))
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        print("FAIL", msg)

    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    rep = sub.get("reproduced", {})
    values = sub.get("values", {})
    for tp in values:
        if tp not in ("tp=+0.0", "tp=-0.2", "tp=-0.25"):
            fail(f"unknown t' key {tp!r}; use tp=+0.0, tp=-0.2 or tp=-0.25")
    asked = [tp for tp in GROUND if tp in values]
    for n, nblock in SMALL.items():
        for tp in asked:
            block = nblock[tp]
            got = rep.get("small", {}).get(n, {}).get(tp, {})
            if not num(got.get("E0")) or abs(got["E0"] - block["E0"]) > 1e-9:
                fail(f"small {n} {tp} E0 not reproduced")
            for b, vals in block.items():
                if b == "E0":
                    continue
                for k, v in vals.items():
                    g = got.get(b, {}).get(k)
                    if not num(g) or abs(g - v) > 1e-9:
                        fail(f"small {n} {tp} {b} {k}: {g} vs {v}")
    for tp in asked:
        block = GROUND[tp]
        for sz, v in block.items():
            g = rep.get("ground", {}).get(tp, {}).get(sz)
            if not num(g) or abs(g - v["E"]) > 1e-8:
                fail(f"ground {tp} {sz}: {g} vs {v['E']}")

    for tp, temps in values.items():
        e0 = min(v["E"] for v in GROUND[tp].values()) / 16 if tp in GROUND else None
        es = {}
        for b, vals in temps.items():
            try:
                beta = float(b.split("=")[1])
            except (IndexError, ValueError):
                fail(f"{tp} {b}: key must look like beta=20")
                continue
            good = {}
            for k, pair in vals.items():
                if k not in TOL and k not in TOL_REL:
                    fail(f"{tp} {b} {k}: unknown observable")
                    continue
                if not (isinstance(pair, list) and len(pair) == 2 and all(num(x) for x in pair)):
                    fail(f"{tp} {b} {k}: expected [value, error]")
                    continue
                x, err = pair
                lim = TOL.get(k, TOL_REL.get(k, 0) * abs(x))
                if not 0 <= err <= lim:
                    fail(f"{tp} {b} {k}: error {err} outside [0, {lim:.1e}]")
                good[k] = x
            if "e" in good:
                es[beta] = good["e"]
                if e0 is not None and good["e"] < e0 - 1e-5:
                    fail(f"{tp} {b} e below the ground-state energy per site {e0}")
            if "chi_pipi" in good and "S_pipi" in good:
                if not 0 <= good["chi_pipi"] <= beta * good["S_pipi"] * (1 + 1e-3) + 1e-4:
                    fail(f"{tp} {b} needs 0 <= chi <= beta*S")
            for k in ("S_pipi", "P_d"):
                if k in good and good[k] < -1e-4:
                    fail(f"{tp} {b} {k} negative")
        bs = sorted(es)
        for lo, hi in zip(bs, bs[1:]):
            if es[hi] > es[lo] + 2e-5:
                fail(f"{tp} energy rises on cooling from beta={lo:g} to beta={hi:g}")
    print("consistent" if ok else "inconsistent")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
