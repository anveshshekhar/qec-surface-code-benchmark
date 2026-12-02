"""Milestone 1.3 - from-scratch NetworkX MWPM decoder for the repetition code, validated three ways.

1. Exhaustive: every one of the 2^d error patterns (d = 3, 5, 7) against an exact brute-force
   minimum-weight decoder and PyMatching.
2. Monte Carlo against the exact analytic failure rate of minimum-weight (= majority) decoding.
3. Shot-by-shot agreement with PyMatching on identical syndromes.
"""
import itertools
import json
from pathlib import Path

import numpy as np

from qeclib import CustomRepDecoder, rep_bruteforce, rep_ideal_failure, rep_pymatching, rep_syndrome, wilson

OUT = Path(__file__).parent / "results"


def logical_fail(e, corr):
    residual = e ^ corr
    assert not rep_syndrome(residual).any(), "correction must clear the syndrome"
    return int(residual[0])  # residual is all-0 or all-1


def exhaustive(d):
    dec, bf, pm = CustomRepDecoder(d), rep_bruteforce(d), rep_pymatching(d)
    bad = 0
    for bits in itertools.product((0, 1), repeat=d):
        e = np.array(bits, dtype=np.uint8)
        syn = rep_syndrome(e)
        c_custom = dec.decode(syn)
        c_bf = bf[syn.tobytes()]  # lightest error consistent with the syndrome = its correction
        c_pm = np.asarray(pm.decode(syn), dtype=np.uint8)
        same_weight = c_custom.sum() == c_bf.sum() == c_pm.sum()
        same_outcome = logical_fail(e, c_custom) == logical_fail(e, c_bf) == logical_fail(e, c_pm)
        bad += int(not (same_weight and same_outcome))
    return bad, 2**d


def monte_carlo(d, p, shots, seed):
    rng = np.random.default_rng(seed)
    dec, pm = CustomRepDecoder(d), rep_pymatching(d)
    e = (rng.random((shots, d)) < p).astype(np.uint8)
    syn = rep_syndrome(e)
    pm_corr = np.asarray(pm.decode_batch(syn), dtype=np.uint8)
    fails_custom = fails_pm = disagree = majority_mismatch = 0
    for i in range(shots):
        c = dec.decode(syn[i])
        fc, fp = logical_fail(e[i], c), logical_fail(e[i], pm_corr[i])
        fails_custom += fc
        fails_pm += fp
        disagree += int(fc != fp)
        majority_mismatch += int(fc != int(e[i].sum() > d // 2))  # odd d: min-weight == majority vote
    ideal = rep_ideal_failure(d, p)
    lo, hi = wilson(fails_custom, shots)
    z = (fails_custom - shots * ideal) / np.sqrt(shots * ideal * (1 - ideal))
    return dict(d=d, p=p, shots=shots, custom_failures=fails_custom, pymatching_failures=fails_pm,
                outcome_disagreements=disagree, majority_mismatches=majority_mismatch, eps_custom=fails_custom / shots, ci95=[lo, hi],
                eps_analytic=ideal, z_score=float(z))


def main():
    OUT.mkdir(exist_ok=True)
    res = dict(exhaustive={}, monte_carlo=[])
    for d in (3, 5, 7, 9):
        bad, tot = exhaustive(d)
        res["exhaustive"][d] = dict(patterns=tot, mismatches=bad)
        print(f"exhaustive d={d}: {tot - bad}/{tot} patterns identical weight+outcome vs brute force and PyMatching")
        assert bad == 0
    for d, p, shots in [(3, 0.05, 60000), (5, 0.05, 100000), (7, 0.05, 100000), (5, 0.10, 60000), (7, 0.10, 60000)]:
        r = monte_carlo(d, p, shots, seed=42 + d)
        res["monte_carlo"].append(r)
        print(f"d={d} p={p}: custom {r['eps_custom']:.5f} CI[{r['ci95'][0]:.5f},{r['ci95'][1]:.5f}] "
              f"analytic {r['eps_analytic']:.5f} | PyMatching failures {r['pymatching_failures']} vs custom "
              f"{r['custom_failures']} | disagreements {r['outcome_disagreements']} | majority-vote mismatches {r['majority_mismatches']} | z = {r['z_score']:+.2f}")
        assert r["outcome_disagreements"] == 0 and r["majority_mismatches"] == 0 and abs(r["z_score"]) < 4
    (OUT / "m1_3.json").write_text(json.dumps(res, indent=2))
    print("[OK] m1_3")


if __name__ == "__main__":
    main()
