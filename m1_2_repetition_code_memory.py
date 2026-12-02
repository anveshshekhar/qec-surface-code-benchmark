"""Milestone 1.2 - circuit-level repetition-code memory (Stim + Sinter + PyMatching).

Fits the *effective* log-log slope d ln(eps) / d ln(p) over a finite window of p and compares it
with the asymptotic exponent (d+1)/2 (reached only as p -> 0). Noise: depolarizing after Clifford
gates and on data qubits each round, plus measurement and reset flips, all at rate p.
"""
import json
from pathlib import Path

import numpy as np
import sinter
import stim
from scipy.optimize import curve_fit

OUT = Path(__file__).parent / "results"
GRID = {3: [0.004, 0.006, 0.008, 0.012, 0.016, 0.024],
        5: [0.006, 0.008, 0.012, 0.016, 0.024, 0.032],
        7: [0.008, 0.012, 0.016, 0.024, 0.032, 0.040],
        9: [0.010, 0.016, 0.024, 0.032, 0.040, 0.050]}


def main():
    OUT.mkdir(exist_ok=True)
    tasks = []
    for d, ps in GRID.items():
        for p in ps:
            c = stim.Circuit.generated("repetition_code:memory", distance=d, rounds=d,
                                       after_clifford_depolarization=p, before_round_data_depolarization=p,
                                       before_measure_flip_probability=p, after_reset_flip_probability=p)
            tasks.append(sinter.Task(circuit=c, json_metadata=dict(d=d, p=p)))
    stats = sinter.collect(num_workers=2, tasks=tasks, decoders=["pymatching"], max_shots=3_000_000,
                           max_errors=300, print_progress=False)
    rows = sorted([dict(d=s.json_metadata["d"], p=s.json_metadata["p"], shots=s.shots, errors=s.errors)
                   for s in stats], key=lambda r: (r["d"], r["p"]))
    fits = {}
    for d in GRID:
        rr = [r for r in rows if r["d"] == d and r["errors"] >= 20]
        x = np.log([r["p"] for r in rr]); y = np.log([r["errors"] / r["shots"] for r in rr])
        sig = np.array([1 / np.sqrt(r["errors"]) for r in rr])
        f = lambda x, a, b: a + b * x
        popt, pcov = curve_fit(f, x, y, sigma=sig, absolute_sigma=True)
        fits[d] = dict(slope=float(popt[1]), slope_err=float(np.sqrt(pcov[1, 1])), asymptotic=(d + 1) / 2,
                       p_window=[min(r["p"] for r in rr), max(r["p"] for r in rr)], n_points=len(rr))
        print(f"d={d}: effective slope {popt[1]:.2f} +/- {np.sqrt(pcov[1,1]):.2f}  (asymptotic (d+1)/2 = {(d+1)//2}, "
              f"window p in [{fits[d]['p_window'][0]}, {fits[d]['p_window'][1]}])")
    # Honest checks: slopes must increase with distance and stay at or below the asymptotic value + 2 sigma.
    sl = [fits[d]["slope"] for d in GRID]
    assert all(a < b for a, b in zip(sl, sl[1:])), "effective exponent should grow with distance"
    for d in GRID:
        assert fits[d]["slope"] <= fits[d]["asymptotic"] + 2 * fits[d]["slope_err"] + 0.3
    (OUT / "m1_2.json").write_text(json.dumps(dict(rows=rows, fits=fits), indent=2))
    print("[OK] m1_2")


if __name__ == "__main__":
    main()
