"""Milestones 1.4 & 1.5 - rotated surface code memory under uniform circuit-level noise.

Stim generates the circuits, Sinter runs them, PyMatching (sparse blossom) decodes.
Noise model (all at the same rate p): depolarizing after every Clifford gate, depolarizing on data
qubits before each round, measurement flips, reset flips. Memory experiment: Z basis, rounds = d.
Reports the logical error per round, threshold crossings and the suppression factor Lambda.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import sinter
import stim

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qeclib import crossing, per_round, wilson

HERE = Path(__file__).parent
OUT, FIG = HERE / "results", HERE / "figures"
DISTS = (3, 5, 7, 9)
PS = [0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.010, 0.012]


def build_tasks():
    tasks = []
    for d in DISTS:
        for p in PS:
            c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                                       after_clifford_depolarization=p, before_round_data_depolarization=p,
                                       before_measure_flip_probability=p, after_reset_flip_probability=p)
            tasks.append(sinter.Task(circuit=c, json_metadata=dict(d=d, p=p)))
    return tasks


def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    stats = sinter.collect(num_workers=2, tasks=build_tasks(), decoders=["pymatching"],
                           max_shots=3_000_000, max_errors=1000, print_progress=False)
    rows = sorted([dict(d=s.json_metadata["d"], p=s.json_metadata["p"], shots=s.shots, errors=s.errors)
                   for s in stats], key=lambda r: (r["d"], r["p"]))
    tab = {(r["d"], r["p"]): r for r in rows}

    def arr(d, key):
        return np.array([tab[(d, p)][key] for p in PS])

    # Threshold crossings of adjacent distances. Standard practice: compare the whole-experiment
    # logical error (rounds = d), whose crossing is the same for any consistent rounds-per-distance rule.
    crossings = {}
    for a, b in zip(DISTS[:-1], DISTS[1:]):
        r = crossing(PS, arr(a, "errors"), arr(a, "shots"), arr(b, "errors"), arr(b, "shots"), seed=a)
        crossings[f"{a}-{b}"] = None if r is None else dict(p_cross=r[0], err=r[1])
        print(f"crossing d={a} vs d={b}: {r}")

    lam = {}
    for p in (0.002, 0.003, 0.004):
        row = {}
        for a, b in ((3, 5), (5, 7), (7, 9)):
            ka, na = tab[(a, p)]["errors"], tab[(a, p)]["shots"]
            kb, nb = tab[(b, p)]["errors"], tab[(b, p)]["shots"]
            ea = float(per_round(ka / na, a)); eb = float(per_round(kb / nb, b))
            L = ea / eb
            rel = np.sqrt(1 / ka + 1 / kb)  # first-order binomial error on the ratio
            row[f"{a}->{b}"] = dict(Lambda=L, err=L * rel, eps_a=ea, eps_b=eb, ka=ka, kb=kb)
        lam[str(p)] = row
        print(f"p={p}: " + ", ".join(f"L{k}={v['Lambda']:.2f}+/-{v['err']:.2f}" for k, v in row.items()))

    # ---- figure
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    cols = {3: "#0072B2", 5: "#D55E00", 7: "#009E73", 9: "#CC79A7"}
    for d in DISTS:
        k, n = arr(d, "errors"), arr(d, "shots")
        e = per_round(k / n, d)
        lo = per_round(np.array([wilson(int(a), int(b))[0] for a, b in zip(k, n)]), d)
        hi = per_round(np.array([wilson(int(a), int(b))[1] for a, b in zip(k, n)]), d)
        ax.errorbar(PS, e, yerr=[e - lo, hi - e], fmt="-o", ms=4, capsize=2, color=cols[d], label=f"d = {d}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("physical error rate p"); ax.set_ylabel("logical error per round")
    ax.set_title("Rotated surface code memory, uniform circuit-level noise\n(Stim + Sinter + PyMatching; 95% Wilson bars)")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "surface_code_threshold.png", dpi=200); plt.close(fig)

    (OUT / "m1_4_1_5.json").write_text(json.dumps(dict(rows=rows, crossings=crossings, Lambda=lam,
                                                       noise_model="uniform p: after-Clifford depol, before-round data depol, measure flip, reset flip",
                                                       rounds="d"), indent=2))
    # Honest assertions: below threshold larger codes must win.
    assert lam["0.002"]["3->5"]["Lambda"] > 1 and lam["0.002"]["5->7"]["Lambda"] > 1
    print("[OK] m1_4_1_5")


if __name__ == "__main__":
    main()
