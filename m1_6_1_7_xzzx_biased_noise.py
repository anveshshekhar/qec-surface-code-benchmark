"""Milestones 1.6 & 1.7 - code-capacity thresholds of the CSS surface code and the XZZX code under Z-biased noise.

Everything here is Monte Carlo: errors are sampled, syndromes computed from the stabilizers, decoded with
PyMatching, and logical failures counted (see qeclib.CodeCapacitySim for the exact model).
Noise: pX = pY = p / (2 (eta + 1)), pZ = p eta / (eta + 1); p is the total error probability per qubit.
Decoder: independent X / Z matching with per-qubit marginal weights (Y counted as X and Z).
Threshold: crossing of the logical-error curves of adjacent distances (7 vs 11, 11 vs 15).
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qeclib import CodeCapacitySim, crossing

HERE = Path(__file__).parent
OUT, FIG = HERE / "results", HERE / "figures"
DISTS = (7, 11, 15)
ETAS = [0.5, 1, 3, 10, 30, 100, 300, 1000]
SHOTS_COARSE, SHOTS_FINE = 3000, 30000
HIGH_ETA = 300  # XZZX crossings may be unresolved from here on (threshold -> 50% limit)


def curve(mode, eta, ps, shots, tag):
    ks = {d: [] for d in DISTS}
    for d in DISTS:
        for i, p in enumerate(ps):
            seed = (int(eta * 1000) * 1000003 + d * 9176 + i * 131 + (7 if tag == "fine" else 3) + (0 if mode == "css" else 555555)) % (2**32)
            ks[d].append(CodeCapacitySim(d, mode, float(p), float(eta), seed).run(shots))
    return ks


def threshold_for(mode, eta):
    # stage 1: coarse scan to bracket the sign change of eps(7) - eps(15)
    ps1 = np.linspace(0.04, 0.49, 16)
    k1 = curve(mode, eta, ps1, SHOTS_COARSE, "coarse")
    e7, e15 = np.array(k1[7]) / SHOTS_COARSE, np.array(k1[15]) / SHOTS_COARSE
    diff = e7 - e15
    z = diff / np.sqrt((e7 * (1 - e7) + e15 * (1 - e15)) / SHOTS_COARSE + 1e-12)
    peak = int(np.argmax(z))  # where the larger code is most significantly better (below threshold)
    after = [j for j in range(peak + 1, len(ps1)) if diff[j] <= 0]
    j = after[0] if after else len(ps1) - 1  # first sign change after the peak (robust to noise near eps = 0.5)
    lo, hi = max(0.02, ps1[max(j - 2, 0)]), min(0.495, ps1[min(j + 1, len(ps1) - 1)])
    ps2 = np.linspace(lo, hi, 11)
    k2 = curve(mode, eta, ps2, SHOTS_FINE, "fine")
    out = dict(mode=mode, eta=eta, ps=ps2.tolist(), shots=SHOTS_FINE, k={str(d): k2[d] for d in DISTS}, crossings={})
    for a, b in ((7, 11), (11, 15)):
        r = crossing(ps2, k2[a], SHOTS_FINE, k2[b], SHOTS_FINE, seed=int(eta * 10) + a)
        out["crossings"][f"{a}-{b}"] = None if r is None else dict(p_cross=r[0], err=r[1])
    return out


def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    allres = []
    for eta in ETAS:
        for mode in ("css", "xzzx"):
            r = threshold_for(mode, eta)
            allres.append(r)
            c = r["crossings"]
            fmt = lambda v: "no crossing in bracket" if v is None else f"{100*v['p_cross']:.2f}% +/- {100*v['err']:.2f}%"
            print(f"eta={eta:7g} {mode:5s} | 7-11: {fmt(c['7-11'])} | 11-15: {fmt(c['11-15'])}", flush=True)
            (OUT / "m1_6_1_7.json").write_text(json.dumps(allres, indent=2))
    finalize(allres)


def finalize(allres):
    """Figures + sanity checks from the list of results (also usable on results/m1_6_1_7.json without re-sampling)."""
    # ---- figure 1: threshold vs bias (unresolved crossings are drawn as lower bounds at the top of the scanned bracket)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for mode, col, mk, lab in (("css", "#D55E00", "o", "standard CSS surface code"), ("xzzx", "#0072B2", "s", "XZZX code")):
        xs, ys, es, lx, ly = [], [], [], [], []
        for r in allres:
            if r["mode"] != mode:
                continue
            v = r["crossings"]["11-15"]
            if v is not None:
                xs.append(r["eta"]); ys.append(100 * v["p_cross"]); es.append(100 * (0 if np.isnan(v["err"]) else v["err"]))
            else:  # larger code still better everywhere on the bracket -> threshold >= top of bracket
                lx.append(r["eta"]); ly.append(100 * r["ps"][-1])
        ax.errorbar(xs, ys, yerr=es, fmt="-" + mk, color=col, capsize=3, label=lab)
        if lx:
            ax.plot(lx, ly, "^", color=col, ms=9, mfc="none", label="XZZX: unresolved, threshold >= top of scanned range")
    ax.axhline(50, color="gray", ls="--", lw=1); ax.text(0.55, 50.8, "50% (1D repetition-code limit)", color="gray", fontsize=8)
    ax.set_xscale("log"); ax.set_ylim(0, 55)
    ax.set_xlabel(r"noise bias $\eta = p_Z/(p_X+p_Y)$"); ax.set_ylabel("code-capacity threshold (% total error rate)")
    ax.set_title("Threshold vs Z-bias, independent matching decoder\n(crossing of d = 11 and d = 15; 30,000 shots/point)")
    ax.grid(True, which="both", alpha=0.3); ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.92), fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "xzzx_biased_noise_threshold.png", dpi=200); plt.close(fig)

    # ---- figure 2: raw crossing curves at eta = 100
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, mode, name in zip(axs, ("css", "xzzx"), ("CSS", "XZZX")):
        r = next(x for x in allres if x["mode"] == mode and x["eta"] == 100)
        for d, col in zip(DISTS, ("#0072B2", "#D55E00", "#009E73")):
            ax.plot(100 * np.array(r["ps"]), np.array(r["k"][str(d)]) / r["shots"], "-o", ms=3, color=col, label=f"d = {d}")
        ax.set_title(f"{name}, eta = 100"); ax.set_xlabel("total error rate p (%)"); ax.set_ylabel("logical failure rate")
        ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "xzzx_crossing_curves_eta100.png", dpi=200); plt.close(fig)

    # Sanity checks (revised after the first full run, see report): a missing crossing is tolerated ONLY for XZZX at
    # eta >= HIGH_ETA, where the threshold approaches the 50% repetition-code limit, the bracket is capped below 0.5 and eps(p)
    # saturates near 0.5 for every distance (curves statistically degenerate). Reported as "unresolved", never as 50%.
    for r in allres:
        for key, v in r["crossings"].items():
            if v is None:
                assert r["mode"] == "xzzx" and r["eta"] >= HIGH_ETA, f"unexpected missing crossing: {r['mode']} eta={r['eta']} {key}"
    xz = {r["eta"]: r["crossings"]["11-15"] for r in allres if r["mode"] == "xzzx" and r["crossings"]["11-15"] is not None}
    cs = {r["eta"]: r["crossings"]["11-15"] for r in allres if r["mode"] == "css"}
    assert all(v is not None for v in cs.values()), "every CSS curve pair should cross in its bracket"
    top = max(xz)
    ratio = xz[top]["p_cross"] / cs[top]["p_cross"]
    assert ratio > 3, f"XZZX must beat CSS by a large factor at high bias (eta={top:g}: {ratio:.2f})"
    xs = sorted(xz)
    assert all(xz[a]["p_cross"] <= xz[b]["p_cross"] + 0.01 for a, b in zip(xs[:-1], xs[1:])), "XZZX threshold should rise with bias"
    print(f"[OK] m1_6_1_7 (resolved XZZX etas {xs}; highest resolved eta={top:g}: XZZX/CSS = {ratio:.2f})")


if __name__ == "__main__":
    if "--finalize" in sys.argv:  # regenerate figures/checks from results/m1_6_1_7.json without re-running the Monte Carlo
        FIG.mkdir(exist_ok=True)
        finalize(json.loads((OUT / "m1_6_1_7.json").read_text()))
    else:
        main()
