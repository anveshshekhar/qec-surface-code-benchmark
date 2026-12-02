"""Milestone 1.0 - Stim basics: Bell and GHZ sampling, noisy GHZ vs an analytic prediction."""
import json
from math import sqrt
from pathlib import Path

import numpy as np
import stim

OUT = Path(__file__).parent / "results"


def main(shots=200_000, p=0.05):
    OUT.mkdir(exist_ok=True)
    bell = stim.Circuit("R 0 1\nH 0\nCX 0 1\nM 0 1")
    s = bell.compile_sampler(seed=1).sample(shots)
    match = float(np.mean(s[:, 0] == s[:, 1]))
    frac00 = float(np.mean(~s[:, 0]))
    assert match == 1.0, "Bell outcomes must be perfectly correlated"
    assert abs(frac00 - 0.5) < 4 * sqrt(0.25 / shots)

    ghz = stim.Circuit("R 0 1 2\nH 0\nCX 0 1\nCX 1 2\nM 0 1 2")
    g = ghz.compile_sampler(seed=2).sample(shots)
    clean = float(np.mean((g[:, 0] == g[:, 1]) & (g[:, 1] == g[:, 2])))
    assert clean == 1.0

    noisy = stim.Circuit(f"R 0 1 2\nH 0\nCX 0 1\nCX 1 2\nDEPOLARIZE1({p}) 0 1 2\nM 0 1 2")
    n = noisy.compile_sampler(seed=3).sample(shots)
    meas = float(np.mean((n[:, 0] == n[:, 1]) & (n[:, 1] == n[:, 2])))
    # DEPOLARIZE1(p): a bit flip (X or Y) occurs with probability q = 2p/3 per qubit.
    # All three outcomes agree iff the flip pattern is 000 or 111.
    q = 2 * p / 3
    pred = (1 - q) ** 3 + q**3
    sigma = sqrt(pred * (1 - pred) / shots)
    assert abs(meas - pred) < 4 * sigma, (meas, pred, sigma)

    ref = noisy.reference_sample()
    res = dict(shots=shots, p=p, bell_match=match, bell_frac00=frac00, ghz_clean_parity=clean,
               ghz_noisy_parity_measured=meas, ghz_noisy_parity_analytic=pred, sigma=sigma,
               reference_sample=[int(b) for b in ref])
    (OUT / "m1_0.json").write_text(json.dumps(res, indent=2))
    print(f"Bell match {match:.4f} | GHZ clean {clean:.4f} | noisy GHZ {meas:.5f} vs analytic {pred:.5f} (4 sigma = {4*sigma:.5f})")
    print("[OK] m1_0")


if __name__ == "__main__":
    main()
