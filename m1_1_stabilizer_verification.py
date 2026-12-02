"""Milestone 1.1 - exact NumPy stabilizer expectations, cross-checked against Stim's tableau."""
import json
from pathlib import Path

import numpy as np
import stim

OUT = Path(__file__).parent / "results"
I2 = np.eye(2)
PAULI = {"I": I2, "X": np.array([[0, 1], [1, 0]]), "Z": np.array([[1, 0], [0, -1]]),
         "Y": np.array([[0, -1j], [1j, 0]])}


def op(s):
    m = np.eye(1)
    for ch in s:
        m = np.kron(m, PAULI[ch])
    return m


def expectation(psi, s):
    return float(np.real(np.vdot(psi, op(s) @ psi)))


def main():
    OUT.mkdir(exist_ok=True)
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = ghz[7] = 1 / np.sqrt(2)
    cases = [("Bell", bell, "XX", "ZZ", "ZI", "YY"), ("GHZ", ghz, "ZZI", "IZZ", "XXX", "ZII", "XYY")]
    sims = {"Bell": stim.TableauSimulator(), "GHZ": stim.TableauSimulator()}
    sims["Bell"].h(0); sims["Bell"].cx(0, 1)
    sims["GHZ"].h(0); sims["GHZ"].cx(0, 1); sims["GHZ"].cx(1, 2)
    rows = []
    for name, psi, *paulis in cases:
        for P in paulis:
            a = expectation(psi, P)
            b = float(sims[name].peek_observable_expectation(stim.PauliString(P)))
            rows.append(dict(state=name, pauli=P, numpy=round(a, 12), stim=b))
            assert abs(a - b) < 1e-9, (name, P, a, b)
            print(f"{name:5s} <{P:3s}> numpy={a:+.4f} stim={b:+.0f}")
    (OUT / "m1_1.json").write_text(json.dumps(rows, indent=2))
    print("[OK] m1_1: NumPy and Stim agree on every expectation (stabilizers = +1, others 0 or -1)")


if __name__ == "__main__":
    main()
