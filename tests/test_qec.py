"""Regression tests for Project 1. Run from the project root:  python -m unittest discover -s tests -v"""
import itertools
import sys
import unittest
from math import sqrt
from pathlib import Path

import numpy as np
import pymatching
import stim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qeclib import (CodeCapacitySim, CustomRepDecoder, crossing, gf2_rank, per_round, rep_bruteforce,
                    rep_ideal_failure, rep_pymatching, rep_syndrome, rotated_css_code, wilson)


def surface_circuit(d, p):
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                                  after_clifford_depolarization=p, before_round_data_depolarization=p,
                                  before_measure_flip_probability=p, after_reset_flip_probability=p)


def circuit_failures(d, p, shots):
    c = surface_circuit(d, p)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    det, obs = c.compile_detector_sampler(seed=7).sample(shots, separate_observables=True)
    return int(np.sum(np.any(m.decode_batch(det) != obs, axis=1)))


class TestZeroNoise(unittest.TestCase):
    def test_zero_noise_circuit_level(self):
        for d in (3, 5):
            self.assertEqual(circuit_failures(d, 0.0, 2000), 0)

    def test_zero_noise_code_capacity(self):
        for mode in ("css", "xzzx"):
            for d in (3, 7):
                self.assertEqual(CodeCapacitySim(d, mode, 0.0 + 1e-15, 10.0, seed=1).run(2000), 0)


class TestCodeStructure(unittest.TestCase):
    def test_stabilizers_commute_and_one_logical_qubit(self):
        for d in (3, 5, 7, 9):
            Hx, Hz, Lx, Lz, _ = rotated_css_code(d)
            n = d * d
            self.assertEqual(int(((Hx @ Hz.T) % 2).sum()), 0)
            self.assertEqual(Hx.shape[0] + Hz.shape[0], n - 1)
            self.assertEqual(n - gf2_rank(Hx) - gf2_rank(Hz), 1)
            self.assertEqual(int(((Hx @ Lz) % 2).sum()), 0)
            self.assertEqual(int(((Hz @ Lx) % 2).sum()), 0)
            self.assertEqual(int(Lx @ Lz) % 2, 1)
            self.assertEqual((int(Lx.sum()), int(Lz.sum())), (d, d))


class TestRepetitionDecoder(unittest.TestCase):
    def test_exhaustive_agreement_with_bruteforce_and_pymatching(self):
        for d in (3, 5, 7):
            dec, bf, pm = CustomRepDecoder(d), rep_bruteforce(d), rep_pymatching(d)
            for bits in itertools.product((0, 1), repeat=d):
                e = np.array(bits, dtype=np.uint8)
                s = rep_syndrome(e)
                c1, c2, c3 = dec.decode(s), bf[s.tobytes()], np.asarray(pm.decode(s), dtype=np.uint8)
                self.assertEqual(c1.sum(), c2.sum())
                self.assertEqual(c2.sum(), c3.sum())
                self.assertEqual((e ^ c1)[0], (e ^ c2)[0])
                self.assertEqual((e ^ c1)[0], (e ^ c3)[0])

    def test_matches_exact_failure_rate(self):
        d, p, shots = 5, 0.1, 40000
        rng = np.random.default_rng(5)
        dec = CustomRepDecoder(d)
        e = (rng.random((shots, d)) < p).astype(np.uint8)
        fails = sum(int((e[i] ^ dec.decode(rep_syndrome(e[i])))[0]) for i in range(shots))
        ideal = rep_ideal_failure(d, p)
        self.assertLess(abs(fails - shots * ideal), 4 * sqrt(shots * ideal * (1 - ideal)))


class TestSimulatorsAgainstTheory(unittest.TestCase):
    def test_xzzx_infinite_bias_is_a_repetition_code(self):
        d, p, shots = 5, 0.3, 40000
        k = CodeCapacitySim(d, "xzzx", p, 1e6, seed=11).run(shots)
        ideal = rep_ideal_failure(d, p)
        self.assertLess(abs(k - shots * ideal), 4 * sqrt(shots * ideal * (1 - ideal)))

    def test_css_below_threshold_improves_with_distance(self):
        rates = [CodeCapacitySim(d, "css", 0.05, 1e6, seed=3).run(20000) / 20000 for d in (3, 7, 11)]
        self.assertGreater(rates[0], rates[1])
        self.assertGreater(rates[1], rates[2])

    def test_circuit_level_below_threshold_improves_with_distance(self):
        self.assertGreater(circuit_failures(3, 0.002, 100000), 2 * circuit_failures(5, 0.002, 100000))

    def test_circuit_level_above_threshold_gets_worse(self):
        self.assertLess(circuit_failures(3, 0.015, 20000), circuit_failures(7, 0.015, 20000))


class TestHelpers(unittest.TestCase):
    def test_crossing_recovers_known_intersection(self):
        n = 10**9  # huge shots -> negligible sampling noise
        ps2 = np.linspace(0.02, 0.08, 13)
        x = ps2 / 0.06  # curves cross at p = 0.06
        ea, eb = 0.3 * x**2, 0.3 * x**4
        c = crossing(ps2, np.round(ea * n).astype(np.int64), n, np.round(eb * n).astype(np.int64), n)
        self.assertAlmostEqual(c[0], 0.06, delta=0.005)

    def test_wilson_and_per_round(self):
        lo, hi = wilson(10, 1000)
        self.assertTrue(lo < 0.01 < hi)
        self.assertAlmostEqual(float(per_round(0.0, 5)), 0.0)
        self.assertAlmostEqual(float(per_round(0.5 * (1 - (1 - 0.02) ** 5), 5)), 0.01, places=10)


if __name__ == "__main__":
    unittest.main()
