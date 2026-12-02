# Project 1: Surface-code memory and the XZZX code under biased noise

Two noise regimes are kept strictly separate:
* **Circuit-level, uniform noise** (rotated surface code, Stim + Sinter + PyMatching): `m1_4_1_5`, repetition-code checks `m1_2`.
* **Code-capacity, Z-biased Pauli noise** (CSS vs XZZX, independent matching, NumPy + PyMatching): `m1_6_1_7`.

The full write-up is `Project1_Report.pdf` (LaTeX source in `report/`). Every number in it is generated from `results/*.json`.

## Contents
| File | Purpose |
|---|---|
| `qeclib.py` | Shared library: repetition-code decoders (custom NetworkX MWPM, brute force, PyMatching), rotated CSS code, code-capacity simulator (CSS and XZZX), Wilson intervals, `per_round`, threshold-crossing finder |
| `m1_0_stim_basics.py` | Stim Bell/GHZ sampling; noisy GHZ parity vs analytic value |
| `m1_1_stabilizer_verification.py` | Exact NumPy stabilizer expectations vs Stim tableau |
| `m1_2_repetition_code_memory.py` | Circuit-level repetition-code memory, effective log-log slopes |
| `m1_3_custom_mwpm_decoder.py` | From-scratch NetworkX MWPM decoder validated exhaustively and by Monte Carlo |
| `m1_4_1_5_surface_code_threshold.py` | Rotated surface code, d = 3-9: threshold crossings and Lambda |
| `m1_6_1_7_xzzx_biased_noise.py` | CSS vs XZZX thresholds vs bias eta (d = 7, 11, 15) |
| `tests/test_qec.py` | 11 regression tests |
| `results/`, `figures/` | JSON outputs and plots produced by the scripts |
| `report/` | `report.tex` + `build_numbers.py` (generates the numbers/tables from the JSON) |

## Run
```
pip install -r requirements.txt
./run_all.sh                      # all scripts, tests, and the report (about 15 min on 2 cores)
python -m unittest discover -s tests -v
```
Rebuild only the report (needs `pdflatex`):
```
cd report && python build_numbers.py ../results . && pdflatex report.tex && pdflatex report.tex
```
Re-draw the XZZX figures and sanity checks from the saved JSON without re-sampling:
`python m1_6_1_7_xzzx_biased_noise.py --finalize`

## Headline results (from `results/`)
* Rotated surface code, circuit-level uniform noise, rounds = d: threshold crossings 0.62 +/- 0.02 % (d 3-5), 0.74 +/- 0.02 % (5-7), 0.77 +/- 0.05 % (7-9), still drifting up with d.
  Lambda = 4.55-5.05 at p = 0.2 %, 3.05-3.77 at p = 0.3 %, 2.33-2.71 at p = 0.4 %.
* Code capacity: CSS crossing falls from 14.66 % (eta = 0.5, unbiased depolarizing) to about 10 % at high bias; XZZX rises to 44.41 +/- 1.07 % at eta = 100.
  For eta >= 300 no XZZX crossing is observed below 49 %: reported as unresolved, not as 50 %.

## Notes
* Unbiased depolarizing noise is eta = 0.5. At eta = 0.5 XZZX and CSS are statistically identical in this decoder.
* The independent X/Z matching decoder ignores Y correlations; a decoder that exploits them could do better.
* Sinter sampling is not seeded, so circuit-level numbers reproduce statistically, not bit-for-bit. `CodeCapacitySim` and the decoder tests use fixed seeds.
* The hardware comparison (Google Quantum AI, doi 10.1038/s41586-024-08449-y) is context only; the uniform noise model does not isolate any individual hardware error mechanism.
