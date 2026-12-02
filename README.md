# Rotated Surface Code Benchmarks & XZZX Biased-Noise Resilience

A simulation and statistical benchmarking framework evaluating fault-tolerant quantum memories across two clearly separated noise regimes:

1. **Circuit-Level Uniform Noise:** Rotated surface-code quantum memories ($d \in \{3, 5, 7, 9\}$, $R = d$ syndrome extraction rounds) simulated with `Stim`, `Sinter`, and `PyMatching` to extract adjacent-distance threshold crossings and error-suppression factors ($\Lambda$).
2. **Code-Capacity $Z$-Biased Pauli Noise:** Comparative threshold analysis of standard CSS versus XZZX rotated surface codes ($d \in \{7, 11, 15\}$, perfect syndrome extraction) across noise biases $\eta \in [0.5, 1000]$ using independent matching decoders.

All quantitative results, tables, and figures in `Project1_Report.pdf` are programmatically generated from raw JSON simulation outputs with automated unit tests and deterministic verification baselines.

---

## Architecture & Methodology

### 1. Stabilizer Verification & Custom MWPM Decoder
* **Tableau Verification:** Exact Pauli stabilizer expectations $\langle\psi\vert{}S_i\vert{}\psi\rangle$ on Bell and GHZ states verified via explicit NumPy linear algebra against `Stim` tableau simulations, alongside noisy 3-qubit GHZ parity checks ($200{,}000$ shots).
* **From-Scratch MWPM Decoder:** Implemented an Edmonds' blossom Minimum-Weight Perfect Matching (MWPM) decoder in `NetworkX` (`networkx.min_weight_matching`) for distance-$d$ repetition codes using weighted active-detector graphs and private boundary nodes.
* **Decoder Validation:**
  * *Exhaustive:* **0 mismatches** across all **680 error patterns** ($d \in \{3, 5, 7, 9\}$) against an exact brute-force minimum-weight solver and `PyMatching`.
  * *Monte Carlo:* **0 mismatches** across **380,000 shots** on identical syndromes against `PyMatching`, matching exact majority-vote analytical failure rates.

### 2. Circuit-Level Rotated Surface Code Memory
* **Layout & Noise Model:** Simulates `surface_code:rotated_memory_z` circuits ($2d^2 - 1$ physical qubits: $d^2$ data, $d^2 - 1$ check) over $R = d$ rounds with uniform single-parameter physical error rate $p \in [0.002, 0.012]$ covering Clifford gate depolarization, pre-round data depolarization, measurement flips, and reset flips.
* **Statistical Estimation:** Per-round logical failure rates are computed as $\epsilon_{\text{round}} = \frac{1}{2}[1 - (1 - 2P)^{1/R}]$ with Wilson 95% confidence intervals. Threshold crossings are extracted via linear interpolation with 400-iteration binomial resampling bootstraps.

### 3. Biased-Noise Code-Capacity Model (CSS vs. XZZX)
* **Pauli Bias Parameterization:** Defines noise bias $\eta = p_Z / (p_X + p_Y)$ with $p_X = p_Y = p / [2(\eta + 1)]$ and $p_Z = p\eta / (\eta + 1)$, where $\eta = 0.5$ corresponds to unbiased depolarizing noise.
* **XZZX Deformation:** Implemented as the rotated CSS lattice conjugated by Hadamard transformations on the odd $(r+c)$ sublattice ($X \leftrightarrow Z$), mapping pure $Z$ errors onto 1D diagonal chains and decoded via two independent `PyMatching` graphs with marginal edge weights $\ln[(1-m)/m]$.

---

## Summary of Quantitative Results

### Circuit-Level Thresholds & Error Suppression ($\Lambda$)
* **Adjacent-Distance Threshold Crossings:**
  * $d = 3 \text{ vs. } 5$: **$0.62 \pm 0.02\%$**
  * $d = 5 \text{ vs. } 7$: **$0.74 \pm 0.02\%$**
  * $d = 7 \text{ vs. } 9$: **$0.77 \pm 0.05\%$**
* **Suppression Factor ($\Lambda_{d \to d+2} = \epsilon_d / \epsilon_{d+2}$):**

| Physical Error Rate ($p$) | $\Lambda_{3 \to 5}$ | $\Lambda_{5 \to 7}$ | $\Lambda_{7 \to 9}$ |
| :--- | :---: | :---: | :---: |
| **0.002** | $4.55 \pm 0.20$ | $5.05 \pm 0.23$ | $4.58 \pm 0.33$ |
| **0.003** | $3.05 \pm 0.14$ | $3.77 \pm 0.17$ | $3.12 \pm 0.14$ |
| **0.004** | $2.36 \pm 0.11$ | $2.71 \pm 0.12$ | $2.33 \pm 0.10$ |

### Code-Capacity $Z$-Biased Thresholds ($d = 11 \text{ vs. } 15$ Crossing)
Under independent matching, the standard CSS threshold saturates near $\sim 10\%$ at high bias, whereas the XZZX code reaches **$44.41 \pm 1.07\%$** at $\eta = 100$ (a **$4.41\times$** improvement over CSS). For $\eta \ge 300$, no crossing occurs below the $49\%$ scan ceiling and points are reported as unresolved.

| Noise Bias ($\eta$) | Standard CSS ($p_c, \%$) | XZZX ($p_c, \%$) | Advantage (XZZX / CSS) |
| :--- | :---: | :---: | :---: |
| **0.5** *(unbiased)* | $14.66 \pm 0.29$ | $14.99 \pm 0.20$ | $1.02\times$ |
| **1** | $14.15 \pm 0.16$ | $16.84 \pm 0.24$ | $1.19\times$ |
| **3** | $11.27 \pm 0.26$ | $21.08 \pm 0.67$ | $1.87\times$ |
| **10** | $10.49 \pm 0.38$ | $26.65 \pm 0.43$ | $2.54\times$ |
| **30** | $9.96 \pm 0.13$ | $32.14 \pm 0.60$ | $3.23\times$ |
| **100** | $10.07 \pm 0.25$ | **$44.41 \pm 1.07$** | **$4.41\times$** |
| **300** | $10.43 \pm 0.24$ | Unresolved ($>49\%$) | — |
| **1000** | $9.98 \pm 0.19$ | Unresolved ($>49\%$) | — |

---

## Repository Structure

```text
├── qeclib.py                          # Core library: CodeCapacitySim, per-round error, bootstrap crossing finder
├── m1_0_stim_basics.py                # Stim tableau basics & noisy 3-qubit GHZ parity verification
├── m1_1_stabilizer_verification.py    # Exact NumPy vs. Stim Pauli stabilizer expectation checks
├── m1_2_repetition_code_memory.py     # Circuit-level repetition-code log-log scaling benchmarks
├── m1_3_custom_mwpm_decoder.py        # From-scratch NetworkX MWPM decoder & exhaustive/MC validation
├── m1_4_1_5_surface_code_threshold.py # Rotated surface-code circuit-level sweeps (d = 3..9)
├── m1_6_1_7_xzzx_biased_noise.py      # CSS vs. XZZX Z-biased code-capacity sweeps (d = 7..15)
├── tests/
│   └── test_qec.py                    # 11 unit & regression tests (zero-noise, stabilizer checks, decoder parity)
├── report/
│   ├── build_numbers.py               # Automated LaTeX table and quantitative claim generator from JSON outputs
│   └── report.tex                     # LaTeX source for the technical report
├── figures/
│   ├── surface_code_threshold.png     # Circuit-level logical error per round vs. p (d = 3..9)
│   ├── xzzx_biased_noise_threshold.png# Code-capacity threshold vs. bias eta (CSS vs. XZZX)
│   └── xzzx_crossing_curves_eta100.png# Raw logical failure rate crossings at eta = 100
├── results/                           # Raw JSON simulation outputs (m1_0.json .. m1_6_1_7.json)
├── run_all.sh                         # End-to-end simulation, reporting, and compilation script
├── requirements.txt                   # Python package dependencies
└── Project1_Report.pdf                # Compiled technical report
```

---

## Installation & Reproducibility

### Prerequisites
* Python 3.10+
* `stim`, `sinter`, `pymatching`, `numpy`, `scipy`, `networkx`, `matplotlib`

### Setup
```bash
git clone [https://github.com/anveshshekhar/surface-code-qec-benchmark.git](https://github.com/anveshshekhar/surface-code-qec-benchmark.git)
cd surface-code-qec-benchmark
pip install -r requirements.txt
```

### Running Unit & Regression Tests
Execute the 11 verification tests covering zero-noise sanity checks, stabilizer commutation structure, exhaustive MWPM decoder parity, and crossing interpolation:
```bash
python -m unittest discover -s tests -v
```

### Reproducing Simulations & Report Figures
Run the full pipeline from simulation to JSON artifact generation:
```bash
bash run_all.sh
```
* **Reproducibility Note:** Deterministic seeds are configured for `m1_0` (`1, 2, 3`), `m1_3` (`42 + d`), and `CodeCapacitySim` (derived from `mode`, `eta`, `d`, and grid index). Circuit-level `Sinter` Monte Carlo sampling runs unseeded for multi-worker throughput and reproduces statistically within the reported Wilson 95% intervals.

---

## Scope & Limitations
* **Regime Separation:** Circuit-level thresholds ($\sim 0.6\text{--}0.8\%$) include noisy gates, resets, and measurements, whereas code-capacity thresholds ($\sim 10\text{--}45\%$) assume noiseless syndrome extraction; the two regimes are not directly comparable.
* **Noise Idealizations:** The circuit-level model uses uniform depolarizing noise with $R = d$ rounds and omits $T_1/T_2$ idle relaxation, leakage out of the computational subspace, crosstalk, and non-Pauli coherent errors.
* **Decoder Scope:** Code-capacity benchmarks use two independent matching graphs that treat $Y$ errors as uncorrelated $X$ and $Z$ events; correlation-aware decoders could further improve finite-bias performance.

---

## References
1. E. Dennis, A. Kitaev, A. Landahl, and J. Preskill, *"Topological quantum memory,"* J. Math. Phys. **43**, 4452–4505 (2002).
2. A. G. Fowler, M. Mariantoni, J. M. Martinis, and A. N. Cleland, *"Surface codes: Towards practical large-scale quantum computation,"* Phys. Rev. A **86**, 032324 (2012).
3. C. Gidney, *"Stim: a fast stabilizer circuit simulator,"* Quantum **5**, 497 (2021).
4. O. Higgott and C. Gidney, *"Sparse Blossom: correcting a million errors per core second with minimum-weight matching,"* Quantum **9**, 1600 (2025).
5. Google Quantum AI and Collaborators, *"Quantum error correction below the surface code threshold,"* Nature (2024); arXiv:2408.13687.
6. J. P. Bonilla Ataides, D. K. Tuckett, S. D. Bartlett, S. T. Flammia, and B. J. Brown, *"The XZZX surface code,"* Nat. Commun. **12**, 2172 (2021).
7. D. K. Tuckett, S. D. Bartlett, and S. T. Flammia, *"Ultrahigh error threshold for surface codes with biased noise,"* Phys. Rev. Lett. **120**, 050505 (2018).
8. B. M. Terhal, *"Quantum error correction for quantum memories,"* Rev. Mod. Phys. **87**, 307–346 (2015).
