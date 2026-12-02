"""Shared library for Project 1: repetition-code decoders and rotated CSS surface code."""
import itertools
from math import comb

import networkx as nx
import numpy as np
import pymatching
import scipy.sparse as sp
from scipy.stats import norm


# ----------------------------------------------------------------- statistics
def wilson(k, n, conf=0.95):
    """Wilson score interval (low, high) for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    z = norm.ppf(1 - (1 - conf) / 2)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    m = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - m), min(1.0, c + m)


def per_round(P, rounds):
    """Per-round logical error from whole-experiment failure probability P."""
    P = np.minimum(np.asarray(P, dtype=float), 0.5)
    return 0.5 * (1.0 - (1.0 - 2.0 * P) ** (1.0 / rounds))


# ------------------------------------------------- 1D repetition code (d odd)
def rep_syndrome(e):
    e = np.asarray(e, dtype=np.uint8)
    return e[..., :-1] ^ e[..., 1:]


def rep_ideal_failure(d, p):
    """Exact failure probability of minimum-weight decoding (= majority vote) for odd d."""
    return sum(comb(d, k) * p**k * (1 - p) ** (d - k) for k in range((d + 1) // 2, d + 1))


class CustomRepDecoder:
    """From-scratch MWPM decoder for the distance-d bit-flip repetition code.

    Detector i compares data qubits i and i+1 (i = 0..d-2). Standard boundary trick:
    every active detector gets a private boundary copy; boundary copies are joined
    pairwise with weight 0, so any number of detectors may match to a boundary.
    """

    def __init__(self, d):
        self.d = d

    def decode(self, syndrome):
        d = self.d
        act = [int(i) for i in np.flatnonzero(syndrome)]
        corr = np.zeros(d, dtype=np.uint8)
        if not act:
            return corr
        G = nx.Graph()
        for i in act:
            for j in act:
                if i < j:
                    G.add_edge(("d", i), ("d", j), weight=j - i)
            G.add_edge(("d", i), ("b", i), weight=min(i + 1, d - 1 - i))
        for i, j in itertools.combinations(act, 2):
            G.add_edge(("b", i), ("b", j), weight=0)
        for u, v in nx.min_weight_matching(G):
            if u[0] == "b" and v[0] == "b":
                continue
            if u[0] == "d" and v[0] == "d":
                a, b = sorted((u[1], v[1]))
                corr[a + 1 : b + 1] ^= 1
            else:
                i = u[1] if u[0] == "d" else v[1]
                if i + 1 <= d - 1 - i:
                    corr[: i + 1] ^= 1
                else:
                    corr[i + 1 :] ^= 1
        return corr


def rep_pymatching(d):
    """PyMatching graph for the same code: detector i <-> qubits i, i+1; fault id = qubit."""
    m = pymatching.Matching()
    m.add_boundary_edge(0, fault_ids={0})
    for q in range(1, d - 1):
        m.add_edge(q - 1, q, fault_ids={q})
    m.add_boundary_edge(d - 2, fault_ids={d - 1})
    return m


def rep_bruteforce(d):
    """Exact minimum-weight decoding table: syndrome bytes -> lightest error."""
    best = {}
    for bits in itertools.product((0, 1), repeat=d):
        e = np.array(bits, dtype=np.uint8)
        key = rep_syndrome(e).tobytes()
        if key not in best or e.sum() < best[key].sum():
            best[key] = e
    return best


# ------------------------------------------------ rotated CSS surface code
def rotated_css_code(d):
    """Rotated surface code, d odd, qubit index q = r*d + c.

    Returns Hx, Hz (dense uint8), Lx (X on column 0), Lz (Z on row 0), coords.
    X-type half-faces sit on top/bottom edges, Z-type half-faces on left/right edges.
    """
    assert d % 2 == 1 and d >= 3
    n = d * d
    xs, zs = [], []
    for r in range(-1, d):
        for c in range(-1, d):
            qs = [rr * d + cc for rr, cc in ((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1))
                  if 0 <= rr < d and 0 <= cc < d]
            typ = "Z" if (r + c) % 2 == 0 else "X"
            if len(qs) == 4:
                (zs if typ == "Z" else xs).append(qs)
            elif len(qs) == 2:
                if r in (-1, d - 1) and typ == "X":
                    xs.append(qs)
                elif c in (-1, d - 1) and typ == "Z":
                    zs.append(qs)
    Hx = np.zeros((len(xs), n), dtype=np.uint8)
    Hz = np.zeros((len(zs), n), dtype=np.uint8)
    for i, qs in enumerate(xs):
        Hx[i, qs] = 1
    for i, qs in enumerate(zs):
        Hz[i, qs] = 1
    Lz = np.zeros(n, dtype=np.uint8)
    Lz[[0 * d + c for c in range(d)]] = 1
    Lx = np.zeros(n, dtype=np.uint8)
    Lx[[r * d + 0 for r in range(d)]] = 1
    coords = np.array([(q // d, q % d) for q in range(n)])
    return Hx, Hz, Lx, Lz, coords


def gf2_rank(M):
    M = M.copy().astype(np.uint8)
    rank = 0
    rows, cols = M.shape
    for c in range(cols):
        piv = None
        for r in range(rank, rows):
            if M[r, c]:
                piv = r
                break
        if piv is None:
            continue
        M[[rank, piv]] = M[[piv, rank]]
        for r in range(rows):
            if r != rank and M[r, c]:
                M[r] ^= M[rank]
        rank += 1
    return rank


class CodeCapacitySim:
    """Code-capacity Monte Carlo for the rotated surface code with independent X/Z matching.

    mode='css'  : standard surface code under Pauli noise (pX,pY,pZ) on every qubit.
    mode='xzzx' : XZZX code. It is the CSS code conjugated by Hadamards on the odd
                  sublattice ((r+c) odd), so under Z-biased noise the odd qubits see
                  X-biased noise in the CSS frame. Decoding is matching on the two CSS
                  check graphs with per-qubit marginal weights (Y treated as X and Z).
    p is the TOTAL single-qubit error probability pX+pY+pZ;
    bias eta = pZ/(pX+pY) with pX = pY.
    """

    def __init__(self, d, mode, p, eta, seed):
        self.d, self.mode = d, mode
        Hx, Hz, Lx, Lz, coords = rotated_css_code(d)
        self.Hx, self.Hz, self.Lx, self.Lz = Hx, Hz, Lx, Lz
        n = d * d
        pz = p * eta / (eta + 1.0)
        px = py = p / (2.0 * (eta + 1.0))
        self.pz_q = np.full(n, pz)
        self.px_q = np.full(n, px)
        self.py_q = np.full(n, py)
        if mode == "xzzx":
            odd = (coords.sum(axis=1) % 2) == 1
            self.pz_q[odd], self.px_q[odd] = px, pz  # Hadamard swaps X<->Z
        elif mode != "css":
            raise ValueError(mode)
        self.rng = np.random.default_rng(seed)
        eps = 1e-12
        mz = np.clip(self.pz_q + self.py_q, eps, 1 - eps)  # marginal prob of a Z component
        mx = np.clip(self.px_q + self.py_q, eps, 1 - eps)
        # Z components are detected by X checks; their logical effect is on Lx.
        self.m_z = pymatching.Matching.from_check_matrix(
            sp.csc_matrix(Hx), weights=np.log((1 - mz) / mz), faults_matrix=sp.csc_matrix(Lx[None, :]))
        self.m_x = pymatching.Matching.from_check_matrix(
            sp.csc_matrix(Hz), weights=np.log((1 - mx) / mx), faults_matrix=sp.csc_matrix(Lz[None, :]))

    def run(self, shots):
        n = self.d * self.d
        u = self.rng.random((shots, n))
        z_only = u < self.pz_q
        x_only = (u >= self.pz_q) & (u < self.pz_q + self.px_q)
        y = (u >= self.pz_q + self.px_q) & (u < self.pz_q + self.px_q + self.py_q)
        ez = (z_only | y).astype(np.uint8)
        ex = (x_only | y).astype(np.uint8)
        sx = (ez @ self.Hx.T) % 2  # X checks see Z errors
        sz = (ex @ self.Hz.T) % 2
        pred_z = self.m_z.decode_batch(sx.astype(np.uint8))[:, 0]
        pred_x = self.m_x.decode_batch(sz.astype(np.uint8))[:, 0]
        act_z = (ez @ self.Lx) % 2
        act_x = (ex @ self.Lz) % 2
        fail = (pred_z != act_z) | (pred_x != act_x)
        return int(fail.sum())


# ------------------------------------------------------- threshold crossing
def crossing(ps, ka, na, kb, nb, boots=400, seed=0):
    """Crossing of logical-error curves eps_a(p) (smaller d) and eps_b(p) (larger d).

    Below threshold eps_a > eps_b. Returns (p_cross, std_err) from linear interpolation of the
    difference at the first + -> - sign change, or None if the curves do not cross on the grid.
    std_err comes from binomial resampling of the counts.
    """
    ps = np.asarray(ps, dtype=float)
    na, nb = np.asarray(na), np.asarray(nb)
    rng = np.random.default_rng(seed)

    def one(ka_, kb_):
        diff = np.asarray(ka_) / na - np.asarray(kb_) / nb
        for i in range(len(ps) - 1):
            if diff[i] > 0 and diff[i + 1] <= 0:
                t = diff[i] / (diff[i] - diff[i + 1])
                return ps[i] + t * (ps[i + 1] - ps[i])
        return None

    est = one(ka, kb)
    if est is None:
        return None
    ea, eb = np.asarray(ka) / na, np.asarray(kb) / nb
    samples = []
    for _ in range(boots):
        v = one(rng.binomial(na, ea), rng.binomial(nb, eb))
        if v is not None:
            samples.append(v)
    err = float(np.std(samples)) if len(samples) > 20 else float("nan")
    return float(est), err
