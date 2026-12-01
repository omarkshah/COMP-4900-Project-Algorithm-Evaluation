"""
CVM (Chakraborty-Vinodchandran-Meel, ESA 2022 / arXiv 2301.10191v2) vs HyperLogLog
experiment harness for the COMP 4900 project.

Usage:
    python cvm_vs_hll.py sanity              # quick correctness check
    python cvm_vs_hll.py space   [--quick]   # E1: error vs memory (equal-bits comparison)
    python cvm_vs_hll.py theory  [--quick]   # E2: theoretical thresh vs observed error / bottom-fail rate
    python cvm_vs_hll.py bias    [--quick]   # E3: bias of |X|/p (paper footnote says it is biased)
    python cvm_vs_hll.py order   [--quick]   # E4: does stream order / distribution matter?
    python cvm_vs_hll.py all     [--quick]

Results go to ./results/*.csv and ./results/*.png
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd

RESULTS = "./experiement3_results"

# ----------------------------------------------------------------------------
# Streams with known ground truth
# ----------------------------------------------------------------------------
def make_stream(kind, m, n, rng):
    """Return (stream as np.uint64 array, true F0)."""
    if kind == "uniform":          # m draws uniform from [n]
        s = rng.integers(0, n, size=m, dtype=np.uint64)
    elif kind == "zipf":           # heavy-tailed: few very frequent items
        s = (rng.zipf(1.2, size=m) % n).astype(np.uint64)
    elif kind == "distinct":       # every element new: F0 = m (worst case for space)
        s = rng.permutation(n)[:m].astype(np.uint64)
    elif kind == "sorted":         # same multiset as uniform but sorted
        s = np.sort(rng.integers(0, n, size=m, dtype=np.uint64))
    elif kind == "bursty":         # blocks of repeated items, then new block
        block = 50
        base = rng.integers(0, n, size=m // block + 1, dtype=np.uint64)
        s = np.repeat(base, block)[:m]
    else:
        raise ValueError(kind)
    return s, int(np.unique(s).size)


# ----------------------------------------------------------------------------
# CVM (Algorithm 1 of the paper)
# ----------------------------------------------------------------------------
def cvm_theoretical_thresh(eps, delta, m):
    return math.ceil(12 / eps**2 * math.log2(8 * m / delta))


def cvm(stream, thresh, rng):
    """Returns (estimate or None if the algorithm outputs ⊥, final p, number of halvings)."""
    p = 1.0
    X = set()
    coins = rng.random(len(stream))
    halvings = 0
    for i, a in enumerate(stream.tolist()):
        X.discard(a)                       # line 3
        if coins[i] < p:                   # line 4
            X.add(a)
        if len(X) == thresh:               # line 5
            keep = rng.random(len(X)) < 0.5
            X = {x for x, k in zip(X, keep) if k}   # line 6
            p /= 2                         # line 7
            halvings += 1
            if len(X) == thresh:           # line 8
                return None, p, halvings
    return len(X) / p, p, halvings


# ----------------------------------------------------------------------------
# HyperLogLog (Flajolet et al. 2007) with linear-counting small-range correction
# ----------------------------------------------------------------------------
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def splitmix64(x, seed):
    with np.errstate(over="ignore"):
        z = (x ^ np.uint64(seed)) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _bit_length(w):
    bl = np.zeros(w.shape, dtype=np.int64)
    w = w.copy()
    for s in (32, 16, 8, 4, 2, 1):
        big = w >= (np.uint64(1) << np.uint64(s))
        bl[big] += s
        w[big] >>= np.uint64(s)
    bl += (w > 0)
    return bl


def hll(stream, b, seed):
    mreg = 1 << b
    h = splitmix64(stream, seed)
    idx = (h >> np.uint64(64 - b)).astype(np.int64)
    w = h & np.uint64((1 << (64 - b)) - 1)
    rho = (64 - b) - _bit_length(w) + 1
    M = np.zeros(mreg, dtype=np.int64)
    np.maximum.at(M, idx, rho)
    alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(mreg, 0.7213 / (1 + 1.079 / mreg))
    E = alpha * mreg * mreg / np.sum(2.0 ** (-M))
    V = int(np.sum(M == 0))
    if E <= 2.5 * mreg and V > 0:
        E = mreg * math.log(mreg / V)
    return E


# ----------------------------------------------------------------------------
# Memory accounting (bits) — the fair way to compare the two
# ----------------------------------------------------------------------------
def cvm_bits(thresh, n):      # store up to thresh elements of ceil(log2 n) bits (+ p, ignored)
    return thresh * math.ceil(math.log2(n))


def hll_bits(b):              # 2^b registers of 6 bits each
    return 6 * (1 << b)


def rel_err(est, f0):
    return (est - f0) / f0


def save(df, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    df.to_csv(path, index=False)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
def exp_sanity(args):
    rng = np.random.default_rng(0)
    s, f0 = make_stream("uniform", 200_000, 150_000, rng)
    e, p, h = cvm(s, 2000, rng)
    print(f"F0={f0}  CVM(thresh=2000)={e:.0f} (p=2^-{h})  HLL(b=12)={hll(s, 12, 1):.0f}")


def exp_space(args):
    """E1: relative error vs memory budget, CVM and HLL given the SAME number of bits."""
    m, n, T = (200_000, 2**20, 20) if args.quick else (1_000_000, 2**24, 100)
    rows = []
    rng = np.random.default_rng(1)
    for bits in [2**k for k in range(12, 19)]:
        thresh = max(4, bits // math.ceil(math.log2(n)))
        b = int(math.log2(bits / 6))
        for t in range(T):
            s, f0 = make_stream("uniform", m, n, rng)
            e, _, _ = cvm(s, thresh, rng)
            rows.append(dict(bits=bits, algo="CVM", param=thresh, f0=f0, trial=t,
                             est=e, rel_err=None if e is None else rel_err(e, f0)))
            e2 = hll(s, b, seed=int(rng.integers(2**63)))
            rows.append(dict(bits=bits, algo="HLL", param=b, f0=f0, trial=t,
                             est=e2, rel_err=rel_err(e2, f0)))
        print(f"bits={bits} done")
    df = pd.DataFrame(rows)
    save(df, "e1_space.csv")
    summ = df.groupby(["bits", "algo"])["rel_err"].agg(
        mean_abs=lambda x: np.nanmean(np.abs(x)), std="std").reset_index()
    print(summ)
    plot_space(summ)


def exp_theory(args):
    """E2: run CVM at the paper's thresh; check failure rate (⊥) and how often |err| > eps."""
    m, n, T = (300_000, 2**22, 30) if args.quick else (2_000_000, 2**26, 100)
    delta = 0.1
    rows = []
    rng = np.random.default_rng(2)
    for eps in [0.5, 0.3, 0.2, 0.1]:
        thresh = cvm_theoretical_thresh(eps, delta, m)
        for t in range(T):
            s, f0 = make_stream("distinct", m, n, rng)
            e, p, h = cvm(s, thresh, rng)
            rows.append(dict(eps=eps, delta=delta, thresh=thresh, f0=f0, trial=t, halvings=h,
                             bottom=e is None, rel_err=None if e is None else rel_err(e, f0)))
        print(f"eps={eps} thresh={thresh} done")
    df = pd.DataFrame(rows)
    save(df, "e2_theory.csv")
    g = df.groupby("eps").agg(thresh=("thresh", "first"), bottom_rate=("bottom", "mean"),
                              mean_halvings=("halvings", "mean"),
                              q90_abs_err=("rel_err", lambda x: np.nanquantile(np.abs(x), 0.9)))
    g["frac_err_gt_eps"] = df.assign(bad=lambda d: np.abs(d.rel_err) > d.eps) \
                             .groupby("eps")["bad"].mean()
    print(g)
    print("If mean_halvings == 0, F0 < thresh and CVM was exact: grow m/n to stress it.")


def exp_bias(args):
    """E3: E[|X|/p] vs F0. Footnote 1 of the paper: the estimator is not unbiased."""
    m, n, T = (100_000, 2**20, 300) if args.quick else (500_000, 2**22, 2000)
    rows = []
    rng = np.random.default_rng(3)
    for thresh in [16, 64, 256, 1024]:
        for t in range(T):
            s, f0 = make_stream("uniform", m, n, rng)
            e, _, _ = cvm(s, thresh, rng)
            rows.append(dict(thresh=thresh, f0=f0, rel_err=None if e is None else rel_err(e, f0),
                             bottom=e is None))
        print(f"thresh={thresh} done")
    df = pd.DataFrame(rows)
    save(df, "e3_bias.csv")
    g = df.groupby("thresh").agg(mean_rel_err=("rel_err", "mean"),
                                 sem=("rel_err", lambda x: x.std() / np.sqrt(x.count())),
                                 bottom_rate=("bottom", "mean"))
    print(g)
    print("Bias is 'real' where |mean_rel_err| > ~3*sem.")


def exp_order(args):
    """E4: same algorithms across stream shapes (distribution + order)."""
    m, n, T = (200_000, 2**20, 30) if args.quick else (1_000_000, 2**24, 100)
    thresh, b = 1024, 12
    rows = []
    rng = np.random.default_rng(4)
    for kind in ["uniform", "sorted", "zipf", "bursty", "distinct"]:
        for t in range(T):
            s, f0 = make_stream(kind, m, n, rng)
            t0 = time.perf_counter(); e, _, _ = cvm(s, thresh, rng); t1 = time.perf_counter()
            e2 = hll(s, b, seed=int(rng.integers(2**63))); t2 = time.perf_counter()
            rows.append(dict(kind=kind, algo="CVM", f0=f0, sec=t1 - t0,
                             rel_err=None if e is None else rel_err(e, f0)))
            rows.append(dict(kind=kind, algo="HLL", f0=f0, sec=t2 - t1, rel_err=rel_err(e2, f0)))
        print(f"{kind} done")
    df = pd.DataFrame(rows)
    save(df, "e4_order.csv")
    print(df.groupby(["kind", "algo"]).agg(f0=("f0", "mean"), mean_err=("rel_err", "mean"),
                                           std_err=("rel_err", "std"), sec=("sec", "mean")))
    print("Note: HLL here is vectorized numpy, CVM is a Python loop - don't over-read 'sec'.")


def plot_space(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for algo, d in summ.groupby("algo"):
        ax.plot(d.bits, d["std"], marker="o", label=algo)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("memory (bits)"); ax.set_ylabel("std of relative error")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    path = os.path.join(RESULTS, "e1_space.png"); fig.savefig(path, dpi=200)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["sanity", "space", "theory", "bias", "order", "all"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    fns = dict(sanity=exp_sanity, space=exp_space, theory=exp_theory, bias=exp_bias, order=exp_order)
    for name in (fns if args.exp == "all" else [args.exp]):
        fns[name](args)
