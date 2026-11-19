import math
import random
import tracemalloc
import argparse
import time
import csv
import matplotlib.pyplot as plt
from multiprocessing import Pool
from pathlib import Path


DEFAULT_THRESHOLDS = [100, 150, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 5000, 10000]

class CVM:

    def __init__(self, threshold, seed=None):

        if threshold < 2:
            raise ValueError("threshold must be >= 2")

        self.sample = set()
        self.p = 1.0

        self.threshold = threshold

        self.rng = random.Random(seed)

        self.failed = False
        self.thinning_events = 0
        self.max_sample_size = 0

    def process_element(self, element):

        if self.failed:
            return

        self.sample.discard(element)
        # Add element with sampling probability p
        if self.rng.random() < self.p:
            self.sample.add(element)

        if len(self.sample) > self.max_sample_size:
            self.max_sample_size = len(self.sample)

        # Downsample if the sample size reaches the threshold
        if len(self.sample) >= self.threshold:
            self.p /= 2.0
            self.sample = {e for e in self.sample if self.rng.random() < 0.5}
            self.thinning_events += 1

            if len(self.sample) >= self.threshold:
                self.failed = True

    def calculate_estimate(self):
        if self.failed:
            return None
        return len(self.sample) / self.p


def paper_threshold(epsilon, delta, m):
    return math.ceil(12 / epsilon**2 * math.log2(8 * m / delta))

def bits_per_element(n):
    if n <= 1:
        return 0
    return math.ceil(math.log2(n))

def run_trial(args):

    distinct_count, threshold, seed, epsilon = args

    cvm = CVM(threshold, seed)

    for value in range(distinct_count):
        cvm.process_element(value)
        if cvm.failed:
            break

        estimate = cvm.calculate_estimate()

    if estimate is None:
        relative_error = None
        outside = True
    else:
        relative_error = (estimate - distinct_count) / distinct_count
        outside = abs(relative_error) > epsilon

    return {
        "threshold": threshold,
        "seed": seed,
        "estimate": estimate,
        "relative_error": relative_error,
        "bottom": cvm.failed,
        "failure": outside,
        "max_sample_size": cvm.max_sample_size,
        "thinning_events": cvm.thinning_events,
    }

def wilson_interval(failures, trials, z=1.96):
    if trials == 0:
        return 0.0, 1.0

    p_hat = failures / trials
    denom = 1 + z**2 / trials
    centre = (p_hat + z**2 / (2 * trials)) / denom
    half = z * math.sqrt(p_hat * (1 - p_hat) / trials + z**2 / (4 * trials**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def run_threshold(pool, distinct_count, threshold, trials, base_seed, epsilon):
    """Run all trials for one threshold and summarise them."""
    jobs = [(distinct_count, threshold, base_seed + i, epsilon) for i in range(trials)]
    rows = pool.map(run_trial, jobs, chunksize=8)

    failures = sum(r["failure"] for r in rows)
    bottoms = sum(r["bottom"] for r in rows)
    lo, hi = wilson_interval(failures, trials)
    errors = [abs(r["relative_error"]) for r in rows if r["relative_error"] is not None]

    summary = {
        "threshold": threshold,
        "trials": trials,
        "failures": failures,
        "bottom_outputs": bottoms,
        "failure_rate": failures / trials,
        "ci_low": lo,
        "ci_high": hi,
        "max_abs_error": max(errors) if errors else None,
        "peak_sample_size": max(r["max_sample_size"] for r in rows),
    }
    return summary, rows


def get_peak_memory_usage(distinct_count, threshold, seed):
    
    tracemalloc.start()
    cvm = CVM(threshold, seed)

    for value in range(distinct_count):
        cvm.process_element(value)
        if cvm.failed:
            break
    
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return peak / 1024  # Convert bytes to KiB

def main():
    parser = argparse.ArgumentParser(description="CVM theoretical vs empirical memory")
    parser.add_argument("--distinct", type=int, default=1_000_000, help="F0 = m = n for the stream 0..F0-1")
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--trials", type=int, default=1000, help="Trials per threshold")
    parser.add_argument("--thresholds", nargs="+", type=int, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--seed", type=int, default=4900)
    parser.add_argument("--workers", type=int, default=None, help="Processes (default: all cores)")
    parser.add_argument("--output", type=Path, default=Path("experiment2_results"))
    parser.add_argument("--quick", action="store_true", help="Smoke test: 100 trials per threshold")
    args = parser.parse_args()

    if args.quick:
        args.trials = 100

    eps, delta = args.epsilon, args.delta
    m = n = args.distinct
    bits = bits_per_element(n)

    theory_thresh = paper_threshold(eps, delta, m)
    theory_bits = theory_thresh * bits # given a specific epsilon and delta, this is thereoretical memory usage as proposed by the paper 

    args.output.mkdir(parents=True, exist_ok=True)

    print(f"F0 = m = n = {m:,}, epsilon = {eps}, delta = {delta}, {args.trials} trials per threshold")
    print(f"Theorem 2 threshold = {theory_thresh:,} elements x {bits} bits "
          f"= {theory_bits:,} bits ({theory_bits / 8 / 1024:.1f} KiB)\n")

    thresholds = sorted(set(t for t in args.thresholds if t < theory_thresh) | {theory_thresh})
    summaries = []
    start = time.perf_counter()

    with Pool(args.workers) as pool, open(args.output / "experiment2_trials.csv", "w", newline="") as f:
        writer = None
        for threshold in thresholds:

            summary, rows = run_threshold(pool, m, threshold, args.trials, args.seed, eps)
            summary["capacity_bits"] = threshold * bits
            summary["capacity_kib"] = threshold * bits / 8 / 1024
            summary["get_peak_memory_usage"] = get_peak_memory_usage(m, threshold, args.seed)
            summaries.append(summary)

            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)

    with open(args.output / "experiment2_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    # --- Part A -------------------------------------------------------------
    a = summaries[-1]
    print("\nPart A (Theorem 2 threshold):")
    print(f"  failure rate {a['failure_rate']:.2%} (95% CI up to {a['ci_high']:.2%}), "
          f"⊥ outputs {a['bottom_outputs']}, largest |error| {a['max_abs_error']:.2%}")
    print(f"  peak sample size {a['peak_sample_size']:,} -> {a['peak_sample_size'] * bits / 8 / 1024:.1f} KiB "
          f"of {a['capacity_kib']:.1f} KiB allowed; Python heap peak {a['get_peak_memory_usage']:.0f} KiB")
    print(f"  meets delta = {delta:.0%}? {'YES' if a['ci_high'] <= delta else 'NO'}")



    # === Part B: Memory Usage ===
    # "Sufficient" = the 95% upper confidence bound on the failure rate is <= delta.
    # Take the smallest threshold such that it AND every larger tested threshold pass,
    # so a lucky small threshold doesn't count.
   
    sufficient = None
    for s in reversed(summaries):
        if s["ci_high"] <= delta:
            sufficient = s
        else:
            break

    print("\nPart B (smallest sufficient threshold):")
    if sufficient is None:
        print("  None of the tested thresholds met the target with confidence.")
    else:
        gap = theory_bits / sufficient["capacity_bits"]
        print(f"  thresh {sufficient['threshold']:,} = {sufficient['capacity_kib']:.1f} KiB "
              f"(failure rate {sufficient['failure_rate']:.2%}, CI up to {sufficient['ci_high']:.2%})")
        print(f"  Memory gap = {a['capacity_kib']:.1f} KiB / {sufficient['capacity_kib']:.1f} KiB = {gap:.1f}x")

    # --- Plot ---------------------------------------------------------------
    kib = [s["capacity_kib"] for s in summaries]
    rate = [s["failure_rate"] for s in summaries]
    err_low = [s["failure_rate"] - s["ci_low"] for s in summaries]
    err_high = [s["ci_high"] - s["failure_rate"] for s in summaries]

    plt.figure(figsize=(7, 4.5))
    plt.errorbar(kib, rate, yerr=[err_low, err_high], fmt="o-", capsize=3,
                 label="Empirical failure rate (95% CI)")
    plt.axhline(delta, color="gray", linestyle="--", label=f"Allowed failure rate δ = {delta:.0%}")
    plt.axvline(a["capacity_kib"], color="tab:red", linestyle=":",
                label=f"Theorem 2 capacity ({a['capacity_kib']:.0f} KiB)")
    if sufficient is not None:
        plt.axvline(sufficient["capacity_kib"], color="tab:green", linestyle=":",
                    label=f"Empirically sufficient ({sufficient['capacity_kib']:.1f} KiB, {gap:.0f}x smaller)")

    plt.xscale("log")
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    plt.xlabel(f"Sample-storage capacity (KiB, thresh × {bits} bits)")
    plt.ylabel(f"Failure rate (|error| > {eps:.0%} or ⊥)")
    plt.title(f"Experiment 2: Failure Rate vs Memory (F0 = {m:,}, ε = {eps}, δ = {delta})")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    plt.legend(fontsize=8)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output / "experiment2_failure_vs_memory.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()