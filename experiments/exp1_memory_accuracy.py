import math
import random
import time
import argparse
import csv
import matplotlib.pyplot as plt
from pathlib import Path

DEFAULT_THRESHOLDS = [100, 250, 500, 1000, 2500, 5000, 10000, 20000, 50000]

# Reimplmentation of the CVM for the experiment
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
    
        # Downsample if the sample size exceeds the threshold
        if len(self.sample) >= self.threshold:
            self.p /= 2.0
            self.sample = {e for e in self.sample if self.rng.random() < 0.5}
            self.thinning_events += 1

            if len(self.sample) >= self.threshold:
                self.failed = True

    def calculate_estimate(self):
        if self.failed:
            return None
        if self.p == 0:
            raise ArithmeticError("Sampling probability p is zero, cannot calculate estimate.")
        
        return len(self.sample) / self.p

def run_trial(distinct_count, threshold, seed):

    cvm = CVM(threshold=threshold, seed=seed)

    begin = time.perf_counter()
    for value in range(distinct_count):
        cvm.process_element(value)
        if cvm.failed:
            break
    
    elapsed_seconds = time.perf_counter() - begin
    estimate = cvm.calculate_estimate()

    relative_error = None
    if estimate is not None:
        relative_error = (estimate - distinct_count) / distinct_count

    return {
        "threshold": threshold,
        "seed": seed,
        "true_f0": distinct_count,
        "estimate": estimate,
        "relative_error": relative_error,
        "failed": cvm.failed,
        "final_p": cvm.p,
        "final_sample_size": len(cvm.sample),
        "max_sample_size": cvm.max_sample_size,
        "thinning_events": cvm.thinning_events,
        "seconds": elapsed_seconds,
    }

def main():
    parser = argparse.ArgumentParser(description="CVM accuracy vs memory experiment")
    parser.add_argument("--distinct", type=int, default=1_000_000, help="Distinct values in the fixed stream (default: 1000000)")
    parser.add_argument("--trials", type=int, default=200, help="Independent RNG trials per threshold (default: 200)")
    parser.add_argument("--thresholds", nargs="+", type=int, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--seed", type=int, default=4900, help="Base seed for reproducibility")
    parser.add_argument("--output", type=Path, default=Path("experiment1_results"), help="Directory for output CSV and PNG files")
    parser.add_argument("--quick", action="store_true", help="Smoke test: use 100000 distinct items and 10 trials (retains requested thresholds)")
    args = parser.parse_args()

    if args.quick:
        args.distinct = 100_000
        args.trials = 10
    if args.distinct <= 0 or args.trials <= 0:
        parser.error("--distinct and --trials must be positive")
    if any(t < 2 for t in args.thresholds):
        parser.error("All thresholds must be >= 2")
    if any(t >= args.distinct for t in args.thresholds):
        print("NOTE: thresholds >= true F0 produce exact results (no useful sampling).")

    # Make output directory if it doenst exist
    args.output.mkdir(parents=True, exist_ok=True)
    trial_path = args.output / "experiment1_trials.csv"
    plot_path = args.output / "experiment1_rmse.png"

    print(f"Starting experiment with {args.distinct} distinct values, {args.trials} trials per threshold, and thresholds: {args.thresholds}")

    thresholds = []
    rmses = []

    with trial_path.open("w", newline="") as trial_file:

        writer = None

        for threshold in args.thresholds:

            rows = []
            for trial_idx in range(args.trials):
                # run the trial
                seed = args.seed + trial_idx
                result = run_trial(args.distinct, threshold, seed)

                result["trial"] = trial_idx + 1
                rows.append(result)

                # Write the trial results
                if writer is None:
                    writer = csv.DictWriter(trial_file, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)

            # Get errors from successful trials
            errors = [r["relative_error"] for r in rows if not r["failed"]]

            if errors:
                avg_error = sum(errors) / len(errors)
                rmse = math.sqrt(sum(e**2 for e in errors) / len(errors))

                thresholds.append(threshold)
                rmses.append(rmse)

                print(f"Threshold {threshold}: Avg Error = {avg_error:.4f}, RMSE = {rmse:.4f}")

    plt.plot(thresholds, rmses, "o-", label="Observed CVM RMSE")

    # Generate theoretical reference curve: RMSE ∝ 1/sqrt(threshold)
    # Anchor it at the first observed RMSE so we can compare scaling.
    reference = [
        rmses[0] * math.sqrt(thresholds[0] / t)
        for t in thresholds
    ]

    plt.plot(
        thresholds,
        reference,
        "--",
        label="Expected 1/sqrt(threshold) scaling"
    )

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("CVM Buffer Threshold")
    plt.ylabel("Relative RMSE")
    plt.title("Experiment 1: CVM Accuracy vs Memory")

    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    plt.savefig(plot_path, dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
