import argparse
import json
import numpy as np


def bootstrap_ci(values, n_bootstrap=10000, seed=42):
    """Calculate a 95% bootstrap confidence interval."""

    values = np.asarray(values, dtype=np.float64)

    if len(values) < 2:
        raise ValueError("At least two images are required.")

    rng = np.random.default_rng(seed)
    bootstrap_means = []

    for _ in range(n_bootstrap):
        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )

        bootstrap_means.append(np.mean(sample))

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    return float(np.mean(values)), float(lower), float(upper)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--summary",
        required=True,
        help="Path to DetectiveSAM summary.json"
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000
    )

    args = parser.parse_args()

    with open(args.summary) as f:
        results = json.load(f)

    samples = results["samples"]

    ious = [s["iou"] for s in samples]
    f1s = [s["f1"] for s in samples]

    mean_iou, iou_low, iou_high = bootstrap_ci(
        ious,
        n_bootstrap=args.bootstrap,
        seed=42
    )

    mean_f1, f1_low, f1_high = bootstrap_ci(
        f1s,
        n_bootstrap=args.bootstrap,
        seed=42
    )

    print(f"Images evaluated: {len(samples)}")

    print(
        f"Mean IoU: {mean_iou:.4f} "
        f"(95% CI: [{iou_low:.4f}, {iou_high:.4f}])"
    )

    print(
        f"Mean F1: {mean_f1:.4f} "
        f"(95% CI: [{f1_low:.4f}, {f1_high:.4f}])"
    )


if __name__ == "__main__":
    main()
