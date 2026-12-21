from pathlib import Path
import re
import cv2
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Path to the images that have been renamed to work with DetectiveSAM
DATASET = Path("datasets/cocoglide_renamed")

RANDOM_STATES = [42, 64, 123, 256, 2026]
SPLIT_SEED = 42


def extract_features(image):
    """Extract noise-residual features for logistic regression."""

    image = image.astype(np.float32) / 255.0

    # Gaussian blur at two scales
    blur_small = cv2.GaussianBlur(image, (5, 5), 1.0)
    blur_large = cv2.GaussianBlur(image, (11, 11), 2.0)

    # Noise residuals
    residual_small = image - blur_small
    residual_large = image - blur_large

    # Absolute residuals
    abs_small = np.abs(residual_small)
    abs_large = np.abs(residual_large)

    # Residual magnitude
    magnitude = np.linalg.norm(residual_small, axis=2)

    # Local variance of residual magnitude
    local_mean = cv2.GaussianBlur(magnitude, (7, 7), 1.5)
    local_mean_sq = cv2.GaussianBlur(
        magnitude ** 2, (7, 7), 1.5
    )

    local_variance = np.maximum(
        local_mean_sq - local_mean ** 2,
        0
    )

    features = np.concatenate(
        [
            abs_small,
            abs_large,
            magnitude[..., None],
            local_variance[..., None]
        ],
        axis=2
    )

    return features.reshape(-1, features.shape[-1])

def load_dataset():
    """Load images and corresponding masks."""

    samples = []

    for target_path in sorted((DATASET / "target").glob("*.png")):

        mask_path = DATASET / "mask" / target_path.name

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        samples.append((target_path, mask_path))

    return samples


def prepare_training_data(samples, pixels_per_image=2000, seed=42):
    """Sample pixels from training images."""

    rng = np.random.default_rng(seed)

    X_all = []
    y_all = []

    for image_path, mask_path in samples:

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise ValueError(f"Cannot read {image_path} or {mask_path}")

        if image.shape[:2] != mask.shape:
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        features = extract_features(image)

        labels = (mask > 127).astype(np.uint8).reshape(-1)

        indices = rng.choice(
            len(labels),
            size=min(pixels_per_image, len(labels)),
            replace=False
        )

        X_all.append(features[indices])
        y_all.append(labels[indices])

    return np.concatenate(X_all), np.concatenate(y_all)


def evaluate(model, samples):
    """Calculate mean IoU and F1."""

    ious = []
    f1s = []

    for image_path, mask_path in samples:

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise ValueError(f"Cannot read {image_path} or {mask_path}")

        if image.shape[:2] != mask.shape:
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        features = extract_features(image)

        predictions = model.predict(features).astype(bool)

        ground_truth = (mask > 127).reshape(-1)

        ground_truth = (mask > 127).reshape(-1)

        tp = np.logical_and(predictions, ground_truth).sum()
        fp = np.logical_and(predictions, ~ground_truth).sum()
        fn = np.logical_and(~predictions, ground_truth).sum()

        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0

        ious.append(iou)
        f1s.append(f1)

    return np.mean(ious), np.mean(f1s)


def main():

    samples = load_dataset()

    # Keep the same train/test split for every experiment
    train_samples, test_samples = train_test_split(
        samples,
        test_size=0.2,
        random_state=SPLIT_SEED
    )

    print(f"Training images: {len(train_samples)}")
    print(f"Testing images: {len(test_samples)}")

    # Save test filenames for comparison with DetectiveSAM
    with open("baseline_test_images.txt", "w") as f:
        for image_path, mask_path in test_samples:
            f.write(image_path.name + "\n")

    iou_results = []
    f1_results = []

    # Run baseline with different random seeds
    for seed in RANDOM_STATES:

        print(f"\nRunning experiment with seed: {seed}")

        # Sample different training pixels
        X_train, y_train = prepare_training_data(
            train_samples,
            seed=seed
        )

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=seed
            )
        )

        print("Training logistic regression...")
        model.fit(X_train, y_train)

        print("Evaluating baseline...")
        mean_iou, mean_f1 = evaluate(model, test_samples)

        iou_results.append(mean_iou)
        f1_results.append(mean_f1)

        print(f"Seed {seed} IoU: {mean_iou:.4f}")
        print(f"Seed {seed} F1:  {mean_f1:.4f}")

    # Calculate mean and standard deviation
    print("\n===== FINAL RESULTS =====")

    print(f"Mean IoU: {np.mean(iou_results):.4f}")
    print(f"IoU Std:  {np.std(iou_results, ddof=1):.4f}")

    print(f"Mean F1:  {np.mean(f1_results):.4f}")
    print(f"F1 Std:   {np.std(f1_results, ddof=1):.4f}")


if __name__ == "__main__":
    main()
