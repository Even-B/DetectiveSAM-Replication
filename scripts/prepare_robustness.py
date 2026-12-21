import argparse
import io
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


RANDOM_SEED = 42


def apply_transformation(image, transform_type, value, rng):
    """
    Apply a robustness transformation to an AI-edited target image.

    Parameters
    ----------
    image : PIL.Image
        Original AI-edited target image.
    transform_type : str
        jpeg, resize, blur, or noise.
    value : float
        Transformation strength.
    rng : numpy random generator
        Used for reproducible Gaussian noise.
    """

    image = image.convert("RGB")

    # JPEG re-compression
    if transform_type == "jpeg":

        quality = int(value)

        if not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100")

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=quality,
            subsampling=0
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:
            return compressed.convert("RGB").copy()

    # Resize down and then back to original resolution
    elif transform_type == "resize":

        scale = float(value)

        if not 0 < scale <= 1:
            raise ValueError("Resize scale must be between 0 and 1")

        original_width, original_height = image.size

        new_width = max(1, round(original_width * scale))
        new_height = max(1, round(original_height * scale))

        smaller = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        return smaller.resize(
            (original_width, original_height),
            Image.Resampling.BILINEAR
        )

    # Gaussian blur
    elif transform_type == "blur":

        sigma = float(value)

        if sigma < 0:
            raise ValueError("Blur sigma cannot be negative")

        image_array = np.array(image)

        blurred = cv2.GaussianBlur(
            image_array,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        ) if sigma > 0 else image_array

        return Image.fromarray(blurred)

    # Gaussian noise
    elif transform_type == "noise":

        sigma = float(value)

        if sigma < 0:
            raise ValueError("Noise sigma cannot be negative")

        image_array = np.array(image).astype(np.float32)

        noise = rng.normal(
            loc=0.0,
            scale=sigma,
            size=image_array.shape
        )

        noisy_image = image_array + noise

        noisy_image = np.clip(
            noisy_image,
            0,
            255
        ).astype(np.uint8)

        return Image.fromarray(noisy_image)

    else:
        raise ValueError(
            f"Unknown transformation type: {transform_type}"
        )


def prepare_dataset(input_root, output_root, transform_type, value):

    source_dir = input_root / "source"
    target_dir = input_root / "target"
    mask_dir = input_root / "mask"

    output_source = output_root / "source"
    output_target = output_root / "target"
    output_mask = output_root / "mask"

    # Validate input directories
    for directory in [source_dir, target_dir, mask_dir]:
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Required directory not found: {directory}"
            )

    # Prevent accidentally modifying the original dataset
    if output_root.resolve() == input_root.resolve():
        raise ValueError(
            "Input and output directories must be different"
        )

    # Create output directories
    for directory in [output_source, output_target, output_mask]:
        directory.mkdir(parents=True, exist_ok=True)

    # Fixed seed for reproducibility
    rng = np.random.default_rng(RANDOM_SEED)

    target_files = sorted(target_dir.glob("*.png"))

    if not target_files:
        raise ValueError("No PNG target images found")

    print(f"Transformation: {transform_type}")
    print(f"Value: {value}")
    print(f"Images: {len(target_files)}")

    for index, target_path in enumerate(target_files):

        filename = target_path.name

        source_path = source_dir / filename
        mask_path = mask_dir / filename

        if not source_path.exists():
            raise FileNotFoundError(
                f"Missing source image: {source_path}"
            )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing ground-truth mask: {mask_path}"
            )

        # Read AI-edited target
        with Image.open(target_path) as image:
            transformed = apply_transformation(
                image,
                transform_type,
                value,
                rng
            )

        # Save transformed target as PNG
        transformed.save(
            output_target / filename,
            format="PNG"
        )

        # Preserve original source and ground-truth mask
        shutil.copy2(
            source_path,
            output_source / filename
        )

        shutil.copy2(
            mask_path,
            output_mask / filename
        )

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(target_files)} images"
            )

    print()
    print("Robustness dataset prepared successfully.")
    print(f"Output: {output_root}")


def main():

    parser = argparse.ArgumentParser(
        description="Prepare transformed images for DetectiveSAM robustness evaluation"
    )

    parser.add_argument(
        "--type",
        required=True,
        choices=["jpeg", "resize", "blur", "noise"]
    )

    parser.add_argument(
        "--value",
        required=True,
        type=float
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    prepare_dataset(
        input_root=args.input,
        output_root=args.output,
        transform_type=args.type,
        value=args.value
    )


if __name__ == "__main__":
    main()
