from datasets import load_dataset
from pathlib import Path

# Output directory
output_root = Path("../DetectiveSAM/datasets/magicbrush")

# Check if MagicBrush is already prepared
expected_images = 1053

folders = ["source", "target", "mask"]

if all(
    (output_root / folder).exists()
    and len(list((output_root / folder).glob("*.png"))) == expected_images
    for folder in folders
):
    print("MagicBrush dataset already prepared. Skipping.")
    raise SystemExit(0)

# Load the dataset if preperation is needed
dataset = load_dataset(
    "osunlp/MagicBrush",
    split="test"
)

for folder in ["source", "target", "mask"]:
    (output_root / folder).mkdir(parents=True, exist_ok=True)

for index, example in enumerate(dataset):

    image_id = example["img_id"]
    turn = example["turn_index"]

    # Include index to guarantee unique filenames
    filename = f"{image_id}_turn{turn}_{index:04d}.png"

    example["source_img"].save(
        output_root / "source" / filename
    )

    example["target_img"].save(
        output_root / "target" / filename
    )

    example["mask_img"].save(
        output_root / "mask" / filename
    )

print(f"Successfully prepared {len(dataset)} MagicBrush examples.")
print(f"Saved to: {output_root}")
