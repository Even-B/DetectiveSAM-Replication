# DetectiveSAM Reproduction on CocoGlide
Reproduction of the released DetectiveSAM checkpoint on CocoGlide (512 GLIDE-inpainted COCO images), with a simple per-pixel logistic regression baseline on noise residuals. The project uses the authors' evaluation code without modifying it and runs the experiment through one command after setup.

# Results:
Model           | Evaluation images|   Mean IoU    |   Mean F1            


DetectiveSAM, released checkpoint  | 512       |   0.4446      |   0.5386

DetectiveSAM, matched held-out subset | 103       |   0.4485      |   0.5421      

Noise-residual  |   103     | 0.2415+-0.0003| 0.3498 +- 0.0005

The same 103 images for both methods. The baseline was trained on the other 409 images. Its reported standard deviations reflect different training-pixel samples with a fixed image split, not different test splits. These are per-image mean IoU and F1 scores, not pooled pixel-level scores.

# Repository layout
```text
DetectiveSAM-Replication/
├── run.sh
├── requirements.txt
├── README.md
└── scripts/
    ├── rename_cocoglide.py
    ├── verify_masks.py
    ├── baseline_logistic.py
    └── compare_results.py
```
The official model repository is kept separate and unmodified. This project's current `run.sh` expects these sibling directories:
```text
parent-directory/
├── DetectiveSAM/                # Official repository, checkpoint, .venv, datasets
│   ├── detectivesam_inference/
│   ├── checkpoints/
│   ├── datasets/cocoglide/
│   └── .venv/
└── DetectiveSAM-Replication/    # This repository
    ├── run.sh
    └── scripts/
```

# Prerequisites and installation
- Linux with Bash and Python 3.11 (the successful run used Python 3.11.18).
- Official [DetectiveSAM](https://huggingface.co/Gertlek/DetectiveSAM) release, including the bundled checkpoint and SAM2 configuration/weights. Install Git LFS before cloning if needed.
- CocoGlide dataset with source images, GLIDE-edited target images, and ground-truth masks. (Not included in this repository, get at: [trufor github](https://github.com/grip-unina/TruFor).
- A CUDA-capable GPU is recommended for DetectiveSAM inference. The baseline uses scikit-learn on CPU.



From the parent directory:
```bash
# Install Git LFS first if it is not installed
git lfs install
git clone https://huggingface.co/Gertlek/DetectiveSAM

cd DetectiveSAM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Clone or place this replication repository next to (alongside) `DetectiveSAM`
python -m pip install -r ../DetectiveSAM-Replication/requirements.txt
```
For exact reproducibility, utilize PyTorch 2.7.1+cu126 and scikit-learn 1.9.1.

# Dataset layout
Place the original CocoGlide files in the official repository as:
```text
DetectiveSAM/datasets/cocoglide/
├── real/   # e.g. dining table_100582.png
├── fake/   # e.g. glide_inpainting_val2017_100582_up.png
└── mask/     # e.g. dining table_100582_mask.png
```
Preparation script will copy the images to `DetectiveSAM/datasets/cocoglide_renamed/`, match them using their shared numeric COCO ID, rename the images to match the naming of the real images. The folders will be renamed to work with DetectiveSAM. Matching name is required, and real, fake and mask, needs to be source, target and mask.

# One-command reproduction
From `DetectiveSAM-Replication/`:
```bash
chmod +x run.sh
./run.sh
```

The script uses `../DetectiveSAM/.venv/bin/python` directly to automatically activate a virtual environment. It does the following:
1. Prepare the images for use.
2. Verifies that the official `create_combined_mask()` and baseline grayscale-threshold mask preprocessing agree.
3. Evaluate the released `detective_sam` checkpoint with `python -m detectivesam_inference.evaluate`.
4. Train and evaluate the noise-residual logistic regression baseline for three fixed seeds.
5. Match the held-out image IDs and compare mean IoU and F1 on the same 103 images.
The official evaluation writes `DetectiveSAM/outputs/cocoglide_renamed_eval/summary.json`. The baseline writes `baseline_test_images.txt` to the working directory used by `run.sh`; `compare_results.py` uses it to select the same 103 images from the official per-image results.

# Observed successful run:
512/512 images evaluated, 512/512 masks matched, and all five steps completed in 57-70 seconds. This includes: preparation, verification, model inference, baseline training/evaluation, and comparison.


# Tools and versions:
- Python: 3.11.18
- PyTorch: 2.7.1+cu126
- scikit-learn: 1.9.1
- CUDA available: Yes
- GPU model: NVIDIA GeForce RTX 4060 Ti
- VRAM: 8188 MiB
- CPU model: 12th Gen Intel(R) Core(TM) i5-12600KF