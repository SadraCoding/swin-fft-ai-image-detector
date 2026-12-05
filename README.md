<div align="center">

# Swin-FFT AI Image Detector

**Hybrid Swin + FFT detection for AI-generated and real images**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-FFD21E?style=for-the-badge&logoColor=000000)](https://huggingface.co/SadraCoding/swin-fft-ai-image-detector)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge)](LICENSE)

[![Model](https://img.shields.io/badge/Download%20Model-6F42C1?style=for-the-badge)](https://huggingface.co/SadraCoding/swin-fft-ai-image-detector)
[![Dataset](https://img.shields.io/badge/View%20ArtiFact-1F6FEB?style=for-the-badge)](https://www.kaggle.com/datasets/awsaf49/artifact-dataset)
[![License](https://img.shields.io/badge/License%20Details-EF6C00?style=for-the-badge)](#data-model-and-licensing)
[![Quick Start](https://img.shields.io/badge/Quick%20Start-0A7EA4?style=for-the-badge)](#setup)

</div>

This project estimates whether an image is a real photograph or AI-generated. It
combines a pretrained Swin image backbone with an optional frequency-domain
branch. Treat its output as a signal, not proof.

This folder is a standalone, GitHub-ready source bundle for training, split
generation, calibration, and command-line detection. It does not include the
dataset, model weights, or the web interface. The trained checkpoint and its
calibration files are published separately on
[Hugging Face](https://huggingface.co/SadraCoding/swin-fft-ai-image-detector).

## Contents

- [What is included](#what-is-included)
- [Setup](#setup)
- [Dataset and split generation](#dataset-and-split-generation)
- [Train, calibrate, and detect](#train-calibrate-and-detect)
- [Results and limitations](#results-and-limitations)
- [Data, model, and licensing](#data-model-and-licensing)


## What is included

```text
github/
├── LICENSE
├── README.md
└── src/
    ├── calibration.py
    ├── detect.py
    ├── make_splits.py
    └── train.py
```

The model has two optional input paths:

- **Swin path:** RGB input resized to 224 × 224 with bicubic interpolation and
  ImageNet mean/std normalization.
- **Frequency path:** grayscale input, mean removal, Hann window, centered 2D
  FFT, log magnitude, standardization, and a small CNN. Use `--no_frequency` to
  train the Swin-only ablation.

The logits use index `0` for AI-generated and index `1` for real. A custom
checkpoint must be loaded through `src/train.py`'s `load_model()` helper; the
standard Transformers `pipeline()` does not construct the optional FFT branch.
The published checkpoint is the hybrid model with resized-image FFT input.

## Setup

Use Python with the packages listed in `src/requirements.txt`:

```bash
python -m pip install -r src/requirements.txt
```

By default, paths are relative to this `github/` folder.

Download the base image-classification model into `base_model/` before training:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('umm-maybe/AI-image-detector', local_dir='base_model')"
```

The base model is used to initialize training. Check its license and use terms
before training or redistribution; its notice also prohibits using that model
in text-to-image systems to evade AI image detection.

### Use the published checkpoint

The Hugging Face repository contains `best/`, `last/`, and
`calibration.json`. Download the files into the expected run directory:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('SadraCoding/swin-fft-ai-image-detector', local_dir='outputs/full')"
python src/detect.py photo.jpg --run full --fast
```

`--run full` selects `outputs/full/best/` and reads
`outputs/full/calibration.json`. Alternatively, pass a checkpoint directory:

```bash
python src/detect.py photo.jpg --run outputs/full --technical
```

The downloaded model weights are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), not MIT.
Redistribution or commercial use must follow that license and any applicable
third-party terms.

## Dataset and split generation

Download ArtiFact separately and arrange the raw metadata like this:

```text
data/raw/
├── coco/metadata.csv
├── imagenet/metadata.csv
└── ...
```

Each `metadata.csv` must contain `image_path` and `target` columns. Image paths
are resolved relative to their source directory; `target == 0` is real and
nonzero targets are AI-generated.

Create the default splits, which keep `glide`, `latent_diffusion`,
`projected_gan`, and `star_gan` out of training:

```bash
python src/make_splits.py --raw-dir data/raw
```

For a seen-generator split, or a full 95/5 train/validation split:

```bash
python src/make_splits.py --raw-dir data/raw --all-generators
python src/make_splits.py --raw-dir data/raw --full
```

The output directory defaults to `data/splits`, `data/splits_all`, or
`data/splits_full`, respectively. Override it with `--out-dir`.

## Train, calibrate, and detect

For example, train using the full dataset split:

```bash
python src/train.py --splits_dir data/splits_full --run_name full --class_weight
```

Check `python src/train.py --help` for training options. The best validation-AUC
checkpoint is written to `outputs/<run-name>/best/`; a final-epoch checkpoint
is written to `outputs/<run-name>/last/`. Training requires `train.csv` and
`val.csv`. Test evaluation runs when a test CSV is present in the selected split
directory.

Fit calibration parameters on the validation split:

```bash
python src/calibration.py --run full --splits_dir data/splits_full
```

Then run the detector on an image:

```bash
python src/detect.py photo.jpg --run full --fast
python src/detect.py photo.jpg --run full --technical
```

`--fast` prints a concise result. The default mode also generates a figure and
explanation; use `--no_figure` to skip the figure.

## Results and limitations

The published model reports validation metrics on 124,830 ArtiFact images, not
independent test results: ROC AUC 0.9996, average precision 0.9998, and
accuracy 99.27% at an uncalibrated 0.5 threshold. The validation split was used
for checkpoint selection and calibration, so these numbers may be optimistic.
Performance on unseen generators and images outside ArtiFact has not been
measured. The published calibration parameters were fit on this same
validation set.

The model can be confidently wrong. Compression, screenshots, editing, and
resizing may affect its results. For non-square images, inference first resizes
the shorter side and takes a center square crop, which can omit content near
the image edges. Do not treat the output as proof of authenticity or use it as
the sole basis for decisions about a person.

## Data, model, and licensing

- [Base model](https://huggingface.co/umm-maybe/AI-image-detector)
- [Model page](https://huggingface.co/SadraCoding/swin-fft-ai-image-detector)
- [ArtiFact dataset](https://www.kaggle.com/datasets/awsaf49/artifact-dataset)
- [ArtiFact paper](https://doi.org/10.1109/ICIP49359.2023.10222083)

The source code in this folder is licensed under the MIT License. This license
does not apply to the separately published trained weights, the base model,
the ArtiFact dataset, or other third-party assets; those remain subject to
their own licenses and terms. In particular, the published model weights are
licensed under CC BY-NC 4.0.

## Author

Sadra Milani Moghaddam (SadraCoding)
