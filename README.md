# H&E Tissue Segmentation

A command-line tool for segmenting tissue regions from H&E-stained whole-slide images (WSI). It supports two segmentation methods:

- **OTSU** — classical Otsu thresholding on a grayscale, Gaussian-blurred slide thumbnail
- **UNET** — a MobileNet-based U-Net (via `segmentation_models` + TensorFlow/Keras) that segments the thumbnail patch-by-patch with contextual padding

For each slide, the tool saves a binary tissue mask (`.png`) and the corresponding thumbnail (`.jpg`).

## Features

- Works directly on `.svs` whole-slide images via OpenSlide
- Optional CLAHE-based color/contrast normalization on thumbnails
- Patch-wise U-Net inference with white-padded context to reduce border artifacts
- Automatic skip of slides whose masks already exist (resumable runs)
- Reproducible runs via a configurable random seed

## Installation

### 1. Install the OpenSlide system library

OpenSlide is a system-level dependency required by `openslide-python`.

**Ubuntu / Debian:**
```bash
sudo apt-get update
sudo apt-get install openslide-tools libopenslide0
```

**macOS:**
```bash
brew install openslide
```

**Windows:** Download the prebuilt binaries from the [OpenSlide releases page](https://openslide.org/download/), extract them, and add the `bin` folder to your system `PATH`.

### 2. Install Python dependencies

Python 3.8+ is recommended:

```bash
pip install -r requirements.txt
```

### 3. (UNET only) Provide model weights

The script defaults to loading weights from:

```
UNET_Weights/unet_mobilenet_50ep_Final_Dataset_Augment_Npp_Loss_snsp.h5
```

Either place your trained `.h5` weights at that path, or pass your own via `--UNET_weights`.

## Usage

```bash
python HE_slide_tissue_segmentation.py \
    --data_dir /path/to/slides \
    --output_dir /path/to/outputs \
    --seg_method OTSU \
    --thumbnail_size 1024 \
    --seed 8
```

### Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--data_dir` | str | `""` | Path to the directory containing `.svs` slides |
| `--output_dir` | str | current working directory | Path where outputs are saved |
| `--seg_method` | str | `OTSU` | Segmentation method: `OTSU` or `UNET` |
| `--UNET_weights` | str | `./UNET_Weights/unet_mobilenet_50ep_Final_Dataset_Augment_Npp_Loss_snsp.h5` | Path to the U-Net `.h5` weights file |
| `--color_norm` | str | `False` | Enable (`True`) CLAHE-based color normalization |
| `--thumbnail_size` | int | `1024` | Maximum dimension of the slide thumbnail used for segmentation |
| `--seed` | int | `8` | Random seed for reproducibility |

### Examples

**Otsu segmentation (fast, no model weights needed):**
```bash
python HE_slide_tissue_segmentation.py --data_dir data/slides --seg_method OTSU
```

**U-Net segmentation with custom weights:**
```bash
python HE_slide_tissue_segmentation.py \
    --data_dir data/slides \
    --seg_method UNET \
    --UNET_weights UNET_Weights/my_unet_model.h5
```

## Output Structure

```
output_dir/
├── tissue_mask_OTSU/            (or tissue_mask_UNET/)
│   ├── slide1_mask.png          # Binary tissue mask
│   ├── slide1_thumb.jpg         # Slide thumbnail (.jpg)
│   └── ...
└── thumbnails/                  # Created (reserved for thumbnail exports)
```

Masks are white (255) on tissue and black (0) on background, at the thumbnail resolution.

## How It Works

### OTSU
Converts the thumbnail to grayscale, applies a 5x5 Gaussian blur, and thresholds it with Otsu's method. The result is inverted so tissue is foreground.

### UNET
1. The thumbnail is read from the slide and padded to a multiple of the patch size (256 px).
2. Each 256 px patch is extracted together with a 384 px border of surrounding context (total 1024 px network input), matching the model's expected input.
3. The MobileNet U-Net predicts a per-pixel tissue probability for the padded patch; only the central 256 px region is kept.
4. Patches are stitched back together, then binarized with Otsu thresholding.

This context-padding strategy improves predictions at patch borders, which are otherwise unreliable.

## Notes

- Only `.svs` files are processed; to support other formats (e.g., `.ndpi`, `.tiff`), extend the `extensions` list in the script.
- `SM_FRAMEWORK` is set to `tf.keras` automatically, so `segmentation_models` runs on TensorFlow.
- U-Net inference runs patch-by-patch and can be slow on CPU; a GPU with CUDA-enabled TensorFlow is recommended for large batches.
